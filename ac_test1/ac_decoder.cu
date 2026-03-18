#include "ac_decoder.h"
#include <iostream>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <vector>

// ============================================================
// 动态扩容配置
// ============================================================
#define MAX_CLUSTER_ROWS 256
#define MAX_CLUSTER_COLS 768
#define PITCH_WORDS 8  // 256 rows / 32 bits = 8 words

SparseMatrix dense_to_sparse(const std::vector<int>& H_dense, int m, int n) {
    SparseMatrix sp;
    sp.row_ptr.assign(m + 1, 0);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            if (H_dense[i * n + j] == 1) sp.col_idx.push_back(j);
        }
        sp.row_ptr[i + 1] = sp.col_idx.size();
    }
    sp.col_ptr.assign(n + 1, 0);
    std::vector<std::vector<int>> cols(n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            if (H_dense[i * n + j] == 1) cols[j].push_back(i);
        }
    }
    for (int j = 0; j < n; j++) {
        for (int row : cols[j]) sp.row_idx.push_back(row);
        sp.col_ptr[j + 1] = sp.row_idx.size();
    }
    return sp;
}

__device__ __forceinline__ void warp_reduce_max_stage1(float& val, int& r, int& c) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
        int other_r = __shfl_down_sync(0xFFFFFFFF, r, offset);
        int other_c = __shfl_down_sync(0xFFFFFFFF, c, offset);
        if (other_val > val) { val = other_val; r = other_r; c = other_c; }
    }
}

__device__ __forceinline__ void warp_reduce_max_stage2(float& val, int& c) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
        int other_c = __shfl_down_sync(0xFFFFFFFF, c, offset);
        if (other_val > val) { val = other_val; c = other_c; }
    }
}

// ============================================================
// BP 阶段
// ============================================================
__global__ void bp_megakernel_fused(
    const int* __restrict__ d_row_ptr, const int* __restrict__ d_col_idx, 
    const int* __restrict__ d_col_ptr, const int* __restrict__ d_row_idx,
    const int* __restrict__ d_sigma, const float* __restrict__ d_epsilon, 
    float* __restrict__ d_var_msgs, float* __restrict__ d_check_msgs,
    float* __restrict__ d_prior_llr, float* __restrict__ d_p, 
    int* __restrict__ d_hard_decision, const int* __restrict__ d_csc_to_csr, 
    const int* __restrict__ d_csr_to_csc,
    int m, int n, int max_iters, int* __restrict__ d_actual_iters, int* __restrict__ d_converged)
{
    int tid = threadIdx.x; 
    __shared__ int s_mismatch;
    __shared__ int s_converged;

    if (tid == 0) {
        s_converged = 0;
        *d_actual_iters = max_iters;
        *d_converged = 0;
    }
    __syncthreads();

    for (int col = tid; col < n; col += blockDim.x) {
        float eps = fmaxf(1e-10f, fminf(1.0f - 1e-10f, __ldg(&d_epsilon[col])));
        float prior_llr = logf((1.0f - eps) / eps);
        d_prior_llr[col] = prior_llr;
        int col_start = d_col_ptr[col];
        int col_end = d_col_ptr[col + 1];
        for (int i = col_start; i < col_end; ++i) d_var_msgs[d_csc_to_csr[i]] = prior_llr;
    }
    __syncthreads();

    for (int iter = 0; iter < max_iters; ++iter) {
        if (tid == 0) s_mismatch = 0;
        __syncthreads();

        float alpha = 1.0f - powf(2.0f, -(float)(iter + 1));
        for (int row = tid; row < m; row += blockDim.x) {
            int row_start = d_row_ptr[row];
            int row_end = d_row_ptr[row + 1];
            float min1 = 1e9f; float min2 = 1e9f;
            int min1_idx = -1;
            int sign_bit = d_sigma[row]; 

            for (int j = row_start; j < row_end; ++j) {
                float msg = d_var_msgs[j];
                sign_bit ^= (msg < 0.0f);
                float abs_msg = fabsf(msg); 
                if (abs_msg < min1) {
                    min2 = min1; min1 = abs_msg; min1_idx = j;
                } else if (abs_msg < min2) {
                    min2 = abs_msg;
                }
            }
            float val1 = min1 * alpha;
            float val2 = min2 * alpha;
            for (int j = row_start; j < row_end; ++j) {
                float current_msg = d_var_msgs[j];
                int out_sign = sign_bit ^ (current_msg < 0.0f);
                float val = (j == min1_idx) ? val2 : val1;
                d_check_msgs[d_csr_to_csc[j]] = out_sign ? -val : val;
            }
        }
        __syncthreads();

        for (int col = tid; col < n; col += blockDim.x) {
            float prior_llr = d_prior_llr[col];
            int col_start = d_col_ptr[col];
            int col_end = d_col_ptr[col + 1];
            float sum_msgs = 0.0f;
            for (int i = col_start; i < col_end; ++i) sum_msgs += d_check_msgs[i];
            for (int i = col_start; i < col_end; ++i) {
                d_var_msgs[d_csc_to_csr[i]] = prior_llr + sum_msgs - d_check_msgs[i];
            }
            float posterior_llr = prior_llr + sum_msgs;
            float posterior = 1.0f / (1.0f + expf(posterior_llr));
            d_p[col] = fmaxf(0.001f, fminf(0.999f, posterior));
            d_hard_decision[col] = (posterior >= 0.5f) ? 1 : 0;
        }
        __syncthreads();

        for (int row = tid; row < m; row += blockDim.x) {
            int computed_syndrome = 0;
            int row_start = d_row_ptr[row];
            int row_end = d_row_ptr[row + 1];
            for (int i = row_start; i < row_end; ++i) {
                if (d_hard_decision[d_col_idx[i]]) computed_syndrome ^= 1;
            }
            if (computed_syndrome != d_sigma[row]) atomicExch(&s_mismatch, 1);
        }
        __syncthreads();

        if (tid == 0) {
            if (s_mismatch == 0) {
                s_converged = 1; *d_actual_iters = iter + 1; *d_converged = 1;
            }
        }
        __syncthreads();
        if (s_converged) break;
    }
}

// ============================================================
// Stage 1
// ============================================================
__global__ void stage1_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, const float* p, int m, int n, int pitch, int* d_num_pivots)
{
    __shared__ int pivot_count;
    __shared__ int s_active_rows[2048];
    __shared__ int s_active_count;
    __shared__ int s_update_list[2048];
    __shared__ int s_update_count;
    __shared__ float warp_best_prob[32];
    __shared__ int warp_best_r[32];
    __shared__ int warp_best_c[32];

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (tid == 0) pivot_count = 0;
    
    for (int iter = 0; iter < m; iter++) {
        if (tid == 0) s_active_count = 0;
        __syncthreads();
        
        for (int r = tid; r < m; r += blockDim.x) {
            if (sigma[r] == 1 && pivot_rows[r] == 0) {
                int idx = atomicAdd(&s_active_count, 1);
                s_active_rows[idx] = r;
            }
        }
        __syncthreads();

        float best_prob = -1.0f;
        int best_r = -1;
        int best_c = -1;
        
        for (int w = tid; w < pitch; w += blockDim.x) {
            unsigned int valid_mask = ~pivot_cols_packed[w];
            if (w == pitch - 1 && (n % 32) != 0) valid_mask &= (1u << (n % 32)) - 1;

            if (valid_mask != 0) {
                int count = s_active_count;
                for (int i = 0; i < count; i++) {
                    int r = s_active_rows[i];
                    unsigned int bits = H[r * pitch + w] & valid_mask;
                    while (bits != 0) {
                        int bit = __ffs(bits) - 1; 
                        int c = w * 32 + bit;
                        float prob_val = __ldg(&p[c]);
                        if (prob_val > best_prob) {
                            best_prob = prob_val; best_r = r; best_c = c;
                        }
                        bits &= ~(1u << bit); 
                    }
                }
            }
        }
        
        warp_reduce_max_stage1(best_prob, best_r, best_c);
        if (lane_id == 0) {
            warp_best_prob[warp_id] = best_prob;
            warp_best_r[warp_id] = best_r;
            warp_best_c[warp_id] = best_c;
        }
        __syncthreads();
        
        if (warp_id == 0) {
            best_prob = (lane_id < (blockDim.x / 32)) ? warp_best_prob[lane_id] : -1.0f;
            best_r = (lane_id < (blockDim.x / 32)) ? warp_best_r[lane_id] : -1;
            best_c = (lane_id < (blockDim.x / 32)) ? warp_best_c[lane_id] : -1;
            
            warp_reduce_max_stage1(best_prob, best_r, best_c);
            if (lane_id == 0) {
                warp_best_prob[0] = best_prob; warp_best_r[0] = best_r; warp_best_c[0] = best_c;
            }
        }
        __syncthreads();
        
        int global_best_r = warp_best_r[0];
        int global_best_c = warp_best_c[0];
        
        if (global_best_r == -1) break; 
        
        if (tid == 0) s_update_count = 0;
        __syncthreads();
        
        int word_idx = global_best_c >> 5;
        unsigned int bit_mask = 1u << (global_best_c & 31);
        for (int r = tid; r < m; r += blockDim.x) {
            if (r != global_best_r && (H[r * pitch + word_idx] & bit_mask)) {
                int idx = atomicAdd(&s_update_count, 1);
                s_update_list[idx] = r;
            }
        }
        __syncthreads();
        
        if (tid == 0) {
            pivot_rows[global_best_r] = 1; affected_rows[global_best_r] = 1;
            int cid = atomicAdd(next_cluster_id, 1);
            row_cluster_association[global_best_r] = cid;
            pivot_cols[global_best_c] = 1; cluster_columns[global_best_c] = 1;
            cluster_id[global_best_c] = cid;
            pivot_count++;
            atomicOr(&pivot_cols_packed[word_idx], bit_mask);
        }
        __syncthreads();
        
        int count = s_update_count;
        for (int w = tid; w < pitch; w += blockDim.x) {
            unsigned int pivot_val = H[global_best_r * pitch + w]; 
            for (int i = 0; i < count; i++) {
                int r = s_update_list[i];
                H[r * pitch + w] ^= pivot_val;
            }
        }
        for (int i = tid; i < count; i += blockDim.x) {
            int r = s_update_list[i];
            sigma[r] ^= sigma[global_best_r];
            affected_rows[r] = 1;
        }
        __syncthreads();
    }
    if (tid == 0) *d_num_pivots = pivot_count;
}

// ============================================================
// Stage 2
// ============================================================
__global__ void stage2_megakernel_packed(
    unsigned int* H, int* sigma, int* pivot_rows, int* pivot_cols, int* affected_rows,
    int* cluster_columns, int* cluster_id, int* row_cluster_association, int* next_cluster_id,
    unsigned int* pivot_cols_packed, unsigned int* cluster_cols_packed, 
    const float* p, int m, int n, int pitch, int K)
{
    __shared__ int connected_clusters[256];
    __shared__ int num_clusters;
    __shared__ int s_update_list[2048];   
    __shared__ int s_update_count;
    __shared__ int s_affected_list[2048]; 
    __shared__ int s_affected_count;
    __shared__ float warp_best_prob[32];
    __shared__ int warp_best_c[32];
    __shared__ int s_outside_r;
    __shared__ int s_cluster_present[2048]; 
    
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    
    for (int iter = 0; iter < K; iter++) {
        if (tid == 0) s_affected_count = 0;
        __syncthreads();
        for (int r = tid; r < m; r += blockDim.x) {
            if (affected_rows[r]) {
                int idx = atomicAdd(&s_affected_count, 1);
                s_affected_list[idx] = r;
            }
        }
        __syncthreads();

        float best_prob = -1.0f;
        int best_c = -1;
        
        for (int w = tid; w < pitch; w += blockDim.x) {
            unsigned int valid_mask = ~(pivot_cols_packed[w] | cluster_cols_packed[w]);
            if (w == pitch - 1 && (n % 32) != 0) valid_mask &= (1u << (n % 32)) - 1;

            if (valid_mask != 0) {
                unsigned int affected_bits = 0;
                int count = s_affected_count;
                for (int i = 0; i < count; i++) affected_bits |= H[s_affected_list[i] * pitch + w];
                affected_bits &= valid_mask;
                
                while (affected_bits != 0) {
                    int bit = __ffs(affected_bits) - 1;
                    int c = w * 32 + bit;
                    float prob_val = __ldg(&p[c]);
                    if (prob_val > best_prob) { best_prob = prob_val; best_c = c; }
                    affected_bits &= ~(1u << bit);
                }
            }
        }
        
        warp_reduce_max_stage2(best_prob, best_c);
        if (lane_id == 0) {
            warp_best_prob[warp_id] = best_prob;
            warp_best_c[warp_id] = best_c;
        }
        __syncthreads();
        
        if (warp_id == 0) {
            best_prob = (lane_id < (blockDim.x / 32)) ? warp_best_prob[lane_id] : -1.0f;
            best_c = (lane_id < (blockDim.x / 32)) ? warp_best_c[lane_id] : -1;
            warp_reduce_max_stage2(best_prob, best_c);
            if (lane_id == 0) warp_best_c[0] = best_c;
        }
        __syncthreads();
        
        int global_best_c = warp_best_c[0];
        if (global_best_c == -1) break;
        
        if (tid == 0) { s_outside_r = 999999; s_update_count = 0; }
        for (int i = tid; i < 2048; i += blockDim.x) s_cluster_present[i] = 0;
        __syncthreads();

        int word_idx = global_best_c >> 5;
        unsigned int bit_mask = 1u << (global_best_c & 31);
        
        for (int r = tid; r < m; r += blockDim.x) {
            if (H[r * pitch + word_idx] & bit_mask) {
                int cid = row_cluster_association[r];
                if (cid == -1) atomicMin(&s_outside_r, r);
                else s_cluster_present[cid] = 1; 
            }
        }
        __syncthreads();
        
        if (tid == 0) {
            int out_r = (s_outside_r == 999999) ? -1 : s_outside_r;
            if (out_r != -1) {
                pivot_rows[out_r] = 1; pivot_cols[global_best_c] = 1;
                cluster_columns[global_best_c] = 1; affected_rows[out_r] = 1;
                int new_id = atomicAdd(next_cluster_id, 1);
                cluster_id[global_best_c] = new_id; row_cluster_association[out_r] = new_id;
                num_clusters = -1; connected_clusters[0] = out_r;
                atomicOr(&pivot_cols_packed[word_idx], bit_mask);
                atomicOr(&cluster_cols_packed[word_idx], bit_mask);
            } else {
                int count = 0;
                for (int i = 0; i < 2048; i++) {
                    if (s_cluster_present[i] && count < 256) connected_clusters[count++] = i;
                }
                num_clusters = count;
                pivot_cols[global_best_c] = 1; cluster_columns[global_best_c] = 1;
                cluster_id[global_best_c] = (count == 0) ? atomicAdd(next_cluster_id, 1) : connected_clusters[0];
                atomicOr(&pivot_cols_packed[word_idx], bit_mask);
                atomicOr(&cluster_cols_packed[word_idx], bit_mask);
            }
        }
        __syncthreads();

        if (num_clusters == -1) {
            int out_r = connected_clusters[0];
            for (int r = tid; r < m; r += blockDim.x) {
                if (r != out_r && (H[r * pitch + word_idx] & bit_mask)) {
                    int idx = atomicAdd(&s_update_count, 1);
                    s_update_list[idx] = r;
                }
            }
        }
        __syncthreads();
        
        if (num_clusters == -1) {
            int out_r = connected_clusters[0];
            int count = s_update_count;
            for (int w = tid; w < pitch; w += blockDim.x) {
                unsigned int out_val = H[out_r * pitch + w]; 
                for (int i = 0; i < count; i++) {
                    H[s_update_list[i] * pitch + w] ^= out_val;
                }
            }
            for (int i = tid; i < count; i += blockDim.x) {
                int r = s_update_list[i];
                sigma[r] ^= sigma[out_r]; affected_rows[r] = 1;
            }
        } else if (num_clusters > 1) {
            int main_cluster = connected_clusters[0];
            for (int c = tid; c < n; c += blockDim.x) {
                if (cluster_id[c] != -1 && s_cluster_present[cluster_id[c]]) cluster_id[c] = main_cluster;
            }
            for (int r = tid; r < m; r += blockDim.x) {
                if (row_cluster_association[r] != -1 && s_cluster_present[row_cluster_association[r]]) {
                    row_cluster_association[r] = main_cluster;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================
// Stage 3 
// ============================================================
__global__ void stage3_analyze_clusters_kernel(
    const unsigned int* H, const int* sigma, const int* L, const float* epsilon,
    const int* cluster_rows, const int* cluster_cols, 
    const int* cluster_row_offsets, const int* cluster_col_offsets, 
    const int* cluster_row_counts, const int* cluster_col_counts, 
    int m, int n, int k, int pitch, int num_clusters, int* cluster_logical_effects) 
{
    int cluster_id = blockIdx.x;
    if (cluster_id >= num_clusters) return;
    
    int row_start = cluster_row_offsets[cluster_id];
    int col_start = cluster_col_offsets[cluster_id];
    int row_count = cluster_row_counts[cluster_id];
    int col_count = cluster_col_counts[cluster_id];
    int tid = threadIdx.x;

    // 突破性放宽限制！
    if (row_count > MAX_CLUSTER_ROWS || col_count > MAX_CLUSTER_COLS) {
        if (tid < k) cluster_logical_effects[cluster_id * k + tid] = 0;
        return;
    }

    const int* rows = &cluster_rows[row_start];
    const int* cols = &cluster_cols[col_start];
    
    // 共享内存布局规划 (极其精打细算)
    extern __shared__ int shared_mem[];
    unsigned int* C_col       = (unsigned int*)shared_mem;                                 // MAX_COLS * PITCH_WORDS (24KB)
    int* sigma_i              = (int*)(C_col + MAX_CLUSTER_COLS * PITCH_WORDS);            // MAX_ROWS (1KB)
    int* pivot_cols           = sigma_i + MAX_CLUSTER_ROWS;                                // MAX_ROWS (1KB)
    int* non_pivot_cols       = pivot_cols + MAX_CLUSTER_ROWS;                             // MAX_COLS (3KB)
    float* probs              = (float*)(non_pivot_cols + MAX_CLUSTER_COLS);               // MAX_COLS (3KB)
    unsigned int* L_i_partial = (unsigned int*)(probs + MAX_CLUSTER_COLS);                 // MAX_COLS (3KB)
    float* prob_sum_0         = (float*)(L_i_partial + MAX_CLUSTER_COLS);                  // k (非常小)
    float* prob_sum_1         = prob_sum_0 + k;

    // 1. C_i 极速位压缩 (使用 8 个 32位字 来表征 256 行)
    for (int c = tid; c < col_count; c += blockDim.x) {
        int c_global = cols[c];
        int word_idx = c_global >> 5;
        unsigned int bit_mask = 1u << (c_global & 31);
        
        for (int w = 0; w < PITCH_WORDS; w++) C_col[c * PITCH_WORDS + w] = 0;
        
        for (int r = 0; r < row_count; r++) {
            if (H[rows[r] * pitch + word_idx] & bit_mask) {
                C_col[c * PITCH_WORDS + (r >> 5)] |= (1u << (r & 31));
            }
        }
    }
    
    for (int r = tid; r < row_count; r += blockDim.x) { sigma_i[r] = sigma[rows[r]]; pivot_cols[r] = -1; }
    for (int l = tid; l < k; l += blockDim.x) { prob_sum_0[l] = 0.0f; prob_sum_1[l] = 0.0f; }
    for (int c = tid; c < col_count; c += blockDim.x) probs[c] = __ldg(&epsilon[cols[c]]);
    
    // 降维打击：将 Logical Observables 压入一个 uint32_t (完美支持 k <= 32)
    for (int c = tid; c < col_count; c += blockDim.x) {
        unsigned int l_bits = 0;
        for (int l_idx = 0; l_idx < k; l_idx++) {
            if (L[l_idx * n + cols[c]]) l_bits |= (1u << l_idx);
        }
        L_i_partial[c] = l_bits;
    }
    __syncthreads();

    // 2. 寻找 Pivot (检查是否是 e_r)
    for (int r = tid; r < row_count; r += blockDim.x) {
        int w_target = r >> 5;
        unsigned int bit_target = 1u << (r & 31);
        
        for (int c = 0; c < col_count; c++) {
            bool is_er = true;
            for (int w = 0; w < PITCH_WORDS; w++) {
                unsigned int expected = (w == w_target) ? bit_target : 0;
                if (C_col[c * PITCH_WORDS + w] != expected) {
                    is_er = false; break;
                }
            }
            if (is_er) { pivot_cols[r] = c; break; }
        }
    }
    __syncthreads();

    __shared__ unsigned int is_reduced;
    if (tid == 0) is_reduced = 1;
    __syncthreads();
    
    for (int r = tid; r < row_count; r += blockDim.x) {
        if (pivot_cols[r] == -1) atomicAnd(&is_reduced, 0);
    }
    __syncthreads();
    if (!is_reduced) {
        if (tid < k) cluster_logical_effects[cluster_id * k + tid] = 0;
        return;
    }

    __shared__ unsigned int is_unambiguous;
    if (tid == 0) is_unambiguous = 1;
    __syncthreads();

    // 3. 无歧义检查 (R_i * B_i == L2_i)
    for (int l_idx = tid; l_idx < k; l_idx += blockDim.x) {
        if (!is_unambiguous) break;
        
        unsigned int R_packed[PITCH_WORDS] = {0};
        for (int r = 0; r < row_count; r++) {
            if (pivot_cols[r] >= 0 && ((L_i_partial[pivot_cols[r]] >> l_idx) & 1)) {
                R_packed[r >> 5] |= (1u << (r & 31));
            }
        }
        
        bool local_unambiguous = true;
        for (int c = 0; c < col_count; c++) {
            bool is_pivot_col = false;
            for (int r = 0; r < row_count; r++) {
                if (pivot_cols[r] == c) { is_pivot_col = true; break; }
            }
            if (is_pivot_col) continue;
            
            int expected_logical = 0;
            for (int w = 0; w < PITCH_WORDS; w++) {
                expected_logical ^= __popc(R_packed[w] & C_col[c * PITCH_WORDS + w]);
            }
            expected_logical &= 1;
            
            if (expected_logical != ((L_i_partial[c] >> l_idx) & 1)) { 
                local_unambiguous = false; break; 
            }
        }
        if (!local_unambiguous) atomicAnd(&is_unambiguous, 0);
    }
    __syncthreads();

    if (is_unambiguous) {
        for (int l_idx = tid; l_idx < k; l_idx += blockDim.x) {
            int lambda_i = 0;
            for (int r = 0; r < row_count; r++) {
                if (pivot_cols[r] >= 0 && ((L_i_partial[pivot_cols[r]] >> l_idx) & 1)) {
                    lambda_i ^= sigma_i[r];
                }
            }
            cluster_logical_effects[cluster_id * k + l_idx] = lambda_i;
        }
        return; 
    }

    // 4. 歧义最大似然推断
    __shared__ int num_non_pivots;
    __shared__ unsigned int s_sigma_bits[PITCH_WORDS];
    if (tid == 0) {
        num_non_pivots = 0;
        for (int c = 0; c < col_count; c++) {
            bool is_pivot = false;
            for (int r = 0; r < row_count; r++) {
                if (pivot_cols[r] == c) { is_pivot = true; break; }
            }
            if (!is_pivot) non_pivot_cols[num_non_pivots++] = c;
        }
        for (int w = 0; w < PITCH_WORDS; w++) s_sigma_bits[w] = 0;
        for (int r = 0; r < row_count; r++) {
            if (sigma_i[r]) s_sigma_bits[r >> 5] |= (1u << (r & 31));
        }
    }
    __syncthreads();

    // 权重 0
    if (tid == 0) {
        float prob = 1.0f;
        for (int i = 0; i < row_count; i++) {
            if (pivot_cols[i] >= 0) prob *= (sigma_i[i] == 1) ? probs[pivot_cols[i]] : (1.0f - probs[pivot_cols[i]]);
        }
        for (int j = 0; j < num_non_pivots; j++) prob *= (1.0f - probs[non_pivot_cols[j]]);
        
        for (int l_idx = 0; l_idx < k; l_idx++) {
            int lambda = 0;
            for (int i = 0; i < row_count; i++) {
                if (pivot_cols[i] >= 0 && sigma_i[i] == 1) lambda ^= (L_i_partial[pivot_cols[i]] >> l_idx) & 1;
            }
            if (lambda == 0) prob_sum_0[l_idx] += prob; else prob_sum_1[l_idx] += prob;
        }
    }
    __syncthreads();

    // 权重 1
    for (int np_idx = tid; np_idx < num_non_pivots; np_idx += blockDim.x) {
        int g_col = non_pivot_cols[np_idx]; 
        unsigned int f_bits[PITCH_WORDS];
        for (int w = 0; w < PITCH_WORDS; w++) f_bits[w] = s_sigma_bits[w] ^ C_col[g_col * PITCH_WORDS + w]; 
        
        float prob = 1.0f;
        for (int r = 0; r < row_count; r++) {
            if (pivot_cols[r] >= 0) {
                int bit = (f_bits[r >> 5] >> (r & 31)) & 1;
                prob *= bit ? probs[pivot_cols[r]] : (1.0f - probs[pivot_cols[r]]);
            }
        }
        for (int j = 0; j < num_non_pivots; j++) {
            int cid = non_pivot_cols[j];
            prob *= (cid == g_col) ? probs[cid] : (1.0f - probs[cid]);
        }
        
        for (int l_idx = 0; l_idx < k; l_idx++) {
            int lambda = (L_i_partial[g_col] >> l_idx) & 1;
            for (int r = 0; r < row_count; r++) {
                if (pivot_cols[r] >= 0 && ((f_bits[r >> 5] >> (r & 31)) & 1)) {
                    lambda ^= (L_i_partial[pivot_cols[r]] >> l_idx) & 1;
                }
            }
            if (lambda == 0) atomicAdd(&prob_sum_0[l_idx], prob); else atomicAdd(&prob_sum_1[l_idx], prob);
        }
    }
    __syncthreads();

    // 权重 2
    int total_pairs = num_non_pivots * (num_non_pivots - 1) / 2;
    for (int pair_idx = tid; pair_idx < total_pairs; pair_idx += blockDim.x) {
        int col1_idx = 0, col2_idx = 0, temp = pair_idx;
        for (col1_idx = 0; col1_idx < num_non_pivots - 1; col1_idx++) {
            int pairs_in_row = num_non_pivots - col1_idx - 1;
            if (temp < pairs_in_row) { col2_idx = col1_idx + 1 + temp; break; }
            temp -= pairs_in_row;
        }
        
        int g_col1 = non_pivot_cols[col1_idx];
        int g_col2 = non_pivot_cols[col2_idx];
        unsigned int f_bits[PITCH_WORDS];
        for (int w = 0; w < PITCH_WORDS; w++) {
            f_bits[w] = s_sigma_bits[w] ^ C_col[g_col1 * PITCH_WORDS + w] ^ C_col[g_col2 * PITCH_WORDS + w];
        }
        
        float prob = 1.0f;
        for (int r = 0; r < row_count; r++) {
            if (pivot_cols[r] >= 0) {
                int bit = (f_bits[r >> 5] >> (r & 31)) & 1;
                prob *= bit ? probs[pivot_cols[r]] : (1.0f - probs[pivot_cols[r]]);
            }
        }
        for (int j = 0; j < num_non_pivots; j++) {
            int cid = non_pivot_cols[j];
            prob *= (cid == g_col1 || cid == g_col2) ? probs[cid] : (1.0f - probs[cid]);
        }
        
        for (int l_idx = 0; l_idx < k; l_idx++) {
            int lambda = ((L_i_partial[g_col1] ^ L_i_partial[g_col2]) >> l_idx) & 1;
            for (int r = 0; r < row_count; r++) {
                if (pivot_cols[r] >= 0 && ((f_bits[r >> 5] >> (r & 31)) & 1)) {
                    lambda ^= (L_i_partial[pivot_cols[r]] >> l_idx) & 1;
                }
            }
            if (lambda == 0) atomicAdd(&prob_sum_0[l_idx], prob); else atomicAdd(&prob_sum_1[l_idx], prob);
        }
    }
    __syncthreads();

    // 5. 最终判定
    for (int l = tid; l < k; l += blockDim.x) {
        cluster_logical_effects[cluster_id * k + l] = (prob_sum_1[l] > prob_sum_0[l]) ? 1 : 0;
    }
}

__global__ void stage3_merge_cluster_effects_kernel(const int* cluster_logical_effects, int num_clusters, int k, int* final_logical_effects) {
    int logical_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (logical_idx >= k) return;
    int total_effect = 0;
    for (int cluster = 0; cluster < num_clusters; cluster++) {
        total_effect ^= cluster_logical_effects[cluster * k + logical_idx];
    }
    final_logical_effects[logical_idx] = total_effect;
}

// ============================================================
// 主机调用与数据组装
// ============================================================
void collect_cluster_info(
    const int* d_cluster_id, const int* d_row_cluster_association, int m, int n, int num_clusters,
    std::vector<int>& cluster_rows, std::vector<int>& cluster_cols, std::vector<int>& cluster_row_offsets,
    std::vector<int>& cluster_col_offsets, std::vector<int>& cluster_row_counts, std::vector<int>& cluster_col_counts,
    CUDAMemoryManager& mem_manager) 
{
    std::vector<int> cluster_id_host(n); 
    std::vector<int> row_cluster_host(m);
    mem_manager.copy_to_host((int*)d_cluster_id, cluster_id_host);
    mem_manager.copy_to_host((int*)d_row_cluster_association, row_cluster_host);
    
    std::vector<std::vector<int>> rows_per_cluster(num_clusters);
    std::vector<std::vector<int>> cols_per_cluster(num_clusters);
    
    for (int row = 0; row < m; row++) { 
        int cid = row_cluster_host[row]; 
        if (cid >= 0 && cid < num_clusters) rows_per_cluster[cid].push_back(row); 
    }
    for (int col = 0; col < n; col++) { 
        int cid = cluster_id_host[col]; 
        if (cid >= 0 && cid < num_clusters) cols_per_cluster[cid].push_back(col); 
    }
    
    std::vector<int> valid_cluster_indices;
    for (int old_id = 0; old_id < num_clusters; old_id++) {
        if (!rows_per_cluster[old_id].empty() || !cols_per_cluster[old_id].empty()) {
            valid_cluster_indices.push_back(old_id);
        }
    }
    
    int actual_num_clusters = valid_cluster_indices.size();
    cluster_row_offsets.resize(actual_num_clusters + 1); 
    cluster_col_offsets.resize(actual_num_clusters + 1);
    cluster_row_counts.resize(actual_num_clusters); 
    cluster_col_counts.resize(actual_num_clusters);
    
    int total_rows = 0, total_cols = 0;
    for (int new_id = 0; new_id < actual_num_clusters; new_id++) {
        int old_id = valid_cluster_indices[new_id];
        cluster_row_offsets[new_id] = total_rows; 
        cluster_col_offsets[new_id] = total_cols;
        cluster_row_counts[new_id] = rows_per_cluster[old_id].size(); 
        cluster_col_counts[new_id] = cols_per_cluster[old_id].size();
        total_rows += cluster_row_counts[new_id]; 
        total_cols += cluster_col_counts[new_id];
    }
    cluster_row_offsets[actual_num_clusters] = total_rows; 
    cluster_col_offsets[actual_num_clusters] = total_cols;
    
    cluster_rows.resize(total_rows); 
    cluster_cols.resize(total_cols);
    int row_idx = 0, col_idx = 0;
    for (int new_id = 0; new_id < actual_num_clusters; new_id++) {
        int old_id = valid_cluster_indices[new_id];
        for (int row : rows_per_cluster[old_id]) cluster_rows[row_idx++] = row;
        for (int col : cols_per_cluster[old_id]) cluster_cols[col_idx++] = col;
    }
}

bool check_logical_effects_match(const std::vector<int>& decoded, const std::vector<int>& expected) {
    if (decoded.size() != expected.size()) return false;
    for (size_t i = 0; i < decoded.size(); i++) {
        if (decoded[i] != expected[i]) return false;
    }
    return true;
}

// ============================================================
// 入口函数
// ============================================================
DecoderOutput ac_decode(const DecoderInput& input, const DecoderConfig& config) {
    DecoderOutput output;
    if (!input.validate()) { output.status_message = "Invalid input"; return output; }
    
    int m = input.m, n = input.n, k = input.k;
    int pitch = (n + 31) / 32; 
    
    CUDAProfiler profiler;
    CUDAMemoryManager mem_manager(&profiler, 16); 

    try {
        output.expected_logical_effects = compute_expected_effects(input);

        SparseMatrix sp = dense_to_sparse(input.H_dense, m, n); 
        int num_edges = sp.row_ptr[m];
        
        std::vector<int> csc_to_csr_host(num_edges);
        std::vector<int> current_row_head = sp.row_ptr;
        for (int c = 0; c < n; c++) {
            for (int i = sp.col_ptr[c]; i < sp.col_ptr[c+1]; i++) {
                int r = sp.row_idx[i];
                csc_to_csr_host[i] = current_row_head[r]++;
            }
        }
        
        std::vector<int> csr_to_csc_host(num_edges);
        for (int i = 0; i < num_edges; i++) csr_to_csc_host[csc_to_csr_host[i]] = i;

        std::vector<unsigned int> H_packed_host(m * pitch, 0);
        for(int r = 0; r < m; r++) {
            for(int c = 0; c < n; c++) {
                if (input.H_dense[r * n + c]) H_packed_host[r * pitch + (c / 32)] |= (1u << (c % 32));
            }
        }
        
        unsigned int* d_H_packed = mem_manager.allocate_and_copy<unsigned int>(H_packed_host, "H_packed");
        int* d_sigma = mem_manager.allocate_and_copy<int>(input.sigma, "sigma");
        float* d_epsilon = mem_manager.allocate_and_copy<float>(input.epsilon, "epsilon");
        int* d_L = mem_manager.allocate_and_copy<int>(input.L_matrix, "L");
        
        int* d_sp_row_ptr = mem_manager.allocate_and_copy<int>(sp.row_ptr, "sp_row_ptr");
        int* d_sp_col_idx = mem_manager.allocate_and_copy<int>(sp.col_idx, "sp_col_idx");
        int* d_sp_col_ptr = mem_manager.allocate_and_copy<int>(sp.col_ptr, "sp_col_ptr");
        int* d_sp_row_idx = mem_manager.allocate_and_copy<int>(sp.row_idx, "sp_row_idx");
        int* d_csc_to_csr = mem_manager.allocate_and_copy<int>(csc_to_csr_host, "csc_to_csr");
        int* d_csr_to_csc = mem_manager.allocate_and_copy<int>(csr_to_csc_host, "csr_to_csc");

        float* d_p = mem_manager.allocate<float>(n, "posterior");
        cudaMemcpy(d_p, d_epsilon, n * sizeof(float), cudaMemcpyDeviceToDevice);

        // BP
        float* d_var_msgs = mem_manager.allocate<float>(num_edges);
        float* d_check_msgs = mem_manager.allocate<float>(num_edges);
        int* d_hard_decision = mem_manager.allocate<int>(n);
        float* d_prior_llr = mem_manager.allocate<float>(n); 
        int* d_converged = mem_manager.allocate<int>(1);
        int* d_actual_iters = mem_manager.allocate<int>(1);
        
        mem_manager.set_to_zero(d_check_msgs, num_edges * sizeof(float));
        mem_manager.set_to_zero(d_converged, sizeof(int));

        {
            AsyncTimer t_comp(&profiler, PerfCategory::COMPUTE_BP);
            bp_megakernel_fused<<<1, 1024>>>(
                d_sp_row_ptr, d_sp_col_idx, d_sp_col_ptr, d_sp_row_idx,
                d_sigma, d_epsilon, d_var_msgs, d_check_msgs, d_prior_llr, d_p, d_hard_decision,
                d_csc_to_csr, d_csr_to_csc, m, n, config.bp_iterations,
                d_actual_iters, d_converged);
        }

        int bp_converged = 0;
        int actual_iters = config.bp_iterations;
        {
            AsyncTimer t_d2h(&profiler, PerfCategory::D2H);
            cudaMemcpy(&bp_converged, d_converged, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&actual_iters, d_actual_iters, sizeof(int), cudaMemcpyDeviceToHost);
        }
        
        if (bp_converged == 1) {
            std::vector<int> hd_host(n);
            mem_manager.copy_to_host(d_hard_decision, hd_host);
            std::vector<int> bp_logical_effects(k, 0);  
            for (int l = 0; l < k; l++) {
                int effect = 0;
                for (int c = 0; c < n; c++) {
                    if (input.L_matrix[l * n + c] == 1 && hd_host[c] == 1) effect ^= 1;
                }
                bp_logical_effects[l] = effect;
            }
            output.bp_converged = true;
            output.bp_iterations_used = actual_iters;
            output.decoded_logical_effects = bp_logical_effects;
            output.decoding_success = check_logical_effects_match(bp_logical_effects, output.expected_logical_effects);
            output.status_message = "BP converged successfully.";
            profiler.finalize(output.perf);
            return output;
        }
        output.bp_converged = false;
        output.bp_iterations_used = actual_iters;

        // AC Stage 1 & 2
        int* d_pivot_rows = mem_manager.allocate<int>(m);
        int* d_pivot_cols = mem_manager.allocate<int>(n);
        int* d_affected_rows = mem_manager.allocate<int>(m);
        int* d_cluster_columns = mem_manager.allocate<int>(n);
        int* d_cluster_id = mem_manager.allocate<int>(n);
        int* d_row_cluster_association = mem_manager.allocate<int>(m);
        int* d_next_cluster_id = mem_manager.allocate<int>(1);
        int* d_num_pivots = mem_manager.allocate<int>(1);
        
        unsigned int* d_pivot_cols_packed = mem_manager.allocate<unsigned int>(pitch);
        unsigned int* d_cluster_cols_packed = mem_manager.allocate<unsigned int>(pitch);

        mem_manager.set_to_zero(d_pivot_rows, m * sizeof(int));
        mem_manager.set_to_zero(d_pivot_cols, n * sizeof(int));
        mem_manager.set_to_zero(d_affected_rows, m * sizeof(int));
        mem_manager.set_to_zero(d_cluster_columns, n * sizeof(int));
        mem_manager.set_to_value(d_cluster_id, -1, n * sizeof(int));
        mem_manager.set_to_value(d_row_cluster_association, -1, m * sizeof(int));
        mem_manager.set_to_zero(d_next_cluster_id, sizeof(int));
        mem_manager.set_to_zero(d_num_pivots, sizeof(int));
        mem_manager.set_to_zero(d_pivot_cols_packed, pitch * sizeof(unsigned int));
        mem_manager.set_to_zero(d_cluster_cols_packed, pitch * sizeof(unsigned int));

        {
            AsyncTimer t_comp(&profiler, PerfCategory::COMPUTE_STAGE1);
            size_t s1_smem = 1024 * sizeof(float);
            stage1_megakernel_packed<<<1, 1024, s1_smem>>>(
                d_H_packed, d_sigma, d_pivot_rows, d_pivot_cols, d_affected_rows, 
                d_cluster_columns, d_cluster_id, d_row_cluster_association, d_next_cluster_id, 
                d_pivot_cols_packed, d_p, m, n, pitch, d_num_pivots);
        }
        
        {
            AsyncTimer t_d2h(&profiler, PerfCategory::D2H);
            cudaMemcpy(&output.num_pivots, d_num_pivots, sizeof(int), cudaMemcpyDeviceToHost);
        }

        int K = std::min(config.stage2_K, n);
        {
            AsyncTimer t_comp(&profiler, PerfCategory::COMPUTE_STAGE2);
            size_t s2_smem = 1024 * sizeof(float);
            stage2_megakernel_packed<<<1, 1024, s2_smem>>>(
                d_H_packed, d_sigma, d_pivot_rows, d_pivot_cols, d_affected_rows, 
                d_cluster_columns, d_cluster_id, d_row_cluster_association, d_next_cluster_id, 
                d_pivot_cols_packed, d_cluster_cols_packed, d_p, m, n, pitch, K);
        }

        // AC Stage 3
        int raw_num_clusters = 0;
        {
            AsyncTimer t_d2h(&profiler, PerfCategory::D2H);
            cudaMemcpy(&raw_num_clusters, d_next_cluster_id, sizeof(int), cudaMemcpyDeviceToHost);
        }

        std::vector<int> c_rows, c_cols, c_row_off, c_col_off, c_row_cnt, c_col_cnt;
        collect_cluster_info(d_cluster_id, d_row_cluster_association, m, n, raw_num_clusters,
                             c_rows, c_cols, c_row_off, c_col_off, c_row_cnt, c_col_cnt, mem_manager);

        int actual_num_clusters = c_row_cnt.size();
        output.num_clusters = actual_num_clusters;

        int* d_final_effects = mem_manager.allocate<int>(k);
        mem_manager.set_to_zero(d_final_effects, k * sizeof(int));

        if (actual_num_clusters > 0) {
            int* d_c_rows = mem_manager.allocate_and_copy<int>(c_rows);
            int* d_c_cols = mem_manager.allocate_and_copy<int>(c_cols);
            int* d_c_row_off = mem_manager.allocate_and_copy<int>(c_row_off);
            int* d_c_col_off = mem_manager.allocate_and_copy<int>(c_col_off);
            int* d_c_row_cnt = mem_manager.allocate_and_copy<int>(c_row_cnt);
            int* d_c_col_cnt = mem_manager.allocate_and_copy<int>(c_col_cnt);
            int* d_cluster_effs = mem_manager.allocate<int>(actual_num_clusters * k);
            mem_manager.set_to_zero(d_cluster_effs, actual_num_clusters * k * sizeof(int));

            {
                AsyncTimer t_comp(&profiler, PerfCategory::COMPUTE_STAGE3);
                size_t shared_mem_size = 
                    (MAX_CLUSTER_COLS * PITCH_WORDS * sizeof(unsigned int)) + 
                    (MAX_CLUSTER_ROWS * sizeof(int)) * 2 + 
                    (MAX_CLUSTER_COLS * sizeof(int)) + 
                    (MAX_CLUSTER_COLS * sizeof(float)) + 
                    (MAX_CLUSTER_COLS * sizeof(unsigned int)) + 
                    (k * sizeof(float)) * 2;
                
                stage3_analyze_clusters_kernel<<<actual_num_clusters, 64, shared_mem_size>>>(
                    d_H_packed, d_sigma, d_L, d_epsilon, 
                    d_c_rows, d_c_cols, d_c_row_off, d_c_col_off, d_c_row_cnt, d_c_col_cnt, 
                    m, n, k, pitch, actual_num_clusters, d_cluster_effs);
                
                int merge_blocks = (k + 255) / 256;
                stage3_merge_cluster_effects_kernel<<<merge_blocks, 256>>>(
                    d_cluster_effs, actual_num_clusters, k, d_final_effects);
            }
        } else {
            std::vector<float> post_h(n);
            mem_manager.copy_to_host(d_p, post_h);
            std::vector<int> fe(k, 0);
            for (int l = 0; l < k; l++) {
                float w = 0.0f;
                for (int c = 0; c < n; c++) {
                    if (input.L_matrix[l * n + c] == 1) w += (2.0f * post_h[c] - 1.0f);
                }
                if (w > 0.0f) fe[l] = 1;
            }
            output.decoded_logical_effects = fe;
        }

        if (actual_num_clusters > 0) {
            std::vector<int> fe(k, 0);
            mem_manager.copy_to_host(d_final_effects, fe);
            output.decoded_logical_effects = fe;
        }

        output.decoding_success = check_logical_effects_match(output.decoded_logical_effects, output.expected_logical_effects);
        output.status_message = output.decoding_success ? "AC decoding successful." : "AC decoding failed.";
        profiler.finalize(output.perf);

    } catch (const std::exception& e) {
        output.status_message = std::string("Error: ") + e.what();
        output.decoding_success = false;
    }
    
    return output;
}

bool read_input_file(const std::string& filename, DecoderInput& input) {
    std::ifstream file(filename);
    if (!file.is_open()) return false;
    file >> input.m >> input.n >> input.k;
    input.H_dense.resize(input.m * input.n); 
    input.sigma.resize(input.m); 
    input.error_vector.resize(input.n);
    input.L_matrix.resize(input.k * input.n); 
    input.epsilon.resize(input.n);
    for (int i = 0; i < input.m * input.n; i++) file >> input.H_dense[i];
    for (int i = 0; i < input.m; i++) file >> input.sigma[i];
    for (int i = 0; i < input.n; i++) file >> input.error_vector[i];
    for (int i = 0; i < input.k * input.n; i++) file >> input.L_matrix[i];
    for (int i = 0; i < input.n; i++) file >> input.epsilon[i];
    return true;
}

bool write_output_file(const std::string& filename, const DecoderOutput& output) {
    std::ofstream file(filename);
    if (!file.is_open()) return false;
    file << "========================================================\n";
    file << "       Ambiguity Clustering (AC) Decoder Results\n";
    file << "========================================================\n";
    file << std::left;
    file << std::setw(30) << "Status" << ": " << output.status_message << "\n";
    file << std::setw(30) << "Decoding Match" << ": " << (output.decoding_success ? "YES" : "NO") << "\n";
    file << std::setw(30) << "BP Converged Early" << ": " << (output.bp_converged ? "YES" : "NO") << "\n";
    file << std::setw(30) << "BP Iterations Used" << ": " << output.bp_iterations_used << "\n";
    file << std::setw(30) << "Num Pivots (Stage 1)" << ": " << output.num_pivots << "\n";
    file << std::setw(30) << "Num Clusters (Stage 2)" << ": " << output.num_clusters << "\n";
    file << "--------------------------------------------------------\n";
    file << "Expected Logical Effects      : ";
    for (int e : output.expected_logical_effects) file << e << " ";
    file << "\nDecoded Logical Effects       : ";
    for (int e : output.decoded_logical_effects) file << e << " ";
    file << "\n\n========================================================\n";
    file << "             Performance Breakdown (CUDA)\n";
    file << "========================================================\n";
    file << std::fixed << std::setprecision(3);
    file << std::setw(30) << "Memory Allocation (ALLOC)" << ": " << std::setw(10) << std::right << output.perf.alloc_time_ms << " ms\n" << std::left;
    file << std::setw(30) << "Host to Device (H2D)"      << ": " << std::setw(10) << std::right << output.perf.h2d_time_ms << " ms\n" << std::left;
    file << std::setw(30) << "Device to Host (D2H)"      << ": " << std::setw(10) << std::right << output.perf.d2h_time_ms << " ms\n" << std::left;
    file << "--------------------------------------------------------\n";
    file << std::setw(30) << "Compute: BP Phase"         << ": " << std::setw(10) << std::right << output.perf.bp_time_ms << " ms\n" << std::left;
    file << std::setw(30) << "Compute: AC Stage 1"       << ": " << std::setw(10) << std::right << output.perf.stage1_time_ms << " ms\n" << std::left;
    file << std::setw(30) << "Compute: AC Stage 2"       << ": " << std::setw(10) << std::right << output.perf.stage2_time_ms << " ms\n" << std::left;
    file << std::setw(30) << "Compute: AC Stage 3"       << ": " << std::setw(10) << std::right << output.perf.stage3_time_ms << " ms\n" << std::left;
    file << std::setw(30) << "Compute: Others/Memset"    << ": " << std::setw(10) << std::right << output.perf.compute_time_ms << " ms\n" << std::left;
    file << "--------------------------------------------------------\n";
    file << std::setw(30) << "CPU Launch Overhead"       << ": " << std::setw(10) << std::right << output.perf.cpu_launch_time_ms << " ms (Info)\n" << std::left;
    file << "--------------------------------------------------------\n";
    file << std::setw(30) << "TOTAL DECODING TIME"       << ": " << std::setw(10) << std::right << output.perf.total_time() << " ms\n";
    file << "========================================================\n";
    return true;
}

std::vector<int> compute_expected_effects(const DecoderInput& input) {
    std::vector<int> effects(input.k, 0);
    for (int i = 0; i < input.k; i++) {
        for (int j = 0; j < input.n; j++) {
            effects[i] ^= (input.L_matrix[i * input.n + j] & input.error_vector[j]);
        }
    }
    return effects;
}

void print_matrix_info(const DecoderInput& input) {
    std::cout << "H: " << input.m << "x" << input.n << ", K: " << input.k << std::endl;
}