#ifndef AC_DECODER_H
#define AC_DECODER_H

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <string>
#include <memory>
#include <cfloat>
#include <chrono>

// 常量定义
#define MAX_CLUSTER_ROWS 256
#define MAX_CLUSTER_COLS 768
#define PITCH_WORDS 8
#define MAX_K 64
#define CUDA_THREADS_PER_BLOCK 256
#define CUDA_MAX_BLOCKS 65535

// 性能统计类别分类 
enum class PerfCategory { 
    ALLOC, 
    H2D, 
    D2H, 
    COMPUTE, 
    COMPUTE_BP, 
    COMPUTE_STAGE1, 
    COMPUTE_STAGE2, 
    COMPUTE_STAGE3 
};

// 性能记录
struct PerfRecord {
    float alloc_time_ms = 0.0f;
    float h2d_time_ms = 0.0f;
    float d2h_time_ms = 0.0f;
    float compute_time_ms = 0.0f; // 用于记录通用的计算/初始化(如Memset)时间
    float bp_time_ms = 0.0f;
    float stage1_time_ms = 0.0f;
    float stage2_time_ms = 0.0f;
    float stage3_time_ms = 0.0f;
    float cpu_launch_time_ms = 0.0f;
    
    float total_time() const { 
        return alloc_time_ms + h2d_time_ms + d2h_time_ms + 
               compute_time_ms + bp_time_ms + stage1_time_ms + 
               stage2_time_ms + stage3_time_ms; 
    }
};

// 基于 CUDA Event 的异步 Profiler
class CUDAProfiler {
private:
    struct EventData {
        cudaEvent_t start;
        cudaEvent_t stop;
        PerfCategory cat;
    };
    std::vector<EventData> events;
    float accumulated_cpu_launch_ms = 0.0f;

public:
    ~CUDAProfiler() {
        for (auto& e : events) {
            cudaEventDestroy(e.start);
            cudaEventDestroy(e.stop);
        }
    }

    void add_event(PerfCategory cat, cudaEvent_t start, cudaEvent_t stop, float cpu_ms) {
        events.push_back({start, stop, cat});
        accumulated_cpu_launch_ms += cpu_ms;
    }

    void finalize(PerfRecord& rec) {
        for (auto& e : events) {
            cudaEventSynchronize(e.stop);
            float ms = 0;
            cudaEventElapsedTime(&ms, e.start, e.stop);
            switch (e.cat) {
                case PerfCategory::ALLOC: rec.alloc_time_ms += ms; break;
                case PerfCategory::H2D: rec.h2d_time_ms += ms; break;
                case PerfCategory::D2H: rec.d2h_time_ms += ms; break;
                case PerfCategory::COMPUTE: rec.compute_time_ms += ms; break;
                case PerfCategory::COMPUTE_BP: rec.bp_time_ms += ms; break;
                case PerfCategory::COMPUTE_STAGE1: rec.stage1_time_ms += ms; break;
                case PerfCategory::COMPUTE_STAGE2: rec.stage2_time_ms += ms; break;
                case PerfCategory::COMPUTE_STAGE3: rec.stage3_time_ms += ms; break;
            }
        }
        rec.cpu_launch_time_ms = accumulated_cpu_launch_ms;
    }
};

// RAII 风格的异步计时器 (支持 CPU / GPU 双重计时)
class AsyncTimer {
private:
    CUDAProfiler* profiler;
    PerfCategory cat;
    cudaEvent_t start_event, stop_event;
    std::chrono::time_point<std::chrono::high_resolution_clock> cpu_start;

public:
    AsyncTimer(CUDAProfiler* p, PerfCategory c) : profiler(p), cat(c) {
        if (profiler) {
            cudaEventCreate(&start_event);
            cudaEventCreate(&stop_event);
            
            // 记录 CPU 启动时间
            cpu_start = std::chrono::high_resolution_clock::now();
            // 记录 GPU 开始事件
            cudaEventRecord(start_event, 0);
        }
    }
    ~AsyncTimer() {
        if (profiler) {
            // 记录 GPU 结束事件
            cudaEventRecord(stop_event, 0);
            
            // 记录 CPU 结束时间并计算 Launch 开销
            auto cpu_end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<float, std::milli> cpu_duration = cpu_end - cpu_start;
            
            profiler->add_event(cat, start_event, stop_event, cpu_duration.count());
        }
    }
};

// 解码器配置
struct DecoderConfig {
    int bp_iterations = 9;
    int stage2_K = 100;
    float phys_error_rate = 0.1f;
    int threads_per_block = 256;
    bool verbose = true;
    bool use_bp_first = true;
    
    DecoderConfig(int bp_iters = 9, int k_val = 100, float error_rate = 0.1f, bool use_bp = true)
        : bp_iterations(bp_iters), stage2_K(k_val), phys_error_rate(error_rate), use_bp_first(use_bp) {}
};

// 稀疏矩阵结构 (专用于 BP)
struct SparseMatrix {
    std::vector<int> row_ptr; // CSR
    std::vector<int> col_idx; // CSR
    std::vector<int> col_ptr; // CSC
    std::vector<int> row_idx; // CSC
};

// 解码器输入
struct DecoderInput {
    std::vector<int> H_dense;
    std::vector<int> sigma;
    std::vector<int> L_matrix;
    std::vector<float> epsilon;
    std::vector<int> error_vector;
    int m = 0, n = 0, k = 0;
    
    bool validate() const {
        if (m <= 0 || n <= 0 || k <= 0) return false;
        if (H_dense.size() != (size_t)(m * n)) return false;
        if (sigma.size() != (size_t)m) return false;
        if (L_matrix.size() != (size_t)(k * n)) return false;
        if (epsilon.size() != (size_t)n) return false;
        if (error_vector.size() != (size_t)n) return false;
        return true;
    }
};

// 解码器输出
struct DecoderOutput {
    std::vector<int> decoded_logical_effects;
    std::vector<int> expected_logical_effects;
    bool decoding_success = false;
    std::string status_message;
    int num_pivots = 0;
    int num_clusters = 0;
    int num_ambiguous_clusters = 0;
    bool bp_converged = false;
    int bp_iterations_used = 0;
    PerfRecord perf;
};

// ======================================================================
// 内存池设计
// ======================================================================
class CUDAMemoryManager {
private:
    void* pool_ptr = nullptr;
    size_t current_offset = 0;
    size_t total_capacity; 
    CUDAProfiler* profiler;

public:
    CUDAMemoryManager(CUDAProfiler* p = nullptr, size_t pool_size_mb = 128) : profiler(p) {
        total_capacity = pool_size_mb * 1024 * 1024;
        
        AsyncTimer t(profiler, PerfCategory::ALLOC);
        cudaError_t err = cudaMalloc(&pool_ptr, total_capacity);
        if (err != cudaSuccess) throw std::runtime_error("Arena cudaMalloc failed.");
    }
    
    ~CUDAMemoryManager() { 
        if (pool_ptr) cudaFree(pool_ptr); 
    }
    
    template<typename T>
    T* allocate(size_t count, const std::string& name = "") {
        size_t bytes = count * sizeof(T);
        
        size_t remainder = bytes % 256;//256字节对齐
        if (remainder != 0) bytes += (256 - remainder); 
        
        if (current_offset + bytes > total_capacity) {
            throw std::runtime_error("Arena Memory Exhausted!");
        }
        
        void* ptr = (char*)pool_ptr + current_offset;
        current_offset += bytes;
        
        return static_cast<T*>(ptr);
    }
    
    template<typename T>
    T* allocate_and_copy(const std::vector<T>& host_data, const std::string& name = "") {
        T* device_ptr = allocate<T>(host_data.size(), name);
        AsyncTimer t(profiler, PerfCategory::H2D);
        cudaError_t err = cudaMemcpy(device_ptr, host_data.data(), host_data.size() * sizeof(T), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) throw std::runtime_error("CUDA H2D copy failed.");
        return device_ptr;
    }

    template<typename T>
    void copy_to_host(T* device_ptr, std::vector<T>& host_data) {
        AsyncTimer t(profiler, PerfCategory::D2H);
        cudaError_t err = cudaMemcpy(host_data.data(), device_ptr, host_data.size() * sizeof(T), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) throw std::runtime_error("CUDA D2H copy failed.");
    }
    
    void set_to_zero(void* ptr, size_t size) {
        AsyncTimer t(profiler, PerfCategory::COMPUTE); 
        cudaMemset(ptr, 0, size);
    }
    
    void set_to_value(void* ptr, int value, size_t size) {
        AsyncTimer t(profiler, PerfCategory::COMPUTE);
        cudaMemset(ptr, value, size);
    }
};

DecoderOutput ac_decode(const DecoderInput& input, const DecoderConfig& config);
bool read_input_file(const std::string& filename, DecoderInput& input);
bool write_output_file(const std::string& filename, const DecoderOutput& output);
std::vector<int> compute_expected_effects(const DecoderInput& input);
void print_matrix_info(const DecoderInput& input);
SparseMatrix dense_to_sparse(const std::vector<int>& H_dense, int m, int n);

#define CUDA_CHECK(call) \
    do { cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err)); \
        } \
    } while(0)

#endif // AC_DECODER_H