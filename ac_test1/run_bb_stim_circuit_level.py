import stim
import numpy as np
import subprocess
import os
import sys
from dataclasses import dataclass
from collections import defaultdict

# ========================================================
# 配置类：定义不同 BB 码的参数
# ========================================================
@dataclass
class BBCodeParams:
    name: str
    l: int
    m: int
    a_poly: list
    b_poly: list
    rounds: int 

BB_CODES = {
    "72": BBCodeParams("[[72,12,6]]", 6, 6,[(3,0),(0,1),(0,2)], [(0,3),(1,0),(2,0)], 6),
    "90": BBCodeParams("[[90,8,10]]", 15, 3,[(9,0),(0,1),(0,2)],[(0,0),(2,0),(7,0)], 10),
    "108": BBCodeParams("[[108,8,10]]", 9, 6,[(3,0),(0,1),(0,2)],[(0,3),(1,0),(2,0)], 10),
    "144": BBCodeParams("[[144,12,12]]", 12, 6,[(3,0),(0,1),(0,2)],[(0,3),(1,0),(2,0)], 12),
    "288": BBCodeParams("[[288,12,18]]", 12, 12,[(3,0),(0,2),(0,7)],[(0,3),(1,0),(2,0)], 18)
}

def row_reduce(mat):
    M = mat.astype(np.int8).copy()
    rows, cols = M.shape
    pivots, rank =[], 0
    for c in range(cols):
        pivot_row = -1
        for r in range(rank, rows):
            if M[r, c] == 1:
                pivot_row = r
                break
        if pivot_row != -1:
            if pivot_row != rank: M[[rank, pivot_row]] = M[[pivot_row, rank]]
            for i in range(rows):
                if i != rank and M[i, c] == 1: M[i] ^= M[rank]
            pivots.append(c)
            rank += 1
    return M, pivots, rank

def get_logical_z(HX, HZ):
    M_hx, pivots_hx, _ = row_reduce(HX)
    cols = HX.shape[1]
    free_vars =[j for j in range(cols) if j not in pivots_hx]
    ker_HX =[]
    for free in free_vars:
        vec = np.zeros(cols, dtype=np.int8)
        vec[free] = 1
        for r, pivot in enumerate(pivots_hx):
            if pivot < free: vec[pivot] = M_hx[r, free]
        ker_HX.append(vec)
    ker_HX = np.array(ker_HX) if len(ker_HX) > 0 else np.zeros((0, cols), dtype=np.int8)
    
    M_hz, _, rank_hz = row_reduce(HZ)
    M_comb = np.zeros((rank_hz + len(ker_HX), cols), dtype=np.int8)
    M_comb[:rank_hz] = M_hz[:rank_hz]
    basis, curr_rank =[], rank_hz
    for vec in ker_HX:
        temp = vec.copy()
        for r in range(curr_rank):
            pivs = np.nonzero(M_comb[r])[0]
            if len(pivs) > 0 and temp[pivs[0]] == 1: temp ^= M_comb[r]
        if np.any(temp):
            basis.append(vec)
            M_comb[curr_rank] = temp
            curr_rank += 1
    return np.array(basis, dtype=np.int8)

def generate_bb_matrices(l, m, a_poly, b_poly):
    def poly_to_matrix(poly):
        n = l * m
        mat = np.zeros((n, n), dtype=np.int8)
        for x, y in poly:
            for i in range(n):
                r, c = i // m, i % m
                mat[i, ((r + x) % l) * m + ((c + y) % m)] ^= 1
        return mat
    A, B = poly_to_matrix(a_poly), poly_to_matrix(b_poly)
    return np.hstack([A, B]), np.hstack([B.T, A.T])

def apply_shift(idx, term, l_dim, m_dim, forward=True):
    u, v = term
    r, c = idx // m_dim, idx % m_dim
    if forward:
        return ((r + u) % l_dim) * m_dim + ((c + v) % m_dim)
    else:
        return ((r - u) % l_dim) * m_dim + ((c - v) % m_dim)

# ========================================================
# 完美提取 DX 解码矩阵的电路构建
# ========================================================
def build_circuit_level_dx_matrix(cfg: BBCodeParams, rounds: int, p: float):
    circuit = stim.Circuit()
    l_dim, m_dim = cfg.l, cfg.m
    a_poly, b_poly = cfg.a_poly, cfg.b_poly
    N_half = l_dim * m_dim
    
    q_L = list(range(0, N_half))
    q_R = list(range(N_half, 2*N_half))
    q_X = list(range(2*N_half, 3*N_half))
    q_Z = list(range(3*N_half, 4*N_half))
    ALL_QUBITS = set(range(4*N_half))

    circuit.append("R", q_L + q_R + q_Z)
    if p > 0: 
        circuit.append("X_ERROR", q_L + q_R, p)
        circuit.append("X_ERROR", q_Z, p)

    for cycle in range(rounds):
        is_last = (cycle == rounds - 1)
        
        for r_idx in range(1, 9):
            active = set()
            cnot_pairs =[]
            
            if r_idx == 1:
                circuit.append("RX", q_X)
                if p > 0: circuit.append("Z_ERROR", q_X, p)
                active.update(q_X)
                for i in range(N_half):
                    r_q, z_q = q_R[apply_shift(i, a_poly[0], l_dim, m_dim, False)], q_Z[i]
                    cnot_pairs.extend([r_q, z_q])
                    active.update([r_q, z_q])
            elif r_idx == 2:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_L[apply_shift(i, a_poly[1], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_R[apply_shift(i, a_poly[2], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_L[apply_shift(i, a_poly[1], l_dim, m_dim, True)],
                                   q_R[apply_shift(i, a_poly[2], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 3:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_R[apply_shift(i, b_poly[1], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_L[apply_shift(i, b_poly[0], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_R[apply_shift(i, b_poly[1], l_dim, m_dim, True)],
                                   q_L[apply_shift(i, b_poly[0], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 4:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_R[apply_shift(i, b_poly[0], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_L[apply_shift(i, b_poly[1], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_R[apply_shift(i, b_poly[0], l_dim, m_dim, True)],
                                   q_L[apply_shift(i, b_poly[1], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 5:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_R[apply_shift(i, b_poly[2], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_L[apply_shift(i, b_poly[2], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_R[apply_shift(i, b_poly[2], l_dim, m_dim, True)],
                                   q_L[apply_shift(i, b_poly[2], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 6:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_L[apply_shift(i, a_poly[0], l_dim, m_dim, True)]])
                    cnot_pairs.extend([q_R[apply_shift(i, a_poly[1], l_dim, m_dim, False)], q_Z[i]])
                    active.update([q_X[i], q_L[apply_shift(i, a_poly[0], l_dim, m_dim, True)],
                                   q_R[apply_shift(i, a_poly[1], l_dim, m_dim, False)], q_Z[i]])
            elif r_idx == 7:
                for i in range(N_half):
                    cnot_pairs.extend([q_X[i], q_L[apply_shift(i, a_poly[2], l_dim, m_dim, True)]])
                    active.update([q_X[i], q_L[apply_shift(i, a_poly[2], l_dim, m_dim, True)]])
            elif r_idx == 8:
                active.update(q_X)
                if not is_last: active.update(q_Z)

            if cnot_pairs:
                circuit.append("CNOT", cnot_pairs)
                if p > 0: circuit.append("DEPOLARIZE2", cnot_pairs, p)
                
            idle = list(ALL_QUBITS - active)
            if idle and p > 0:
                circuit.append("DEPOLARIZE1", idle, p)
                
            # 只有 Z 测量产生 Detector
            if r_idx == 7:
                if p > 0: circuit.append("X_ERROR", q_Z, p)
                circuit.append("MZ", q_Z)
                for i in range(N_half):
                    if cycle == 0:
                        circuit.append("DETECTOR",[stim.target_rec(-N_half + i)])
                    else:
                        circuit.append("DETECTOR",[stim.target_rec(-N_half + i), stim.target_rec(-3 * N_half + i)])
                        
            elif r_idx == 8:
                if p > 0: circuit.append("Z_ERROR", q_X, p)
                circuit.append("MX", q_X)
                
                if not is_last:
                    circuit.append("R", q_Z)
                    if p > 0: circuit.append("X_ERROR", q_Z, p)

    if p > 0: circuit.append("X_ERROR", q_L + q_R, p) 
    circuit.append("MZ", q_L + q_R)
    
    for i in range(N_half):
        targets =[]
        for term in b_poly:
            targets.append(stim.target_rec(-2*N_half + apply_shift(i, term, l_dim, m_dim, False)))
        for term in a_poly:
            targets.append(stim.target_rec(-N_half + apply_shift(i, term, l_dim, m_dim, False)))
        targets.append(stim.target_rec(-4*N_half + i))
        circuit.append("DETECTOR", targets)
        
    HX, HZ = generate_bb_matrices(l_dim, m_dim, a_poly, b_poly)
    LZ = get_logical_z(HX, HZ) 
    for log_idx, log_Z in enumerate(LZ):
        targets = []
        for j in range(2 * N_half):
            if log_Z[j] == 1:
                if j < N_half: targets.append(stim.target_rec(-2*N_half + j))
                else: targets.append(stim.target_rec(-N_half + (j - N_half)))
        if targets:
            circuit.append("OBSERVABLE_INCLUDE", targets, log_idx)
                
    dem = circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    
    # ========================================================
    # 最核心修复：Linearized Noise Model 错误合并 (Bravyi 2024 Sec 6)
    # ========================================================
    det_to_logs = defaultdict(lambda: defaultdict(float))
    for item in dem:
        if item.type == 'error':
            p_val = item.args_copy()[0]
            dets, logs = [],[]
            for t in item.targets_copy():
                if t.is_relative_detector_id(): dets.append(t.val)
                elif t.is_logical_observable_id(): logs.append(t.val)
            dets_tuple = tuple(sorted(dets))
            logs_tuple = tuple(sorted(logs))
            if not dets_tuple: # 忽略不触发任何探测器的隐藏错误
                continue
                
            # 概率累加公式：P(A|B) = P(A) + P(B) - P(A)P(B)
            P_curr = det_to_logs[dets_tuple][logs_tuple]
            det_to_logs[dets_tuple][logs_tuple] = P_curr * (1 - p_val) + p_val * (1 - P_curr)

    err_cols = {}
    for dets, logs_dict in det_to_logs.items():
        # 选择当前 syndrome 下发生概率最大的 Logical Effect
        best_logs = max(logs_dict.items(), key=lambda x: x[1])[0]
        
        # 计算该探测器组被翻转的总体概率
        p_none = 1.0
        for p_i in logs_dict.values():
            p_none *= (1 - p_i)
        p_total = 1.0 - p_none
        
        err_cols[(dets, best_logs)] = p_total
        
    n_dem = len(err_cols)
    m_dem = dem.num_detectors
    k_dem = dem.num_observables
    H = np.zeros((m_dem, n_dem), dtype=np.int8)
    L = np.zeros((k_dem, n_dem), dtype=np.int8)
    eps = np.zeros(n_dem, dtype=np.float32)
    
    for i, ((dets, logs), p_val) in enumerate(err_cols.items()):
        H[list(dets), i] = 1
        L[list(logs), i] = 1
        eps[i] = p_val
        
    return H, L, eps, circuit

def parse_timings(filename):
    timings = {}
    if not os.path.exists(filename): return timings
    key_map = {
        "Memory Allocation (ALLOC)": "Memory Allocation (ALLOC)",
        "Host to Device (H2D)": "Host to Device (H2D)",
        "Device to Host (D2H)": "Device to Host (D2H)",
        "Compute: BP Phase": "Compute: BP Phase",
        "Compute: AC Stage 1": "Compute: AC Stage 1",
        "Compute: AC Stage 2": "Compute: AC Stage 2",
        "Compute: AC Stage 3": "Compute: AC Stage 3",
        "Compute: Others/Memset": "Compute: Others/Memset",
        "TOTAL DECODING TIME": "TOTAL DECODING TIME"
    }
    with open(filename, 'r') as f:
        for line in f:
            for key_str, dict_key in key_map.items():
                if key_str in line:
                    val_part = line.split(":")[-1].strip()
                    val_str = val_part.replace("ms", "").replace("(Info)", "").replace("Only", "").strip()
                    try: timings[dict_key] = float(val_str)
                    except ValueError: pass
    return timings

def run_cuda_decoder(H, L, eps, sigma, bin_path, bp_iters, stage2_k):
    m, n = H.shape
    k = L.shape[0]
    
    with open("data/test_input.txt", "w") as f:
        f.write(f"{m} {n} {k}\n")
        for r in H: f.write(" ".join(map(str, r)) + "\n")
        f.write(" ".join(map(str, sigma)) + "\n")
        f.write(" ".join(["0"]*n) + "\n")
        for r in L: f.write(" ".join(map(str, r)) + "\n")
        f.write(" ".join(map(str, eps)) + "\n")
        
    cmd =[bin_path, "-i", "data/test_input.txt", "-o", "data/test_output.txt", 
           "-b", str(bp_iters), "-k", str(stage2_k)]
    
    try:
        subprocess.run(cmd, capture_output=True, timeout=600)
    except subprocess.TimeoutError:
        return np.zeros(k, dtype=np.int8), {}

    decoded =[]
    output_file = "data/test_output.txt"
    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            for line in f:
                if line.startswith("Decoded Logical Effects"):
                    parts = line.split(":")[1].strip().split()
                    decoded =[int(x) for x in parts if x.isdigit()]
                    break
    
    return np.array(decoded if decoded else [0]*k, dtype=np.int8), parse_timings(output_file)

def main():
    os.makedirs("data", exist_ok=True)
    bin_path = "ac_decoder.exe" if sys.platform == "win32" else "./ac_decoder"
    if not os.path.exists(bin_path):
        print(" 找不到可执行文件！请先编译 ac_decoder")
        return

    # === 配置区 ===
    TARGET_CODE = "144"             # 支持 "72", "90", "108", "144", "288"
    P_LIST = [0.003]               # 物理去极化错误率扫描
    NUM_SHOTS = 100                # 测试采样次数 
    BP_ITERS = 9                   # BP 迭代次数
    STAGE2_K = 100                 # 因为矩阵列去重变稀疏，恢复合理的K值 
    # ==================

    cfg = BB_CODES[TARGET_CODE]
    print(f" 线性去极化测试: {cfg.name} (Rounds={cfg.rounds}) | BP={BP_ITERS} | K={STAGE2_K}")

    for p in P_LIST:
        print(f"\n p = {p} | 正在由 Stim 提取完美的 Dx 矩阵...")
        H_dem, L_dem, eps, circuit = build_circuit_level_dx_matrix(cfg, cfg.rounds, p)
    
        print(f"    [验证] DX 矩阵规模: M(行) = {H_dem.shape[0]}, N(唯一错误列) = {H_dem.shape[1]}")
        if TARGET_CODE == "72":
            print(f"      (提示: 72码6轮预期精确行数为 252！)")
        
        sampler = circuit.compile_detector_sampler()
        sigma_samples, true_flips = sampler.sample(NUM_SHOTS, separate_observables=True)
        
        fails, valid_count = 0, 0
        total_stats = defaultdict(float)
        
        print("   开始 C++ 极速并行解码...")
        for i in range(NUM_SHOTS):
            decoded, timings = run_cuda_decoder(
                H_dem, L_dem, eps, sigma_samples[i].astype(np.int8), 
                bin_path, BP_ITERS, STAGE2_K
            )
            
            if not np.array_equal(decoded, true_flips[i].astype(np.int8)):
                fails += 1
            
            if i > 0 and timings: 
                valid_count += 1
                for k_time, v_time in timings.items():
                    total_stats[k_time] += v_time

            if (i+1) % 10 == 0:
                sys.stdout.write(f"\r   进度: {i+1}/{NUM_SHOTS}")
                sys.stdout.flush()
        
        ler_total = fails / NUM_SHOTS
        
        print("\n\n" + "="*95)
        print(f" DX 独立解码结果 (p={p}, Code={cfg.name})")
        print(f"   每轮逻辑错误率 (LER/round) : {ler_total / cfg.rounds:.2e}  (错误数: {fails}/{NUM_SHOTS})")
        print("-" * 95)
        
        print(f"{'Kernel / Operation':<30} | {'Total/Shot (ms)':<20} | {'Time/Round (us)':<20}")
        print("-" * 95)
        
        detailed_keys =[
            "Memory Allocation (ALLOC)", "Host to Device (H2D)", "Device to Host (D2H)",
            "Compute: BP Phase", "Compute: AC Stage 1", "Compute: AC Stage 2",
            "Compute: AC Stage 3", "Compute: Others/Memset", "TOTAL DECODING TIME"
        ]
        
        for key in detailed_keys:
            if key in total_stats and valid_count > 0:
                avg_ms = total_stats[key] / valid_count
                avg_round_us = (avg_ms * 1000) / cfg.rounds
                print(f"{key:<30} | {avg_ms:>12.4f} ms       | {avg_round_us:>12.2f} us")
            else:
                print(f"{key:<30} | {'N/A':>12} ms       | {'N/A':>12} us")
        
        print("="*95)

if __name__ == "__main__":
    main()