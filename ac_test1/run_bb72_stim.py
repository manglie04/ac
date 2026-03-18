import stim
import numpy as np
import subprocess
import os
import sys
import time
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
    "90": BBCodeParams("[[90,8,10]]", 15, 3, [(9,0),(0,1),(0,2)],[(0,0),(2,0),(7,0)], 10),
    "144": BBCodeParams("[[144,12,12]]", 12, 6, [(3,0),(0,1),(0,2)],[(0,3),(1,0),(2,0)], 12),
    "288": BBCodeParams("[[288,12,18]]", 12, 12,[(3,0),(0,2),(0,7)], [(0,3),(1,0),(2,0)], 18)
}

# ========================================================
# 1. 基础工具函数
# ========================================================
def row_reduce(mat):
    M = mat.astype(np.int8).copy()
    rows, cols = M.shape
    pivots =[]
    rank = 0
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
    basis =[]
    curr_rank = rank_hz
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
                new_r, new_c = (r + x) % l, (c + y) % m
                mat[i, new_r * m + new_c] ^= 1
        return mat
    A, B = poly_to_matrix(a_poly), poly_to_matrix(b_poly)
    return np.hstack([A, B]), np.hstack([B.T, A.T])

def build_circuit_and_matrices(HZ, LZ, rounds, p):
    m_check, n_data = HZ.shape
    k_log, _ = LZ.shape
    circuit = stim.Circuit()
    circuit.append("R", range(n_data))
    
    for r in range(rounds):
        circuit.append("X_ERROR", range(n_data), p)
        for i in range(m_check):
            t =[stim.target_z(int(q)) for q in np.where(HZ[i])[0]]
            mpp_args =[]
            for target in t:
                mpp_args.append(target)
                mpp_args.append(stim.target_combiner())
            if mpp_args: mpp_args.pop()
            circuit.append("MPP", mpp_args, p)
            
        for i in range(m_check):
            rec = [stim.target_rec(-m_check + i)]
            if r > 0: rec.append(stim.target_rec(-2*m_check + i))
            circuit.append("DETECTOR", rec)
            
    circuit.append("X_ERROR", range(n_data), p)
    circuit.append("M", range(n_data))
    
    for i in range(m_check):
        t =[stim.target_rec(-n_data + int(q)) for q in np.where(HZ[i])[0]]
        t.append(stim.target_rec(-n_data - m_check + i))
        circuit.append("DETECTOR", t)
        
    for i in range(k_log):
        t =[stim.target_rec(-n_data + int(q)) for q in np.where(LZ[i])[0]]
        if t: circuit.append("OBSERVABLE_INCLUDE", t, i)
        
    dem = circuit.detector_error_model(decompose_errors=False)
    
    err_cols = {}
    for item in dem:
        if item.type == 'error':
            p_val = item.args_copy()[0]
            dets, logs = [],[]
            for t in item.targets_copy():
                if t.is_relative_detector_id(): dets.append(t.val)
                elif t.is_logical_observable_id(): logs.append(t.val)
            key = (tuple(sorted(dets)), tuple(sorted(logs)))
            if key in err_cols:
                p_old = err_cols[key]
                err_cols[key] = p_old * (1 - p_val) + p_val * (1 - p_old)
            else:
                err_cols[key] = p_val
                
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

# ========================================================
# 3. 增强型时间解析器 (修复了双冒号带来的切割 Bug)
# ========================================================
def parse_timings(filename):
    timings = {}
    if not os.path.exists(filename): return timings
    
    # 精确映射字典
    key_map = {
        "Memory Allocation (ALLOC)": "Memory Allocation (ALLOC)",
        "Host to Device (H2D)": "Host to Device (H2D)",
        "Device to Host (D2H)": "Device to Host (D2H)",
        "Compute: BP Phase": "Compute: BP Phase",
        "Compute: AC Stage 1": "Compute: AC Stage 1",
        "Compute: AC Stage 2": "Compute: AC Stage 2",
        "Compute: AC Stage 3": "Compute: AC Stage 3",
        "Compute: Others/Memset": "Compute: Others/Memset",
        "TOTAL DECODING TIME": "TOTAL DECODING TIME",
        "CPU Launch Overhead": "CPU Launch Overhead"
    }
    
    with open(filename, 'r') as f:
        for line in f:
            for key_str, dict_key in key_map.items():
                # 直接判断关键词是否在这一行里
                if key_str in line:
                    # 用最后一个冒号分割，拿最后一块（也就是包含数字的那一块）
                    val_part = line.split(":")[-1].strip()
                    # 剥离掉 ms 和 (Info) 标签，安全转换为浮点数
                    val_str = val_part.replace("ms", "").replace("(Info)", "").replace("Only", "").strip()
                    try:
                        timings[dict_key] = float(val_str)
                    except ValueError:
                        pass
    return timings

# ========================================================
# 4. 驱动 CUDA 解码器
# ========================================================
def run_cuda_decoder(H, L, eps, sigma, bin_path, bp_iters, stage2_k):
    m, n = H.shape
    k = L.shape[0]
    
    with open("data/test_input.txt", "w") as f:
        f.write(f"{m} {n} {k}\n")
        for r in H: f.write(" ".join(map(str, r)) + "\n")
        f.write(" ".join(map(str, sigma)) + "\n")
        f.write(" ".join(["0"]*n) + "\n") # 占位符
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
    
    current_timings = parse_timings(output_file)
    return np.array(decoded if decoded else [0]*k, dtype=np.int8), current_timings

# ========================================================
# 5. 主程序
# ========================================================
def main():
    os.makedirs("data", exist_ok=True)
    bin_path = "ac_decoder.exe" if sys.platform == "win32" else "./ac_decoder"
    if not os.path.exists(bin_path):
        print("❌ 找不到可执行文件！")
        return

    # === 参数配置 ===
    TARGET_CODE = "72"    # 选择测试的码 "72", "90", "144", "288"
    P_LIST = [0.004,0.008,0.012,0.016,0.02]      # 物理错误率扫描列表
    NUM_SHOTS = 1000       # 采样测试次数 (科研建议调大到10000)
    BP_ITERS = 9          # BP 最大迭代次数
    STAGE2_K = 100         # Stage 2 K 值
    # ================

    cfg = BB_CODES[TARGET_CODE]
    print(f"🚀 深度性能测试: {cfg.name} (Rounds={cfg.rounds}) | BP={BP_ITERS} | K={STAGE2_K}")
    
    HX, HZ = generate_bb_matrices(cfg.l, cfg.m, cfg.a_poly, cfg.b_poly)
    L_Z = get_logical_z(HX, HZ)

    for p in P_LIST:
        print(f"\n🔵 p = {p} | 正在采集数据...")
        H_dem, L_dem, eps, circuit = build_circuit_and_matrices(HZ, L_Z, cfg.rounds, p)
        sampler = circuit.compile_detector_sampler()
        sigma_samples, true_flips = sampler.sample(NUM_SHOTS, separate_observables=True)
        
        fails = 0
        total_stats = defaultdict(float)
        valid_count = 0
        
        for i in range(NUM_SHOTS):
            decoded, timings = run_cuda_decoder(
                H_dem, L_dem, eps, sigma_samples[i].astype(np.int8), 
                bin_path, BP_ITERS, STAGE2_K
            )
            
            if not np.array_equal(decoded, true_flips[i].astype(np.int8)):
                fails += 1
            
            # 【重要】跳过第 0 次热身，只统计后面的准确数据
            if i > 0 and timings: 
                valid_count += 1
                for k, v in timings.items():
                    total_stats[k] += v

            if (i+1) % 20 == 0:
                sys.stdout.write(f"\r   进度: {i+1}/{NUM_SHOTS}")
                sys.stdout.flush()
        
        ler_total = fails / NUM_SHOTS
        ler_per_round = ler_total / cfg.rounds
        
        print("\n\n" + "="*95)
        print(f"📊 详细性能剖析 (p={p}, Code={cfg.name})")
        print(f"   每轮逻辑错误率 (LER/round) : {ler_per_round:.2e}  (总错误数: {fails}/{NUM_SHOTS})")
        print("-" * 95)
        
        print(f"{'Kernel / Operation':<30} | {'Total/Shot (ms)':<20} | {'Time/Round (us)':<20}")
        print("-" * 95)
        
        # 严格按照你输出文件的顺序和 Key 匹配打印
        detailed_keys =[
            "Memory Allocation (ALLOC)",
            "Host to Device (H2D)", 
            "Device to Host (D2H)",
            "Compute: BP Phase",
            "Compute: AC Stage 1",
            "Compute: AC Stage 2",
            "Compute: AC Stage 3",
            "Compute: Others/Memset",
            "TOTAL DECODING TIME",
            "CPU Launch Overhead"
        ]
        
        for key in detailed_keys:
            if key in total_stats:
                avg_ms = total_stats[key] / valid_count
                avg_round_us = (avg_ms * 1000) / cfg.rounds
                print(f"{key:<30} | {avg_ms:>12.4f} ms       | {avg_round_us:>12.2f} us")
            else:
                print(f"{key:<30} | {'N/A':>12} ms       | {'N/A':>12} us")
        
        print("="*95)

if __name__ == "__main__":
    main()