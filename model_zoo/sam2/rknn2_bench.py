# On-board RKNN2 (librknnrt) benchmark + numeric check for the SAM 2.1 pair.
# Runs under python3 on the RK3588 board with the private 2.3.0 runtime:
#   LD_LIBRARY_PATH=/home/linaro/rcdl-sam21 python3 rknn2_bench.py <model.rknn> <ref.npz> [repeat]
# ref.npz holds in0..inN (float32 inputs) and out0.. (ORT reference outputs).
import sys, time
import numpy as np
from rknnlite.api import RKNNLite

model, ref_path = sys.argv[1], sys.argv[2]
repeat = int(sys.argv[3]) if len(sys.argv) > 3 else 10
ref = np.load(ref_path)

rk = RKNNLite()
ret = rk.load_rknn(model)
assert ret == 0, f"load_rknn: {ret}"
ret = rk.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
assert ret == 0, f"init_runtime: {ret}"

inputs = []
k = 0
while f"in{k}" in ref:
    a = np.ascontiguousarray(ref[f"in{k}"])
    if a.ndim == 4:
        # rknnlite inference() takes NHWC; the ONNX tensors are NCHW
        a = np.ascontiguousarray(a.transpose(0, 2, 3, 1))
    inputs.append(a)
    k += 1
print(f"{len(inputs)} input(s), repeat {repeat}")

# numeric check (first run)
outs = rk.inference(inputs=inputs)
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
j = 0
while f"out{j}" in ref:
    o = np.asarray(outs[j])
    r = ref[f"out{j}"]
    c_direct = cos(o, r)
    if o.ndim == 4 and o.shape != r.shape:
        # output_optimize=0 returns NHWC data; compare both readings
        o_t = o.transpose(0, 3, 1, 2) if o.shape[1] != r.shape[1] else o
        c_t = cos(o_t, r) if o_t.shape == r.shape else -1.0
        print(f"  out{j} shape {o.shape} vs ref {r.shape}: cos(direct)={c_direct:.6f} cos(NHWC->NCHW)={c_t:.6f}")
    else:
        print(f"  out{j} shape {o.shape} cosine vs ORT: {c_direct:.6f}")
    j += 1

# timing
times = []
for _ in range(repeat):
    t0 = time.perf_counter()
    rk.inference(inputs=inputs)
    times.append((time.perf_counter() - t0) * 1000)
times.sort()
med = times[len(times) // 2]
print(f"median {med:.1f} ms  min {times[0]:.1f}  max {times[-1]:.1f}  over {repeat} runs")
rk.release()
