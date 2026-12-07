# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Random GEMM tests: TPU simulation vs golden model, bit for bit.   uv run tests/test_gemm.py [N] [count]"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from golden import golden
from sim.device import Device
from sim.runtime import TPURuntime

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 300
rng = np.random.default_rng(1)


def rand_i8(shape, mode):
    if mode == 0:
        return rng.integers(-128, 128, shape, dtype=np.int64).astype(np.int8)
    if mode == 1:   # extremes only
        return rng.choice(np.array([-128, -127, -1, 0, 1, 126, 127], np.int8), shape)
    return rng.integers(-3, 4, shape).astype(np.int8)


dev = Device(N)
errors = 0
t0 = time.time()
for it in range(COUNT):
    rt = TPURuntime(dev)            # fresh allocators; device memory is simply overwritten
    M = int(rng.choice([1, 2, 3, N - 1, N, N + 1, 37, 64, 200]))
    K = int(rng.integers(1, 6 * N))
    Nout = int(rng.integers(1, 6 * N))
    mode = it % 3
    A, W = rand_i8((M, K), mode), rand_i8((K, Nout), mode)
    w = rt.weight(W)
    x = rt.put(A)
    if it % 2 == 0:
        got = rt.gemm(x, w, cache=False)
        ref = golden.matmul(A, W).astype(np.int32)
    else:
        bias = rng.integers(-(1 << 31), 1 << 31, Nout) if mode == 1 else rng.integers(-5000, 5000, Nout)
        mult = rng.integers(1 << 30, 1 << 31, Nout)
        shift = rng.integers(1, 64, Nout) if mode == 1 else rng.integers(8, 40, Nout)
        relu = bool(rng.integers(0, 2))
        q = rt.qparams(bias, mult, shift)
        got = rt.get(rt.gemm(x, w, q, relu, cache=False))
        ref = golden.requant(golden.matmul(A, W), bias, mult, shift, relu)
    if not np.array_equal(got, ref):
        errors += 1
        bad = np.argwhere(got != ref)
        print(f"MISMATCH it={it} M={M} K={K} Nout={Nout} mode={mode} first bad {bad[0]} got {got[tuple(bad[0])]} ref {ref[tuple(bad[0])]}")
        if errors > 5:
            break

# one big GEMM for throughput: 256x512 @ 512x256, int8 out
rt = TPURuntime(dev)
BM, BK, BN = 256, 512, 256
A = rand_i8((BM, BK), 0)
W = rand_i8((BK, BN), 0)
w = rt.weight(W)
q = rt.qparams(np.zeros(BN), np.full(BN, 1 << 30), np.full(BN, 20))
x = rt.put(A)
s0 = dict(dev.stats)
got = rt.get(rt.gemm(x, w, q, False, cache=False))
ref = golden.requant(golden.matmul(A, W), np.zeros(BN), np.full(BN, 1 << 30), np.full(BN, 20))
ok_big = np.array_equal(got, ref)
cyc = dev.stats["cycles"] - s0["cycles"]
macs = BM * BK * BN
print(f"N={N}: {COUNT} random GEMMs, errors={errors}  ({time.time() - t0:.1f}s)")
print(f"{BM}x{BK} @ {BK}x{BN}: {'OK' if ok_big else 'MISMATCH'}  cycles={cyc}  ideal={macs // (N * N)}  "
      f"utilization={macs / (cyc * N * N):.1%}")
sys.exit(1 if errors or not ok_big else 0)
