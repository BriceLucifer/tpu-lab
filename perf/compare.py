# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Array size study: measured on the RTL (8x8 / 16x16 / 32x32 builds) + analytic model with a DRAM bandwidth cap.
   uv run perf/compare.py            (builds missing libraries with ./build.sh N)
Writes perf/results.json."""
import json
import os
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import gpt
from sim.device import Device
from sim.runtime import TPURuntime

MHZ = 150
DDR_BYTES_PER_CYCLE = 1.6e9 / (MHZ * 1e6)   # ~1.6 GB/s usable DDR3 on an Artix-7 board -> ~10.7 B/cycle

P, cfg, vocab = gpt.load_float()
text = open(os.path.join(ROOT, "models", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
S = gpt.calibrate(P, cfg, text[:int(0.9 * len(text))], vocab)
stoi = {c: i for i, c in enumerate(vocab)}
ctx = np.array([stoi[c] for c in text[-300:-300 + 128]])


def analytic(N, M, K, Nout, bw=None):
    """cycles for one GEMM: every tile needs N cycles to stream weights (or N*N/bw if DRAM-limited)
    and M cycles to stream activations; the two overlap (double buffering)."""
    tiles = -(-K // N) * -(-Nout // N)
    load = N if bw is None else max(N, N * N / bw)
    return tiles * max(M, load + 3) + 2 * N + 8


def model_gemms(M, T):
    C, H = cfg["n_embd"], cfg["n_head"]
    hd = C // H
    g = []
    for _ in range(cfg["n_layer"]):
        g += [(M, C, 3 * C), (M, C, C), (M, C, 4 * C), (M, 4 * C, C)]
        g += [(M, hd, T), (M, T, hd)] * H
    g.append((M, C, len(vocab)))
    return g


res = []
for N in (8, 16, 32):
    try:
        dev = Device(N)
    except FileNotFoundError:
        subprocess.run([os.path.join(ROOT, "build.sh"), str(N)], check=True)
        dev = Device(N)
    rt = TPURuntime(dev)
    m = gpt.QuantGPT(P, cfg, vocab, S, rt)
    c0, k0 = dev.stats["cycles"], rt.macs
    m.prefill(ctx)                                   # 128 tokens in one batch (M = 128)
    pre_c, pre_m = dev.stats["cycles"] - c0, rt.macs - k0
    c0, k0 = dev.stats["cycles"], rt.macs
    for t in ctx[:16]:
        m.forward(np.array([t]))                     # 16 decode steps, T = 129..144
    dec_c, dec_m = (dev.stats["cycles"] - c0) / 16, (rt.macs - k0) / 16
    r = dict(N=N, macs_per_cycle=N * N,
             prefill_cycles=pre_c, prefill_util=pre_m / (pre_c * N * N),
             decode_cycles=dec_c, decode_util=dec_m / (dec_c * N * N),
             decode_tok_s=MHZ * 1e6 / dec_c, prefill_tok_s=MHZ * 1e6 * 128 / pre_c,
             model_decode=sum(analytic(N, *g) for g in model_gemms(1, 136)),
             model_prefill=sum(analytic(N, *g) for g in model_gemms(128, 128)),
             model_decode_ddr=sum(analytic(N, *g, DDR_BYTES_PER_CYCLE) for g in model_gemms(1, 136)),
             model_prefill_ddr=sum(analytic(N, *g, DDR_BYTES_PER_CYCLE) for g in model_gemms(128, 128)))
    res.append(r)
    print(f"N={N:2d}  {N*N:5d} MAC/cyc | prefill 128 tok: {pre_c/1e3:7.0f}k cyc, util {r['prefill_util']:5.1%}, "
          f"{r['prefill_tok_s']:7.0f} tok/s | decode: {dec_c/1e3:5.0f}k cyc/tok, util {r['decode_util']:5.1%}, "
          f"{r['decode_tok_s']:5.0f} tok/s @{MHZ}MHz | model: dec {r['model_decode']/1e3:.0f}k "
          f"(DDR-capped {r['model_decode_ddr']/1e3:.0f}k), pre {r['model_prefill']/1e3:.0f}k "
          f"(DDR-capped {r['model_prefill_ddr']/1e3:.0f}k)")
    del m, rt, dev

json.dump(dict(mhz=MHZ, ddr_bytes_per_cycle=DDR_BYTES_PER_CYCLE, results=res),
          open(os.path.join(ROOT, "perf", "results.json"), "w"), indent=1)
