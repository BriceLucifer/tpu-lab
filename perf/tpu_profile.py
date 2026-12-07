# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Where does the mini TPU spend its time?   uv run perf/tpu_profile.py  -> perf/tpu_profile.json
  1. roofline: one transformer block's four linear layers at batch M = 1..256 (measured on the RTL)
  2. one decoded token at context 128: cycles per operation
  3. host-bus traffic per decoded token (what a real board must move over UART / USB / PCIe)"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import gpt
from sim import device as D
from sim.device import Device
from sim.runtime import TPURuntime

MHZ, N = 150, 16
P, cfg, vocab = gpt.load_float()
text = open(os.path.join(ROOT, "models", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
S = gpt.calibrate(P, cfg, text[:int(0.9 * len(text))], vocab)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 1. roofline sweep
dev = Device(N)
rt = TPURuntime(dev)
C = cfg["n_embd"]
layers = {n: rt.weight(gpt.quant_w(P[f"blocks.0.{n}.weight"])[0]) for n in ("qkv", "proj", "fc1", "fc2")}
q = rt.qparams(np.zeros(4 * C), np.full(4 * C, 1 << 30), np.full(4 * C, 38))
wbytes = sum(w.K * w.Nout for w in layers.values())
roof = []
for M in (1, 2, 4, 8, 16, 32, 64, 128):
    rt.reset_ub()
    c0, m0 = dev.stats["cycles"], rt.macs
    x = rt.put(rng.integers(-127, 128, (M, C)).astype(np.int8))
    rt.gemm(x, layers["qkv"], cache=False)
    rt.gemm(x, layers["proj"], cache=False)
    h = rt.gemm(x, layers["fc1"], q, relu=True, cache=False)
    rt.gemm(h, layers["fc2"], cache=False)
    cyc, macs = dev.stats["cycles"] - c0, rt.macs - m0
    roof.append(dict(M=M, cycles=cyc, macs=macs, intensity=macs / wbytes,
                     gops=2 * macs / cyc * MHZ / 1e3, util=macs / (cyc * N * N)))
    print(f"M={M:4d}  {cyc:8d} cycles  {macs / wbytes:6.1f} MAC/weight-byte  "
          f"{2 * macs / cyc * MHZ / 1e3:6.1f} GOPS  util {macs / (cyc * N * N):5.1%}")
del rt, dev

# ---------------------------------------------------------------- 2+3. one decoded token
dev = Device(N)
traffic = {}
orig_w, orig_r = Device._w, Device._r
names = {D.SEL_IMEM: "instructions", D.SEL_DRAM: "KV cache writes", D.SEL_UB: "activations", D.SEL_ACC: "accumulator reads"}


def w_count(self, sel, addr, words):
    k = names.get(sel, "other") + (" in" if sel != D.SEL_DRAM else "")
    traffic[k] = traffic.get(k, 0) + 4 * np.asarray(words).size
    return orig_w(self, sel, addr, words)


def r_count(self, sel, addr, n):
    k = names.get(sel, "other") + " out"
    traffic[k] = traffic.get(k, 0) + 4 * n
    return orig_r(self, sel, addr, n)


rt = TPURuntime(dev)
m = gpt.QuantGPT(P, cfg, vocab, S, rt)
tag = {}
for l, d in enumerate(m.layers):
    for n in ("qkv", "proj", "fc1", "fc2"):
        tag[id(d[n][0])] = n
    for w in d["K"]:
        tag[id(w)] = "attention q·K"
    for w in d["V"]:
        tag[id(w)] = "attention p·V"
tag[id(m.head[0])] = "head"
per_op = {}
orig_gemm = TPURuntime.gemm


def gemm_count(self, x, w, *a, **k):
    c0 = self.dev.stats["cycles"]
    r = orig_gemm(self, x, w, *a, **k)
    t = tag.get(id(w), "?")
    per_op[t] = per_op.get(t, 0) + self.dev.stats["cycles"] - c0
    return r


stoi = {c: i for i, c in enumerate(vocab)}
m.prefill(np.array([stoi[c] for c in text[:128]]))
TPURuntime.gemm, Device._w, Device._r = gemm_count, w_count, r_count
NT = 8
for t in text[128:128 + NT]:
    m.forward(np.array([stoi[t]]))
TPURuntime.gemm, Device._w, Device._r = orig_gemm, orig_w, orig_r
per_op = {k: v / NT for k, v in per_op.items()}
traffic = {k: v / NT for k, v in traffic.items()}
tot = sum(per_op.values())
print(f"\ndecode token at context ~{128 + NT // 2}: {tot / 1e3:.0f}k cycles")
for k, v in sorted(per_op.items(), key=lambda kv: -kv[1]):
    print(f"  {k:16s} {v / 1e3:7.1f}k  {v / tot:5.1%}")
tb = sum(traffic.values())
print(f"host bus per token: {tb / 1e3:.1f} KB")
for k, v in sorted(traffic.items(), key=lambda kv: -kv[1]):
    print(f"  {k:24s} {v / 1e3:7.1f} KB")

json.dump(dict(mhz=MHZ, N=N, weight_bytes_block=wbytes, roofline=roof, decode_cycles=tot, per_op=per_op,
               host_bytes=traffic), open(os.path.join(ROOT, "perf", "tpu_profile.json"), "w"), indent=1)
