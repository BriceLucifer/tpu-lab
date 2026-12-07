# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy"]
# ///
"""Baseline: the same char-GPT (float32 weights) on this Mac's CPU and GPU (PyTorch, MPS), with a KV cache.
   uv run perf/mac_baseline.py      -> perf/mac_baseline.json"""
import ast
import json
import os
import platform
import subprocess
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.join(ROOT, "models", "gpt_float.npz"))
cfg = ast.literal_eval(str(z["__cfg"]))
C, H, L, B = cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block"]
hd = C // H
torch.set_grad_enabled(False)


def load(dev):
    return {k: torch.tensor(z[k], device=dev) for k in z.files if not k.startswith("__")}


def ln(x, P, n):
    return torch.nn.functional.layer_norm(x, (C,), P[n + ".weight"], P[n + ".bias"])


def lin(x, P, n):
    return torch.nn.functional.linear(x, P[n + ".weight"], P[n + ".bias"])


def forward(P, idx, pos0, K, V):
    """idx [Bt, T] tokens at positions pos0.. ; K, V caches [L, Bt, H, B, hd] updated in place."""
    Bt, T = idx.shape
    x = P["tok.weight"][idx] + P["pos.weight"][pos0:pos0 + T]
    mask = torch.ones(T, pos0 + T, dtype=torch.bool, device=idx.device).tril(pos0)
    for l in range(L):
        p = f"blocks.{l}."
        q, k, v = lin(ln(x, P, p + "ln1"), P, p + "qkv").split(C, -1)
        q, k, v = (t.view(Bt, T, H, hd).transpose(1, 2) for t in (q, k, v))
        K[l, :, :, pos0:pos0 + T] = k
        V[l, :, :, pos0:pos0 + T] = v
        a = torch.nn.functional.scaled_dot_product_attention(q, K[l, :, :, :pos0 + T], V[l, :, :, :pos0 + T], attn_mask=mask)
        x = x + lin(a.transpose(1, 2).reshape(Bt, T, C), P, p + "proj")
        x = x + lin(torch.relu(lin(ln(x, P, p + "ln2"), P, p + "fc1")), P, p + "fc2")
    return lin(ln(x[:, -1], P, "ln_f"), P, "head")


def bench(dev, batch, mode):
    P = load(dev)
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    K = torch.zeros(L, batch, H, B, hd, device=dev)
    V = torch.zeros_like(K)
    idx = torch.randint(0, 60, (batch, B), device=dev)
    if mode == "prefill":
        for _ in range(3):
            forward(P, idx, 0, K, V)
        sync()
        n, t = 10, time.perf_counter()
        for _ in range(n):
            forward(P, idx, 0, K, V)
        sync()
        return n * batch * B / (time.perf_counter() - t)
    forward(P, idx[:, :128], 0, K, V)
    for i in range(10):
        forward(P, idx[:, i:i + 1], 128 + i, K, V)
    sync()
    n, t = 100, time.perf_counter()
    for i in range(n):
        forward(P, idx[:, i:i + 1], 128 + (i % 100), K, V).argmax(-1)
    sync()
    return n * batch / (time.perf_counter() - t)


chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
res = dict(chip=chip or platform.processor(), torch=torch.__version__, threads=torch.get_num_threads(), rows=[])
for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
    for mode, batch in [("decode", 1), ("decode", 64), ("prefill", 1), ("prefill", 16)]:
        r = bench(dev, batch, mode)
        res["rows"].append(dict(device=dev, mode=mode, batch=batch, tok_s=r))
        print(f"{dev:4s} {mode:8s} batch {batch:3d}: {r:10.0f} tokens/s", flush=True)
json.dump(res, open(os.path.join(ROOT, "perf", "mac_baseline.json"), "w"), indent=1)
