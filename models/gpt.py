"""Char-GPT inference on the mini TPU.

Every matrix multiplication (QKV, attention scores, attention x V, output projection, both FFN layers, LM head)
runs through a runtime (sim.runtime): on the Verilated TPU or on the bit-exact golden model.
The host does what TPU v1's host also did for non-matmul work here: embeddings, LayerNorm, softmax, residual adds.

Quantization (post-training, static):
  weights        int8, per output column scale
  matmul inputs  int8, per tensor scale calibrated on training text (99.99th percentile of |x|)
  q, k, v        requantized to int8 on the TPU's ACT unit (per-column multiplier / shift)
  FFN hidden     ReLU + requant to int8 on the ACT unit -> stays in the unified buffer for the second FFN matmul
  attention prob int8 = round(p * 127)
"""
import ast
import os
import numpy as np
from golden import golden

HERE = os.path.dirname(os.path.abspath(__file__))
F = np.float32


def load_float(path=os.path.join(HERE, "gpt_float.npz")):
    z = np.load(path)
    P = {k: z[k] for k in z.files if not k.startswith("__")}
    return P, ast.literal_eval(str(z["__cfg"])), str(z["__vocab"])


def layernorm(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + F(1e-5)) * g + b).astype(F)


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(-1, keepdims=True)).astype(F)


# ---------------------------------------------------------------- float reference (also used for calibration)
def float_forward(P, cfg, idx, record=None):
    T = len(idx)
    C, H, L = cfg["n_embd"], cfg["n_head"], cfg["n_layer"]
    hd = C // H
    rec = (lambda k, v: record.setdefault(k, []).append(np.abs(v).ravel())) if record is not None else (lambda k, v: None)
    x = (P["tok.weight"][idx] + P["pos.weight"][:T]).astype(F)
    mask = np.triu(np.full((T, T), -np.inf, F), 1)
    for l in range(L):
        p = f"blocks.{l}."
        h = layernorm(x, P[p + "ln1.weight"], P[p + "ln1.bias"]); rec(f"{l}.ln1", h)
        qkv = h @ P[p + "qkv.weight"].T + P[p + "qkv.bias"]
        q, k, v = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]
        rec(f"{l}.q", q); rec(f"{l}.k", k); rec(f"{l}.v", v)
        o = np.empty((T, C), F)
        for hh in range(H):
            s = slice(hh * hd, (hh + 1) * hd)
            a = softmax(q[:, s] @ k[:, s].T / np.sqrt(hd) + mask)
            o[:, s] = a @ v[:, s]
        rec(f"{l}.att", o)
        x = x + o @ P[p + "proj.weight"].T + P[p + "proj.bias"]
        h = layernorm(x, P[p + "ln2.weight"], P[p + "ln2.bias"]); rec(f"{l}.ln2", h)
        f = np.maximum(h @ P[p + "fc1.weight"].T + P[p + "fc1.bias"], 0); rec(f"{l}.fc1", f)
        x = x + f @ P[p + "fc2.weight"].T + P[p + "fc2.bias"]
    h = layernorm(x, P["ln_f.weight"], P["ln_f.bias"]); rec("lnf", h)
    return h @ P["head.weight"].T + P["head.bias"]


def calibrate(P, cfg, text, vocab, n=8, pct=99.99, seed=0):
    stoi = {c: i for i, c in enumerate(vocab)}
    rng = np.random.default_rng(seed)
    rec = {}
    B = cfg["block"]
    for _ in range(n):
        i = int(rng.integers(0, len(text) - B))
        float_forward(P, cfg, np.array([stoi[c] for c in text[i:i + B]]), rec)
    return {k: float(np.percentile(np.concatenate(v), pct)) / 127 for k, v in rec.items()}


def quant_w(Wt):
    """torch weight [out, in] -> int8 W [in, out], per-column scale [out]."""
    W = Wt.T.astype(np.float64)
    s = np.maximum(np.abs(W).max(0), 1e-12) / 127
    return np.clip(np.round(W / s), -127, 127).astype(np.int8), s


def quant_a(x, s):
    return np.clip(np.round(x / F(s)), -127, 127).astype(np.int8)


def requant_params(s_in, s_w, b, s_out):
    """bias/mult/shift so the ACT unit computes round((acc + bias) * s_in*s_w/s_out)."""
    eff = s_in * s_w / s_out
    ms = [golden.quant_multiplier(e) for e in eff]
    bias = np.round(b / (s_in * s_w)).astype(np.int64)
    return bias, np.array([m for m, _ in ms], np.int64), np.array([s for _, s in ms], np.int64)


# ---------------------------------------------------------------- int8 model on a runtime
class QuantGPT:
    def __init__(self, P, cfg, vocab, scales, rt):
        self.P, self.cfg, self.vocab, self.S, self.rt = P, cfg, vocab, scales, rt
        C, H, L, B = cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block"]
        self.C, self.H, self.L, self.B, self.hd = C, H, L, B, C // H
        S = scales
        self.layers = []
        for l in range(L):
            p = f"blocks.{l}."
            d = {}
            # QKV: int8 out with per-section output scales
            W, sw = quant_w(P[p + "qkv.weight"])
            s_out = np.concatenate([np.full(C, S[f"{l}.q"]), np.full(C, S[f"{l}.k"]), np.full(C, S[f"{l}.v"])])
            d["qkv"] = (rt.weight(W), rt.qparams(*requant_params(S[f"{l}.ln1"], sw, P[p + "qkv.bias"], s_out)))
            W, sw = quant_w(P[p + "proj.weight"]); d["proj"] = (rt.weight(W), sw)
            W, sw = quant_w(P[p + "fc1.weight"])
            d["fc1"] = (rt.weight(W), rt.qparams(*requant_params(S[f"{l}.ln2"], sw, P[p + "fc1.bias"], S[f"{l}.fc1"])))
            W, sw = quant_w(P[p + "fc2.weight"]); d["fc2"] = (rt.weight(W), sw)
            # KV cache lives in weight DRAM: K^T [hd, B] and V [B, hd] per head
            d["K"] = [rt.weight(np.zeros((self.hd, B), np.int8)) for _ in range(H)]
            d["V"] = [rt.weight(np.zeros((B, self.hd), np.int8)) for _ in range(H)]
            self.layers.append(d)
        W, sw = quant_w(P["head.weight"]); self.head = (rt.weight(W), sw)
        self.pos = 0

    def forward(self, idx, all_logits=False):
        """Process tokens idx at positions self.pos.. (prefill if len>1, decode if len==1)."""
        rt, P, S, C, H, hd = self.rt, self.P, self.S, self.C, self.H, self.hd
        M, t0 = len(idx), self.pos
        T = t0 + M
        assert T <= self.B
        x = (P["tok.weight"][idx] + P["pos.weight"][t0:T]).astype(F)
        mask = np.triu(np.full((M, T), -np.inf, F), 1 + t0)
        for l, d in enumerate(self.layers):
            p = f"blocks.{l}."
            # ---- attention
            rt.reset_ub()
            h = layernorm(x, P[p + "ln1.weight"], P[p + "ln1.bias"])
            qkv = rt.get(rt.gemm(rt.put(quant_a(h, S[f"{l}.ln1"])), *d["qkv"]))
            q, k, v = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]
            o = np.empty((M, C), F)
            for hh in range(H):
                s = slice(hh * hd, (hh + 1) * hd)
                rt.update_weight(d["K"][hh], slice(0, hd), slice(t0, T), k[:, s].T)
                rt.update_weight(d["V"][hh], slice(t0, T), slice(0, hd), v[:, s])
                rt.reset_ub()
                sc = rt.gemm(rt.put(q[:, s]), d["K"][hh], ncols=T, cache=False)
                a = softmax(sc.astype(F) * F(S[f"{l}.q"] * S[f"{l}.k"] / np.sqrt(hd)) + mask)
                pv = rt.gemm(rt.put(np.round(a * 127).astype(np.int8)), d["V"][hh], cache=False)
                o[:, s] = pv.astype(F) * F(S[f"{l}.v"] / 127)
            rt.reset_ub()
            w, sw = d["proj"]
            acc = rt.gemm(rt.put(quant_a(o, S[f"{l}.att"])), w)
            x = x + (acc * (S[f"{l}.att"] * sw) + P[p + "proj.bias"]).astype(F)
            # ---- FFN: fc1 + ReLU + requant stay on chip, fc2 reads the hidden layer straight from the UB
            rt.reset_ub()
            h = layernorm(x, P[p + "ln2.weight"], P[p + "ln2.bias"])
            hid = rt.gemm(rt.put(quant_a(h, S[f"{l}.ln2"])), *d["fc1"], relu=True)
            w, sw = d["fc2"]
            acc = rt.gemm(hid, w)
            x = x + (acc * (S[f"{l}.fc1"] * sw) + P[p + "fc2.bias"]).astype(F)
        rt.reset_ub()
        h = layernorm(x if all_logits else x[-1:], P["ln_f.weight"], P["ln_f.bias"])
        w, sw = self.head
        acc = rt.gemm(rt.put(quant_a(h, S["lnf"])), w)
        self.pos = T
        return (acc * (S["lnf"] * sw) + P["head.bias"]).astype(F)

    def prefill(self, idx, chunk=128, all_logits=False):
        self.pos = 0
        outs = [self.forward(idx[i:i + chunk], all_logits) for i in range(0, len(idx), chunk)]
        return np.concatenate(outs) if all_logits else outs[-1]


def sample(logits, rng, temperature=0.8, top_k=20):
    z = logits.astype(np.float64) / temperature
    if top_k:
        kth = np.sort(z)[-top_k]
        z = np.where(z < kth, -np.inf, z)
    p = np.exp(z - z.max())
    p /= p.sum()
    return int(rng.choice(len(p), p=p))


def generate(model, prompt, n, seed=0, temperature=0.8, on_token=None, keep=192):
    """Autoregressive generation with a KV cache. When the context window fills up, the last `keep`
    tokens are re-prefilled (a big batched matmul on the TPU) and decoding continues."""
    stoi = {c: i for i, c in enumerate(model.vocab)}
    rng = np.random.default_rng(seed)
    ctx = [stoi[c] for c in prompt]
    logits = model.prefill(np.array(ctx))
    out = []
    for _ in range(n):
        t = sample(logits[-1], rng, temperature)
        out.append(t)
        ctx.append(t)
        if on_token:
            on_token(model.vocab[t])
        if model.pos >= model.B:
            ctx = ctx[-keep:]
            logits = model.prefill(np.array(ctx))
        else:
            logits = model.forward(np.array([t]))
    return "".join(model.vocab[t] for t in out)
