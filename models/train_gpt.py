# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy"]
# ///
"""Train a character-level GPT on Tiny Shakespeare.  uv run models/train_gpt.py [steps]
Writes models/gpt_float.npz (weights, config, vocab).  ReLU FFN so the TPU's ACT unit can fuse it."""
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = dict(n_layer=6, n_head=4, n_embd=256, block=256, dropout=0.1)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
BATCH, LR = 64, 1.5e-3

text = open(os.path.join(HERE, "data", "tinyshakespeare.txt"), encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data))
train, val = data[:n], data[n:]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(1337)


def batch(split):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - CFG["block"] - 1, (BATCH,))
    x = torch.stack([d[i:i + CFG["block"]] for i in ix])
    y = torch.stack([d[i + 1:i + 1 + CFG["block"]] for i in ix])
    return x.to(dev), y.to(dev)


class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        d = c["n_embd"]
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.fc1, s.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        s.h, s.drop = c["n_head"], nn.Dropout(c["dropout"])

    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=CFG["dropout"] if s.training else 0)
        x = x + s.drop(s.proj(a.transpose(1, 2).reshape(B, T, C)))
        return x + s.drop(s.fc2(F.relu(s.fc1(s.ln2(x)))))


class GPT(nn.Module):
    def __init__(s, c, V):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, c["n_embd"]), nn.Embedding(c["block"], c["n_embd"])
        s.blocks = nn.ModuleList(Block(c) for _ in range(c["n_layer"]))
        s.ln_f, s.head = nn.LayerNorm(c["n_embd"]), nn.Linear(c["n_embd"], V)
        s.drop = nn.Dropout(c["dropout"])

    def forward(s, idx, tgt=None):
        x = s.drop(s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device)))
        for b in s.blocks:
            x = b(x)
        logits = s.head(s.ln_f(x))
        loss = None if tgt is None else F.cross_entropy(logits.view(-1, logits.shape[-1]), tgt.view(-1))
        return logits, loss


model = GPT(CFG, len(chars)).to(dev)
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device={dev}  steps={STEPS}")
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.1)


@torch.no_grad()
def evaluate():
    model.eval()
    out = {}
    for sp in ("train", "val"):
        out[sp] = sum(model(*batch(sp))[1].item() for _ in range(20)) / 20
    model.train()
    return out


t0 = time.time()
for step in range(STEPS + 1):
    lr = LR * min(1, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))
    for g in opt.param_groups:
        g["lr"] = lr
    if step % 500 == 0 or step == STEPS:
        e = evaluate()
        print(f"step {step:5d}  train {e['train']:.3f}  val {e['val']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    if step == STEPS:
        break
    _, loss = model(*batch("train"))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
np.savez(os.path.join(HERE, "gpt_float.npz"), **sd, __cfg=np.array(repr(CFG)), __vocab=np.array("".join(chars)))
print("saved models/gpt_float.npz")
