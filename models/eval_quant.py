# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Quality cost of int8: cross-entropy on held-out text, float model vs int8 model (golden runtime = same bits as TPU).
   uv run models/eval_quant.py [windows=64]"""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import gpt
from sim.runtime import GoldenRuntime

n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
P, cfg, vocab = gpt.load_float()
text = open(os.path.join(ROOT, "models", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
split = int(0.9 * len(text))
S = gpt.calibrate(P, cfg, text[:split], vocab)
stoi = {c: i for i, c in enumerate(vocab)}
val = np.array([stoi[c] for c in text[split:]])
q = gpt.QuantGPT(P, cfg, vocab, S, GoldenRuntime())
B = cfg["block"]
rng = np.random.default_rng(0)


def ce(logits, tgt):
    z = logits.astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(-1)) - z[np.arange(len(tgt)), tgt]))


lf, lq, agree = [], [], []
for _ in range(n):
    i = int(rng.integers(0, len(val) - B - 1))
    x, y = val[i:i + B], val[i + 1:i + B + 1]
    a = gpt.float_forward(P, cfg, x)
    b = q.prefill(x, all_logits=True)
    lf.append(ce(a, y)); lq.append(ce(b, y)); agree.append(np.mean(a.argmax(-1) == b.argmax(-1)))
print(f"val loss  float {np.mean(lf):.4f}  int8 {np.mean(lq):.4f}  (+{np.mean(lq) - np.mean(lf):.4f})  "
      f"top-1 agreement {np.mean(agree):.1%}  over {n}x{B} chars")
json.dump(dict(float_loss=float(np.mean(lf)), int8_loss=float(np.mean(lq)), top1_agree=float(np.mean(agree)),
               windows=n, chars=B), open(os.path.join(ROOT, "models", "eval.json"), "w"), indent=1)
