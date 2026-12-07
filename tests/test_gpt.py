# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""GPT on TPU vs GPT on golden model: every matmul checked bit-for-bit, generated text must be identical.
   uv run tests/test_gpt.py [tokens]"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import gpt
from sim.device import Device
from sim.runtime import GoldenRuntime, TPURuntime

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
P, cfg, vocab = gpt.load_float()
text = open(os.path.join(ROOT, "models", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
S = gpt.calibrate(P, cfg, text[:int(0.9 * len(text))], vocab)
prompt = "ROMEO:\n"

t = time.time()
g = gpt.generate(gpt.QuantGPT(P, cfg, vocab, S, GoldenRuntime()), prompt, n, seed=7)
tg = time.time() - t
dev = Device(16)
t = time.time()
m = gpt.QuantGPT(P, cfg, vocab, S, TPURuntime(dev, check=True))
c0 = dev.stats["cycles"]
o = gpt.generate(m, prompt, n, seed=7)
tt = time.time() - t
print(repr(g))
print(repr(o))
print(f"golden {tg:.1f}s, tpu {tt:.1f}s, tpu cycles {dev.stats['cycles'] - c0}")
print("IDENTICAL" if g == o else "DIFFERENT")
sys.exit(0 if g == o else 1)
