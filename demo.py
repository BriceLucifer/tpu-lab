# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Live demo: a 4.8M-parameter char-GPT writing Shakespeare, every matmul on the simulated 16x16 TPU.

    uv run demo.py                       # 600 characters after "ROMEO:"
    uv run demo.py -p "JULIET:" -n 1000 -s 3
    uv run demo.py --check               # also verify every TPU matmul against the golden model (slower)
"""
import argparse
import os
import shutil
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from models import gpt
from sim.device import Device
from sim.runtime import TPURuntime

ap = argparse.ArgumentParser()
ap.add_argument("-p", "--prompt", default="ROMEO:\n")
ap.add_argument("-n", "--tokens", type=int, default=600)
ap.add_argument("-s", "--seed", type=int, default=1)
ap.add_argument("-t", "--temperature", type=float, default=0.8)
ap.add_argument("--mhz", type=float, default=150.0, help="clock for the projected FPGA speed")
ap.add_argument("--check", action="store_true")
args = ap.parse_args()
prompt = args.prompt.replace("\\n", "\n")

DIM, BOLD, CYAN, YEL, RST = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"
tty = sys.stdout.isatty()

P, cfg, vocab = gpt.load_float()
text = open(os.path.join(ROOT, "models", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
S = gpt.calibrate(P, cfg, text[:int(0.9 * len(text))], vocab)
dev = Device(16)
rt = TPURuntime(dev, check=args.check)
t_load = time.time()
model = gpt.QuantGPT(P, cfg, vocab, S, rt)
nparam = sum(v.size for k, v in P.items() if k.endswith("weight") and "ln" not in k)

print(f"{BOLD}mini TPU{RST}  16x16 int8 systolic array (256 MAC/cycle), weight-stationary, double-buffered weights")
print(f"          UB 256 KB · accumulators 16x512 int32 · weight DRAM 8 MB @ 16 B/cycle")
print(f"{BOLD}model{RST}     char-GPT {cfg['n_layer']} layers · d={cfg['n_embd']} · {cfg['n_head']} heads · "
      f"ctx {cfg['block']} · {nparam / 1e6:.2f}M int8 weights (uploaded in {time.time() - t_load:.1f}s)")
print(f"{DIM}every matmul (QKV, attention, projection, FFN, LM head) runs on the Verilated RTL"
      f"{' and is checked against the golden model' if args.check else ''}{RST}\n")

rows = shutil.get_terminal_size((100, 30)).lines
if tty:
    sys.stdout.write(f"\033[1;{rows - 2}r\033[{rows - 2};1H")   # scroll region above a 2-line status bar

st = dict(tok=0, t0=time.time(), c0=dev.stats["cycles"], r0=dev.stats["rows"], last_c=dev.stats["cycles"],
          tok_cycles=[])


def status():
    if not tty:
        return
    cyc = dev.stats["cycles"] - st["c0"]
    el = time.time() - st["t0"]
    cpt = np.median(st["tok_cycles"][-50:]) if st["tok_cycles"] else 0
    util = (rt.macs / (cyc * 256)) if cyc else 0
    line1 = (f" tokens {st['tok']:4d} │ {cpt / 1e3:6.0f}k cycles/token │ array util {util:5.1%} │ "
             f"sim {cyc / max(el, 1e-9) / 1e6:4.1f} Mcycles/s = {st['tok'] / max(el, 1e-9):4.1f} tok/s")
    line2 = (f" at {args.mhz:.0f} MHz on an FPGA: {args.mhz * 1e6 / cpt if cpt else 0:6.0f} tokens/s"
             f" │ total {cyc / 1e6:7.1f}M cycles, {rt.macs / 1e9:6.2f} GMAC")
    sys.stdout.write(f"\0337\033[{rows - 1};1H\033[2K{CYAN}{line1}{RST}\033[{rows};1H\033[2K{DIM}{line2}{RST}\0338")
    sys.stdout.flush()


def on_token(ch):
    c = dev.stats["cycles"]
    st["tok_cycles"].append(c - st["last_c"])
    st["last_c"] = c
    st["tok"] += 1
    sys.stdout.write(ch)
    if st["tok"] % 3 == 0 or ch == "\n":
        status()
    sys.stdout.flush()


sys.stdout.write(f"{YEL}{prompt}{RST}")
sys.stdout.flush()
try:
    gpt.generate(model, prompt, args.tokens, seed=args.seed, temperature=args.temperature, on_token=on_token)
finally:
    status()
    if tty:
        sys.stdout.write(f"\033[r\033[{rows};1H\n")
cyc = dev.stats["cycles"] - st["c0"]
cpt = np.median(st["tok_cycles"])
print(f"\n{BOLD}{st['tok']} tokens{RST}: {cyc / 1e6:.1f}M TPU cycles, median {cpt / 1e3:.0f}k cycles/token "
      f"→ {args.mhz * 1e6 / cpt:.0f} tokens/s at {args.mhz:.0f} MHz;  array utilization {rt.macs / (cyc * 256):.1%}"
      f"{'  · all matmuls bit-exact vs golden' if args.check else ''}")
