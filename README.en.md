# Mini TPU

[中文](README.md) · **English**

[![test](https://github.com/BriceLucifer/tpu-lab/actions/workflows/test.yml/badge.svg)](https://github.com/BriceLucifer/tpu-lab/actions/workflows/test.yml)
[![docs](https://github.com/BriceLucifer/tpu-lab/actions/workflows/pages.yml/badge.svg)](https://bricelucifer.github.io/tpu-lab/)

An int8 systolic-array inference accelerator written in Verilog, modeled on Google's first TPU (Jouppi et al., ISCA 2017). Inference only, no training, just like TPU v1.
It runs in Verilator and executes a self-trained 4.8-million-parameter character-level GPT: every matrix multiply is computed on this "chip",
and the generated text matches a numpy golden model character for character.

```
ROMEO:
A sickness of sweet Isabel, I have not done:
Therefore, if ever were my state and myself,
Then let it made me so, cannot strike it.

CAMILLO:
I will be bries to seek a lip of men
```
<sub>Output of `uv run demo.py -n 500 -s 3`; every character was computed by the RTL simulation.</sub>

Documentation site (Chinese/English side by side): <https://bricelucifer.github.io/tpu-lab/>  
[Overview](https://bricelucifer.github.io/tpu-lab/) · [How fast](https://bricelucifer.github.io/tpu-lab/reality.html) · [Code vs. the paper](https://bricelucifer.github.io/tpu-lab/paper.html) · [Making of](https://bricelucifer.github.io/tpu-lab/story.html) · [Roadmap](https://bricelucifer.github.io/tpu-lab/roadmap.html)

## Results at a glance

| | |
|---|---|
| Matrix unit | 16×16 = 256 int8 multiply-accumulates, weight-stationary, double-buffered weights; 77 GOPS peak at an assumed 150 MHz (about 1/1200 of TPU v1) |
| Correctness | Random matrix multiplies at 4×4 / 8×8 / 16×16 / 32×32 with 0 mismatches; 300 characters of GPT output identical to the golden model |
| Large GEMM | 256×512 × 512×256 at 96.3% array utilization |
| Quantization cost | Validation loss 1.523 (float) → 1.530 (int8); 96% of next-character predictions agree (64 windows × 256 characters) |
| Token-by-token generation | 410k cycles per character, about 363 characters/s at 150 MHz (assuming host communication is free) |
| Batched prefill | 128 characters per batch, 95% array utilization, about 7,160 characters/s |

**Honestly**: on the same model, an M4 Pro's CPU running PyTorch generates 1,640 characters per second, 4.5× faster. During generation the array spends 95% of its time waiting for weights:
the bottleneck is bandwidth, not compute, the same conclusion the TPU v1 paper reached for its MLPs and LSTMs. Worse, each character currently moves 403 KB between host and chip
(330 KB of it re-sent instructions), so over a UART on a real board it would manage less than one character per second. Details and fixes: [How fast](https://bricelucifer.github.io/tpu-lab/reality.html) and [Roadmap](https://bricelucifer.github.io/tpu-lab/roadmap.html).

How it was built, what the paper taught, why each design choice was made and every pitfall along the way: [Making of](https://bricelucifer.github.io/tpu-lab/story.html).

## Quick start

Requirements: Verilator 5, a C++17 compiler, [uv](https://docs.astral.sh/uv/). macOS or Linux.
Python dependencies are declared in each script's header (PEP 723); uv prepares them automatically and installs nothing system-wide.

```sh
make build      # build the 16×16 version -> build/N16/libtpu.{dylib,so}
make demo       # live Shakespeare-style text, with cycles and utilization in a status bar
make test       # build 4 sizes and run every bit-exact test (about 2 minutes)
```

More demo options:

```sh
uv run demo.py -p "JULIET:" -n 1000 -s 5    # prompt, length, random seed
uv run demo.py --check                      # compare every matrix multiply with the golden model (slower)
```

Trained weights ship in `models/gpt_float.npz`, so no training is needed. To retrain: `uv run models/train_gpt.py 5000` (needs PyTorch; about 17 minutes on an M4 Pro).

## Architecture

```
 Host (Python)
   │  32-bit host bus: instructions, weights, activations and
   │  parameters in; results out
   ▼
 ┌──────────────┐  LOAD_W   ┌────────────────────────────────────────────┐
 │ instruction  │─────────▶ │ weight memory, 8 MB ─16 B/cycle─▶ chain    │
 │ memory       │           └─────────────────────┬──────────────────────┘
 │ + controller │                                 ▼ 16 cycles per tile, then switch banks
 │ (scoreboard) │  MATMUL   ┌────────────────────────────────────────────┐
 └──────┬───────┘  UB ────▶ │ 16×16 systolic array, 2 weight banks/cell  │
        │          256 KB   │ activations enter skewed and flow right,   │
        │            ▲      │ partial sums flow down                     │
        │            │      └─────────────────────┬──────────────────────┘
        │            │                            ▼ column j arrives j cycles late
        │            │      ┌────────────────────────────────────────────┐
        │            │      │ accumulators: 16 cols × 512 rows × int32   │
        │            │ ACT  └─────────────────────┬──────────────────────┘
        │            │                            ▼
        │            │      ┌────────────────────────────────────────────┐
        └────────────┴──────┤ activation unit: + bias, × M, rounding     │
                            │ shift, ReLU, clamp to int8 → back to UB    │
                            └────────────────────────────────────────────┘
```

**Instructions** (64-bit: `op[63:60] flags[59:56] f1[55:36] f2[35:24] f3[23:12] f4[11:0]`)

| Instruction | Fields | What it does |
|---|---|---|
| `LOAD_W` | dram | Shift a 16×16 weight tile into the array, then switch it into the idle bank (non-blocking, overlaps compute) |
| `MATMUL` | ub, rows, acc, accumulate | Stream one unified-buffer row per cycle through the array; write or accumulate into the accumulators |
| `ACT` | acc, rows, ub, pram, relu | Requantize to int8 and write back to the unified buffer |
| `HALT` | | Wait for every unit to drain, then stop |

**Number format**: weights and activations are symmetric int8; products accumulate in int32; requantization is
`out = clamp(relu?(((acc + bias) × M + 2^(s−1)) >> s), −128, 127)`, with M a 31-bit fixed-point multiplier and a separate M and s per column.
The rules are defined in `golden/golden.py` and the hardware matches them bit for bit.

**How the model runs**: every matrix multiply is on the TPU, including attention's q·Kᵀ and p·V (the KV cache lives in weight memory and is used as weights).
The first FFN layer's ReLU and requantization happen in the activation unit, and the result stays in the unified buffer to feed the second layer directly.
Embedding, LayerNorm, softmax, residual adds and sampling run on the host.

A module-by-module comparison with the paper, with code line numbers: [Code vs. the paper](https://bricelucifer.github.io/tpu-lab/paper.html).

## How it is verified

- `tests/test_gemm.py`: random shapes (including single rows, odd sizes and many tiles) and extreme values (−128, 127), with int32 and int8 outputs, compared bit for bit against the golden model.
  Two bugs were deliberately planted in the RTL during development (wrong weight bank, missing sign extension); this test caught both.
- `tests/test_gpt.py`: with the same prompt and seed, the GPT generates on both the TPU and the golden model, every matrix multiply is compared, and the final text must be identical;
  300 characters cross one context-window reset.
- The RTL builds with `-Wall` and no warnings.
- `.github/workflows/test.yml` builds and runs the tests on every push.

## Commands

| Command | What it does |
|---|---|
| `make build` / `make all-sizes` | Build 16×16 / all four sizes |
| `make test` | Every bit-exact test |
| `make demo` | The demo |
| `make perf` | Re-measure every performance number and refresh the site data (needs PyTorch) |
| `make docs-data` | Regenerate `docs/data.js` from existing measurements only |
| `make clean` | Delete `build/` |
| `./build.sh N` | Build the N×N version (N = 4, 8, 16, 32) |

Individual measurement scripts: `perf/compare.py` (three array sizes measured plus a performance model), `perf/tpu_profile.py` (roofline, per-character cycle breakdown, host traffic),
`perf/mac_baseline.py` (the same model on this machine's CPU/GPU), `models/eval_quant.py` (int8 vs. float quality).

## Layout

| Path | Contents |
|---|---|
| `rtl/pe.v` | Processing element: two weight banks, weight shift chain, multiply-accumulate |
| `rtl/systolic.v` | N×N array and input skew |
| `rtl/accum.v` | Accumulators (independent per column, read-modify-write with bypass) |
| `rtl/act.v` | Activation unit (four-stage requantization pipeline) |
| `rtl/tpu.v` | Top level: memories, controller, weight loader, feeder, host bus |
| `sim/tpu_capi.cpp` | Wraps the Verilator model as a shared library with a C interface |
| `sim/device.py` | Python driver: read and write each memory over the host bus, start runs, read performance counters |
| `sim/runtime.py` | Runtime: upload weights, allocate buffers, compile and run matrix multiplies; TPU and golden back ends |
| `compiler/isa.py`, `compiler/gemm.py` | Instruction encoding; tiling any matrix multiply into per-tile instructions |
| `golden/golden.py` | Bit-exact integer reference |
| `models/` | Training (`train_gpt.py`), quantization and inference (`gpt.py`), weights, training data |
| `perf/` | Performance model, measurement scripts and results (JSON) |
| `tests/` | Bit-exact tests |
| `docs/` | Documentation site (static HTML, Chinese/English, data from `docs/data.js`) |
| `PLAN.md` | Design plan, progress and the revised roadmap (Chinese) |

## Deploying the site

`.github/workflows/pages.yml` publishes `docs/` to GitHub Pages (<https://bricelucifer.github.io/tpu-lab/>) on every push to `main`.
In a fork, the first time, set Settings → Pages → Source to "GitHub Actions". The site is fully static, so opening `docs/index.html` in a browser works too; the switch at the top right shows Chinese, English, or both side by side.

## Next steps

In order of measured bottleneck: cut host traffic first (one instruction per whole matrix multiply), then raise utilization (multiple streams, deeper weight prefetch),
then move fewer weight bytes (int4), then on-chip LayerNorm/softmax, an FPGA, and GPT-2 small. See the [Roadmap](https://bricelucifer.github.io/tpu-lab/roadmap.html) and section 10 of `PLAN.md`.

## References

This project implements only TPU v1's inference architecture: int8 multiplies, int32 accumulation, a weight-stationary systolic array and host-issued instructions. Training (bfloat16, backpropagation, optimizers) arrived with TPU v2 and is out of scope.

**What this project implements: TPU v1**

- N. P. Jouppi, C. Young, N. Patil, D. Patterson, et al. "In-Datacenter Performance Analysis of a Tensor Processing Unit." ISCA 2017, pp. 1–12. [link](https://arxiv.org/abs/1704.04760)  
  The blueprint for the whole architecture: matrix unit, weight FIFO, unified buffer, accumulators, activation pipeline, CISC instructions, roofline analysis. The "Code vs. the paper" page compares against it module by module.

**Systolic arrays and dataflow**

- H. T. Kung. "Why Systolic Architectures?" IEEE Computer 15(1), pp. 37–46, 1982. [link](https://doi.org/10.1109/MC.1982.1653825)  
  The original systolic idea: data pulses rhythmically between neighboring cells, read once and used many times.
- Y.-H. Chen, J. Emer, V. Sze. "Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks." ISCA 2016. [link](https://doi.org/10.1109/ISCA.2016.40)  
  Source of the dataflow taxonomy, including "weight stationary".
- V. Sze, Y.-H. Chen, T.-J. Yang, J. Emer. "Efficient Processing of Deep Neural Networks: A Tutorial and Survey." Proceedings of the IEEE 105(12), pp. 2295–2329, 2017; book of the same name, Morgan & Claypool, 2020. [link](https://arxiv.org/abs/1703.09039)  
  The standard tutorial on neural-network accelerators.

**Quantization and performance analysis**

- B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." CVPR 2018. [link](https://arxiv.org/abs/1712.05877)  
  Symmetric int8 quantization and the "fixed-point multiplier + rounding shift" requantization implemented in golden/golden.py and rtl/act.v.
- S. Williams, A. Waterman, D. Patterson. "Roofline: An Insightful Visual Performance Model for Multicore Architectures." Communications of the ACM 52(4), pp. 65–76, 2009. [link](https://doi.org/10.1145/1498765.1498785)  
  The roofline model behind the chart on the "How fast" page (the TPU v1 paper uses it too).

**The model it runs**

- A. Vaswani et al. "Attention Is All You Need." NeurIPS 2017. [link](https://arxiv.org/abs/1706.03762)  
  The Transformer architecture.
- A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever. "Language Models are Unsupervised Multitask Learners." OpenAI, 2019. [link](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)  
  GPT-2; this project's GPT is a tiny character-level version of it, and GPT-2 small is roadmap stage R6's target.
- A. Karpathy. char-rnn (Tiny Shakespeare dataset) and nanoGPT. [link](https://github.com/karpathy/nanoGPT)  
  Source of the training data; nanoGPT's validation loss on the same data (~1.47) is the reference point.

**Out of scope: how later TPUs added training**

- N. P. Jouppi, D. H. Yoon, G. Kurian, S. Li, N. Patil, J. Laudon, C. Young, D. Patterson. "A Domain-Specific Supercomputer for Training Deep Neural Networks." Communications of the ACM 63(7), pp. 67–78, 2020. [link](https://doi.org/10.1145/3360307)  
  TPU v2/v3: bfloat16 matrix units, high-bandwidth memory, vector units; training starts with this generation.
- T. Norrie, N. Patil, D. H. Yoon, G. Kurian, S. Li, J. Laudon, C. Young, N. Jouppi, D. Patterson. "The Design Process for Google's Training Chips: TPUv2 and TPUv3." IEEE Micro 41(2), 2021. [link](https://doi.org/10.1109/MM.2021.3058217)  
  What changed when an inference chip became a training chip.
- D. Kalamkar et al. "A Study of BFLOAT16 for Deep Learning Training." arXiv:1905.12322, 2019. [link](https://arxiv.org/abs/1905.12322)  
  Why training uses bfloat16 rather than int8.
- N. P. Jouppi et al. "Ten Lessons From Three Generations Shaped Google's TPUv4i." ISCA 2021. [link](https://doi.org/10.1109/ISCA52012.2021.00010)  
  Lessons from three TPU generations; worth reading next to this project's "How fast" findings.

**Open-source reference designs**

- H. Genc et al. "Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration." DAC 2021. [link](https://arxiv.org/abs/1911.09925)  
  Berkeley's systolic-array generator, the open-source design closest to this one.
- NVIDIA Deep Learning Accelerator (NVDLA). [link](https://nvdla.org/)  
  NVIDIA's open-source inference accelerator.
- Verilator. [link](https://www.veripool.org/verilator/)  
  The RTL simulator used here.
