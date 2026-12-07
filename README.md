# 迷你 TPU

**中文** · [English](README.en.md)

[![test](https://github.com/BriceLucifer/tpu-lab/actions/workflows/test.yml/badge.svg)](https://github.com/BriceLucifer/tpu-lab/actions/workflows/test.yml)
[![docs](https://github.com/BriceLucifer/tpu-lab/actions/workflows/pages.yml/badge.svg)](https://bricelucifer.github.io/tpu-lab/)

参照 Google 第一代 TPU（Jouppi et al., ISCA 2017）用 Verilog 写的 int8 脉动阵列推理加速器。只做推理，不支持训练，和 TPU v1 一样。
在 Verilator 里仿真，跑一个自己训练的 480 万参数字符级 GPT：每一次矩阵乘法都在这块“芯片”上算，
生成的文字和 numpy 黄金模型逐字一致。

```
ROMEO:
A sickness of sweet Isabel, I have not done:
Therefore, if ever were my state and myself,
Then let it made me so, cannot strike it.

CAMILLO:
I will be bries to seek a lip of men
```
<sub>`uv run demo.py -n 500 -s 3` 的输出，每个字符都由 RTL 仿真算出。</sub>

说明网页（中英对照）：<https://bricelucifer.github.io/tpu-lab/>  
[总览](https://bricelucifer.github.io/tpu-lab/) · [有多快](https://bricelucifer.github.io/tpu-lab/reality.html) · [代码对照论文](https://bricelucifer.github.io/tpu-lab/paper.html) · [制作记](https://bricelucifer.github.io/tpu-lab/story.html) · [改进规划](https://bricelucifer.github.io/tpu-lab/roadmap.html)

## 结果一览

| | |
|---|---|
| 矩阵单元 | 16×16 = 256 个 int8 乘加，权重驻留，权重双缓冲；按 150 MHz 估算峰值 77 GOPS（TPU v1 的约 1/1200） |
| 正确性 | 4×4 / 8×8 / 16×16 / 32×32 随机矩阵乘法 0 处不一致；GPT 生成 300 字符和黄金模型完全相同 |
| 大矩阵 | 256×512 × 512×256，阵列利用率 96.3% |
| 量化代价 | 验证集 loss 1.523（float）→ 1.530（int8），下一个字符预测 96% 一致（64 段 × 256 字符） |
| 逐字生成 | 41 万周期/字符，150 MHz 下约 363 字符/秒（假设主机通信不花时间） |
| 批量预填充 | 128 个字符一批，阵列利用率 95%，约 7,160 字符/秒 |

**实话**：同一个模型，M4 Pro 的 CPU 用 PyTorch 每秒生成 1,640 个字符，是它的 4.5 倍。逐字生成时阵列 95% 的时间在等权重，
瓶颈是带宽而不是算力，和 TPU v1 论文里多层感知机、LSTM 的结论一样。更严重的是，现在每个字符要和主机来回传 403 KB
（其中 330 KB 是重发的指令），真上板用 UART 每秒不到 1 个字符。细节和改进办法见 [有多快](https://bricelucifer.github.io/tpu-lab/reality.html) 和 [改进规划](https://bricelucifer.github.io/tpu-lab/roadmap.html)。

怎么做出来的、从论文学到了什么、每个设计为什么这样选、踩过哪些坑，见 [制作记](https://bricelucifer.github.io/tpu-lab/story.html)。

## 快速开始

需要：Verilator 5、C++17 编译器、[uv](https://docs.astral.sh/uv/)。macOS 和 Linux 都可以。
Python 依赖写在各脚本头部（PEP 723），uv 会自动准备，不往系统里装包。

```sh
make build      # 编译 16×16 版本 -> build/N16/libtpu.{dylib,so}
make demo       # 实时生成莎士比亚风格文字，底部状态栏显示周期数和利用率
make test       # 编译 4 种尺寸，跑全部逐位比对测试（约 2 分钟）
```

演示的其他用法：

```sh
uv run demo.py -p "JULIET:" -n 1000 -s 5    # 换提示词、长度、随机种子
uv run demo.py --check                      # 每次矩阵乘法都和黄金模型比对（慢一些）
```

仓库里带了训练好的权重 `models/gpt_float.npz`，不用重新训练。要重新训练：`uv run models/train_gpt.py 5000`（需要 PyTorch，M4 Pro 上约 17 分钟）。

## 架构

```
 主机（Python）
   │  32 位主机总线：写指令、权重、激活值、量化参数；读结果
   ▼
 ┌────────────┐   LOAD_W    ┌─────────────────────────────────────┐
 │ 指令存储     │──────────▶ │ 权重存储 8 MB ──每周期 16 字节──▶ 权重移位链 │
 │ + 控制器     │            └──────────────────┬──────────────────┘
 │ （计分板）   │                               ▼ 16 周期装一块，再整体切换
 └─────┬──────┘   MATMUL   ┌─────────────────────────────────────┐
       │        统一缓冲区 ──▶│ 16×16 脉动阵列（每格两组权重）          │
       │        256 KB      │ 激活值斜着进入、向右流，部分和向下流     │
       │          ▲         └──────────────────┬──────────────────┘
       │          │                            ▼ 第 j 列晚 j 个周期
       │          │         ┌─────────────────────────────────────┐
       │          │         │ 累加器 16 列 × 512 行 × int32（可累加）│
       │          │  ACT    └──────────────────┬──────────────────┘
       └──────────┴─────────┤ 激活单元：+偏置 ×乘数 舍入右移 ReLU 截断 int8 │
```

**指令**（64 位：`op[63:60] flags[59:56] f1[55:36] f2[35:24] f3[23:12] f4[11:0]`）

| 指令 | 字段 | 作用 |
|---|---|---|
| `LOAD_W` | dram | 把一块 16×16 权重移入阵列，再切换到空闲的那组（不阻塞，和计算重叠） |
| `MATMUL` | ub, rows, acc, 累加 | 统一缓冲区每周期送一行进阵列，结果写入或累加到累加器 |
| `ACT` | acc, rows, ub, pram, relu | 重新量化成 int8，写回统一缓冲区 |
| `HALT` | | 等所有部件排空后停机 |

**数字格式**：权重、激活 int8 对称量化；乘加累加到 int32；重新量化
`out = clamp(relu?(((acc + bias) × M + 2^(s−1)) >> s), −128, 127)`，M 是 31 位定点乘数，每列有自己的 M 和 s。
规则定义在 `golden/golden.py`，硬件逐位照做。

**模型怎么跑**：所有矩阵乘法在 TPU 上，包括注意力里的 q·Kᵀ 和 p·V（KV 缓存放在权重存储里，当作权重用）。
FFN 第一层的 ReLU 和重新量化在激活单元里完成，结果留在统一缓冲区直接喂给第二层。
词嵌入、LayerNorm、softmax、残差相加和采样在主机上。

各模块和论文的逐一对照（含代码行号）见 [代码对照论文](https://bricelucifer.github.io/tpu-lab/paper.html)。

## 怎么验证的

- `tests/test_gemm.py`：随机形状（含 1 行、奇数尺寸、跨多个分块）和极值（−128、127），int32 和 int8 两种输出，和黄金模型逐位比对。
  开发时故意往 RTL 里埋过两个 bug（选错权重组、漏掉符号扩展），这个测试都能抓出来。
- `tests/test_gpt.py`：同一个提示词和随机种子，GPT 分别在 TPU 和黄金模型上生成，每次矩阵乘法都比对，最后文字必须完全相同；
  300 个字符会跨过一次上下文窗口重置。
- RTL 用 `-Wall` 编译没有警告。
- `.github/workflows/test.yml` 在每次推送时编译并跑测试。

## 常用命令

| 命令 | 作用 |
|---|---|
| `make build` / `make all-sizes` | 编译 16×16 / 全部四种尺寸 |
| `make test` | 全部逐位测试 |
| `make demo` | 演示 |
| `make perf` | 重新测量全部性能数据并更新网页数据（需要 PyTorch） |
| `make docs-data` | 只从已有测量结果重新生成 `docs/data.js` |
| `make clean` | 删除 `build/` |
| `./build.sh N` | 编译 N×N 版本（N = 4、8、16、32） |

单独的测量脚本：`perf/compare.py`（三种阵列尺寸实测 + 性能模型）、`perf/tpu_profile.py`（屋顶线、每个字符的周期分布、主机通信量）、
`perf/mac_baseline.py`（同一模型在本机 CPU/GPU 上的速度）、`models/eval_quant.py`（int8 和 float 的质量对比）。

## 目录

| 路径 | 内容 |
|---|---|
| `rtl/pe.v` | 处理单元：两组权重、权重移位链、乘加 |
| `rtl/systolic.v` | N×N 阵列和输入错开 |
| `rtl/accum.v` | 累加器（每列独立，读-改-写带旁路） |
| `rtl/act.v` | 激活单元（四级流水的重新量化） |
| `rtl/tpu.v` | 顶层：各存储、控制器、权重装载、送数、主机总线 |
| `sim/tpu_capi.cpp` | 把 Verilator 模型包成 C 接口的共享库 |
| `sim/device.py` | Python 驱动：通过主机总线读写各存储、启动运行、读性能计数器 |
| `sim/runtime.py` | 运行时：上传权重、分配缓冲区、编译并运行矩阵乘法；TPU 和黄金模型两种后端 |
| `compiler/isa.py`、`compiler/gemm.py` | 指令编码；把任意尺寸的矩阵乘法拆成分块指令 |
| `golden/golden.py` | 逐位精确的整数参考实现 |
| `models/` | 训练（`train_gpt.py`）、量化和推理（`gpt.py`）、权重、训练数据 |
| `perf/` | 性能模型、测量脚本和测量结果（JSON） |
| `tests/` | 逐位比对测试 |
| `docs/` | 说明网页（静态 HTML，中英对照，数据来自 `docs/data.js`） |
| `PLAN.md` | 设计计划、进度和修订后的规划 |

## 说明网页的部署

`.github/workflows/pages.yml` 会在推送到 `main` 时把 `docs/` 发布到 GitHub Pages（<https://bricelucifer.github.io/tpu-lab/>）。
fork 之后第一次需要在仓库的 Settings → Pages → Source 选 “GitHub Actions”。网页是纯静态的，本地直接用浏览器打开 `docs/index.html` 也能看；右上角可以切换中文、English 和中英对照。

## 下一步

按实测瓶颈排的顺序：先砍主机通信（一条指令做整个矩阵乘法），再提高利用率（多路并发、更深的权重预取），
再减少权重搬运（int4），然后是片上 LayerNorm/softmax、上 FPGA、GPT-2 small。详见 [改进规划](https://bricelucifer.github.io/tpu-lab/roadmap.html) 和 `PLAN.md` 第 10 节。

## 参考文献和数据

本项目只实现 TPU v1 的推理架构：int8 乘法、int32 累加、权重驻留的脉动阵列、由主机送指令。训练（bfloat16、反向传播、优化器）是 TPU v2 才有的能力，不在范围内。

**本项目实现的对象：TPU v1**

- N. P. Jouppi, C. Young, N. Patil, D. Patterson, et al. “In-Datacenter Performance Analysis of a Tensor Processing Unit.” ISCA 2017, pp. 1–12. [链接](https://arxiv.org/abs/1704.04760)  
  整个架构的蓝本：矩阵单元、权重 FIFO、统一缓冲区、累加器、激活流水线、CISC 指令、屋顶线分析。网页“代码对照论文”逐模块对照的就是这篇。

**脉动阵列和数据流**

- H. T. Kung. “Why Systolic Architectures?” IEEE Computer 15(1), pp. 37–46, 1982. [链接](https://doi.org/10.1109/MC.1982.1653825)  
  脉动阵列的原始思路：数据在相邻单元间有节奏地流动，一次读取多次使用。
- Y.-H. Chen, J. Emer, V. Sze. “Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks.” ISCA 2016. [链接](https://doi.org/10.1109/ISCA.2016.40)  
  “权重驻留（weight stationary）”等数据流分类的出处。
- V. Sze, Y.-H. Chen, T.-J. Yang, J. Emer. “Efficient Processing of Deep Neural Networks: A Tutorial and Survey.” Proceedings of the IEEE 105(12), pp. 2295–2329, 2017；同名教材，Morgan & Claypool, 2020。 [链接](https://arxiv.org/abs/1703.09039)  
  神经网络加速器的系统教材。

**量化和性能分析**

- B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko. “Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.” CVPR 2018. [链接](https://arxiv.org/abs/1712.05877)  
  int8 对称量化和“定点乘数 + 舍入右移”的重新量化方法，golden/golden.py 和 rtl/act.v 照此实现。
- S. Williams, A. Waterman, D. Patterson. “Roofline: An Insightful Visual Performance Model for Multicore Architectures.” Communications of the ACM 52(4), pp. 65–76, 2009. [链接](https://doi.org/10.1145/1498765.1498785)  
  屋顶线模型，网页“有多快”的屋顶线图用的就是它（TPU v1 论文也用它分析）。

**跑的模型**

- A. Vaswani et al. “Attention Is All You Need.” NeurIPS 2017. [链接](https://arxiv.org/abs/1706.03762)  
  Transformer 结构。
- A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever. “Language Models are Unsupervised Multitask Learners.” OpenAI, 2019. [链接](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)  
  GPT-2，本项目的 GPT 是它的极小字符级版本；规划 R6 的目标模型。
- A. Karpathy. char-rnn（Tiny Shakespeare 数据集）与 nanoGPT。 [链接](https://github.com/karpathy/nanoGPT)  
  训练数据来源；nanoGPT 在同一数据上的验证集 loss（约 1.47）作为对照。

**范围之外：TPU 后来怎么支持训练**

- N. P. Jouppi, D. H. Yoon, G. Kurian, S. Li, N. Patil, J. Laudon, C. Young, D. Patterson. “A Domain-Specific Supercomputer for Training Deep Neural Networks.” Communications of the ACM 63(7), pp. 67–78, 2020. [链接](https://doi.org/10.1145/3360307)  
  TPU v2/v3：bfloat16 矩阵单元、高带宽内存、向量单元，训练能力从这一代开始。
- T. Norrie, N. Patil, D. H. Yoon, G. Kurian, S. Li, J. Laudon, C. Young, N. Jouppi, D. Patterson. “The Design Process for Google's Training Chips: TPUv2 and TPUv3.” IEEE Micro 41(2), 2021. [链接](https://doi.org/10.1109/MM.2021.3058217)  
  从推理芯片改成训练芯片时改了什么。
- D. Kalamkar et al. “A Study of BFLOAT16 for Deep Learning Training.” arXiv:1905.12322, 2019. [链接](https://arxiv.org/abs/1905.12322)  
  为什么训练用 bfloat16 而不是 int8。
- N. P. Jouppi et al. “Ten Lessons From Three Generations Shaped Google's TPUv4i.” ISCA 2021. [链接](https://doi.org/10.1109/ISCA52012.2021.00010)  
  三代 TPU 的经验总结，可以对照本项目的“残酷”结论读。

**开源参考实现**

- H. Genc et al. “Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration.” DAC 2021. [链接](https://arxiv.org/abs/1911.09925)  
  Berkeley 的脉动阵列生成器，结构和本项目最接近的开源实现。
- NVIDIA Deep Learning Accelerator（NVDLA）。 [链接](https://nvdla.org/)  
  NVIDIA 开源的推理加速器。
- Verilator。 [链接](https://www.veripool.org/verilator/)  
  本项目的 RTL 仿真器。
