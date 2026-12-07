# 迷你 TPU：设计计划

目标：参照 Google 第一代 TPU 的架构（int8 脉动阵列 + 统一缓冲区 + 累加器 + 激活单元 + 大指令），做一个能在中端 FPGA 上运行的缩小版神经网络加速器。先在 Verilator 仿真里跑通手写数字识别 CNN，再跑迷你 Transformer。

参考论文：Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit", ISCA 2017.

---

## 进度（2026-12-05）

- 阶段 0、1、2 完成，阶段 4（迷你 Transformer）完成；阶段 3（MNIST CNN）跳过，池化未做。
- 随机 GEMM 在 4×4 / 8×8 / 16×16 / 32×32 上和黄金模型逐位一致；256×512 × 512×256 利用率 96.3%。
- 字符级 GPT：int8 量化后验证集 loss 1.523 → 1.530；TPU 生成的文字和黄金模型逐字一致（300 字符，跨一次上下文重置）。
- 16×16 实测：逐字生成约 41 万周期/token（150 MHz 下约 350 tokens/s，受权重带宽限制）；128 token 预填充利用率 95%。
- 32×32 在 DDR3 带宽下逐字生成只快 7%，且 DSP 不够，维持 16×16 的选择。
- 演示：`uv run demo.py`；说明网页：`docs/index.html`。

## 2. 和 TPU v1 的对照

| 部件 | TPU v1 | 迷你 TPU（目标） |
|---|---|---|
| 矩阵单元 | 256×256 = 65536 个 int8 乘加，700 MHz | 16×16 = 256 个，目标 100–150 MHz |
| 峰值算力 | 92 TOPS | 约 50–77 GOPS（约为 TPU v1 的 1/1200） |
| 统一缓冲区（激活值） | 24 MB SRAM | 约 256 KB BRAM |
| 累加器 | 4 MB，32 位 | 16 列 × 512 行，32 位（32 KB） |
| 权重 | 8 GB DDR3 → 权重 FIFO，双缓冲 | 仿真里由主机提供；上板后用板载 DDR3 |
| 后处理 | 激活函数、池化、归一化 | 重新量化到 int8、ReLU、2×2 最大池化 |
| 主机接口 | PCIe | 仿真：C++ 直接驱动；上板：UART 或 USB |

目标 FPGA 档次：Xilinx Artix-7 100T（240 个 DSP、约 600 KB BRAM）。16×16 = 256 个乘加，用 DSP 加少量 LUT 实现。

---

## 3. 架构

```
 主机 (C++ / Python 编译器)
   │  指令流 + 数据
   ▼
 ┌───────────────┐    ┌──────────────────────────────┐
 │ 指令队列+控制器 │──▶ │ 权重 FIFO（双缓冲 16×16 块）   │
 └───────┬───────┘    └──────────────┬───────────────┘
         │                           ▼ 预装权重
         │        激活 ──▶ ┌───────────────────────────┐
 ┌───────┴────────┐ (斜着   │  16×16 脉动阵列（权重驻留）  │
 │ 统一缓冲区 UB   │──错开──▶│  每格：psum_out = psum_in   │
 │ int8，片内     │  进入)  │        + a × w，a 往右传     │
 └───────▲────────┘         └─────────────┬─────────────┘
         │                                ▼ 部分和往下流
         │                  ┌───────────────────────────┐
         │                  │ 累加器 int32（跨 K 分块累加）│
         │                  └─────────────┬─────────────┘
         │                                ▼
         └──────────────────┤ 激活单元：重新量化、ReLU、池化 │
```

- **权重驻留**：一个 16×16 的权重块装进阵列后保持不动，激活值一行一行地流过去。装权重和计算可以重叠（双缓冲）。
- **数据错开**：第 k 行激活比第 0 行晚 k 个周期进入；结果在底部也是错开出来的，由累加器按列对齐。
- **大矩阵**：C[M×N] = A[M×K] × B[K×N]，按 16×16 分块；K 方向的各块在累加器里累加。
- **卷积**：主机端先 im2col 展开成矩阵乘法（以后可以把地址生成器做进硬件）。
- **Transformer**：Q/K/V 投影、注意力分数、FFN 都是矩阵乘法；softmax 和 LayerNorm 第一版放在主机端。

---

## 4. 数字格式（量化）

- 权重、激活：int8，对称量化（零点为 0）。
- 乘加：int8 × int8 → int32 累加。
- 重新量化（和 TFLite / gemmlowp 同一种做法）：
  `out = clamp(round((acc × M) >> shift), -128, 127)`，M 是 int32 乘数，shift 是右移位数，舍入规则在黄金模型里写死。
- 偏置：int32，加在重新量化之前。
- 这些规则先在黄金模型里定义清楚，硬件逐位照做。

---

## 5. 指令集草案

| 指令 | 作用 |
|---|---|
| `LOAD_W  src, k_blk, n_blk` | 从主机/DRAM 读一个 16×16 权重块进权重 FIFO |
| `LOAD_A  src, ub_addr, rows` | 激活数据写进统一缓冲区 |
| `MATMUL  ub_addr, rows, acc_addr, accumulate` | 激活流过阵列，结果写进或累加到累加器 |
| `ACT     acc_addr, rows, ub_addr, M, shift, relu, pool` | 累加器 → 重新量化 / ReLU / 池化 → 写回统一缓冲区 |
| `STORE   ub_addr, rows, dst` | 结果送回主机 |
| `SYNC` / `HALT` | 等待完成 / 结束 |

主机端的“编译器”负责把模型拆成分块循环，生成这些指令。

---

## 6. 目录结构

```
tpu/
  PLAN.md          本文件
  golden/          Python 黄金模型（numpy，整数逐位精确），uv 运行
  perf/            性能模型（阵列大小、缓冲区、带宽、roofline）
  rtl/             Verilog：pe.v, systolic.v, accum.v, act.v, ctrl.v, tpu.v
  sim/             Verilator + C++ 测试和主机驱动
  compiler/        模型 → 指令流
  models/          训练好的权重（量化后）、测试数据
  docs/            设计说明网页（HTML）
```

---

## 7. 设计流程与阶段

整体流程：**规格 → 黄金模型 → 性能模型 → 指令集和编译器 → RTL（自底向上，逐模块测试）→ 整网集成 → 性能验证 → FPGA 综合和上板**。

### 阶段 0：黄金模型和性能模型
- [x] `golden/`：int8 矩阵乘法 + 重新量化 + ReLU 的 numpy 参考实现，舍入规则写死（池化未做）。
- [x] `perf/`：给定矩阵尺寸，估算周期数、阵列利用率、所需带宽；比较 8×8、16×16、32×32 三种阵列（模型估计 + RTL 实测）。
- 检查点：性能模型给出选择 16×16 的理由（或推翻它）。

### 阶段 1：乘加单元 + 4×4 脉动阵列
- [x] `rtl/pe.v`：单个处理单元（权重寄存器、int8 乘、int32 加、激活往右传、部分和往下传）。
- [x] `rtl/systolic.v`：参数化 N×N 阵列，先用 N=4，包括输入错开和输出对齐。
- [x] `sim/`：Verilator 测试，几千组随机矩阵（包括 -128、127 这些边界值），和 numpy 逐位比对。
- 检查点：0 个错误，并报告每次矩阵乘法用了多少周期。

### 阶段 2：完整的矩阵引擎
- [x] 阵列扩到 16×16；权重 FIFO 双缓冲（装下一块的同时算当前块）。
- [x] 统一缓冲区、累加器（跨 K 累加）、激活单元（重新量化、ReLU；池化未做）。
- [x] 指令控制器 + 第 5 节的指令集（LOAD_W / MATMUL / ACT / HALT；LOAD_A、STORE 由主机总线直接读写缓冲区代替）。
- [x] 主机端分块：任意尺寸的 C = A × B。
- 检查点：大矩阵（比如 256×512 × 512×256）逐位一致；测出阵列利用率，和性能模型对照。

### 阶段 3：手写数字识别 CNN 端到端
- [ ] 用 Python（uv）训练一个小 CNN（例如 conv-relu-pool ×2 + 全连接），在 MNIST 上训练；先确认 MNIST 数据的获取渠道和使用条款。
- [ ] 训练后量化到 int8，黄金模型跑出每一层的整数输出。
- [ ] 编译器生成指令流，在仿真 TPU 上跑测试集。
- 检查点：每一层输出和黄金模型逐位一致；测试集准确率和 Python int8 版本完全相同；报告每张图的周期数（推算 FPGA 上每秒多少张）。

### 阶段 4：迷你 Transformer
- [x] 字符级 GPT（6 层、d_model 256、480 万参数，Tiny Shakespeare），矩阵乘法全部在 TPU 上；softmax、LayerNorm 放主机端。
- [ ] 可选：把 softmax 做成硬件小单元（查表求指数 + 定点归一化）。
- 检查点：生成的 token 序列和 Python 参考完全一致；报告 tokens/s，并分析瓶颈在算力还是带宽。

### 阶段 5：上 FPGA（以后有板子时）
- [ ] 综合（Vivado，或 Lattice 芯片用 Yosys + nextpnr），看资源用量（DSP / BRAM / LUT）和最高频率。
- [ ] 时序收敛：必要时在阵列和累加器之间加流水线寄存器。
- [ ] 主机通过 UART/USB 下发指令和数据，上板实测，和仿真结果比对。

---

## 8. 粗略性能预期（按芯片规格估算，需要实测验证）

| 模型 | 计算量 | 16×16 @ 150 MHz 的大致速度 |
|---|---|---|
| LeNet 级 CNN（MNIST） | 每张约 0.4 MMAC | 每秒上万张（多半卡在数据搬运上，而不是算力） |
| MobileNet 小版本 | 每张约 40 MMAC | 每秒几百张 |
| ResNet-18 | 每张约 1.8 GMAC | 每秒 10–20 张 |
| 迷你 Transformer（几百万参数） | 受内存带宽限制 | 每秒几十到一百多个 token |
| 7B 大模型 | 需要约 4 GB 内存和几十 GB/s 带宽 | 做不到 |

---

## 9. 参考资料

本项目只实现 TPU v1 的推理架构：int8 乘法、int32 累加、权重驻留的脉动阵列、由主机送指令。训练（bfloat16、反向传播、优化器）是 TPU v2 才有的能力，不在范围内。

**本项目实现的对象：TPU v1**

- N. P. Jouppi, C. Young, N. Patil, D. Patterson, et al. “In-Datacenter Performance Analysis of a Tensor Processing Unit.” ISCA 2017, pp. 1–12. [链接](https://arxiv.org/abs/1704.04760)  
  整个架构的蓝本：矩阵单元、权重 FIFO、统一缓冲区、累加器、激活流水线、CISC 指令、屋顶线分析。docs/paper.html 逐模块对照的就是这篇。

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
  屋顶线模型，docs/reality.html 的屋顶线图用的就是它（TPU v1 论文也用它分析）。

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

---

## 10. 改进规划（2026-12-05 修订，依据实测）

实测结论（详见 `docs/reality.html`）：同一个模型，M4 Pro 的 CPU 逐字生成 1,640 字符/秒，迷你 TPU 推算 363；
更要命的是每个字符主机和芯片之间要传 403 KB（其中 330 KB 是重发的指令），按 3 Mbaud UART 只有 0.74 字符/秒。
所以顺序按瓶颈排：先砍通信，再提利用率，再少搬权重，最后上板和换更大的模型。不再考虑加大阵列（32×32 在 DDR3 带宽下只快 7%，DSP 也不够）。

### R1 主机通信瘦身（下一步）
- [ ] 新增 `GEMM` 大指令：控制器里加地址生成器，硬件自己循环 kb、nb，发 LOAD_W/MATMUL/ACT；指令扩到 128 位。
- [ ] 新增把 UB 里的 k、v 直接写进权重存储的指令。
- [ ] 新旧两种写法的同一个 GEMM，累加器结果逐位一致。
- 检查点：每字符主机流量 ≤ 50 KB（现在 403 KB）；GPT 输出仍和黄金模型一致。

### R2 批量和流水
- [ ] 多条文字并发生成（线性层 M = 并发数，注意力仍每条单独算）。
- [ ] 权重预取加深到 2 块，每块从 20.4 个周期压到 ≤ 17。
- [ ] 累加器分两半交替，去掉 ACT 前的排空等待。
- 检查点：64 路并发实测和估算（约 2,600 字符/秒）相差 10% 以内。

### R3 int4 权重
- [ ] 黄金模型定义 int4 按组量化规则；装载器把一行拆成两块 4 位权重。
- 检查点：验证集 loss 增加 < 0.05；逐字生成周期约减半。

### R4 片上 LayerNorm 和 softmax
- [ ] 定点 softmax（查表求指数）、定点 LayerNorm（查表 + 牛顿迭代求 1/√x）、定点残差，规则先进黄金模型。
- 检查点：整个前向不需要主机插手；loss 增加 < 0.05。

### R5 上 FPGA（原阶段 5）
- [ ] 综合看资源和频率；256 个乘法超过 240 个 DSP，需要一个 DSP 做两个 int8 乘法或部分用 LUT。
- [ ] DDR3（MIG）做权重存储，USB 做主机接口。
- 检查点：板上输出和仿真逐位一致，实测速度和推算对照。

### R6 GPT-2 small
- 检查点：token 序列和 Python int8 参考一致；推算 13–15 字符/秒。

### R7 补 MNIST CNN（原阶段 3）
- [ ] 2×2 最大池化；主机 im2col；先确认 MNIST 获取渠道和使用条款。
