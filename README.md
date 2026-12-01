# HPC-MPC

## 项目简介

HPC-MPC 是一个面向隐私保护机器学习（PPML）推理的高性能三方安全计算（3PC）系统。系统理论上可运行通用计算，三个参与方在三张 NVIDIA GPU 上运行半诚实单方腐化模型下的 ABY3 协议，当前设计优化主要用于在秘密分享上完成 ML前向计算。单机原型部署假设宿主机和私有控制网络可信，成对 PRG 密钥在会话启动时经该 TCP 控制通道传递。

项目结合静态多层编译、CUDA Graph 全图执行与 GPU 间高速直连通信（NVLink / CUDA P2P / NVSHMEM），旨在大幅降低 MPC 推理的通信与调度开销，探索高速互联条件下端到端密态推理能逼近明文性能的极限。研究背景、威胁模型与系统优化见 [技术报告 LaTeX 源码](report/technical/gpu-mpc.tex)。

## 安装方法

**基础环境要求**：Linux x86_64 主机、Python ≥ 3.11（裸机 `me` 启动器依赖标准库 `tomllib`）、CUDA Toolkit、三张两两支持 CUDA P2P 的 NVIDIA GPU（已验证 V100 / A100）。首次构建需访问 Python 包索引与 Bazel 依赖源。建议在构建与生成配置前先统一导出实际的 `CUDA_HOME`（`./setup` 默认查找 `/usr/local/cuda-12.9`，`deploy/parties/configure.py` 默认查找 `/usr/local/cuda`）。

### 单机部署

在仓库根目录运行安装脚本，创建编译环境 `build/mc-venv`，构建 CPU 编译器 `mc` 与三方 CUDA 执行器 `build/me/plan-worker`：

```bash
export CUDA_HOME=/usr/local/cuda   # 按实际 CUDA Toolkit 路径调整
./setup
```

- 以 `root` 在 Ubuntu 上运行时会自动通过 `apt` 安装缺失的构建工具；普通用户需预先安装 `git`、`curl`、`cmake`、`ninja-build`、`make`、`g++`（无 `uv` 且无 `ensurepip` 时另需 `python3-venv`，无 AVX 虚拟机另需 `qemu-user`）。
- 仅在支持 AVX 的编译机上安装 CPU 编译器，可在预装 `uv` 和 `git` 后运行 `./configure`。
- 运行前先通过宿主机 GPU UUID 生成三方配置，再在**三个终端并发启动**（或在同一 shell 后台启动后 `wait`，避免前序进程等待超时）。示例中的 `RUN_DIR`、`PLAN_DIR` 等路径请替换为实际路径：

```bash
python3 deploy/parties/configure.py --directory "$RUN_DIR" --gpus 0 1 2

# 在三个终端分别执行，或加 & 并发启动后 wait
./src/me "$PLAN_DIR/P1.mplan" --config "$RUN_DIR/parties.toml" --inputs "$P1_INPUTS"
./src/me "$PLAN_DIR/P2.mplan" --config "$RUN_DIR/parties.toml" --inputs "$P2_INPUTS" --output "$OUTPUT_FILE"
./src/me "$PLAN_DIR/P3.mplan" --config "$RUN_DIR/parties.toml"
```

### 三容器部署

在单机环境基础上额外需要 Docker Engine、Docker Compose v2 和 NVIDIA Container Toolkit；直接运行 `build-worker.sh` 时若未通过 `NVSHMEM_HOME` 指定已有 NVSHMEM 3.3.9 头文件，需确保 `PATH` 中有 `uv`。

```bash
export CUDA_HOME=/usr/local/cuda   # 按实际 CUDA Toolkit 路径调整
experiments/aby3-graph/build-worker.sh
deploy/parties/build-image.sh
python3 deploy/parties/configure.py --docker --directory build/participants --gpus 0 1 2
```

将三方执行计划 `P1.mplan`、`P2.mplan`、`P3.mplan` 分别拷入 `build/participants/P{1,2,3}/plan/`，模型权重与输入放入对应 `inputs/` 目录后启动容器，并在**三个终端并发执行**（或后台启动后 `wait`）：

```bash
docker compose -f build/participants/compose.json up -d --pull never

# 在三个终端分别执行，或加 & 并发启动后 wait
docker compose -f build/participants/compose.json exec -T p1 ./me /plan/P1.mplan --config /etc/parties.toml --inputs /private
docker compose -f build/participants/compose.json exec -T p2 ./me /plan/P2.mplan --config /etc/parties.toml --inputs /private --output /results/logits.bin
docker compose -f build/participants/compose.json exec -T p3 ./me /plan/P3.mplan --config /etc/parties.toml
```

完整容器参数、CUDA VMM 权限说明与链路探针见 [deploy/parties/README.md](deploy/parties/README.md)。

## 实验

项目围绕端到端模型推理、与主流框架对照及核心算子/通信优化开展了以下实验：

- [三容器 GPT-2 推理](experiments/README.md#三容器-gpt-2-推理)：GPT-2 Small / Medium / Large 的容器部署、显存与输出校验
- [与 SPU 的对照实验](experiments/README.md#与-spu-的对照实验)：基于 SPU `flax_gpt2` 示例核对十步解码结果；SPU CUDA 密态使用主机份额
- [GPT-2 驻留单次前向实测结果](experiments/resident-gpt2/single-forward/RESULTS.md)：合成权重，batch 2、序列长 8，每批前向一次；下节的 45.58× 来自 batch 1 的十步解码
- [两层 MLP CUDA Graph 推理与 S 盒优化](experiments/README.md#两层-mlp-cuda-graph-推理与-s-盒优化)：V100 / A100 上的两层 MLP 全图执行与 AES S 盒加速对照
- [ABY3 GeLU 实现对照](experiments/README.md#aby3-gelu-实现对照)：原 tanh、BOLT 与 PUMA（及共享 A2B 变体）的精度与 AES 块数对照
- [GPT-2 算子开销剖析](experiments/README.md#gpt-2-算子开销剖析)：驻留十步解码的算子耗时，以及单次前向计划的通信量与 PRG 块数
- [CUDA IPC 与 NVSHMEM 混合收发对照](experiments/README.md#cuda-ipc-与-nvshmem-混合收发对照)：NVLink 上按链路和消息尺寸在建图时静态选路的往返微基准与模型消息统计
- [GPT-2 TruncPrSp 定点截断对照](experiments/README.md#gpt-2-truncprsp-定点截断对照)：Trunc1 与 TruncPrSp 的截断误差、通信开销与精度对比

### GPT-2 Small 显存驻留实验：十步贪心解码与逐算子耗时

2026-12-01 在阿里云 V100-SXM2 32 GiB 上复测 SPU 示例的 GPT-2 Small（12 层）。三组使用同一预训练 checkpoint 和固定 prompt `I enjoy walking with my cute dog`（7 个 token），batch size 为 1。每个请求从相同 prompt 开始，关闭 KV cache，对长度 7 至 16 的前缀各执行一次完整前向，贪心生成 10 个 token。

#### 端到端延迟与正确性

计时从 GPU 中的权重与 prompt 已就绪开始，到主机可读取全部 17 个 token ID 和末步完整 FP32 logits（形状 `[1, 16, 50257]`）为止。两组明文各用一张 V100。HPC-MPC 在三张 NVLink 互联的 V100 上运行三个容器，每方在会话初始化时将自己的两份 ABY3 复制份额装入显存。每批计入设备内份额复制、新鲜 PRG 掩码生成与交换、十步协议执行、P2 重构解码和回传，无跨批 PRG 预取。SPU 0.9.3b0 密态运行时使用主机份额，仅部分矩阵乘调用 CUDA，因此本次显存驻留实验共测三组。本样例的 HPC-MPC 使用 bitsliced AES 实验执行器。

| 后端 | GPU 数 | 正式请求 | P50（ms） | P95（ms） | P50 / PyTorch | P50 / Flax | 末步 logits 最大绝对误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 1 | 20 | 91.61 | 91.72 | — | — | 8.0109e-05 |
| SPU 示例 Flax/JAX FP32 | 1 | 20 | 3,277.23 | 3,403.99 | — | — | 6.1035e-05 |
| HPC-MPC bitsliced AES | 3 | 7 | 4,175.50 | 4,176.54 | 45.58× | 1.27× | 0.33014 |

各组先预热 2 次。明文沿用同一机器、同一任务的 20 次正式测量。AES 对照实验每版各测 7 次，仅在 PRG 起止处插入 CUDA 事件。明文两组各生成 200 个新 token，MPC 两版各生成 70 个，全部与固定 prompt 的参考结果一致。相比原 AES，PRG 阶段由 2,547.13 ms 降到 159.73 ms，端到端加速 **1.60×**。[优化前后完整对照](experiments/AES-Bitsliced-Opt/README.md) · [端到端逐请求数据](experiments/resident-gpt2/bitsliced/results.json)

#### 十步请求内的算子分布

优化后，十步模型前向累计 **3,767.62 ms**。LayerNorm、掩码 Softmax、词嵌入及位置嵌入是前向耗时最高的三项，合计占前向的 **65.6%**。下表占比以逐算子插桩的整批 P50 **4,175.89 ms** 为分母。

| 项目 | MPC bitsliced AES（ms） | 占整批 | PyTorch 同步墙钟（ms） | Flax 同步墙钟（ms） | PyTorch CUDA 活动（ms） |
|---|---:|---:|---:|---:|---:|
| PRG 掩码生成与交换 | 154.50 | 3.70% | — | — | — |
| 常驻份额的设备内复制 | 5.62 | 0.13% | — | — | — |
| LayerNorm（250 次） | 1,239.68 | 29.69% | 15.31 | 872.28 | 1.24 |
| 词嵌入及位置嵌入 | 582.29 | 13.94% | 1.05 | 32.25 | 0.11 |
| 掩码 Softmax（120 次） | 649.17 | 15.55% | 30.23 | 303.75 | 3.02 |
| 块内 Dense 合计（480 次） | 542.00 | 12.98% | 42.78 | 1,280.44 | 11.71 |
| ↳ QKV 投影 | 92.20 | 2.21% | 9.85 | 317.81 | 2.77 |
| ↳ 注意力输出投影 | 74.33 | 1.78% | 9.91 | 322.96 | 1.56 |
| ↳ MLP 升维投影 | 96.91 | 2.32% | 10.02 | 315.87 | 3.51 |
| ↳ MLP 降维投影 | 278.57 | 6.67% | 12.44 | 323.79 | 3.86 |
| QKᵀ 与缩放 | 198.12 | 4.74% | 16.15 | 218.43 | 0.75 |
| 注意力概率乘 V、合并头 | 162.97 | 3.90% | 12.42 | 64.68 | 0.82 |
| GeLU | 277.52 | 6.65% | 6.22 | 89.57 | 0.38 |
| LM head（10 次） | 114.17 | 2.73% | 3.34 | 19.44 | 2.67 |
| 选 token、拼接与打包 | 235.60 | 5.64% | 1.23 | 22.21 | 0.32 |
| 残差加法 | 1.73 | 0.04% | 8.35 | 22.50 | 0.52 |
| 图内准备 | 0.33 | 0.01% | — | — | — |
| 重构解码与回传 | 0.60 | 0.01% | — | — | — |
| 其余墙钟时间 | 11.67 | 0.28% | 31.18 | 426.09 | — |
| 未归属到模型算子的 CUDA 活动 | — | — | — | — | 1.41 |
| 整批墙钟 / CUDA 活动合计 | 4,175.89 | 100% | 168.79 | 3,354.97 | 22.90 |

MPC 的逐算子实验各预热 2 次，再对 20 个正式请求分别累加十步中同类算子的耗时，并取 P50。MPC 在输出方 P2 的 CUDA Graph 上记录事件，各段包含等待其他方的时间。两版使用相同的边界，覆盖 1,185,662 条 P2 命令和 1,492 个模型及输出区间。本轮细分计时中，优化版 PRG 的 P50 为 154.50 ms。前述 159.73 ms 来自仅记录 PRG 起止的 7 次正式请求。Dense 合计含表中四个缩进的投影项，LM head 单列。各项中位数之和可能与请求中位数略有差异。

明文分段在算子边界同步 GPU，扣除嵌套子区间。预热 2 次后，各交替测量 4 次插桩和 4 次对照。PyTorch 的插桩／对照 P50 为 168.79／94.66 ms，Flax 为 3,354.97／3,260.59 ms。PyTorch CUDA 活动由 Kineto 归到启动它的最近算子，累计 P50 为 22.90 ms。明文端到端倍率使用上表独立测量的整批墙钟。[优化后逐算子 P50/P95](experiments/AES-Bitsliced-Opt/operator-summary.json) · [逐区间原始记录](experiments/AES-Bitsliced-Opt/stages.tsv.gz) · [明文分段数据](experiments/resident-gpt2/profile/README.md)

## 基本架构

HPC-MPC 将**离线静态编译（`mc`）**与**在线 GPU 执行（`me`）**完全解耦，通过三方各自独立的 `.mplan` 执行计划衔接，编译机与 GPU 执行机可以分离。

### 1. 多层编译器（`mc`）与执行链路

`mc` 基于 MLIR 完成三级降级，将模型定义逐步编译为各方专用的 GPU 命令序列（可用 `--emit pphlo` / `--emit hal` 检查或从中间层继续编译），再由 `me` 在 GPU 主机上加载执行：

| 阶段 | 组件 | 核心职责 | 主要代码入口 |
|---|---|---|---|
| 模型 → PPHLO | `mc` | 在 `program(device)` 中声明输入持有方与计算图，导出带张量形状、类型和秘密可见性的 PPHLO | [src/pytorch_to_pphlo/](src/pytorch_to_pphlo/) |
| PPHLO → HAL | `mc` | 按协议能力选择算术或布尔分享，将高层张量与数学算子降级为协议无关的 HAL 指令，插入并缓存分享转换 | [src/pphlo_to_hal/native/](src/pphlo_to_hal/native/) |
| HAL → 三方计划（`.mplan`） | `mc` | ABY3 后端展开为各方的本地算子、成对随机数区间、跨卡直写通信与显存 arena 布局，输出三份独立计划 | [src/protocols/aby3/Graph.h](src/protocols/aby3/Graph.h) · [CompilePlan.cc](src/protocols/aby3/CompilePlan.cc) |
| 计划 → GPU 执行 | `me` | 各方读取私有输入，建立跨卡显存映射与 CUDA Graph，执行单图推理并由 P2 重构解码 | [src/me](src/me) · [PlanWorker.cu](src/protocols/aby3/PlanWorker.cu) |

### 2. 协议选择与 ML 算子设计

- **基础协议**：采用半诚实单方腐化下的三方复制秘密分享协议 **ABY3**，定点算术域默认 FM64（18 位小数），按算子需求在算术分享（A）与布尔分享（B）间转换，并在编译期按控制流块缓存复用 A2B/B2A 转换结果。
- **高精度定点截断**：采用 **TruncPrSp** 随机截断替代普通本地截断（Trunc1）；在截断前有符号整数满足 $[-2^{62}, 2^{62})$ 时保证相邻舍入、避免深层网络中的概率回绕大误差，并轮换三方辅助角色均衡负载。
- **专用非线性与查表算子**：
  - **GeLU**：默认采用 **BOLT** 分段四次多项式近似（其中四次多项式经 Motzkin 重写仅需两次秘密乘法，外加符号/区间比较与秘密门控），减少 AES 掩码消耗；
  - **私有词嵌入**：采用类 **MAESTRO** 的随机 one-hot 掩码查表协议，避免对整个词表逐位做秘密相等比较；
  - **LayerNorm / Softmax**：LayerNorm 使用前缀 OR 归一化 + 定点多项式倒平方根近似，Softmax 使用指数、归约与基于倒数的定点除法，并借助树形前缀加法/比较/归约缩短依赖深度。

### 3. 运行时与跨卡通信协议（`me`）

- **控制面与密钥协商**：各方以独立进程或独立 Docker 容器运行，各绑一张物理 GPU；通过受信任私有网络上的 TCP 控制通道验证计划一致性，并在每次会话启动时重新协商并传递成对 PRG 密钥。
- **数据面跨卡直传**：份额数据不经宿主机内存中转，直接通过 GPU P2P 写入对端显存邮箱。裸机模式使用传统 CUDA IPC；三容器模式通过两两共享的 Unix socket 传递 CUDA VMM 文件描述符，隔离每对参与方的专用邮箱。
- **NVLink 静态混合选路**：在已识别且支持原生远端原子的 V100 NV1/NV2 链路上，执行器在构建 CUDA Graph 时按卡对链路和单条消息字节数静态选路、每批复用——对于紧跟匹配发布节点的小消息（NV2 ≤ 192 KiB、NV1 ≤ 448 KiB），由单个 256 线程块通过 NVSHMEM 设备端块拷贝原语直写并融合发布通知，其余大消息走 CUDA Graph P2P memcpy，两条路径共享同一套邮箱与 epoch 同步机制；PCIe 或未识别链路沿用常规收发路径。

### 4. 核心系统优化

- **CUDA Graph 全图回放与 GPU 端同步**：每方将整批设备端推理（输入/权重上传、编码、分享、计算、跨卡收发、重构、解码与结果回传）静态构建为一张 CUDA Graph，每批每卡仅一次图启动与末尾同步（宿主机暂存输入与读取最终输出在图外），批内通信由 GPU 端 epoch 标志协同，消除逐算子 CPU 调度开销。
- **CORA 式静态消息直写与生命周期显存复用**：编译期规划接收槽地址，发送方直接写入目标槽位，省去接收端额外拷贝；同时沿命令序列分析临时张量生命周期进行 arena 显存复用，将 GPT-2 Small 的单卡峰值采样显存降低了 66.5%。
- **批内集中 PRG 与成对掩码分工**：预计算 AES 轮密钥、将整批随机数合并为集中区间生成、采用 7 平方 + 4 乘法的优化 AES S 盒有限域求逆；在满足已识别 V100 NV1/NV2 链路、计数表匹配且开头生成不少于 65,536 个 AES 块等条件时，进一步由每对 GPU 各算一半成对掩码并通过专属邮箱互换，使该段 AES 加密量减半。
