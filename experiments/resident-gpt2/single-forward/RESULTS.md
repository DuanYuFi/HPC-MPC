# GPT-2 显存驻留单次前向实测结果

每批对两条长度为 8 的序列做一次完整前向，返回形状为 `[2, 8, 50257]` 的 804,112 个 FP32 logits。三个模型均使用 seed 63 的合成权重，两组 token 在同一会话内逐批交替。 [预训练 GPT-2 Small 十步结果](../README.md)

阿里云 V100-SXM2 32 GiB 上，明文使用 GPU 0，MPC 使用 NVLink 相连的 GPU 0、1、2，每方一个容器。明文权重与两组输入在计时前装入显存，MPC 各方预置本方份额。每批从最早进入该批的参与方开始，计入设备内复制、当批掩码生成、启用分工时的掩码交换、协议计算、重构解码及回传，到 P2 主机可读完整 logits 为止。无跨批 PRG 预取。每个基准会话预热 2 批，统计后续 20 批的墙钟 P50 和 P95。[硬件、拓扑与计划](results/environment.json) · [会话索引](results/session-index.json) · [部署配置、worker 日志与原始时钟记录](results/three-container-diagnostics.zip) · [运行方法](README.md)

## 2026-12-08 融合内核复测

三种规格均启用局部内核融合、bitsliced AES 和首次使用前的权重份额复制。明文采用原生 embedding gather，各组预热 2 次，正式测量 20 次。

| 模型 | PyTorch FP32 P50 / P95（ms） | HPC-MPC P50 / P95（ms） | MPC / PyTorch（P50） | 最大绝对误差 | Top-1 一致 | 单卡峰值显存（MiB） |
|---|---:|---:|---:|---:|---:|---:|
| Small（12 层） | 11.22 / 11.31 | 238.52 / 238.88 | 21.26× | 0.01451 | 320/320 | 4,980 |
| Medium（24 层） | 20.46 / 20.58 | 507.68 / 507.82 | 24.81× | 0.01744 | 310/320 | 10,968 |
| Large（36 层） | 30.62 / 30.79 | 867.26 / 867.44 | 28.33× | 0.01755 | 320/320 | 20,808 |

[融合实验与逐请求记录](communication-fusion/README.md) · [Medium 模型阶段与接口剖析](medium-breakdown/measurements.zip)

## 历史对照

以下共 44 个三容器会话完成采样，包含 880 个正式请求、88 个预热请求。精度未达门槛的批次仍计入相应会话的延迟统计。原始 logits 压缩包保存在实验工作区的 `build/resident-forward-raw/`，仓库清单记录归档及原始 FP32 字节的 SHA-256。[逐批原始 logits 校验清单](results/raw-logits-archive.json)

### 端到端延迟

同一份额复制排程下，bitsliced AES 的 Small、Medium、Large 分别为单卡明文的 **49.02×**、**44.60×**、**50.24×**，三组各 20 个正式批的最大绝对误差均通过 0.02 门槛。

单位为 ms/批，每格列出 P50 / P95。默认计划在图前段集中复制常驻份额。重排计划将有消费者的 P1 权重份额推迟到各自首次使用前复制。P2 token 份额保持原位，未被消费的 P1 份额在图尾复制。两列 MPC 倍率均除以同规格原生 gather 的单卡 PyTorch FP32 P50。默认配置使用 BOLT GeLU、私有随机 one-hot 嵌入、TruncPrSp、按链路阈值混合发送及成对掩码分工。

| 模型 | PyTorch gather | MPC bitsliced AES | bitsliced / 明文 | MPC 标量 AES | 标量 / 明文 |
|---|---:|---:|---:|---:|---:|
| Small | [8.84 / 8.95](results/small-plain-gather.json) | [433.22 / 433.37](results/small-bitsliced.json) | 48.99× | [596.06 / 596.21](results/small-scalar.json) | 67.41× |
| Small（权重首次使用前复制） | [8.84 / 8.95](results/small-plain-gather.json) | [433.43 / 433.66](results/small-first-use-bitsliced.json) | 49.02× | — | — |
| Medium | [20.36 / 20.51](results/medium-plain-gather.json) | [905.76 / 906.30](results/medium-bitsliced.json) | 44.48× | [1,307.45 / 1,308.05](results/medium-scalar.json) | 64.21× |
| Medium（权重首次使用前复制） | [20.36 / 20.51](results/medium-plain-gather.json) | [908.24 / 908.65](results/medium-first-use-bitsliced.json) | 44.60× | — | — |
| Large | [30.11 / 30.27](results/large-plain-gather.json) | [建图显存不足](results/large-bitsliced-oom.json) | — | [建图显存不足](results/large-scalar-oom.json) | — |
| Large（权重首次使用前复制） | [30.11 / 30.27](results/large-plain-gather.json) | [1,513.05 / 1,513.41](results/large-first-use-bitsliced.json) | 50.24× | [2,254.33 / 2,256.41](results/large-first-use-scalar.json) | 74.86× |

Large 的两种默认 AES 执行器都在 CUDA Graph 实例化时耗尽显存，完成计时批数为 0。每卡仅两份常驻输入份额就占 11.53 GiB，三卡的计划设备区分别为 14.79、14.55、14.63 GiB，此外还需跨卡邮箱、CUDA Graph 和运行时显存。两次失败的单卡最高采样值均为 32,494 MiB（每 200 ms 采样）。

Large 重排后，每方每批全部绑定份额的设备内复制总数仍为 874 次，总量仍为 11.53 GiB。三份计划各节省 10.58 GiB 临时区，重排后的 bitsliced AES 在同一硬件完成正式测量，单卡最高采样值 21,768 MiB。[Large 计划逐方对照](results/large-first-use-plan-audit.json)

### 正确性

每批将全部 logits 与该组 token 的 FP32 参考逐元素比较。通过门槛为单批最大绝对误差 ≤ 0.02。MAE 对相同形状的正式批取平均，top-1 合计按每批 16 个位置计数。

| 模型 | AES | 通过批数 | 最大绝对误差 | MAE | top-1 一致位置 |
|---|---|---:|---:|---:|---:|
| Small | bitsliced | 20/20 | 0.01444 | 0.00218 | 320/320 |
| Small | 标量 | 20/20 | 0.01503 | 0.00217 | 320/320 |
| Small（权重首次使用前复制） | bitsliced | 20/20 | 0.01418 | 0.00217 | 320/320 |
| Medium | bitsliced | 20/20 | 0.01696 | 0.00238 | 310/320 |
| Medium | 标量 | 20/20 | 0.01677 | 0.00237 | 310/320 |
| Medium（权重首次使用前复制） | bitsliced | 20/20 | 0.01825 | 0.00240 | 309/320 |
| Large（权重首次使用前复制） | bitsliced | 20/20 | 0.01714 | 0.00256 | 320/320 |
| Large（权重首次使用前复制） | 标量 | 20/20 | 0.01738 | 0.00255 | 320/320 |

### 单卡明文嵌入对照

两种实现加载相同的权重和 token，执行同一套 Transformer 层。gather 直接按 token ID 读取词嵌入行，one-hot 先生成选择矩阵再与权重表相乘。下表保留后者的独立单卡测量，用于与采用该明文实现的算子剖析对照。

| 模型 | PyTorch one-hot P50 / P95（ms） | top-1 一致位置 |
|---|---:|---:|
| Small | [8.83 / 8.95](results/small-plain-one-hot.json) | 320/320 |
| Medium | [20.86 / 21.12](results/medium-plain-one-hot.json) | 320/320 |
| Large | [31.22 / 31.48](results/large-plain-one-hot.json) | 320/320 |

### 变体与剖析

以下变体均在三个 V100 容器运行。BOLT 成对分工对照使用与变体相同的 worker。历史 GeLU 对照和单层诊断位于 A100，本次按 V100 的逐批结果计算。每行是一次独立会话，P50 / P95 统计全部正式批。“通过批数”另按完整 logits 的 0.02 门槛计算。[变体定义与复现](variants/README.md)

| 模型 | 改动 | 会话 | MPC P50 / P95（ms） | MPC / gather | 通过批数 | 最大绝对误差 |
|---|---|---:|---:|---:|---:|---:|
| Small | BOLT、私有随机 one-hot、TruncPrSp，成对分工 | 1 | [433.23 / 433.40](results/small-variants/baseline-1.json) | 48.99× | 20/20 | 0.01486 |
| Small | 本地生成，VMM memcpy | 1 | [441.06 / 441.23](results/small-variants/local-copy-1.json) | 49.88× | 20/20 | 0.01446 |
| Small | 本地生成，VMM memcpy | 2 | [441.15 / 441.36](results/small-variants/local-copy-2.json) | 49.89× | 20/20 | 0.01545 |
| Small | 本地生成，VMM 混合发送 | 1 | [431.76 / 432.09](results/small-variants/local-hybrid-1.json) | 48.83× | 20/20 | 0.01475 |
| Small | 本地生成，VMM 混合发送 | 2 | [431.66 / 431.83](results/small-variants/local-hybrid-2.json) | 48.82× | 20/20 | 0.01526 |
| Small | 本地生成，VMM 全融合发送 | 1 | [446.08 / 446.22](results/small-variants/local-fused-1.json) | 50.45× | 20/20 | 0.01571 |
| Small | 本地生成，VMM 全融合发送 | 2 | [446.16 / 446.30](results/small-variants/local-fused-2.json) | 50.46× | 20/20 | 0.01563 |
| Small | tanh | 1 | [467.08 / 467.25](results/small-variants/gelu-tanh-1.json) | 52.82× | 20/20 | 0.01137 |
| Small | BOLT，共享 A2B | 1 | [438.34 / 438.60](results/small-variants/gelu-bolt-shared-1.json) | 49.57× | 20/20 | 0.01569 |
| Small | PUMA | 1 | [453.12 / 453.28](results/small-variants/gelu-puma-1.json) | 51.24× | 0/20 | 0.07985 |
| Small | PUMA，共享 A2B | 1 | [453.66 / 453.77](results/small-variants/gelu-puma-shared-1.json) | 51.30× | 0/20 | 0.07987 |
| Small | 词表逐项私密相等比较 | 1 | [472.73 / 472.92](results/small-variants/embedding-compare-1.json) | 53.46× | 20/20 | 0.01462 |
| Small（重排） | TruncPrSp | 1 | [506.95 / 507.08](results/small-first-use-variants/truncprsp-1.json) | 57.33× | 20/20 | 0.01043 |
| Medium | BOLT、私有随机 one-hot、TruncPrSp，成对分工 | 1 | [905.74 / 906.26](results/medium-variants/baseline-1.json) | 44.48× | 20/20 | 0.01636 |
| Medium | 本地生成，VMM memcpy | 1 | [919.36 / 919.82](results/medium-variants/local-copy-1.json) | 45.15× | 20/20 | 0.01612 |
| Medium | 本地生成，VMM memcpy | 2 | [919.09 / 920.09](results/medium-variants/local-copy-2.json) | 45.14× | 20/20 | 0.01656 |
| Medium | 本地生成，VMM 混合发送 | 1 | [897.05 / 897.64](results/medium-variants/local-hybrid-1.json) | 44.05× | 20/20 | 0.01662 |
| Medium | 本地生成，VMM 混合发送 | 2 | [897.10 / 897.67](results/medium-variants/local-hybrid-2.json) | 44.06× | 20/20 | 0.01674 |
| Medium | 本地生成，VMM 全融合发送 | 1 | [931.44 / 932.29](results/medium-variants/local-fused-1.json) | 45.74× | 20/20 | 0.01654 |
| Medium | 本地生成，VMM 全融合发送 | 2 | [931.46 / 932.24](results/medium-variants/local-fused-2.json) | 45.74× | 20/20 | 0.01631 |
| Medium | tanh | 1 | [986.11 / 986.83](results/medium-variants/gelu-tanh-1.json) | 48.43× | 20/20 | 0.01344 |
| Medium | BOLT，共享 A2B | 1 | [920.61 / 921.24](results/medium-variants/gelu-bolt-shared-1.json) | 45.21× | 20/20 | 0.01638 |
| Medium | PUMA | 1 | [951.57 / 952.52](results/medium-variants/gelu-puma-1.json) | 46.73× | 0/20 | 0.08677 |
| Medium | PUMA，共享 A2B | 1 | [958.98 / 959.97](results/medium-variants/gelu-puma-shared-1.json) | 47.10× | 0/20 | 0.08590 |
| Medium | 词表逐项私密相等比较 | 1 | [944.87 / 946.32](results/medium-variants/embedding-compare-1.json) | 46.40× | 20/20 | 0.01621 |
| Medium（重排） | TruncPrSp | 1 | [1,028.50 / 1,029.25](results/medium-first-use-variants/truncprsp-1.json) | 50.51× | 20/20 | 0.01307 |
| Large（重排） | BOLT、私有随机 one-hot、TruncPrSp，成对分工 | 1 | [1,513.18 / 1,513.38](results/large-first-use-variants/baseline-1.json) | 50.25× | 20/20 | 0.01774 |
| Large（重排） | 本地生成，VMM memcpy | 1 | [1,528.92 / 1,529.28](results/large-first-use-variants/local-copy-1.json) | 50.77× | 20/20 | 0.01756 |
| Large（重排） | 本地生成，VMM 混合发送 | 1 | [1,494.08 / 1,494.42](results/large-first-use-variants/local-hybrid-1.json) | 49.61× | 20/20 | 0.01827 |
| Large（重排） | 词表逐项私密相等比较 | 1 | [1,558.47 / 1,558.78](results/large-first-use-variants/embedding-compare-1.json) | 51.75× | 20/20 | 0.01757 |
| Large（重排） | TruncPrSp | 1 | [1,691.05 / 1,691.56](results/large-first-use-variants/truncprsp-1.json) | 56.15× | 20/20 | 0.01653 |
| Large（重排） | Trunc1 | 1 | [1,313.34 / 1,314.32](results/large-first-use-variants/trunc1-1.json) | 43.61× | 14/20 | 4.46919 |

GeLU 与嵌入变体使用混合发送和成对分工。“重排”指权重首次使用前复制排程。所有截断对照固定采用 tanh GeLU 和逐项相等比较生成的嵌入选择器。收发对照各方在本地用 bitsliced AES 生成该边全部掩码，以相同的成对 VMM 邮箱执行三种消息发送路径。历史裸机原型使用 NVSHMEM 对称堆。

在同一变体 worker 上，逐词表相等比较相对随机 one-hot 查表，使 Small、Medium、Large 的整批 P50 分别增加 39.50、39.12、45.29 ms。

在按链路阈值混合发送的第 1 轮中，启用成对掩码分工后，Small、Medium、Large 的 P50 分别增加 0.34%、0.97%、1.28%。这三组使用同一变体 worker 的 bitsliced AES。

三路通信复验中，每次独立会话均重新启动三个 worker。第一轮依次测 memcpy、混合、全融合，第二轮反序运行。各会话保留自身的 P50 和 P95。

Large 的 Trunc1 在编号 5、8、9、14、15、16 的正式请求上超过精度门槛。表中时延包含这些请求。

已测 PUMA 配置均为 0/20 批通过。其延迟用于近似函数对照。

### 单层诊断

仅保留 Small 的词嵌入、第一个 Transformer block、末层 LayerNorm 和 LM head，执行 tanh GeLU 与逐项相等比较选择器。该诊断沿用单层历史实验的单卡 one-hot 参考，所有正式批按同一 0.02 门槛逐项校验。

| MPC bitsliced P50 / P95（ms） | 单卡 one-hot P50 / P95（ms） | 单卡 gather P50 / P95（ms） | MPC / one-hot | 通过批数 | 最高绝对误差 |
|---:|---:|---:|---:|---:|---:|
| [152.13 / 152.31](results/small-one-block-bitsliced.json) | [2.41 / 2.51](results/small-one-block-plain-one-hot.json) | [2.32 / 2.41](results/small-one-block-plain-gather.json) | 63.09× | 20/20 | 0.00945 |

### 算子剖析

事件窗口记录 P2 CUDA Graph 的执行过程，其中包括等待其他参与方的时间。单卡 PyTorch 独立记录 CUDA 事件。每批先累加同类区间，再对正式批取中位数。下表列出无事件与插桩整批墙钟，以及插桩会话耗时最高的三个图内阶段。分段完整 P50/P95 及其边界见各行数据和[算子计时方法](profile-guide.md)。

| 模型 | MPC 无事件 / 插桩 P50（ms） | 明文无事件 / 插桩 P50（ms） | 耗时最高的 P2 阶段（ms） |
|---|---:|---:|---|
| [Small](results/small-profile-summary.json) | 433.22 / 433.23 | 11.09 / 14.99 | LayerNorm 124.23，掩码 Softmax 57.72，嵌入 38.16 |
| [Medium](results/medium-profile-summary.json) | 905.76 / 905.61 | 20.47 / 27.93 | LayerNorm 246.21，掩码 Softmax 117.82，QKᵀ 与缩放 100.63 |
| [Small 单层](results/small-one-block-profile-summary.json) | 152.13 / 152.19 | 2.39 / 2.82 | 嵌入 66.45，LM head 29.96，LayerNorm 15.06 |

各阶段 P50 如下。每格依次为 P2 图事件 / 单卡 FP32 CUDA 事件，单位 ms。图事件外一行是每批墙钟减该批事件总和后的中位数。

| 每批阶段 | Small | Medium | Small 单层 |
|---|---:|---:|---:|
| PRG 生成与交换 | 7.45 / — | 22.13 / — | 9.97 / — |
| 驻留份额复制 | 5.60 / — | 15.32 / — | 1.96 / — |
| 图内准备 | 0.04 / 0.13 | 0.04 / 0.14 | 0.04 / 0.13 |
| 嵌入 | 38.16 / 0.12 | 39.64 / 0.13 | 66.45 / 0.38 |
| LayerNorm | 124.23 / 1.65 | 246.21 / 3.23 | 15.06 / 0.14 |
| QKV 投影 | 10.73 / 1.07 | 26.76 / 2.40 | 0.81 / 0.03 |
| QKᵀ 与缩放 | 37.62 / 2.02 | 100.63 / 3.71 | 3.22 / 0.17 |
| 掩码 Softmax | 57.72 / 2.73 | 117.82 / 5.38 | 4.79 / 0.23 |
| 注意力概率乘 V | 31.63 / 1.50 | 83.57 / 2.93 | 2.65 / 0.12 |
| 注意力输出投影 | 8.01 / 1.17 | 24.12 / 2.12 | 0.61 / 0.10 |
| 残差加法 | 0.18 / 0.93 | 0.35 / 1.58 | 0.01 / 0.08 |
| MLP 升维 | 11.67 / 1.08 | 34.67 / 2.40 | 0.88 / 0.09 |
| GeLU | 31.58 / 0.36 | 68.18 / 0.46 | 5.11 / 0.03 |
| MLP 降维 | 30.03 / 1.00 | 79.01 / 2.20 | 2.46 / 0.08 |
| LM head | 29.95 / 0.32 | 37.86 / 0.40 | 29.96 / 0.30 |
| 重构解码与回传 | 1.72 / — | 1.82 / — | 1.69 / — |
| 图事件外 | 6.90 / 0.89 | 7.55 / 0.89 | 6.47 / 0.90 |

### 适用范围

SPU 0.9.3b0 的密态执行使用主机份额，GPU 只执行部分矩阵乘。该实现缺少本实验所需的 GPU 驻留输入起点。原裸机三进程与三容器的部署对照也无法在“全部 MPC 实验使用三个容器”的条件下重现。两个历史对照均保留了可核验的非计时数据。[SPU 输出与执行记录](../../spu-gpt2-comparison/README.md) · [部署验收](../../three-party-containers/README.md)

历史 NVSHMEM 3.3.9 原型在一个三方 world 内用同一对称堆存放每个 PE 的两组对端消息槽，第三个 PE 也能寻址该堆。当前三容器部署要求每条边的邮箱只映射给两个对端。本次未对历史原型执行新的 GPU 探针或整网计时。表内 VMM 融合发送复用 NVSHMEM 块拷贝设备原语，在成对邮箱中复制及发布。[原型实现与布局](../../nvshmem/worker.patch) · [历史链路微基准](../../nvshmem/README.md)
