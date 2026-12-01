# 实验汇总

## GPT-2 显存驻留实验

GPT-2 推理从输入和权重已在 GPU 显存中就绪时开始计时。HPC-MPC 使用三个容器，每方持有自己的输入和权重份额，每批生成新掩码。一次请求结束于输出方主机可读取完整结果。

| 任务 | 工作负载与记录 |
|---|---|
| 十步贪心解码 | GPT-2 Small，batch 1，固定 7-token prompt，无 KV cache，输出完整 17 个 token ID 和末步 logits。[三后端逐请求结果](resident-gpt2/README.md) · [算子剖析](resident-gpt2/profile/README.md) · [bitsliced AES 对照](AES-Bitsliced-Opt/README.md) |
| 单次前向 | GPT-2 Small / Medium / Large，batch 2，序列长 8，输出完整 logits。各规格的明文、MPC 延迟和精度见[单次前向实测结果](resident-gpt2/single-forward/RESULTS.md)。十步解码的 45.58× 对应上一行工作负载。 |

下列历史 GPT-2 文件保留正确性、显存、协议工作量和硬件验收数据。旧计时样本及由其计算的倍率已移除。

## 与 SPU 的对照实验

相同 checkpoint 和 prompt 的十步解码中，HPC-MPC 正式批的 200 个新 token、SPU 0.9.3b0 CUDA ABY3 正式批的 10 个新 token 均与 Flax 参考一致。SPU 密态实现持有主机份额，当前无同口径的驻留推理耗时。[逐批误差、环境与代码](spu-gpt2-comparison/README.md)

## 三容器 GPT-2 推理

三容器使用按卡对分配的 CUDA VMM 邮箱。三种规格各测 20 个正式批，每批将 804,112 个 logits 与 FP32 逐元素比较。最大绝对误差分别为 Small 0.01417、Medium 0.01652、Large 0.01892，均低于 0.02。[容器验收与逐批校验](three-party-containers/README.md)

## GPT-2 单次前向推理

另有外部输入持有方实现的 Small / Medium / Large 数值校验、设备显存采样与计划哈希。[外部输入模式记录](gpt2-embedding/README.md)

## 两层 MLP CUDA Graph 推理与 S 盒优化

- **实验设定**：在阿里云 3 × NVLink V100 与测试机的 3 × PCIe A100 上评估基于 CUDA Graph、CORA 式静态直写、每对参与方一把密钥的批内 PRG 与优化 AES S 盒的三方执行器。
- **测试任务**：两层 MLP（`784 → 128 → ReLU → 10`），batch size = 128，P1 持有权重、P2 持有输入并接收 FP32 logits。每组 4 个独立会话，各预热 2 批、测 20 批（共 80 热批）；单卡明文对照在主机到主机同口径下测量。

| 配置与硬件 | 明文 P50（ms） | MPC P50 / P95（ms） | MPC / 明文（P50） | 备注 |
|---|---:|---:|---:|---|
| V100 原 HAL worker（优化 S 盒） | 0.401 | 5.266 / 5.344 | **13.14×** | 替换 S 盒前为 8.199 ms（降 35.8%） |
| V100 预编译 `.mplan` 原生 worker | 0.335 | 5.390 / 6.103 | 16.11× | 复用 PCIe 测试机 编译的同一计划 |
| A100 PCIe 预编译 `.mplan`（第一轮） | 0.335 | 5.612 / 7.146 | 16.76× | 共享主机第二轮结束后观测到其他 GPU 负载 |

详细步骤与复现方式见 [aby3-graph/README.md](aby3-graph/README.md) 与 [aby3-graph/sbox-v100/README.md](aby3-graph/sbox-v100/README.md)。


## ABY3 GeLU 实现对照

在相同的合成权重及两组 token 上，Small、Medium 的常规 BOLT 各 8 个正式批均通过 0.02 的最大 logits 绝对误差门槛，PUMA 均为 0/8。独立的 FP32 多项式替换实验给出近似误差。[算子、整网误差及 AES 块数](gelu/README.md)

## GPT-2 算子开销剖析

历史 12 层 Small 计划按算子统计 AES 块、定向消息和有效载荷。数值校验和计划哈希随记录保留。[计划工作量](gpt2-operator-profile/README.md) · [驻留十步解码算子计时](resident-gpt2/profile/README.md)

## CUDA IPC 与 NVSHMEM 混合收发对照

三张 V100 上的串行往返微基准给出该实现的选路阈值，NV2 为 192 KiB，NV1 为 448 KiB。两份 GPT-2 计划保留消息大小分布、路由计数及 logits 校验。[逐批链路微基准与阈值扫描](nvshmem/README.md)

## GPT-2 TruncPrSp 定点截断对照

GPT-2 Large 在相同数据上用 Trunc1 通过 14/20 批，TruncPrSp 通过 20/20 批。独立的单次截断微基准记录两种协议的耗时、通信量、PRG 与舍入结果。[截断实验与超限位置](truncation/README.md)
