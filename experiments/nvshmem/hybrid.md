# 阿里云 V100 混合收发对照

2026-11-28，三张 V100-SXM2 32 GiB。P1/P2/P3 对应物理卡 0/1/2，0↔2 为 NV1，0↔1 和 1↔2 为 NV2。两条路径在会话初始化时准备好。构建 CUDA Graph 时按卡对和单条消息的有效字节数选路，每批按同一张图执行。

- 小消息调用 NVSHMEM 3.3.9 的单线程块（256 线程）put-with-signal。
- 大消息通过 cudaIpcGetMemHandle / cudaIpcOpenMemHandle 连接的独立邮箱，用 CUDA Graph 的 P2P memcpy 节点搬运，然后发布 ready。接收方按计划中的偏移读取相应邮箱，不额外拷贝数据。两条路径共用对称堆中的 epoch 通知。原型为完整 NVSHMEM 邮箱另配了紧凑的大消息 IPC 邮箱，会增加显存占用。[基于 NVSHMEM 实验补丁的增量修改](hybrid.patch)

## 阈值选择

用原执行器的 CUDA Graph 串行执行 32 次往返，每批核对回送的 epoch。每个大小、卡对、后端各预热 2 批，再统计 10 批的每次往返中位数。主扫描测 128、192、256、288、320、384、448、512、640、768、1024、1536 KiB，先 IPC 后 NVSHMEM。下表的分界取两条路径代表性反转区间的较小实测点。等于阈值的消息走 NVSHMEM。[扫描的逐批 RTT](hybrid-sweep.json)

| 链路 | 采用阈值 | 阈值处 IPC / NVSHMEM，µs | 下一档大小 | 下一档 IPC / NVSHMEM，µs |
|---|---:|---:|---:|---:|
| NV2（0↔1） | 192 KiB | 32.32 / 31.37 | 256 KiB | 32.77 / 39.10 |
| NV1（0↔2） | 448 KiB | 65.74 / 61.68 | 512 KiB | 65.97 / 69.17 |

NV2 在 320 KiB 处出现局部反转（IPC 47.59 µs，NVSHMEM 46.62 µs）。这份 GPT-2 计划没有 320 KiB 消息。实测点之间、不同并发度或不同发送 kernel 下，交叉位置可能变化。

## 消息路由与数值校验

复用 GPT-2 Small、Medium 的三方计划、seed 63 权重和两组交替 token，batch size 2、序列长 8、常规 BOLT GeLU。每组每模型有两个独立会话，每次预热 2 批、正式 8 批。[混合收发路由与校验](hybrid-gpt2.json) · [纯 NVSHMEM 校验](gpt2.json)

按 GPU 计划中每个方向的实际消息逐条计数，Small 每批的 18,903 条消息中，17,639 条走 NVSHMEM（合计 364,210,560 B），1,264 条走 IPC（1,557,212,416 B）。Medium 的 40,899 条消息中，37,403 条走 NVSHMEM（444,556,672 B），3,496 条走 IPC（4,695,504,128 B）。

混合组每批 804,112 个 logits 全部参与校验，各模型 20 批含预热，最大绝对误差分别为 0.0150121、0.0171008。混合和 IPC 在全部对应位置的 top-1 相同。Medium 第一组输入每批有一个位置与 FP32 top-1 不同。

## 链路反序复测

反序复测先运行 NVSHMEM 后运行 IPC，覆盖三对物理卡。在两个 NV2 卡对上，192 KiB 均为 NVSHMEM 约 31.5 µs、IPC 约 32.3 µs，256 KiB 均为 IPC 更快。在 NV1 上，448 KiB 为 61.8 对 65.5 µs（NVSHMEM 对 IPC），512 KiB 为 69.4 对 65.9 µs，均复现首轮的胜负方向。[全部三对 GPU 的复测数据](hybrid-confirm.json)
