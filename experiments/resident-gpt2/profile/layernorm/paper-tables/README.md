# 阿里云 Table 2、3、4、5 复测（2026-12-03）

本页的表号对应 2026-12-03 版报告。现版十步解码使用[融合内核复测](table4-fused.json)，Medium 单次前向剖析见[逐请求数据](../../../single-forward/medium-breakdown/measurements.zip)。现版三种规格的单次前向结果汇总在[单次前向实测](../../../single-forward/RESULTS.md)。

启用 `rsqrt_factors_b` 和 `round_div_pp`。以报告所在分支的实现（代码 48612d8，实验记录 b995af1）为依据。三方分别在同一台 NVLink V100-SXM2 32 GiB 主机的 GPU 0、1、2 上运行，明文使用 GPU 0。不同 GPU 测量会话串行执行。Table 4 的 HPC-MPC 行使用优化后的 bitsliced 计划，另行预热 2 次、正式测量 7 次，只在 P2 掩码生成与交换的起止位置记录事件。逐请求墙钟、末步最大绝对误差、token ID、PRG 事件及计划哈希见 [table4-hpc-mpc.json](table4-hpc-mpc.json)。

- Table 2 用 seed 63 生成的原始 Small、Medium、Large 权重，两套预载的交替 token，batch 2、长度 8，first-use 份额复制、bitsliced AES、成对掩码分工和 hybrid VMM。每次用 804,112 个 FP32 logits 对照两套原始参考。每种模型的单卡原生 gather 和三方运行均预热 2 次，再计 20 次。表中误差取正式批次的最大值，top-1 按 320 个位置求和。每个模型的 `*-plain.json` 与 `*-first.json` 保存逐请求结果。
- Table 3 使用 Small 和 Medium 的 eager-copy 计划。普通和 P2 事件 worker 分开计时，每次 2+20。每个请求内先累加同类算子，再对 20 个请求取中位数；P2 区间包含等待其他方的时间。`*-breakdown.json` 包含计划映射哈希、控制组和各阶段的统计，`*-stages.tsv.gz` 保存原始 P2 事件。单卡插桩与无插桩对照使用相同的交替输入。
- Table 5 使用原预训练 Small checkpoint、原 7-token 提示词，batch 1、十步贪心解码、无 KV cache。scalar 和 bitsliced AES 对同一优化计划各运行 2+20，没有跨请求预取。每次重置提示词、检查 17 个 ID 和末次前向 logits，然后以 P2 的区间统计各类算子。除法和 rsqrt 的细分边界在测量之前合并回原 LayerNorm 分类。PyTorch 和 Flax 的算子边界同步计时各按 2 次预热、4 次插桩与 4 次普通交替运行；Kineto 统计设备活动时间。`decode-summary.json`、`*-decode.json` 及 `*-stages.tsv.gz` 保存汇总、逐请求结果和事件。
