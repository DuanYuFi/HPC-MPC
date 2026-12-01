# GPT-2 执行计划工作量与校验

早期单次前向实验保留计划统计与数值校验。显存驻留的十步解码剖析见[逐算子实测](../resident-gpt2/profile/README.md)，驻留单次前向见[对应实验目录](../resident-gpt2/single-forward/)。

| 工作负载 | 保留的数据 |
|---|---|
| 2026-11-24，Small，tanh GeLU 与比较选择器 | 完整 12 层执行计划的各算子 AES 块、定向消息和有效载荷，另附单层诊断在 PCIe A100 测试机上的 logits 误差与 top-1。[统计方法](report.md) · [计划统计与单层校验](measurements.json) |
| 2026-11-26，Small / Medium，BOLT GeLU 与随机 one-hot 私有嵌入 | 阿里云 V100 上有事件和无事件组的正确性校验、每批 PRG 块数、计划哈希和单卡明文的 logits 校验。[方法](aliyun-bolt/report.md) · [密态校验](aliyun-bolt/measurements.json) · [明文校验](aliyun-bolt/fp32-validation.json) |
| 2026-12-01，Small，三容器 | 算子映射、路由、掩码分工以及逐批误差。[校验记录](three-container-small-20261201.json) |
