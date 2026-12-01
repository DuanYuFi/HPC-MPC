# 阿里云 V100 上的 GPT-2 算子映射与精度校验

2026-11-26，GPU 0、1、2 各运行一个 ABY3 参与方。设备为 Tesla V100-SXM2 32 GiB，卡对 0–1、1–2 为 NV2，0–2 为 NV1。完整 Small 有 12 层，Medium 有 24 层，均使用 FM64/fxp18、TruncPrSp、私有词嵌入和默认的常规 BOLT GeLU。

Small 和 Medium 在 batch 2、序列长 8 上使用 seed 63 的合成权重和交替的两组 token。每组预热 2 批、正式 8 批，每批与 FP32 参考对比全部 804,112 个 logits。带 CUDA 事件运行的最大绝对误差分别为 0.01412 和 0.01648。[逐批误差、PRG 块数与计划哈希](measurements.json)

事件映射使用独立带标记的计划，逐方核对原计划的区间内命令签名、计数和覆盖范围。含事件与无事件运行共用执行计划、权重和输入。两种规格的单卡 PyTorch 原生 embedding 对照均保持 logits 逐元素相同。[明文对照环境和校验](fp32-validation.json)
