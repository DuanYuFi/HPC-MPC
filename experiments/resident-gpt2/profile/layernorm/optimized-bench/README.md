# Aliyun 三方 GPT-2 Small 双协议消融

同一 7-token prompt、同一预训练 checkpoint、相同三份驻留份额、同一 bitsliced AES worker 和相同 GPU 绑定下，按基线、双优化、仅公开除法、仅倒平方根的顺序独立启动会话。位于 ABY3 profile 的 `rsqrt_factors_b` 和 `round_div_pp` 控制这两项优化。基线三方计划的整文件 SHA-256 与既有部署完全一致。

每个请求运行 10 个生成步骤、250 次 LayerNorm。CUDA Graph 事件记录在 P2 的 PPHLO 阶段边界。映射采用诊断计划的标记，逐段核对实际串行命令签名及总数。核对后的原计划执行两次预热、十次正式请求。每个请求先累加 250 段 `norm_rsqrt` 及 500 段 `norm_divide`，再取正式请求的合计 P50。输入准备、输出对照和计时归档均在请求墙钟之外。每个请求和参考对照全部 17 个 token ID 和完整末步 logits（1 × 16 × 50,257），记录最大绝对误差、MAE 和 RMSE。十步请求墙钟覆盖三方最早开始直至 P2 的输出可由主机读取。

## 2026-12-03 实测结果

单位为 ms/十步请求，各列分别从正式请求取中位数。两项合计在每个请求内先求和。P95 使用线性插值。

| 启用项 | 倒平方根 P50 | 两次公开除法 P50 | 两项合计 P50 | 两项合计 P95 | 全部 LayerNorm P50 | 整请求 P50 |
|---|---:|---:|---:|---:|---:|---:|
| 基线 | 719.50 | 337.14 | 1056.66 | 1057.31 | 1238.59 | 4173.12 |
| 仅公开除法 | 720.16 | 34.73 | 754.87 | 755.75 | 937.01 | 3870.31 |
| 仅倒平方根 | 325.36 | 337.02 | 662.43 | 668.86 | 844.19 | 3778.94 |
| 两项同时启用 | 325.06 | 34.61 | 359.68 | 360.15 | 541.39 | 3474.23 |

**两项合计 P50 减少 696.99 ms/请求，超过 500 ms 门槛 196.99 ms。** 基线十个样本的最小/最大为 1056.18 / 1057.32 ms，双优化为 359.13 / 360.19 ms。端到端 P50 减少 698.89 ms。每组只有一个独立会话，样本波动反映该次会话内的热批次波动。

- 倒平方根的 P2 实际融合后图节点从每十步 355,250 个降至 134,000 个；本地 kernel 从 323,500 降至 110,000，出站协议载荷从 1,472,000 B 降至 1,403,000 B。两次公开除法相应从 180,980 个图节点降至 9,158 个，发送量从 184,000 B 降至 92,000 B。每个请求的预生成随机块从 902,408,914 降至 902,371,039。图节点数按本次 P2 两条有向 NV2 边的 192 KiB 阈值计算，并用每个会话的实际路由记录核对。
- 四种工况，每个请求的完整 17 个 token ID 均与明文相符，所有正式请求的末步 16 个位置的 logit top-1 均相同。与同一 FP32 参考比较，基线/双优化的正式请求平均 MAE 为 0.12939 / 0.13083，正式批次中的最大绝对误差为 0.32620 / 0.32872。共享定点输出有可测的近似和随机截断误差。
- 这次导出的完整模型四种 HAL 中均有零个运行期 `hal.round_div_pp` 操作，所有走专用公开除法的模型节点都是编译期常量。测量 worker 的构建早于为动态除法单列的计划 opcode 20；这四份模型计划未走该动态算子。在包含布尔分享分子支持的最终版本（48612d8）上重新编译相同 PPHLO，四种配置的 HAL 与测量版本逐字节一致，SHA-256 均与归档 manifest 匹配。

[原始读数、构建与计划哈希](measurements.tar.gz) · [统计与每个样本的合计耗时](summary.json) · [统计程序](summarize.py) · [精度误差计算](accuracy.py)

原始包解压后，使用 `python3 summarize.py <解压目录>` 重新生成统计。包中的 `stages.tsv` 是每个请求的逐段事件，`accuracy.json` 记录该请求的完整 logit 误差。

## 复测

从与[驻留实验](../../../README.md)相同的模型 PPHLO、预制份额和 `plain-output.npz` 开始。先构建 `//src/pphlo_to_hal/native:gpu-mpc-opt` 与 `//experiments/resident-gpt2:compiler`。对 `src/protocols/aby3/PlanWorker.cu` 应用 `experiments/resident-gpt2/resident-worker.patch`，在临时目录使用 `experiments/resident-gpt2/profile/instrument.py` 对生成的 Resident.cu 加入 P2 事件，然后按[bitsliced 实验](../../../bitsliced/README.md)的 NVCC 选项编译生成的 ProfileWorker.cu。以下命令假定这些程序和模型产物已存在，变量取绝对路径。

```sh
./src/mc experiments/spu-gpt2-comparison/generate.py --emit pphlo -o "$work/model.pphlo.mlir"
g++ -O2 -std=c++17 -I. experiments/resident-gpt2/profile/map.cc -o "$work/map"
bench="$PWD/experiments/resident-gpt2/profile/layernorm/optimized-bench"
mkdir -p "$work/plans" "$work/measured"
for k in baseline both division rsqrt; do
  python3 "$bench/compile-case.py" "$k" --repo "$PWD" --pphlo "$work/model.pphlo.mlir" \
    --opt "$opt" --compiler "$compiler" --mapper "$work/map" --output "$work/plans/$k"
  python3 "$bench/run-case.py" --output "$work/measured/$k" --compiled "$work/plans/$k" \
    --template "$template" --worker "$worker" --fixture "$fixture" --python "$torch_python"
done
```

`template` 为已部署的原 bitsliced 算子计时目录，含 `three/compose.json`、三方输入和驻留份额。运行脚本取自仓库的 `experiments/resident-gpt2/mpc.py`。`run-case.py` 为每次实验创建独立配置与输出目录，复用相同的只读输入。
