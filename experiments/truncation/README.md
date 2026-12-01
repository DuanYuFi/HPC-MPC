# Trunc1 与 TruncPrSp 的精度和通信开销

2026-11-24，阿里云三张 V100-SXM2 32 GiB。比较两种协议在 GPT-2 Large 上的 logits 精度，测试独立截断算子的通信、PRG、延迟和舍入偏差。另记录 Small、Medium 和 Large 的整网校验与显存峰值。两种截断协议的驻留性能对照待测。

## 详细报告

- [results-20261124.md](results-20261124.md)：GPT-2 Large 上 Trunc1 与 TruncPrSp 的误差及显存、超限坐标、单次截断通信/PRG 微基准与数值范围诊断
- [gpt2-table-20261124/report.md](gpt2-table-20261124/report.md)：TruncPrSp 下的 GPT-2 Small / Medium / Large 整网精度及显存

## 历史校验与微基准复现

使用 [benchmark.py](benchmark.py) 在独立结果目录中分别运行单卡 FP32 基线、GPT-2 Large 端到端对比和单次截断微基准（均运行 2 批预热 + 20 批正式测量；`plain` 与 `large` 分支以 300 ms 间隔采样显存，`micro` 分支仅记录延迟、消息量、PRG 与舍入偏差、不采样显存）。

- **协议与版本说明**：实际截断协议由 `large` 传入的已编译计划或 `micro` 传入的 `gpu-mpc-opt` 决定；`--label`（`old` 或 `new`）仅用于结果分组，`new` 还会启用相邻舍入断言。当前工作树中的脚本要求 `--plan` 指向包含 `P1.mplan`、`P2.mplan`、`P3.mplan` 的目录；历史 `results-20261124.json` 对应单文件计划格式，精确复跑历史数据应使用支持该计划格式的旧版脚本、编译器与执行器（Trunc1 组另需对应的旧计划或旧编译器）。

执行前请将 `LARGE_PLAN_DIR` 与 `GPU_MPC_OPT` 替换为实际路径：

```bash
# 1. 生成 seed 63 合成权重、输入与单卡 FP32 参考基线
python3 experiments/truncation/benchmark.py plain build/trunc-work

# 2. 运行 GPT-2 Large 端到端对比（--label 为 old 或 new）
python3 experiments/truncation/benchmark.py large build/trunc-work \
  --plan "$LARGE_PLAN_DIR" --label new

# 3. 运行 2x8x1280 与 2x8x50257 单次截断微基准
python3 experiments/truncation/benchmark.py micro build/trunc-work \
  --opt "$GPU_MPC_OPT" --label new
```

使用 [ranges.py](ranges.py) 可在明文 FM64 HAL 上针对两组公开合成输入沿各自固定种子的舍入轨迹检查截断前有符号整数范围（支持的 HAL 算子有限，结果反映这两条执行轨迹的范围检查）。

## 目录文件

- [benchmark.py](benchmark.py)：明文基线、GPT-2 Large 与单次截断微基准脚本
- [ranges.py](ranges.py)：截断前整数范围诊断脚本
- [results-20261124.json](results-20261124.json) / [gpt2-table-20261124/summary.json](gpt2-table-20261124/summary.json)：逐批误差、显存、微基准统计与执行计划哈希
