# ABY3 GeLU 实现对照

2026-11-26，PCIe 测试机 三张 A100 PCIe 40 GB。在同一 GPT-2 Small / Medium 上比较 tanh、BOLT、PUMA 与共享 A2B 变体，保留整网误差、每批 AES 块数及显存采样。五种实现的驻留性能待测。[误差归因与协议细节](report.md)

## 历史校验复现

- **版本要求**：实测采用早期外部输入模式和当时的 GeLU 补丁。完整复跑需要兼容该模式的编译器、执行器和脚本。当前的 `mc` 已移除 `--external-inputs`，`me` 也改为逐方入口。直接运行下方命令会在编译外部输入计划时失败。
- **Python 环境**：`./setup` 创建的 `build/mc-venv` 安装的是 CPU PyTorch；运行 `run.sh` 前须将 `PYTHON_BIN` 指向装有 CUDA PyTorch 与 NumPy 的实验环境。

下列命令记录历史运行方式，使用支持外部输入模式的 `gpu-mpc-opt` 和 GPU 执行器，从仓库根目录执行：

```bash
PYTHON_BIN=/path/to/cuda-venv/bin/python bash experiments/gelu/run.sh [输出目录]
```

脚本会为 `small` 与 `medium` 分别导出 PPHLO，通过 `benchmark_profile.py` 生成 5 种 GeLU 能力配置（`tanh`、`bolt`、`bolt-shared`、`puma`、`puma-shared`），编译计划并调用 `experiments/gpt2-embedding/measure.py` 运行 2 批预热 + 8 批正式测量，最后执行算子边界测试（`check_operator.py`）、纯 FP32 多项式替换诊断（`check_logits.py`）并汇总至 `results.json`。

## 目录文件

- [run.sh](run.sh)：完整复现脚本
- [benchmark_profile.py](benchmark_profile.py)：生成各 GeLU 变体的协议能力配置文件
- [check_operator.py](check_operator.py) / [check_logits.py](check_logits.py) / [collect.py](collect.py)：边界测试、明文误差归因与结果汇总脚本
- [report.md](report.md)：完整对照报告与分析
- [results.json](results.json) / [fp32-check.json](fp32-check.json)：逐批误差、掩码块数及明文诊断记录
