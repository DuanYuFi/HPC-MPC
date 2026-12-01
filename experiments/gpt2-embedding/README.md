# GPT-2 单次前向的外部输入校验

本目录保存 2026-11-26 三张 V100-SXM2 32 GiB 上外部输入持有方实现的脚本、准确性与显存记录。Small、Medium、Large 均使用 seed 63 合成权重和交替的两组 token。[驻留单次前向实验](../resident-gpt2/single-forward/)

## 实验说明

驻留基准和部署验收可用 `measure.py fixture --size small --data build/data/small` 生成固定权重、两组 token 及对应的完整 FP32 logits。该入口仅写入数值参考，适用于 Small、Medium 和 Large。

- **协议与算子**：ABY3/FM64、18 位小数、TruncPrSp、常规 BOLT GeLU（`hal.gelu_a`），私有词嵌入由随机 one-hot 选择器与秘密矩阵乘实现。
- **输入模式**：独立的模型方与 token 方每批从主机读取明文，在实测中使用 OpenSSL 3 随机数生成器编码并分发算术份额给三个计算方；由 P2 解码并取回完整 logits（batch size = 2，序列长 = 8，seed 63 合成权重，预热 2 批、正式 20 批）。
- **版本说明**：完整复跑需要支持早期外部输入模式的 `mc`、`me` 和实验脚本。当前编译器已移除 `--external-inputs`。下面保留历史运行方式。

## 历史校验复现

在已安装兼容版本的 GPU 主机上（构建历史 `external-owner` 前需确保 `pkg-config` 能找到 OpenSSL 3 的 `libcrypto`，以复现实测的 OpenSSL 3 CSPRNG，否则会回退到 `arc4random_buf`），将 `PYTHON_BIN` 指向装有 CUDA PyTorch 与 NumPy 的实验 Python 环境，从仓库根目录运行：

```bash
PYTHON_BIN=/path/to/cuda-venv/bin/python bash experiments/gpt2-embedding/run.sh [输出目录]
```

默认输出目录为 `build/gpt2-onehot`。脚本会依次为 `small`、`medium`、`large` 编译带 `--external-inputs` 的执行计划，并分别调用 `measure.py plain` 与 `measure.py mpc` 完成明文基线生成、三方推理、200 ms 显存采样，并在 `validation.json` 中记录每批 804,112 个 logits 的 `max_abs`、MAE 与 top-1（实验汇总以 `max_abs <= 0.02` 为通过门槛，脚本本身仅记录误差、超限时不会自动报错退出）。

## 目录文件

- [run.sh](run.sh)：依次编译并运行 GPT-2 Small / Medium / Large 的一键脚本
- [measure.py](measure.py)：明文基线与外部输入模式 MPC 测量及误差记录脚本
- [results.json](results.json)：逐批 logits 校验、显存采样与执行计划哈希
