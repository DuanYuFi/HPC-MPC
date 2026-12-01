# 三容器部署验收与 GPT-2 数值校验

2026-11-27 至 2026-11-28，阿里云三张 V100-SXM2 32 GiB。逐容器验证 GPU 授权、六向 VMM 邮箱及 MLP 输出，对 GPT-2 Small / Medium / Large 核查 logits、PRG 区间及路由。历史记录保留准确性、显存和硬件验收数据。[部署验收](report.md) · [驻留单次前向实验](../resident-gpt2/single-forward/)

## 历史校验复现

先按 [deploy/parties/README.md](../../deploy/parties/README.md) 构建 `plan-worker` 与 `gpu-mpc-me:local` 镜像，并生成三容器部署目录（如 `build/participants`）：

```bash
export CUDA_HOME=/usr/local/cuda
experiments/aby3-graph/build-worker.sh
deploy/parties/build-image.sh
python3 deploy/parties/configure.py --docker --directory build/participants --gpus 0 1 2
```

为目标模型规格（`small`、`medium`、`large`）编译三方执行计划，用 CUDA PyTorch 生成权重、两组 token 和对应的 FP32 参考 logits，再调用 `benchmark.py` 验证 2 个预热批和 20 个正式批。

```bash
env -u VIRTUAL_ENV ./src/mc src/gpt2-small.py --protocol aby3 -o build/plans/small

OMP_NUM_THREADS=4 "${CUDA_PYTHON:-python3}" experiments/gpt2-embedding/measure.py fixture \
  --size small --data build/data/small

mkdir -p build/results
python3 experiments/three-party-containers/benchmark.py \
  --size small \
  --deployment build/participants \
  --plans build/plans/small \
  --data build/data/small \
  --output build/results/gpt2-small.json
```

脚本会通过 `docker compose` 启动三方容器，以 200 ms 间隔用 `nvidia-smi` 采样显存，校验每批 804,112 个 logits 的最大绝对误差（≤ 0.02）与 PRG 区间，并输出汇总 JSON。

## 目录文件

- [benchmark.py](benchmark.py)：在已有三方 Compose 部署中运行并校验单个 GPT-2 规格
- [report.md](report.md)：单卡/三卡授权容器验收、裸机三终端对照与 PCIe 测试机 回归报告
- [gpt2-small.json](gpt2-small.json) / [gpt2-medium.json](gpt2-medium.json) / [gpt2-large.json](gpt2-large.json)：启用混合收发与成对掩码分工后的三容器 GPT-2 逐批误差、PRG 与计划哈希
- [aliyun-docker.json](aliyun-docker.json) / [aliyun-host-control.json](aliyun-host-control.json)：早期三容器验收与裸机对照逐批记录
