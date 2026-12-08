# GPT-2 Small 显存驻留基准

工作负载沿用 SPU 示例。预训练 Flax checkpoint 的 SHA-256 为 `192e8257ae9e8f796f764630f4a488a6a16d1461762d62b49ef7405df951a283`。固定 prompt 为 `I enjoy walking with my cute dog`，batch size 为 1。每次请求从相同的 7 个 token 开始，不使用 KV cache，对长度 7 至 16 的前缀执行完整前向并贪心生成 10 个 token。主机输出为 17 个 token ID 和最后一次前向的完整 FP32 logits，形状为 `[1,16,50257]`。

明文和 HPC-MPC 从显存中的输入和权重就绪开始计时，直到主机可读两个输出。明文用同一台 V100 主机上的物理卡 0，HPC-MPC 在三张通过 NVLink 相连的 V100-SXM2 32 GiB 上用三个 Docker 容器运行。明文两项分别使用 PyTorch 原生 embedding gather 和 SPU 示例的 Flax/JAX 调用方式。两者都从同一 checkpoint 加载，逐批比对参考 token 与 logits。

HPC-MPC 的基准专用编译器读取相同十步模型的 HAL，启用 ABY3 已实现的外部算术份额输入。实验准备脚本对公开 checkpoint 和固定 prompt 做 FM64/fxp18 编码，生成三个加法分量，分别向每个容器提供本方的两份复制分量。执行器在会话初始化时一次性将份额上传本方 GPU，热批从这些显存缓冲区读取。批内计入份额的设备内复制、全新 PRG 区间的掩码生成及交换、协议执行、P2 重构解码与结果回传。计时取三方最早进入本批到 P2 主机输出就绪。各方在同一宿主机使用单调时钟。SPU 0.9.3b0 密态的运行时持有主机份额并将部分 MatMulAA 交给 CUDA，此处没有可供该运行时使用的显存驻留输入路径。

## 技术报告结果

各组预热 2 次。HPC-MPC 使用融合内核与 bitsliced AES。SPU CUDA ABY3 的协议窗口取输入就绪后最早进入 `Runtime.run` 到最晚返回，输入分发和输出重构在窗口之外。

| 后端 | 正式请求 | P50 / P95（ms） | 末步 logits 最大绝对误差 | 新 token 一致 |
|---|---:|---:|---:|---:|
| [PyTorch FP32](torch.json) | 20 | 91.61 / 91.72 | 8.0109e-05 | 200/200 |
| [SPU 示例 Flax/JAX FP32](flax.json) | 20 | 3,277.23 / 3,403.99 | 6.1035e-05 | 200/200 |
| [HPC-MPC](profile/layernorm/paper-tables/table4-fused.json) | 7 | 2,336.43 / 2,336.98 | 0.33180 | 70/70 |
| [SPU CUDA ABY3（协议窗口）](../spu-gpt2-comparison/table4-results.json) | 7 | 100,182.74 / 100,765.61 | 0.95578 | 70/70 |

HPC-MPC 请求 P50 是 PyTorch FP32 的 25.51×、Flax FP32 的 0.71×。

## 2026-12-01 历史对照

| 后端 | P50（ms） | P95（ms） | 末步 logits 最大绝对误差 |
|---|---:|---:|---:|
| [PyTorch FP32](torch.json) | 91.61 | 91.72 | 8.01086e-05 |
| [SPU 示例 Flax/JAX FP32](flax.json) | 3,277.23 | 3,403.99 | 6.10352e-05 |
| [HPC-MPC ABY3 三容器](mpc.json) | 6,674.75 | 6,679.32 | 0.34259 |

三组各 20 个正式样本的 200 个新 token 均与固定 prompt 的参考输出一致。P95 使用线性插值。

[历史十步逐算子实测与分布](profile/README.md)

## 复现

先按相邻 `spu-gpt2-comparison` 实验准备 checkpoint、转换后的权重、token 和 `plain-output.npz`。下例在仓库根目录执行，`work` 为原实验的绝对输出路径，`bench` 为本实验的独立工作目录。Python 环境和 CUDA 动态库设置沿用原实验，分别指定 PyTorch CUDA Python 和 Flax/JAX CUDA Python。

```bash
exp=$PWD/experiments/resident-gpt2
mkdir -p "$bench/raw"
./src/mc experiments/spu-gpt2-comparison/generate.py --protocol aby3 --emit hal \
  --bindings "$bench/binds.json" -o "$bench/model.hal.mlir"
bazel build //experiments/resident-gpt2:compiler
bazel-bin/experiments/resident-gpt2/compiler "$bench/model.hal.mlir" "$bench/raw"
PYTHONPATH=src python3 -c 'from pathlib import Path; import sys; from plan_set import publish_set; p=Path(sys.argv[1]); publish_set(p/"raw",p/"staged",p/"plans")' "$bench"
CUDA_VISIBLE_DEVICES=0 "$torch_python" "$exp/plain.py" torch "$work" "$bench/torch.json"
CUDA_VISIBLE_DEVICES=0 "$jax_python" "$exp/plain.py" flax "$work" "$bench/flax.json"
python3 deploy/parties/configure.py --docker --directory "$bench/three"
"$torch_python" "$exp/prepare.py" "$work" "$bench/binds.json" "$bench/three"
patch -o "$bench/Resident.cu" src/protocols/aby3/PlanWorker.cu < "$exp/resident-worker.patch"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O2 --cudart shared -gencode arch=compute_70,code=sm_70 \
  -I"$PWD" -I"$PWD/build/nvshmem-3.3.9/nvidia/nvshmem/include" "$bench/Resident.cu" \
  src/protocols/aby3/Party.cc -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$bench/worker"
(cd "$bench" && "$torch_python" "$exp/mpc.py" "$work")
```
