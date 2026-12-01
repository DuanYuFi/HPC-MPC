# 与 SPU 的十步解码校验

2026-11-30，阿里云三张 Tesla V100-SXM2 32 GiB，GPU 0/1/2，0↔1、0↔2 为 NV1，1↔2 为 NV2。三个后端使用相同的 GPT-2 Small checkpoint 和 7-token prompt，无 KV cache，贪心生成 10 个 token，比较 17 个 token ID 和末步完整 logits。

- 该次 HPC-MPC 实验使用三方 ABY3/FM64，每批生成 PRG 掩码。P1 持有权重，P2 持有输入并接收输出。20 个正式批次的 200 个新 token 均与明文一致，最大 logits 绝对误差为 0.33067。三卡最高采样显存为 30,618 MiB（250 ms 间隔）。[HPC-MPC 和明文的验证记录](results.json)
- SPU 0.9.3b0 CUDA 使用两个 PYU 持有输入和权重，三方执行 ABY3/FM64，驱动端重构。保持 `fxp_exp_mode=1` 和 16 个计算线程，正式批每方有 291 次 CUDA `MatMulAA` 调用。预热和正式批的 10 个新 token 均与明文一致，正式批末步 logits 最大和平均绝对误差为 0.93577 和 0.23741。三卡最高采样显存为 1,200 MiB（500 ms 间隔）。此版本的份额驻留在主机。[SPU 验证与派发记录](spu-cuda-results.json)

Flax/JAX、PyTorch 和 HPC-MPC 的同口径显存驻留时间见[十步解码实验](../resident-gpt2/README.md)。以下命令保留用于构建旧版执行器、准备 checkpoint 和复现数值校验。

## 历史校验复现

以下命令均从仓库根目录执行。准备数值参考使用当前版本的 `benchmark.py fixture`。历史 HPC-MPC 运行需要当时的编译器与 worker。需先按安装说明准备 `build/mc-venv`、Bazel 6.5.0 和 CUDA 执行器。明文命令使用本地 CUDA 12，需在库搜索路径中提供与 JAX 兼容的 CUDA 和 cuDNN（阿里云实测复用了 `~/.venvs/gpu-mpc` 中的 NVIDIA 库）。[根目录安装说明](../../README.md#安装方法)

### 1. 明文（Flax/JAX）与 HPC-MPC

```bash
root=$PWD
exp=experiments/spu-gpt2-comparison
work=$root/build/spu-gpt2-comparison
mkdir -p "$work/checkpoint"
python3.11 -m venv "$work/jax-venv"
py=$work/jax-venv/bin/python
"$py" -m pip install -i https://mirrors.aliyun.com/pypi/simple \
  'jax[cuda12-local]==0.4.34' 'flax==0.10.2' 'transformers==4.51.3' 'numpy==1.26.4' \
  'protobuf>=4,<5' 'cloudpickle==3.1.3' 'grpcio==1.85.4' 'multiprocess==0.70.19' \
  'termcolor==3.3.0' 'cachetools==8.0.4'

model=https://hf-mirror.com/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e
for file in config.json tokenizer.json tokenizer_config.json flax_model.msgpack; do
  curl -fLsS --retry 2 "$model/$file" -o "$work/checkpoint/$file"
done

export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
nvidia_site="$HOME/.venvs/gpu-mpc/lib/python3.11/site-packages/nvidia"
if [ -d "$nvidia_site" ]; then
  nvidia_libs=$(printf '%s:' "$nvidia_site"/*/lib)
  export LD_LIBRARY_PATH="$nvidia_libs$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
gpu0=$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$gpu0" JAX_PLATFORMS=cuda,cpu \
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME" \
  "$py" "$exp/benchmark.py" fixture "$work"
```

这一步校验 checkpoint 的 SHA-256，写出转换后的权重、输入 token 和十步解码参考 `plain-output.npz`。显存驻留实验从这套 fixture 开始。要复核历史执行计划的数值结果，另在相应版本的工作目录执行以下命令。

```bash
env -u VIRTUAL_ENV ./src/mc "$exp/generate.py" --protocol aby3 -o "$work/generate.mplan"
"$py" "$exp/benchmark.py" mpc "$work" --batches 22
```

历史脚本将 HPC-MPC 的执行记录与 `validation.json` 写入 `$work`，默认使用物理卡 0、1、2，前两批为预热。

### 2. 构建与运行 SPU 0.9.3b0 CUDA 密态

SPU 使用上游 commit `a1411c5489c5599f89b23fe84cdcb01232995b87`。在 Linux x86_64 构建机上以 CUDA Toolkit 12.9.86 应用 Volta 与 GCC 补丁并编译 CUDA 扩展（如 Bazel 6.5.0 由 `./configure` 安装在 `build/bazel-6.5.0/bin`，须将其加入 `PATH`）：

```bash
spu_src=$root/build/spu-0.9.3b0-volta
git clone --depth 1 --branch 0.9.3b0 https://github.com/secretflow/spu.git "$spu_src"
test "$(git -C "$spu_src" rev-parse HEAD)" = a1411c5489c5599f89b23fe84cdcb01232995b87
patch -d "$spu_src" -p1 < "$exp/spu-0.9.3b0-volta.patch"
patch -d "$spu_src" -p1 < bazel/spu-beaver-field-size.patch

CUDA_PATH=/usr/local/cuda-12.9 CUDA_HOME=/usr/local/cuda-12.9 \
  PATH="/usr/local/cuda-12.9/bin:$root/build/bazel-6.5.0/bin:$root/build/mc-venv/bin:$PATH" \
  PYTHON_BIN_PATH="$root/build/mc-venv/bin/python" \
  bazel --output_user_root="$root/build/bazel-cache" build '@spulib//spu:libspu.so' \
  --override_repository="spulib=$spu_src" --@rules_cuda//cuda:enable=true \
  '--@rules_cuda//cuda:archs=compute_70:sm_70,compute_70' \
  '--per_file_copt=libspu/(core|device|kernel|mpc/aby3|mpc/common|mpc/utils)/.*@-O2'
```

将 `bazel-bin/external/spulib/spu/libspu.so` 与上游 `examples/python/ml/flax_gpt2/3pc.json` 放到 V100 执行机的 `build/spu-gpt2-cuda-comparison/`。从执行机的 `build/mc-venv` 复制 `spu` 和 `libspu` 包到临时目录 `$cuda_work/python/` 并替换其中的 `spu/libspu.so`。若构建机与执行机分离，须在执行机重新设置 `root`、`exp`、`work`、`py` 和执行机的 `CUDA_HOME`，并确保 `$work/checkpoint/` 与明文阶段生成的 `$work/plain-output.npz` 均已就绪：

```bash
cuda_work=$root/build/spu-gpt2-cuda-comparison
spu_site=$(build/mc-venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
mkdir -p "$cuda_work/python"
cp -a "$spu_site/spu" "$spu_site/libspu" "$cuda_work/python/"
install -m 755 "$cuda_work/libspu.so" "$cuda_work/python/spu/libspu.so"

PYTHONPATH="$cuda_work/python" LD_LIBRARY_PATH="$CUDA_HOME/lib64" \
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu \
  YACL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
  "$py" "$exp/spu_cuda.py" --config "$cuda_work/3pc.json" \
  --work "$work" --output "$cuda_work/v100-gpt2" --gpus 0 1 2 \
  --steps 10 --batches 2 --threads 16 --trace-cuda
```

脚本会在输出目录写出 `run.json`、逐节点日志和 PPHLO（首样本为预热），日志中的 `SPU_ABY3_CUDA_MATMUL` 记录实际派发到 CUDA 的矩阵乘形状。显存可在独立进程中用 `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 500`（HPC-MPC 组使用 `-lms 250`）采样。

## 目录文件

- [benchmark.py](benchmark.py)：明文与 HPC-MPC 测量脚本
- [generate.py](generate.py)：HPC-MPC 十步贪心解码模型定义
- [spu_cuda.py](spu_cuda.py)：SPU CUDA 密态测量脚本
- [spu-0.9.3b0-volta.patch](spu-0.9.3b0-volta.patch)：SPU 0.9.3b0 Volta 构建补丁
- [results.json](results.json) / [spu-cuda-results.json](spu-cuda-results.json)：逐批输出、误差、显存与 CUDA 调用记录

## Table 4 的 SPU 密态协议窗口

[逐批结果](table4-results.json)记录了两批预热、七批正式推理的三方单调时钟时间戳、生成 token 和末步 logits 误差。SPU 0.9.3b0 的三方分别在独立容器中使用一张 V100，份额驻留在主机内存。权重与固定提示词在预热前分享一次。每批三方将份额装入运行时并同步，然后从最早进入 `Runtime.run` 计到最晚返回。这个窗口包含协议内通信及 CUDA 算子的主机与设备间传输。最终输出在窗口外重构并与明文参考比对。摘要取后七条 `vm_ms` 的中位数和线性插值 P95，`e2e_ms` 仅供诊断。

在配置相同的阿里云执行机上，从仓库根目录将以下文件复制到独立目录运行。启动脚本沿用本机已有的 CUDA SPU 构建、Python 环境、checkpoint 和 GPU 镜像。每次运行使用一个新目录。

```bash
suite=$(mktemp -d /root/projects/spu-table4.XXXXXX)
exp=experiments/spu-gpt2-comparison
cp "$exp"/{benchmark.py,spu_cuda.py,table4.patch,table4-run.sh} "$suite/"
(cd "$suite" && patch -p1 < table4.patch && bash table4-run.sh)
```
