# GPT-2 显存驻留单前向基准

沿用原单前向实验的合成权重（seed 63）、两组交替的 int32 token 和相应 FP32 参考。Small、Medium、Large 均为 batch 2、序列长 8，每次请求向 CPU 返回全部 804,112 个 FP32 logits。每个会话独立预热 2 次，统计接下来 20 次请求的 P50 和线性插值 P95。

单卡 PyTorch FP32 在计时前装入权重和两组 token，默认使用原生 embedding gather。三个 GPU-MPC 容器均在计时前装入本方的模型及两组 token 的复制份额。每批从三个 worker 最早开始处理本批到 P2 主机收集完整 logits，包含选择显存中的 token 份额、图中份额复制、当批生成新掩码、计算、重构、解码和回传。各方通过宿主机同一单调时钟记录起止时间。文件读写、完整输出对照和会话初始化在热批计时以外。此基准与预训练 GPT-2 Small 的十步生成分别报告。

## 在部署主机上复现

从仓库根目录执行。使用已安装 CUDA PyTorch 的 Python 3.11、项目编译环境、NVSHMEM 头文件及现成的 `gpu-mpc-me:local` 镜像。下例用单独的输出目录，`data` 可直接指向原单前向基准的相应模型目录，其中含 `weights`、`tokens0`、`tokens1`、`ref0.npy` 和 `ref1.npy`。如需重建该公开 fixture，沿用原实验的脚本，生成两组输入及对应参考。

```bash
exp="$PWD/experiments/resident-gpt2/single-forward"
work="$PWD/build/resident-forward"
size=small
data="$work/fixtures/$size"
py="$HOME/.venvs/gpu-mpc/bin/python"
export CUDA_HOME=/usr/local/cuda CUDA_DEVICE_ORDER=PCI_BUS_ID

# 仅在缺少该规格的原 fixture 时运行
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$py" experiments/gpt2-embedding/measure.py \
    fixture --size "$size" --data "$data"

bash "$exp/compile.sh" "$size" "$work/$size/base"
bash "$exp/build-worker.sh" scalar "$work/worker-scalar"
bash "$exp/build-worker.sh" bitsliced "$work/worker-bitsliced"
python3 deploy/parties/configure.py --docker --directory "$work/$size/three" --gpus 0 1 2
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$py" "$exp/run.py" plain --size "$size" \
    --data "$data" --output "$work/$size/plain.json"
"$py" "$exp/run.py" prepare --bindings "$work/$size/base/binds.json" \
    --data "$data" --shares "$work/$size/shares"
for aes in scalar bitsliced; do
    "$py" "$exp/run.py" mpc --plans "$work/$size/base/plans" \
        --bindings "$work/$size/base/binds.json" --shares "$work/$size/shares" \
        --data "$data" --plain "$work/$size/plain.json" --worker "$work/worker-$aes" \
        --deployment "$work/$size/three" --output "$work/$size/$aes.json" --aes "$aes"
done
```

在 NVLink V100 上分别替换 `size` 为 `small`、`medium`、`large`。在 PCIe 测试机 的 PCIe A100 上使用 `scalar` 验证三容器，`bitsliced` 要求实际启用六条有向成对掩码交换。PCIe 测试机 的 Docker bridge 会改写容器间连接的源地址，可向 `mpc` 添加 `--internal-ipvlan-subnet <SUBNET_CIDR>` 启用隔离网络，参数需填宿主机上可用的子网和前缀长度。普通 Linux 账号运行时，runner 将默认容器用户及 IPC tmpfs 设为宿主 UID/GID，保留现有 capability 限制。每张 GPU 驻留本方两份 FM64 权重和工作区。准备时以固定大小分块编码，用系统随机数生成复制份额。每个环分量通过硬链接出现在两个持有它的参与方目录，每个容器仅挂载本方目录；同一规格的兼容计划可复用该套份额。

`compile.sh` 的可选第三个参数指定协议能力 JSON，将同一份配置用于 HAL 和最终计划。实验编译器可通过 `RESIDENT_COMPILER` 指定。配置实验 worker 可设置 `WORKER_SOURCE`、`MASK_EXCHANGE_HEADER` 或 `PROFILE_WORKER=1`。分段计时使用 `run.py mpc --profile-bounds FILE`，逐段读数写入对应的 `*-logs/stages.tsv`。要复现使用明文 one-hot 的算子对照，可在 `plain` 子命令上传入 `--embedding one-hot` 并单独命名基线输出。

正式运行前校验 worker 二进制 SHA-256 及构建记录中所用的 AES 实现。结果记录每批两组输入的序号、三方主机原始时间窗、协议窗口、P2 输出就绪时间、实际 PRG 区间、最大误差、MAE 和 16 个位置上的 top-1 一致数。默认精度门槛为最大绝对误差 ≤ 0.02，精度超限时先保存全部请求再返回失败。对专门研究近似算子或截断失败率的对照，`--allow-accuracy-failures` 保留所有超限批次并允许后续实验继续。GPU 已用显存每 200 ms 采样一次，包含初始化和同卡其他进程占用。

## 单层 GPT-2 Small 诊断

`small-one-block` 保留全词表嵌入、Small 的第一个 768 维、12 头 Transformer block、最后的 LayerNorm 与 LM head。旧 A100 实验先以 seed 63 初始化整个 12 层模型，再取第一层。精确 fixture 包括归档中的 16 份权重、两组 token 和两个完整 FP32 参考。它们的 SHA-256 均保存在 [one-block-fixture.sha256](one-block-fixture.sha256)。

```bash
# small 是上文完整 Small 的原 fixture，refs 中放下列两个历史参考
# 单层参考 logits 示例：build/gpt2-op-profile/one/ref{0,1}.npy
size=small-one-block
data="$work/$size/data"
python3 "$exp/one-block-fixture.py" "$small" "$refs" "$data"
bash "$exp/compile.sh" "$size" "$work/$size/base"
CUDA_VISIBLE_DEVICES=0 "$py" "$exp/run.py" plain --size "$size" --embedding one-hot \
    --data "$data" --output "$work/$size/plain-one-hot.json"
```

该编译目标使用比较选择器、tanh GeLU 与 TruncPrSp。沿用上文的 `prepare`、`configure.py` 与 `mpc` 命令，并将 `--plain` 指向本单层模型的 `plain-one-hot.json`。需和其他规格的 gather 基线对照时，单独保存本模型的 `--embedding gather` 实测。本组在 V100 上按显存驻留口径运行 2+20；旧诊断来自 A100 上的 2+8。其他协议及收发对照见[变体实现与核验](variants/README.md)。

公开结果及诊断包中的机器标识（例如 GPU UUID）使用替代值。
