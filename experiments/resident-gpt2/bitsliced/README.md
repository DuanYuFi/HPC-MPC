# 三容器 GPT-2 的 bitsliced AES 对照实验

本实验在显存驻留的 GPT-2 Small 十步解码计划上比较两种 AES-128 计数器加密实现。每个版本使用三张 V100、三个容器，预热 2 次、正式测量 7 次。P2 的 CUDA 事件覆盖掩码生成及交换。请求墙钟计到 P2 主机可读取全部 token 和末步 logits。[工作负载与环境](../README.md) · [逐请求数据](results.json)

实验版替换负责成对生成和交换掩码的 `generateAndSendMasks`。每个线程用八个 32 位位平面同时加密两个独立的计数器块，每个线程块将 11 个轮密钥转成相同格式并放入共享内存。计数器查询、密钥、输出顺序以及跨卡交换均沿用原计划。实际运行中的六条有向交换记录保存在结果文件中。`Circuit.cuh` 将 BearSSL 0.6 的 32 位 Boyar–Peralta S-box 和 AES 线性层移植到 CUDA，文件内附上游许可证。[BearSSL 0.6 源码](https://bearssl.org/bearssl-0.6.tar.gz)

用仓库原版 `Aes.cuh` 作为标量参考，在 A100 和 V100 各校验 131,978 个计数器块，包括分段计数器、32 位进位、非对齐起点和末尾不足两块的 warp。每项都对照本地和发送缓冲区的全部 16 字节。以下命令在仓库根目录运行，`arch` 在 A100 上取 `sm_80`，在 V100 上取 `sm_70`。

```bash
exp="$PWD/experiments/resident-gpt2/bitsliced"
nvcc -std=c++17 -O2 -arch="$arch" -I"$PWD" "$exp/check.cu" -o "$bench/check"
"$bench/check"
```

构建实验 worker 时使用原逐算子实验的 `ProfileWorker.cu`，给编译命令增加下述头文件目录，将其排在仓库根目录之前。对照 worker 使用原头文件。两组在 P2 的 `/plan/bounds.txt` 中均只保留 `1 prg` 和 `3 end` 两行，在各自的三容器运行目录使用同一份计划和输入，运行九个请求。

```bash
overlay="$bench/include/src/protocols/aby3"
mkdir -p "$overlay"
cp "$exp/MaskExchange.cuh" "$exp/Circuit.cuh" "$overlay/"
nvcc -std=c++17 -O2 --cudart shared -arch=sm_70 \
  -I"$bench/include" -I"$PWD" -I"$PWD/build/nvshmem-3.3.9/nvidia/nvshmem/include" \
  "$profile/ProfileWorker.cu" src/protocols/aby3/Party.cc \
  -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$bench/worker"
```
