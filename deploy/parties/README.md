# 独立参与方部署

主机需要 Linux、Python 3.11 或更新版本、NVIDIA 驱动和 CUDA Toolkit。构建脚本通过 uv 安装固定版本的 NVSHMEM 3.3.9 设备头文件，已有安装可通过 `NVSHMEM_HOME` 指定。设备端块拷贝直接编入 worker，运行容器只需现有 CUDA 运行库。容器部署还需要 Docker Engine、Compose v2 和 NVIDIA Container Toolkit。编译机可与执行机分开。每次编译只向各方分发对应的计划。

```bash
./src/mc src/first_example_logits.py --protocol aby3 -o build/mlp-plans
export CUDA_HOME=/usr/local/cuda
experiments/aby3-graph/build-worker.sh
deploy/parties/build-image.sh
python3 deploy/parties/configure.py --docker --directory build/participants --gpus 0 1 2
for n in 1 2 3; do
  cp "build/mlp-plans/P$n.mplan" "build/participants/P$n/plan/P$n.mplan"
done
docker compose -f build/participants/compose.json up -d --pull never
```

将模型权重的 `.bin` 文件放进主机的 `P1/inputs`，将输入样例放进 `P2/inputs`。三个终端各执行一条命令。

```bash
docker compose -f build/participants/compose.json exec -T p1 ./me /plan/P1.mplan --config /etc/parties.toml --inputs /private
docker compose -f build/participants/compose.json exec -T p2 ./me /plan/P2.mplan --config /etc/parties.toml --inputs /private --output /results/logits.bin
docker compose -f build/participants/compose.json exec -T p3 ./me /plan/P3.mplan --config /etc/parties.toml
```

P2 的输出位于主机 `build/participants/P2/results/logits.bin`。三方独立超时，默认每个会话 300 秒。运行大型计划可用 `--timeout` 调整。`--probe-links` 使用相同的控制连接与显存映射，按发送方、接收方次序验证六个方向各 16 MiB 的数据。三方都加这个参数时只执行探针。

公共 TOML 配置记录各方的 TCP 地址与物理 GPU UUID。设置工具在宿主机查询每对卡的远程原子操作能力。每个计算容器仅挂载本方计划和私有输入。容器两两共享一个专用 Unix socket 目录，用于传递 CUDA VMM 文件描述符。TCP 控制通道传递每次会话新生成的成对密钥，部署假设宿主机和私有网络可信。运行于同一宿主机的参与方共享单调时钟时间基准。

在阿里云 V100 驱动 580.126.09 上，单卡设备授权会使 CUDA VMM 导入对端邮箱时报 `invalid device ordinal`。因此 Compose 给每个容器授权 `--gpus` 指定的三张卡，worker 通过 `CUDA_VISIBLE_DEVICES` 选择本方 UUID，跨卡只映射对端导出的邮箱。容器内其他进程也能选择这三张卡。已有部署可重新运行配置命令并执行 `docker compose up -d` 应用授权。裸机可省略 `--docker` 生成回环地址配置，直接用三个终端执行仓库中的 `src/me`。

在 V100 上，`me` 按配置中的物理 UUID 识别 NVLink。NV2 上不超过 192 KiB、NV1 上不超过 448 KiB 的单条消息在一个 kernel 内完成拷贝和通知。大消息使用图内 P2P memcpy，两条路径共用原有的成对邮箱。PCIe 或未识别链路沿用原收发路径。

单方 `--timings` 写入该方的原始记录，包括每个发送方向的阈值（字节）、融合发送和 P2P memcpy 的每批消息条数。实验汇总工具使用每批最早输入持有方的开始时刻，以及 P2 的完整输出可读取时刻。历史外部输入模式的 GPT-2 和 GeLU 跑分脚本需要兼容该模式的旧版编译器和执行器。
