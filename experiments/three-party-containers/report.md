# 独立参与方执行验收

2026-11-27，阿里云 V100-SXM2 32 GiB 的 GPU 0、1、2 两两通过 NVLink 相连，0↔1 和 1↔2 为 NV2，0↔2 为 NV1。GPU 3 留空。驱动版本 580.126.09，CUDA Toolkit 12.8，Docker Engine 29.1.3，Compose 2.40.3，NVIDIA Container Toolkit 1.20.2。

## 三个单卡容器

三方分别通过 Docker 的 GPU device request 绑定一个完整 GPU UUID。逐容器检查了 `nvidia-smi` 和设备节点，三个容器各只看到物理卡 0、1、2 中的一张。P1 挂载了 MLP 权重和 GPT-2 权重，P2 挂载了 MLP 输入和两组 token，P3 无私有输入挂载。三个容器的有效 Linux capabilities 均为零。

在这个权限范围内，TCP 握手成功。两种显存导入均在第一次跨设备导入失败，传统 `cudaIpcOpenMemHandle` 返回 `invalid device context`，跨 Unix socket 传递 VMM 描述符后的 `cuMemImportFromShareableHandle` 返回 `invalid device ordinal`。因此单卡硬隔离容器尚无端到端模型耗时。

## 三卡授权容器

2026-11-28，每个容器获准访问物理卡 0、1、2，P1、P2、P3 的 worker 分别选择卡 0、1、2。容器使用 CUDA VMM 共享邮箱，各自保留独立 PID namespace。六向探针分别校验了 16 MiB。两层 MLP（784 → 128 → 10）在 batch 128、无预热的单批验收中，从首个持有方读取主机输入到 P2 主机可读 logits 用时 6.13 ms。该批通过浮点和定点参考校验，最大绝对误差为 1.33 × 10⁻⁵。

GPT-2 Small 使用种子 63 的合成权重与交替的两组 token，batch 2、序列长 8，每批在图内生成 PRG。含预热的 22 批 logits 最大绝对误差为 0.01425。[容器验收记录](aliyun-docker.json)

## 裸机三终端对照

三个独立的 `me` 入口按 UUID 选择本方 GPU，使用传统 CUDA IPC 邮箱。P1 持有权重，P2 持有 token 并取得 logits。GPT-2 Small 使用相同输入和权重、BOLT GeLU 和算术 one-hot，20 个正式批次的全部 logits 均通过最大绝对误差 ≤ 0.02 的门槛。六向探针逐条写入 16 MiB，接收方逐字验证。对每个发送方单独使用 Nsight Compute 采集 `probeWrite` 的 `nvltx__bytes_data_user.sum`，六个方向均为 16,777,216 字节。[误差和硬件计数](aliyun-host-control.json)

## PCIe 测试机 回归

三条编译路径（PyTorch、PPHLO、HAL）在每方生成字节相同的计划。三个终端乱序启动 MLP，P2 返回 5,120 字节的 FP32 logits，P1 和 P3 的标准输出均为空。延迟注入回放通过 12 批，MLP 回归通过 8 批，最大绝对误差 1.48×10⁻⁵。PCIe 环境的通知标志使用每对参与方专用的 tmpfs 页。缺席、混用计划集、强制终止 worker 三种故障均导致相关进程在超时内退出，已有输出文件保持完整。
