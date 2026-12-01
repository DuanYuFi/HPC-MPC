# CUDA IPC、NVSHMEM 与混合收发对照

2026-11-28，阿里云三张 V100-SXM2 32 GiB；0↔1、1↔2 为 NV2，0↔2 为 NV1。目录保留三对卡上的链路微基准、选路阈值、GPT-2 计划统计与精度校验。各收发后端在驻留单次前向上的性能待测。

## 详细报告

- [report.md](report.md)：纯 CUDA IPC 与纯 NVSHMEM 对照（GPT-2 Small / Medium 数值校验与 128 B – 32 MiB 往返微基准）
- [hybrid.md](hybrid.md)：混合收发阈值扫描（NV2 ≤ 192 KiB、NV1 ≤ 448 KiB 走 NVSHMEM，更大消息走 P2P memcpy）、GPT-2 路由计数与三对物理卡反序复测

## 复现说明

- **实验补丁与基线版本**：[worker.patch](worker.patch)（纯 NVSHMEM 补丁）与 [hybrid.patch](hybrid.patch)（在其基础上增加大消息 IPC 邮箱与按阈值选路的增量补丁）原本按顺序应用于混合收发合入前的源码（在当前快照上无法直接应用）。编译纯 NVSHMEM / 混合原型 worker 需启用 `-rdc=true` 并链接 NVSHMEM 3.3.9 的 `libnvshmem_device.a` 和 `libnvshmem_host.so.3`（GPT-2 运行需设 `NVSHMEM_SYMMETRIC_SIZE=5G`）。注：当前仓库主线的 `PlanWorker.cu` 已直接集成混合收发，融合发送复用现有成对邮箱（裸机默认 CUDA IPC，容器经 Unix socket 传递 CUDA VMM 描述符）。
- **往返微基准**：将 [pingpong.cc](pingpong.cc) 编译为 `pingpong` 可执行文件，在包含 `ipc/`、`nv/` 两份执行器工作树和 `pingpong` 的独立实验目录中，引用仓库脚本运行：

```bash
python3 "$REPO_ROOT/experiments/nvshmem/measure_links.py"
```

脚本在三卡会话中仅让 P1↔P2 往返传输测试载荷（`0,1,2` 测物理卡 0↔1 的 NV2，`2,0,1` 测物理卡 2↔0 的 NV1，P3 参与会话但不传输该往返数据），依次测试 128 B、12 KiB、384 KiB、32 MiB 的 32 次串行往返，每组预热 2 批、正式测 10 批并输出 `links.json`。

## 目录文件

- [gpt2.json](gpt2.json) / [hybrid-gpt2.json](hybrid-gpt2.json)：纯 IPC、纯 NVSHMEM 与混合收发的 GPT-2 逐批误差与 PRG 记录
- [links.json](links.json) / [hybrid-sweep.json](hybrid-sweep.json) / [hybrid-confirm.json](hybrid-confirm.json)：往返微基准、阈值扫描与三卡对反序复测数据
- [message-sizes.json](message-sizes.json)：GPT-2 Small / Medium 计划的消息大小分布与条数统计
