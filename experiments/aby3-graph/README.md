# V100 三方 CUDA Graph 推理

原 HAL worker 的基准使用三张 NVLink V100 运行 batch 128 的 784 → 128 → ReLU → 10 MLP。使用改进的 AES S 盒、单密钥批内 PRG 和每块 128 个线程，端到端 **P50 为 5.266 ms，P95 为 5.344 ms**。同机明文 P50 为 0.401 ms，MPC 为其 13.14 倍。[逐批样本与正确性验收](best-v100.json)

每条记录从输入持有方首次处理主机原始张量计到 P2 主机 FP32 logits 可读，包含权重、偏置和输入的每批暂存与上传。4 个独立会话各预热 2 批、计时 20 批、排空 1 批。另以 OpenSSL 校验掩码，并对照浮点和定点参考值检查输出。

预编译计划由 PCIe 测试机 上的 `mc` 生成，随后在阿里云使用同一份计划和同一份 `me` 原生 worker。V100 上 MPC 端到端 P50/P95 分别为 5.390/6.103 ms，明文 P50 为 0.335 ms，中位延迟比为 16.11 倍。CUPTI 对 digits 和 logits 分别追踪 8 批，三个 worker 各启动 8 次图。A100 两轮的 MPC P50 分别为 5.612 和 80.831 ms，明文 P50 为 0.335 和 4.778 ms。第二轮结束后观测到共享主机上有其他 GPU 负载。三组基准均为 batch 128，MPC 每个会话预热 2 批，4 个会话共测量 80 批。明文预热 50 批、测量 200 批。[计划哈希、验收和逐批样本](mplan-results.json)

使用 `src/me` 运行编译好的计划。用 `tests/mc/aby3_graph.py --model-dir <模型目录>` 验收，使用本目录的 `measure.py` 复测。模型目录需包含 logits.mplan。实验设置为 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`。

从仓库根目录执行以下命令。`build-worker.sh` 使用 CUDA Toolkit 构建 me 的 A100/V100 原生 worker，自定义 Toolkit 路径可设置 `CUDA_HOME`。模型编译需要项目的 mc 环境及 gpu-mpc-opt。

```bash
bash experiments/aby3-graph/build-worker.sh
mkdir -p build/models
src/mc src/first_example_logits.py --protocol aby3 -o build/models/logits.mplan
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python tests/mc/aby3_graph.py --model-dir build/models
python experiments/aby3-graph/measure.py --model-dir build/models
```
