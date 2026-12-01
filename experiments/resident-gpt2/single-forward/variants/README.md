# 单次前向的协议与通信消融

所有变体使用 seed 63 的同一规格 GPT-2 合成权重，batch 2、序列长 8，两组 token 交替。三个容器各自从本卡已就绪的复制份额开始，P2 取得 `[2,8,50257]` 完整 FP32 logits。每次会话预热 2 批，再测 20 批。单卡 PyTorch 使用相同权重和 token，权重和输入同样预驻留 GPU。运行方法和权重、输入、参考输出准备见[单次前向基准](../README.md)。

| 要比较的因素 | `--cases` | 保持一致的路径 |
|---|---|---|
| GeLU | `baseline gelu-tanh gelu-bolt-shared gelu-puma gelu-puma-shared` | Small/Medium，算术 one-hot、TruncPrSp、混合收发、成对分工。`baseline` 的 GeLU 为常规 BOLT |
| 私有词嵌入 | `baseline embedding-compare` | 常规 BOLT、TruncPrSp、混合收发、成对分工。两个 selector 都驱动秘密表乘，比较版通过对每个词表下标求相等构造选择位 |
| 有符号定点截断 | `truncprsp trunc1` | 两份 Large 计划从同一 HAL 生成，沿用早期截断实验的 tanh GeLU 和比较选择器。其余计划优化沿用当前编译器 |
| 消息收发 | `local-copy local-hybrid local-fused` | Small/Medium，关闭成对掩码交换，两端均用位切 AES 独立生成整份掩码。可设 `--sessions 2` 反序再运行一轮 |
| 成对掩码分工 | `local-hybrid baseline` | 两组均使用位切 AES、混合收发、常规 BOLT 和算术 one-hot。分工组每端生成约一半掩码并与对端交换 |

若路由第一轮已完成，用相同顺序传入 `--cases local-copy local-hybrid local-fused --first-session 2 --sessions 1`，程序依次测量 fused、hybrid 和 copy，写入第二轮的 `*-2.json`。

三个收发变体都保留两两专用 CUDA VMM 邮箱。`local-copy` 给每条协议消息单独安排 Graph P2P memcpy 和发布通知。`local-fused` 对所有符合条件的消息使用单块融合拷贝和 release 通知。`local-hybrid` 按主线 NV1 的 448 KiB 和 NV2 的 192 KiB 阈值选路。融合核使用 NVSHMEM 3.3.9 的 `nvshmemi_memcpy_threadgroup`。历史裸机的 `nvshmemx_putmem_signal_block` 使用三方对称堆，三容器 VMM 变体保留了成对邮箱的访问范围。两套实现分别标注。执行器要求三个物理 V100 卡对都检测到已校准的 NVLink，逐向记录融合与普通拷贝的命令数。`local` 模式另外核对全六向实际绑定的本地位切 AES 核。

Trunc1 的实验编译器将原版 `truncate` 的函数体移植到当前 protocol lowering。常规编译器使用 TruncPrSp。验证工具要求截断两组的 HAL 哈希一致、三方计划的哈希集合不同。协议能力文件把选择的 GeLU 传至 HAL 和计划两个阶段，核对 HAL 中直接 GeLU 核的名称和调用数，以及算术 one-hot、截断算子的存在情况。tanh 和比较 selector 分别使用移除对应能力后的通用分解。

## 运行

以下命令在仓库根目录执行。`base` 是当前规格的 `compile.sh` 产物，含 `model.hal.mlir`、`binds.json` 和 `plans/`。`data`、`shares`、`plain` 和 `three` 指向该规格的公开 fixture、驻留份额、明文结果及三个服务的独立部署配置。

```bash
exp="$PWD/experiments/resident-gpt2/single-forward"
py="$HOME/.venvs/gpu-mpc/bin/python"
size=small
cases=(baseline gelu-tanh gelu-bolt-shared gelu-puma gelu-puma-shared embedding-compare local-copy local-hybrid local-fused)
bash "$exp/variants/build-worker.sh" "$work/worker-variants"
"$py" "$exp/variants.py" compile --size "$size" --base "$base" \
  --directory "$work/$size/variant-plans" --cases "${cases[@]}"
"$py" "$exp/variants.py" measure --size "$size" --base "$base" \
  --directory "$work/$size/variant-plans" --cases "${cases[@]}" \
  --data "$data" --shares "$shares" --plain "$plain" --deployment "$three" \
  --worker "$work/worker-variants" --output "$work/$size/variant-results"
```

复测历史截断时将 `size` 设为 `large`，选 `cases=(truncprsp trunc1)`，并更新各输入路径。`compile` 默认在每个规格的变体目录导出一份带参数名和持有方的 PPHLO。可用 `--pphlo` 传入已导出的同模型文件。`GPU_MPC_OPT` 指向具备当前 GeLU/协议能力的原生 HAL 工具，`RESIDENT_COMPILER` 和 `RESIDENT_TRUNC1_COMPILER` 可分别指定预构建的编译器。未指定时通过 Bazel 构建对应的实验 target。测量需保留 worker 旁边的 `.build.json`。

结果 JSON 记录全部 22 批的墙钟窗口、PRG 区间、最大绝对误差、MAE、16 个位置的 top-1 匹配数和各批是否通过。0.02 门槛应用于每批全部 804,112 个 logits 的最大绝对误差。PUMA 与 Trunc1 在历史测量中出现过超限，当前运行保留超限批的原始结果和时延，统计分母仍为全部 20 个正式批次。每场会话的 `*.audit.json` 关联实际结果哈希和检查过的路由/编译组合。运行异常和路线不符会使程序报错。

预训练 checkpoint 上的[十步生成](../../README.md)使用固定 prompt、batch 1、前缀长 7–16、每步重算，输出 token ID 和末步 logits。其逐算子边界和位切 PRG 机制可用于分析两类工作负载。延迟、精度阈值和明文分母须使用各自实验的配套记录。
