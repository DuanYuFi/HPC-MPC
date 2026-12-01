# 单前向驻留态算子计时

Small 和 Medium 分别执行全部 12 和 24 个 block。单层诊断使用 `small-one-block`，保留完整词表、一个 block、最后的 LayerNorm 和 LM head。三个模型都使用两组交替的 `[2,8]` token，返回 CPU 可读取的 `[2,8,50257]` FP32 logits。权重、本方份额和两组输入都在预热前放入对应 GPU。

## P2 分段

先按 [单前向基准](README.md) 编译计划、准备份额和明文基线。用相同计划、部署、AES 实现、路由阈值和掩码分工顺序执行两次 `run.py mpc`。第一次使用普通 worker 作为无事件对照，第二次使用插桩 worker。下面的命令在仓库根目录执行，变量指向该模型的工件。

```bash
sf=experiments/resident-gpt2/single-forward
bash "$sf/profile-bounds.sh" "$size" "$plan" "${protocol_json:-}"
PROFILE_WORKER=1 bash "$sf/build-worker.sh" "$aes" "$work/p2-event-worker"
```

`profile-bounds.sh` 从实际模型导出 PPHLO，以相同能力配置重新生成 HAL 并逐字节核对。已有 PPHLO 可通过 `PROFILE_PPHLO` 指定。对于单层诊断，使用 `compile.sh` 在计划目录写出的 `profile.json` 作为 `protocol_json`。脚本依据本次模型的 embedding、投影、注意力矩阵乘、GeLU 和最后的 LM head 划分 HAL。它单独编译带标记的诊断计划，逐段核对原始串行 P2 命令的数量和签名，核对同一部署信封里的原始 P2 程序，并将哈希和覆盖范围写入 `$plan/profile/mapping.json`。

第二次运行在相同 `run.py mpc` 命令上把 `--worker` 改为上述事件 worker，并指定 `--profile-bounds "$plan/profile/bounds.txt" --output "$work/p2.json"`。若使用 variants 构建脚本，两个 worker 需使用相同的变体构建方法。三个容器均使用原始计划，仅 P2 在指定 CUDA Graph 节点记录事件。相邻事件间的执行时间包含 P2 在图内等待其他参与方的时间。PRG 段包含配置开启的生成、分发和接收等待。驻留份额复制段统计图内的设备复制。图启动前的 token 缓冲选择、batch header、P2 的最后主机复制以及跨方启动差等时间属于图事件外的墙钟差额。

## 单卡明文和汇总

```bash
CUDA_VISIBLE_DEVICES=0 python "$sf/profile-plain.py" --size "$size" --data "$data" --output "$work/fp32.json"
python3 "$sf/profile-summary.py" --mapping "$plan/profile/mapping.json" \
  --stock "$work/stock.json" --events "$work/p2.json" --plain "$work/fp32.json" --output "$work/summary.json"
```

明文按连续两批一组交替执行 stock 和 events，使两种模式都覆盖两个输入。默认各预热 2 批、正式测量 20 批，`--warmup` 和 `--formal` 可指定其他偶数。Small / Medium 的明文走原生 gather，单层历史诊断走 one-hot 矩阵乘。每个算子只在当前 CUDA stream 上记录事件，取得完整 CPU logits 后才读取每段事件；两种模式都检查完整参考输出。单卡事件段包含 GPU 执行期间可能出现的主机提交空隙。FP32 的逐段耗时和 P2 的逐段耗时均为时间区间，无法仅凭二者的差值分离通信、同步等待和计算。

`run.py` 把 P2 每请求的逐区间数据写到当次结果旁的 `p2-logs/stages.tsv`。汇总脚本核对仪器开关、部署计划、fixture、worker 类型、通信路由和事件顺序，在每个请求内累加同类阶段，再对正式请求计算 P50 和 P95。明文和三方各自的无插桩与插桩墙钟可以直接用于评估打点扰动。
