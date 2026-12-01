# 首次使用前复制驻留权重份额

默认编译器在输入节点处，把每一份 P1 权重分量从常驻显存复制到本批计算区。这个实验在编译期把同一条 D2D 指令移动到该临时量的首次本地消费者之前，然后由原有 `PlanArena` 按新的生命周期复用显存。每份权重仍逐批完整复制一次。P2 的两组交替 token 保持原排程。算子、其他指令的相对顺序、PRG 计数、通信、输出方式与 worker 沿用原实现。要求每方计划是串行依赖链。

在仓库根目录执行以下命令。`base` 指向原实验中包含 `model.hal.mlir`、`raw/` 的目录，`first` 指向本次新计划的空目录。对于明确指定协议配置生成的 HAL，将同一个协议 JSON 路径作为 compiler 的第三个位置参数。

```bash
m=experiments/resident-gpt2/single-forward/memory
bazel build "//$m:compiler"
mkdir -p "$first/raw"
"bazel-bin/$m/compiler" "$base/model.hal.mlir" "$first/raw"
PYTHONPATH=src python3 - "$first" <<'PY'
from pathlib import Path
import sys
from plan_set import publish_set
p = Path(sys.argv[1]); publish_set(p/'raw', p/'stage', p/'plans')
PY
c++ -std=c++17 -O2 -I. "$m/audit.cc" -o "$first/audit"
"$first/audit" "$base/raw" "$first/raw"
```

静态检查比较三方计划的非驻留复制指令顺序、输入复制集合、复制字节数、随机数计数和通信描述，允许计算区的相对偏移随生命周期重排而变化。以同一份 `shares`、同一 worker 运行三容器实验，并用每批解码的完整 logits 验证数值结果。结果应标明复制排程，跨模型对比使用相同排程。

截断消融使用 `bazel build //experiments/resident-gpt2/single-forward/memory:trunc1-compiler` 构建相同复制排程、Trunc1 截断的编译器。两种截断分别与其对应的原始排程进行静态比较。
