# 协议实现回归

## 公开位映射与编译器

在 macOS arm64 上以 Clang 19.1.6、C++17 和未定义行为检查器运行 `rsqrt_factors_test`。该测试按原有的位反转、奇偶分拆、奇偶校验和乘法计算参考因子。零输入及全部 64 种最高位位置的两个原始 FM64 因子均完全一致。每种前缀另用 100 组三份随机异或分享重构，共 6,500 组，结果全部一致。

在 Linux x86-64 上用 GCC 13.3.0、缓存的 LLVM/MLIR 和 SPU 0.9.3b0 构建原生编译器。在现有 lowering 和协议回归中运行 19 个测试，18 个通过。MLP CLI 测试因预构建模型及配套工具的前置检查而跳过。上游用例测试在 minimal 和 ABY3 配置下分别编译了 88 个 SPU 执行器案例。可选的 SPU HAL 差分执行器在该环境缺少链接目标，本轮未运行该执行器。

从只有一个秘密 `pphlo.rsqrt` 的 `tensor<65xf32>` 程序生成 HAL，执行 HAL verifier 后读取三方协议图。下表中的消息数按图中三方接收的 `Transfer` 节点计数。一条发送和对应接收只计一次。

| 每次 rsqrt | 原 lowering | 新 lowering |
|---|---:|---:|
| HAL 操作 | 530 | 65 |
| B2A | 3 | 1 |
| 秘密算术乘法 `mul_aa` | 7 | 5 |
| 算术截断 `trunc_a` | 6 | 6 |
| 三方合计消息 | 194 | 145 |
| 三方合计载荷（65 个输入，字节） | 100,880 | 95,680 |

P1、P2、P3 的发送次数分别从 66、64、64 降至 49、48、48。打包转换中的消息各携带两行数据。

对 194 元素的单算子 PPHLO，使用相同源文件路径编译，关闭 `rsqrt_factors_b` 时，新编译器与原编译器产生的 HAL 逐字节相同。

## 独立 rsqrt 的三方执行

对原协议和新协议分别运行 CPU fixture 与三张 Tesla V100-SXM2-32GB 的 GPU fixture。输入为 194 个原始 FM64 字，包含零、全一字、每个最高位、各位长中的随机值和上界。直接生成三份随机算术份额作为输入，保留了仅用 float32 接口无法表达的整数边界。每个后端和协议用不相交的两个 PRG 计数器区间运行两次。四次重构均通过，共 776 个输出字/后端。两个协议在各自的 CPU/GPU 执行中发送了相同的消息，两个批次的 24 个输出份额数组逐字节相同。

每批 105 个输入位于数学近似域内。与解码后真实倒平方根比较，原协议和新协议在这两批的最大相对误差分别为 0.127426% 和 0.058372%，均在 0.18884% 的全域上界内。两协议的随机舍入所用掩码分配不同。这两个样本误差仅用于数值回归。每批另外 89 个输入覆盖零、超出 36 位定标范围的正数及负数，两协议均返回编码零。

## 公开除法

带未定义行为检查的 C++17 测试核对 100,000 个固定种子的有符号分母、k=0…62 的 ±(2ᵏ±1)、零及有符号边界。检查倒数系数取整和分段系数的重组，并覆盖公开宽度 768、1024、1280 的整倍数附近和实际观测范围内的分子。新增的原生编译器 `test_public_division` 在 Linux 上单独通过，覆盖负除数、0.25 和 minimal 配置回退。

混合公开向量的 CPU 和三张 V100 测试覆盖 8 个元素、3 组随机算术分享、2 个不重叠 PRG 区间，每个后端核对 48 个结果及所有复制份额。向量包括正负和零除数、可精确计算的二次幂、极小除数及非整数。逐个非零分母按整数分数核对误差界。生成的三个 party plan 各含一个公开取整除法命令（MPLAN opcode 20）。

## 复核命令

仓库根目录下可用以下命令复核。GPU fixture 需要三张互相可访问的 GPU。

```bash
bazel test //tests/mc:rsqrt_factors_test //tests/mc:public_division_test
bazel build --@rules_cuda//cuda:enable=true --@rules_cuda//cuda:archs=sm_70 \
    //:gpu-mpc-opt //tests/mc:aby3_cpu_fixture //tests/mc:aby3_gpu_fixture
opt="$PWD/bazel-bin/src/pphlo_to_hal/native/gpu-mpc-opt"
fixture="$PWD/bazel-bin/tests/mc/aby3_gpu_fixture"
GPU_MPC_OPT="$opt" SPU_SOURCE="$SPU_SOURCE" python3 -m unittest -v \
    src.pphlo_to_hal.test_hal_compiler.HalLoweringTest src.pphlo_to_hal.test_protocol
python3 tests/mc/rsqrt_graph.py "$opt" bazel-bin/tests/mc/aby3_cpu_fixture
python3 tests/mc/rsqrt_graph.py "$opt" "$fixture"
python3 tests/mc/public_division_graph.py "$opt" bazel-bin/tests/mc/aby3_cpu_fixture
python3 tests/mc/public_division_graph.py "$opt" "$fixture"
```
