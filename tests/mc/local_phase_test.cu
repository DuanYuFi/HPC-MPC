// FM64 boundary words, non-square edge tiles and grid-stride iteration.
#include "src/protocols/aby3/CudaPrimitives.cuh"
#include "src/protocols/aby3/WordKernel.h"
#include <iostream>

using namespace gpu_mpc::aby3;
int main() {
  constexpr size_t rows = 37, cols = 65, n = rows * cols;
  std::vector<uint64_t> host(4 * n);
  const uint64_t shifts[] = {0, 1, 63, 64, 65, 1ULL << 32, UINT64_MAX};
  for (size_t i = 0; i < n; ++i) {
    host[i] = 0x9e3779b97f4a7c15ULL * (i + 1);
    host[n + i] = shifts[i % 7];
  }
  uint64_t *data;
  checkCuda(cudaMalloc(&data, host.size() * 8), "allocate");
  checkCuda(cudaMemcpy(data, host.data(), 2 * n * 8, cudaMemcpyHostToDevice),
            "upload");
  Layout map{};
  map.rank = 2;
  map.dimensions[0] = cols;
  map.dimensions[1] = rows;
  map.strides[0] = 1;
  map.strides[1] = cols;
  transposePair<<<1, 128>>>(data + 2 * n, data + 3 * n, data, data + n, n, map);
  auto download = [&] {
    checkCuda(cudaMemcpy(host.data() + 2 * n, data + 2 * n, 2 * n * 8,
                         cudaMemcpyDeviceToHost),
              "read output");
  };
  download();
  for (size_t i = 0; i < n; ++i) {
    size_t src = (i % rows) * cols + i / rows;
    if (host[2 * n + i] != host[src] || host[3 * n + i] != host[n + src])
      return 1;
  }
  WordKernels kernels;
  std::vector<WordOp> ops = {{Word::Load, 0},
                             {Word::Load, 1},
                             {Word::Left, 0, 1},
                             {Word::Right, 0, 1},
                             {Word::Select, 0, 2, 3},
                             {Word::Store, 2, 4},
                             {Word::Literal, 0, 0, 0, 0, 63},
                             {Word::Arithmetic, 0, 6},
                             {Word::Store, 3, 7}};
  gpu_mpc::plan::Bytes code(ops.size() * sizeof(WordOp));
  std::memcpy(code.data(), ops.data(), code.size());
  auto func = kernels.get(code, 4);
  size_t count = n;
  uint64_t *p[] = {data, data + n, data + 2 * n, data + 3 * n};
  void *args[] = {&count, &p[0], &p[1], &p[2], &p[3]};
  checkDriver(
      cuLaunchKernel(func, 1, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr),
      "replay phase");
  download();
  for (size_t i = 0; i < n; ++i) {
    auto value = host[i], shift = host[n + i];
    auto expected =
        element(value & 1 ? Binary::Right : Binary::Left, value, shift);
    if (host[2 * n + i] != expected ||
        host[3 * n + i] != shiftWord(value, {63, ShiftKind::Arithmetic}))
      return 1;
  }
  checkCuda(cudaFree(data), "release");
  std::cout << n << " paired transpose and FM64 shift/select outputs match\n";
}
