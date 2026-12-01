#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "src/protocols/aby3/Encode.h"

using namespace gpu_mpc::aby3;

struct Sample { float value; uint64_t word; float decoded; };
__global__ void convert(Sample *samples) {
  auto &s = samples[threadIdx.x];
  s.word = encodeFloat(s.value);
  s.decoded = decodeFloat(s.word);
}

int main() {
  const float inf = std::numeric_limits<float>::infinity();
  const std::array<float, 13> inputs = {0, -0.f, 0x1.cp-18f, -0x1.cp-18f, 0.1f, -0.1f,
      0x1p44f, -0x1p44f, inf, -inf, std::numeric_limits<float>::quiet_NaN(), 1, -1};
  constexpr int64_t limit = int64_t{1} << 62;
  const std::array<int64_t, 13> words = {0, 0, 1, -1, 26214, -26214, limit-1,
      -limit, limit-1, -limit, 0, 262144, -262144};
  std::array<Sample, 13> host{};
  for (size_t i = 0; i < host.size(); ++i) host[i].value = inputs[i];
  Sample *device;
  if (cudaMalloc(&device, sizeof(host)) != cudaSuccess ||
      cudaMemcpy(device, host.data(), sizeof(host), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  convert<<<1, host.size()>>>(device);
  if (cudaMemcpy(host.data(), device, sizeof(host), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device) != cudaSuccess) return 1;
  for (size_t i = 0; i < host.size(); ++i)
    if (host[i].word != uint64_t(words[i]) ||
        host[i].decoded != float(std::ldexp(double(words[i]), -18))) {
      std::fprintf(stderr, "codec mismatch at sample %zu\n", i);
      return 1;
    }
}
