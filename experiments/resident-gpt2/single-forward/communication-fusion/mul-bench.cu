// Replay two CUDA Graphs with identical local input shares and precomputed
// masks.
#include "src/protocols/aby3/CudaPrimitives.cuh"
#include <cuda_runtime.h>
#include <iostream>
#include <random>

using namespace gpu_mpc::aby3;
int main(int argc, char **argv) {
  bool chain = argc == 2 && std::string(argv[1]) == "--chain";
  if (argc != 1 && !chain)
    return 2;
  constexpr size_t n = 1024;
  uint64_t *p;
  checkCuda(cudaMalloc(&p, 13 * n * sizeof(*p)), "allocate tensors");
  std::mt19937_64 rng(63);
  std::vector<uint64_t> h(6 * n), result(n);
  for (auto &x : h)
    x = rng();
  checkCuda(cudaMemcpy(p, h.data(), h.size() * 8, cudaMemcpyHostToDevice),
            "upload shares and masks");
  auto at = [&](int k) { return p + k * n; };
  cudaStream_t stream;
  checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "stream");
  cudaGraph_t graphs[2];
  cudaGraphExec_t exec[2];
  for (int fused = 0; fused < 2; ++fused) {
    checkCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              "capture");
    for (int repetition = 0; repetition < (chain ? 128 : 1); ++repetition) {
      if (fused) {
        maskedProduct<false><<<8, 128, 0, stream>>>(at(12), at(0), at(1), at(2),
                                                    at(3), at(4), at(5), n);
      } else {
        auto op = [&](int dst, int a, int b, Binary kind) {
          elementwise<<<8, 128, 0, stream>>>(at(dst), at(a), at(b), n, kind);
        };
        op(6, 2, 3, Binary::Add);
        op(7, 0, 6, Binary::Mul);
        op(8, 1, 2, Binary::Mul);
        op(9, 7, 8, Binary::Add);
        op(10, 4, 5, Binary::Sub);
        op(11, 9, 10, Binary::Add);
      }
    }
    checkCuda(cudaStreamEndCapture(stream, &graphs[fused]), "end capture");
    checkCuda(
        cudaGraphInstantiate(&exec[fused], graphs[fused], nullptr, nullptr, 0),
        "instantiate");
    checkCuda(cudaGraphLaunch(exec[fused], stream), "verify launch");
    checkCuda(cudaStreamSynchronize(stream), "verify sync");
    checkCuda(cudaMemcpy(result.data(), at(11 + fused), 8 * n,
                         cudaMemcpyDeviceToHost),
              "download");
    for (size_t i = 0; i < n; ++i) {
      uint64_t expected = h[i] * (h[2 * n + i] + h[3 * n + i]) +
                          h[n + i] * h[2 * n + i] + h[4 * n + i] - h[5 * n + i];
      if (result[i] != expected)
        return 1;
    }
  }
  cudaFuncAttributes a{}, b{};
  checkCuda(cudaFuncGetAttributes(&a, elementwise), "stock attributes");
  checkCuda(cudaFuncGetAttributes(&b, maskedProduct<false>),
            "fused attributes");
  std::cout << "registers " << a.numRegs << " " << b.numRegs << "\nlocal_bytes "
            << a.localSizeBytes << " " << b.localSizeBytes << "\n";
  cudaEvent_t start, stop;
  checkCuda(cudaEventCreate(&start), "event");
  checkCuda(cudaEventCreate(&stop), "event");
  for (int round = 0; round < 22; ++round) {
    for (int slot = 0; slot < 2; ++slot) {
      int variant = (round + slot) % 2;
      checkCuda(cudaEventRecord(start, stream), "start");
      for (int j = 0; j < (chain ? 1 : 128); ++j)
        checkCuda(cudaGraphLaunch(exec[variant], stream), "replay");
      checkCuda(cudaEventRecord(stop, stream), "stop");
      checkCuda(cudaEventSynchronize(stop), "wait");
      float ms;
      checkCuda(cudaEventElapsedTime(&ms, start, stop), "elapsed");
      std::cout << round << " " << variant << " " << 1000 * ms / 128 << "\n";
    }
  }
  for (int i = 0; i < 2; ++i) {
    cudaGraphExecDestroy(exec[i]);
    cudaGraphDestroy(graphs[i]);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaStreamDestroy(stream);
  cudaFree(p);
}
