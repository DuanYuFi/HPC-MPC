#pragma once

#include <algorithm>
#include <limits>
#include <ostream>
#include <sys/mman.h>
#include <unistd.h>
#include <cuda/atomic>
#include "src/protocols/aby3/Encode.h"
#include "src/protocols/aby3/Party.h"
#include "src/protocols/aby3/BatchedRandom.cuh"

namespace gpu_mpc::aby3 {
namespace {
struct Stream {
  unsigned device = 0;
  cudaStream_t handle = nullptr;
  ~Stream() {
    if (handle) {
      cudaSetDevice(device);
      cudaStreamDestroy(handle);
    }
  }
};


__device__ size_t firstIndex() { return size_t(blockIdx.x) * blockDim.x + threadIdx.x; }
__device__ size_t stride() { return size_t(gridDim.x) * blockDim.x; }

__global__ void pairRandom(uint64_t *out, size_t words, uint64_t start,
                           uint64_t highKey, uint64_t lowKey) {
  for (size_t i = firstIndex(); 2 * i < words; i += stride()) {
    uint8_t block[16];
    aes::encryptCounter(block, start + i, highKey, lowKey);
    for (int half = 0; half < 2 && 2 * i + half < words; ++half) {
      out[2 * i + half] = aes::loadWord(block + 8 * half);
    }
  }
}

__global__ void elementwise(uint64_t *out, const uint64_t *a, const uint64_t *b,
                       size_t count, Binary op) {
  for (size_t i = firstIndex(); i < count; i += stride())
    out[i] = element(op, a[i], b[i]);
}

__global__ void matmul(uint64_t *out, const uint64_t *a, const uint64_t *b,
                       size_t count, size_t cols, size_t inner) {
  for (size_t i = firstIndex(); i < count; i += stride()) {
    uint64_t sum = 0;
    for (size_t k = 0; k < inner; ++k)
      sum += a[(i / cols) * inner + k] * b[k * cols + i % cols];
    out[i] = sum;
  }
}

__global__ void shift(uint64_t *out, const uint64_t *in, size_t count, Shift op) {
  for (size_t i = firstIndex(); i < count; i += stride()) out[i] = shiftWord(in[i], op);
}

__global__ void layout(uint64_t *out, const uint64_t *in, size_t count, Layout map) {
  for (size_t i = firstIndex(); i < count; i += stride()) out[i] = in[map.source(i)];
}

__global__ void concatenate(uint64_t *out, const uint64_t *a, const uint64_t *b,
                            size_t count, Join join) {
  for (size_t i = firstIndex(); i < count; i += stride()) out[i] = join.get(i, a, b);
}

__global__ void rsqrtFactors(uint64_t *out, const uint64_t *prefix, size_t n) {
  for (size_t i = firstIndex(); i < n; i += stride()) {
    uint64_t normalization, correction;
    rsqrtFactorWords(prefix[i], normalization, correction);
    out[i] = normalization;
    out[n + i] = correction;
  }
}

__global__ void rotateKernel(uint64_t *out, const uint64_t *table, const uint64_t *amount,
                             size_t n, size_t width, size_t period) {
  for (size_t i = firstIndex(); i < n; i += stride()) {
    size_t row = i / width;
    out[i] = table[row * period + ((i % width - amount[row]) & (period - 1))];
  }
}

__global__ void widenInput(const int32_t *raw, uint64_t *words, size_t n) {
  for (size_t i = firstIndex(); i < n; i += stride()) words[i] = uint64_t(int64_t(raw[i]));
}

__global__ void fill(uint64_t *out, size_t count, uint64_t value) {
  for (size_t i = firstIndex(); i < count; i += stride()) out[i] = value;
}

__global__ void selectLocal(uint64_t *out, const uint64_t *choice, const uint64_t *m0,
                            const uint64_t *m1, size_t count) {
  for (size_t i = firstIndex(); i < count; i += stride())
    out[i] = (choice[i] & 1) ? m1[i] : m0[i];
}


struct Mailbox {
  void *local = nullptr;
  void *remote = nullptr;
  void open(Party &party, unsigned peer, size_t bytes) {
    checkCuda(cudaMalloc(&local, std::max<size_t>(bytes, 1)), "allocate edge mailbox");
    cudaIpcMemHandle_t exported, received;
    checkCuda(cudaIpcGetMemHandle(&exported, local), "export mailbox");
    party.write(peer, &exported, sizeof(exported));
    party.read(peer, &received, sizeof(received));
    checkCuda(cudaIpcOpenMemHandle(&remote, received, cudaIpcMemLazyEnablePeerAccess), "map peer mailbox");
  }
  ~Mailbox() {
    if (remote) cudaIpcCloseMemHandle(remote);
    if (local) cudaFree(local);
  }
};


struct ReplayBatch { uint64_t base, epoch; };

__global__ void encodeInput(const float *raw, uint64_t *words, size_t n) {
  for (size_t i = firstIndex(); i < n; i += stride()) words[i] = encodeFloat(raw[i]);
}
__global__ void decodeOutput(const uint64_t *words, float *raw, size_t n) {
  for (size_t i = firstIndex(); i < n; i += stride()) raw[i] = decodeFloat(words[i]);
}

__global__ void waitEpoch(uint64_t *address, const ReplayBatch *batch, bool previous) {
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> flag(*address);
  const auto target = batch->epoch - unsigned(previous);
  while (flag.load(cuda::memory_order_acquire) < target) {
#if __CUDA_ARCH__ >= 700
    __nanosleep(128);
#endif
  }
}
__global__ void publishEpoch(uint64_t *address, const ReplayBatch *batch) {
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*address)
      .store(batch->epoch, cuda::memory_order_release);
}

// One fresh anonymous file per pair, inherited only by its endpoints. Each GPU
// registers its own mapping. GPU threads are the sole writers after startup.
struct SignalMapping {
  void *host = MAP_FAILED;
  uint64_t *device = nullptr;
  size_t bytes = 0;
  bool registered = false;
  void open(int fd, size_t words) {
    bytes = words * sizeof(uint64_t);
    if (ftruncate(fd, bytes) != 0) throw std::runtime_error("cannot size shared graph signals");
    host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (host == MAP_FAILED) throw std::runtime_error("cannot map shared graph signals");
    checkCuda(cudaHostRegister(host, bytes, cudaHostRegisterMapped), "pin shared graph signals");
    registered = true;
    checkCuda(cudaHostGetDevicePointer(&device, host, 0), "map shared signals into CUDA");
  }
  ~SignalMapping() {
    if (registered) cudaHostUnregister(host);
    if (host != MAP_FAILED) munmap(host, bytes);
  }
};

template<class Box> struct ReplayEdge {
  Box box;
  SignalMapping shared;
  uint64_t *incoming = nullptr, *outgoing = nullptr;
  void open(Party &party, unsigned peer, const plan::EdgeMemory &layout, int fd, int descriptor, std::ostream *metrics) {
    const auto rank = party.rank;
    const bool deviceSignals = fd < 0;
    box.open(party, peer, deviceSignals ? layout.withSignalsBytes : layout.dataBytes, descriptor);
    if (!deviceSignals) shared.open(fd, layout.mappedWords);
    if (deviceSignals) {
      incoming = reinterpret_cast<uint64_t *>(static_cast<char *>(box.local) + layout.dataBytes);
      checkCuda(cudaMemset(incoming, 0, layout.signalWords * sizeof(uint64_t)), "initialize ready and consumed epochs");
    } else {
      incoming = shared.device + layout.mappedIn;
    }
    if (deviceSignals) {
      outgoing = reinterpret_cast<uint64_t *>(static_cast<char *>(box.remote) + layout.peerDataBytes);
    } else {
      outgoing = shared.device + layout.mappedOut;
    }
    if (metrics) *metrics << "signals " << peer << " " << rank << " "
                          << (deviceSignals ? "device" : "mapped-host") << "\n";
  }
};

struct GraphHandles {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~GraphHandles() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
  }
};


} // namespace
} // namespace gpu_mpc::aby3
