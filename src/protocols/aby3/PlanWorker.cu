// Load a compiled per-party CUDA graph. No MLIR or protocol compiler linkage.
#include "src/protocols/aby3/CudaPrimitives.cuh"
#include "src/protocols/aby3/Plan.h"
#include "src/protocols/aby3/VmmMailbox.cuh"
#include "src/protocols/aby3/MaskExchange.cuh"
#include <non_abi/nvshmem_version.h>
#include <device/nvshmem_defines.h>
#include <sys/prctl.h>
#include <csignal>
#include <iomanip>
#include <sstream>
#include <memory>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include "src/protocols/aby3/WordKernel.h"

namespace gpu_mpc::aby3 {
namespace {
using namespace plan;
namespace fs = std::filesystem;
using HostData = std::vector<Bytes>;
uint64_t now() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The signature is the installed kernel ABI. 'p' is a relocated device
// pointer. Numbers are the byte sizes of the corresponding by-value fields.
struct Function {
  const void *entry;
  std::vector<size_t> sizes;
};
Function lookup(Op op) {
  constexpr size_t ptr = 0;
  switch (op) {
  case Op::Encode:
    return {(const void *)encodeInput, {ptr, ptr, 8}};
  case Op::Join:
    return {(const void *)concatenate, {ptr, ptr, ptr, 8, sizeof(Join)}};
  case Op::Widen:
    return {(const void *)widenInput, {ptr, ptr, 8}};
  case Op::MaskRanges:
    return {(const void *)generateMaskRanges, {ptr, ptr, 8, 8, ptr, ptr}};
  case Op::Decode:
    return {(const void *)decodeOutput, {ptr, ptr, 8}};
  case Op::Element:
  case Op::RoundedDiv:
    return {(const void *)elementwise, {ptr, ptr, ptr, 8, sizeof(Binary)}};
  case Op::MaskedMul:
  case Op::MaskedAnd:
    return {op == Op::MaskedMul ? (const void *)maskedProduct<false>
                                : (const void *)maskedProduct<true>,
            {ptr, ptr, ptr, ptr, ptr, ptr, ptr, 8}};
  case Op::MaskedMatmul:
    return {(const void *)maskedMatmul,
            {ptr, ptr, ptr, ptr, ptr, ptr, ptr, 8, 8, 8}};
  case Op::LayoutPair:
    return {(const void *)layoutPair, {ptr, ptr, ptr, ptr, 8, sizeof(Layout)}};
  case Op::RsqrtFactors:
    return {(const void *)rsqrtFactors, {ptr, ptr, 8}};
  case Op::RotateRows: return {(const void *)rotateKernel, {ptr,ptr,ptr,8,8,8}};
  case Op::Matmul:
    return {(const void *)matmul, {ptr, ptr, ptr, 8, 8, 8}};
  case Op::Shift:
    return {(const void *)shift, {ptr, ptr, 8, sizeof(Shift)}};
  case Op::Layout:
    return {(const void *)layout, {ptr, ptr, 8, sizeof(Layout)}};
  case Op::Fill:
    return {(const void *)fill, {ptr, 8, 8}};
  case Op::Select:
    return {(const void *)selectLocal, {ptr, ptr, ptr, ptr, 8}};
  case Op::Masks:
    return {(const void *)generatePairMasks, {ptr, ptr, 8, 8, ptr, ptr, 4}};
  case Op::Wait:
    return {(const void *)waitEpoch, {ptr, ptr, sizeof(bool)}};
  case Op::Publish:
    return {(const void *)publishEpoch, {ptr, ptr}};
  default:
    throw std::runtime_error("unknown kernel ABI entry");
  }
}

class PlanMailbox {
  Mailbox ipc;
  VmmMailbox vmm;
 public:
  void *local = nullptr, *remote = nullptr;
  void open(Party &party, unsigned peer, size_t bytes, int descriptor) {
    if (descriptor >= 0) {
      vmm.open(descriptor, bytes);
      local = reinterpret_cast<void *>(vmm.owned.address);
      remote = reinterpret_cast<void *>(vmm.imported.address);
    } else {
      ipc.open(party, peer, bytes);
      local = ipc.local;
      remote = ipc.remote;
    }
  }
  void closeRemote() {
    if (ipc.remote) {
      checkCuda(cudaIpcCloseMemHandle(ipc.remote), "unmap peer");
      ipc.remote = nullptr;
    } else {
      vmm.imported.close();
    }
    remote = nullptr;
  }
};

static_assert(NVSHMEM_VENDOR_MAJOR_VERSION == 3 && NVSHMEM_VENDOR_MINOR_VERSION == 3 &&
              NVSHMEM_VENDOR_PATCH_VERSION == 9, "build with NVSHMEM 3.3.9 headers");

__global__ void putSignal(void *dst, const void *src, size_t bytes, uint64_t *signal,
                          const ReplayBatch *batch) {
#ifdef __CUDA_ARCH__
  nvshmemi_memcpy_threadgroup<NVSHMEMI_THREADGROUP_BLOCK>(dst, src, bytes);
  __syncthreads();
  if (threadIdx.x == 0)
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*signal)
        .store(batch->epoch, cuda::memory_order_release);
#endif
}

class Session {
  Party &party;
  const Program &program;
  Stream stream;
  std::array<ReplayEdge<PlanMailbox>, 3> edges;
  struct MaskExchange {
    PlanMailbox box;
    U blocks = 0, first = 0, length = 0;
    const Command *command = nullptr;
    bool pending = false;
  };
  std::array<MaskExchange, 3> exchanges;
  std::vector<void *> addresses;
  std::vector<cudaGraphNode_t> nodes;
  WordKernels wordKernels;
  GraphHandles handles;
  ReplayBatch *batch = nullptr;
  void *out = nullptr;
  size_t outBytes = 0;
  struct Input {
    std::string name;
    size_t bytes;
    void *pinned;
    U index;
  };
  std::vector<Input> inputs;

  void *resolve(const Arg &arg, size_t bytes) {
    auto capacity = program.buffers.at(arg.buffer).bytes;
    if (arg.offset > capacity || bytes > capacity - arg.offset ||
        !arg.value.empty())
      throw std::runtime_error("invalid plan relocation");
    return static_cast<char *>(addresses.at(arg.buffer)) + arg.offset;
  }
  void bindPutSignal(const Command &copy, const Command &publish) {
    if (copy.predecessor > nodes.size())
      throw std::runtime_error("invalid put predecessor");
    auto dst = resolve(copy.args.at(0), copy.bytes);
    auto src = resolve(copy.args.at(1), copy.bytes);
    auto ready = resolve(publish.args.at(0), sizeof(uint64_t));
    auto batchInfo = resolve(publish.args.at(1), sizeof(ReplayBatch));
    size_t bytes = copy.bytes;
    void *args[] = {&dst, &src, &bytes, &ready, &batchInfo};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void *>(putSignal);
    params.gridDim = dim3(1);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    cudaGraphNode_t node;
    auto dep = copy.predecessor ? &nodes.at(copy.predecessor - 1) : nullptr;
    checkCuda(cudaGraphAddKernelNode(&node, handles.graph, dep, dep != nullptr, &params),
              "bind pairwise put-with-signal");
    // Later commands still use the indices of the original two plan nodes.
    nodes.push_back(node);
    nodes.push_back(node);
  }
  std::array<U, 3> linkCutoffs() const {
    std::array<U, 3> result{};
    if (const char *setting = std::getenv("GPU_MPC_LINK_CUTOFFS")) {
      std::istringstream input(setting);
      char comma;
      for (unsigned peer = 0; peer < 3; ++peer) {
        if ((peer && (!(input >> comma) || comma != ',')) || !(input >> result[peer]))
          throw std::runtime_error("invalid link cutoffs");
      }
      if (!input.eof()) throw std::runtime_error("invalid link cutoffs");
    }
    return result;
  }

  static U immediate(const Arg &arg) {
    U value;
    if (arg.value.size() != sizeof(value) || arg.buffer != UINT64_MAX)
      throw std::runtime_error("invalid mask extent");
    std::memcpy(&value, arg.value.data(), sizeof(value));
    return value;
  }

  void openMaskExchange(const std::array<int, 3> &descriptors, std::ostream *metrics) {
    // Only transform the compiler's serial batch-header + initial mask prefix.
    const auto cutoffs = linkCutoffs();
    if (std::none_of(cutoffs.begin(), cutoffs.end(), [](U c) { return c != 0; })) return;
    bool serial = !program.commands.empty() && program.commands.front().op == Op::Copy;
    for (size_t i = 0; i < program.commands.size(); ++i)
      serial &= program.commands[i].predecessor == i;
    for (size_t i = 1; serial && i < program.commands.size(); ++i) {
      const auto &c = program.commands[i];
      if (c.op != Op::MaskRanges) break;
      const auto &key = program.buffers.at(c.args.at(5).buffer);
      if (key.kind != Region::PairKey) throw std::runtime_error("invalid PRG key");
      auto &e = exchanges.at(key.index);
      e.command = &c;
      e.blocks = immediate(c.args.at(3));
    }
    for (unsigned peer = 0; peer < 3; ++peer) {
      if (peer == party.rank || !cutoffs[peer]) continue;
      auto &e = exchanges[peer];
      U other;
      party.write(peer, &e.blocks, sizeof(e.blocks));
      party.read(peer, &other, sizeof(other));
      if (other != e.blocks || e.blocks < 65536) continue;
      const auto &table = program.buffers.at(e.command->args.at(1).buffer).initial;
      // Check the public packed-counter schedule itself before exchanging masks.
      U length = table.size(), peerLength;
      party.write(peer, &length, sizeof(length));
      party.read(peer, &peerLength, sizeof(peerLength));
      if (peerLength != length) continue;
      Bytes remote(length);
      if (party.rank < peer) {
        party.write(peer, table.data(), length);
        party.read(peer, remote.data(), length);
      } else {
        party.read(peer, remote.data(), length);
        party.write(peer, table.data(), length);
      }
      if (remote != table) continue;
      const auto &c = *e.command;
      const U ranges = immediate(c.args.at(2));
      if (ranges == 0 || ranges > UINT64_MAX / sizeof(MaskTile) ||
          ranges * sizeof(MaskTile) != table.size() || e.blocks > (UINT64_MAX-256)/16)
        throw std::runtime_error("invalid packed mask schedule");
      const U half = e.blocks / 2;
      e.first = party.rank < peer ? 0 : half;
      e.length = party.rank < peer ? half : e.blocks - half;
      U bytes = 256 + 16 * (e.blocks - e.length);
      // Legacy CUDA IPC can expose the backing allocation. Use the same
      // dedicated 2 MiB allocation convention as the payload mailboxes.
      if (descriptors[peer] < 0) {
        constexpr U alignment = 2ULL << 20;
        bytes = ((bytes - 1) / alignment + 1) * alignment;
      }
      e.box.open(party, peer, bytes, descriptors[peer]);
      checkCuda(cudaMemset(e.box.local, 0, 256), "initialize pairwise mask epochs");
      if (metrics)
        *metrics << "mask_exchange " << party.rank << " " << peer << " " << e.blocks
                 << " " << e.first << " " << e.length << "\n";
    }
    // The existing three-party barrier before the first replay also covers
    // configurations where only one pair has a calibrated NVLink.
    checkCuda(cudaDeviceSynchronize(), "complete mask mailbox initialization");
  }

  cudaGraphNode_t afterKernel(cudaGraphNode_t pred, const void *entry, unsigned blocks,
                              unsigned threads, void **args) {
    cudaKernelNodeParams params{};
    params.func = const_cast<void *>(entry);
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.kernelParams = args;
    cudaGraphNode_t node;
    checkCuda(cudaGraphAddKernelNode(&node, handles.graph, &pred, 1, &params), "bind mask exchange");
    return node;
  }
  cudaGraphNode_t maskEpoch(cudaGraphNode_t pred, uint64_t *flag, void *batchInfo,
                            bool wait, bool previous = false) {
    void *args[] = {&flag, &batchInfo, &previous};
    return afterKernel(pred, wait ? reinterpret_cast<const void *>(waitEpoch)
                                  : reinterpret_cast<const void *>(publishEpoch), 1, 1, args);
  }
  void sendMasks(MaskExchange &e) {
    const auto &args = e.command->args;
    auto out = resolve(args[0], 16 * e.blocks);
    auto table = resolve(args[1], 0);
    auto count = immediate(args[2]);
    auto batchInfo = resolve(args[4], sizeof(ReplayBatch));
    auto key = resolve(args[5], sizeof(aes::RoundKeys));
    auto remote = static_cast<uint64_t *>(e.box.remote);
    auto dst = remote + 32;
    void *params[] = {&out, &dst, &table, &count, &e.first, &e.length, &batchInfo, &key};
    auto pred = maskEpoch(nodes.back(), remote + 1, batchInfo, true, true);
    pred = afterKernel(pred, reinterpret_cast<const void *>(generateAndSendMasks),
                       std::min<U>(65535, (e.length+127)/128), 128, params);
    nodes.push_back(maskEpoch(pred, remote, batchInfo, false));
    e.pending = true;
  }
  void receiveMasks(MaskExchange &e) {
    const auto &args = e.command->args;
    auto out = static_cast<char *>(resolve(args[0], 16 * e.blocks));
    auto local = static_cast<uint64_t *>(e.box.local);
    auto batchInfo = resolve(args[4], sizeof(ReplayBatch));
    const U offset = e.first ? 0 : e.length;
    auto pred = maskEpoch(nodes.back(), local, batchInfo, true);
    cudaGraphNode_t copy;
    checkCuda(cudaGraphAddMemcpyNode1D(&copy, handles.graph, &pred, 1, out + offset * 16,
                  local + 32, (e.blocks - e.length) * 16, cudaMemcpyDeviceToDevice),
              "receive striped pair masks");
    nodes.back() = maskEpoch(copy, local + 1, batchInfo, false);
    e.pending = false;
  }

  void bindCommands(std::ostream *metrics) {
    const auto cutoff = linkCutoffs();
    std::array<U, 3> fused{}, copied{};
    const auto &commands = program.commands;
    for (size_t i = 0; i < commands.size(); ++i) {
      const auto &c = commands[i];
      if (c.op == Op::MaskRanges) {
        auto &e = exchanges.at(program.buffers.at(c.args.at(5).buffer).index);
        if (e.box.local && e.command == &c) {
          sendMasks(e);
          continue;
        }
      } else {
        for (auto &e : exchanges)
          if (e.pending) receiveMasks(e);
      }
      if (c.op == Op::Copy && c.args.size() == 2) {
        const auto &dst = program.buffers.at(c.args[0].buffer);
        if (dst.kind == Region::Outgoing) {
          const auto peer = dst.index;
          if (c.bytes && c.bytes <= cutoff.at(peer) && i+1 < commands.size()) {
            const auto &signal = commands[i+1];
            if (signal.op == Op::Publish && signal.predecessor == i+1 &&
                signal.args.size() == 2) {
              const auto &flag = program.buffers.at(signal.args[0].buffer);
              if (flag.kind == Region::OutSignal && flag.index == peer) {
                bindPutSignal(c, signal);
                ++fused[peer];
                ++i;
                continue;
              }
            }
          }
          ++copied.at(peer);
        }
      }
      bindNode(c);
    }
    if (metrics)
      for (unsigned peer = 0; peer < 3; ++peer)
        if (peer != party.rank)
          *metrics << "routing " << party.rank << " " << peer << " " << cutoff[peer]
                   << " " << fused[peer] << " " << copied[peer] << "\n";
  }

  void bindNode(const Command &c) {
    cudaGraphNode_t node;
    if (c.predecessor > nodes.size())
      throw std::runtime_error("invalid plan dependency");
    const auto *dep = c.predecessor ? &nodes[c.predecessor - 1] : nullptr;
    if (c.op == Op::WordPhase) {
      if (c.args.size() < 2 || c.args[1].buffer != UINT64_MAX || !c.grid ||
          c.grid > 65535 || c.threads != 128)
        throw std::runtime_error("invalid word phase launch");
      U n = immediate(c.args[0]);
      if (n > UINT64_MAX / 8)
        throw std::runtime_error("invalid word phase extent");
      auto func = wordKernels.get(c.args[1].value, c.args.size() - 2);
      std::vector<void *> ptrs(c.args.size() - 2), params{&n};
      for (size_t i = 0; i < ptrs.size(); ++i) {
        ptrs[i] = resolve(c.args[i + 2], 8 * n);
        params.push_back(&ptrs[i]);
      }
      CUDA_KERNEL_NODE_PARAMS launch{};
      launch.func = func;
      launch.gridDimX = c.grid;
      launch.gridDimY = launch.gridDimZ = 1;
      launch.blockDimX = c.threads;
      launch.blockDimY = launch.blockDimZ = 1;
      launch.kernelParams = params.data();
      checkDriver(cuGraphAddKernelNode(&node, handles.graph, dep,
                                       dep != nullptr, &launch),
                  "bind local phase");
    } else if (c.op == Op::Copy) {
      if (c.args.size() != 2)
        throw std::runtime_error("invalid memcpy operands");
      checkCuda(cudaGraphAddMemcpyNode1D(
                    &node, handles.graph, dep, dep != nullptr,
                    resolve(c.args[0], c.bytes), resolve(c.args[1], c.bytes),
                    c.bytes, cudaMemcpyDefault),
                "bind graph memcpy");
    } else {
      auto fn = lookup(c.op);
      if (c.args.size() != fn.sizes.size() || c.grid == 0 || c.grid > 65535 ||
          c.threads == 0 || c.threads > 1024)
        throw std::runtime_error("invalid plan launch parameters");
      std::vector<void *> ptrs(c.args.size()), args(c.args.size());
      for (size_t i = 0; i < c.args.size(); ++i) {
        const auto &a = c.args[i];
        if (!fn.sizes[i]) {
          ptrs[i] = resolve(a, 0);
          args[i] = &ptrs[i];
        } else {
          if (a.buffer != UINT64_MAX || a.value.size() != fn.sizes[i])
            throw std::runtime_error("invalid plan kernel argument");
          args[i] = const_cast<uint8_t *>(a.value.data());
        }
      }
      cudaKernelNodeParams params{};
      params.func = const_cast<void *>(fn.entry);
      params.gridDim = dim3(c.grid);
      params.blockDim = dim3(c.threads);
      if (c.op == Op::LayoutPair) {
        Layout map;
        std::memcpy(&map, c.args[5].value.data(), sizeof(map));
        const U n = immediate(c.args[4]);
        if (map.rank == 2 && !map.offset && map.dimensions[0] >= 32 &&
            map.dimensions[1] >= 32 && map.strides[0] == 1 &&
            map.strides[1] == map.dimensions[0] &&
            n / map.dimensions[0] == map.dimensions[1] &&
            n % map.dimensions[0] == 0) {
          params.func = reinterpret_cast<void *>(transposePair);
          params.blockDim = dim3(128);
          params.gridDim =
              dim3(std::min<U>(65535, ((map.dimensions[0] - 1) / 32 + 1) *
                                          ((map.dimensions[1] - 1) / 32 + 1)));
        }
      }
      params.kernelParams = args.data();
      checkCuda(cudaGraphAddKernelNode(&node, handles.graph, dep,
                                       dep != nullptr, &params),
                "bind graph kernel");
    }
    nodes.push_back(node);
  }

public:
  Session(Party &party, const PartyPlan &plan, const std::array<int, 3> &fds,
          const std::array<int, 3> &descriptors,
          std::ostream *metrics)
      : party(party), program(plan.program) {
    static_assert(sizeof(MaskTile) == 24 && sizeof(aes::RoundKeys) == 176);
    stream.device = 0;
    checkCuda(cudaStreamCreateWithFlags(&stream.handle, cudaStreamNonBlocking),
              "create plan stream");
    for (unsigned peer = 0; peer < 3; ++peer)
      if (peer != party.rank)
        edges[peer].open(party, peer, program.edges[peer], fds[peer], descriptors[peer], metrics);
    for (const auto &b : program.buffers) {
      void *addr = nullptr;
      switch (b.kind) {
      case Region::Device:
      case Region::PairKey:
        checkCuda(cudaMalloc(&addr, std::max<U>(b.bytes, 1)),
                  "allocate plan buffer");
        if (b.kind == Region::PairKey) {
          if (b.bytes != sizeof(aes::RoundKeys) || b.index >= 3 ||
              b.index == party.rank)
            throw std::runtime_error("invalid plan key binding");
          auto expanded = expandPairKeys(party.key(b.index), 1);
          checkCuda(cudaMemcpy(addr, expanded.data(), b.bytes,
                               cudaMemcpyHostToDevice),
                    "bind session key");
        } else if (!b.initial.empty()) {
          if (b.initial.size() != b.bytes)
            throw std::runtime_error("invalid plan initializer");
          checkCuda(cudaMemcpy(addr, b.initial.data(), b.bytes,
                               cudaMemcpyHostToDevice),
                    "initialize plan buffer");
        }
        break;
      case Region::HostBatch:
      case Region::HostInput:
      case Region::HostOutput:
        checkCuda(cudaMallocHost(&addr, std::max<U>(b.bytes, 1)),
                  "allocate pinned binding");
        if (b.kind == Region::HostBatch) {
          if (b.bytes != sizeof(ReplayBatch))
            throw std::runtime_error("invalid plan epoch binding");
          batch = static_cast<ReplayBatch *>(addr);
        } else if (b.kind == Region::HostInput) {
          const auto &arg = plan.inputs.at(b.index);
          if (arg.owner != party.rank || arg.name.empty() ||
              fs::path(arg.name).filename() != arg.name)
            throw std::runtime_error("invalid input binding");
          inputs.push_back({arg.name, b.bytes, addr, b.index});
        } else {
          if (party.rank != 1)
            throw std::runtime_error("invalid plan result owner");
          out = addr;
          outBytes = b.bytes;
        }
        break;
      case Region::Incoming:
        addr = edges.at(b.index).box.local;
        break;
      case Region::Outgoing:
        addr = edges.at(b.index).box.remote;
        break;
      case Region::InSignal:
        addr = edges.at(b.index).incoming;
        break;
      case Region::OutSignal:
        addr = edges.at(b.index).outgoing;
        break;
      default:
        throw std::runtime_error("unknown plan buffer kind");
      }
      if (!addr)
        throw std::runtime_error("unresolved plan buffer");
      addresses.push_back(addr);
    }
    if (!batch || (party.rank == 1 && !out))
      throw std::runtime_error("incomplete plan bindings");
    checkCuda(cudaGraphCreate(&handles.graph, 0), "create plan graph");
    openMaskExchange(descriptors, metrics);
    bindCommands(metrics);
    checkCuda(cudaGraphInstantiate(&handles.exec, handles.graph, 0),
              "instantiate plan");
    checkCuda(cudaGraphUpload(handles.exec, stream.handle), "upload plan");
    checkCuda(cudaStreamSynchronize(stream.handle), "await plan upload");
  }
  HostData read(const std::string &directory) const {
    HostData raw;
    for (const auto &input : inputs) {
      fs::path path = fs::path(directory) / (input.name + ".bin");
      if (fs::file_size(path) != input.bytes)
        throw std::runtime_error("wrong input size: " + path.string());
      raw.emplace_back(input.bytes);
      std::ifstream file(path, std::ios::binary);
      if (!file.read(reinterpret_cast<char *>(raw.back().data()), input.bytes))
        throw std::runtime_error("cannot read " + path.string());
    }
    return raw;
  }
  U run(const HostData &raw, U base, U epoch) {
    for (size_t i = 0; i < inputs.size(); ++i)
      if (inputs[i].bytes)
        std::memcpy(inputs[i].pinned, raw.at(i).data(), inputs[i].bytes);
    *batch = {base, epoch};
    auto ready = now();
    checkCuda(cudaGraphLaunch(handles.exec, stream.handle), "launch plan");
    checkCuda(cudaStreamSynchronize(stream.handle), "wait for plan");
    return ready;
  }
  void collect(Bytes &result) const {
    result.resize(outBytes);
    if (outBytes)
      std::memcpy(result.data(), out, outBytes);
  }
  void close() {
    party.barrier();
    for (unsigned peer = 0; peer < 3; ++peer)
      if (peer != party.rank) {
        if (exchanges[peer].box.remote) exchanges[peer].box.closeRemote();
        edges[peer].box.closeRemote();
      }
    party.barrier();
  }
  ~Session() {
    for (size_t i = 0; i < addresses.size(); ++i) {
      switch (program.buffers[i].kind) {
      case Region::Device:
      case Region::PairKey:
        cudaFree(addresses[i]);
        break;
      case Region::HostInput:
      case Region::HostOutput:
      case Region::HostBatch:
        cudaFreeHost(addresses[i]);
        break;
      default:
        break;
      }
    }
  }
};

struct Job {
  std::string directory, path;
  Bytes result;
};
void save(const Job &job) {
  std::ofstream file(job.path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.write(reinterpret_cast<const char *>(job.result.data()),
             job.result.size());
  file.close();
}
void selectGpu(const std::string &expected) {
  int count;
  checkCuda(cudaGetDeviceCount(&count), "enumerate assigned GPU");
  if (count != 1) throw std::runtime_error("expected one visible GPU");
  checkCuda(cudaSetDevice(0), "select assigned GPU");
  cudaDeviceProp prop{};
  checkCuda(cudaGetDeviceProperties(&prop, 0), "read GPU UUID");
  std::ostringstream uuid;
  uuid << "GPU-" << std::hex << std::setfill('0');
  for (unsigned i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) uuid << '-';
    uuid << std::setw(2) << unsigned(static_cast<unsigned char>(prop.uuid.bytes[i]));
  }
  if (uuid.str() != expected) throw std::runtime_error("assigned GPU UUID mismatch");
}

// Each sender writes a destination-specific pattern from its assigned GPU.
// A separate kernel makes the NVLink byte counter measurable with Nsight Compute.
__global__ void probeWrite(uint64_t *remote, size_t words, uint64_t tag) {
  for (size_t i = firstIndex(); i < words; i += stride()) remote[i] = tag + i;
}
void probeLinks(Party &party, const std::array<int, 3> &descriptors) {
  constexpr size_t words = 2 * 1024 * 1024;
  constexpr size_t bytes = words * sizeof(uint64_t);
  std::array<PlanMailbox, 3> boxes;
  for (unsigned peer = 0; peer < 3; ++peer)
    if (peer != party.rank) boxes[peer].open(party, peer, bytes, descriptors[peer]);
  for (unsigned src = 0; src < 3; ++src)
    for (unsigned dst = 0; dst < 3; ++dst) {
      if (src == dst) continue;
      uint64_t tag = (src * 3 + dst + 1ULL) << 40;
      if (src == party.rank) {
        probeWrite<<<512, 256>>>(static_cast<uint64_t *>(boxes[dst].remote), words, tag);
        checkCuda(cudaDeviceSynchronize(), "write peer probe");
      }
      party.barrier();
      if (dst == party.rank) {
        std::vector<uint64_t> result(words);
        checkCuda(cudaMemcpy(result.data(), boxes[src].local, bytes, cudaMemcpyDeviceToHost),
                  "read peer probe");
        for (size_t i = 0; i < words; ++i)
          if (result[i] != tag + i) throw std::runtime_error("peer probe mismatch");
        std::cerr << "verified P" << src + 1 << " -> P" << dst + 1 << " bytes=" << bytes << "\n";
      }
      party.barrier();
    }
  for (auto &box : boxes)
    if (box.remote) {
      box.closeRemote();
    }
  party.barrier();
}

void worker(char **v) {
  unsigned rank = std::stoul(v[1]);
  std::ifstream file(v[2], std::ios::binary);
  auto p = plan::readParty(file, fs::file_size(v[2]));
  if (p.rank != rank) throw std::runtime_error("plan rank mismatch");
  selectGpu(v[11]);
  Party party(rank, {std::stoi(v[5]), std::stoi(v[6]), std::stoi(v[7])}, false);
  std::cerr << "P" << rank + 1 << " pid=" << getpid() << " gpu=" << v[11] << std::endl;
  std::array<int, 3> descriptors{std::stoi(v[14]), std::stoi(v[15]), std::stoi(v[16])};
  if (std::string(v[13]) == "probe") return probeLinks(party, descriptors);
  std::ofstream metrics;
  if (std::string(v[4]) != "-") {
    metrics.exceptions(std::ios::failbit | std::ios::badbit);
    metrics.open(v[4]);
    metrics << "owner " << !p.inputs.empty() << "\n";
    for (unsigned peer = 0; peer < 3; ++peer)
      if (peer != rank)
        metrics << "arena " << peer << " " << rank << " " << p.program.edges[peer].dataBytes << "\n";
  }
  Session session(party, p, {std::stoi(v[8]), std::stoi(v[9]), std::stoi(v[10])}, descriptors,
                  metrics.is_open() ? &metrics : nullptr);
  std::ifstream jobs(v[3], std::ios::binary);
  std::vector<Job> schedule;
  std::map<std::string, HostData> resident;
  std::string directory, path;
  while (std::getline(jobs, directory, '\0')) {
    if (!std::getline(jobs, path, '\0') || (directory.empty() && !p.inputs.empty()) ||
        path.empty() != p.outputs.empty())
      throw std::runtime_error("job paths disagree with local plan bindings");
    schedule.push_back({directory, path, {}});
    if (metrics.is_open() && !resident.count(directory))
      resident.emplace(directory, session.read(directory));
  }
  if (!jobs.eof() || schedule.empty()) throw std::runtime_error("missing plan batches");
  party.barrier();
  RandomBlocks random;
  for (size_t i = 0; i < schedule.size(); ++i) {
    auto &job = schedule[i];
    HostData streamed;
    if (!metrics.is_open()) streamed = session.read(job.directory);
    const auto &raw = metrics.is_open() ? resident.at(job.directory) : streamed;
    U base = random.reserve(p.blocks), start = now();
    U ready = session.run(raw, base, i + 1), done = now();
    if (!p.outputs.empty()) session.collect(job.result);
    U end = now();
    if (metrics.is_open())
      metrics << "batch " << i << " " << start << " " << ready << " " << done
              << " " << end << " " << base << " " << p.blocks << "\nhost "
              << start << " " << end << "\n";
    if (!metrics.is_open() && !job.path.empty()) {
      save(job);
      job.result.clear();
    }
  }
  session.close();
  if (metrics.is_open() && !p.outputs.empty())
    for (const auto &job : schedule) save(job);
}
} // namespace
} // namespace gpu_mpc::aby3
int main(int argc, char **argv) {
  try {
    if (argc != 17) throw std::runtime_error("start with me");
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != std::stoi(argv[12]))
      throw std::runtime_error("me supervisor exited");
    gpu_mpc::aby3::worker(argv);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    std::_Exit(1);
  }
}
