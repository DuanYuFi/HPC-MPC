#include "src/protocols/aby3/Gpu.h"
#include "src/protocols/aby3/CudaPrimitives.cuh"

#include <algorithm>
#include <deque>
#include <memory>
#include <limits>
#include "src/protocols/aby3/Party.h"
#include <string>

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>
#include <ostream>
#include "src/protocols/aby3/Encode.h"
#include <nvtx3/nvToolsExt.h>

#include "src/protocols/aby3/BatchedRandom.cuh"

namespace gpu_mpc::aby3 {
namespace {
void selectDevice(unsigned device) {
  checkCuda(cudaSetDevice(device), "select CUDA device");
}

struct RestoreDevice {
  int previous;
  RestoreDevice() { checkCuda(cudaGetDevice(&previous), "get CUDA device"); }
  ~RestoreDevice() { cudaSetDevice(previous); }
};

void initialize(std::array<Stream, 3> &streams) {
  int count;
  checkCuda(cudaGetDeviceCount(&count), "enumerate CUDA devices");
  if (count < 3) throw std::runtime_error("ABY3 requires three visible CUDA devices");
  for (unsigned p = 0; p < 3; ++p) {
    selectDevice(p);
    streams[p].device = p;
    checkCuda(cudaStreamCreateWithFlags(&streams[p].handle, cudaStreamNonBlocking), "create CUDA stream");
    for (unsigned peer = 0; peer < 3; ++peer) {
      if (p == peer) continue;
      int accessible;
      checkCuda(cudaDeviceCanAccessPeer(&accessible, p, peer), "query CUDA peer access");
      if (!accessible)
        throw std::runtime_error("P2P unavailable from GPU " + std::to_string(p) +
                                 " to GPU " + std::to_string(peer));
      auto status = cudaDeviceEnablePeerAccess(peer, 0);
      // Peer access belongs to the primary context and can be shared by sessions.
      if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      else checkCuda(status, "enable CUDA peer access");
    }
  }
}

struct Buffer {
  unsigned device;
  Shape shape;
  uint64_t *data = nullptr;
  Buffer(unsigned device, Shape shape) : device(device), shape(shape) {
    if (shape.bytes()) checkCuda(cudaMalloc(&data, shape.bytes()), "allocate node buffer");
  }
  Buffer(unsigned device, Shape shape, uint64_t *view)
      : device(device), shape(std::move(shape)), data(view), owns(false) {}
  bool owns = true;
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (owns && data) {
      cudaSetDevice(device);
      cudaFree(data);
    }
  }
};

constexpr unsigned threads = 128;
unsigned gridSize(size_t count) {
  return std::min<size_t>((count + threads - 1) / threads, 65535);
}

void compute(const Node &node, Buffer &out, const std::array<const Buffer *, 3> &args,
             size_t inner, cudaStream_t stream) {
  size_t n = node.shape.elements();
  if (!n) return;
  auto grid = gridSize(n);
  if (auto literal = std::get_if<Literal>(&node.op)) {
    if (literal->words.size() == 1) {
      fill<<<grid, threads, 0, stream>>>(out.data, n, literal->words[0]);
    } else {
      checkCuda(cudaMemcpyAsync(out.data, literal->words.data(), node.shape.bytes(),
                            cudaMemcpyHostToDevice, stream), "upload public literal");
    }
  } else if (auto op = std::get_if<Binary>(&node.op)) {
    if (*op == Binary::Matmul) {
      const auto &x = args[0]->shape.dims, &y = args[1]->shape.dims;
      if (x.empty() || x.size() > 2 || y.empty() || y.size() > 2 || x.back() != y.front() ||
          out.shape.dims.size() != 2 || out.shape.rows() != (x.size() == 2 ? x[0] : 1) ||
          out.shape.cols() != (y.size() == 2 ? y[1] : 1))
        throw std::invalid_argument("matmul shape mismatch");
      matmul<<<grid, threads, 0, stream>>>(out.data, args[0]->data, args[1]->data,
                                           n, out.shape.cols(), inner);
    } else {
      if (args[0]->shape.elements() != n || args[1]->shape.elements() != n)
        throw std::invalid_argument("binary shape mismatch");
      elementwise<<<grid, threads, 0, stream>>>(out.data, args[0]->data, args[1]->data, n, *op);
    }
  } else if (auto join = std::get_if<Join>(&node.op)) {
    concatenate<<<grid, threads, 0, stream>>>(out.data, args[0]->data, args[1]->data, n, *join);
  } else if (auto map = std::get_if<Layout>(&node.op)) {
    layout<<<grid, threads, 0, stream>>>(out.data, args[0]->data, n, *map);
  } else if (auto op = std::get_if<Shift>(&node.op)) {
    if (op->bits >= 64 || args[0]->shape.elements() != n)
      throw std::invalid_argument("invalid shift");
    shift<<<grid, threads, 0, stream>>>(out.data, args[0]->data, n, *op);
  } else if (std::holds_alternative<RsqrtFactors>(node.op)) {
    rsqrtFactors<<<gridSize(n / 2), threads, 0, stream>>>(out.data, args[0]->data, n / 2);
  } else if (auto r = std::get_if<RotateRows>(&node.op)) {
    rotateKernel<<<grid,threads,0,stream>>>(out.data,args[0]->data,args[1]->data,n,
                                            node.shape.dims.back(),r->period);
  } else if (std::holds_alternative<Select>(node.op)) {
    selectLocal<<<grid, threads, 0, stream>>>(out.data, args[0]->data, args[1]->data,
                                              args[2]->data, n);
  } else throw std::logic_error("unexpected GPU operation");
}

Words readback(const Buffer &buffer, const Stream &stream) {
  if (buffer.device != stream.device) throw std::invalid_argument("wrong output owner");
  Words words(buffer.shape.elements());
  if (!words.empty()) {
    selectDevice(stream.device);
    checkCuda(cudaMemcpyAsync(words.data(), buffer.data, buffer.shape.bytes(), cudaMemcpyDeviceToHost,
                          stream.handle), "read back share");
    checkCuda(cudaStreamSynchronize(stream.handle), "complete share readback");
  }
  return words;
}

void transfer(NodeId id, const Buffer &source, const Buffer &dest, cudaStream_t stream) {
  selectDevice(source.device);
  if (source.shape.bytes() != dest.shape.bytes()) throw std::invalid_argument("wrong message size");
  if (dest.shape.bytes()) {
    const auto label = "aby3.msg=" + std::to_string(id);
    nvtxRangePushA(label.c_str());
    auto status = cudaMemcpyPeerAsync(dest.data, dest.device, source.data, source.device,
                                      dest.shape.bytes(), stream);
    nvtxRangePop();
    checkCuda(status, "enqueue CUDA peer copy");
    checkCuda(cudaStreamSynchronize(stream), "complete CUDA peer copy");
  }
}
}  // namespace

ExecutionResult GpuSession::run(const ProtocolGraph &graph, const PartyShares &inputs,
                                const std::vector<size_t> &observeSteps) {
  auto base = blocks_.reserve(graph.randomBlocks);
  for (const auto &party : inputs)
    if (party.size() != graph.arguments.size())
      throw std::invalid_argument("wrong number of party inputs");
  RestoreDevice restore;
  std::array<Stream, 3> streams;
  initialize(streams);
  ExecutionResult result;
  std::deque<Buffer> values;
  for (NodeId id = 0; id < graph.nodes.size(); ++id) {
    const auto &node = graph.nodes[id];
    auto stream = streams.at(node.party).handle;
    selectDevice(node.party);
    auto &out = values.emplace_back(node.party, node.shape);
    const size_t n = node.shape.elements();
    auto operand = [&](size_t index, unsigned owner) -> const Buffer & {
      auto dep = node.deps.at(index);
      if (dep >= id || values.at(dep).device != owner)
        throw std::invalid_argument("invalid protocol graph dependency");
      return values[dep];
    };

    if (auto input = std::get_if<Input>(&node.op)) {
      const auto &words = inputs[node.party].at(input->argument).at(input->slot);
      if (words.size() != n) throw std::invalid_argument("input share shape mismatch");
      if (n) checkCuda(cudaMemcpyAsync(out.data, words.data(), node.shape.bytes(), cudaMemcpyHostToDevice,
                                   stream), "upload input share");
    } else if (auto random = std::get_if<PairRandom>(&node.op)) {
      const auto &key = keys_.at(pairEdge(node.party, random->peer));
      const auto blocks = (n + 1) / 2;
      if (random->firstBlock > graph.randomBlocks || blocks > graph.randomBlocks - random->firstBlock)
        throw std::invalid_argument("random draw exceeds reserved interval");
      if (n) pairRandom<<<gridSize(blocks), threads, 0, stream>>>(
          out.data, n, base + random->firstBlock, key[0], key[1]);
    } else if (auto message = std::get_if<Transfer>(&node.op)) {
      auto &src = operand(0, message->from);
      transfer(id, src, out, streams.at(src.device).handle);
      result.transfers.push_back({id, src.device, out.device, out.shape.bytes()});
      continue;
    } else {
      std::array<const Buffer *, 3> args{};
      for (size_t i = 0; i < node.deps.size(); ++i) args.at(i) = &operand(i, node.party);
      size_t inner = 0;
      if (auto op = std::get_if<Binary>(&node.op); op && *op == Binary::Matmul)
        inner = args[0]->shape.dims.back();
      compute(node, out, args, inner, stream);
    }
    checkCuda(cudaGetLastError(), "dispatch CUDA node");
    checkCuda(cudaStreamSynchronize(stream), "complete CUDA node");
  }

  auto collect = [&](const Replicated &shares, PartyShares &dest) {
    for (unsigned p = 0; p < 3; ++p)
      dest[p].push_back({readback(values.at(shares[p][0]), streams[p]),
                         readback(values.at(shares[p][1]), streams[p])});
  };
  for (const auto &ret : graph.outputs) collect(ret, result.outputs);
  for (auto step : observeSteps) collect(graph.steps.at(step).result, result.observed);
  return result;
}
namespace {
// Each directed edge writes into a dedicated receiver-owned allocation. CUDA
// IPC can export an entire backing allocation, so size it in 2 MiB units and
// never mix the mailbox with a party's private device storage.
struct Event {
  cudaEvent_t handle = nullptr;
  ~Event() { if (handle) cudaEventDestroy(handle); }
  void create() { checkCuda(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming), "create PRG event"); }
};

class IpcDevice final : public GpuPartySession {
 public:
  using Value = std::unique_ptr<Buffer>;
  IpcDevice(Party &party, const ProtocolGraph &graph, const TransferPlan &plan, Transport transport,
            PrgMode prg, unsigned lanes)
      : party_(party), graph_(graph), plan_(plan), transport_(transport), prg_(prg) {
    selectDevice(party.rank);
    stream_.device = party.rank;
    checkCuda(cudaStreamCreateWithFlags(&stream_.handle, cudaStreamNonBlocking), "create party stream");
    if (prg_ != PrgMode::Node) {
      auto layout = planMasks(graph, party.rank);
      offsets_ = std::move(layout.wordOffsets);
      for (unsigned p = 0; p < 3; ++p)
        if (!layout.tiles[p].empty())
          masks_[p].initialize(layout.tiles[p], layout.words[p], party.key(p), prg_ == PrgMode::Pipeline, lanes);
    }
    if (prg_ == PrgMode::Pipeline) {
      generator_.device = party.rank;
      checkCuda(cudaStreamCreateWithFlags(&generator_.handle, cudaStreamNonBlocking), "create PRG stream");
      for (unsigned slot = 0; slot < 2; ++slot) {
        ready_[slot].create();
        consumed_[slot].create();
      }
    }
    for (unsigned peer = 0; peer < 3; ++peer) {
      if (peer == party.rank) continue;
      boxes_[peer].open(party, peer, plan.capacity[peer][party.rank]);
    }
  }

  std::vector<Words> run(LoadInput load, uint64_t base, size_t batch,
                         std::optional<uint64_t> nextBase) override {
    base_ = base;
    const auto label = "aby3.batch=" + std::to_string(batch);
    nvtxRangePushA(label.c_str());
    if (prg_ == PrgMode::Batch) {
      generate(0, base, stream_.handle);
    } else if (prg_ == PrgMode::Pipeline) {
      slot_ = batch % 2;
      if (batch == 0) prefetch(slot_, base);
      checkCuda(cudaStreamWaitEvent(stream_.handle, ready_[slot_].handle, 0), "wait for current masks");
      if (nextBase) prefetch(1 - slot_, *nextBase);
    }
    auto result = executeParty(party_, graph_, std::move(load), *this);
    if (prg_ == PrgMode::Pipeline)
      checkCuda(cudaEventRecord(consumed_[slot_].handle, stream_.handle), "finish consuming masks");
    nvtxRangePop();
    return result;
  }

  Value upload(const Words &words, Shape shape) {
    auto value = std::make_unique<Buffer>(party_.rank, shape);
    if (!words.empty())
      checkCuda(cudaMemcpyAsync(value->data, words.data(), shape.bytes(), cudaMemcpyHostToDevice,
                            stream_.handle), "upload owner input");
    sync();
    return value;
  }

  Value compute(NodeId id, const Node &node, const std::array<const Value *, 3> &args, size_t inner) {
    if (prg_ != PrgMode::Node) {
      if (auto draw = std::get_if<PairRandom>(&node.op))
        return std::make_unique<Buffer>(party_.rank, node.shape, masks_[draw->peer].view(slot_, offsets_[id]));
    }
    auto out = std::make_unique<Buffer>(party_.rank, node.shape);
    if (auto draw = std::get_if<PairRandom>(&node.op)) {
      auto n = node.shape.elements();
      const auto &key = party_.key(draw->peer);
      if (n) pairRandom<<<gridSize((n + 1) / 2), threads, 0, stream_.handle>>>(
          out->data, n, base_ + draw->firstBlock, key[0], key[1]);
    } else {
      std::array<const Buffer *, 3> operands{};
      for (size_t i = 0; i < node.deps.size(); ++i) operands[i] = args[i]->get();
      aby3::compute(node, *out, operands, inner, stream_.handle);
    }
    checkCuda(cudaGetLastError(), "launch party node");
    sync();
    return out;
  }

  void send(NodeId id, unsigned to, const Value &src, Shape shape) {
    if (shape.bytes()) {
      auto label = "aby3.msg=" + std::to_string(id);
      nvtxRangePushA(label.c_str());
      auto status = cudaMemcpyPeerAsync(static_cast<char *>(boxes_[to].remote) +
                                        plan_.slots.at(id).value().offset, to, src->data, party_.rank,
                                        shape.bytes(), stream_.handle);
      nvtxRangePop();
      checkCuda(status, "write peer IPC mailbox");
      sync();
    }
    party_.write(to, &id, sizeof(id));
    expect(to, id);
  }

  Value receive(NodeId id, unsigned from, Shape shape) {
    expect(from, id);
    Value out;
    if (transport_ == Transport::Direct) {
      auto *slot = static_cast<char *>(boxes_[from].local) + plan_.slots.at(id).value().offset;
      out = std::make_unique<Buffer>(party_.rank, shape, reinterpret_cast<uint64_t *>(slot));
    } else {
      out = std::make_unique<Buffer>(party_.rank, shape);
      if (shape.bytes())
        checkCuda(cudaMemcpyAsync(out->data, boxes_[from].local, shape.bytes(), cudaMemcpyDeviceToDevice,
                              stream_.handle), "consume IPC message");
    }
    sync();
    party_.write(from, &id, sizeof(id));
    return out;
  }

  Words download(const Value &buf) { return readback(*buf, stream_); }

  void close() override {
    // The exporting party may free its allocation only after the importer has
    // closed the mapping. Exchange acknowledgements on each independent edge.
    for (unsigned p = 0; p < 3; ++p) {
      if (p == party_.rank) continue;
      checkCuda(cudaIpcCloseMemHandle(boxes_[p].remote), "unmap peer mailbox");
      boxes_[p].remote = nullptr;
      NodeId end = std::numeric_limits<NodeId>::max();
      party_.write(p, &end, sizeof(end));
      expect(p, end);
    }
  }

 private:
  void generate(unsigned slot, uint64_t base, cudaStream_t stream) {
    for (const auto &peer : masks_) peer.generate(slot, base, stream);
  }
  void prefetch(unsigned slot, uint64_t base) {
    // An event that has never been recorded is already complete (first fill).
    checkCuda(cudaStreamWaitEvent(generator_.handle, consumed_[slot].handle, 0), "wait for mask slot");
    generate(slot, base, generator_.handle);
    checkCuda(cudaEventRecord(ready_[slot].handle, generator_.handle), "publish prefetched masks");
  }
  void sync() { checkCuda(cudaStreamSynchronize(stream_.handle), "complete party CUDA operation"); }
  void expect(unsigned peer, NodeId id) {
    NodeId received;
    party_.read(peer, &received, sizeof(received));
    if (received != id) throw std::runtime_error("GPU IPC message ID mismatch");
  }
  Party &party_;
  const ProtocolGraph &graph_;
  const TransferPlan &plan_;
  Transport transport_;
  PrgMode prg_;
  std::vector<size_t> offsets_;
  unsigned slot_ = 0;
  Stream generator_;
  std::array<Event, 2> ready_, consumed_;
  std::array<PeerMasks, 3> masks_;
  uint64_t base_ = 0;
  Stream stream_;
  std::array<Mailbox, 3> boxes_;
};
}  // namespace

std::unique_ptr<GpuPartySession> openGpuParty(Party &party, const ProtocolGraph &graph,
                                             const TransferPlan &plan, Transport transport, PrgMode prg, unsigned lanes) {
  return std::make_unique<IpcDevice>(party, graph, plan, transport, prg, lanes);
}
}  // namespace gpu_mpc::aby3
