#include "src/protocols/aby3/CompilePlan.h"

#include "src/protocols/aby3/PlanArena.h"

#include "src/protocols/aby3/FusePlan.h"

#include <algorithm>
#include <limits>
#include <filesystem>
#include <fstream>

namespace gpu_mpc::aby3 {
namespace {
using namespace plan;
static_assert(sizeof(size_t) == 8 && sizeof(Layout) == 144 &&
              sizeof(Shift) == 8);
template <class T> Bytes bytes(const T *src, size_t n) {
  Bytes data(n * sizeof(T));
  if (!data.empty())
    std::memcpy(data.data(), src, data.size());
  return data;
}
template <class T> Arg scalar(T x) { return {UINT64_MAX, 0, bytes(&x, 1)}; }
Arg at(Arg address, U offset) {
  address.offset += offset;
  return address;
}
U grid(U n) { return std::min<U>((n + 127) / 128, 65535); }

class CompileParty {
  const ProtocolGraph &graph;
  const TransferPlan &transfers;
  const std::vector<Tensor> &inputs;
  unsigned rank;
  Program program;
  std::vector<Arg> values;
  PlanArena arena;
  Arg deviceBatch;
  std::array<Arg, 3> incoming{}, outgoing{}, inSignal{}, outSignal{}, masks{};
  std::array<bool, 3> sent{};
  Arg buffer(Region kind, U index, U size, Bytes init = {}) {
    program.buffers.push_back({kind, index, size, std::move(init)});
    return {program.buffers.size() - 1, 0, {}};
  }
  void kernel(Op op, U blocks, std::vector<Arg> args, U threads = 128) {
    if (blocks)
      program.commands.push_back(
          {op, program.commands.size(), blocks, threads, 0, std::move(args)});
  }
  void copy(Arg dst, Arg src, U size) {
    if (size)
      program.commands.push_back(
          {Op::Copy, program.commands.size(), 0, 0, size, {dst, src}});
  }
  void transfer(NodeId id) {
    const auto &slot = transfers.slots.at(id).value();
    if (slot.from == rank) {
      if (!sent[slot.to])
        kernel(Op::Wait, 1, {outSignal[slot.to], deviceBatch, scalar(true)}, 1);
      sent[slot.to] = true;
      copy(at(outgoing[slot.to], slot.offset),
           values.at(graph.nodes[id].deps[0]), slot.bytes);
      kernel(Op::Publish, 1,
             {at(outSignal[slot.to], 8 * slot.signalIndex), deviceBatch}, 1);
    } else if (slot.to == rank) {
      values[id] = at(incoming[slot.from], slot.offset);
      kernel(Op::Wait, 1,
             {at(inSignal[slot.from], 8 * slot.signalIndex), deviceBatch,
              scalar(false)},
             1);
    }
  }
  void local(NodeId id, const MaskPlan &random) {
    const auto &n = graph.nodes[id];
    U count = n.shape.elements(), blocks = grid(count);
    if (auto draw = std::get_if<PairRandom>(&n.op)) {
      values[id] = at(masks[draw->peer], 8 * random.wordOffsets[id]);
      return;
    }
    if (auto literal = std::get_if<Literal>(&n.op);
        literal && literal->words.size() != 1) {
      values[id] = literal->words.empty() ? arena.temporary(0) :
          buffer(Region::Device, 0, n.shape.bytes(),
                 bytes(literal->words.data(), literal->words.size()));
      return;
    }
    auto dst = values[id] = arena.temporary(n.shape.bytes());
    auto arg = [&](size_t i) { return values.at(n.deps.at(i)); };
    if (auto input = std::get_if<Input>(&n.op)) {
      auto host = buffer(Region::HostShare, input->argument * 2 + input->slot, n.shape.bytes());
      copy(dst, host, n.shape.bytes());
    } else if (auto input = std::get_if<PrivateInput>(&n.op)) {
      const auto &type = inputs.at(input->argument).type;
      if (type != "float32" && type != "int64" && type != "int32")
        throw std::runtime_error("unsupported GPU input: " + type);
      U size = count * (type == "int64" ? 8 : 4);
      auto host = buffer(Region::HostInput, input->argument, size);
      if (type == "int64")
        copy(dst, host, size);
      else {
        auto raw = arena.temporary(size);
        copy(raw, host, size);
        kernel(type == "int32" ? Op::Widen : Op::Encode, blocks, {raw, dst, scalar(count)});
      }
    } else if (auto lit = std::get_if<Literal>(&n.op)) {
      kernel(Op::Fill, blocks, {dst, scalar(count), scalar(lit->words[0])});
    } else if (auto bin = std::get_if<Binary>(&n.op)) {
      if (*bin == Binary::Matmul) {
        auto inner = graph.nodes.at(n.deps[0]).shape.dims.back();
        kernel(Op::Matmul, blocks,
               {dst, arg(0), arg(1), scalar(count), scalar(n.shape.cols()),
                scalar(inner)});
      } else
        kernel(*bin == Binary::RoundedDiv ? Op::RoundedDiv : Op::Element, blocks,
               {dst, arg(0), arg(1), scalar(count), scalar(*bin)});
    } else if (auto join = std::get_if<Join>(&n.op)) {
      kernel(Op::Join, blocks, {dst, arg(0), arg(1), scalar(count), scalar(*join)});
    } else if (auto layout = std::get_if<Layout>(&n.op)) {
      kernel(Op::Layout, blocks, {dst, arg(0), scalar(count), scalar(*layout)});
    } else if (auto shift = std::get_if<Shift>(&n.op)) {
      kernel(Op::Shift, blocks, {dst, arg(0), scalar(count), scalar(*shift)});
    } else if (std::holds_alternative<RsqrtFactors>(n.op)) {
      kernel(Op::RsqrtFactors, grid(count / 2), {dst, arg(0), scalar(count / 2)});
    } else if (auto r = std::get_if<RotateRows>(&n.op)) {
      kernel(Op::RotateRows, blocks, {dst, arg(0), arg(1), scalar(count),
                                     scalar(n.shape.dims.back()), scalar(r->period)});
    } else if (std::holds_alternative<Select>(n.op)) {
      kernel(Op::Select, blocks, {dst, arg(0), arg(1), arg(2), scalar(count)});
    } else
      throw std::runtime_error("unsupported GPU plan operation");
  }

public:
  CompileParty(const ProtocolGraph &g, const TransferPlan &t,
               const std::vector<Tensor> &args, unsigned p)
      : graph(g), transfers(t), inputs(args), rank(p), values(g.nodes.size()) {}
  Program build(const Tensor &output) {
    auto storage = buffer(Region::Device, 0, 0);
    auto hostBatch = buffer(Region::HostBatch, 0, 16);
    deviceBatch = arena.reserve(16);
    copy(deviceBatch, hostBatch, 16);
    auto random = planMasks(graph, rank, std::numeric_limits<unsigned>::max());
    for (unsigned peer = 0; peer < 3; ++peer) {
      if (peer == rank)
        continue;
      program.edges[peer] = planEdge(transfers,rank,peer);
      incoming[peer] =
          buffer(Region::Incoming, peer, transfers.capacity[peer][rank]);
      outgoing[peer] =
          buffer(Region::Outgoing, peer, transfers.capacity[rank][peer]);
      inSignal[peer] = buffer(Region::InSignal, peer,
                              8 * (1 + transfers.messages[peer][rank]));
      outSignal[peer] = buffer(Region::OutSignal, peer,
                               8 * (1 + transfers.messages[rank][peer]));
      const auto &tiles = random.tiles[peer];
      if (tiles.empty())
        continue;
      // MaskTile has trailing ABI padding. Initialize the wire image
      // explicitly.
      Bytes image(tiles.size() * 24, 0);
      for (size_t i = 0; i < tiles.size(); ++i) {
        auto *dst = image.data() + i * 24;
        std::memcpy(dst, &tiles[i].firstBlock, 8);
        std::memcpy(dst + 8, &tiles[i].wordOffset, 8);
        std::memcpy(dst + 16, &tiles[i].blocks, 4);
      }
      auto tileBytes = image.size();
      auto table = buffer(Region::Device, 0, tileBytes, std::move(image));
      masks[peer] = arena.reserve(random.words[peer] * 8);
      auto key = buffer(Region::PairKey, peer, 176);
      auto blocks = random.words[peer] / 2;
      kernel(Op::MaskRanges, grid(blocks),
             {masks[peer], table, scalar(tiles.size()), scalar(blocks),
              deviceBatch, key});
    }
    std::vector<size_t> commandAt(graph.nodes.size() + 1);
    for (NodeId id = 0; id < graph.nodes.size(); ++id) {
      commandAt[id] = program.commands.size();
      if (std::holds_alternative<Transfer>(graph.nodes[id].op))
        transfer(id);
      else if (graph.nodes[id].party == rank)
        local(id, random);
    }
    commandAt.back() = program.commands.size();
    auto result = graph.privateOutputs.at(0);
    Arg src{}, host{};
    U size = 0;
    if (rank == 1) {
      auto count = graph.nodes.at(result).shape.elements();
      src = values[result];
      if (output.type == "float32") {
        size = count * 4;
        auto decoded = arena.temporary(size);
        kernel(Op::Decode, grid(count), {src, decoded, scalar(count)});
        src = decoded;
      } else if (output.type == "int64")
        size = count * 8;
      else
        throw std::runtime_error("unsupported GPU output: " + output.type);
      host = buffer(Region::HostOutput, 0, size);
    }
    for (unsigned peer = 0; peer < 3; ++peer)
      if (transfers.messages[peer][rank])
        kernel(Op::Publish, 1, {inSignal[peer], deviceBatch}, 1);
    if (rank == 1)
      copy(host, src, size);
    std::vector<std::pair<size_t, size_t>> ranges;
    for (const auto &step : graph.steps) {
      const auto &k = step.kernel;
      if (k == "hal.matmul_aa" || k == "hal.trunc_a" || k == "hal.msb_a2b" ||
          k == "hal.transpose" || k == "hal.slice" || k == "hal.reshape" ||
          k == "hal.mul_aa" || k == "hal.mul_a1b" || k == "hal.b2a" ||
          k == "hal.a2b")
        ranges.emplace_back(commandAt.at(step.begin), commandAt.at(step.end));
    }
    fusion::apply(program, ranges);
    arena.relocate(program, storage.buffer);
    return std::move(program);
  }
};
} // namespace
void writePlan(const std::string &directory, const ProtocolGraph &g,
               std::vector<plan::Tensor> inputs, plan::Tensor output) {
  if (g.privateOutputs.size() != 1)
    throw std::runtime_error("expected one private P2 output");
  auto transfers = planTransfers(g, Transport::Direct);
  for (unsigned rank = 0; rank < 3; ++rank) {
    plan::PartyPlan p;
    p.rank = rank;
    p.blocks = g.randomBlocks;
    std::vector<size_t> localIndex(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i)
      if (inputs[i].owner == rank) {
        localIndex[i] = p.inputs.size();
        p.inputs.push_back(inputs[i]);
      }
    if (rank == output.owner) p.outputs.push_back(output);
    p.program = CompileParty(g, transfers, inputs, rank).build(output);
    for (auto &buffer : p.program.buffers)
      if (buffer.kind == plan::Region::HostInput)
        buffer.index = localIndex.at(buffer.index);
    auto name = "P" + std::to_string(rank + 1) + ".mplan";
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(std::filesystem::path(directory) / name, std::ios::binary);
    plan::Writer{out}(p);
    out.close();
  }
}
} // namespace gpu_mpc::aby3
