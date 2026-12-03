#include "src/protocols/aby3/Graph.h"

#include <algorithm>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace gpu_mpc::aby3 {

size_t Shape::elements() const {
  size_t count = 1;
  for (auto dim : dims) {
    if (dim && count > std::numeric_limits<size_t>::max() / sizeof(uint64_t) / dim)
      throw std::overflow_error("FM64 tensor exceeds address space");
    count *= dim;
  }
  return count;
}

size_t Shape::bytes() const { return elements() * sizeof(uint64_t); }

namespace {
size_t checkedAdd(size_t a, size_t b) {
  if (b > std::numeric_limits<size_t>::max() - a)
    throw std::overflow_error("IPC receive arena exceeds address space");
  return a + b;
}

size_t alignUp(size_t bytes, size_t alignment) {
  return checkedAdd(bytes, (alignment - bytes % alignment) % alignment);
}
}  // namespace

TransferPlan planTransfers(const ProtocolGraph &graph, Transport transport) {
  TransferPlan plan;
  plan.slots.resize(graph.nodes.size());
  size_t largest = 1;
  for (NodeId id = 0; id < graph.nodes.size(); ++id) {
    const auto &node = graph.nodes[id];
    auto transfer = std::get_if<Transfer>(&node.op);
    if (!transfer) continue;
    unsigned from = transfer->from, to = node.party;
    if (from >= 3 || to >= 3 || from == to || node.deps.size() != 1 ||
        node.deps[0] >= id || graph.nodes[node.deps[0]].party != from ||
        graph.nodes[node.deps[0]].shape.dims != node.shape.dims)
      throw std::invalid_argument("invalid transfer in protocol graph");
    size_t bytes = node.shape.bytes(), offset = 0;
    largest = std::max(largest, bytes);
    if (transport == Transport::Direct && bytes) {
      auto &end = plan.capacity[from][to];
      offset = alignUp(end, 256);
      end = checkedAdd(offset, bytes);
    }
    plan.slots[id] = TransferSlot{from, to, bytes, offset, ++plan.messages[from][to]};
  }
  // Export dedicated 2 MiB-multiple allocations; never expose private tensors
  // through a CUDA IPC backing allocation. Keep identical mappings in A and B.
  for (unsigned from = 0; from < 3; ++from)
    for (unsigned to = 0; to < 3; ++to) {
      if (from == to) continue;
      auto &size = plan.capacity[from][to];
      size = alignUp(transport == Transport::Mailbox ? largest : std::max(size, size_t{1}), 2 << 20);
    }
  return plan;
}

plan::EdgeMemory planEdge(const TransferPlan &plan, unsigned rank, unsigned peer) {
  auto in = checkedAdd(plan.messages.at(peer).at(rank), 1);
  auto out = checkedAdd(plan.messages.at(rank).at(peer), 1);
  auto data = plan.capacity[peer][rank];
  if (in > SIZE_MAX / 8 || checkedAdd(in,out) > SIZE_MAX / 8)
    throw std::overflow_error("signal area exceeds address space");
  return {data, plan.capacity[rank][peer], checkedAdd(data, alignUp(in * 8, 2 << 20)),
          in, in+out, peer < rank ? 0 : out, rank < peer ? 0 : in};
}

MaskPlan planMasks(const ProtocolGraph &graph, unsigned party, unsigned blocksPerEntry) {
  if (!blocksPerEntry) throw std::invalid_argument("empty mask range");
  if (party >= 3) throw std::invalid_argument("invalid mask owner");
  MaskPlan plan;
  plan.wordOffsets.resize(graph.nodes.size());
  for (NodeId id = 0; id < graph.nodes.size(); ++id) {
    const auto &node = graph.nodes[id];
    const auto *draw = std::get_if<PairRandom>(&node.op);
    if (!draw || node.party != party) continue;
    const auto peer = draw->peer;
    const auto blocks = (node.shape.elements() + 1) / 2;
    if (peer >= 3 || peer == party || draw->firstBlock > graph.randomBlocks ||
        blocks > graph.randomBlocks - draw->firstBlock)
      throw std::invalid_argument("invalid pairwise mask range");
    auto &words = plan.words[peer];
    if (blocks > (std::numeric_limits<size_t>::max() / sizeof(uint64_t) - words) / 2)
      throw std::overflow_error("private mask arena exceeds address space");
    plan.wordOffsets[id] = words;
    for (size_t i = 0; i < blocks; i += blocksPerEntry) {
      auto count = std::min<size_t>(blocksPerEntry, blocks - i);
      plan.tiles[peer].push_back({draw->firstBlock + i, words + 2*i, unsigned(count)});
    }
    words += 2 * blocks;  // Pad an odd final FM64 word inside its own draw.
  }
  return plan;
}

void dumpGraph(std::ostream &out, const ProtocolGraph &graph,
               std::optional<unsigned> party) {
  if (party && *party >= 3)
    throw std::invalid_argument("expected party P1, P2 or P3");
  for (unsigned p = 0; p < 3; ++p) {
    if (party && *party != p) continue;
    out << "P" << p + 1 << "\n";
    for (NodeId id = 0; id < graph.nodes.size(); ++id) {
      const auto &node = graph.nodes[id];
      const auto *transfer = std::get_if<Transfer>(&node.op);
      if (node.party != p && !(transfer && transfer->from == p)) continue;
      out << "  n" << id << " ";
      if (transfer) {
        out << (p == node.party ? "recv" : "send") << " msg=" << id << " P"
            << transfer->from + 1 << "->P" << node.party + 1
            << " bytes=" << node.shape.bytes();
      } else if (auto arg = std::get_if<Input>(&node.op)) {
        out << "input arg=" << arg->argument << " slot=" << arg->slot;
      } else if (auto input = std::get_if<PrivateInput>(&node.op)) {
        out << "private_input arg=" << input->argument;
      } else if (auto literal = std::get_if<Literal>(&node.op)) {
        out << "literal words=[";
        for (size_t i = 0; i < literal->words.size(); ++i)
          out << (i ? "," : "") << literal->words[i];
        out << "]";
      } else if (std::holds_alternative<Join>(node.op)) {
        out << "concatenate";
      } else if (auto map = std::get_if<Layout>(&node.op)) {
        out << "layout offset=" << map->offset << " strides=[";
        for (size_t i = 0; i < map->rank; ++i) out << (i ? "," : "") << map->strides[i];
        out << "]";
      } else if (std::holds_alternative<RsqrtFactors>(node.op)) {
        out << "rsqrt_factors";
      } else if (std::holds_alternative<RotateRows>(node.op)) {
        out << "rotate_rows";
      } else if (std::holds_alternative<Select>(node.op)) {
        out << "select_local";
      } else if (auto rand = std::get_if<PairRandom>(&node.op)) {
        out << "pair_random peer=P" << rand->peer + 1 << " block=" << rand->firstBlock;
      } else if (auto bin = std::get_if<Binary>(&node.op)) {
        switch (*bin) {
          case Binary::Left: out << "lshift"; break;
          case Binary::Right: out << "rshift"; break;
          case Binary::RoundedDiv: out << "round_div"; break;
          case Binary::Add: out << "add"; break;
          case Binary::Sub: out << "sub"; break;
          case Binary::Mul: out << "mul"; break;
          case Binary::And: out << "and"; break;
          case Binary::Xor: out << "xor"; break;
          case Binary::Matmul: out << "matmul"; break;
        }
      } else {
        auto shift = std::get<Shift>(node.op);
        out << (shift.kind == ShiftKind::Left ? "lshift" :
                shift.kind == ShiftKind::Right ? "rshift" : "arshift") << " bits=" << shift.bits;
      }
      out << " shape=[";
      for (size_t i = 0; i < node.shape.dims.size(); ++i)
        out << (i ? "," : "") << node.shape.dims[i];
      out << "] deps=[";
      for (size_t i = 0; i < node.deps.size(); ++i)
        out << (i ? "," : "") << "n" << node.deps[i];
      out << "]\n";
    }
    for (auto ret : graph.privateOutputs)
      if (graph.nodes[ret].party == p) out << "  private_return n" << ret << "\n";
    for (size_t i = 0; i < graph.outputs.size(); ++i)
      out << "  return " << i << " = (n" << graph.outputs[i][p][0]
          << ",n" << graph.outputs[i][p][1] << ")\n";
  }
}
}  // namespace gpu_mpc::aby3
