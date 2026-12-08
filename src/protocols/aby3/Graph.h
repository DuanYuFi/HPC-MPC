#pragma once

#include "src/protocols/aby3/Local.h"
#include "src/protocols/aby3/Plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace gpu_mpc::aby3 {

// Party indices are zero based. The two slots on party i represent (x_i, x_{i+1}).
using NodeId = size_t;
using Replicated = std::array<std::array<NodeId, 2>, 3>;

struct Shape {
  std::vector<size_t> dims;
  size_t rows() const { return dims.at(0); }
  size_t cols() const { return dims.at(1); }
  size_t elements() const;
  size_t bytes() const;
};

struct Input { size_t argument, slot; };
struct PairRandom { unsigned peer; uint64_t firstBlock; };
struct Literal { std::vector<uint64_t> words; };  // One word denotes a splat.
struct Select {};  // Locally held choice bit and two local messages.
struct PrivateInput { size_t argument; };
struct Transfer { unsigned from; };
using Operation = std::variant<Input, PrivateInput, Literal, PairRandom, Binary, Shift,
                               Layout, Join, Select, Transfer, RotateRows, RsqrtFactors>;

// Each node produces one FM64 tensor on its owner. A transfer is the only
// node with a dependency on another party and its node ID is its message ID.
struct Node {
  unsigned party;
  Shape shape;
  Operation op;
  std::vector<NodeId> deps;
};

struct ProtocolStep {
  std::string kernel;
  Replicated result;
  NodeId begin{}, end{};
};

struct ProtocolGraph {
  std::vector<Shape> arguments;
  std::vector<Node> nodes;  // Topological order, IDs are indices.
  std::vector<ProtocolStep> steps;
  std::vector<Replicated> outputs;
  std::vector<NodeId> privateOutputs;  // Directed reconstruction on P2.
  uint64_t randomBlocks = 0;  // AES blocks reserved per execution.
};

enum class Transport { Mailbox, Direct };

struct TransferSlot {
  unsigned from, to;
  size_t bytes, offset, signalIndex;
};

struct TransferPlan {
  std::array<std::array<size_t, 3>, 3> messages{};
  std::vector<std::optional<TransferSlot>> slots;  // Indexed by graph node ID.
  std::array<std::array<size_t, 3>, 3> capacity{};  // [sender][receiver]
};
plan::EdgeMemory planEdge(const TransferPlan &, unsigned rank, unsigned peer);
TransferPlan planTransfers(const ProtocolGraph &graph, Transport transport);

// One CUDA thread encrypts one 128-bit counter. Both endpoints retain the
// original firstBlock even though their device-local mask offsets can differ.
constexpr unsigned maskTileBlocks = 128;
struct MaskTile { uint64_t firstBlock; size_t wordOffset; unsigned blocks; };
struct MaskPlan {
  std::vector<size_t> wordOffsets;
  std::array<std::vector<MaskTile>, 3> tiles;
  std::array<size_t, 3> words{};
};
MaskPlan planMasks(const ProtocolGraph &graph, unsigned party, unsigned blocksPerEntry = maskTileBlocks);

void dumpGraph(std::ostream &out, const ProtocolGraph &graph,
               std::optional<unsigned> party = std::nullopt);

}  // namespace gpu_mpc::aby3
