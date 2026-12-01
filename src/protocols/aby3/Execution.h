#pragma once

#include "src/protocols/aby3/Graph.h"

#include <limits>
#include <mutex>
#include <stdexcept>

namespace gpu_mpc::aby3 {
using Words = std::vector<uint64_t>;
using PartyShares = std::array<std::vector<std::array<Words, 2>>, 3>;
using PairKey = std::array<uint64_t, 2>;  // High and low words of the AES key.

struct Message {
  NodeId id;
  unsigned from, to;
  size_t bytes;
};

struct ExecutionResult {
  PartyShares outputs;
  std::vector<Message> transfers;
  PartyShares observed;  // Only the steps requested by the test/debug caller.
};

// Reserve disjoint AES counter ranges, including across concurrent or failed runs.
class RandomBlocks {
 public:
  uint64_t reserve(uint64_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (count > std::numeric_limits<uint64_t>::max() - next_)
      throw std::overflow_error("session exhausted pairwise random stream");
    auto base = next_;
    next_ += count;
    return base;
  }

 private:
  std::mutex mutex_;
  uint64_t next_ = 0;
};

inline unsigned pairEdge(unsigned party, unsigned peer) {
  if (party >= 3 || peer >= 3 || peer == party)
    throw std::invalid_argument("invalid pairwise PRG endpoints");
  return (party + 1) % 3 == peer ? party : peer;
}
}  // namespace gpu_mpc::aby3
