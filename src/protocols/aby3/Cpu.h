#pragma once

#include "src/protocols/aby3/Execution.h"

namespace gpu_mpc::aby3 {
using CpuResult = ExecutionResult;

// One session owns fresh pairwise keys in edge order P1/P2, P2/P3, P3/P1.
// Reuse this session for repeated invocations with the same keys.
class CpuSession {
 public:
  using Key = PairKey;
  explicit CpuSession(std::array<Key, 3> keys) : keys_(keys) {}
  CpuResult run(const ProtocolGraph &graph, const PartyShares &inputs,
                const std::vector<size_t> &observeSteps = {});

 private:
  const std::array<Key, 3> keys_;
  RandomBlocks blocks_;
};

}  // namespace gpu_mpc::aby3
