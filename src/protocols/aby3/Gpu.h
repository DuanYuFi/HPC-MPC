#pragma once

#include "src/protocols/aby3/Execution.h"

namespace gpu_mpc::aby3 {
// Party i owns its buffers on CUDA ordinal i. Keys follow edge order 01, 12, 20.
class GpuSession {
 public:
  explicit GpuSession(std::array<PairKey, 3> keys) : keys_(keys) {}
  ExecutionResult run(const ProtocolGraph &graph, const PartyShares &inputs,
                      const std::vector<size_t> &observeSteps = {});

 private:
  const std::array<PairKey, 3> keys_;
  RandomBlocks blocks_;
};
}  // namespace gpu_mpc::aby3
