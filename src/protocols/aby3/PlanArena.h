#pragma once

#include "src/protocols/aby3/Plan.h"

namespace gpu_mpc::aby3 {

// Compiler-only addresses. A temporary's byte displacement stays in Arg::offset
// until the party's complete command stream (including copies) is available.
class PlanArena {
public:
  plan::Arg temporary(plan::U bytes);
  plan::Arg reserve(plan::U bytes);
  void relocate(plan::Program &program, plan::U arena);

private:
  static constexpr plan::U temporaryTag = plan::U{1} << 63;
  std::vector<plan::U> sizes;
  plan::U end = 0;
};

} // namespace gpu_mpc::aby3
