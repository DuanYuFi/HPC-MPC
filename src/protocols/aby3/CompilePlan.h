#pragma once
#include "src/protocols/aby3/Graph.h"
#include "src/protocols/aby3/Plan.h"

namespace gpu_mpc::aby3 {
void writePlan(const std::string &, const ProtocolGraph &, std::vector<plan::Tensor>,
               plan::Tensor);
}
