#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "src/protocols/aby3/Graph.h"
#include "src/pphlo_to_hal/native/Protocol.h"

namespace gpu_mpc::aby3 {
// Verifies the HAL module, and returns a graph owning all its data.
ProtocolGraph lowerAby3(mlir::ModuleOp module, const Protocol &protocol,
                        const std::optional<std::vector<unsigned>> &owners = std::nullopt);
}  // namespace gpu_mpc::aby3
