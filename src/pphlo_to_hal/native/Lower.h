#pragma once

#include "mlir/Pass/Pass.h"
#include "src/pphlo_to_hal/native/Protocol.h"

namespace gpu_mpc {
void exposeComposites(mlir::ModuleOp module);
std::unique_ptr<mlir::Pass> createLowerPass(const Protocol &protocol);
}
