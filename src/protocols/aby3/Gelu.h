#pragma once
#include "src/pphlo_to_hal/native/Protocol.h"

namespace gpu_mpc::aby3 {
void expandGelu(mlir::ModuleOp module, const Protocol &protocol);
}
