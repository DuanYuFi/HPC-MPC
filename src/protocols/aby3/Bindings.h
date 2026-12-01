#pragma once

#include <string>
#include <vector>
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace gpu_mpc::aby3 {
struct Binding { unsigned owner; std::string name, type; };
std::string dtype(mlir::Type type);
std::vector<Binding> readBindings(const std::string &path, mlir::func::FuncOp main);
std::vector<unsigned> inputOwners(const std::vector<Binding> &inputs);
}  // namespace gpu_mpc::aby3
