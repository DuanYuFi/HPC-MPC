#pragma once

#include <map>
#include <string>
#include <vector>

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"

namespace gpu_mpc {

// P is an ordinary tensor. Only A and B have an encoding.
char representation(mlir::Type type);
mlir::RankedTensorType withRep(mlir::RankedTensorType type, char rep);
bool provenBit(mlir::Value value);
std::string spelling(mlir::Type type);

struct Capability {
  std::string kernel, semantic, inputs, outputs;
  std::vector<unsigned> oneBit;
  std::vector<std::string> dtypes;
  std::vector<std::vector<int64_t>> shapes;
  std::map<std::string, std::string> attributes;
  bool standard = false;

  bool accepts(mlir::ValueRange args, mlir::DictionaryAttr attrs,
               llvm::StringRef convertedInputs = {}) const;
};

struct Protocol {
  std::string name;
  std::vector<Capability> capabilities;
  static Protocol load(llvm::StringRef path);
  const Capability *
  find(llvm::StringRef semantic, mlir::ValueRange args,
       mlir::DictionaryAttr attrs = {},
       llvm::ArrayRef<mlir::RankedTensorType> results = {},
       llvm::StringRef convertedInputs = {}) const;
  const Capability *named(llvm::StringRef kernel) const;
};

mlir::LogicalResult verifyHal(mlir::ModuleOp module, const Protocol &protocol);
} // namespace gpu_mpc
