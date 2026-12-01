#pragma once
#include "libspu/dialect/pphlo/IR/types.h"
#include "src/protocols/aby3/Bindings.h"
#include "src/protocols/aby3/CompilePlan.h"
#include "src/protocols/aby3/Lower.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <filesystem>
#include <set>

namespace gpu_mpc {
inline void mergeInputs(mlir::func::FuncOp main, llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    throw std::runtime_error("cannot read input bindings");
  auto json = llvm::json::parse((*buffer)->getBuffer());
  if (!json)
    throw std::runtime_error(llvm::toString(json.takeError()));
  auto *obj = json->getAsObject();
  auto *args = obj ? obj->getArray("arguments") : nullptr;
  if (!args)
    throw std::runtime_error("expected arguments array");
  std::set<unsigned> seen;
  for (auto &item : *args) {
    auto *x = item.getAsObject();
    auto pos = x ? x->getInteger("position") : std::nullopt;
    if (!pos || *pos < 0 || uint64_t(*pos) >= main.getNumArguments() ||
        !seen.insert(*pos).second)
      throw std::runtime_error("invalid or duplicate binding position");
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(
        main.getArgument(*pos).getType());
    if (!t)
      throw std::runtime_error("expected ranked input tensor");
    if (x->get("shape")) {
      auto *shape = x->getArray("shape");
      if (!shape || shape->size() != size_t(t.getRank()))
        throw std::runtime_error("binding rank mismatch");
      for (size_t d = 0; d < shape->size(); ++d)
        if ((*shape)[d].getAsInteger() != t.getDimSize(d))
          throw std::runtime_error("binding shape mismatch");
    }
    auto elem = t.getElementType();
    if (auto s = mlir::dyn_cast<mlir::spu::pphlo::SecretType>(elem))
      elem = s.getBaseType();
    if (x->get("dtype") && x->getString("dtype") != aby3::dtype(elem))
      throw std::runtime_error("binding dtype mismatch");
    for (auto key : {"name", "owner"}) {
      if (!x->get(key))
        continue;
      auto value = x->getString(key);
      if (!value || value->empty())
        throw std::runtime_error("invalid binding field");
      auto attr = std::string("mpc.") + key;
      auto old = main.getArgAttr(*pos, attr);
      auto next = mlir::StringAttr::get(main.getContext(), *value);
      if (old && old != next)
        throw std::runtime_error("conflicting " + attr +
                                 " for @main argument " + std::to_string(*pos));
      main.setArgAttr(*pos, attr, next);
    }
  }
}

inline plan::Tensor tensor(mlir::Type type, std::string name, unsigned owner) {
  auto t = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!t || !t.hasStaticShape())
    throw std::runtime_error("expected static GPU tensor shape");
  return {name,
          aby3::dtype(t.getElementType()),
          owner,
          {t.getShape().begin(), t.getShape().end()}};
}
inline void writePlan(const std::string &directory, mlir::ModuleOp module, const Protocol &protocol) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.getNumResults() != 1)
    throw std::runtime_error("expected single-result @main");
  std::vector<plan::Tensor> inputs;
  std::vector<unsigned> owners;
  for (auto arg : main.getArguments()) {
    auto index = arg.getArgNumber();
    if (representation(arg.getType()) == 'P')
      throw std::runtime_error(
          "GPU plan does not support public runtime argument " +
          std::to_string(index));
    auto field = [&](llvm::StringRef key) {
      auto attr = main.getArgAttrOfType<mlir::StringAttr>(index, key);
      if (!attr)
        throw std::runtime_error(
            "missing " + key.str() + " for @main argument " +
            std::to_string(index) + "; supply --input-bindings");
      return attr.getValue().str();
    };
    auto name = field("mpc.name"), owner = field("mpc.owner");
    if (name.empty() || name == "." || name == ".." ||
        name.find('\0') != name.npos ||
        std::filesystem::path(name).filename() != name ||
        (owner != "P1" && owner != "P2"))
      throw std::runtime_error("invalid private input binding for argument " +
                               std::to_string(index));
    owners.push_back(owner == "P1" ? 0 : 1);
    inputs.push_back(tensor(arg.getType(), name, owners.back()));
  }
  auto graph = aby3::lowerAby3(module, protocol, owners);
  aby3::writePlan(directory, graph, std::move(inputs),
                  tensor(main.getResultTypes()[0], "result", 1));
}
} // namespace gpu_mpc
