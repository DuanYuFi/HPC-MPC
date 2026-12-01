#include "src/protocols/aby3/Bindings.h"

#include <filesystem>
#include <stdexcept>
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

namespace gpu_mpc::aby3 {
namespace fs = std::filesystem;

std::string dtype(mlir::Type t) {
  if (t.isF32()) return "float32";
  if (t.isInteger(64)) return "int64";
  if (t.isInteger(32)) return "int32";
  if (t.isInteger(1)) return "bool";
  throw std::invalid_argument("unsupported private tensor type");
}

std::vector<Binding> readBindings(const std::string &path, mlir::func::FuncOp main) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) throw std::runtime_error("cannot open bindings");
  auto json = llvm::json::parse((*buffer)->getBuffer());
  if (!json) throw std::runtime_error(llvm::toString(json.takeError()));
  auto *root = json->getAsObject();
  auto *args = root ? root->getArray("arguments") : nullptr;
  if (!args || args->size() != main.getNumArguments()) throw std::runtime_error("invalid binding count");
  std::vector<Binding> result;
  for (auto arg : main.getArguments()) {
    auto i = arg.getArgNumber();
    auto *entry = (*args)[i].getAsObject();
    if (!entry || entry->getInteger("position") != i) throw std::runtime_error("invalid binding position");
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(arg.getType());
    if (!t) throw std::runtime_error("expected ranked HAL argument");
    auto *dims = entry->getArray("shape");
    if (!dims || dims->size() != size_t(t.getRank())) throw std::runtime_error("invalid binding rank");
    for (size_t j = 0; j < dims->size(); ++j)
      if ((*dims)[j].getAsInteger() != t.getDimSize(j)) throw std::runtime_error("binding shape differs from HAL");
    auto owner = entry->getString("owner"), name = entry->getString("name");
    auto type = dtype(t.getElementType());
    if (!owner || (*owner != "P1" && *owner != "P2") || entry->getString("dtype") != type ||
        !name || name->empty() || fs::path(name->str()).filename() != name->str())
      throw std::runtime_error("invalid binding owner, name or dtype");
    result.push_back({unsigned((*owner)[1] - '1'), name->str(), type});
  }
  return result;
}

std::vector<unsigned> inputOwners(const std::vector<Binding> &inputs) {
  std::vector<unsigned> owners;
  for (const auto &input : inputs) owners.push_back(input.owner);
  return owners;
}
}  // namespace gpu_mpc::aby3
