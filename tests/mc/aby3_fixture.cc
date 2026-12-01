// Test adapter: only this driver exports intermediate shares and uses fixed keys.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#ifdef ABY3_GPU_FIXTURE
#include "src/protocols/aby3/Gpu.h"
using Session = gpu_mpc::aby3::GpuSession;
#else
#include "src/protocols/aby3/Cpu.h"
using Session = gpu_mpc::aby3::CpuSession;
#endif
#include "src/protocols/aby3/Lower.h"
#include "src/pphlo_to_hal/native/Dialect.h"

namespace {
using namespace gpu_mpc::aby3;
using std::filesystem::path;

ProtocolGraph load(const char *file) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::func::FuncDialect, gpu_mpc::hal::HalDialect>();
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(file, &context);
  if (!module) throw std::runtime_error("cannot parse test HAL");
  return lowerAby3(*module, gpu_mpc::Protocol::load(""));
}

path shareFile(const path &dir, unsigned p, const std::string &name, size_t slot) {
  return dir / ("P" + std::to_string(p + 1) + "." + name + "." + std::to_string(slot) + ".bin");
}

void writeShares(const path &dir, const std::string &name, const PartyShares &shares, size_t i) {
  for (unsigned p = 0; p < 3; ++p)
    for (size_t slot = 0; slot < 2; ++slot) {
      const auto &words = shares[p][i][slot];
      std::ofstream output(shareFile(dir, p, name, slot), std::ios::binary);
      output.exceptions(std::ios::badbit | std::ios::failbit);
      output.write(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint64_t));
      output.close();
    }
}

void run(const char *file, const path &dir, bool repeat) {
  const auto graph = load(file);  // Module and MLIR context have gone out of scope.
  std::vector<size_t> products;
  for (size_t i = 0; i < graph.steps.size(); ++i)
    if (graph.steps[i].kernel == "hal.matmul_aa")
      products.push_back(i);

  PartyShares inputs;
  for (unsigned p = 0; p < 3; ++p) {
    inputs[p].resize(graph.arguments.size());
    for (size_t arg = 0; arg < graph.arguments.size(); ++arg) {
      for (size_t slot = 0; slot < 2; ++slot) {
        auto name = shareFile(dir, p, "arg" + std::to_string(arg), slot);
        auto shape = graph.arguments[arg];
        if (std::filesystem::file_size(name) != shape.bytes())
          throw std::runtime_error("invalid share size: " + name.string());
        auto &words = inputs[p][arg][slot];
        words.resize(shape.elements());
        std::ifstream input(name, std::ios::binary);
        if (!input.read(reinterpret_cast<char *>(words.data()), shape.bytes()))
          throw std::runtime_error("cannot read " + name.string());
      }
    }
  }
  Session session({{{1, 2}, {3, 4}, {5, 6}}});
  auto result = session.run(graph, inputs, products);
  for (const auto &m : result.transfers)
    std::cout << "msg=" << m.id << " P" << m.from + 1 << "->P" << m.to + 1
              << " bytes=" << m.bytes << "\n";
  for (size_t i = 0; i < graph.outputs.size(); ++i)
    writeShares(dir, "out" + std::to_string(i), result.outputs, i);
  for (size_t i = 0; i < products.size(); ++i)
    writeShares(dir, "product" + std::to_string(products[i]), result.observed, i);
  if (repeat) {
    auto next = session.run(graph, inputs);
    for (size_t i = 0; i < graph.outputs.size(); ++i)
      writeShares(dir, "repeat" + std::to_string(i), next.outputs, i);
  }
}
}  // namespace

int main(int argc, char **argv) {
  try {
    bool repeat = argc == 4 && std::string(argv[3]) == "--repeat";
    if (argc != 3 && !repeat)
      throw std::runtime_error("usage: " + std::string(argv[0]) + " HAL SHARES_DIR [--repeat]");
    run(argv[1], argv[2], repeat);
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << argv[0] << ": " << ex.what() << "\n";
    return 1;
  }
}
