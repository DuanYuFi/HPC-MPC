// Exercise the same local operations and protocol graph used by the plan compiler.
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "src/pphlo_to_hal/native/Dialect.h"
#include "src/protocols/aby3/Cpu.h"
#include "src/protocols/aby3/Lower.h"

namespace {
using namespace gpu_mpc::aby3;
namespace hal = gpu_mpc::hal;

ProtocolGraph compile(size_t count, size_t depth) {
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::func::FuncDialect, hal::HalDialect>();
  std::ostringstream text;
  std::string input = "tensor<" + std::to_string(count) + "xi64, #hal.A>";
  std::string result = "tensor<" + std::to_string(count) + "x" +
                       std::to_string(depth) + "xi1, #hal.A>";
  text << "module attributes {hal.protocol = \"aby3\", hal.version = 2 : i64, "
          "hal.target = \"FM64/fxp18\"} {func.func @main(%ids : " << input
       << ") -> " << result << " { %y = \"hal.one_hot_a\"(%ids) {depth = "
       << depth << " : i64} : (" << input << ") -> " << result
       << " return %y : " << result << " } }";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text.str(), &ctx);
  if (!module) throw std::runtime_error("invalid test HAL");
  return lowerAby3(*module, gpu_mpc::Protocol::load(""));
}

void append(PartyShares &inputs, const Words &plain, std::mt19937_64 &rng) {
  std::array<Words, 3> shares;
  for (uint64_t v : plain) {
    uint64_t a = rng(), b = rng();
    shares[0].push_back(a);
    shares[1].push_back(b);
    shares[2].push_back(v-a-b);
  }
  for (unsigned p=0; p<3; ++p) inputs[p].push_back({shares[p], shares[(p+1)%3]});
}

void check(size_t depth, const Words &ids) {
  auto graph = compile(ids.size(), depth);
  std::mt19937_64 rng(67);
  PartyShares inputs;
  append(inputs, ids, rng);
  CpuSession session({{{1, 2}, {3, 4}, {5, 6}}});
  for (unsigned batch = 0; batch < 2; ++batch) {
    auto result = session.run(graph, inputs);
    for (unsigned p = 0; p < 3; ++p) {
      if (result.outputs[p][0][1] != result.outputs[(p + 1) % 3][0][0])
        throw std::runtime_error("inconsistent replicated shares");
    }
    for (size_t i = 0; i < ids.size(); ++i) {
      for (size_t j = 0; j < depth; ++j) {
        uint64_t value = 0;
        for (unsigned p = 0; p < 3; ++p)
          value += result.outputs[p][0][0][i * depth + j];
        if (value != uint64_t(ids[i] == j))
          throw std::runtime_error("one-hot mismatch for index " + std::to_string(ids[i]));
      }
    }
  }
}
} // namespace

int main() {
  try {
    check(1, {0, 1});
    check(8, {0, 7, 8, 65536, UINT64_MAX, 0, 2, 7, 2, 0});
    check(13, {12, 12, 12, 12});
    check(13, {UINT64_MAX, 0, uint64_t(1) << 63, 12, (uint64_t(1) << 63) - 1});
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
