#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "src/pphlo_to_hal/native/Dialect.h"
#include "src/protocols/aby3/Bindings.h"
#include "src/protocols/aby3/Encode.h"
#include "src/protocols/aby3/Lower.h"
#include "src/protocols/aby3/Party.h"

namespace {
using namespace gpu_mpc::aby3;
namespace fs = std::filesystem;

template<class T>
std::vector<T> readTensor(const fs::path &path, size_t count) {
  auto bytes = count * sizeof(T);
  if (fs::file_size(path) != bytes) throw std::runtime_error("wrong size: " + path.string());
  std::vector<T> data(count);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(data.data()), bytes))
    throw std::runtime_error("cannot read " + path.string());
  return data;
}

Words loadTensor(const Binding &b, const fs::path &dir, size_t count) {
  auto path = dir / (b.name + ".bin");
  if (b.type == "float32") {
    auto data = readTensor<float>(path, count);
    Words words(count);
    std::transform(data.begin(), data.end(), words.begin(), encodeFloat);
    return words;
  }
  if (b.type == "int32") {
    auto data = readTensor<int32_t>(path, count);
    return Words(data.begin(), data.end());
  }
  if (b.type == "bool") {
    auto data = readTensor<uint8_t>(path, count);
    for (auto b : data) if (b > 1) throw std::runtime_error("invalid boolean input");
    return Words(data.begin(), data.end());
  }
  return readTensor<uint64_t>(path, count);
}

void writeResult(const char *path, const Words &words, const std::string &type) {
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  for (auto word : words) {
    if (type == "float32") {
      float value = decodeFloat(word);
      file.write(reinterpret_cast<const char *>(&value), sizeof(value));
    } else {
      size_t bytes = type == "bool" ? 1 : type == "int32" ? 4 : 8;
      file.write(reinterpret_cast<const char *>(&word), bytes);
    }
  }
  file.close();
}

#ifdef ABY3_GPU_WORKER
int64_t nowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

using RawInputs = std::vector<std::vector<float>>;

RawInputs readFloats(unsigned rank, const std::vector<Binding> &bindings,
                     const ProtocolGraph &graph, const std::string &dir) {
  RawInputs raw(bindings.size());
  for (size_t i = 0; i < bindings.size(); ++i)
    if (bindings[i].owner == rank)
      raw[i] = readTensor<float>(fs::path(dir) / (bindings[i].name + ".bin"), graph.arguments[i].elements());
  return raw;
}

void writeFloats(const std::string &path, const float *values, size_t n) {
  std::ofstream file;
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.open(path, std::ios::binary);
  if (n) file.write(reinterpret_cast<const char *>(values), n * sizeof(float));
  file.close();
}

void runBatches(Party &party, const ProtocolGraph &graph, const std::vector<Binding> &inputs,
                const std::string &resultType, char **args) {
  const std::string mode(args[9]);
  if (mode != "direct" && mode != "mailbox") throw std::invalid_argument("unknown transport");
  const auto transport = mode == "direct" ? Transport::Direct : Transport::Mailbox;
  const auto plan = planTransfers(graph, transport);
  const std::string prgName(args[10]);
  PrgMode prg = PrgMode::Batch;
  if (prgName == "node") prg = PrgMode::Node;
  else if (prgName == "pipeline") prg = PrgMode::Pipeline;
  else if (prgName != "batch") throw std::invalid_argument("unknown GPU PRG mode");
  auto lanes = std::stoul(args[11]);
  if (lanes == 0 || lanes > 64 || (lanes & (lanes - 1)) || (prg == PrgMode::Node && lanes != 1))
    throw std::invalid_argument("invalid lane count for GPU PRG mode");
  std::optional<uint64_t> nextBase;
  RandomBlocks blocks;
  std::ifstream jobs(args[4], std::ios::binary);
  if (!jobs) throw std::runtime_error("cannot open worker batch list");
  std::ofstream metrics;
  if (std::string(args[5]) != "-") {
    metrics.exceptions(std::ios::badbit | std::ios::failbit);
    metrics.open(args[5]);
    for (unsigned from = 0; from < 3; ++from)
      if (from != party.rank)
        metrics << "arena " << from << " " << party.rank << " "
                << plan.capacity[from][party.rank] << "\n";
  }
  auto session = openGpuParty(party, graph, plan, transport, prg, static_cast<unsigned>(lanes));
  const bool timeHost = metrics.is_open() && resultType == "float32" &&
      std::all_of(inputs.begin(), inputs.end(), [](const auto &b) { return b.type == "float32"; });
  party.barrier();
  std::string inputDir, staged, publish;
  for (size_t batch = 0; std::getline(jobs, inputDir, '\0'); ++batch) {
    if (!std::getline(jobs, staged, '\0') || !std::getline(jobs, publish, '\0'))
      throw std::runtime_error("incomplete worker batch list");
    auto start = nowNs();
    auto base = nextBase ? *nextBase : blocks.reserve(graph.randomBlocks);
    nextBase.reset();
    if (prg == PrgMode::Pipeline && jobs.peek() != std::char_traits<char>::eof())
      nextBase = blocks.reserve(graph.randomBlocks);
    RawInputs raw;
    if (timeHost) {
      raw = readFloats(party.rank, inputs, graph, inputDir);
      party.barrier();  // All file reads precede the first owner touching its host tensors.
    }
    auto hostStart = nowNs();
    std::vector<Words> encoded(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i)
      if (inputs[i].owner == party.rank) {
        if (timeHost) {
          encoded[i].resize(raw[i].size());
          std::transform(raw[i].begin(), raw[i].end(), encoded[i].begin(), encodeFloat);
        } else encoded[i] = loadTensor(inputs[i], inputDir, graph.arguments[i].elements());
      }
    party.barrier();
    auto ready = nowNs();
    auto result = session->run([&](size_t i, size_t) {
      if (inputs.at(i).owner != party.rank) throw std::logic_error("wrong private input owner");
      return std::move(encoded[i]);
    }, base, batch, nextBase);
    auto done = nowNs();
    if (timeHost) {
      std::vector<float> logits;
      if (party.rank == 1) {
        logits.resize(result.at(0).size());
        std::transform(result[0].begin(), result[0].end(), logits.begin(), decodeFloat);
      }
      auto hostEnd = nowNs();
      metrics << "host " << hostStart << " " << hostEnd << "\n";
      if (party.rank == 1) writeFloats(staged, logits.data(), logits.size());
    } else if (party.rank == 1) writeResult(staged.c_str(), result.at(0), resultType);
    party.barrier();  // All consumers and the staged output have completed.
    if (party.rank == 1 && !publish.empty()) fs::rename(staged, publish);
    party.barrier();  // The next batch may start after publication.
    auto end = nowNs();
    if (metrics.is_open())
      metrics << "batch " << batch << " " << start << " " << ready << " " << done << " "
              << end << " " << base << " " << graph.randomBlocks << "\n";
  }
  if (!jobs.eof()) throw std::runtime_error("cannot read worker batch list");
  session->close();
}
#endif

void run(char **args) {
  unsigned rank = std::stoul(args[1]);
  if (rank > 2) throw std::invalid_argument("invalid party rank");
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::func::FuncDialect, gpu_mpc::hal::HalDialect>();
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(args[2], &ctx);
  if (!module) throw std::runtime_error("cannot read HAL");
  auto main = module->lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.getNumResults() != 1) throw std::runtime_error("expected a single-result @main");
  auto inputs = readBindings(args[3], main);
  auto graph = lowerAby3(*module, gpu_mpc::Protocol::load(""), inputOwners(inputs));
  auto resultType = dtype(mlir::cast<mlir::RankedTensorType>(main.getResultTypes()[0]).getElementType());
  Party party(rank, {std::stoi(args[6]), std::stoi(args[7]), std::stoi(args[8])},
              !std::getenv("ABY3_QUIET_MESSAGES"));
  std::cout << "P" << rank + 1 << " pid=" << getpid();
#ifdef ABY3_GPU_WORKER
  std::cout << " gpu=" << rank << std::endl;
  runBatches(party, graph, inputs, resultType, args);
#else
  std::cout << " cpu" << std::endl;
  auto load = [&](size_t index, size_t size) {
    const auto &input = inputs.at(index);
    if (input.owner != rank) throw std::logic_error("wrong private input owner");
    return loadTensor(input, args[4], size);
  };
  auto result = runCpuParty(party, graph, load);
  if (rank == 1) writeResult(args[5], result.at(0), resultType);
#endif
}
}  // namespace

int main(int argc, char **argv) {
  std::signal(SIGPIPE, SIG_IGN);
  try {
#ifdef ABY3_GPU_WORKER
    const bool validCount = argc == 12;
#else
    const bool validCount = argc == 9;
#endif
    if (!validCount) throw std::invalid_argument("start with tests/mc/reference-run");
    run(argv);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << argv[0] << " rank=" << (argc > 1 ? argv[1] : "?") << ": " << e.what() << "\n";
    return 1;
  }
}
