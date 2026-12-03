#include "src/protocols/aby3/Cpu.h"

#include "src/protocols/aby3/Party.h"

#include <stdexcept>
#include <unordered_map>

#include "yacl/crypto/tools/prg.h"

namespace gpu_mpc::aby3 {
namespace {
using Storage = std::unordered_map<NodeId, Words>;

Words pairRandom(Shape shape, const CpuSession::Key &key, uint64_t start) {
  Words words(shape.elements());
  if (!words.empty())
    yacl::crypto::FillPRand(yacl::crypto::SymmetricCrypto::CryptoType::AES128_ECB,
                            yacl::MakeUint128(key[0], key[1]), 0, start,
                            reinterpret_cast<char *>(words.data()), shape.bytes());
  return words;
}

Words binary(Binary op, const Words &x, const Words &y, Shape out, size_t k) {
  Words result(out.elements());
  if (op == Binary::Matmul) {
    auto rows = out.rows(), cols = out.cols();
    for (size_t i = 0; i < rows; ++i)
      for (size_t t = 0; t < k; ++t)
        for (size_t j = 0; j < cols; ++j)
          result[i * cols + j] += x[i * k + t] * y[t * cols + j];
  } else {
    for (size_t i = 0; i < result.size(); ++i) result[i] = element(op, x[i], y[i]);
  }
  return result;
}

Words compute(const Node &node, const std::array<const Words *, 3> &args, size_t inner) {
  if (auto op = std::get_if<Binary>(&node.op))
    return binary(*op, *args[0], *args[1], node.shape, inner);
  Words out(node.shape.elements());
  if (auto literal = std::get_if<Literal>(&node.op)) {
    if (literal->words.size() == 1) std::fill(out.begin(), out.end(), literal->words[0]);
    else out = literal->words;
  } else if (auto map = std::get_if<Layout>(&node.op)) {
    for (size_t i = 0; i < out.size(); ++i) out[i] = args[0]->at(map->source(i));
  } else if (auto join = std::get_if<Join>(&node.op)) {
    for (size_t i = 0; i < out.size(); ++i) out[i] = join->get(i, args[0]->data(), args[1]->data());
  } else if (auto shift = std::get_if<Shift>(&node.op)) {
    for (size_t i = 0; i < out.size(); ++i) out[i] = shiftWord((*args[0])[i], *shift);
  } else if (std::holds_alternative<RsqrtFactors>(node.op)) {
    size_t n = args[0]->size();
    for (size_t i = 0; i < n; ++i)
      rsqrtFactorWords((*args[0])[i], out[i], out[n + i]);
  } else if (auto r = std::get_if<RotateRows>(&node.op)) {
    auto width = node.shape.dims.back();
    for (size_t i = 0; i < out.size(); ++i) {
      auto row = i/width;
      out[i] = args[0]->at(row*r->period + ((i%width-args[1]->at(row)) & (r->period-1)));
    }
  } else if (std::holds_alternative<Select>(node.op)) {
    for (size_t i = 0; i < out.size(); ++i)
      out[i] = ((*args[0])[i] & 1) ? (*args[2])[i] : (*args[1])[i];
  } else throw std::logic_error("unexpected CPU operation");
  return out;
}

struct CpuDevice {
  using Value = Words;
  Party &party;
  Words upload(Words words, Shape) { return words; }
  Words download(const Words &words) { return words; }
  Words compute(NodeId, const Node &n, const std::array<const Words *, 3> &args, size_t inner) {
    if (auto draw = std::get_if<PairRandom>(&n.op))
      return pairRandom(n.shape, party.key(draw->peer), draw->firstBlock);
    return aby3::compute(n, args, inner);
  }
  void send(NodeId id, unsigned to, const Words &data, Shape shape) {
    party.write(to, &id, sizeof(id));
    party.write(to, data.data(), shape.bytes());
  }
  Words receive(NodeId id, unsigned from, Shape shape) {
    NodeId incoming;
    party.read(from, &incoming, sizeof(incoming));
    if (incoming != id) throw std::runtime_error("CPU message ID mismatch");
    Words data(shape.elements());
    party.read(from, data.data(), shape.bytes());
    return data;
  }
};
}  // namespace

CpuResult CpuSession::run(const ProtocolGraph &graph, const PartyShares &inputs,
                          const std::vector<size_t> &observeSteps) {
  auto base = blocks_.reserve(graph.randomBlocks);
  CpuResult result;
  std::array<Storage, 3> values;
  for (const auto &party : inputs)
    if (party.size() != graph.arguments.size())
      throw std::invalid_argument("wrong number of party inputs");
  for (NodeId id = 0; id < graph.nodes.size(); ++id) {
    const auto &node = graph.nodes[id];
    auto &local = values.at(node.party);
    Words output;
    if (auto input = std::get_if<Input>(&node.op)) {
      const auto &words = inputs.at(node.party).at(input->argument).at(input->slot);
      if (words.size() != node.shape.elements())
        throw std::invalid_argument("input share shape mismatch");
      output = words;
    } else if (auto random = std::get_if<PairRandom>(&node.op)) {
      unsigned edge = pairEdge(node.party, random->peer);
      output = pairRandom(node.shape, keys_.at(edge), base + random->firstBlock);
    } else if (auto transfer = std::get_if<Transfer>(&node.op)) {
      // A message copies its entire payload into receiver-owned storage.
      output = values.at(transfer->from).at(node.deps.at(0));
      result.transfers.push_back({id, transfer->from, node.party, output.size() * sizeof(uint64_t)});
    } else {
      std::array<const Words *, 3> args{};
      for (size_t i = 0; i < node.deps.size(); ++i) args.at(i) = &local.at(node.deps[i]);
      size_t inner = 0;
      if (auto op = std::get_if<Binary>(&node.op); op && *op == Binary::Matmul)
        inner = graph.nodes.at(node.deps[0]).shape.dims.back();
      output = compute(node, args, inner);
    }
    local.emplace(id, std::move(output));
  }
  auto collect = [&](const Replicated &shares, PartyShares &destination) {
    for (unsigned p = 0; p < 3; ++p)
      destination[p].push_back({values[p].at(shares[p][0]), values[p].at(shares[p][1])});
  };
  for (const auto &ret : graph.outputs)
    collect(ret, result.outputs);
  for (auto step : observeSteps)
    collect(graph.steps.at(step).result, result.observed);
  return result;
}
std::vector<Words> runCpuParty(Party &party, const ProtocolGraph &graph, LoadInput load) {
  CpuDevice device{party};
  return executeParty(party, graph, load, device);
}
}  // namespace gpu_mpc::aby3
