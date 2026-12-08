// Audit the communication cut and optionally carry eager P2 event labels to
// the first-use schedule, where weight copies move to the consuming stage.
#include "src/protocols/aby3/Plan.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace gpu_mpc::plan;
PartyPlan load(const char *name) {
  std::ifstream f(name, std::ios::binary);
  return readParty(f, std::filesystem::file_size(name));
}
bool resident(const Program &p, const Command &c) {
  return c.op == Op::Copy &&
         p.buffers.at(c.args.at(1).buffer).kind == Region::HostShare;
}
Bytes signature(const Program &p, Command c) {
  c.predecessor = 0;
  for (auto &a : c.args)
    if (a.buffer == 0)
      a.offset = 0;
  std::ostringstream s(std::ios::binary);
  Writer{s}(c);
  auto bytes = s.str();
  return {bytes.begin(), bytes.end()};
}
int main(int argc, char **argv) {
  if (argc != 3 && argc != 5)
    return 2;
  auto a = load(argv[1]), b = load(argv[2]);
  if (a.blocks != b.blocks || a.rank != b.rank)
    throw std::runtime_error("plan mismatch");
  auto check = [](PartyPlan &p) {
    auto &pr = p.program;
    std::vector<Bytes> communication;
    U bytes = 0, copies = 0;
    std::map<U, U> hist;
    for (size_t i = 0; i < pr.commands.size(); ++i) {
      auto &c = pr.commands[i];
      if (c.predecessor != i)
        throw std::runtime_error("expected serial plan");
      ++hist[U(c.op)];
      if (resident(pr, c)) {
        bytes += c.bytes;
        ++copies;
      }
      if (c.op == Op::MaskRanges || c.op == Op::Wait || c.op == Op::Publish ||
          (c.op == Op::Copy &&
           pr.buffers.at(c.args[0].buffer).kind == Region::Outgoing))
        communication.push_back(signature(pr, c));
    }
    std::cout << "rank " << p.rank << " commands " << pr.commands.size()
              << " resident_copies " << copies << " resident_bytes " << bytes
              << " prg_blocks " << p.blocks << " transport_commands "
              << communication.size() << " arena_bytes "
              << pr.buffers.at(0).bytes << " op_counts";
    for (auto [op, n] : hist)
      std::cout << " " << op << "=" << n;
    std::cout << "\n";
    std::ostringstream meta(std::ios::binary);
    Writer w{meta};
    auto buffers = pr.buffers;
    buffers.at(0).bytes = 0;
    w(pr.edges, buffers, p.inputs, p.outputs, bytes, copies);
    return std::make_pair(meta.str(), communication);
  };
  auto original = check(a);
  auto candidate = check(b);
  if (original != candidate)
    throw std::runtime_error("communication or resident metadata changed");
  if (argc == 3)
    return 0;
  auto &e = a.program, &f = b.program;
  std::vector<size_t> before(e.commands.size() + 1);
  size_t j = 0;
  for (size_t i = 0; i < e.commands.size(); ++i) {
    before[i] = j;
    if (resident(e, e.commands[i]))
      continue;
    while (j < f.commands.size() && resident(f, f.commands[j]))
      ++j;
    if (j == f.commands.size() ||
        signature(e, e.commands[i]) != signature(f, f.commands[j]))
      throw std::runtime_error("first-use command mismatch");
    ++j;
  }
  while (j < f.commands.size() && resident(f, f.commands[j]))
    ++j;
  if (j != f.commands.size())
    throw std::runtime_error("unexpected trailing commands");
  before.back() = j;
  std::ifstream labels(argv[3]);
  std::map<size_t, std::string> mapped;
  size_t i;
  std::string name;
  while (labels >> i >> name)
    mapped[before.at(i)] = name;
  std::ofstream out(argv[4]);
  for (auto &[k, s] : mapped)
    out << k << " " << s << "\n";
  if (!out || mapped.empty())
    return 1;
}
