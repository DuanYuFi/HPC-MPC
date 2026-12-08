// Transfer eager HAL or model labels to the fused first-use plan; separate every
// resident copy, including copies inserted between commands of the same stage.
#include "src/protocols/aby3/Plan.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace gpu_mpc::plan;

PartyPlan load(const char *path) {
  std::ifstream in(path, std::ios::binary);
  auto plan = readParty(in, std::filesystem::file_size(path));
  if (plan.rank != 1) throw std::runtime_error("expected P2");
  for (size_t i = 0; i < plan.program.commands.size(); ++i)
    if (plan.program.commands[i].predecessor != i)
      throw std::runtime_error("expected a serial plan");
  return plan;
}

bool resident(const Program &p, const Command &c) {
  return c.op == Op::Copy && p.buffers.at(c.args.at(1).buffer).kind == Region::HostShare;
}

std::string signature(Command c) {
  c.predecessor = 0;
  for (auto &arg : c.args)
    if (arg.buffer == 0) arg.offset = 0;  // First-use changes arena placement.
  std::ostringstream out(std::ios::binary);
  Writer{out}(c);
  return out.str();
}

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  auto eager = load(argv[1]), first = load(argv[2]);
  auto &a = eager.program, &b = first.program;
  std::ifstream source(argv[3]);
  std::map<size_t, std::string> labels;
  size_t index;
  std::string name;
  while (source >> index >> name)
    if (!labels.emplace(index, name).second) throw std::runtime_error("duplicate boundary");
  if (labels.empty() || labels.begin()->first != 1 || labels.rbegin()->second != "end" ||
      labels.rbegin()->first != a.commands.size() || eager.blocks != first.blocks ||
      a.commands.size() != b.commands.size()) throw std::runtime_error("incomplete source map");
  size_t j = 0;
  std::string previous;
  for (size_t i = 0; i < b.commands.size(); ++i) {
    if (resident(b, b.commands[i])) {
      name = "resident_copies";
    } else {
      while (j < a.commands.size() && resident(a, a.commands[j])) ++j;
      if (j == a.commands.size() || signature(a.commands[j]) != signature(b.commands[i]))
        throw std::runtime_error("non-copy instruction mismatch");
      if (i) name = std::prev(labels.upper_bound(j))->second;
      ++j;
    }
    if (i && name != previous) {
      std::cout << i << " " << name << "\n";
      previous = name;
    }
  }
  while (j < a.commands.size() && resident(a, a.commands[j])) ++j;
  if (j != a.commands.size()) throw std::runtime_error("incomplete first-use map");
  std::cout << b.commands.size() << " end\n";
}
