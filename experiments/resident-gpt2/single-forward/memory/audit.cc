// Compare the unwrapped MPLANs before and after first-use copy scheduling.
#include "src/protocols/aby3/Plan.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <sstream>
using namespace gpu_mpc::plan;

PartyPlan load(const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary);
  return readParty(f, std::filesystem::file_size(path));
}

// Relocated arena offsets vary. All other argument values and instruction fields
// must match, in order, apart from the positions of complete HostShare copies.
Bytes signature(const Command &c) {
  auto copy = c;
  copy.predecessor = 0;
  for (auto &a : copy.args)
    if (a.buffer == 0) a.offset = 0;
  std::ostringstream out(std::ios::binary);
  Writer{out}(copy);
  auto s = out.str();
  return {s.begin(), s.end()};
}

struct Schedule {
  std::vector<Bytes> main;
  std::map<U, Bytes> copies;
  U copied = 0;
  explicit Schedule(const PartyPlan &plan) {
    const auto &p = plan.program;
    if (p.buffers.empty() || p.buffers[0].kind != Region::Device)
      throw std::runtime_error("missing plan arena");
    for (size_t i = 0; i < p.commands.size(); ++i) {
      const auto &c = p.commands[i];
      if (c.predecessor != i) throw std::runtime_error("non-serial plan");
      if (c.op == Op::Copy && p.buffers.at(c.args.at(1).buffer).kind == Region::HostShare) {
        const auto &src = p.buffers[c.args[1].buffer];
        if (c.bytes != src.bytes || !copies.emplace(src.index, signature(c)).second)
          throw std::runtime_error("unexpected input share copy");
        copied += c.bytes;
      } else {
        main.push_back(signature(c));
      }
    }
  }
};

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  for (unsigned r = 1; r <= 3; ++r) {
    auto name = "P" + std::to_string(r) + ".mplan";
    auto a = load(std::filesystem::path(argv[1]) / name);
    auto b = load(std::filesystem::path(argv[2]) / name);
    const auto oldArena = a.program.buffers.at(0).bytes, newArena = b.program.buffers.at(0).bytes;
    auto sa = Schedule(a), sb = Schedule(b);
    if (sa.main != sb.main || sa.copies != sb.copies) throw std::runtime_error("instruction mismatch");
    a.program.commands.clear(); b.program.commands.clear();
    a.program.buffers[0].bytes = 0; b.program.buffers[0].bytes = 0;
    std::ostringstream p, q;
    Writer{p}(a); Writer{q}(b);
    if (p.str() != q.str()) throw std::runtime_error("metadata or randomness mismatch");
    std::cout << name << " old_arena=" << oldArena << " new_arena=" << newArena
              << " share_copy_bytes=" << sa.copied << " share_copies=" << sa.copies.size()
              << " other_commands=" << sa.main.size() << " prg_blocks=" << a.blocks << '\n';
  }
}
