// Verify the diagnostic marker plan against the original serial P2 command stream.
#include "src/protocols/aby3/Plan.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace gpu_mpc::plan;

PartyPlan load(const char *path) {
  std::ifstream f(path, std::ios::binary);
  auto plan = readParty(f, std::filesystem::file_size(path));
  if (plan.rank != 1) throw std::runtime_error("expected P2 plan");
  for (size_t i = 0; i < plan.program.commands.size(); ++i)
    if (plan.program.commands[i].predecessor != i)
      throw std::runtime_error("this event mapping requires a serial graph");
  return plan;
}

// Independent literals can exchange order inside a single interval in the tagged
// graph. Device arena offsets can change when marker literals are allocated.
std::string signature(const Command &c, const Program &p) {
  std::ostringstream s;
  s << int(c.op) << '/' << c.grid << '/' << c.threads << '/' << c.bytes;
  for (auto &arg : c.args) {
    if (arg.buffer == UINT64_MAX) {
      s << 'i';
      for (auto v : arg.value) s << '.' << int(v);
    } else {
      const auto &b = p.buffers.at(arg.buffer);
      s << 'r' << int(b.kind);
      if (b.kind != Region::Device) s << '.' << b.index << '.' << arg.offset;
    }
  }
  return s.str();
}

int main(int argc, char **argv) {
  if (argc != 5) return 2;
  auto base = load(argv[1]), tagged = load(argv[2]);
  if (base.blocks != tagged.blocks) throw std::runtime_error("different PRG schedule");
  const auto &commands = base.program.commands;
  if (commands.at(0).op != Op::Copy ||
      base.program.buffers.at(commands.at(0).args.at(1).buffer).kind != Region::HostBatch)
    throw std::runtime_error("expected batch header at command 0");
  size_t copy_start = 1;
  while (commands.at(copy_start).op == Op::MaskRanges) ++copy_start;
  if (copy_start != 3) throw std::runtime_error("expected one mask range per peer");
  std::ifstream labels(argv[3]);
  std::vector<std::pair<size_t, std::string>> bounds{{1, "prg"}, {copy_start, "resident_copies"}};
  size_t index = 0, marker = 0;
  std::map<std::string, int> diff;
  auto check = [&]() {
    if (std::any_of(diff.begin(), diff.end(), [](auto &v){ return v.second != 0; }))
      throw std::runtime_error("command multiset mismatch before command " + std::to_string(index));
    diff.clear();
  };
  for (const auto &c : tagged.program.commands) {
    U value = 0;
    if (c.op == Op::Fill && c.args.at(2).value.size() == sizeof(U))
      std::memcpy(&value, c.args.at(2).value.data(), sizeof(U));
    if (value == 9000000000ULL + marker) {
      check();
      if (!marker) {
        for (size_t i = copy_start; i < index; ++i)
          if (commands[i].op != Op::Copy ||
              base.program.buffers.at(commands[i].args.at(1).buffer).kind != Region::HostShare)
            throw std::runtime_error("unexpected command in resident input-copy prefix");
      }
      std::string stage;
      if (!(labels >> stage) || index <= bounds.back().first)
        throw std::runtime_error("missing stage or empty interval at " + std::to_string(index));
      bounds.emplace_back(index, stage);
      ++marker;
    } else {
      ++diff[signature(c, tagged.program)];
      --diff[signature(commands.at(index++), base.program)];
    }
  }
  check();
  std::string extra;
  if (!marker || index != commands.size() || labels >> extra || bounds.back().second != "reveal" ||
      commands.back().op != Op::Copy ||
      base.program.buffers.at(commands.back().args.at(0).buffer).kind != Region::HostOutput)
    throw std::runtime_error("incomplete command coverage or missing output copy");
  bounds.emplace_back(index, "end");
  std::ofstream out(argv[4]);
  for (const auto &[command, stage] : bounds) out << command << " " << stage << "\n";
  if (!out) throw std::runtime_error("unable to write verified boundaries");
  std::cout << index << " original serial P2 commands, " << marker << " checked HAL intervals\n";
}
