#pragma once

#include "src/protocols/aby3/Plan.h"

#include <map>
#include <utility>

namespace gpu_mpc::aby3 {

// Run before arena relocation, when each temporary has a unique logical ID.
// The compiler allocates a fresh destination for every external input copy.
inline void deferWeightCopies(plan::Program &program, const std::vector<plan::Tensor> &inputs) {
  using namespace plan;
  std::map<U, Command> pending;
  std::vector<Command> ordered;
  ordered.reserve(program.commands.size());
  auto append = [&](Command &cmd) {
    cmd.predecessor = ordered.size();
    ordered.push_back(std::move(cmd));
  };
  for (size_t i = 0; i < program.commands.size(); ++i) {
    auto &cmd = program.commands[i];
    if (cmd.predecessor != i) throw std::logic_error("first-use scheduling requires a serial plan");
    if (cmd.op == Op::Copy && cmd.args.at(1).buffer < program.buffers.size()) {
      const auto &src = program.buffers[cmd.args[1].buffer];
      if (src.kind == Region::HostShare && inputs.at(src.index / 2).owner == 0) {
        const auto dst = cmd.args.at(0);
        if (dst.offset || !(dst.buffer & (U{1} << 63)) || cmd.bytes != src.bytes ||
            !pending.emplace(dst.buffer, std::move(cmd)).second)
          throw std::logic_error("expected a full resident share copy to a new temporary");
        continue;
      }
    }
    for (const auto &arg : cmd.args) {
      auto found = pending.find(arg.buffer);
      if (found != pending.end()) {
        append(found->second);
        pending.erase(found);
      }
    }
    append(cmd);
  }
  // Keep copies of unconsumed inputs as part of the timed workload as well.
  for (auto &entry : pending) append(entry.second);
  if (ordered.size() != program.commands.size()) throw std::logic_error("lost plan command");
  program.commands = std::move(ordered);
}

} // namespace gpu_mpc::aby3
