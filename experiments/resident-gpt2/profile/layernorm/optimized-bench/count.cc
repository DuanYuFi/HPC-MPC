// Count the P2 work between source-mapped LayerNorm events. Both P2 outgoing
// links in this deployment use the 192 KiB fused copy/publication threshold.
#include "src/protocols/aby3/Plan.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

using namespace gpu_mpc::plan;

int main(int argc, char **argv) {
  if (argc != 3) return 1;
  std::ifstream stream(argv[1], std::ios::binary);
  auto party = readParty(stream, std::filesystem::file_size(argv[1]));
  if (party.rank != 1) return 1;
  auto &p = party.program;
  std::ifstream labels(argv[2]);
  std::map<U, std::string> boundaries;
  U index;
  std::string phase;
  while (labels >> index >> phase) boundaries[index] = phase;
  std::map<std::string, std::map<std::string, U>> counts;
  for (U i = 0; i < p.commands.size(); ++i) {
    const auto &c = p.commands[i];
    if (c.predecessor != i) return 2;
    if (boundaries.count(i)) phase = boundaries.at(i);
    if (phase != "norm_rsqrt" && phase != "norm_divide") continue;
    auto &v = counts[phase];
    ++v["commands"];
    ++v["nodes"];
    if (c.op == Op::Copy && p.buffers.at(c.args[0].buffer).kind == Region::Outgoing) {
      ++v["sends"];
      v["sent_bytes"] += c.bytes;
      const auto &next = p.commands.at(i + 1);
      if (c.bytes && c.bytes <= 196608 && next.op == Op::Publish &&
          next.predecessor == i + 1 && next.args.size() == 2 &&
          p.buffers.at(next.args[0].buffer).kind == Region::OutSignal &&
          p.buffers.at(next.args[0].buffer).index == p.buffers.at(c.args[0].buffer).index) {
        ++v["commands"];
        ++v["fused"];
        ++i;
      }
    } else if (c.op == Op::Wait) ++v["waits"];
    else if (c.op == Op::Copy) ++v["other_copies"];
    else if (c.op == Op::Publish) ++v["publications"];
    else ++v["local_kernels"];
  }
  for (const auto &[name, counters] : counts)
    for (const auto &[field, value] : counters)
      std::cout << name << " " << field << " " << value << "\n";
}
