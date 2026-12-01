// Generate raw MPLAN programs. P2 times 32 dependent round trips with P1.
#include "src/protocols/aby3/Plan.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
using namespace gpu_mpc::plan;

int main(int argc, char **argv) {
  if (argc != 3) return 1;
  const U bytes = std::stoull(argv[1]);
  constexpr U trips = 32;
  if (bytes < 8 || bytes % 8) return 1;
  for (U rank = 0; rank < 3; ++rank) {
    PartyPlan p{};
    p.rank = rank;
    auto &g = p.program;
    auto buffer = [&](Region region, U peer, U size) {
      g.buffers.push_back({region, peer, size, {}});
      return Arg{g.buffers.size()-1, 0, {}};
    };
    auto cmd = [&](Op op, U n, std::vector<Arg> args) {
      g.commands.push_back({op, g.commands.size(), 1, 1, n, args});
    };
    auto epoch = buffer(Region::Device, 0, 16);
    auto host = buffer(Region::HostBatch, 0, 16);
    cmd(Op::Copy, 16, {epoch, host});
    for (U peer = 0; peer < 3; ++peer) {
      if (peer == rank) continue;
      const U data = rank < 2 && peer < 2 ? bytes : 0;
      g.edges[peer] = {data, data, data + 8*(trips+1), trips+1,
                       2*(trips+1), peer < rank ? 0 : trips+1, rank < peer ? 0 : trips+1};
    }
    if (rank < 2) {
      const U peer = 1-rank;
      auto inbox = buffer(Region::Incoming, peer, bytes);
      auto remote = buffer(Region::Outgoing, peer, bytes);
      auto ready = buffer(Region::InSignal, peer, 8*(trips+1));
      auto notify = buffer(Region::OutSignal, peer, 8*(trips+1));
      auto payload = inbox;
      // P2 sends the current batch epoch and verifies the echoed word on the host.
      if (rank == 1) {
        payload = buffer(Region::Device, 0, bytes);
        g.buffers.back().initial.resize(bytes, 0);
        auto stamp = epoch;
        stamp.offset = 8;
        cmd(Op::Copy, 8, {payload, stamp});
      }
      for (U i = 1; i <= trips; ++i) {
        ready.offset = notify.offset = 8*i;
        auto receive = [&] {cmd(Op::Wait, 0, {ready, epoch, {UINT64_MAX, 0, {0}}});};
        if (rank == 0) receive();
        cmd(Op::Copy, bytes, {remote, rank == 0 ? inbox : payload});
        cmd(Op::Publish, 0, {notify, epoch});
        if (rank == 1) receive();
      }
      if (rank == 1) {
        p.outputs.push_back({"echo", "int64", 1, {1}});
        auto out = buffer(Region::HostOutput, 0, 8);
        cmd(Op::Copy, 8, {out, inbox});
      }
    }
    std::ofstream file(std::filesystem::path(argv[2]) / ("P"+std::to_string(rank+1)+".mplan"), std::ios::binary);
    if (!file) return 1;
    Writer{file}(p);
  }
}
