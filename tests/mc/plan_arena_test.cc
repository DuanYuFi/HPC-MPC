#include "src/protocols/aby3/PlanArena.h"

#include <cassert>

using namespace gpu_mpc;
using namespace gpu_mpc::plan;

namespace {
Program program() {
  Program p{};
  p.buffers.push_back({Region::Device, 0, 0, {}});
  return p;
}
void emit(Program &p, Op op, std::vector<Arg> args, U bytes = 0) {
  p.commands.push_back({op, p.commands.size(), 1, 1, bytes, std::move(args)});
}
void lifetimes() {
  auto p = program();
  aby3::PlanArena arena;
  auto batch = arena.reserve(16);
  auto a = arena.temporary(512), b = arena.temporary(256);
  auto c = arena.temporary(256), d = arena.temporary(768);
  auto view = a;
  view.offset = 256;
  Arg peer{1, 0, {}};
  p.buffers.push_back({Region::Outgoing, 1, 256, {}});
  emit(p, Op::Fill, {a});
  emit(p, Op::Layout, {b, a});
  emit(p, Op::Copy, {peer, view}, 256); // a survives its local consumer.
  emit(p, Op::Shift, {c, b});
  emit(p, Op::Copy, {peer, c}, 256);
  emit(p, Op::Fill, {d}); // All three preceding allocations have coalesced.
  emit(p, Op::Publish, {peer, batch});
  arena.relocate(p, 0);
  assert(p.buffers[0].bytes == 1024);
  auto &cmd = p.commands;
  assert(cmd[0].args[0].offset == 256);
  assert(cmd[1].args[0].offset == 768);
  assert(cmd[2].args[0].buffer == 1 && cmd[2].args[1].offset == 512);
  assert(cmd[3].args[0].offset == 256 && cmd[3].args[1].offset == 768);
  assert(cmd[5].args[0].offset == 256 && cmd[6].args[1].offset == 0);
}
// Separate holes of 512 and 256 bytes with a value that stays live.
void bestFit() {
  auto p = program();
  aby3::PlanArena arena;
  auto large = arena.temporary(512), middle = arena.temporary(256);
  auto small = arena.temporary(256), next = arena.temporary(256);
  emit(p, Op::Fill, {large});
  emit(p, Op::Fill, {middle});
  emit(p, Op::Fill, {small});
  emit(p, Op::Element, {middle, large, small});
  emit(p, Op::Fill, {next});
  emit(p, Op::Shift, {middle, next});
  arena.relocate(p, 0);
  assert(p.commands[4].args[0].offset == p.commands[2].args[0].offset);
  assert(p.commands[4].args[0].offset != p.commands[0].args[0].offset);
}

void branch() {
  auto p = program();
  aby3::PlanArena arena;
  for (int i = 0; i < 2; ++i) {
    emit(p, Op::Fill, {arena.temporary(8)});
    p.commands.back().predecessor = 0;
  }
  arena.relocate(p, 0);
  assert(p.commands[0].args[0].offset != p.commands[1].args[0].offset);
}
void boundary() {
  auto p = program();
  aby3::PlanArena arena;
  auto empty = arena.temporary(0);
  emit(p, Op::Join, {arena.temporary(16), empty, empty});
  arena.relocate(p, 0);
  assert(p.commands[0].args[1].buffer == 0 && p.buffers[0].bytes == 256);
  auto invalid = program();
  aby3::PlanArena small;
  auto view = small.temporary(16);
  view.offset = 8;
  emit(invalid, Op::Copy, {view, view}, 16);
  try {
    small.relocate(invalid, 0);
    assert(false);
  } catch (const std::logic_error &) {}
  auto overflow = program();
  aby3::PlanArena huge;
  emit(overflow, Op::Fill, {huge.temporary(UINT64_MAX)});
  try {
    huge.relocate(overflow, 0);
    assert(false);
  } catch (const std::overflow_error &) {}
}
}
int main() {
  lifetimes();
  bestFit();
  branch();
  boundary();
}
