#include "src/protocols/aby3/PlanArena.h"

#include <functional>
#include <map>
#include <queue>
#include <set>

namespace gpu_mpc::aby3 {
namespace {
using plan::U;

U add(U a, U b) {
  if (b > UINT64_MAX - a)
    throw std::overflow_error("private arena exceeds address space");
  return a + b;
}
U aligned(U size) { return add(size, (-size) & 255); }

class FreeBlocks {
  std::map<U, U> byAddress;
  std::set<std::pair<U, U>> bySize; // (size, address) gives deterministic ties.

  void insert(U offset, U size) {
    byAddress.emplace(offset, size);
    bySize.emplace(size, offset);
  }
  void erase(std::map<U, U>::iterator block) {
    bySize.erase({block->second, block->first});
    byAddress.erase(block);
  }

public:
  U allocate(U size, U &end) {
    auto it = bySize.lower_bound({size, 0});
    if (it == bySize.end()) {
      U offset = aligned(end);
      end = add(offset, size);
      return offset;
    }
    auto [capacity, offset] = *it;
    erase(byAddress.find(offset));
    if (capacity > size) insert(offset + size, capacity - size);
    return offset;
  }

  void release(U offset, U size) {
    auto right = byAddress.lower_bound(offset);
    if (right != byAddress.begin()) {
      auto left = std::prev(right);
      if (left->first + left->second == offset) {
        offset = left->first;
        size += left->second;
        erase(left);
      }
    }
    if (right != byAddress.end() && offset + size == right->first) {
      size += right->second;
      erase(right);
    }
    insert(offset, size);
  }
};
} // namespace

plan::Arg PlanArena::temporary(U bytes) {
  U id = sizes.size();
  sizes.push_back(bytes);
  return {temporaryTag | id, 0, {}};
}

plan::Arg PlanArena::reserve(U bytes) {
  U offset = aligned(end);
  end = add(offset, bytes);
  return {0, offset, {}}; // The private arena is buffer zero.
}

void PlanArena::relocate(plan::Program &program, U arena) {
  if (arena != 0) throw std::logic_error("expected private arena at buffer zero");
  std::vector<U> last(sizes.size()), offsets(sizes.size(), UINT64_MAX);
  bool chain = true;
  auto isTemporary = [](const plan::Arg &a) {
    return a.buffer != UINT64_MAX && (a.buffer & temporaryTag);
  };
  for (U i = 0; i < program.commands.size(); ++i) {
    const auto &c = program.commands[i];
    chain &= c.predecessor == i;
    for (const auto &arg : c.args) {
      if (!isTemporary(arg)) continue;
      U id = arg.buffer ^ temporaryTag;
      U size = sizes.at(id);
      if (arg.offset > size || (size && arg.offset == size) ||
          (c.op == plan::Op::Copy && c.bytes > size - arg.offset))
        throw std::logic_error("temporary operand outside allocation");
      last[id] = i;
    }
  }

  // An unordered pair of graph nodes could run concurrently. Give each
  // temporary its own range unless every predecessor is the previous node.
  if (!chain)
    for (U id = 0; id < sizes.size(); ++id)
      offsets[id] = reserve(sizes[id]).offset;

  using Expiry = std::pair<U, U>; // last command, allocation id
  std::priority_queue<Expiry, std::vector<Expiry>, std::greater<Expiry>> live;
  FreeBlocks free;
  for (U i = 0; i < program.commands.size(); ++i) {
    while (!live.empty() && live.top().first < i) {
      U id = live.top().second;
      live.pop();
      free.release(offsets[id], aligned(sizes[id]));
    }
    for (auto &arg : program.commands[i].args) {
      if (!isTemporary(arg)) continue;
      U id = arg.buffer ^ temporaryTag;
      if (offsets[id] == UINT64_MAX) {
        // Zero-length operands still need a valid relocatable address.
        offsets[id] = sizes[id] ? free.allocate(aligned(sizes[id]), end) : 0;
        if (sizes[id]) live.emplace(last[id], id);
      }
      arg.buffer = arena;
      arg.offset = add(offsets[id], arg.offset);
    }
  }
  program.buffers.at(arena).bytes = end;
}

} // namespace gpu_mpc::aby3
