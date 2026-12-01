#include "src/protocols/aby3/Execution.h"

#include <cassert>
#include <limits>

using namespace gpu_mpc::aby3;

int main() {
  ProtocolGraph graph;
  auto append = [&](unsigned from, unsigned to, size_t count) {
    Shape shape{{count}};
    auto source = graph.nodes.size();
    graph.nodes.push_back({from, shape, Literal{{0}}, {}});
    graph.nodes.push_back({to, shape, Transfer{from}, {source}});
    return source + 1;
  };
  auto a = append(0, 1, 1);
  auto empty = append(0, 1, 0);
  auto b = append(0, 1, 262144);
  auto c = append(2, 1, 3);
  auto d = append(1, 0, 2);
  auto direct = planTransfers(graph, Transport::Direct);
  assert(!direct.slots[a-1] && direct.slots[a]->offset == 0);
  assert(direct.slots[empty]->bytes == 0);
  assert(direct.slots[b]->offset == 256 && direct.capacity[0][1] == 4u << 20);
  assert(direct.slots[c]->offset == 0 && direct.slots[d]->offset == 0);
  auto mailbox = planTransfers(graph, Transport::Mailbox);
  assert(mailbox.slots[b]->offset == 0 && mailbox.capacity[0][1] == 2u << 20);
  append(0, 1, std::numeric_limits<size_t>::max() / 8);
  try {
    planTransfers(graph, Transport::Direct);
    return 1;
  } catch (const std::overflow_error &) {}
  RandomBlocks blocks;
  assert(blocks.reserve(5) == 0);
  assert(blocks.reserve(5) == 5);
  try {
    blocks.reserve(std::numeric_limits<uint64_t>::max());
    return 1;
  } catch (const std::overflow_error &) {}
  assert(blocks.reserve(3) == 10);
}
