#include "src/protocols/aby3/Graph.h"

#include <limits>
#include <stdexcept>

using namespace gpu_mpc::aby3;

int main() {
  auto end = std::numeric_limits<uint64_t>::max();
  ProtocolGraph graph;
  graph.randomBlocks = end;
  graph.nodes = {{0, {{1}}, PairRandom{2, 0}, {}},
                 {2, {{1}}, PairRandom{0, 0}, {}},
                 {0, {{0}}, PairRandom{1, end}, {}},
                 {0, {{257}}, PairRandom{2, end - 129}, {}},
                 {0, {{3}}, PairRandom{1, 10}, {}}};
  auto plan = planMasks(graph, 0);
  if (plan.words != std::array<size_t, 3>{0, 4, 260} ||
      plan.wordOffsets[3] != 2 || plan.wordOffsets[4] != 0 ||
      !plan.tiles[0].empty() || plan.tiles[1].size() != 1 || plan.tiles[2].size() != 3)
    return 1;
  const auto &head = plan.tiles[2][1];
  const auto &tail = plan.tiles[2][2];
  if (head.firstBlock != end - 129 || head.blocks != 128 || head.wordOffset != 2 ||
      tail.firstBlock != end - 1 || tail.blocks != 1 || tail.wordOffset != 258)
    return 1;
  if (planMasks(graph, 2).words[0] != 2 || planMasks(graph, 1).words[0] != 0)
    return 1;
  for (auto bad : {PairRandom{0, 0}, PairRandom{3, 0}, PairRandom{1, end}}) {
    graph.nodes[0].op = bad;
    try {
      planMasks(graph, 0);
      return 1;
    } catch (const std::invalid_argument &) {}
  }
}
