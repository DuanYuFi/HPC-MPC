// Standalone V100 regression. paired_masks_oracle.py writes the OpenSSL test vectors.
#include "src/protocols/aby3/MaskExchange.cuh"

#include <cstring>
#include <fstream>
#include <iostream>

using namespace gpu_mpc::aby3;

int main(int argc, char **argv) {
  if (argc != 3) throw std::invalid_argument("expected OpenSSL vector file and lane count");
  unsigned lanes = std::stoul(argv[2]);
  std::ifstream reference(argv[1], std::ios::binary);
  const std::array<uint64_t, 2> bases = {(1ULL << 32) - 9, UINT64_MAX - 8192};
  ProtocolGraph graph;
  for (size_t words : {0, 1, 3, 255, 256, 257, 4097}) {
    for (unsigned p = 0; p < 3; ++p) {
      unsigned peer = (p + 1) % 3;
      ++graph.randomBlocks;  // Sparse per-peer counter intervals.
      graph.nodes.push_back({p, {{words}}, PairRandom{peer, graph.randomBlocks}, {}});
      graph.nodes.push_back({peer, {{words}}, PairRandom{p, graph.randomBlocks}, {}});
      graph.randomBlocks += (words + 1) / 2;
    }
  }
  if (graph.randomBlocks >= 8192) throw std::logic_error("reference vector is too small");
  std::array<std::array<std::vector<uint8_t>, 3>, 2> expected;
  for (auto &slot : expected) {
    for (auto &edge : slot) {
      edge.resize(8192 * 16);
      if (!reference.read(reinterpret_cast<char *>(edge.data()), edge.size()))
        throw std::runtime_error("incomplete reference vector");
    }
  }
  size_t checked = 0;
  for (unsigned p = 0; p < 3; ++p) {
    checkCuda(cudaSetDevice(p), "select test GPU");
    auto plan = planMasks(graph, p);
    std::array<PeerMasks, 3> masks;
    MaskAllocation<uint64_t> replayBase;
    replayBase.allocate(1);
    checkCuda(cudaMemcpy(replayBase.get(), &bases[1], sizeof(uint64_t), cudaMemcpyHostToDevice),
              "upload replay counter");
    for (unsigned peer = 0; peer < 3; ++peer) {
      if (peer == p) continue;
      unsigned edge = pairEdge(p, peer);
      PairKey key{0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL + edge};
      masks[peer].initialize(plan.tiles[peer], plan.words[peer], key, true, lanes);
      masks[peer].generate(0, bases[0], nullptr);
      masks[peer].generate(1, 0, nullptr, replayBase.get());
      if (lanes == 1) {
        auto compact = planMasks(graph, p, std::numeric_limits<unsigned>::max());
        const auto &ranges = compact.tiles[peer];
        MaskAllocation<MaskTile> table;
        MaskAllocation<uint64_t> words;
        MaskAllocation<aes::RoundKeys> deviceKey;
        table.allocate(ranges.size());
        words.allocate(compact.words[peer]);
        deviceKey.allocate(1);
        auto expanded = expandPairKeys(key, 1);
        checkCuda(cudaMemcpy(table.get(), ranges.data(), ranges.size() * sizeof(MaskTile),
                             cudaMemcpyHostToDevice), "upload compact ranges");
        checkCuda(cudaMemcpy(deviceKey.get(), expanded.data(), sizeof(aes::RoundKeys),
                             cudaMemcpyHostToDevice), "upload compact PRG key");
        // One block also exercises the grid-stride loop across range boundaries.
        generateMaskRanges<<<1, maskTileBlocks>>>(words.get(), table.get(), ranges.size(),
            compact.words[peer] / 2, replayBase.get(), deviceKey.get());
        std::vector<uint64_t> result(compact.words[peer]);
        checkCuda(cudaMemcpy(result.data(), words.get(), result.size() * sizeof(uint64_t),
                             cudaMemcpyDeviceToHost), "read compact PRG result");
        for (auto range : ranges) {
          if (std::memcmp(result.data() + range.wordOffset,
                          expected[1][edge].data() + 16 * range.firstBlock, 16 * range.blocks))
            throw std::runtime_error("compact GPU mask differs from OpenSSL");
        }
        const auto blocks = compact.words[peer] / 2;
        const auto half = blocks / 2;
        MaskAllocation<ulonglong2> own, sent;
        own.allocate(blocks);
        sent.allocate(blocks - half);
        for (auto first : {size_t(0), half}) {
          const auto length = first ? blocks - half : half;
          generateAndSendMasks<<<1, maskTileBlocks>>>(own.get(), sent.get(), table.get(),
              ranges.size(), first, length, replayBase.get(), deviceKey.get());
          std::vector<uint64_t> delivered(2 * length);
          checkCuda(cudaMemcpy(delivered.data(), sent.get(), 16 * length, cudaMemcpyDeviceToHost),
                    "read transmitted mask stripe");
          if (!std::equal(delivered.begin(), delivered.end(), result.begin() + 2 * first))
            throw std::runtime_error("transmitted stripe differs from OpenSSL");
        }
        std::vector<uint64_t> assembled(2 * blocks);
        checkCuda(cudaMemcpy(assembled.data(), own.get(), 16 * blocks, cudaMemcpyDeviceToHost),
                  "read retained mask stripes");
        if (assembled != result) throw std::runtime_error("retained stripes differ from OpenSSL");
      }
    }
    for (size_t id = 0; id < graph.nodes.size(); ++id) {
      const auto &node = graph.nodes[id];
      if (node.party != p || !node.shape.elements()) continue;
      auto draw = std::get<PairRandom>(node.op);
      std::vector<uint8_t> output(node.shape.bytes());
      for (unsigned slot = 0; slot < 2; ++slot) {
        checkCuda(cudaMemcpy(output.data(), masks[draw.peer].view(slot, plan.wordOffsets[id]),
                             output.size(), cudaMemcpyDeviceToHost), "read test mask");
        const auto &oracle = expected[slot][pairEdge(p, draw.peer)];
        if (std::memcmp(output.data(), oracle.data() + 16 * draw.firstBlock, output.size()))
          throw std::runtime_error("GPU mask differs from OpenSSL");
        checked += node.shape.elements();
      }
    }
  }
  ProtocolGraph invalid;
  invalid.nodes.push_back({0, {{1}}, PairRandom{1, 0}, {}});
  try {
    planMasks(invalid, 0);
    throw std::logic_error("accepted counter beyond reservation");
  } catch (const std::invalid_argument &) {}
  std::cout << checked << " FM64 words matched OpenSSL across three GPUs and two slots, lanes=" << lanes << "\n";
}
