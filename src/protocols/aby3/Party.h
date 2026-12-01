#pragma once

#include <functional>
#include <memory>
#include <unordered_map>

#include "src/protocols/aby3/Execution.h"

namespace gpu_mpc::aby3 {
// Each worker receives two connected peer sockets. Each edge gets a fresh
// key at session startup on the deployment's private control network.
class Party {
 public:
  Party(unsigned rank, std::array<int, 3> sockets, bool logMessages = true);
  unsigned rank;
  void write(unsigned peer, const void *data, size_t bytes) const;
  void read(unsigned peer, void *data, size_t bytes) const;
  const PairKey &key(unsigned peer) const;
  void barrier() const;
  void record(NodeId id, unsigned from, unsigned to, size_t bytes) const;

 private:
  std::array<int, 3> sockets_;
  bool logMessages_;
  std::array<PairKey, 2> keys_;
};

using LoadInput = std::function<Words(size_t, size_t)>;
std::vector<Words> runCpuParty(Party &, const ProtocolGraph &, LoadInput);
enum class PrgMode { Node, Batch, Pipeline };
class GpuPartySession {
 public:
  virtual ~GpuPartySession() = default;
  virtual std::vector<Words> run(LoadInput load, uint64_t base, size_t batch,
                                 std::optional<uint64_t> nextBase) = 0;
  virtual void close() = 0;
};
std::unique_ptr<GpuPartySession> openGpuParty(Party &, const ProtocolGraph &,
                                             const TransferPlan &, Transport, PrgMode, unsigned lanes);

// Both backends follow the same global message order. Only the endpoints take
// part in a send/receive, and only the owning process evaluates a local node.
template<class Device>
std::vector<Words> executeParty(Party &party, const ProtocolGraph &graph,
                                LoadInput load, Device &device) {
  using Value = typename Device::Value;
  std::unordered_map<NodeId, Value> local;
  for (NodeId id = 0; id < graph.nodes.size(); ++id) {
    const auto &n = graph.nodes[id];
    if (auto transfer = std::get_if<Transfer>(&n.op)) {
      if (transfer->from == party.rank) {
        device.send(id, n.party, local.at(n.deps.at(0)), n.shape);
        party.record(id, party.rank, n.party, n.shape.bytes());
      } else if (n.party == party.rank) {
        local.emplace(id, device.receive(id, transfer->from, n.shape));
      }
    } else if (n.party == party.rank) {
      if (auto input = std::get_if<PrivateInput>(&n.op)) {
        local.emplace(id, device.upload(load(input->argument, n.shape.elements()), n.shape));
      } else {
        std::array<const Value *, 3> args{};
        for (size_t i = 0; i < n.deps.size(); ++i) args.at(i) = &local.at(n.deps[i]);
        size_t inner = 0;
        if (auto op = std::get_if<Binary>(&n.op); op && *op == Binary::Matmul)
          inner = graph.nodes[n.deps[0]].shape.dims.back();
        local.emplace(id, device.compute(id, n, args, inner));
      }
    }
  }
  std::vector<Words> result;
  if (party.rank == 1)
    for (auto id : graph.privateOutputs) result.push_back(device.download(local.at(id)));
  return result;
}
}  // namespace gpu_mpc::aby3
