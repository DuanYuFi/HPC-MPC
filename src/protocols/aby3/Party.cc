#include "src/protocols/aby3/Party.h"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sys/socket.h>

namespace gpu_mpc::aby3 {
namespace {
void failure(const char *operation, unsigned peer) {
  throw std::runtime_error(std::string(operation) + " P" + std::to_string(peer + 1) +
                           ": " + std::strerror(errno));
}
}  // namespace

Party::Party(unsigned p, std::array<int, 3> sockets, bool logMessages)
    : rank(p), sockets_(sockets), logMessages_(logMessages) {
  for (unsigned a = 0; a < 3; ++a) {
    for (unsigned b = a + 1; b < 3; ++b) {
      if (rank != a && rank != b) continue;
      unsigned peer = rank == a ? b : a;
      auto &k = keys_.at((peer + 3 - rank) % 3 - 1);
      if (rank == a) {
        std::ifstream random("/dev/urandom", std::ios::binary);
        if (!random.read(reinterpret_cast<char *>(k.data()), sizeof(k)))
          throw std::runtime_error("cannot generate pair key");
        write(peer, k.data(), sizeof(k));
      } else {
        read(peer, k.data(), sizeof(k));
      }
    }
  }
}

const PairKey &Party::key(unsigned peer) const {
  return keys_.at((peer + 3 - rank) % 3 - 1);
}

void Party::write(unsigned peer, const void *data, size_t bytes) const {
  auto *p = static_cast<const char *>(data);
  while (bytes) {
    auto n = ::send(sockets_.at(peer), p, bytes, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) failure("send to", peer);
    bytes -= n;
    p += n;
  }
}
void Party::read(unsigned peer, void *data, size_t bytes) const {
  auto *p = static_cast<char *>(data);
  while (bytes) {
    auto n = ::recv(sockets_.at(peer), p, bytes, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) failure("receive from", peer);
    if (!n) throw std::runtime_error("peer disconnected: P" + std::to_string(peer + 1));
    bytes -= n;
    p += n;
  }
}
void Party::barrier() const {
  const uint8_t ready = 1;
  for (unsigned p = 0; p < 3; ++p)
    if (p != rank) write(p, &ready, sizeof(ready));
  for (unsigned p = 0; p < 3; ++p) {
    if (p == rank) continue;
    uint8_t token;
    read(p, &token, sizeof(token));
    if (token != ready) throw std::runtime_error("invalid batch barrier");
  }
}

void Party::record(NodeId id, unsigned from, unsigned to, size_t bytes) const {
  if (!logMessages_) return;
  std::cout << "msg=" << id << " P" << from + 1 << "->P" << to + 1 << " bytes=" << bytes << "\n";
}
}  // namespace gpu_mpc::aby3
