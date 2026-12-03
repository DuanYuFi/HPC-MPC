#pragma once
// MPLAN v2 targets little-endian, 64-bit CUDA hosts. Only the fixed-width
// integers and length-prefixed sequences below are part of the file format.
#include <array>
#include <cstdint>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace gpu_mpc::plan {
using U = uint64_t;
using Bytes = std::vector<uint8_t>;
enum class Region : U {
  Device,
  HostInput,
  HostOutput,
  HostBatch,
  PairKey,
  Incoming,
  Outgoing,
  InSignal,
  OutSignal,
  HostShare
};
enum class Op : U {
  Copy,
  Encode,
  Decode,
  Fill,
  Element,
  Matmul,
  Layout,
  Shift,
  Select,
  Masks,
  Wait,
  Publish,
  Join,
  Widen,
  MaskRanges,
  RotateRows = 18,  // Preserve the opcode of existing arithmetic one-hot plans.
  RsqrtFactors = 19,
  RoundedDiv = 20  // Older workers must reject a plan using the new public kernel.
};
struct Tensor {
  std::string name, type;
  U owner;
  std::vector<U> shape;
  template <class A> void io(A &a) { a(name, type, owner, shape); }
};
struct Buffer {
  Region kind;
  U index, bytes;
  Bytes initial;
  template <class A> void io(A &a) { a(kind, index, bytes, initial); }
};
// buffer == UINT64_MAX denotes an immediate kernel argument.
struct Arg {
  U buffer, offset;
  Bytes value;
  template <class A> void io(A &a) { a(buffer, offset, value); }
};
struct Command {
  Op op;
  U predecessor, grid, threads, bytes; // one-based predecessor, 0 for a root
  std::vector<Arg> args;
  template <class A> void io(A &a) {
    a(op, predecessor, grid, threads, bytes, args);
  }
};
// Both signal placements are laid out before a device is selected.
struct EdgeMemory {
  U dataBytes{}, peerDataBytes{}, withSignalsBytes{}, signalWords{};
  U mappedWords{}, mappedIn{}, mappedOut{};
  template<class A> void io(A &a) {
    a(dataBytes,peerDataBytes,withSignalsBytes,signalWords,mappedWords,mappedIn,mappedOut);
  }
};
struct Program {
  std::array<EdgeMemory,3> edges{};
  std::vector<Buffer> buffers;
  std::vector<Command> commands;
  template <class A> void io(A &a) { a(edges, buffers, commands); }
};
struct PartyPlan {
  U rank{}, blocks{};
  std::string protocol = "aby3", target = "FM64/fxp18";
  std::vector<Tensor> inputs, outputs;
  Program program;
  template<class A> void io(A &a) {
    a(rank, blocks, protocol, target, inputs, outputs, program);
  }
};

struct Writer {
  std::ostream &stream;
  void raw(void *p, size_t n) {
    if (n)
      stream.write(static_cast<const char *>(p), n);
  }
  void operator()(U &n) { raw(&n, 8); }
  void operator()(Bytes &s) {
    U n = s.size();
    (*this)(n);
    raw(s.data(), n);
  }
  void operator()(std::string &s) {
    U n = s.size();
    (*this)(n);
    raw(s.data(), n);
  }
  template <class T> void operator()(std::vector<T> &v) {
    U n = v.size();
    (*this)(n);
    for (auto &x : v)
      (*this)(x);
  }
  template <class T, size_t N> void operator()(std::array<T, N> &v) {
    for (auto &x : v)
      (*this)(x);
  }
  template <class T> void operator()(T &x) {
    if constexpr (std::is_enum_v<T>) {
      U n = static_cast<U>(x);
      (*this)(n);
    } else
      x.io(*this);
  }
  template <class T, class B, class... Ts>
  void operator()(T &x, B &y, Ts &...zs) {
    (*this)(x);
    (*this)(y, zs...);
  }
};

struct Reader {
  std::istream &stream;
  U remaining;
  void raw(void *p, size_t n) {
    if (n > remaining || (n && !stream.read(static_cast<char *>(p), n)))
      throw std::runtime_error("truncated execution plan");
    remaining -= n;
  }
  void operator()(U &n) { raw(&n, 8); }
  U length() {
    U n;
    (*this)(n);
    if (n > remaining)
      throw std::runtime_error("invalid plan length");
    return n;
  }
  void operator()(Bytes &s) {
    s.resize(length());
    raw(s.data(), s.size());
  }
  void operator()(std::string &s) {
    s.resize(length());
    raw(s.data(), s.size());
  }
  template <class T> void operator()(std::vector<T> &v) {
    auto n = length();
    for (U i = 0; i < n; ++i) {
      v.emplace_back();
      (*this)(v.back());
    }
  }
  template <class T, size_t N> void operator()(std::array<T, N> &v) {
    for (auto &x : v)
      (*this)(x);
  }
  template <class T> void operator()(T &x) {
    if constexpr (std::is_enum_v<T>) {
      U n;
      (*this)(n);
      x = static_cast<T>(n);
    } else
      x.io(*this);
  }
  template <class T, class B, class... Ts>
  void operator()(T &x, B &y, Ts &...zs) {
    (*this)(x);
    (*this)(y, zs...);
  }
};
inline PartyPlan readParty(std::istream &in, U size) {
  Reader reader{in, size};
  PartyPlan p;
  reader(p);
  if (reader.remaining || p.rank >= 3 || p.protocol != "aby3" ||
      p.target != "FM64/fxp18" || p.outputs.size() != size_t(p.rank == 1))
    throw std::runtime_error("invalid per-party ABY3 plan");
  for (const auto &t : p.inputs)
    if (t.owner != p.rank) throw std::runtime_error("foreign input in party plan");
  for (const auto &t : p.outputs)
    if (t.owner != p.rank) throw std::runtime_error("foreign output in party plan");
  return p;
}
} // namespace gpu_mpc::plan
