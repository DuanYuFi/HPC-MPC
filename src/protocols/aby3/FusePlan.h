#pragma once
#include "src/protocols/aby3/Local.h"
#include "src/protocols/aby3/Phase.h"
#include "src/protocols/aby3/Plan.h"
#include <algorithm>
#include <map>

namespace gpu_mpc::aby3 {
namespace fusion {
using namespace plan;
template <class T> T value(const Arg &a) {
  T v;
  if (a.buffer != UINT64_MAX || a.value.size() != sizeof(v))
    throw std::logic_error("invalid local phase operand");
  std::memcpy(&v, a.value.data(), sizeof(v));
  return v;
}
inline U count(const Command &c) {
  switch (c.op) {
  case Op::Fill:
    return value<U>(c.args[1]);
  case Op::Shift:
    return value<U>(c.args[2]);
  case Op::Element:
    return value<U>(c.args[3]);
  case Op::Select:
    return value<U>(c.args[4]);
  default:
    return 0;
  }
}
inline bool same(const Arg &x, const Arg &y) {
  return x.buffer == y.buffer && x.offset == y.offset && x.value == y.value;
}
using Uses = std::map<U, size_t>;
inline bool maskedProduct(const std::vector<Command> &cmd, size_t i, size_t end,
                          const Uses &last, Command &out) {
  if (end - i < 6)
    return false;
  const auto *c = &cmd[i];
  const Op product = c[1].op;
  if (product != Op::Matmul && product != Op::Element)
    return false;
  if (c[0].op != Op::Element || c[2].op != product || c[3].op != Op::Element ||
      c[4].op != Op::Element || c[5].op != Op::Element)
    return false;
  const auto kind = value<Binary>(c[0].args[4]);
  if (kind != Binary::Add && kind != Binary::Xor)
    return false;
  const bool boolean = kind == Binary::Xor;
  if (product == Op::Matmul && boolean)
    return false;
  for (size_t k : {1, 2}) {
    if (product == Op::Element &&
        value<Binary>(c[k].args[4]) != (boolean ? Binary::And : Binary::Mul))
      return false;
    if (!same(c[k].args[3], c[5].args[3]))
      return false;
  }
  if (product == Op::Matmul &&
      (!same(c[1].args[4], c[2].args[4]) || !same(c[1].args[5], c[2].args[5])))
    return false;
  if (value<Binary>(c[3].args[4]) != kind ||
      value<Binary>(c[5].args[4]) != kind ||
      value<Binary>(c[4].args[4]) != (boolean ? Binary::Xor : Binary::Sub))
    return false;
  if (!same(c[1].args[2], c[0].args[0]) || !same(c[2].args[2], c[0].args[1]) ||
      !same(c[3].args[1], c[1].args[0]) || !same(c[3].args[2], c[2].args[0]) ||
      !same(c[5].args[1], c[3].args[0]) || !same(c[5].args[2], c[4].args[0]))
    return false;
  // All six leaves must exist before the phase. An incidental match in
  // another protocol must not turn an internal use into a kernel argument.
  for (const Arg *leaf : {&c[1].args[1], &c[2].args[1], &c[0].args[1],
                          &c[0].args[2], &c[4].args[1], &c[4].args[2]})
    for (size_t k = 0; k < 5; ++k)
      if (leaf->buffer == c[k].args[0].buffer)
        return false;
  for (size_t k : {3, 4})
    if (!same(c[k].args[3], c[5].args[3]))
      return false;
  if (product == Op::Element && !same(c[0].args[3], c[5].args[3]))
    return false;
  for (size_t k = 0; k < 5; ++k)
    if (last.at(c[k].args[0].buffer) >= i + 6)
      return false;
  out = c[5];
  out.op = product == Op::Matmul ? Op::MaskedMatmul
           : boolean             ? Op::MaskedAnd
                                 : Op::MaskedMul;
  out.args = {c[5].args[0], c[1].args[1], c[2].args[1], c[0].args[1],
              c[0].args[2], c[4].args[1], c[4].args[2], c[5].args[3]};
  if (product == Op::Matmul) {
    out.args.push_back(c[1].args[4]);
    out.args.push_back(c[1].args[5]);
  }
  return true;
}

inline Command phase(const std::vector<Command> &cmd, size_t i, size_t end,
                     const Uses &last) {
  auto result = cmd[i];
  result.op = Op::WordPhase;
  std::vector<WordOp> code;
  std::vector<Arg> pointers;
  std::map<std::pair<U, U>, uint8_t> registers;
  auto emit = [&](WordOp op) {
    auto r = static_cast<uint8_t>(code.size());
    code.push_back(op);
    return r;
  };
  auto ptr = [&](const Arg &arg) {
    auto p = static_cast<uint8_t>(pointers.size());
    pointers.push_back(arg);
    return p;
  };
  auto read = [&](const Arg &arg) {
    auto key = std::make_pair(arg.buffer, arg.offset);
    auto found = registers.find(key);
    if (found != registers.end())
      return found->second;
    return registers[key] = emit({Word::Load, ptr(arg)});
  };
  for (size_t j = i; j < end; ++j) {
    const auto &c = cmd[j];
    const auto &a = c.args;
    WordOp w{};
    if (c.op == Op::Fill) {
      w = {Word::Literal, 0, 0, 0, 0, value<U>(a[2])};
    } else if (c.op == Op::Select) {
      w = {Word::Select, read(a[1]), read(a[2]), read(a[3])};
    } else if (c.op == Op::Shift) {
      auto s = value<Shift>(a[3]);
      auto bits = emit({Word::Literal, 0, 0, 0, 0, s.bits});
      w = {s.kind == ShiftKind::Arithmetic ? Word::Arithmetic
           : s.kind == ShiftKind::Right    ? Word::Right
                                           : Word::Left,
           read(a[1]), bits};
    } else {
      Word op;
      switch (value<Binary>(a[4])) {
      case Binary::Add:
        op = Word::Add;
        break;
      case Binary::Sub:
        op = Word::Sub;
        break;
      case Binary::Mul:
        op = Word::Mul;
        break;
      case Binary::And:
        op = Word::And;
        break;
      case Binary::Xor:
        op = Word::Xor;
        break;
      case Binary::Left:
        op = Word::Left;
        break;
      case Binary::Right:
        op = Word::Right;
        break;
      default:
        throw std::logic_error("unexpected binary in local phase");
      }
      w = {op, read(a[1]), read(a[2])};
    }
    auto r = emit(w);
    registers[{a[0].buffer, a[0].offset}] = r;
    if (last.at(a[0].buffer) >= end)
      emit({Word::Store, ptr(a[0]), r});
  }
  if (code.size() > maxWordOps)
    throw std::logic_error("local phase too long");
  Bytes bytes(code.size() * sizeof(WordOp));
  std::memcpy(bytes.data(), code.data(), bytes.size());
  auto n = count(cmd[i]);
  Bytes extent(sizeof(n));
  std::memcpy(extent.data(), &n, sizeof(n));
  result.args = {{UINT64_MAX, 0, std::move(extent)},
                 {UINT64_MAX, 0, std::move(bytes)}};
  result.args.insert(result.args.end(), pointers.begin(), pointers.end());
  return result;
}

// Before arena relocation, every local destination is a distinct logical
// temporary. Emit stores only for values consumed after the phase.
inline void apply(Program &p,
                  const std::vector<std::pair<size_t, size_t>> &ranges) {
  Uses last;
  for (size_t i = 0; i < p.commands.size(); ++i)
    for (const Arg &a : p.commands[i].args)
      if (a.buffer != UINT64_MAX)
        last[a.buffer] = i;
  std::vector<Command> result;
  auto append = [&](Command c) {
    c.predecessor = result.size();
    result.push_back(std::move(c));
  };
  size_t i = 0;
  for (auto [start, end] : ranges) {
    while (i < start)
      append(std::move(p.commands[i++]));
    while (i < end) {
      auto &c = p.commands[i];
      Command fused;
      if (maskedProduct(p.commands, i, end, last, fused)) {
        append(std::move(fused));
        i += 6;
        continue;
      }
      if (c.op == Op::Layout && i + 1 < end &&
          p.commands[i + 1].op == Op::Layout) {
        const auto &a = c.args, &b = p.commands[i + 1].args;
        if (same(a[2], b[2]) && same(a[3], b[3]) && !same(a[0], b[1])) {
          fused = c;
          fused.op = Op::LayoutPair;
          fused.args = {a[0], b[0], a[1], b[1], a[2], a[3]};
          append(std::move(fused));
          i += 2;
          continue;
        }
      }
      U n = count(c);
      size_t j = i + 1;
      while (n && j < end && j - i < 16 && count(p.commands[j]) == n)
        ++j;
      if (j > i + 1)
        append(phase(p.commands, i, j, last));
      else
        append(std::move(c));
      i = j;
    }
  }
  while (i < p.commands.size())
    append(std::move(p.commands[i++]));
  p.commands = std::move(result);
}
} // namespace fusion
} // namespace gpu_mpc::aby3
