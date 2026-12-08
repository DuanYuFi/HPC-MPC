#pragma once
#include "src/protocols/aby3/Phase.h"
#include "src/protocols/aby3/Plan.h"
#include "src/protocols/aby3/VmmMailbox.cuh"
#include <map>
#include <sstream>

namespace gpu_mpc::aby3 {
// JIT each distinct sequence of public instructions once per CUDA session.
// The wire format carries only typed operations and pointer indices. The CUDA
// driver translates the generated PTX without a runtime compiler dependency.
class WordKernels {
  struct Kernel {
    CUmodule module{};
    CUfunction function{};
  };
  std::map<plan::Bytes, Kernel> cache;

  static std::string source(const plan::Bytes &bytes, size_t pointers) {
    size_t n = bytes.size() / sizeof(WordOp);
    if (bytes.empty() || bytes.size() % sizeof(WordOp) || n > maxWordOps ||
        pointers > maxWordOps)
      throw std::runtime_error("invalid local phase dimensions");
    std::ostringstream s;
    s << ".version 6.0\n.target sm_50\n.address_size 64\n.visible .entry "
         "phase(.param .u64 extent";
    for (size_t p = 0; p < pointers; ++p)
      s << ",.param .u64 ptr" << p;
    s << "){\n.reg .u64 v<" << n << ">,i,count,step,offset,address,bit,p<"
      << pointers + 1
      << ">;\n.reg .u32 t,b,d,g; .reg .pred pred;\n"
         "ld.param.u64 count,[extent]; mov.u32 t,%tid.x; mov.u32 b,%ctaid.x; "
         "mov.u32 d,%ntid.x; mov.u32 g,%nctaid.x; mad.lo.u32 t,b,d,t; "
         "cvt.u64.u32 i,t; mul.wide.u32 step,g,d;\n";
    for (size_t p = 0; p < pointers; ++p)
      s << "ld.param.u64 p" << p << ",[ptr" << p << "];\n";
    s << "loop: setp.ge.u64 pred,i,count; @pred bra done; shl.b64 "
         "offset,i,3;\n";
    std::vector<bool> defined(n);
    for (size_t j = 0; j < n; ++j) {
      WordOp w;
      std::memcpy(&w, bytes.data() + j * sizeof(w), sizeof(w));
      auto reg = [&](unsigned k) {
        if (k >= j || !defined[k])
          throw std::runtime_error("invalid local phase register");
        return "v" + std::to_string(k);
      };
      auto dst = "v" + std::to_string(j);
      defined[j] = w.op != Word::Store;
      switch (w.op) {
      case Word::Load:
      case Word::Store:
        if (w.a >= pointers)
          throw std::runtime_error("invalid local phase address");
        s << "add.u64 address,p" << unsigned(w.a) << ",offset; ";
        if (w.op == Word::Load)
          s << "ld.global.u64 " << dst << ",[address];\n";
        else
          s << "st.global.u64 [address]," << reg(w.b) << ";\n";
        break;
      case Word::Literal:
        s << "mov.u64 " << dst << "," << w.literal << ";\n";
        break;
      case Word::Select:
        s << "and.b64 bit," << reg(w.a)
          << ",1; setp.ne.u64 pred,bit,0; selp.u64 " << dst << "," << reg(w.c)
          << "," << reg(w.b) << ",pred;\n";
        break;
      case Word::Left:
      case Word::Right:
      case Word::Arithmetic:
        // Saturate the full FM64 shift amount before narrowing to the PTX u32
        // operand.
        s << "min.u64 bit," << reg(w.b) << ",64; cvt.u32.u64 t,bit; "
          << (w.op == Word::Left    ? "shl.b64"
              : w.op == Word::Right ? "shr.u64"
                                    : "shr.s64")
          << " " << dst << "," << reg(w.a) << ",t;\n";
        break;
      default: {
        const char *op;
        switch (w.op) {
        case Word::Add:
          op = "add.u64";
          break;
        case Word::Sub:
          op = "sub.u64";
          break;
        case Word::Mul:
          op = "mul.lo.u64";
          break;
        case Word::And:
          op = "and.b64";
          break;
        case Word::Xor:
          op = "xor.b64";
          break;
        default:
          throw std::runtime_error("unknown local phase operation");
        }
        s << op << " " << dst << "," << reg(w.a) << "," << reg(w.b) << ";\n";
      }
      }
    }
    s << "add.u64 i,i,step; bra loop; done: ret; }\n";
    return s.str();
  }

public:
  CUfunction get(const plan::Bytes &code, size_t pointers) {
    // Each Load/Store has its own pointer in emission order.
    if (code.empty() || code.size() > maxWordOps * sizeof(WordOp) ||
        code.size() % sizeof(WordOp))
      throw std::runtime_error("invalid local phase bytecode");
    size_t expected = 0;
    for (size_t i = 0; i < code.size(); i += sizeof(WordOp)) {
      auto op = static_cast<Word>(code[i]);
      if (op == Word::Load || op == Word::Store)
        ++expected;
    }
    if (pointers != expected)
      throw std::runtime_error("local phase pointer count mismatch");
    auto [it, inserted] = cache.try_emplace(code);
    if (inserted) {
      auto ptx = source(code, pointers);
      checkDriver(cuModuleLoadData(&it->second.module, ptx.c_str()),
                  "compile local phase");
      checkDriver(
          cuModuleGetFunction(&it->second.function, it->second.module, "phase"),
          "load local phase");
    }
    return it->second.function;
  }
  ~WordKernels() {
    for (auto &p : cache)
      if (p.second.module)
        cuModuleUnload(p.second.module);
  }
};
} // namespace gpu_mpc::aby3
