"""Instrument a separate source checkout to build per-HAL ablations and P2 labels."""
import argparse
import difflib
from pathlib import Path


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return text.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    root = parser.parse_args().checkout.resolve()
    if root == Path(__file__).resolve().parents[4]:
        parser.error("supply an independent experimental source checkout")
    fusion = root / "src/protocols/aby3/FusePlan.h"
    compiler = fusion.with_name("CompilePlan.cc")
    patch = root / "experiments/resident-gpt2/single-forward/memory/first-use.patch"

    f = replace(fusion.read_text(), "size_t>> &ranges) {",
                "size_t>> &ranges, std::map<size_t,size_t> &removed) {")
    f = replace(f, "  }\n  while (i < p.commands.size())",
                "    removed[end] = end-result.size();\n  }\n  while (i < p.commands.size())")
    s = replace(compiler.read_text(), "      const auto &k = step.kernel;",
                '''      const auto &k = step.kernel;
      if (const char *only = std::getenv("MPC_ONLY"))
        if ((" "+std::string(only)+" ").find(" "+k+" ")==std::string::npos) continue;''')
    s = replace(s, "    fusion::apply(program, ranges);", '''    std::map<size_t,size_t> removed{{0,0}};
    fusion::apply(program, ranges, removed);
    if (const char *path=std::getenv("MPC_EAGER_BOUNDS"); path && rank==1) {
      std::ofstream out(path);
      out.exceptions(std::ios::failbit | std::ios::badbit);
      out << "1 prg\\n3 inputs\\n";
      std::string previous;
      auto remap=[&](size_t pos){ return pos-std::prev(removed.upper_bound(pos))->second; };
      for (const auto &step:graph.steps) {
        auto begin=commandAt[step.begin], end=commandAt[step.end];
        if (begin!=end && previous!=step.kernel) {
          out << remap(begin) << " " << step.kernel << "\\n";
          previous=step.kernel;
        }
      }
      out << remap(commandAt.at(graph.steps.back().end)) << " end\\n";
    }''')
    s = '#include <cstdlib>\n#include <iterator>\n' + s
    first = replace(s, '#include "src/protocols/aby3/PlanArena.h"',
                    '#include "experiments/resident-gpt2/single-forward/memory/FirstUse.h"\n'
                    '#include "src/protocols/aby3/PlanArena.h"')
    first = replace(first, '    arena.relocate', '    deferWeightCopies(program, inputs);\n    arena.relocate')
    patch.write_text("".join(difflib.unified_diff(s.splitlines(True), first.splitlines(True),
                                                  "CompilePlan.cc", "FirstUsePlan.cc")))
    fusion.write_text(f)
    compiler.write_text(s)


if __name__ == "__main__":
    main()
