#include <fstream>
#include <iostream>
#include <sstream>
#include "src/pphlo_to_hal/native/PlanInputs.h"

#include "src/protocols/aby3/Lower.h"
#include "src/protocols/aby3/Bindings.h"
#include "src/pphlo_to_hal/native/Dialect.h"
#include "src/pphlo_to_hal/native/Lower.h"

#include "libspu/dialect/pphlo/IR/dialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace mlir;
int main(int argc, char **argv) {
  llvm::cl::opt<std::string> input(llvm::cl::Positional, llvm::cl::init("-"));
  llvm::cl::opt<std::string> output("o", llvm::cl::init("-"));
  llvm::cl::opt<std::string> profile(
      "protocol", llvm::cl::desc("Protocol capabilities JSON"));
  llvm::cl::opt<bool> verifyOnly(
      "verify-hal", llvm::cl::desc("Verify an existing HAL module"));
  llvm::cl::opt<bool> printPPHLO(
      "print-pphlo", llvm::cl::desc("Print verified generic input PPHLO"));
  llvm::cl::opt<bool> dumpAby3(
      "dump-aby3", llvm::cl::desc("Print the ABY3 protocol graph for input HAL"));
  llvm::cl::opt<std::string> bindings(
      "bindings", llvm::cl::desc("Owner bindings for the executable three-party graph"));
  llvm::cl::opt<std::string> party(
      "party", llvm::cl::init("all"),
      llvm::cl::desc("Party view for --dump-aby3 (all, P1, P2, P3)"));
  llvm::cl::opt<bool> emitPlan("emit-plan", llvm::cl::desc("Compile HAL to a CUDA execution plan"));
  llvm::cl::opt<bool> external("external-inputs",
      llvm::cl::desc("Consume arithmetic shares from external input owners"));
  llvm::cl::opt<bool> annotate("annotate-inputs", llvm::cl::desc("Write bindings on entry arguments"));
  llvm::cl::opt<bool> stage("input-stage", llvm::cl::desc("Identify the input dialect"));
  llvm::cl::opt<std::string> supplement("input-bindings");
  llvm::cl::ParseCommandLineOptions(argc, argv,
                                    "GPU-MPC PPHLO to HAL compiler\n");
  try {
    MLIRContext ctx;
    ctx.loadDialect<spu::pphlo::PPHloDialect, func::FuncDialect,
                    scf::SCFDialect, gpu_mpc::hal::HalDialect>();
    auto module = parseSourceFile<ModuleOp>(input.getValue(), &ctx);
    if (!module)
      return 1;
    if (stage) {
      bool hal = (*module)->hasAttr("hal.version") || (*module)->hasAttr("hal.protocol");
      module->walk([&](Operation *op) { hal |= op->getName().getDialectNamespace()=="hal"; });
      llvm::outs() << (hal ? "hal" : "pphlo") << "\n";
      return 0;
    }
    if (!supplement.empty()) {
      auto main = module->lookupSymbol<func::FuncOp>("main");
      if (!main) throw std::runtime_error("missing @main");
      gpu_mpc::mergeInputs(main,supplement);
    }
    if (annotate || (!emitPlan && !verifyOnly && !dumpAby3 && !printPPHLO))
      gpu_mpc::exposeComposites(*module);
    if (annotate) {
      module->print(llvm::outs());
      llvm::outs() << "\n";
      return 0;
    }
    if (emitPlan) {
      auto attr = (*module)->getAttrOfType<StringAttr>("hal.protocol");
      if (!attr || attr.getValue()!="aby3")
        throw std::runtime_error("GPU plan requires hal.protocol = aby3; found "+
                                 (attr ? attr.getValue().str() : std::string("<missing>")));
    }
    auto protocol = gpu_mpc::Protocol::load(profile.getValue()=="aby3" ? "" : profile.getValue());
    if (int(emitPlan) + int(verifyOnly) + int(printPPHLO) + int(dumpAby3) > 1)
      throw std::runtime_error("choose one output mode");
    if (external && !emitPlan && !dumpAby3)
      throw std::runtime_error("external inputs require plan or ABY3 graph");
    if (!bindings.empty() && !dumpAby3) throw std::runtime_error("--bindings requires --dump-aby3");
    if (party.getNumOccurrences() && !dumpAby3)
      throw std::runtime_error("--party requires --dump-aby3");
    if (!emitPlan && !verifyOnly && !printPPHLO && !dumpAby3) {
      PassManager pm(&ctx);
      pm.addPass(gpu_mpc::createLowerPass(protocol));
      if (failed(pm.run(*module)))
        return 1;
    }
    if (!printPPHLO && !dumpAby3 && failed(gpu_mpc::verifyHal(*module, protocol)))
      return 1;
    if (external)
      (*module)->setAttr("gpu_mpc.external_inputs", UnitAttr::get(&ctx));
    std::ostringstream view;
    if (dumpAby3) {
      std::optional<unsigned> index;
      if (party != "all") {
        if (party != "P1" && party != "P2" && party != "P3")
          throw std::runtime_error("--party expects all, P1, P2 or P3");
        index = party.getValue()[1] - '1';
      }
      std::optional<std::vector<unsigned>> owners;
      if (!bindings.empty()) {
        auto main = module->lookupSymbol<func::FuncOp>("main");
        if (!main) throw std::runtime_error("missing @main");
        owners = gpu_mpc::aby3::inputOwners(gpu_mpc::aby3::readBindings(bindings, main));
      }
      gpu_mpc::aby3::dumpGraph(view, gpu_mpc::aby3::lowerAby3(*module, protocol, owners), index);
    }
    if (emitPlan) {
      if (external || (*module)->hasAttr("gpu_mpc.external_inputs"))
        throw std::runtime_error("external-owner plans require a compatible legacy compiler");
      if (output.getValue() == "-") throw std::runtime_error("--emit-plan requires -o DIRECTORY");
      gpu_mpc::writePlan(output.getValue(), *module, protocol);
      return 0;
    }
    std::string error;
    auto stream = openOutputFile(output.getValue(), &error);
    if (!stream)
      throw std::runtime_error(error);
    if (dumpAby3) {
      stream->os() << view.str();
    } else {
      OpPrintingFlags flags;
      if (printPPHLO)
        flags.printGenericOpForm();
      module->print(stream->os(), flags.enableDebugInfo());
      stream->os() << '\n';
    }
    stream->keep();
    return 0;
  } catch (const std::exception &ex) {
    llvm::errs() << "gpu-mpc-opt: " << ex.what() << '\n';
    return 1;
  }
}
