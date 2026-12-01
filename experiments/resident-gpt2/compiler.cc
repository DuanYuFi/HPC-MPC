#include "src/pphlo_to_hal/native/Dialect.h"
#include "src/pphlo_to_hal/native/PlanInputs.h"
#include "mlir/Parser/Parser.h"
int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) return 2;
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::func::FuncDialect, gpu_mpc::hal::HalDialect>();
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &ctx);
  if (!module) return 1;
  (*module)->setAttr("gpu_mpc.external_inputs", mlir::UnitAttr::get(&ctx));
  gpu_mpc::writePlan(argv[2], *module, gpu_mpc::Protocol::load(argc == 4 ? argv[3] : ""));
}
