#include "src/pphlo_to_hal/native/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "src/pphlo_to_hal/native/HalDialect.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "src/pphlo_to_hal/native/HalAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "src/pphlo_to_hal/native/HalOps.cpp.inc"

void gpu_mpc::hal::HalDialect::initialize() {
  addAttributes<ArithmeticAttr, BinaryAttr>();
  addOperations<
#define GET_OP_LIST
#include "src/pphlo_to_hal/native/HalOps.cpp.inc"
      >();
}
