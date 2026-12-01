#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"

#include "src/pphlo_to_hal/native/HalDialect.h.inc"
#define GET_ATTRDEF_CLASSES
#include "src/pphlo_to_hal/native/HalAttrs.h.inc"
#define GET_OP_CLASSES
#include "src/pphlo_to_hal/native/HalOps.h.inc"
