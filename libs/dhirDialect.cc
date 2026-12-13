#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"
#include "includes/utils.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Attributes.h"

#include "dialect/Dialect.cpp.inc"

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"

#define GET_TYPEDEF_CLASSES
#include "dialect/Types.cpp.inc"

#define GET_OP_CLASSES
#include "dialect/Ops.cpp.inc"

#include "dialect/Enums.cpp.inc"

namespace mlir {
namespace dhir {

void DhirDialect::initialize() {

  addTypes<
#define GET_TYPEDEF_LIST
#include "dialect/Types.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "dialect/Ops.cpp.inc"
      >();
}

LogicalResult DhirDialect::verifyOperationAttribute(Operation *op,
                                                    NamedAttribute attr) {
  if (attr.getName() != kTargetDevicesAttrName)
    return success();
  // Reported at the op's location: Operation::emitError would print the whole
  // module.
  if (!isa<ModuleOp>(op))
    return emitError(op->getLoc())
           << "'" << kTargetDevicesAttrName << "' belongs on a builtin.module";
  return verifyTargetDevices(attr.getValue(),
                             [&] { return emitError(op->getLoc()); });
}

} // namespace dhir

} // namespace mlir
