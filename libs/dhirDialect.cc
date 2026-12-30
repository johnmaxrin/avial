#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"
#include "includes/clusterConfig.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/TypeSwitch.h"

#include "dialect/Dialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "dialect/Types.cpp.inc"

namespace mlir {
namespace dhir {

void DhirDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "dialect/Types.cpp.inc"
      >();

  // The ops are defined in dhirOps.cc.
  addOperations<
#define GET_OP_LIST
#include "dialect/Ops.cpp.inc"
      >();
}

LogicalResult DhirDialect::verifyOperationAttribute(Operation *op,
                                                    NamedAttribute attr) {
  StringRef key = attr.getName().getValue();
  if (key == "dhir.observe_exit") {
    if (!isa<ConvergeOp>(op) ||
        !isa<UnitAttr, DenseBoolArrayAttr>(attr.getValue()))
      return op->emitOpError("dhir.observe_exit requires a unit or boolean "
                             "array on dhir.converge");
    return success();
  }
  if (key == "dhir.partition_axes" || key == "dhir.cpu_shard" ||
      key == "dhir.node_zero" || key == "dhir.infer_delivery") {
    if (!isa<ReplicateOp>(op) || !isa<UnitAttr>(attr.getValue()))
      return op->emitOpError()
             << key << " must be a unit attribute on dhir.replicate";
    unsigned choices = op->hasAttr("dhir.partition_axes") +
                       op->hasAttr("dhir.cpu_shard") +
                       op->hasAttr("dhir.node_zero");
    if (choices > 1)
      return op->emitOpError("conflicting partition recipes");
    return success();
  }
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
