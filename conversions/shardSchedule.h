#pragma once
#include "includes/dhirOps.h"
#include "includes/mpiExchange.h"
#include "mlir/Transforms/DialectConversion.h"
namespace mlir::dhir {
struct ScheduleStage;
class ScheduleObservations;
struct ScalarDeliveryPlan;
struct ScalarBindings {
  const ScalarDeliveryPlan &plan;
  const ClusterValues &cluster;
  Value rankNode;
  SmallVector<std::pair<Value, Value>> values;
  LogicalResult publishArguments(OpBuilder &builder, Location loc,
                                 IRMapping &mapping);
  LogicalResult cloneSerial(OpBuilder &builder, Operation &op,
                            IRMapping &mapping);
};
// Apply task-only scalar bindings and explicit block arguments after any
// GPU buffer staging. The surrounding serial mapping remains unchanged.
void cloneTaskBody(OpBuilder &builder, TaskOp task, IRMapping &local,
                   ScalarBindings &bindings);
LogicalResult emitShardSchedule(ScheduleOp op, const ScheduleStage &stage,
                                ScheduleObservations &observations,
                                ConversionPatternRewriter &rewriter,
                                IRMapping &mapping,
                                const ClusterValues &cluster, Value rankNode,
                                bool printOwnership, ScalarBindings &bindings);
} // namespace mlir::dhir
