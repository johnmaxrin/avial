#pragma once
#include "includes/dhirOps.h"
#include "includes/mpiExchange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/MapVector.h"
namespace mlir {
class AliasAnalysis;
}
namespace mlir::dhir {
struct ScheduleStage;
class VerifiedSchedule;
struct DependencyGraph;
struct TaskOpInfo;
class ScheduleGuards;
class ScheduleObservations;
struct ScalarDeliveryPlan;
// A task sees the root version through a private copy. The original
// descriptors remain available to serial users and to output exchange.
class TaskInputs {
  struct Copy {
    Value allocation, view;
  };
  llvm::MapVector<Value, Copy> copies;

public:
  LogicalResult prepare(OpBuilder &b, const ClusterValues &cluster,
                        Value rankNode, const IRMapping &mapping,
                        ScheduleObservations &inventory,
                        const ScheduleGuards &guards,
                        ArrayRef<TaskOpInfo *> level,
                        const DenseSet<Value> &supplied = {});
  LogicalResult snapshot(OpBuilder &b, Location loc,
                         const ClusterValues &cluster, Value rankNode,
                         const IRMapping &mapping, Value arg,
                         Value nonempty = {});
  void bind(OpBuilder &b, const TaskOpInfo &task, IRMapping &local) const;
  void invalidate(OpBuilder &b, Location loc, ArrayRef<TaskOpInfo *> level,
                  const ScheduleGuards &guards, AliasAnalysis &aliases);
  void release(OpBuilder &b, Location loc) const;
};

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
                                ScheduleObservations &observations, const VerifiedSchedule &plan, const DependencyGraph &order,
                                ConversionPatternRewriter &rewriter,
                                IRMapping &mapping,
                                const ClusterValues &cluster, Value rankNode,
                                bool printOwnership, ScalarBindings &bindings);
} // namespace mlir::dhir
