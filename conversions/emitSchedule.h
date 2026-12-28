#pragma once
#include "includes/dhirOps.h"
#include "includes/mpiExchange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/MapVector.h"
namespace mlir::dhir {
class VerifiedSchedule;
class GpuMemory;
struct DependencyGraph;
struct TaskOpInfo;
class ScheduleObservations;
struct ScalarDeliveryPlan;
Value agreeOnPredicate(ConversionPatternRewriter &rewriter, Location loc,
                       Value valid, Value world);
// Pack the current logical input on node zero and distribute those cells.
LogicalResult broadcastInput(OpBuilder &b, Location loc,
                             const ClusterValues &cluster, Value rankNode,
                             Value source, Value copy, GpuMemory &gpu);
// A task sees the root version through a private copy. The original
// descriptors remain available to serial users and to output exchange.
class TaskInputs {
  struct Copy {
    Value allocation, view;
  };
  llvm::MapVector<Value, Copy> copies;
  GpuMemory &gpu;

public:
  explicit TaskInputs(GpuMemory &gpu) : gpu(gpu) {}
  bool empty() const { return copies.empty(); }
  LogicalResult snapshot(OpBuilder &b, Location loc,
                         const ClusterValues &cluster, Value rankNode,
                         const IRMapping &mapping, Value arg,
                         Value nonempty = {});
  Value lookup(Value field) const;
  void release(OpBuilder &b, Location loc, Value field);
  void release(OpBuilder &b, Location loc) const;
};

struct ScalarBindings {
  const ScalarDeliveryPlan &plan;
  const ClusterValues &cluster;
  Value rankNode;
  GpuMemory &gpu;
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
LogicalResult emitSchedule(Block &body, ScheduleObservations &observations,
                           const VerifiedSchedule &plan,
                           const DependencyGraph &order,
                           ConversionPatternRewriter &rewriter,
                           IRMapping &mapping, const ClusterValues &cluster,
                           Value rankNode, bool printOwnership,
                           ScalarBindings &bindings);
} // namespace mlir::dhir
