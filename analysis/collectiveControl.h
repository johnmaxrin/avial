#pragma once

#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class Operation;
namespace dhir {
class ScheduleOp;

// No rank agreement may be requested until entry itself is uniform. Check
// the complete enclosing path and the candidate's iteration domain and
// descriptors.
bool hasUniformDistributionDomain(Operation *op);

// Only immutable globals with a known initializer supply the same value
// without a reaching version proof.
bool isDefinedConstantGlobal(Value base);

// Check explicit scalar operands and implicit captures for the same logical
// iteration. Only task bodies can receive entry scalars from logical node zero.
// Nested buffer accesses still require their own memory and ownership proof.
enum class PayloadPlacement { Task, EveryNode, RootGPU };
bool hasSupportedScalarSources(
    Operation *op, PayloadPlacement placement = PayloadPlacement::Task);

// Return the destination base of a serial store with uniform control,
// coordinates and payload, or a null value if proof fails. The client
// must establish that the listed fields are current on every rank at each
// load within the loop. These facts never authorize collective control.
Value getReplicatedUpdateTarget(Operation *op, Operation *loop,
                                const DenseSet<Value> &current);

// Direct captures requiring delivery from logical node zero. A snapshot
// belongs to the original load site, never to a later use of the buffer.
struct ScalarDeliveryPlan {
  SmallVector<Value> arguments;
  // A mixed-use load also has local serial readers. A task-only load is
  // executed just on logical node zero and requires only root assembly.
  DenseSet<Operation *> snapshots, rootLoads;
};
FailureOr<ScalarDeliveryPlan> verifyCollectiveControl(ScheduleOp schedule);
} // namespace dhir
} // namespace mlir
