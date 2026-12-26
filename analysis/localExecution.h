#pragma once

#include "analysis/accessProof.h"
#include "analysis/reduction.h"
#include "analysis/shardPartition.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::dhir {
class TaskOp;
class ReplicateOp;

// Rebuild the selected per-axis recipe on the current loop body. Each
// non-projected output requires the same integer recurrence proof as the
// candidate search. Without a verified change of origin, keep global IVs.
struct AxisPayloadPlan {
  SmallVector<ArrayPartitioningInfo, 2> inputs, outputs;
  SmallVector<std::optional<IntegerReductionKind>, 2> reductions;
  std::optional<SmallVector<ShardIndexUse>> translations;
  int64_t stencilAxis = -1, left = 0, right = 0;
  bool hasReduction = false;
};
FailureOr<AxisPayloadPlan> planAxisPayload(ReplicateOp op, Value iv,
                                           bool hasDeviceOwner);

// One independently executable band, in iteration order. Work includes all
// loops nested inside the first parallel dimension, including ordered folds.
struct LocalBand {
  int64_t work;
  SmallVector<int64_t, 4> parallelTrips;
  bool device;
  bool reduction = false;
};

struct LocalExecution {
  enum Kind { Serial, Workshare, Device } kind;
  unsigned dimensions;
};

// Cost the actual owned tile. An already parallel reduction must retain its
// combiner even when no new worksharing is requested.
LocalExecution chooseLocalExecution(const LocalBand &band, int64_t minimumWork,
                                    bool enabled);

// Rebuild the band from a structured payload or an existing parallel loop.
LocalExecution planLocalExecution(Operation *payload, TaskOp task,
                                  int64_t minimumWork, bool enabled);

struct PrivateUpdatePlan {
  scf::ForOp loop;
  SmallVector<IntegerReductionTarget> reductions;
  int64_t tiles;
  int64_t scratchLimit;
};

// Select non-overlapping local updates only after all task operands, storage
// and enclosing guard facts are available. A refusal keeps the serial update.
SmallVector<PrivateUpdatePlan, 2> planPrivateUpdates(TaskOp task,
                                                     int64_t minimumWork);

// For post-outlining passes a host marker must never override device ancestry.
bool canRetileOnHost(scf::ParallelOp loop);
} // namespace mlir::dhir
