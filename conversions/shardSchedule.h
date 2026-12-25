#pragma once
#include "includes/dhirOps.h"
#include "includes/mpiExchange.h"
#include "mlir/Transforms/DialectConversion.h"
namespace mlir::dhir {
struct ScheduleStage;
class ScheduleObservations;
LogicalResult emitShardSchedule(ScheduleOp op, const ScheduleStage &stage,
                                ScheduleObservations &observations,
                                ConversionPatternRewriter &rewriter,
                                IRMapping &mapping,
                                const ClusterValues &cluster, Value rankNode,
                                bool printOwnership);
} // namespace mlir::dhir
