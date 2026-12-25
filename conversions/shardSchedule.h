#pragma once
#include "includes/dhirOps.h"
#include "includes/mpiExchange.h"
#include "mlir/Transforms/DialectConversion.h"
namespace mlir::dhir {
struct ScheduleStage;
LogicalResult emitShardSchedule(ScheduleOp op, const ScheduleStage &stage,
                                ConversionPatternRewriter &rewriter,
                                IRMapping &mapping,
                                const ClusterValues &cluster, Value rankNode,
                                bool printOwnership);
} // namespace mlir::dhir
