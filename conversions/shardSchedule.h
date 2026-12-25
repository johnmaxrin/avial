#pragma once
#include "includes/dhirOps.h"
#include "includes/mpiExchange.h"
#include "mlir/Transforms/DialectConversion.h"
namespace mlir::dhir {
LogicalResult emitShardSchedule(ScheduleOp op, Block &body,
                                ConversionPatternRewriter &rewriter,
                                IRMapping &mapping,
                                const ClusterValues &cluster, Value rankNode,
                                bool printOwnership);
}
