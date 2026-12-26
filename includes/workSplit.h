// Splits a loop's iterations over the cluster's devices by their costs.
#pragma once

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/Operation.h"

/// A device's share of a loop.
struct DeviceChunk {
  /// The rows [start, end) that its iterations span. If the loop's step is not
  /// 1, they include rows between the iterations, which the loop skips.
  int64_t start;
  int64_t end;
  mlir::TargetDeviceSpecAttr device;
  int deviceIndex;
};

/// Splits the iterations lb, lb + step, ... below ub over the devices, by their
/// costs. Each chunk starts at an iteration; it ends where the next one starts,
/// and the last one just after the last iteration. The chunks may depend on
/// nothing else: see ReplicatedLoop in analysis/arrayPartitionAnalysis.h.
mlir::FailureOr<llvm::SmallVector<DeviceChunk>>
computeCostBasedChunks(mlir::Operation *anchor,
                       llvm::ArrayRef<mlir::TargetDeviceSpecAttr> devices,
                       int64_t lb, int64_t ub, int64_t step = 1);

/// Decode the verified representation, including the legacy axis marker.
enum class PartitionRecipe { Rows, Axes, NodeZero };
PartitionRecipe getPartitionRecipe(mlir::Operation *replicate);

/// Direct rows round each cumulative iteration count to nearest. Axis
/// partitions use floor. The choice affects actual runtime owner boundaries.
enum class PartitionRounding { Nearest, Floor };
PartitionRounding getPartitionRounding(mlir::Operation *replicate);

/// Emit one more signed index endpoint than devices. Adjacent endpoints
/// delimit a device's share, including zero-work devices. Cuts before the
/// final endpoint are step-aligned. That endpoint is one past the last
/// iteration, or lb throughout for an empty loop.
mlir::FailureOr<llvm::SmallVector<mlir::Value>>
emitPartitionCuts(mlir::OpBuilder &builder, mlir::Operation *anchor,
                  llvm::ArrayRef<mlir::TargetDeviceSpecAttr> devices,
                  mlir::Value lb, mlir::Value ub, int64_t step,
                  PartitionRounding rounding);
