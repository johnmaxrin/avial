// Makes dhir.tasks and the slices of buffers they take.
#pragma once

#include "includes/outputDelivery.h"
#include "includes/dhirOps.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/PatternMatch.h"

#include <optional>
#include <string>

int64_t nextRepId(mlir::Operation *root);

// A subview of `v` that is [start, start + size) along `dim` and all of the
// other dimensions; an error if `v` is not a memref or has no such slice.
mlir::FailureOr<mlir::Value> makeSliceAlongDim(mlir::RewriterBase &rw,
                                               mlir::Location loc,
                                               mlir::Value v, int64_t dim,
                                               int64_t start, int64_t size);

struct TaskSpec {
  mlir::TargetDeviceSpecAttr device;
  llvm::SmallVector<mlir::Value> reads;
  llvm::SmallVector<mlir::Value> writes;
  llvm::SmallVector<mlir::Value> bases;
  llvm::SmallVector<mlir::Value, 2> rangeOperands;
  llvm::SmallVector<int64_t> outputPartitionDims;
  int64_t outStart = 0;
  int64_t outEnd = 0;
  mlir::IntegerAttr repId;
  llvm::ArrayRef<mlir::dhir::OutputDelivery> delivery;
  std::string name;
  std::optional<bool> partitioned;
};

// Body block contains only dhir.yield; insert the body before its terminator.
mlir::dhir::TaskOp createTaskShell(mlir::RewriterBase &rw, mlir::Location loc,
                                   const TaskSpec &spec);
