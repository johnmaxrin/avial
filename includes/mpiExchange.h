// Emits the code that exchanges the regions tasks wrote between the nodes, and
// what the MPI lowering of a schedule needs for that: calls to the runtime
// library, constant tables and pointers.
#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

/// Check the logical interval before any transfer or shard access. Empty
/// intervals still require nonnegative endpoints, but consume no storage.
void checkTransferEndpoints(mlir::OpBuilder &b, mlir::Location loc,
                            mlir::Value buffer, int64_t axis, mlir::Value first,
                            mlir::Value last);

/// Project a checked interval onto one axis, taking the full cross-section.
/// Empty intervals use a zero offset for the zero-count handshake.
mlir::Value axisSlab(mlir::OpBuilder &b, mlir::Location loc, mlir::Value buffer,
                     int64_t axis, mlir::OpFoldResult start,
                     mlir::OpFoldResult size);

/// The region of its output `written` that a task wrote: `written` itself if it
/// is a subview, which linalg-to-dhir and dhir-lower-replicate make per task,
/// or has rank 0, otherwise its rows [outRanges[0], outRanges[1]). An error if
/// it has no such rows.
mlir::FailureOr<mlir::Value>
getTaskOutputRegion(mlir::OpBuilder &b, mlir::Location loc, mlir::Value written,
                    llvm::ArrayRef<int64_t> outRanges);

/// The declaration of the runtime library's function `name`, made once per
/// module. An error if another symbol has that name.
mlir::FailureOr<mlir::func::FuncOp>
getOrDeclareRuntimeFunction(mlir::ModuleOp module, mlir::OpBuilder &b,
                            mlir::Location loc, llvm::StringRef name,
                            mlir::FunctionType type);

/// The constant global `name` holding `value`, which another schedule of the
/// module may have made already. An error if another symbol has that name:
/// DHIR's names start with __dhir_, so a user's symbol does not take its place.
/// `what` says in the error what the global is for.
mlir::FailureOr<mlir::LLVM::GlobalOp>
getOrCreateConstantGlobal(mlir::ModuleOp module, mlir::OpBuilder &b,
                          mlir::Location loc, llvm::StringRef name,
                          mlir::Type type, mlir::Attribute value,
                          llvm::StringRef what);

/// The bytes from one element of a buffer to the next, by the data layout
/// around `anchor`; an error if elements of that type cannot be sent.
mlir::FailureOr<int64_t> getElementBytes(mlir::Operation *anchor,
                                         mlir::Location loc,
                                         mlir::Type elementType);

/// An !llvm.ptr to the first element of the memref `buffer`, whose elements
/// take `elementBytes` bytes.
mlir::Value getFirstElementPtr(mlir::OpBuilder &b, mlir::Location loc,
                               mlir::Value buffer, int64_t elementBytes);

/// What a generated function knows of the cluster it runs on.
struct ClusterValues {
  mlir::ModuleOp module;
  mlir::Value comm;          // !mpi.comm of all ranks
  mlir::Value rank;          // This rank, an i32
  mlir::Value nodeToRank;    // memref<numNodes x i32>: the rank of each node
  mlir::Value nodeToRankPtr; // The same as an !llvm.ptr
  int numNodes;
};

/// A region of one of its outputs that a task wrote.
struct TaskOutputRegion {
  mlir::Value buffer;
  int node;        // Runs the task
  bool toAllNodes; // Every node needs the region, not only node 0
};

/// Emits the communication after a level of tasks: gives node 0, or every
/// node, the regions the level's tasks wrote. Adjacent regions of one buffer
/// move together, in one collective call (libs/regionExchange.cc). Every rank
/// runs the same calls in the same order.
mlir::LogicalResult
emitRegionExchange(mlir::OpBuilder &b, mlir::Location loc,
                   const ClusterValues &cluster,
                   llvm::ArrayRef<TaskOutputRegion> regions);

mlir::LogicalResult emitShardAllgather(mlir::OpBuilder &b, mlir::Location loc,
                                       const ClusterValues &cluster,
                                       mlir::Value buffer,
                                       mlir::ValueRange starts,
                                       mlir::ValueRange sizes);
