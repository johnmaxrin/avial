#pragma once

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/DLTI/Traits.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/PatternMatch.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/IR/IRMapping.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>
#include <string>
#include <vector>

#include "json.hpp"
#include "system_config.h"

/// The module attribute that holds the cluster's devices: an array with one
/// #dlti.target_device_spec per node, in the order of the config's
/// cluster.node_ids. DhirDialect::verifyOperationAttribute checks its shape.
inline constexpr llvm::StringLiteral kTargetDevicesAttrName =
    "dhir.target_devices";

/// Stores the topology's nodes as kTargetDevicesAttrName on the module,
/// replacing any value it had.
void attachDLTISpec(mlir::ModuleOp module, const SystemTopology &topology);
mlir::Attribute getDeviceAttribute(mlir::TargetDeviceSpecAttr deviceSpec,
                                   llvm::StringRef key);
/// The value of `attr` if it is an IntegerAttr that IntegerAttr::getInt can
/// read: of index type, or of a signless integer type of 2 to 64 bits (a
/// 1-bit `1` reads as -1, and getInt asserts on a wider value that does not
/// fit an int64_t). Otherwise std::nullopt. DHIR's integer attributes
/// (gpu_count, repId, ...) are read with this, and verified to pass it.
std::optional<int64_t> getSignlessIntValue(mlir::Attribute attr);
/// True if `deviceSpec` has a positive integer "gpu_count". Looked up by key:
/// a hand-written spec may list its entries in any order.
bool deviceHasGpus(mlir::TargetDeviceSpecAttr deviceSpec);

/// Reads and validates a system config JSON. Errors are emitted at `loc`.
mlir::FailureOr<SystemTopology> parseSystemConfig(llvm::StringRef configFile,
                                                  mlir::Location loc);

/// Checks that `attr` is a valid kTargetDevicesAttrName value: a non-empty
/// array of device specs, each with a unique string "node_id", a string
/// "arch", a positive finite float "cost" and a non-negative integer
/// "gpu_count", plus "gpu_arch" and "gpu_id" arrays of that length if present.
mlir::LogicalResult
verifyTargetDevices(mlir::Attribute attr,
                    llvm::function_ref<mlir::InFlightDiagnostic()> emitError);

/// The devices of the module enclosing (or being) `anchor`. Errors if the
/// module has none: dhir-attach-topology has not run.
mlir::FailureOr<llvm::SmallVector<mlir::TargetDeviceSpecAttr>>
getTargetDevices(mlir::Operation *anchor);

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
/// and the last one just after the last iteration.
mlir::FailureOr<llvm::SmallVector<DeviceChunk>>
computeCostBasedChunks(mlir::Operation *anchor,
                       llvm::ArrayRef<mlir::TargetDeviceSpecAttr> devices,
                       int64_t lb, int64_t ub, int64_t step = 1);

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
  int64_t outStart = 0;
  int64_t outEnd = 0;
  mlir::IntegerAttr repId;
  bool needBroadcast = false;
  std::string name;
  std::optional<bool> partitioned;
};

// Body block contains only dhir.yield; insert the body before its terminator.
mlir::dhir::TaskOp createTaskShell(mlir::RewriterBase &rw, mlir::Location loc,
                                   const TaskSpec &spec);

mlir::FailureOr<mlir::Value>
getTaskOutputRegion(mlir::OpBuilder &b, mlir::Location loc, mlir::Value written,
                    llvm::ArrayRef<int64_t> outRanges);

// Errors if `buf` cannot be sent as one contiguous block of at most INT32_MAX
// elements. What its type does not decide (dynamic strides and sizes) is
// checked when the program runs.
mlir::LogicalResult checkContiguousForMPI(mlir::OpBuilder &b,
                                          mlir::Location loc, mlir::Value buf);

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
