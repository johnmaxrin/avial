// The cluster the program will run on: the system config JSON, and the devices
// it becomes on the module.
#pragma once

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"

#include "includes/system_config.h"

#include <optional>

/// The module attribute that holds the cluster's devices: an array with one
/// #dlti.target_device_spec per node, in the order of the config's
/// cluster.node_ids, but one per GPU of a node that has several, whose
/// "node_id" is then <node>:gpu<i>. One MPI rank runs each; the passes and the
/// runtime library call each of them a node.
/// DhirDialect::verifyOperationAttribute checks the array's shape.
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
