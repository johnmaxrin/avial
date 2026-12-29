#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

namespace mlir::scf {
class ForOp;
}

namespace mlir::dhir {

// Shape support for the CPU shard builder, independent of layout and aliasing.
bool supportsPartitionTransfer(MemRefType type);

// Prove every nonempty transferred interval fits the logical descriptor.
// Empty dynamic domains must use [0,0) or clamp to the descriptor separately.
bool coversPartitionInterval(Value iv, Value buffer, unsigned axis);

// Check both signed endpoints for a unit-step loop. An absent lower
// means the origin is already known nonnegative.
struct PartitionExtent {
  Value lower, upper, buffer;
  unsigned axis;
  bool operator==(const PartitionExtent &rhs) const {
    return lower == rhs.lower && upper == rhs.upper && buffer == rhs.buffer &&
           axis == rhs.axis;
  }
};

// The caller must discharge every runtime obligation before wrapping.
struct ScfShardPlan {
  SmallVector<std::pair<Value, Value>> runtimeDisjoint;
  bool hasReduction = false;
  SmallVector<PartitionExtent> extents;
};
std::optional<ScfShardPlan> analyzeScfShard(scf::ForOp loop,
                                            StringRef *reason = nullptr);

struct ScalarAccess;
// Same output ownership proof for a subset of a loop selected by SCC splitting.
// Only ordinary outputs are allowed in the split map.
bool hasLocalShardAccesses(scf::ForOp loop, ArrayRef<ScalarAccess> accesses);

// References the source IR only. Consume via the clone's IRMapping.
struct ShardIndexUse {
  Operation *op;
  Value buffer;
  unsigned operand, axis;
};
std::optional<SmallVector<ShardIndexUse>> collectShardIndexUses(Value iv);

struct ShardWrites {
  bool seen = false;
  std::optional<int> axis;
  void record(std::optional<std::pair<int, int64_t>> address);
};

struct ArrayPartitioningInfo {
  enum PartitioningStrategy {
    NO_PARTITION,  // Replicate
    ROW_PARTITION, // Split by rows (or 1D partition)
    COL_PARTITION, // Split by columns
  };

  PartitioningStrategy strategy = NO_PARTITION;
  Value memref;
  ShardWrites writes;
  int partitionDimension = -1;
  int64_t haloLeft = 0, haloRight = 0;
  StringRef partitionReason = "no access";
};

// Snapshot of a loop's accesses. Recompute after rewriting the loop or views.
class ArrayPartitioningAnalysis {
  DenseMap<Value, ArrayPartitioningInfo> partitions;

public:
  ArrayPartitioningAnalysis(Operation *root, Value iv);
  ArrayPartitioningInfo analyzeArray(Value memref) const {
    return partitions.lookup(memref);
  }

  // A unique axis indexed by the IV plus a proven constant displacement.
  static std::optional<std::pair<int, int64_t>>
  getUnitStrideDimensionAndOffset(Operation *memOp, Value targetIV);
};

} // namespace mlir::dhir
