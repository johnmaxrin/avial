#pragma once

#include "mlir/IR/Value.h"
#include "mlir/IR/Location.h"
#include "llvm/ADT/SmallVector.h"
#include <vector>

// One independent set of contributions at a common completion point. All
// views are the exact transported regions in the original SSA revision.
struct TaskOutputRegion {
  mlir::Value buffer;
  int node;
  bool toAllNodes;
};

struct RegionTransfer {
  enum Protocol {
    ToRoot,
    Broadcast,
    Gather,
    Allgather,
    AllgatherRows
  } protocol;
  mlir::Value buffer; // First contributing view. Exact for unmerged actions.
  int node;           // Logical sender for a single owner.
  mlir::Value base;   // Present for an assembled view or runtime row gather.
  llvm::SmallVector<int64_t, 4> offsets, sizes;
  // Logical-node order, including empty slots. Units are rows for
  // AllgatherRows, elements for Gather and Allgather. Empty for one sender.
  llvm::SmallVector<int64_t, 4> counts;
  // Indices into the independently supplied obligations.
  llvm::SmallVector<unsigned, 4> sources;
};

std::vector<RegionTransfer>
planRegionExchange(llvm::ArrayRef<TaskOutputRegion> regions, int numNodes);
mlir::LogicalResult
verifyRegionExchange(mlir::Location loc,
                     llvm::ArrayRef<TaskOutputRegion> regions, int numNodes,
                     llvm::ArrayRef<RegionTransfer> transfers);
