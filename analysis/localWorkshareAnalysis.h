#ifndef DHIR_LOCAL_WORKSHARE_ANALYSIS_H
#define DHIR_LOCAL_WORKSHARE_ANALYSIS_H

#include "accessDependence.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir::dhir {

struct LocalWorksharePlan {
  AccessProof proof{ProofStatus::Unknown, "not-a-rectangular-band"};
  scf::ParallelOp outer;
  SmallVector<scf::ForOp> inner;
  ScalarAccessSummary memory;
  SmallVector<std::pair<Value, Value>> runtimeDisjoint;
  // 2-D bands tile columns for locality; deeper bands share the first inner
  // dim.
  int64_t tileSize = 1;
  // Cost guard for retiled execution. Runtime extents must also expose more
  // independent workers than the original row partition.
  int64_t minimumPoints = 4096;
};

LocalWorksharePlan analyzeLocalWorkshare(scf::ParallelOp outer);

} // namespace mlir::dhir
#endif
