#ifndef DHIR_INTEGER_SCATTER_ANALYSIS_H
#define DHIR_INTEGER_SCATTER_ANALYSIS_H

#include "accessDependence.h"
#include "reduction.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::dhir {

struct IntegerScatterPlan {
  AccessProof proof{ProofStatus::Unknown, "not-an-integer-scatter"};
  SmallVector<IntegerReductionTarget> reductions;
  SmallVector<Value> ordinaryWrites;
  SmallVector<std::pair<Value, Value>> runtimeDisjoint;
};

// Permits only exact integer reductions as shared state; ordinary writes must
// be iteration-disjoint, with possible aliases returned as runtime check
// obligations.
IntegerScatterPlan
analyzeIntegerScatter(scf::ForOp loop,
                      const llvm::SmallPtrSetImpl<Value> &histograms);
// Check accumulator uses before committing an affine scatter recipe. The
// lowered payload is checked again after conversion and checkpoint import.
IntegerScatterPlan
analyzeIntegerScatter(affine::AffineForOp loop,
                      const llvm::SmallPtrSetImpl<Value> &histograms);

} // namespace mlir::dhir
#endif
