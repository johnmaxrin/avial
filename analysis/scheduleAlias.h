#ifndef DHIR_SCHEDULE_ALIAS_H
#define DHIR_SCHEDULE_ALIAS_H

#include "accessProof.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir::dhir {

// Disambiguates fresh local allocations from entry arguments within a
// ScheduleOp scope.
class ScheduleAllocationAliasAnalysis {
  Operation *scope;

public:
  explicit ScheduleAllocationAliasAnalysis(Operation *scope) : scope(scope) {}
  AliasResult alias(Value a, Value b) {
    auto freshVsInput = [&](Value fresh, Value input) {
      auto arg = dyn_cast<BlockArgument>(input);
      Operation *def = fresh.getDefiningOp();
      return def && isa<memref::AllocOp, memref::AllocaOp>(def) &&
             scope->isAncestor(def) && arg &&
             arg.getOwner() == &scope->getRegion(0).front();
    };
    return freshVsInput(a, b) || freshVsInput(b, a) ? AliasResult::NoAlias
                                                    : AliasResult::MayAlias;
  }
  ModRefResult getModRef(Operation *, Value) {
    return ModRefResult::getModAndRef();
  }
};

} // namespace mlir::dhir
#endif
