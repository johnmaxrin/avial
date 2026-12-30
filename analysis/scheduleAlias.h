#ifndef DHIR_SCHEDULE_ALIAS_H
#define DHIR_SCHEDULE_ALIAS_H

#include "accessProof.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"

namespace mlir::dhir {

// Distinct defined private globals and fresh local allocations have
// independent storage. Two entry descriptors still require an alias proof.
class ScheduleAllocationAliasAnalysis {
  Operation *scope;
  const DenseSet<Value> *unescaped;

public:
  explicit ScheduleAllocationAliasAnalysis(
      Operation *scope, const DenseSet<Value> *unescaped = nullptr)
      : scope(scope), unescaped(unescaped) {}
  AliasResult alias(Value a, Value b) {
    if (unescaped && ((isa<BlockArgument>(a) && unescaped->contains(b)) ||
                      (isa<BlockArgument>(b) && unescaped->contains(a))))
      return AliasResult::NoAlias;
    auto privateGlobal = [](Value value) -> memref::GlobalOp {
      auto get = value.getDefiningOp<memref::GetGlobalOp>();
      if (!get)
        return {};
      auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
          get, get.getNameAttr());
      if (!global || !global.isPrivate() || global.isExternal())
        return {};
      return global;
    };
    if (auto lhs = privateGlobal(a))
      if (auto rhs = privateGlobal(b); rhs && lhs != rhs)
        return AliasResult::NoAlias;
    auto freshVsInput = [&](Value fresh, Value input) {
      auto arg = dyn_cast<BlockArgument>(input);
      Operation *def = fresh.getDefiningOp();
      return def && isa<memref::AllocOp, memref::AllocaOp>(def) &&
             scope->isAncestor(def) &&
             ((arg && arg.getOwner() == &scope->getRegion(0).front()) ||
              input.getDefiningOp<memref::GetGlobalOp>());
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
