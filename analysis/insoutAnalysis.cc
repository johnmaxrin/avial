#include "analysis/insoutAnalysis.h"

#include "analysis/bodyWrites.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {
namespace dhir {

llvm::SmallVector<llvm::SmallVector<mlir::Value>>
InsOutsAnalysis::getInsandOut(mlir::Operation *op) {
  llvm::SmallVector<llvm::SmallVector<mlir::Value>> result(2);
  // SetVector keeps walk order. A hash set would order values by pointer,
  // which changes from run to run and makes the emitted IR nondeterministic.
  llvm::SetVector<mlir::Value> insSet;
  llvm::SetVector<mlir::Value> outsSet;

  // A buffer that `op` allocates itself is not listed, nor is a global it
  // names itself (affine-to-dhir leaves only constant ones in a loop). One it
  // accesses through a view it makes is listed under the name that `op` takes
  // it by: the result must be usable as operands of an op around `op`.
  auto insert = [&](mlir::Value memref, llvm::SetVector<mlir::Value> &set) {
    llvm::SmallVector<mlir::Value> bases;
    collectUnderlyingMemRefs(memref, bases, &op->getRegion(0));
    for (mlir::Value base : bases)
      if (!op->isAncestor(base.getParentRegion()->getParentOp()))
        set.insert(base);
  };
  op->walk([&](mlir::MemoryEffectOpInterface nestedOp) {
    llvm::SmallVector<mlir::MemoryEffects::EffectInstance> effects;
    nestedOp.getEffects(effects);
    for (const mlir::MemoryEffects::EffectInstance &effect : effects) {
      mlir::Value value = effect.getValue();
      if (!value || !mlir::isa<mlir::BaseMemRefType>(value.getType()))
        continue;
      if (mlir::isa<mlir::MemoryEffects::Read>(effect.getEffect()))
        insert(value, insSet);
      else if (mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect()))
        insert(value, outsSet);
    }
  });

  // A memref that is both read and written is reported only as a write.
  insSet.remove_if([&](mlir::Value v) { return outsSet.contains(v); });

  result[0].assign(insSet.begin(), insSet.end());
  result[1].assign(outsSet.begin(), outsSet.end());
  return result;
}

} // namespace dhir
} // namespace mlir
