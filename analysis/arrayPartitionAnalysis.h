#ifndef ARRAYPARTITION_ANALYSIS_H
#define ARRAYPARTITION_ANALYSIS_H

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "analysis/bodyWrites.h"
#include "analysis/broadcastAnalysis.h"

#include <optional>

// Which rows of its buffers each iteration of a loop accesses. A row is one
// index of a buffer's first dimension. When a loop is split over the nodes, a
// node sends whole rows, so it must write only rows that belong to its own
// iterations: those the loop's index alone picks.

namespace mlir {
namespace dhir {

// A read or write of a buffer from outside the loop (or other op) analysed.
struct BufferAccess {
  Operation *op;
  Value memref; // As `op` names it
  bool isWrite;
  // The first subscript of a load or store, if it is a value and not an
  // expression such as i + 1; otherwise null.
  Value row;
};

// The loop whose index is `iv`.
inline Operation *getLoopOf(Value iv) {
  return iv.getParentRegion()->getParentOp();
}

// Whether `v` is defined outside `root`: neither in it nor as its argument.
inline bool isFromOutside(Value v, Operation *root) {
  return !root->isAncestor(v.getParentRegion()->getParentOp());
}

// Whether `memref` can only be a buffer allocated inside `root`, which each
// iteration of `root` has for itself.
inline bool isAllocatedInside(Operation *root, Value memref) {
  SmallVector<Value> bases;
  return collectUnderlyingMemRefs(memref, bases) &&
         llvm::all_of(bases, [&](Value base) {
           Operation *def = base.getDefiningOp();
           return def && root->isProperAncestor(def) &&
                  !isa<memref::GetGlobalOp>(def);
         });
}

// Appends the accesses of the ops nested in `root` to buffers it does not
// allocate itself. Returns the first op whose accesses cannot all be listed
// (a call, a write through a view made inside `root`, ...), or null.
inline Operation *
collectBufferAccesses(Operation *root,
                      SmallVectorImpl<BufferAccess> &accesses) {
  Operation *unknown = nullptr;
  root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == root)
      return WalkResult::advance();
    auto fail = [&]() {
      unknown = op;
      return WalkResult::interrupt();
    };
    auto interface = dyn_cast<MemoryEffectOpInterface>(op);
    if (!interface)
      return op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()
                 ? WalkResult::advance()
                 : fail();
    SmallVector<MemoryEffects::EffectInstance> effects;
    interface.getEffects(effects);
    for (const MemoryEffects::EffectInstance &effect : effects) {
      if (isa<MemoryEffects::Allocate>(effect.getEffect()))
        continue;
      Value memref = effect.getValue();
      if (!memref || !isa<BaseMemRefType>(memref.getType()))
        return fail();
      if (isAllocatedInside(root, memref))
        continue;
      bool isRead = isa<MemoryEffects::Read>(effect.getEffect());
      bool isWrite = isa<MemoryEffects::Write>(effect.getEffect());
      // A written buffer becomes an output of the tasks, so it must have a
      // name outside `root`.
      if (!isRead && !(isWrite && isFromOutside(memref, root) &&
                       isa<MemRefType>(memref.getType())))
        return fail();
      accesses.push_back({op, memref, isWrite, getRowIndex(op, memref)});
    }
    return WalkResult::advance();
  });
  return unknown;
}

// Whether `dim`, nested in `root`, asks for a size that is known before `root`
// runs. dhir-lower-replicate moves such an op out of a replicated loop.
inline bool isSizeFromOutside(memref::DimOp dim, Operation *root) {
  return isFromOutside(dim.getSource(), root) &&
         (dim.getConstantIndex() || isFromOutside(dim.getIndex(), root));
}

// Whether the ops nested in `root` use `memref`, a value from outside it, only
// to load and store the row `iv` picks (and for sizes that can be taken before
// `root`), so that these rows can stand for the whole buffer.
inline bool usesOnlyRow(Operation *root, Value memref, Value iv) {
  bool used = false;
  WalkResult result = root->walk([&](Operation *user) {
    if (user == root || !llvm::is_contained(user->getOperands(), memref))
      return WalkResult::advance();
    if (auto dim = dyn_cast<memref::DimOp>(user))
      return isSizeFromOutside(dim, root) ? WalkResult::advance()
                                          : WalkResult::interrupt();
    used = true;
    return getRowIndex(user, memref) == iv ? WalkResult::advance()
                                           : WalkResult::interrupt();
  });
  return used && !result.wasInterrupted();
}

inline std::optional<int64_t> evaluateBoundAt(AffineMap map,
                                              ValueRange operands, bool max,
                                              Value iv, int64_t ivValue);

// `value` in the iteration of a loop whose index `iv` is `ivValue`, and in the
// first iteration of the loops nested in it, if it is computed from their
// indices and constants.
inline std::optional<int64_t> evaluateAt(Value value, Value iv,
                                         int64_t ivValue) {
  if (value == iv)
    return ivValue;
  if (std::optional<int64_t> constant = getConstantIntValue(value))
    return constant;
  if (isa<BlockArgument>(value)) {
    Operation *nested = value.getParentRegion()->getParentOp();
    if (!getLoopOf(iv)->isProperAncestor(nested))
      return std::nullopt;
    if (auto f = dyn_cast<affine::AffineForOp>(nested))
      if (value == f.getInductionVar())
        return evaluateBoundAt(f.getLowerBoundMap(), f.getLowerBoundOperands(),
                               /*max=*/true, iv, ivValue);
    if (auto f = dyn_cast<scf::ForOp>(nested))
      if (value == f.getInductionVar())
        return evaluateAt(f.getLowerBound(), iv, ivValue);
    return std::nullopt;
  }
  Operation *def = value.getDefiningOp();
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def))
    return std::nullopt;
  std::optional<int64_t> lhs = evaluateAt(def->getOperand(0), iv, ivValue);
  std::optional<int64_t> rhs = evaluateAt(def->getOperand(1), iv, ivValue);
  if (!lhs || !rhs)
    return std::nullopt;
  if (isa<arith::AddIOp>(def))
    return *lhs + *rhs;
  return isa<arith::SubIOp>(def) ? *lhs - *rhs : *lhs * *rhs;
}

// The results of `map`, whose operands are evaluated as in evaluateAt.
inline std::optional<SmallVector<int64_t>>
evaluateMapAt(AffineMap map, ValueRange operands, Value iv, int64_t ivValue) {
  Builder b(map.getContext());
  SmallVector<Attribute> constants, results;
  for (Value operand : operands) {
    std::optional<int64_t> constant = evaluateAt(operand, iv, ivValue);
    if (!constant)
      return std::nullopt;
    constants.push_back(b.getIndexAttr(*constant));
  }
  if (failed(map.constantFold(constants, results)))
    return std::nullopt;
  return llvm::map_to_vector(
      results, [](Attribute a) { return cast<IntegerAttr>(a).getInt(); });
}

// The largest (`max`) or smallest result of a loop bound's map, where `iv` is
// `ivValue`.
inline std::optional<int64_t> evaluateBoundAt(AffineMap map,
                                              ValueRange operands, bool max,
                                              Value iv, int64_t ivValue) {
  auto results = evaluateMapAt(map, operands, iv, ivValue);
  if (!results || results->empty())
    return std::nullopt;
  return max ? *std::max_element(results->begin(), results->end())
             : *std::min_element(results->begin(), results->end());
}

// Whether `op` surely runs in the iteration of the loop of `iv` where `iv` is
// `ivValue`: it is in that loop, and only loops that then have an iteration are
// around it. It then runs in the first iteration of each of them.
inline bool runsInIteration(Operation *op, Value iv, int64_t ivValue) {
  Operation *loop = getLoopOf(iv);
  if (!loop->isProperAncestor(op))
    return false;
  for (Operation *p = op->getParentOp(); p != loop; p = p->getParentOp()) {
    std::optional<int64_t> lb, ub;
    if (auto f = dyn_cast<affine::AffineForOp>(p)) {
      lb = evaluateBoundAt(f.getLowerBoundMap(), f.getLowerBoundOperands(),
                           /*max=*/true, iv, ivValue);
      ub = evaluateBoundAt(f.getUpperBoundMap(), f.getUpperBoundOperands(),
                           /*max=*/false, iv, ivValue);
    } else if (auto f = dyn_cast<scf::ForOp>(p)) {
      lb = evaluateAt(f.getLowerBound(), iv, ivValue);
      ub = evaluateAt(f.getUpperBound(), iv, ivValue);
    }
    if (!lb || !ub || *lb >= *ub)
      return false;
  }
  return true;
}

// Whether `memref` surely has all the rows from 0 to `lastRow`, the row that
// a loop's index `iv` picks in its last iteration. A loop may run past the end
// of a buffer it accesses only under a condition; the rows of such a loop's
// last iterations can be neither sent nor copied to a GPU.
inline bool hasRow(Value iv, int64_t lastRow, Value memref,
                   ArrayRef<BufferAccess> accesses) {
  auto type = cast<MemRefType>(memref.getType());
  if (!type.isDynamicDim(0))
    return lastRow < type.getDimSize(0);
  return llvm::any_of(accesses, [&](const BufferAccess &access) {
    return access.memref == memref && access.row == iv &&
           runsInIteration(access.op, iv, lastRow);
  });
}

// The subscripts of a load or store, evaluated as in evaluateAt.
inline std::optional<SmallVector<int64_t>>
evaluateElementAt(const BufferAccess &access, Value iv, int64_t ivValue) {
  AffineMap map;
  ValueRange operands;
  if (auto load = dyn_cast<affine::AffineLoadOp>(access.op)) {
    map = load.getAffineMap();
    operands = load.getMapOperands();
  } else if (auto store = dyn_cast<affine::AffineStoreOp>(access.op)) {
    map = store.getAffineMap();
    operands = store.getMapOperands();
  } else if (auto load = dyn_cast<memref::LoadOp>(access.op)) {
    operands = load.getIndices();
  } else if (auto store = dyn_cast<memref::StoreOp>(access.op)) {
    operands = store.getIndices();
  } else {
    return std::nullopt;
  }
  if (!map) // A memref.load or memref.store
    map = AffineMap::getMultiDimIdentityMap(operands.size(),
                                            access.op->getContext());
  return evaluateMapAt(map, operands, iv, ivValue);
}

// Whether an iteration of `loop`, whose bounds are constant, surely accesses an
// element that another one writes. `write` writes the row that the loop's index
// picks, which is `first` in the first iteration and `last` in the last one.
// Unlike findCarriedDependence, this also understands loops that are no longer
// affine, but it only finds dependences at the first iteration of the loops
// inside `loop`: false proves nothing.
inline bool surelyDepends(const ReplicatedLoop &loop, int64_t first,
                          int64_t last, const BufferAccess &write,
                          const BufferAccess &other) {
  if (write.memref != other.memref || other.row == loop.iv)
    return false;
  // If the distance to the other iteration is constant, it exists for the
  // first or the last one, or for none.
  for (int64_t i : {first, std::min(first + loop.step, last), last}) {
    if (!runsInIteration(other.op, loop.iv, i))
      continue;
    auto element = evaluateElementAt(other, loop.iv, i);
    if (!element || element->empty())
      continue;
    int64_t writer = element->front();
    if (writer != i && writer >= first && writer <= last &&
        (writer - first) % loop.step == 0 &&
        runsInIteration(write.op, loop.iv, writer) &&
        evaluateElementAt(write, loop.iv, writer) == element)
      return true;
  }
  return false;
}

} // namespace dhir
} // namespace mlir

#endif
