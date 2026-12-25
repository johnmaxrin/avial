#ifndef DHIR_REDUCTION_H
#define DHIR_REDUCTION_H

#include "accessProof.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Dominance.h"
#include <optional>

namespace mlir::dhir {

// Associative, commutative signless integer ops without overflow poison flags.
enum class IntegerReductionKind {
  Add,
  Mul,
  MinS,
  MinU,
  MaxS,
  MaxU,
  And,
  Or,
  Xor
};

inline StringRef reductionName(IntegerReductionKind kind) {
  switch (kind) {
  case IntegerReductionKind::Add:
    return "addi";
  case IntegerReductionKind::Mul:
    return "muli";
  case IntegerReductionKind::MinS:
    return "minsi";
  case IntegerReductionKind::MinU:
    return "minui";
  case IntegerReductionKind::MaxS:
    return "maxsi";
  case IntegerReductionKind::MaxU:
    return "maxui";
  case IntegerReductionKind::And:
    return "andi";
  case IntegerReductionKind::Or:
    return "ori";
  case IntegerReductionKind::Xor:
    return "xori";
  }
  llvm_unreachable("unknown integer reduction");
}

inline std::optional<IntegerReductionKind> parseReductionKind(StringRef name) {
  for (auto kind : {IntegerReductionKind::Add, IntegerReductionKind::Mul,
                    IntegerReductionKind::MinS, IntegerReductionKind::MinU,
                    IntegerReductionKind::MaxS, IntegerReductionKind::MaxU,
                    IntegerReductionKind::And, IntegerReductionKind::Or,
                    IntegerReductionKind::Xor})
    if (reductionName(kind) == name)
      return kind;
  return std::nullopt;
}

inline std::optional<IntegerReductionKind> integerCombiner(Operation *op) {
  if (!op || op->getNumOperands() != 2 || op->getNumResults() != 1 ||
      !isa<IntegerType>(op->getResult(0).getType()))
    return std::nullopt;
  if (auto add = dyn_cast<arith::AddIOp>(op)) {
    if (!add.hasNoSignedWrap() && !add.hasNoUnsignedWrap())
      return IntegerReductionKind::Add;
  } else if (auto mul = dyn_cast<arith::MulIOp>(op)) {
    if (!mul.hasNoSignedWrap() && !mul.hasNoUnsignedWrap())
      return IntegerReductionKind::Mul;
  } else if (isa<arith::MinSIOp>(op))
    return IntegerReductionKind::MinS;
  else if (isa<arith::MinUIOp>(op))
    return IntegerReductionKind::MinU;
  else if (isa<arith::MaxSIOp>(op))
    return IntegerReductionKind::MaxS;
  else if (isa<arith::MaxUIOp>(op))
    return IntegerReductionKind::MaxU;
  else if (isa<arith::AndIOp>(op))
    return IntegerReductionKind::And;
  else if (isa<arith::OrIOp>(op))
    return IntegerReductionKind::Or;
  else if (isa<arith::XOrIOp>(op))
    return IntegerReductionKind::Xor;
  return std::nullopt;
}

inline IntegerAttr reductionIdentity(IntegerReductionKind kind,
                                     IntegerType type) {
  unsigned bits = type.getWidth();
  APInt value(bits, 0);
  switch (kind) {
  case IntegerReductionKind::Mul:
    value = APInt(bits, 1);
    break;
  case IntegerReductionKind::MinS:
    value = APInt::getSignedMaxValue(bits);
    break;
  case IntegerReductionKind::MaxS:
    value = APInt::getSignedMinValue(bits);
    break;
  case IntegerReductionKind::MinU:
  case IntegerReductionKind::And:
    value = APInt::getAllOnes(bits);
    break;
  default:
    break;
  }
  return IntegerAttr::get(type, value);
}

inline Value emitIntegerCombine(OpBuilder &builder, Location loc,
                                IntegerReductionKind kind, Value a, Value b) {
  switch (kind) {
  case IntegerReductionKind::Add:
    return builder.create<arith::AddIOp>(loc, a, b);
  case IntegerReductionKind::Mul:
    return builder.create<arith::MulIOp>(loc, a, b);
  case IntegerReductionKind::MinS:
    return builder.create<arith::MinSIOp>(loc, a, b);
  case IntegerReductionKind::MinU:
    return builder.create<arith::MinUIOp>(loc, a, b);
  case IntegerReductionKind::MaxS:
    return builder.create<arith::MaxSIOp>(loc, a, b);
  case IntegerReductionKind::MaxU:
    return builder.create<arith::MaxUIOp>(loc, a, b);
  case IntegerReductionKind::And:
    return builder.create<arith::AndIOp>(loc, a, b);
  case IntegerReductionKind::Or:
    return builder.create<arith::OrIOp>(loc, a, b);
  case IntegerReductionKind::Xor:
    return builder.create<arith::XOrIOp>(loc, a, b);
  }
  llvm_unreachable("unknown integer reduction");
}

struct MemoryReduction {
  IntegerReductionKind kind;
  memref::StoreOp store;
  memref::LoadOp accumulator;
  Value contribution;
};

struct MatchedCombiner {
  IntegerReductionKind kind;
  Operation *op;
  Value lhs, rhs;
  SmallVector<Operation *, 2> ops;
};

inline std::optional<MatchedCombiner> matchIntegerCombiner(Operation *op) {
  if (auto kind = integerCombiner(op))
    return MatchedCombiner{
        *kind, op, op->getOperand(0), op->getOperand(1), {op}};
  auto select = dyn_cast_or_null<arith::SelectOp>(op);
  if (!select || !isa<IntegerType>(select.getType()))
    return std::nullopt;
  auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp || !cmp->hasOneUse() || cmp->getBlock() != select->getBlock())
    return std::nullopt;
  Value t = select.getTrueValue(), f = select.getFalseValue();
  Value a = cmp.getLhs(), b = cmp.getRhs();
  bool ordered = (t == a && f == b);
  bool swapped = (t == b && f == a);
  if (!ordered && !swapped)
    return std::nullopt;
  std::optional<IntegerReductionKind> kind;
  switch (cmp.getPredicate()) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::sle:
    kind = ordered ? IntegerReductionKind::MinS : IntegerReductionKind::MaxS;
    break;
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::sge:
    kind = ordered ? IntegerReductionKind::MaxS : IntegerReductionKind::MinS;
    break;
  case arith::CmpIPredicate::ult:
  case arith::CmpIPredicate::ule:
    kind = ordered ? IntegerReductionKind::MinU : IntegerReductionKind::MaxU;
    break;
  case arith::CmpIPredicate::ugt:
  case arith::CmpIPredicate::uge:
    kind = ordered ? IntegerReductionKind::MaxU : IntegerReductionKind::MinU;
    break;
  default:
    return std::nullopt;
  }
  return MatchedCombiner{*kind, select, a, b, {cmp, select}};
}

inline bool interveningOpDisjoint(Operation *between, Value target,
                                  AliasAnalysis *aliases) {
  if (isMemoryEffectFree(between))
    return true;
  if (!aliases)
    return false;
  auto mem = dyn_cast<MemoryEffectOpInterface>(between);
  if (!mem || between->getNumRegions())
    return false;
  SmallVector<MemoryEffects::EffectInstance> effects;
  mem.getEffects(effects);
  for (const auto &effect : effects) {
    // Only possibly-aliasing writes/frees or opaque ops invalidate the
    // snapshot.
    if (isa<MemoryEffects::Allocate, MemoryEffects::Read>(effect.getEffect()))
      continue;
    Value value = effect.getValue();
    if (!value || !isa<MemRefType>(value.getType()) ||
        !disjointStorage(*aliases, value, target).isProven())
      return false;
  }
  return true;
}

// Matches a single same-cell update; callers must verify surrounding
// effects/accesses.
inline std::optional<MemoryReduction>
matchIntegerReduction(memref::StoreOp store, AliasAnalysis *aliases = nullptr) {
  Operation *op = store.getValue().getDefiningOp();
  auto matched = matchIntegerCombiner(op);
  if (!matched || !op->hasOneUse())
    return std::nullopt;
  auto sameCell = [&](Value value) -> memref::LoadOp {
    auto load = value.getDefiningOp<memref::LoadOp>();
    if (!load || load.getMemRef() != store.getMemRef() ||
        load.getIndices().size() != store.getIndices().size() ||
        load->getBlock() != store->getBlock() ||
        op->getBlock() != store->getBlock() || !load->isBeforeInBlock(op) ||
        !op->isBeforeInBlock(store))
      return {};
    for (OpOperand &use : load->getUses())
      if (!llvm::is_contained(matched->ops, use.getOwner()))
        return {};
    for (auto [a, b] : llvm::zip(load.getIndices(), store.getIndices()))
      if (!equalIndexExpressions(a, b).isProven())
        return {};
    for (Operation *between = load->getNextNode(); between != store;
         between = between->getNextNode())
      if (!interveningOpDisjoint(between, store.getMemRef(), aliases))
        return {};
    return load;
  };
  auto lhs = sameCell(matched->lhs), rhs = sameCell(matched->rhs);
  if (bool(lhs) == bool(rhs))
    return std::nullopt;
  return MemoryReduction{matched->kind, store, lhs ? lhs : rhs,
                         lhs ? matched->rhs : matched->lhs};
}

struct IntegerReductionTarget {
  Value buffer;
  IntegerReductionKind kind;
};

} // namespace mlir::dhir
#endif
