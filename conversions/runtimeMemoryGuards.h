#ifndef DHIR_RUNTIME_MEMORY_GUARDS_H
#define DHIR_RUNTIME_MEMORY_GUARDS_H

#include "analysis/accessProof.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::dhir {

// Checked half-open byte spans for local scheduling guards; invalid or
// overflowing layouts fall back to the original loop. Callers must check
// supports() before span().
struct RuntimeMemoryGuards {
  RewriterBase &b;
  Location loc;
  Value valid, zero, one;

  static bool supports(Value v) { return supportsRuntimeDisjointLayout(v); }

  RuntimeMemoryGuards(RewriterBase &b, Location loc) : b(b), loc(loc) {
    valid = b.create<arith::ConstantIntOp>(loc, 1, 1);
    zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
    one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  }
  Value i64(Value v) {
    return b.create<arith::IndexCastUIOp>(loc, b.getI64Type(), v);
  }
  Value cmp(arith::CmpIPredicate p, Value a, Value c) {
    return b.create<arith::CmpIOp>(loc, p, a, c);
  }
  void require(Value v) { valid = b.create<arith::AndIOp>(loc, valid, v); }
  Value mul(Value a, Value c) {
    auto x = b.create<arith::MulUIExtendedOp>(loc, a, c);
    require(cmp(arith::CmpIPredicate::eq, x.getHigh(), zero));
    return x.getLow();
  }
  Value add(Value a, Value c) {
    auto x = b.create<arith::AddUIExtendedOp>(loc, a, c);
    require(b.create<arith::XOrIOp>(loc, x.getOverflow(),
                                    b.create<arith::ConstantIntOp>(loc, 1, 1)));
    return x.getSum();
  }
  std::pair<Value, Value> span(Value v) {
    auto t = cast<MemRefType>(v.getType());
    auto md = b.create<memref::ExtractStridedMetadataOp>(loc, v);
    Value offset = i64(md.getOffset());
    require(cmp(arith::CmpIPredicate::sge, offset, zero));
    Value extent = one;
    for (int64_t d = t.getRank() - 1; d >= 0; --d) {
      Value size = i64(md.getSizes()[d]), stride = i64(md.getStrides()[d]);
      require(cmp(arith::CmpIPredicate::sgt, size, zero));
      require(cmp(arith::CmpIPredicate::sge, stride, zero));
      require(cmp(arith::CmpIPredicate::uge, stride, extent));
      Value last = b.create<arith::SubIOp>(loc, size, one);
      extent = add(mul(last, stride), extent);
    }
    Value bytes = b.create<arith::ConstantIntOp>(
        loc, t.getElementType().getIntOrFloatBitWidth() / 8, 64);
    Value ptr = i64(b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, v));
    Value lo = add(ptr, mul(offset, bytes));
    return {lo, add(lo, mul(extent, bytes))};
  }
  void disjoint(std::pair<Value, Value> a, std::pair<Value, Value> c) {
    require(b.create<arith::OrIOp>(
        loc, cmp(arith::CmpIPredicate::ule, a.second, c.first),
        cmp(arith::CmpIPredicate::ule, c.second, a.first)));
  }

  // Empty-safe span: zero-sized regions are vacuously disjoint without stride
  // injectivity.
  struct GuardedSpan {
    Value lo, hi, nonEmpty;
  };
  GuardedSpan guardedSpan(Value v) {
    auto t = cast<MemRefType>(v.getType());
    auto md = b.create<memref::ExtractStridedMetadataOp>(loc, v);
    Value offset = i64(md.getOffset());
    require(cmp(arith::CmpIPredicate::sge, offset, zero));
    Value nonEmpty = b.create<arith::ConstantIntOp>(loc, 1, 1);
    SmallVector<Value> sizes, strides;
    for (int64_t d = 0; d < t.getRank(); ++d) {
      Value size = i64(md.getSizes()[d]);
      require(cmp(arith::CmpIPredicate::sge, size, zero));
      nonEmpty = b.create<arith::AndIOp>(
          loc, nonEmpty, cmp(arith::CmpIPredicate::sgt, size, zero));
      sizes.push_back(size);
      strides.push_back(i64(md.getStrides()[d]));
    }
    Value extent = one;
    for (int64_t d = t.getRank() - 1; d >= 0; --d) {
      Value size = b.create<arith::SelectOp>(loc, nonEmpty, sizes[d], one);
      Value stride =
          b.create<arith::SelectOp>(loc, nonEmpty, strides[d], extent);
      require(cmp(arith::CmpIPredicate::sge, stride, zero));
      require(cmp(arith::CmpIPredicate::uge, stride, extent));
      Value last = b.create<arith::SubIOp>(loc, size, one);
      extent = add(mul(last, stride), extent);
    }
    Value safeOffset = b.create<arith::SelectOp>(loc, nonEmpty, offset, zero);
    Value safeExtent = b.create<arith::SelectOp>(loc, nonEmpty, extent, zero);
    Value bytes = b.create<arith::ConstantIntOp>(
        loc, t.getElementType().getIntOrFloatBitWidth() / 8, 64);
    Value ptr = i64(b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, v));
    Value lo = add(ptr, mul(safeOffset, bytes));
    return {lo, add(lo, mul(safeExtent, bytes)), nonEmpty};
  }
  void disjointOrEmpty(GuardedSpan a, GuardedSpan c) {
    Value oneBit = b.create<arith::ConstantIntOp>(loc, 1, 1);
    Value emptyA = b.create<arith::XOrIOp>(loc, a.nonEmpty, oneBit);
    Value emptyC = b.create<arith::XOrIOp>(loc, c.nonEmpty, oneBit);
    Value sep =
        b.create<arith::OrIOp>(loc, cmp(arith::CmpIPredicate::ule, a.hi, c.lo),
                               cmp(arith::CmpIPredicate::ule, c.hi, a.lo));
    require(b.create<arith::OrIOp>(
        loc, b.create<arith::OrIOp>(loc, emptyA, emptyC), sep));
  }

  static Value
  buildDisjointOrEmptyCondition(RewriterBase &rewriter, Location loc,
                                ArrayRef<std::pair<Value, Value>> pairs) {
    RuntimeMemoryGuards guards(rewriter, loc);
    llvm::MapVector<Value, GuardedSpan> spans;
    for (auto [a, b] : pairs) {
      if (!spans.count(a))
        spans[a] = guards.guardedSpan(a);
      if (!spans.count(b))
        spans[b] = guards.guardedSpan(b);
    }
    for (auto [a, b] : pairs)
      guards.disjointOrEmpty(spans[a], spans[b]);
    return guards.valid;
  }
};

} // namespace mlir::dhir
#endif
