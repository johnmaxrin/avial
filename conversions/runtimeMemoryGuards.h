#ifndef DHIR_RUNTIME_MEMORY_GUARDS_H
#define DHIR_RUNTIME_MEMORY_GUARDS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::dhir {

// Checked half-open byte spans for local scheduling guards; invalid or overflowing
// layouts fall back to the original loop. Callers must check supports() before span().
struct RuntimeMemoryGuards {
  RewriterBase &b;
  Location loc;
  Value valid, zero, one;

  static bool supports(Value v) {
    auto t = dyn_cast<MemRefType>(v.getType());
    if (!t || !t.getElementType().isIntOrFloat()) return false;
    unsigned bits = t.getElementType().getIntOrFloatBitWidth();
    if (bits != 8 && bits != 16 && bits != 32 && bits != 64) return false;
    if (auto space = t.getMemorySpace()) {
      auto integer = dyn_cast<IntegerAttr>(space);
      if (!integer || integer.getInt() != 0) return false;
    }
    SmallVector<int64_t> strides;
    int64_t offset;
    return succeeded(t.getStridesAndOffset(strides, offset));
  }

  RuntimeMemoryGuards(RewriterBase &b, Location loc) : b(b), loc(loc) {
    valid = b.create<arith::ConstantIntOp>(loc, 1, 1);
    zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
    one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  }
  Value i64(Value v) { return b.create<arith::IndexCastUIOp>(loc, b.getI64Type(), v); }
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
      require(cmp(arith::CmpIPredicate::sge, stride, extent));
      Value last = b.create<arith::SubIOp>(loc, size, one);
      extent = add(mul(last, stride), extent);
    }
    Value bytes = b.create<arith::ConstantIntOp>(loc,
        t.getElementType().getIntOrFloatBitWidth() / 8, 64);
    Value ptr = i64(b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, v));
    Value lo = add(ptr, mul(offset, bytes));
    return {lo, add(lo, mul(extent, bytes))};
  }
  void disjoint(std::pair<Value, Value> a, std::pair<Value, Value> c) {
    require(b.create<arith::OrIOp>(loc,
        cmp(arith::CmpIPredicate::ule, a.second, c.first),
        cmp(arith::CmpIPredicate::ule, c.second, a.first)));
  }
};

} // namespace mlir::dhir
#endif
