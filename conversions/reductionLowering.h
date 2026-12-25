#ifndef DHIR_REDUCTION_LOWERING_H
#define DHIR_REDUCTION_LOWERING_H

#include "analysis/reduction.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <functional>

namespace mlir::dhir {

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

inline void forEachBufferElement(OpBuilder &builder, Location loc, Value buffer,
                                 function_ref<void(ValueRange)> body) {
  auto type = cast<MemRefType>(buffer.getType());
  SmallVector<Value> indices;
  std::function<void(unsigned)> emit = [&](unsigned dim) {
    if (dim == unsigned(type.getRank())) {
      body(indices);
      return;
    }
    Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
    Value size =
        type.isDynamicDim(dim)
            ? Value(builder.create<memref::DimOp>(loc, buffer, int64_t(dim)))
            : Value(builder.create<arith::ConstantIndexOp>(
                  loc, type.getDimSize(dim)));
    auto loop = builder.create<scf::ForOp>(loc, zero, size, one);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(loop.getBody());
    indices.push_back(loop.getInductionVar());
    emit(dim + 1);
    indices.pop_back();
  };
  emit(0);
}

inline void fillReductionIdentity(OpBuilder &builder, Location loc,
                                  Value buffer, IntegerReductionKind kind) {
  auto type =
      cast<IntegerType>(cast<MemRefType>(buffer.getType()).getElementType());
  Value identity =
      builder.create<arith::ConstantOp>(loc, reductionIdentity(kind, type));
  forEachBufferElement(builder, loc, buffer, [&](ValueRange indices) {
    builder.create<memref::StoreOp>(loc, identity, buffer, indices);
  });
}

inline void combineReductionBuffers(OpBuilder &builder, Location loc, Value dst,
                                    Value src, IntegerReductionKind kind,
                                    ValueRange sourcePrefix = {}) {
  forEachBufferElement(builder, loc, dst, [&](ValueRange indices) {
    SmallVector<Value> sourceIndices(sourcePrefix);
    sourceIndices.append(indices.begin(), indices.end());
    Value a = builder.create<memref::LoadOp>(loc, dst, indices);
    Value b = builder.create<memref::LoadOp>(loc, src, sourceIndices);
    Value combined = emitIntegerCombine(builder, loc, kind, a, b);
    builder.create<memref::StoreOp>(loc, combined, dst, indices);
  });
}

} // namespace mlir::dhir
#endif
