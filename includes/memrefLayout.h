#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

/// Whether the elements of a memref of some type lie one after another in
/// memory (row-major, without gaps), as far as the type shows it.
enum class Contiguity {
  Contiguous,
  NonContiguous,
  /// Depends on a dynamic stride, or on a dynamic size of an inner dimension:
  /// memref<4x?xf32, strided<[16, 1]>> (4 rows of the first n columns of a 4x16
  /// matrix) is contiguous only if n is 16.
  Unknown
};

/// An identity layout is contiguous whatever its shape. Otherwise each
/// dimension of size other than 1 must have the stride of the elements after
/// it, so memref<?x16xf32, strided<[16, 1]>> is contiguous too.
inline Contiguity getContiguity(mlir::MemRefType type) {
  if (type.getRank() == 0 || type.getLayout().isIdentity())
    return Contiguity::Contiguous;
  llvm::SmallVector<int64_t> strides;
  int64_t offset;
  if (mlir::failed(type.getStridesAndOffset(strides, offset)))
    return Contiguity::NonContiguous;
  llvm::ArrayRef<int64_t> shape = type.getShape();
  if (llvm::is_contained(shape, 0))
    return Contiguity::Contiguous;
  auto isDynamic = [](int64_t v) { return mlir::ShapedType::isDynamic(v); };
  bool unknown = false;
  int64_t expectedStride = 1;
  for (int64_t d = type.getRank() - 1; d >= 0; --d) {
    if (shape[d] != 1) {
      if (isDynamic(expectedStride) || isDynamic(strides[d]))
        unknown = true;
      else if (strides[d] != expectedStride)
        return Contiguity::NonContiguous;
    }
    if (isDynamic(shape[d]) || isDynamic(expectedStride) ||
        llvm::MulOverflow(expectedStride, shape[d], expectedStride))
      expectedStride = mlir::ShapedType::kDynamic;
  }
  return unknown ? Contiguity::Unknown : Contiguity::Contiguous;
}
