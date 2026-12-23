#include "conversions/foldConstantTransposes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_FOLDCONSTANTTRANSPOSESPASS
#include "dialect/Passes.h.inc"

namespace {

/// If `op` only copies its one input to its result with the dimensions
/// permuted (linalg.transpose, or a linalg.generic that does the same), returns
/// for each dimension of the result the input's dimension it comes from.
static std::optional<SmallVector<unsigned>>
getPermutation(linalg::LinalgOp op) {
  if (!op.hasPureTensorSemantics() || op.getNumDpsInputs() != 1 ||
      op.getNumDpsInits() != 1 || op.getNumLoops() != op.getNumParallelLoops())
    return std::nullopt;
  Block *body = op.getBlock();
  if (!llvm::hasSingleElement(*body) ||
      body->getTerminator()->getOperand(0) != body->getArgument(0))
    return std::nullopt;
  AffineMap in = op.getMatchingIndexingMap(op.getDpsInputOperand(0));
  AffineMap out = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
  if (!in.isPermutation() || !out.isPermutation())
    return std::nullopt;
  AffineMap loopToIn = inversePermutation(in);
  SmallVector<unsigned> permutation;
  for (unsigned i = 0, e = out.getNumResults(); i < e; ++i)
    permutation.push_back(loopToIn.getDimPosition(out.getDimPosition(i)));
  return permutation;
}

/// Copies the elements of `in`, a dense row-major array of shape `inShape`, to
/// `out` with the dimensions permuted.
static void transpose(ArrayRef<char> in, ArrayRef<int64_t> inShape,
                      ArrayRef<unsigned> permutation, size_t elementBytes,
                      MutableArrayRef<char> out) {
  SmallVector<size_t> inStrides(inShape.size());
  size_t stride = elementBytes;
  for (size_t i = inShape.size(); i-- > 0; stride *= inShape[i])
    inStrides[i] = stride;

  // Visits the output's elements in order; `offset` is where the input has the
  // element.
  SmallVector<int64_t> index(permutation.size(), 0);
  size_t offset = 0;
  for (size_t to = 0; to < out.size(); to += elementBytes) {
    std::memcpy(out.data() + to, in.data() + offset, elementBytes);
    for (size_t i = permutation.size(); i-- > 0;) {
      offset += inStrides[permutation[i]];
      if (++index[i] < inShape[permutation[i]])
        break;
      offset -= inStrides[permutation[i]] * inShape[permutation[i]];
      index[i] = 0;
    }
  }
}

/// The transposed constant, or null if `value` is of a kind that is not folded.
static ElementsAttr transposeConstant(Attribute value,
                                      ArrayRef<unsigned> permutation,
                                      RankedTensorType resultType) {
  Type elementType = resultType.getElementType();
  if (!elementType.isIntOrFloat() || elementType.getIntOrFloatBitWidth() % 8)
    return nullptr;
  size_t elementBytes = elementType.getIntOrFloatBitWidth() / 8;
  size_t bytes = resultType.getNumElements() * elementBytes;

  if (auto dense = dyn_cast<DenseElementsAttr>(value)) {
    if (dense.isSplat())
      return dense.resizeSplat(resultType);
    if (dense.getRawData().size() != bytes)
      return nullptr;
    SmallVector<char> data(bytes);
    transpose(dense.getRawData(), dense.getType().getShape(), permutation,
              elementBytes, data);
    return DenseElementsAttr::getFromRawBuffer(resultType, data);
  }

  // Weights exported by torch-mlir.
  if (auto resource = dyn_cast<DenseResourceElementsAttr>(value)) {
    AsmResourceBlob *blob = resource.getRawHandle().getBlob();
    if (!blob || blob->getData().size() != bytes)
      return nullptr;
    AsmResourceBlob data =
        HeapAsmResourceBlob::allocate(bytes, blob->getDataAlignment());
    transpose(blob->getData(), resource.getType().getShape(), permutation,
              elementBytes, data.getMutableData());
    return DenseResourceElementsAttr::get(
        resultType, (resource.getRawHandle().getKey() + "_transposed").str(),
        std::move(data));
  }
  return nullptr;
}

struct FoldConstantTransposesPass
    : impl::FoldConstantTransposesPassBase<FoldConstantTransposesPass> {
  void runOnOperation() override {
    // Bufferization makes one global of all the constants of a value, so count
    // the uses of the value, not those of one arith.constant.
    DenseMap<Attribute, unsigned> uses;
    SmallVector<linalg::LinalgOp> ops;
    getOperation().walk([&](Operation *op) {
      if (auto constant = dyn_cast<arith::ConstantOp>(op))
        uses[constant.getValue()] += llvm::range_size(constant->getUses());
      else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op))
        ops.push_back(linalgOp);
    });

    IRRewriter rewriter(&getContext());
    for (linalg::LinalgOp op : ops) {
      std::optional<SmallVector<unsigned>> permutation = getPermutation(op);
      if (!permutation)
        continue;
      auto constant = op.getDpsInputs()[0].getDefiningOp<arith::ConstantOp>();
      auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (!constant || !resultType || !resultType.hasStaticShape() ||
          uses[constant.getValue()] != 1)
        continue;
      ElementsAttr folded =
          transposeConstant(constant.getValue(), *permutation, resultType);
      if (!folded)
        continue;
      rewriter.setInsertionPoint(constant);
      auto replacement = arith::ConstantOp::create(rewriter, op.getLoc(),
                                                   cast<TypedAttr>(folded));
      // A transpose of the result can be folded in turn.
      uses[folded] += llvm::range_size(op->getResult(0).getUses());
      rewriter.replaceOp(op, replacement);
      rewriter.eraseOp(constant);
    }
  }
};

} // namespace

} // namespace dhir
} // namespace mlir
