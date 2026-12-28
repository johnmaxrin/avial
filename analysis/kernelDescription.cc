#include "analysis/kernelDescription.h"

#include "analysis/accessDependence.h"
#include "analysis/bodyWrites.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"

namespace mlir::dhir {

std::optional<int64_t> KernelAccess::projection(unsigned axis) const {
  if (!map || axis >= map.getNumDims())
    return std::nullopt;
  int64_t result = -1;
  for (auto [i, expr] : llvm::enumerate(map.getResults())) {
    if (!expr.isFunctionOfDim(axis))
      continue;
    if (result >= 0 || !isa<AffineDimExpr>(expr))
      return std::nullopt;
    result = i;
  }
  return result;
}

namespace {
void describeMappedOperands(linalg::LinalgOp op, KernelDescription &kernel) {
  Builder b(op.getContext());
  auto iterators = op.getIteratorTypesArray();
  auto ranges = op.getStaticLoopRanges();
  auto bounds = op.getShapesToLoopsMap();
  SmallVector<std::pair<Value, int64_t>> dimensions;
  for (Value operand : op->getOperands()) {
    auto shape = dyn_cast<ShapedType>(operand.getType());
    if (shape && shape.hasRank())
      for (int64_t i = 0; i < shape.getRank(); ++i)
        dimensions.emplace_back(operand, i);
  }
  for (auto [i, trips] : llvm::enumerate(ranges)) {
    KernelAxis axis;
    axis.order = iterators[i] == utils::IteratorType::parallel
                     ? KernelAxis::Parallel
                     : KernelAxis::Reduction;
    axis.lower = b.getIndexAttr(0);
    axis.step = b.getIndexAttr(1);
    axis.trips = trips;
    if (!ShapedType::isDynamic(trips))
      axis.upper = b.getIndexAttr(trips);
    else if (bounds && i < bounds.getNumResults()) {
      auto dim = dyn_cast<AffineDimExpr>(bounds.getResult(i));
      if (dim && dim.getPosition() < dimensions.size())
        std::tie(axis.extentOf, axis.dimension) = dimensions[dim.getPosition()];
    }
    kernel.domain.push_back(axis);
  }
  for (OpOperand &operand : op->getOpOperands()) {
    bool init = op.isDpsInit(&operand);
    kernel.accesses.push_back({op, operand.get(),
                               op.getMatchingIndexingMap(&operand),
                               op.payloadUsesValueFromOperand(&operand), init});
    (init ? kernel.outputs : kernel.inputs).push_back(operand.get());
  }
  kernel.operandCount = kernel.accesses.size();
  kernel.purePayload =
      llvm::all_of(op.getBlock()->without_terminator(), [](Operation &nested) {
        return isMemoryEffectFree(&nested);
      });
  bool unknown = false;
  auto writes = collectBodyWrites(op->getRegion(0), &unknown);
  kernel.sideWrites = unknown || !writes.empty();
  kernel.unknownEffects |= unknown;
  if (unknown)
    for (Value in : kernel.inputs)
      if (isa<BaseMemRefType>(in.getType()))
        writes.insert(in);
  for (Value value : writes)
    if (!llvm::is_contained(kernel.outputs, value))
      kernel.outputs.push_back(value);
}

// Record the perfect band. Additional nested loops and branches remain
// attached to each effect via its site and cannot enlarge that band's domain.
void describeBand(Operation *loop, KernelDescription &kernel) {
  Builder b(loop->getContext());
  while (isa<scf::ForOp, affine::AffineForOp>(loop)) {
    KernelAxis axis;
    if (auto f = dyn_cast<scf::ForOp>(loop)) {
      axis.iv = f.getInductionVar();
      axis.lower = f.getLowerBound();
      axis.upper = f.getUpperBound();
      axis.step = f.getStep();
      axis.unsignedCmp = f.getUnsignedCmp();
    } else {
      auto affineLoop = cast<affine::AffineForOp>(loop);
      axis.iv = affineLoop.getInductionVar();
      if (affineLoop.hasConstantLowerBound())
        axis.lower = b.getIndexAttr(affineLoop.getConstantLowerBound());
      if (affineLoop.hasConstantUpperBound())
        axis.upper = b.getIndexAttr(affineLoop.getConstantUpperBound());
      axis.step = b.getIndexAttr(affineLoop.getStepAsInt());
    }
    auto trips = cast<LoopLikeOpInterface>(loop).getStaticTripCount();
    if (trips && trips->getActiveBits() <= 63)
      axis.trips = trips->getZExtValue();
    kernel.domain.push_back(axis);
    auto body = loop->getRegion(0).front().without_terminator();
    if (!llvm::hasSingleElement(body))
      break;
    loop = &*body.begin();
  }
}

AffineMap inDomain(const AccessOperands &access, ArrayRef<KernelAxis> axes) {
  SmallVector<AffineExpr> indices;
  MLIRContext *context = access.buffer.getContext();
  for (Value index : access.indices) {
    if (!index.getType().isIndex())
      return {};
    if (auto c = getConstantIntValue(index)) {
      indices.push_back(getAffineConstantExpr(*c, context));
      continue;
    }
    auto it = llvm::find_if(axes, [&](auto &axis) { return axis.iv == index; });
    if (it == axes.end())
      return {};
    indices.push_back(getAffineDimExpr(it - axes.begin(), context));
  }
  if (!access.map)
    return AffineMap::get(axes.size(), 0, indices, context);
  auto values = ArrayRef(indices);
  return access.map.replaceDimsAndSymbols(
      values.take_front(access.map.getNumDims()),
      values.drop_front(access.map.getNumDims()), axes.size(), 0);
}
} // namespace

KernelDescription describeKernel(Operation *source) {
  KernelDescription kernel;
  kernel.source = source;
  Region &body = source->getRegion(0);
  llvm::SetVector<Value> captured;
  getUsedValuesDefinedAbove(body, captured);
  kernel.captured = captured.takeVector();
  auto mapped = dyn_cast<linalg::LinalgOp>(source);
  if (mapped)
    describeMappedOperands(mapped, kernel);
  else
    describeBand(source, kernel);

  // Resolve internal views at the boundary, in first-access order. Keep
  // local temporaries and global lookups inside the payload.
  llvm::SetVector<Value> inputs, outputs;
  body.walk([&](Operation *op) {
    // An assertion can trap, but it does not observe or update a destination
    // buffer. It still prevents pure-payload duplication and motion.
    if (isa<cf::AssertOp>(op))
      return;
    auto memory = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memory) {
      kernel.unknownEffects |=
          !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
      return;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    memory.getEffects(effects);
    for (const auto &effect : effects) {
      bool reads = isa<MemoryEffects::Read>(effect.getEffect());
      bool writes = isa<MemoryEffects::Write>(effect.getEffect());
      Value value = effect.getValue();
      // A private object allocated by each payload invocation has a new
      // storage generation. Preserve its accesses without inventing an
      // unknown effect on the kernel's boundary.
      if (value &&
          isa<MemoryEffects::Allocate, MemoryEffects::Free>(
              effect.getEffect()) &&
          isFreshAllocation(value) &&
          source->isAncestor(value.getDefiningOp()) &&
          isPrivateAllocation(value, source))
        continue;
      if ((!reads && !writes) || !value ||
          !isa<BaseMemRefType>(value.getType())) {
        kernel.unknownEffects = true;
        continue;
      }
      AffineMap map;
      if (auto relation = getAccessOperands(op);
          relation && relation->buffer == value)
        map = inDomain(*relation, kernel.domain);
      kernel.accesses.push_back({op, value, map, reads, writes});
      if (mapped)
        continue;
      SmallVector<Value> bases;
      if (!collectUnderlyingMemRefs(value, bases, &body))
        kernel.unknownEffects = true;
      for (Value base : bases)
        if (!source->isAncestor(base.getParentRegion()->getParentOp()))
          (writes ? outputs : inputs).insert(base);
    }
  });
  if (!mapped) {
    inputs.remove_if([&](Value value) { return outputs.contains(value); });
    kernel.inputs = inputs.takeVector();
    kernel.outputs = outputs.takeVector();
  }
  return kernel;
}

} // namespace mlir::dhir
