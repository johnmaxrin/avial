#include "conversions/projectedLoop.h"

#include "includes/taskBuilder.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::dhir {
namespace {
// Bind each access to its own view. Arithmetic in the payload, including the
// computation of a stored scalar, always observes the original global IV.
LogicalResult emitBody(RewriterBase &rw, const KernelPlacement &tiles,
                       ArrayRef<Value> views, int64_t start, int64_t end) {
  const auto &kernel = tiles.kernel;
  Location loc = kernel.source->getLoc();
  auto prefix = ArrayRef(kernel.domain).take_while([](auto &axis) {
    return axis.order == KernelAxis::Parallel;
  });
  auto constant = [&](int64_t n) -> Value {
    return arith::ConstantIndexOp::create(rw, loc, n);
  };
  SmallVector<Value> lower(prefix.size(), constant(0));
  SmallVector<Value> steps(prefix.size(), constant(1)), upper;
  for (auto [i, axis] : llvm::enumerate(prefix))
    upper.push_back(
        constant(int64_t(i) == tiles.dim ? end - start : axis.trips));
  auto band = scf::ParallelOp::create(rw, loc, lower, upper, steps);
  rw.setInsertionPointToStart(band.getBody());
  IRMapping mapping;
  for (auto [i, axis] : llvm::enumerate(prefix)) {
    Value iv = band.getInductionVars()[i];
    if (int64_t(i) == tiles.dim && start)
      iv = arith::AddIOp::create(rw, loc, iv, constant(start));
    mapping.map(axis.iv, iv);
  }
  // Keep the original recurrence and all operations before and after it.
  Value point = prefix.back().iv;
  for (Operation &op : point.getParentRegion()->front().without_terminator())
    rw.clone(op, mapping);

  SmallVector<Value> coordinates(band.getInductionVars());
  for (const KernelAxis &axis :
       ArrayRef(kernel.domain).drop_front(prefix.size()))
    coordinates.push_back(mapping.lookup(axis.iv));
  SmallVector<Value> global(coordinates);
  if (tiles.dim >= 0)
    global[tiles.dim] = mapping.lookup(kernel.domain[tiles.dim].iv);
  for (unsigned i = 0; i < kernel.operandCount; ++i) {
    const auto &access = kernel.accesses[i];
    Value view = views[i];
    auto bind = [&](Operation *site) -> LogicalResult {
      auto *copy = mapping.lookup(site);
      rw.setInsertionPoint(copy);
      auto &ivs =
          tiles.dim >= 0 && tiles.sliceDims[i] >= 0 ? coordinates : global;
      auto indices =
          affine::expandAffineMap(rw, copy->getLoc(), access.map, ivs);
      if (!indices)
        return copy->emitError("cannot expand a checked coordinate map");
      if (auto load = dyn_cast<memref::LoadOp>(copy)) {
        load.getMemrefMutable().set(view);
        load.getIndicesMutable().assign(*indices);
      } else if (auto store = dyn_cast<memref::StoreOp>(copy)) {
        store.getMemrefMutable().set(view);
        store.getIndicesMutable().assign(*indices);
      } else if (isa<affine::AffineLoadOp>(copy)) {
        rw.replaceOpWithNewOp<memref::LoadOp>(copy, view, *indices);
      } else {
        auto affineStore = cast<affine::AffineStoreOp>(copy);
        rw.replaceOpWithNewOp<memref::StoreOp>(
            copy, affineStore.getValueToStore(), view, *indices);
      }
      return success();
    };
    if (access.writes) {
      // Loads and stores of an output share one destination occurrence.
      for (Operation *site : access.value.getUsers())
        if (kernel.source->isProperAncestor(site) && failed(bind(site)))
          return failure();
    } else if (failed(bind(access.site)))
      return failure();
  }
  // A parallel IV is no longer an affine dimension. Preserve any uses of
  // affine.apply outside subscripts as ordinary index arithmetic as well.
  auto expanded = band.walk([&](affine::AffineApplyOp apply) {
    rw.setInsertionPoint(apply);
    auto values = affine::expandAffineMap(rw, apply.getLoc(), apply.getMap(),
                                          apply.getMapOperands());
    if (!values)
      return WalkResult::interrupt();
    rw.replaceOp(apply, *values);
    return WalkResult::advance();
  });
  return failure(expanded.wasInterrupted());
}
} // namespace

LogicalResult materializeProjectedLoop(const KernelPlacement &tiles,
                                       ArrayRef<TargetDeviceSpecAttr> devices,
                                       int64_t repId, RewriterBase &rw) {
  const auto &kernel = tiles.kernel;
  auto *source = kernel.source;
  auto loc = source->getLoc();
  auto build = [&](const DeviceChunk &chunk) -> LogicalResult {
    rw.setInsertionPoint(source);
    TaskSpec spec;
    spec.device = chunk.device;
    spec.outStart = chunk.start;
    spec.outEnd = chunk.end;
    spec.repId = rw.getI64IntegerAttr(repId);
    spec.name =
        tiles.dim < 0 ? "unpartitioned" : std::to_string(chunk.deviceIndex);
    spec.partitioned = tiles.dim >= 0;
    spec.bases = kernel.outputs;
    spec.delivery.assign(kernel.outputs.size(), OutputDelivery::Local);
    SmallVector<Value> views;
    for (auto [i, access] : llvm::enumerate(kernel.operands())) {
      Value view = access.value;
      if (tiles.dim >= 0 && tiles.sliceDims[i] >= 0) {
        int64_t size = chunk.end - chunk.start;
        if (size && llvm::AddOverflow(size, tiles.sliceExtra[i], size))
          return source->emitError("window extent exceeds the index range");
        auto slice = makeSliceAlongDim(rw, loc, view, tiles.sliceDims[i],
                                       chunk.start, size);
        if (failed(slice))
          return failure();
        view = *slice;
      }
      views.push_back(view);
      (access.writes ? spec.writes : spec.reads).push_back(view);
    }
    auto task = createTaskShell(rw, loc, spec);
    if (failed(task))
      return failure();
    if (!tiles.overwrites.empty())
      (*task)->setAttr("overwrittenOutputs",
                       rw.getDenseI64ArrayAttr(tiles.overwrites));
    rw.setInsertionPoint(task->getRegion().front().getTerminator());
    return emitBody(rw, tiles, views, chunk.start, chunk.end);
  };
  if (tiles.dim < 0) {
    if (failed(build({0, 0, devices.front(), 0})))
      return failure();
  } else {
    for (auto &chunk : tiles.chunks)
      if (failed(build(chunk)))
        return failure();
  }
  rw.eraseOp(source);
  return success();
}
} // namespace mlir::dhir
