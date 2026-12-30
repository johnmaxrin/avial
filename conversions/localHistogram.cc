#include "conversions/localHistogram.h"

#include "analysis/localExecution.h"
#include "conversions/reductionLowering.h"
#include "conversions/runtimeMemoryGuards.h"
#include "includes/dhirOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::dhir {
namespace {
// A private row accumulates one cyclic class of iterations. The final
// serial fold includes the node's seed once, outside the parallel region.
// Redirects all memref load and store operations referencing `hist` within
// `body` to row `tile` of the privatized buffer `histPriv`, prepending `tile`
// to the index coordinates.
static void redirectHistToPrivateRow(mlir::RewriterBase &rewriter,
                                     mlir::Block *body, mlir::Value hist,
                                     mlir::Value histPriv, mlir::Value tile) {
  llvm::SmallVector<mlir::memref::LoadOp> loads;
  llvm::SmallVector<mlir::memref::StoreOp> stores;
  body->walk([&](mlir::Operation *nop) {
    if (auto ld = mlir::dyn_cast<mlir::memref::LoadOp>(nop)) {
      if (ld.getMemRef() == hist)
        loads.push_back(ld);
    } else if (auto st = mlir::dyn_cast<mlir::memref::StoreOp>(nop)) {
      if (st.getMemRef() == hist)
        stores.push_back(st);
    }
  });
  for (auto ld : loads) {
    rewriter.setInsertionPoint(ld);
    llvm::SmallVector<mlir::Value> idx;
    idx.push_back(tile);
    idx.append(ld.getIndices().begin(), ld.getIndices().end());
    auto nl = rewriter.create<mlir::memref::LoadOp>(ld.getLoc(), histPriv, idx);
    rewriter.replaceOp(ld, nl.getResult());
  }
  for (auto st : stores) {
    rewriter.setInsertionPoint(st);
    llvm::SmallVector<mlir::Value> idx;
    idx.push_back(tile);
    idx.append(st.getIndices().begin(), st.getIndices().end());
    rewriter.create<mlir::memref::StoreOp>(st.getLoc(), st.getValueToStore(),
                                           histPriv, idx);
    rewriter.eraseOp(st);
  }
}

// Privatizes each independent reduction target with its own identity and
// combiner.
static void
tileHistogramScatterLoop(mlir::RewriterBase &rewriter, mlir::scf::ForOp loop,
                         ArrayRef<IntegerReductionTarget> reductions,
                         int64_t tiles) {
  auto loc = loop.getLoc();
  rewriter.setInsertionPoint(loop);
  SmallVector<Value> privateBuffers;
  for (const auto &target : reductions) {
    auto type = cast<MemRefType>(target.buffer.getType());
    SmallVector<int64_t> shape{tiles};
    shape.append(type.getShape().begin(), type.getShape().end());
    SmallVector<Value> dynamic;
    for (int64_t dim = 0; dim < type.getRank(); ++dim)
      if (type.isDynamicDim(dim))
        dynamic.push_back(
            rewriter.create<memref::DimOp>(loc, target.buffer, dim));
    Value buffer = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(shape, type.getElementType()), dynamic);
    buffer.getDefiningOp()->setAttr("dhir.local_histogram_private",
                                    rewriter.getUnitAttr());
    mlir::dhir::fillReductionIdentity(rewriter, loc, buffer, target.kind);
    privateBuffers.push_back(buffer);
  }
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value count = rewriter.create<arith::ConstantIndexOp>(loc, tiles);
  auto parallel = rewriter.create<scf::ParallelOp>(
      loc, ValueRange{zero}, ValueRange{count}, ValueRange{one}, ValueRange{});
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(parallel.getBody());
    Value tile = parallel.getInductionVars()[0];
    // The enclosing guard reserves an entire tile count at both bounds.
    Value start = arith::AddIOp::create(rewriter, loc, loop.getLowerBound(),
                                        tile, arith::IntegerOverflowFlags::nsw);
    auto inner =
        rewriter.create<scf::ForOp>(loc, start, loop.getUpperBound(), count);
    rewriter.setInsertionPointToStart(inner.getBody());
    IRMapping mapping;
    mapping.map(loop.getInductionVar(), inner.getInductionVar());
    for (auto &op : loop.getBody()->without_terminator())
      rewriter.clone(op, mapping);
    for (auto [target, buffer] : llvm::zip(reductions, privateBuffers))
      redirectHistToPrivateRow(rewriter, inner.getBody(), target.buffer, buffer,
                               tile);
  }
  auto merge = rewriter.create<scf::ForOp>(loc, zero, count, one);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(merge.getBody());
    for (auto [target, buffer] : llvm::zip(reductions, privateBuffers))
      mlir::dhir::combineReductionBuffers(rewriter, loc, target.buffer, buffer,
                                          target.kind,
                                          ValueRange{merge.getInductionVar()});
  }
  for (Value buffer : privateBuffers)
    rewriter.create<memref::DeallocOp>(loc, buffer);
  rewriter.eraseOp(loop);
}

void emitPrivateUpdates(IRRewriter &rewriter, PrivateUpdatePlan &plan) {
  auto loop = plan.loop;
  Location loc = loop.getLoc();
  rewriter.setInsertionPoint(loop);
  RuntimeMemoryGuards guard(rewriter, loc);
  // The last step and the starting offset of every cyclic class must fit.
  guard.require(guard.cmp(arith::CmpIPredicate::sge,
                          guard.i64(loop.getLowerBound()), guard.zero));
  Value last =
      arith::ConstantIntOp::create(rewriter, loc, INT64_MAX - plan.tiles, 64);
  for (Value bound : {loop.getLowerBound(), loop.getUpperBound()})
    guard.require(guard.cmp(arith::CmpIPredicate::sle, guard.i64(bound), last));

  Value scratch = guard.zero;
  for (const auto &target : plan.reductions) {
    auto type = cast<MemRefType>(target.buffer.getType());
    int64_t bytes = type.getElementType().getIntOrFloatBitWidth() / 8;
    Value footprint =
        arith::ConstantIntOp::create(rewriter, loc, plan.tiles * bytes, 64);
    for (int64_t d = 0; d < type.getRank(); ++d) {
      Value size = memref::DimOp::create(rewriter, loc, target.buffer, d);
      footprint = guard.mul(footprint, guard.i64(size));
    }
    scratch = guard.add(scratch, footprint);
  }
  Value limit =
      arith::ConstantIntOp::create(rewriter, loc, plan.scratchLimit, 64);
  guard.require(guard.cmp(arith::CmpIPredicate::ule, scratch, limit));
  auto branch = scf::IfOp::create(rewriter, loc, guard.valid, true);
  branch->setAttr("dhir.local_histogram_guard", rewriter.getUnitAttr());
  rewriter.setInsertionPointToStart(branch.elseBlock());
  rewriter.clone(*loop);
  rewriter.setInsertionPointToStart(branch.thenBlock());
  auto update = cast<scf::ForOp>(rewriter.clone(*loop));
  tileHistogramScatterLoop(rewriter, update, plan.reductions, plan.tiles);
  rewriter.eraseOp(loop);
}
} // namespace

void materializeLocalHistograms(ModuleOp module, int64_t minimumWork) {
  IRRewriter rewriter(module.getContext());
  module.walk([&](TaskOp task) {
    auto plans = planPrivateUpdates(task, minimumWork);
    for (auto &plan : plans)
      emitPrivateUpdates(rewriter, plan);
  });
}
} // namespace mlir::dhir
