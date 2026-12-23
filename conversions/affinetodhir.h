#pragma once
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/PatternMatch.h"

#include "includes/dhirDialect.h"
#include "includes/dhirTypes.h"

#include "mlir/Transforms/DialectConversion.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/Passes.h"

#include "llvm/Support/Casting.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"
#include "includes/memrefLayout.h"
#include "includes/utils.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/Builders.h"

#include "mlir/Conversion/Passes.h"

#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/depGraph.h"
#include "analysis/insoutAnalysis.h"
#include "analysis/linalgPartition.h"
#include "analysis/polyhedralAnalysis.h"

#include <string>

using namespace mlir;
using namespace dhir;

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CONVERTAFFINETODHIRPASS

#include "dialect/Passes.h.inc"

struct ConvertAffineToDhirPass
    : public mlir::dhir::impl::ConvertAffineToDhirPassBase<
          ConvertAffineToDhirPass> {
  using ConvertAffineToDhirPassBase::ConvertAffineToDhirPassBase;

  // Why a loop cannot be split over the nodes, if it cannot.
  struct SplitCheck {
    bool canSplit = false;
    // Whether iterations of the loop may depend on each other through memory.
    // If so, it may still be worth splitting the loops inside it. Not set for a
    // loop with iter_args, which is rejected first.
    bool carriesDependence = false;
    std::string reason;
  };

  // A loop can be split if its iterations are independent and each writes only
  // the row its index picks, of every buffer it writes: then the rows between
  // a node's first and last iteration are all it has to send, and no other
  // node writes them.
  static SplitCheck checkSplit(affine::AffineForOp loop) {
    SplitCheck check;
    auto cannot = [&](const Twine &reason) {
      check.reason = reason.str();
      return check;
    };
    if (loop.getNumResults() != 0)
      return cannot("it carries values (iter_args)");

    SmallVector<BufferAccess> accesses;
    if (Operation *unknown = collectBufferAccesses(loop, accesses)) {
      check.carriesDependence = true;
      return cannot("what '" + unknown->getName().getStringRef() +
                    "' reads and writes cannot be analysed");
    }
    if (const BufferAccess *access = findCarriedDependence(loop, accesses)) {
      check.carriesDependence = true;
      return cannot("its iterations may depend on each other through what '" +
                    access->op->getName().getStringRef() + "' writes");
    }

    if (!loop.hasConstantBounds())
      return cannot("its bounds are not constant");
    int64_t lb = loop.getConstantLowerBound();
    int64_t ub = loop.getConstantUpperBound();
    int64_t step = loop.getStepAsInt();
    if (ub <= lb)
      return cannot("it has no iterations");
    int64_t lastRow = lb + (ub - lb - 1) / step * step;

    Value iv = loop.getInductionVar();
    bool writes = false;
    for (const BufferAccess &access : accesses) {
      if (!access.isWrite)
        continue;
      writes = true;
      if (access.row != iv)
        return cannot("it writes a buffer whose first subscript is not the "
                      "loop's index alone");
      if (lb < 0 || !hasRow(iv, lastRow, access.memref, accesses))
        return cannot("its index may leave the bounds of a buffer it writes");
      if (getContiguity(cast<MemRefType>(access.memref.getType())) ==
          Contiguity::NonContiguous)
        return cannot("it writes a buffer that is not contiguous in memory, "
                      "whose rows MPI cannot send");
      // Such a buffer cannot be sliced, and dhir-to-mpi takes a subview for
      // the slice a task writes.
      if (access.memref.getDefiningOp<memref::SubViewOp>() &&
          !usesOnlyRow(loop, access.memref, iv))
        return cannot("it uses more than its own rows of a memref.subview it "
                      "writes");
    }
    if (!writes)
      return cannot("it writes no buffer");
    check.canSplit = true;
    return check;
  }

  struct UnsplitLoop {
    affine::AffineForOp loop;
    std::string reason;
  };

  // The loops directly inside `loop`, a loop whose iterations run one after
  // another, to split in each of its iterations. dhir-to-mpi emits a loop's
  // tasks together, so no op with memory effects may come between them: of
  // several such groups of loops, this is the largest. The others go to
  // `unsplit`.
  static SmallVector<affine::AffineForOp>
  getInnerLoopsToSplit(affine::AffineForOp loop,
                       SmallVectorImpl<UnsplitLoop> &unsplit) {
    SmallVector<affine::AffineForOp> best, group, splittable;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto inner = dyn_cast<affine::AffineForOp>(op)) {
        SplitCheck check = checkSplit(inner);
        if (check.canSplit) {
          splittable.push_back(inner);
          group.push_back(inner);
          if (group.size() > best.size())
            best = group;
          continue;
        }
        unsplit.push_back({inner, std::move(check.reason)});
      }
      SmallVector<Value> reads, writes;
      bool touchesUnknown = false;
      if (collectMemoryEffects(&op, reads, writes, touchesUnknown))
        group.clear();
    }
    for (affine::AffineForOp inner : splittable)
      if (!llvm::is_contained(best, inner))
        unsplit.push_back({inner, "other ops come between it and the loops "
                                  "beside it that are split"});
    return best;
  }

  // Moves `loop` into a new op of type OpTy (dhir.replicate or dhir.converge)
  // that lists the buffers it reads and writes, and sets its attribute `idName`
  // to `id`.
  template <typename OpTy>
  static void wrapLoop(affine::AffineForOp loop, StringRef idName, int64_t id) {
    auto insouts = InsOutsAnalysis::getInsandOut(loop);
    OpBuilder builder(loop);
    auto wrapper = builder.create<OpTy>(loop.getLoc(), insouts[0], insouts[1]);
    wrapper->setAttr(idName, builder.getI64IntegerAttr(id));
    Block *block = builder.createBlock(&wrapper.getBodyRegion());
    loop->moveBefore(block, block->end());
    builder.setInsertionPointToEnd(block);
    builder.create<YieldOp>(builder.getUnknownLoc());
  }

  static void reportUnsplit(Operation *loop, const Twine &reason) {
    // Not loop->emitRemark(), which would print the loop as well.
    mlir::emitRemark(loop->getLoc())
        << "affine-to-dhir: every node runs this whole loop: " << reason;
  }

  // Reports the outermost affine loops that convertFunction does not look at.
  static void reportNestedLoops(func::FuncOp func) {
    func.walk<WalkOrder::PreOrder>([&](Operation *op) {
      // The body of a dhir.replicate in the input is split later.
      if (isa_and_nonnull<DhirDialect>(op->getDialect()))
        return WalkResult::skip();
      if (isa<affine::AffineParallelOp>(op)) {
        reportUnsplit(op, "it is an affine.parallel, and only an affine.for "
                          "can be split");
        return WalkResult::skip();
      }
      if (!isa<affine::AffineForOp>(op))
        return WalkResult::advance();
      if (op->getBlock() != &func.getBody().front())
        reportUnsplit(op, "it is inside another op or in a later block of the "
                          "function");
      return WalkResult::skip();
    });
  }

  // Makes the loads and stores in `loop` name the buffer a memref.cast takes
  // and not its result. Later passes fold these casts, and the store in a
  // dhir.replicate must keep naming one of its `writes`.
  static void lookThroughCasts(affine::AffineForOp loop) {
    loop.walk([](Operation *op) {
      Value stored;
      if (auto store = dyn_cast<affine::AffineStoreOp>(op))
        stored = store.getValueToStore();
      else if (auto store = dyn_cast<memref::StoreOp>(op))
        stored = store.getValueToStore();
      else if (!isa<affine::AffineLoadOp, memref::LoadOp>(op))
        return;
      while (succeeded(memref::foldMemRefCast(op, stored)))
        ;
    });
  }

  // Names the mutable globals that `loop` uses outside it, once each. The
  // dhir.replicate then lists them, so that they are copied to a GPU, whose
  // kernel would otherwise get a global of its own. A constant one is no
  // problem: its value is part of the kernel.
  static void hoistGlobals(affine::AffineForOp loop) {
    llvm::DenseMap<Attribute, Value> hoisted;
    SmallVector<memref::GetGlobalOp> gets;
    loop.walk([&](memref::GetGlobalOp get) { gets.push_back(get); });
    for (memref::GetGlobalOp get : gets) {
      auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
          get, get.getNameAttr());
      if (!global || global.getConstant())
        continue;
      auto [it, isFirst] =
          hoisted.try_emplace(get.getNameAttr(), get.getResult());
      if (isFirst) {
        get->moveBefore(loop);
        continue;
      }
      get.replaceAllUsesWith(it->second);
      get.erase();
    }
  }

  static bool hasLinalgTasks(Operation *op) {
    return op
        ->walk([](linalg::LinalgOp linalgOp) {
          return becomesLinalgTasks(linalgOp) ? WalkResult::interrupt()
                                              : WalkResult::advance();
        })
        .wasInterrupted();
  }

  // Splits what it can of the function's loops. A loop that is not split runs
  // as it is on every node, which leaves all of them with the same data.
  static void convertFunction(func::FuncOp func, int64_t &repId,
                              int64_t &convergeId) {
    struct TimeLoop {
      affine::AffineForOp loop;
      SmallVector<affine::AffineForOp> inner;
      SmallVector<UnsplitLoop> unsplit;
      std::string reason;
    };
    reportNestedLoops(func);
    SmallVector<affine::AffineForOp> toReplicate;
    SmallVector<TimeLoop> timeLoops;
    // Counts the linalg ops that linalg-to-dhir makes tasks of as well.
    int numLoops = 0;
    for (Operation &op : func.getBody().front()) {
      auto loop = dyn_cast<affine::AffineForOp>(op);
      if (loop || isa<scf::ForOp>(op) ||
          isa_and_nonnull<DhirDialect>(op.getDialect()) || hasLinalgTasks(&op))
        ++numLoops;
      if (!loop)
        continue;
      hoistGlobals(loop);
      lookThroughCasts(loop);
      SplitCheck check = checkSplit(loop);
      if (check.canSplit) {
        toReplicate.push_back(loop);
        continue;
      }
      // Inner loops are split only if this loop carries a dependence.
      // Otherwise, splitting them would mostly send the same buffer once per
      // iteration, which costs more than it saves.
      SmallVector<affine::AffineForOp> inner;
      SmallVector<UnsplitLoop> unsplit;
      if (check.carriesDependence)
        inner = getInnerLoopsToSplit(loop, unsplit);
      if (inner.empty())
        reportUnsplit(loop, check.reason);
      else
        timeLoops.push_back({loop, std::move(inner), std::move(unsplit),
                             std::move(check.reason)});
    }

    for (affine::AffineForOp loop : toReplicate)
      wrapLoop<ReplicateOp>(loop, "replicateID", repId++);

    for (TimeLoop &timeLoop : timeLoops) {
      // dhir-to-mpi emits all of a function's tasks in one loop.
      if (numLoops != 1) {
        reportUnsplit(timeLoop.loop,
                      timeLoop.reason +
                          "; the loops inside it could be split only if it "
                          "were the function's only loop");
        continue;
      }
      for (UnsplitLoop &unsplit : timeLoop.unsplit)
        reportUnsplit(unsplit.loop, unsplit.reason);
      for (affine::AffineForOp loop : timeLoop.inner)
        wrapLoop<ReplicateOp>(loop, "replicateID", repId++);
      wrapLoop<ConvergeOp>(timeLoop.loop, "ConvergeID", convergeId++);
    }
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // The input may hold DHIR ops with IDs of their own.
    int64_t repId = nextRepId(module);
    int64_t convergeId = 1;
    module.walk([&](func::FuncOp func) {
      if (!func.isDeclaration())
        convertFunction(func, repId, convergeId);
    });
  }
};
} // namespace dhir
} // namespace mlir
