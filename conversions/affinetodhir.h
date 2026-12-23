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

    // The first and the last row, if they are known.
    bool constantBounds = loop.hasConstantBounds();
    int64_t firstRow = 0, lastRow = 0;
    if (constantBounds) {
      firstRow = loop.getConstantLowerBound();
      int64_t ub = loop.getConstantUpperBound();
      int64_t step = loop.getStepAsInt();
      if (ub <= firstRow)
        return cannot("it has no iterations");
      lastRow = firstRow + (ub - firstRow - 1) / step * step;
    }

    Value iv = loop.getInductionVar();
    bool writes = false;
    for (const BufferAccess &access : accesses) {
      if (!access.isWrite)
        continue;
      writes = true;
      if (access.row != iv)
        return cannot("it writes a buffer whose first subscript is not the "
                      "loop's index alone");
      if (constantBounds &&
          (firstRow < 0 || !hasRow(iv, lastRow, access.memref, accesses)))
        return cannot("its index may leave the bounds of a buffer it writes");
      Contiguity contiguity =
          getContiguity(cast<MemRefType>(access.memref.getType()));
      if (contiguity == Contiguity::NonContiguous)
        return cannot("it writes a buffer that is not contiguous in memory, "
                      "whose rows MPI cannot send");
      // Such a loop often runs over a view of the first %n rows and %m columns
      // of a buffer, which has gaps unless %m is all of them. The program would
      // stop when it sends the rows.
      if (!constantBounds && contiguity == Contiguity::Unknown)
        return cannot("its bounds are not constant and it writes a buffer that "
                      "may not be contiguous in memory");
      // Such a buffer cannot be sliced, and dhir-to-mpi takes a subview for
      // the slice a task writes.
      if (access.memref.getDefiningOp<memref::SubViewOp>() &&
          !usesOnlyRow(loop, access.memref, iv))
        return cannot("it uses more than its own rows of a memref.subview it "
                      "writes");
      // The rows of a node are then known only at run time as well, which
      // dhir-lower-replicate can express only as a slice.
      if (!constantBounds && !usesOnlyRow(loop, access.memref, iv))
        return cannot("its bounds are not constant and it uses more than its "
                      "own rows of a buffer it writes");
    }
    if (!writes)
      return cannot("it writes no buffer");
    check.canSplit = true;
    return check;
  }

  struct UnsplitLoop {
    Operation *loop;
    std::string reason;
  };

  // The loops directly inside `loop`, a loop whose iterations run one after
  // another, to split in each of its iterations. dhir-to-mpi emits a loop's
  // tasks together, so no other op with memory effects may come between them,
  // nor between them and the linalg ops that linalg-to-dhir makes tasks of: of
  // several such groups of loops, this is the largest. The others, and the
  // loops inside other ops, go to `unsplit`.
  static SmallVector<affine::AffineForOp>
  getInnerLoopsToSplit(affine::AffineForOp loop,
                       SmallVectorImpl<UnsplitLoop> &unsplit) {
    // The ops of the body with memory effects, in program order.
    SmallVector<Operation *> ops;
    llvm::DenseSet<Operation *> splittable;
    std::optional<size_t> firstLinalg, lastLinalg;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto inner = dyn_cast<affine::AffineForOp>(op)) {
        SplitCheck check = checkSplit(inner);
        if (check.canSplit)
          splittable.insert(inner);
        else
          unsplit.push_back({inner, std::move(check.reason)});
      } else {
        collectNestedLoops(&op, unsplit);
      }
      SmallVector<Value> reads, writes;
      bool touchesUnknown = false;
      if (!collectMemoryEffects(&op, reads, writes, touchesUnknown))
        continue;
      if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
          linalgOp && becomesLinalgTasks(linalgOp)) {
        lastLinalg = ops.size();
        if (!firstLinalg)
          firstLinalg = lastLinalg;
      }
      ops.push_back(&op);
    }

    // The largest range of `ops` that are all splittable, such that only linalg
    // tasks come between it and the linalg tasks.
    size_t bestBegin = 0, bestEnd = 0;
    for (size_t begin = 0; begin < ops.size(); ++begin) {
      size_t end = begin;
      while (end < ops.size() && splittable.contains(ops[end]))
        ++end;
      if (end - begin <= bestEnd - bestBegin)
        continue;
      bool nextToLinalg = true;
      if (firstLinalg)
        for (size_t i = std::min(begin, *firstLinalg);
             i < std::max(end, *lastLinalg + 1); ++i) {
          auto linalgOp = dyn_cast<linalg::LinalgOp>(ops[i]);
          nextToLinalg &= (i >= begin && i < end) ||
                          (linalgOp && becomesLinalgTasks(linalgOp));
        }
      if (nextToLinalg)
        std::tie(bestBegin, bestEnd) = std::pair(begin, end);
    }

    SmallVector<affine::AffineForOp> best;
    for (auto [index, op] : llvm::enumerate(ops)) {
      if (index >= bestBegin && index < bestEnd)
        best.push_back(cast<affine::AffineForOp>(op));
      else if (splittable.contains(op))
        unsplit.push_back({op, "other ops come between it and the loops or "
                               "linalg ops beside it that become tasks"});
    }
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

  static InFlightDiagnostic reportUnsplit(Operation *loop,
                                          const Twine &reason) {
    // Not loop->emitRemark(), which would print the loop as well.
    return mlir::emitRemark(loop->getLoc())
           << "affine-to-dhir: every node runs this whole loop: " << reason;
  }

  // Adds the outermost affine loops in `root`, or `root` itself, to `unsplit`:
  // no loop inside another op is split. `skipBlock`, if any, is a block whose
  // own affine.for ops are looked at elsewhere.
  static void collectNestedLoops(Operation *root,
                                 SmallVectorImpl<UnsplitLoop> &unsplit,
                                 Block *skipBlock = nullptr) {
    root->walk<WalkOrder::PreOrder>([&](Operation *op) {
      // The body of a dhir.replicate in the input is split later.
      if (isa_and_nonnull<DhirDialect>(op->getDialect()))
        return WalkResult::skip();
      if (isa<affine::AffineParallelOp>(op)) {
        unsplit.push_back({op, "it is an affine.parallel, and only an "
                               "affine.for can be split"});
        return WalkResult::skip();
      }
      if (!isa<affine::AffineForOp>(op))
        return WalkResult::advance();
      if (!skipBlock || op->getBlock() != skipBlock)
        unsplit.push_back({op, "it is inside another op or in a later block of "
                               "the function"});
      return WalkResult::skip();
    });
  }

  // Makes the bounds of the loops in `func` constant where they are given by
  // arith.constant ops. Once affine is lowered, the two look the same to
  // dhir-lower-replicate, so checkSplit must not tell them apart either.
  static void foldLoopBounds(func::FuncOp func) {
    func.walk([](affine::AffineForOp loop) {
      SmallVector<OpFoldResult> results;
      (void)loop->fold(results);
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

  // Splits what it can of the function's loops. A loop that is not split runs
  // as it is on every node, which leaves all of them with the same data.
  static void convertFunction(func::FuncOp func, int64_t &repId,
                              int64_t &convergeId) {
    struct TimeLoop {
      affine::AffineForOp loop;
      SmallVector<affine::AffineForOp> inner;
    };
    foldLoopBounds(func);
    SmallVector<UnsplitLoop> nested;
    collectNestedLoops(func, nested, &func.getBody().front());
    for (const UnsplitLoop &loop : nested)
      reportUnsplit(loop.loop, loop.reason);
    SmallVector<affine::AffineForOp> toReplicate;
    SmallVector<TimeLoop> timeLoops;
    for (auto loop : func.getBody().front().getOps<affine::AffineForOp>()) {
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
      if (inner.empty()) {
        InFlightDiagnostic remark = reportUnsplit(loop, check.reason);
        for (const UnsplitLoop &innerLoop : unsplit)
          remark.attachNote(innerLoop.loop->getLoc())
              << "this loop inside it is not split either: "
              << innerLoop.reason;
        continue;
      }
      for (const UnsplitLoop &innerLoop : unsplit)
        reportUnsplit(innerLoop.loop, innerLoop.reason);
      timeLoops.push_back({loop, std::move(inner)});
    }

    for (affine::AffineForOp loop : toReplicate)
      wrapLoop<ReplicateOp>(loop, "replicateID", repId++);

    for (TimeLoop &timeLoop : timeLoops) {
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
    SymbolTableCollection symbolTables;
    SymbolUserMap users(symbolTables, module);
    module.walk([&](func::FuncOp func) {
      if (func.isDeclaration())
        return;
      if (users.useEmpty(func)) {
        convertFunction(func, repId, convergeId);
        return;
      }
      // convert-std-to-dhir would make a dhir.schedule of it, which no op can
      // call.
      SmallVector<UnsplitLoop> loops;
      collectNestedLoops(func, loops);
      for (const UnsplitLoop &loop : loops)
        reportUnsplit(loop.loop, "the module itself uses '" + func.getName() +
                                     "', and only a function that is called "
                                     "from outside it can be split into tasks");
    });
  }
};
} // namespace dhir
} // namespace mlir
