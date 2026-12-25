#include "mlir/Dialect/MPI/IR/MPI.h"
#include "conversions/affineToDhir.h"
#include "conversions/cpuLoops.h"

#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/affineBandAnalysis.h"
#include "analysis/bodyWrites.h"
#include "includes/clusterConfig.h"
#include "analysis/depGraph.h"
#include "analysis/collectiveControl.h"
#include "analysis/shardPartition.h"
#include "analysis/reduction.h"
#include "analysis/insoutAnalysis.h"
#include "analysis/linalgPartition.h"
#include "analysis/polyhedralAnalysis.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/memrefLayout.h"
#include "includes/taskBuilder.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"

#include <optional>
#include <string>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CONVERTAFFINETODHIRPASS
#include "dialect/Passes.h.inc"

namespace {
static bool cpuTarget(func::FuncOp func) {
  auto devices = func->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  return !devices || llvm::none_of(devices, [](Attribute device) {
    return deviceHasGpus(cast<TargetDeviceSpecAttr>(device));
  });
}

static bool eligibleCpuEntry(func::FuncOp func) {
  return !func.isDeclaration() && func.getBody().hasOneBlock() &&
         func.getNumResults() == 0 &&
         !func.walk([](Operation *op) {
                return isa<linalg::LinalgOp>(op) ||
                               isa_and_nonnull<DhirDialect>(op->getDialect())
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted();
}

static bool hasHalo(affine::AffineForOp loop) {
  ArrayPartitioningAnalysis analysis(loop, loop.getInductionVar());
  auto operands = InsOutsAnalysis::getInsandOut(loop);
  for (auto v : operands.front()) {
    auto a = analysis.analyzeArray(v);
    if (a.haloLeft || a.haloRight)
      return true;
  }
  return false;
}

// Histogram loops often use affine reads and data-dependent memref stores.
// The lowered SCF form must also pass the exact scatter check.
static bool isIntegerScatter(affine::AffineForOp loop) {
  if (loop.getStepAsInt() != 1 || loop.getNumRegionIterArgs() ||
      loop.getInductionVar().use_empty())
    return false;
  AliasAnalysis aliases(loop->getParentOp());
  bool seen = false;
  auto check = loop.walk([&](Operation *op) {
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      seen = true;
      if (!supportsPartitionTransfer(store.getMemRefType()) ||
          !matchIntegerReduction(store, &aliases))
        return WalkResult::interrupt();
    } else if (!isa<affine::AffineForOp, affine::AffineLoadOp, memref::LoadOp,
                    scf::IfOp, scf::WhileOp>(op) &&
               !isMemoryEffectFree(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return seen && !check.wasInterrupted();
}

enum class AliasDecision { Independent, Guarded, Unsupported };

// Snapshot the ordered computation before introducing any parallelism.
static AliasDecision guardArgumentAliases(func::FuncOp func,
                                          bool requireLayoutGuard,
                                          func::FuncOp original) {
  using D = AliasDecision;
  if (!func.getBody().hasOneBlock() || func.getNumResults() != 0)
    return D::Unsupported;
  // Never copy a supplied task or communication into an ordered arm. A
  // top-level user replicate with a plain captured loop can instead be
  // expanded to its original loop in that arm.
  if (func.walk([&](Operation *op) {
            if (auto rep = dyn_cast<ReplicateOp>(op)) {
              if (rep->getBlock() != &func.front() ||
                  rep.getRegion().front().getNumArguments())
                return WalkResult::interrupt();
              return WalkResult::advance();
            }
            if (isa<YieldOp>(op) && isa<ReplicateOp>(op->getParentOp()))
              return WalkResult::advance();
            return isa_and_nonnull<DhirDialect>(op->getDialect()) ||
                           op->getName().getDialectNamespace() == "mpi"
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted())
    return D::Unsupported;

  SmallVector<Value> args;
  for (auto arg : func.getArguments())
    if (isa<BaseMemRefType>(arg.getType()) && !arg.use_empty())
      args.push_back(arg);
  if (args.size() < 2)
    return requireLayoutGuard ? D::Unsupported : D::Independent;

  DenseSet<Value> written;
  bool unknown = false;
  Block &entry = func.front();
  for (Operation &op : entry.without_terminator()) {
    SmallVector<Value> reads, writes;
    // Serial copies and scalar stores already execute on every rank. Only
    // distributed writers can make an alias stale or carry a recurrence.
    if (!isa<affine::AffineForOp, scf::ForOp, linalg::LinalgOp, ReplicateOp>(
            op))
      continue;
    collectMemoryEffects(&op, reads, writes, unknown);
    for (Value value : writes) {
      SmallVector<Value> bases;
      if (!collectUnderlyingMemRefs(value, bases))
        unknown = true;
      written.insert(bases.begin(), bases.end());
    }
  }

  SmallVector<Value> pairs;
  for (auto [i, a] : llvm::enumerate(args))
    for (Value b : ArrayRef<Value>(args).drop_front(i + 1)) {
      if (!unknown && !written.contains(a) && !written.contains(b))
        continue;
      if (!supportsRuntimeDisjointLayout(a) ||
          !supportsRuntimeDisjointLayout(b))
        return D::Unsupported;
      pairs.push_back(a);
      pairs.push_back(b);
    }
  if (pairs.empty())
    return requireLayoutGuard ? D::Unsupported : D::Independent;

  // An arbitrary reinterpretation need not lie inside the descriptor used
  // for the span check. Do not justify a split using that check.
  if (func.walk(
              [](memref::ReinterpretCastOp) { return WalkResult::interrupt(); })
          .wasInterrupted())
    return D::Unsupported;

  OpBuilder builder(&entry.front());
  auto branch = DisjointOp::create(builder, func.getLoc(), pairs);
  for (Region &region : branch->getRegions()) {
    builder.createBlock(&region);
    YieldOp::create(builder, func.getLoc());
  }
  IRMapping fallback;
  builder.setInsertionPoint(branch.getOrdered().front().getTerminator());
  if (original) {
    fallback.map(original.getArguments(), func.getArguments());
    for (Operation &op : original.front().without_terminator())
      builder.clone(op, fallback);
  }
  for (Operation &op : llvm::make_early_inc_range(
           llvm::make_range(std::next(branch->getIterator()),
                            entry.getTerminator()->getIterator()))) {
    if (!original) {
      if (auto rep = dyn_cast<ReplicateOp>(op)) {
        for (auto &child : rep.getRegion().front().without_terminator())
          builder.clone(child, fallback);
      } else
        builder.clone(op, fallback);
    }
    op.moveBefore(branch.getDistributed().front().getTerminator());
  }
  return D::Guarded;
}

struct ConvertAffineToDhirPass
    : public mlir::dhir::impl::ConvertAffineToDhirPassBase<
          ConvertAffineToDhirPass> {
  using ConvertAffineToDhirPassBase::ConvertAffineToDhirPassBase;

  // Why a loop cannot be split over the nodes, if it cannot.
  struct SplitCheck {
    bool canSplit = false;
    bool needsLayoutGuard = false;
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
  static SplitCheck checkSplit(affine::AffineForOp loop,
                               bool singleCPU = false) {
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

    if (loop.getStepAsInt() <= 0)
      return cannot("its step is not positive");
    bool constantBounds = loop.hasConstantBounds();
    if (constantBounds && loop.getConstantUpperBound() <= loop.getConstantLowerBound())
      return cannot("it has no iterations");

    Value iv = loop.getInductionVar();
    bool writes = false;
    for (const BufferAccess &access : accesses) {
      if (!access.isWrite)
        continue;
      writes = true;
      if (!access.usesRow(iv))
        return cannot("it writes a buffer whose first subscript is not the "
                      "loop's index alone");
      if (constantBounds && !coversPartitionInterval(iv, access.memref, 0))
        return cannot("its index may leave the bounds of a buffer it writes");
      Contiguity contiguity =
          getContiguity(cast<MemRefType>(access.memref.getType()));
      if (contiguity == Contiguity::NonContiguous)
        return cannot("it writes a buffer that is not contiguous in memory, "
                      "whose rows MPI cannot send");
      // Such a loop often runs over a view of the first %n rows and %m columns
      // of a buffer, which has gaps unless %m is all of them. The program would
      // stop when it sends the rows.
      if (!constantBounds && contiguity == Contiguity::Unknown) {
        // One CPU needs no MPI transfer. The entry span test still has
        // to prove a non-overlapping layout before we can thread stores.
        auto arg = dyn_cast<BlockArgument>(access.memref);
        if (!singleCPU || !arg || arg.getOwner() != loop->getBlock())
          return cannot(
              "its bounds are not constant and it writes a buffer that "
              "may not be contiguous in memory");
        check.needsLayoutGuard = true;
      }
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

  // A column or a triangular pivot may be transferable even when a
  // row-only view would change the meaning of reads in the same body.
  static bool canShardAxis(affine::AffineForOp loop) {
    if (loop.getNumResults() || loop.getStepAsInt() != 1 ||
        (loop.hasConstantLowerBound() && loop.getConstantLowerBound() < 0))
      return false;
    SmallVector<BufferAccess> accesses;
    if (collectBufferAccesses(loop, accesses) ||
        findCarriedDependence(loop, accesses))
      return false;
    Value iv = loop.getInductionVar();
    DenseMap<Value, int> axes;
    bool column = false;
    for (auto &access : accesses) {
      if (!access.isWrite)
        continue;
      auto type = cast<MemRefType>(access.memref.getType());
      auto addr = ArrayPartitioningAnalysis::getUnitStrideDimensionAndOffset(
          access.op, iv);
      if (!addr || addr->second != 0 || addr->first > 1 ||
          !supportsPartitionTransfer(type) || !type.getLayout().isIdentity() ||
          access.memref.getDefiningOp<memref::SubViewOp>())
        return false;
      for (Operation *p = access.op->getParentOp(); p != loop;
           p = p->getParentOp())
        if (!isa<affine::AffineForOp>(p))
          return false;
      auto [it, fresh] = axes.try_emplace(access.memref, addr->first);
      if (!fresh && it->second != addr->first)
        return false;
      column |= addr->first == 1;
    }
    if (axes.empty() || llvm::any_of(axes, [&](const auto &it) {
          return !coversPartitionInterval(iv, it.first, it.second);
        }))
      return false;
    // For a nested update, retain the existing row candidate for
    // write-only inner loops. A whole-buffer read needs the global IV.
    if (loop->getParentOfType<affine::AffineForOp>() &&
        llvm::none_of(accesses, [&](auto &a) {
          return !a.isWrite && axes.count(a.memref);
        }))
      return false;
    return column || !loop.hasConstantLowerBound();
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
                       SmallVectorImpl<UnsplitLoop> &unsplit, bool cpu,
                       DenseSet<Operation *> &advanced) {
    // The ops of the body with memory effects, in program order.
    SmallVector<Operation *> ops;
    llvm::DenseSet<Operation *> splittable;
    std::optional<size_t> firstLinalg, lastLinalg;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto inner = dyn_cast<affine::AffineForOp>(op)) {
        if (!hasUniformDistributionDomain(inner) ||
            !hasSupportedScalarSources(inner)) {
          unsplit.push_back(
              {inner, "its domain or scalar sources may differ between ranks"});
        } else {
          SplitCheck check = checkSplit(inner);
          if (check.canSplit)
            splittable.insert(inner);
          else if (cpu && !check.carriesDependence && canShardAxis(inner)) {
            splittable.insert(inner);
            advanced.insert(inner);
          } else
            unsplit.push_back({inner, std::move(check.reason)});
        }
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
  void convertFunction(func::FuncOp func, int64_t &repId, int64_t &convergeId,
                       const IRMapping &scratch, bool cpu,
                       func::FuncOp original) {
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
    struct Band {
      SmallVector<affine::AffineForOp> loops;
      SmallVector<unsigned> permutation;
      bool guarded;
    };
    SmallVector<Band> bands;
    auto devices = func->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
        kTargetDevicesAttrName);
    bool singleCPU = devices && devices.size() == 1 &&
                     !deviceHasGpus(cast<TargetDeviceSpecAttr>(devices[0]));
    bool needsLayoutGuard = false;
    DenseSet<Operation *> advanced;
    SmallVector<scf::ForOp> siblings;
    if (cpu && !func.front().getOps<affine::AffineForOp>().empty())
      siblings = collectScfSiblings(func);
    // Promoting direct rows to an advanced group removes runtime clamping.
    // Recheck that each ordinary output admits the entire unclamped slab.
    auto canPromoteRows = [&](affine::AffineForOp loop) {
      auto io = InsOutsAnalysis::getInsandOut(loop);
      return loop.getStepAsInt() == 1 && llvm::all_of(io[1], [&](Value out) {
        auto type = dyn_cast<MemRefType>(out.getType());
        return supportsPartitionTransfer(type) && type.getLayout().isIdentity() &&
          (advanced.contains(loop) || coversPartitionInterval(loop.getInductionVar(), out, 0));
      });
    };
    for (auto loop : func.getBody().front().getOps<affine::AffineForOp>()) {
      if (!hasUniformDistributionDomain(loop)) {
        reportUnsplit(loop, "its domain may differ between ranks");
        continue;
      }
      hoistGlobals(loop);
      lookThroughCasts(loop);
      SplitCheck check = checkSplit(loop, singleCPU);
      // An unsupported operation can keep the outer loop ordered while
      // independent children still have a valid scalar source proof.
      bool supported = hasSupportedScalarSources(loop);
      if (!supported && !check.carriesDependence) {
        reportUnsplit(loop, "its scalar sources may differ between ranks");
        continue;
      }
      if (supported && cpu && !check.canSplit &&
          (isIntegerScatter(loop) ||
           (!check.carriesDependence && canShardAxis(loop)))) {
        advanced.insert(loop);
        toReplicate.push_back(loop);
        continue;
      }
      if (supported && check.canSplit) {
        needsLayoutGuard |= check.needsLayoutGuard;
        toReplicate.push_back(loop);
        continue;
      }
      // Analyze raised accesses on the scratch copy. Only apply the
      // permutation to the original after preserving its ordered fallback.
      if (auto copy = scratch.lookupOrNull(loop.getOperation())) {
        auto plan = analyzeAffineBand(cast<affine::AffineForOp>(copy), true);
        if (plan.proof.isProven()) {
          SmallVector<affine::AffineForOp> original;
          affine::getPerfectlyNestedLoops(original, loop);
          bool entryPairs = llvm::all_of(plan.runtimeDisjoint, [&](auto pair) {
            auto entryArg = [&](Value v) {
              auto arg = dyn_cast<BlockArgument>(v);
              return arg && arg.getOwner() == copy->getBlock();
            };
            return entryArg(pair.first) && entryArg(pair.second);
          });
          if (entryPairs && original.size() == plan.loops.size()) {
            unsigned root = affine::permuteLoops(plan.loops, plan.permutation);
            if (hasUniformDistributionDomain(plan.loops[root]) &&
                hasSupportedScalarSources(plan.loops[root]) &&
                checkSplit(plan.loops[root]).canSplit) {
              bool guarded = !plan.runtimeDisjoint.empty();
              needsLayoutGuard |= guarded;
              bands.push_back(
                  {std::move(original), std::move(plan.permutation), guarded});
              continue;
            }
          }
        } else if (printBands) {
          llvm::errs() << "[affine-band] " << plan.proof.reason << " at "
                       << loop.getLoc() << "\n";
        }
      }
      // Inner loops are split only if this loop carries a dependence.
      // Otherwise, splitting them would mostly send the same buffer once per
      // iteration, which costs more than it saves.
      SmallVector<affine::AffineForOp> inner;
      SmallVector<UnsplitLoop> unsplit;
      if (check.carriesDependence)
        inner = getInnerLoopsToSplit(loop, unsplit, cpu, advanced);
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
      // A carried time loop has one recursive owner. If it also contains
      // a non-unit direct share, retain the direct loops and run the
      // incompatible column in source order on every rank.
      if (cpu && llvm::any_of(inner, [&](auto l) {
            return advanced.contains(l) || hasHalo(l);
          })) {
        if (llvm::all_of(inner, canPromoteRows))
          for (auto l : inner)
            advanced.insert(l);
        else
          llvm::erase_if(inner, [&](auto l) { return advanced.contains(l); });
      }
      if (!inner.empty())
        timeLoops.push_back({loop, std::move(inner)});
    }

    // Keep consecutive in-place rows together (MVT, product chains).
    // A scatter also cooperates with its immediately adjacent initializers.
    // A non-unit step or effectful separator always ends the group.
    if (cpu) {
      SmallVector<affine::AffineForOp> run;
      bool inPlace = true, scatter = false;
      auto finish = [&] {
        if (run.size() > 1 && (inPlace || scatter))
          for (auto l : run)
            advanced.insert(l);
        run.clear();
        inPlace = true;
        scatter = false;
      };
      for (Operation &op : func.front().without_terminator()) {
        auto l = dyn_cast<affine::AffineForOp>(op);
        if (!l || l.getStepAsInt() != 1 ||
            !llvm::is_contained(toReplicate, l)) {
          if (l || !isMemoryEffectFree(&op))
            finish();
          continue;
        }
        auto io = InsOutsAnalysis::getInsandOut(l);
        if (!canPromoteRows(l)) {
          finish();
          continue;
        }
        run.push_back(l);
        scatter |= advanced.contains(l) && isIntegerScatter(l);
        inPlace &= io[1].size() == 1 && l.walk([&](affine::AffineLoadOp ld) {
                                           return ld.getMemRef() == io[1][0]
                                                      ? WalkResult::interrupt()
                                                      : WalkResult::advance();
                                         }).wasInterrupted();
      }
      finish();
    }
    if ((original || !siblings.empty() || !toReplicate.empty() ||
         !timeLoops.empty() || !bands.empty()) &&
        (cpuTarget(func)
             ? guardArgumentAliases(func, needsLayoutGuard || original,
                                    original) == AliasDecision::Unsupported
             : needsLayoutGuard)) {
      for (auto &band : bands)
        reportUnsplit(band.loops.front(),
                      "argument disjointness cannot be checked safely");
      for (auto loop : toReplicate)
        reportUnsplit(loop, "argument disjointness cannot be checked safely");
      for (auto &time : timeLoops)
        reportUnsplit(time.loop,
                      "argument disjointness cannot be checked safely");
      if (original)
        func.getBody().takeBody(original.getBody());
      return;
    }
    for (auto &band : bands) {
      unsigned root = affine::permuteLoops(band.loops, band.permutation);
      if (printBands)
        llvm::errs() << "Interchanged affine band (" << band.loops.size()
                     << " loops)"
                     << (band.guarded ? " with rank-agreed alias guard" : "")
                     << "\n";
      toReplicate.push_back(band.loops[root]);
    }
    auto replicate = [&](affine::AffineForOp loop) {
      bool shard = advanced.contains(loop);
      bool stencil = shard && hasHalo(loop);
      wrapLoop<ReplicateOp>(loop, "replicateID", repId++);
      if (shard) {
        auto *rep = loop->getParentOp();
        rep->setAttr("dhir.cpu_shard", UnitAttr::get(loop.getContext()));
        if (stencil)
          rep->setAttr("pattern",
                       StringAttr::get(loop.getContext(), "stencil"));
      }
    };
    for (affine::AffineForOp loop : toReplicate)
      replicate(loop);

    for (auto sibling : siblings)
      wrapScfSibling(sibling, repId);

    for (TimeLoop &timeLoop : timeLoops) {
      for (affine::AffineForOp loop : timeLoop.inner)
        replicate(loop);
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
    IRMapping scratch, noBands;
    OwningOpRef<ModuleOp> copy;
    auto devices = module->getAttrOfType<ArrayAttr>(kTargetDevicesAttrName);
    bool cpu = devices && llvm::none_of(devices, [](Attribute attr) {
                 return deviceHasGpus(cast<TargetDeviceSpecAttr>(attr));
               });
    DenseMap<Operation *, OwningOpRef<func::FuncOp>> originals;
    if (cpu)
      for (auto func : module.getOps<func::FuncOp>()) {
        if (!eligibleCpuEntry(func) || !users.useEmpty(func))
          continue;
        if (func.front().getOps<affine::AffineForOp>().empty())
          selectCpuLoops(func, repId);
        else if (!func.walk([](affine::AffineForOp loop) {
                        return hasHalo(loop) ? WalkResult::interrupt()
                                             : WalkResult::advance();
                      })
                      .wasInterrupted()) {
          OwningOpRef<func::FuncOp> original(func.clone());
          if (splitCpuOutputs(func))
            originals.try_emplace(func, std::move(original));
        }
      }
    if (cpu && module
                   .walk([](affine::AffineForOp op) {
                     return isa<func::FuncOp>(op->getParentOp())
                                ? WalkResult::interrupt()
                                : WalkResult::advance();
                   })
                   .wasInterrupted()) {
      copy = cast<ModuleOp>(module->clone(scratch));
      OpBuilder::atBlockEnd(module.getBody()).insert(copy->getOperation());
      OpPassManager preparation(ModuleOp::getOperationName());
      preparation.addNestedPass<func::FuncOp>(
          affine::createRaiseMemrefToAffine());
      if (failed(runPipeline(preparation, copy->getOperation())))
        return signalPassFailure();
      copy->getOperation()->remove();
    }
    module.walk([&](func::FuncOp func) {
      if (func.isDeclaration())
        return;
      if (users.useEmpty(func)) {
        bool mixed =
            func.walk([](Operation *op) {
                  return isa<linalg::LinalgOp>(op) ||
                                 isa_and_nonnull<DhirDialect>(op->getDialect())
                             ? WalkResult::interrupt()
                             : WalkResult::advance();
                })
                .wasInterrupted();
        convertFunction(
            func, repId, convergeId, mixed ? noBands : scratch, cpu && !mixed,
            originals.count(func) ? *originals[func] : func::FuncOp());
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

} // namespace
} // namespace dhir
} // namespace mlir
