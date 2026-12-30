#include "conversions/affineToDhir.h"
#include "conversions/cpuLoops.h"
#include "conversions/entryGuard.h"
#include "mlir/Dialect/MPI/IR/MPI.h"

#include "analysis/affineBandAnalysis.h"
#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/bodyWrites.h"
#include "analysis/collectiveControl.h"
#include "analysis/depGraph.h"
#include "analysis/kernelDescription.h"
#include "analysis/kernelPlacement.h"
#include "analysis/polyhedralAnalysis.h"
#include "analysis/reduction.h"
#include "analysis/scheduleObservations.h"
#include "analysis/shardPartition.h"
#include "conversions/linalgToDhir.h"
#include "conversions/projectedLoop.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/memrefLayout.h"
#include "includes/taskBuilder.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"

#include <optional>
#include <string>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CONVERTAFFINETODHIRPASS
#include "dialect/Passes.h.inc"

namespace {
struct Selection {
  ArrayRef<TargetDeviceSpecAttr> devices;
  const KernelPolicy &policy;
  bool printBands, hostOnly;
  int64_t repId, convergeId = 1;

  // Selection runs on a clone. Keep only locations and text across rewrites,
  // and report the committed decisions once the entire module verifies.
  SmallVector<Diagnostic> diagnostics = {};

  Diagnostic &
  fallback(Operation *op, StringRef reason,
           KernelPlacement::Execution execution = KernelPlacement::Ordered) {
    StringRef outcome = execution == KernelPlacement::NodeZero
                            ? "logical node 0"
                            : "ordered execution";
    auto &diag =
        diagnostics.emplace_back(op->getLoc(), DiagnosticSeverity::Warning);
    diag << "DHIR distribution fallback to " << outcome;
    if (auto scope = dyn_cast<func::FuncOp>(op))
      diag << " for transformed loops in @" << scope.getName();
    else {
      diag << " for '" << op->getName() << "'";
      if (auto func = op->getParentOfType<func::FuncOp>())
        diag << " in @" << func.getName();
      else if (auto schedule = op->getParentOfType<ScheduleOp>())
        diag << " in @" << schedule.getScheduleName();
    }
    return diag << " (" << reason << ")";
  }

  void recordPlacements(const KernelPlacements &placements,
                        bool retryMapped = false) {
    if (devices.size() <= 1)
      return;
    for (auto &[op, p] : placements) {
      // On a failed entry guard only the loops are final. Mapped kernels
      // are replanned against their now-ordered producers.
      if (retryMapped && isa<linalg::LinalgOp>(op))
        continue;
      if (retryMapped && p.becomesTasks()) {
        fallback(op, "argument disjointness cannot be checked safely");
        continue;
      }
      if (p.fallbackReason.empty() || p.execution == KernelPlacement::Split ||
          p.execution == KernelPlacement::EveryNode)
        continue;
      auto &diag = fallback(op, p.fallbackReason, p.execution);
      if (p.unavailableInput)
        diag.attachNote(p.unavailableInput.getLoc())
            << "required buffer is defined here";
    }
  }

  static void guardExtents(affine::AffineForOp root,
                           ArrayRef<affine::AffineForOp> loops,
                           const DenseSet<Operation *> &advanced) {
    OpBuilder b(root);
    auto loc = root.getLoc();
    Value fits;
    for (auto loop : loops) {
      if (!advanced.contains(loop))
        continue;
      Value iv = loop.getInductionVar(), upper;
      ArrayPartitioningAnalysis partition(loop, iv);
      auto io = describeKernel(loop);
      for (Value out : io.outputs) {
        auto axis = partition.analyzeArray(out).writes.axis;
        if (!axis || coversPartitionInterval(iv, out, *axis) ||
            !canCheckExtent(loop, out))
          continue;
        if (!upper) {
          upper = affine::AffineApplyOp::create(b, loc, loop.getUpperBoundMap(),
                                                loop.getUpperBoundOperands());
          // Use the checked SSA result itself after lowering and reload.
          loop.setUpperBound(
              {upper},
              AffineMap::get(0, 1, b.getAffineSymbolExpr(0), b.getContext()));
        }
        Value dim = memref::DimOp::create(b, loc, out, *axis);
        Value test = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle,
                                           upper, dim);
        fits =
            fits ? arith::AndIOp::create(b, loc, fits, test).getResult() : test;
      }
    }
    if (!fits)
      return;
    auto branch = scf::IfOp::create(b, loc, fits, true);
    b.setInsertionPoint(branch.elseYield());
    b.clone(*root);
    root->moveBefore(branch.thenYield());
  }

  struct UnsplitLoop {
    Operation *loop;
    std::string reason;
    bool remark = false;
    SmallVector<std::pair<Location, std::string>, 0> notes = {};
  };

  // Dependence and extent proofs belong to each candidate. A serial sibling
  // stays at its source position and is visible to the version planner.
  static SmallVector<affine::AffineForOp>
  getInnerLoopsToSplit(affine::AffineForOp loop,
                       SmallVectorImpl<UnsplitLoop> &unsplit, bool hostOnly,
                       DenseSet<Operation *> &axes) {
    SmallVector<affine::AffineForOp> selected;
    for (Operation &op : loop.getBody()->without_terminator()) {
      auto inner = dyn_cast<affine::AffineForOp>(op);
      if (!inner) {
        collectNestedLoops(&op, unsplit);
        continue;
      }
      if (!hasUniformDistributionDomain(inner) ||
          !hasSupportedScalarSources(inner)) {
        unsplit.push_back(
            {inner, "its domain or scalar sources may differ between ranks"});
        continue;
      }
      auto check = checkSplit(inner);
      if (!check.canSplit) {
        if (!hostOnly || check.carriesDependence || !canShardAxis(inner)) {
          unsplit.push_back({inner, std::move(check.reason), check.noWork});
          continue;
        }
        axes.insert(inner);
      }
      selected.push_back(inner);
    }
    return selected;
  }
  // Moves `loop` into a new op of type OpTy (dhir.replicate or dhir.converge)
  // that lists the buffers it reads and writes, and sets its attribute `idName`
  // to `id`.
  template <typename OpTy>
  static OpTy wrapLoop(affine::AffineForOp loop, StringRef idName, int64_t id,
                       const KernelDescription &insouts) {
    OpBuilder builder(loop);
    auto wrapper =
        builder.create<OpTy>(loop.getLoc(), insouts.inputs, insouts.outputs);
    wrapper->setAttr(idName, builder.getI64IntegerAttr(id));
    Block *block = builder.createBlock(&wrapper.getBodyRegion());
    loop->moveBefore(block, block->end());
    builder.setInsertionPointToEnd(block);
    builder.create<YieldOp>(builder.getUnknownLoc());
    return wrapper;
  }

  Diagnostic &reportUnsplit(Operation *loop, const Twine &reason) {
    return diagnostics.emplace_back(loop->getLoc(), DiagnosticSeverity::Remark)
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
        unsplit.push_back({op,
                           "it is an affine.parallel, and only an "
                           "affine.for can be split",
                           true});
        return WalkResult::skip();
      }
      if (!isa<affine::AffineForOp>(op))
        return WalkResult::advance();
      if (!skipBlock || op->getBlock() != skipBlock)
        unsplit.push_back({op,
                           "it is inside another op or in a later block of "
                           "the function",
                           true});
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

  LogicalResult mappedOnly(Operation *scope) {
    auto placements = placeKernels(scope, devices, LoopRecipes{}, policy);
    if (failed(placements))
      return failure();
    SmallVector<Value> writes;
    for (auto &[op, p] : *placements)
      if (p.becomesTasks() && (p.dim >= 0 || p.kernel.sideWrites))
        llvm::append_range(writes, p.kernel.outputs);
    if (devices.size() > 1 && !writes.empty() && isa<func::FuncOp>(scope))
      guardArgumentAliases(scope, false, {}, writes);
    recordPlacements(*placements);
    IRRewriter rw(scope->getContext());
    for (auto &[op, p] : *placements)
      if (p.becomesTasks() &&
          failed(materializeMapped(p, devices, repId++, rw)))
        return failure();
    return success();
  }

  // Fission and interchange can survive even when placement leaves the
  // rewritten loops serial. Preserve their proof obligations with the source.
  struct Reordering {
    OwningOpRef<func::FuncOp> original;
    GuardPairs pairs;
  };

  LogicalResult convertFunction(func::FuncOp func, const IRMapping &scratch,
                                Reordering &reordering) {
    // The joint pipeline has a loop partition stage. Preserve mapped-only
    // entry points, which stop at tasks without running lower-replicate.
    if (policy.mapped && hostOnly) {
      IRRewriter rw(func.getContext());
      for (auto op : llvm::make_early_inc_range(
               func.front().getOps<linalg::GenericOp>())) {
        if (!canExposeIntegerFold(describeKernel(op)))
          continue;
        // Keep the original operation until the re-imported body proves
        // the same trip count and exact private update with legal guards.
        auto *previous = op->getPrevNode();
        rw.setInsertionPoint(op);
        auto loops = linalg::linalgOpToLoops(rw, op);
        bool valid = false;
        if (succeeded(loops) && loops->size() == 1) {
          auto loop = cast<scf::ForOp>(loops->front());
          auto proof = planScfLoop(loop, /*allowGuards=*/true);
          valid = proof && proof->hasReduction &&
                  getConstantIntValue(loop.getLowerBound()) == 0 &&
                  getConstantIntValue(loop.getUpperBound()) ==
                      op.getStaticLoopRanges().front();
        }
        if (valid)
          rw.eraseOp(op);
        else
          while (op->getPrevNode() != previous)
            rw.eraseOp(op->getPrevNode());
      }
    }
    struct TimeLoop {
      affine::AffineForOp loop;
      SmallVector<affine::AffineForOp> inner;
    };
    foldLoopBounds(func);
    SmallVector<UnsplitLoop> unsplitLoops;
    collectNestedLoops(func, unsplitLoops, &func.getBody().front());
    SmallVector<affine::AffineForOp> toReplicate;
    SmallVector<TimeLoop> timeLoops;
    struct Band {
      SmallVector<affine::AffineForOp> loops;
      SmallVector<unsigned> permutation;
      bool guarded;
    };
    SmallVector<Band> bands;
    bool singleCPU = devices.size() == 1 && hostOnly;
    bool needsLayoutGuard = false;
    DenseSet<Operation *> axes;
    for (auto loop : func.getBody().front().getOps<affine::AffineForOp>()) {
      if (!hasUniformDistributionDomain(loop)) {
        unsplitLoops.push_back({loop, "its domain may differ between ranks"});
        continue;
      }
      hoistGlobals(loop);
      lookThroughCasts(loop);
      if (hostOnly && policy.mapped && repeatedPointwiseUpdate(loop))
        continue;
      SplitCheck check = checkSplit(loop, singleCPU);
      // An unsupported operation can keep the outer loop ordered while
      // independent children still have a valid scalar source proof.
      bool supported = hasSupportedScalarSources(loop);
      if (!supported && !check.carriesDependence) {
        unsplitLoops.push_back(
            {loop, "its scalar sources may differ between ranks"});
        continue;
      }
      if (supported && hostOnly && !check.canSplit &&
          (isIntegerScatter(loop) ||
           (!check.carriesDependence && canShardAxis(loop)))) {
        axes.insert(loop);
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
              // The band was analyzed on the scratch clone. The vote must
              // name the corresponding arguments of the live function.
              for (auto [a, b] : plan.runtimeDisjoint)
                reordering.pairs.emplace_back(
                    func.getArgument(cast<BlockArgument>(a).getArgNumber()),
                    func.getArgument(cast<BlockArgument>(b).getArgNumber()));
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
        inner = getInnerLoopsToSplit(loop, unsplit, hostOnly, axes);
      if (inner.empty()) {
        unsplitLoops.push_back({loop, std::move(check.reason), check.noWork});
        for (auto &child : unsplit)
          unsplitLoops.back().notes.emplace_back(child.loop->getLoc(),
                                                 std::move(child.reason));
        continue;
      }
      llvm::append_range(unsplitLoops, unsplit);
      timeLoops.push_back({loop, std::move(inner)});
    }

    if (!toReplicate.empty() && devices.size() != 1) {
      for (Operation &op : llvm::reverse(func.front().without_terminator())) {
        if (!hasUnresolvedRead(&op))
          continue;
        llvm::erase_if(toReplicate, [&](affine::AffineForOp loop) {
          if (axes.contains(loop) || !loop->isBeforeInBlock(&op))
            return false;
          unsplitLoops.push_back({loop, "a later read has unknown storage"});
          return true;
        });
        break;
      }
    }
    // Preserve the source before applying the first transformed band. All
    // subsequent facts, including maps of unchanged siblings, are read from
    // this same tentative revision.
    if (!reordering.original && needsLayoutGuard && !bands.empty())
      reordering.original = func.clone();
    auto original = *reordering.original;
    for (auto &band : bands) {
      unsigned root = affine::permuteLoops(band.loops, band.permutation);
      if (printBands)
        llvm::errs() << "Interchanged affine band (" << band.loops.size()
                     << " loops)"
                     << (band.guarded ? " with rank-agreed alias guard" : "")
                     << "\n";
      toReplicate.push_back(band.loops[root]);
    }
    LoopRecipes recipes;
    // Multi-step reuse also applies to a copy that feeds a neighboring
    // window on the next iteration. Select it by the shared field, never
    // by adjacency to an operation with a different payload.
    DenseSet<Value> windowInputs;
    for (auto &time : timeLoops)
      for (auto loop : time.inner) {
        ArrayPartitioningAnalysis access(loop, loop.getInductionVar());
        for (Value input : describeKernel(loop).inputs) {
          auto info = access.analyzeArray(input);
          if (info.haloLeft || info.haloRight)
            windowInputs.insert(input);
        }
      }
    auto consider = [&](affine::AffineForOp loop) {
      bool rows = !axes.contains(loop);
      bool stencil = hostOnly && loop->getParentOfType<affine::AffineForOp>() &&
                     hasHalo(loop);
      // A stencil needs explicit axes only if its own slab, including the
      // tail, is proved. Independent siblings keep their own rounding mode.
      bool feedsWindow =
          llvm::any_of(describeKernel(loop).outputs,
                       [&](Value v) { return windowInputs.contains(v); });
      if (rows && hostOnly && (stencil || feedsWindow) &&
          loop.getStepAsInt() == 1 &&
          llvm::all_of(describeKernel(loop).outputs, [&](Value v) {
            auto type = dyn_cast<MemRefType>(v.getType());
            return supportsPartitionTransfer(type) &&
                   type.getLayout().isIdentity() &&
                   (coversPartitionInterval(loop.getInductionVar(), v, 0) ||
                    canCheckExtent(loop, v));
          }))
        axes.insert(loop);
      recipes[loop] = {rows, axes.contains(loop),
                       !rows && isIntegerScatter(loop),
                       axes.contains(loop) && stencil};
    };
    for (auto loop : toReplicate)
      consider(loop);
    for (auto &time : timeLoops)
      for (auto loop : time.inner)
        consider(loop);
    ScfCandidates candidates;
    ScfRejections rejected;
    if (!devices.empty())
      candidates = describeScfLoops(func, recipes, hostOnly, rejected);
    KernelPolicy selectionPolicy = policy;
    selectionPolicy.projectLoops = true;
    auto result = placeKernels(func, devices, recipes, selectionPolicy);
    if (failed(result))
      return failure();
    auto &placements = *result;
    auto selected = [&](Operation *op) {
      auto it = placements.find(op);
      return it != placements.end() && it->second.becomesTasks() &&
             !it->second.projectedLoop;
    };
    llvm::erase_if(candidates,
                   [&](const auto &c) { return !selected(c.loop); });
    llvm::erase_if(toReplicate, [&](auto loop) { return !selected(loop); });
    for (auto &time : timeLoops)
      llvm::erase_if(time.inner, [&](auto loop) { return !selected(loop); });
    llvm::erase_if(timeLoops, [](auto &time) { return time.inner.empty(); });

    SmallVector<Value> writes;
    bool entry = original || !toReplicate.empty() || !timeLoops.empty();
    for (auto &[op, p] : placements) {
      if (!p.becomesTasks())
        continue;
      if (p.projectedLoop || (isa<linalg::LinalgOp>(op) && devices.size() > 1 &&
                              (p.dim >= 0 || p.kernel.sideWrites)))
        entry = true;
      llvm::append_range(writes, p.kernel.outputs);
    }
    bool retry =
        entry && guardArgumentAliases(func, needsLayoutGuard || bool(original),
                                      original, writes, reordering.pairs) ==
                     AliasDecision::Unsupported;
    if (retry && original) {
      // No operation in the transformed body survives the rollback.
      if (devices.size() > 1)
        fallback(func, "argument disjointness cannot be checked safely");
      func.getBody().takeBody(original.getBody());
      return policy.mapped ? mappedOnly(func) : success();
    }
    recordPlacements(placements, retry);
    for (const UnsplitLoop &loop : unsplitLoops) {
      if (placements.contains(loop.loop))
        continue; // A projected band superseded the ordinary loop proof.
      auto &diag = loop.remark || devices.size() <= 1
                       ? reportUnsplit(loop.loop, loop.reason)
                       : fallback(loop.loop, loop.reason);
      for (const auto &[loc, reason] : loop.notes)
        diag.attachNote(loc)
            << "this loop inside it is not split either: " << reason;
    }
    // Do not diagnose a failed outer SCF cut if an inner computation was
    // selected, or a failed inner cut covered by a projected band.
    if (!rejected.empty())
      for (auto &[op, p] : placements) {
        for (auto *parent = op; parent != func; parent = parent->getParentOp())
          rejected.erase(parent);
        if (p.projectedLoop)
          op->walk([&](scf::ForOp loop) { rejected.erase(loop); });
      }
    if (retry) {
      // Removing a loop producer invalidates its consumers' supply proofs.
      // Start from the still intact body so mapped users see the ordered
      // writes and cannot consume a rank-local temporary as a shared input.
      reportScfRejections(func, rejected);
      return policy.mapped ? mappedOnly(func) : success();
    }
    // Save all ordered arms before rewriting any sibling inside them.
    for (auto &time : timeLoops)
      guardExtents(time.loop, time.inner, axes);
    for (auto loop : toReplicate)
      guardExtents(loop, {loop}, axes);
    materializeScf(func, candidates, placements, repId);
    auto replicate = [&](affine::AffineForOp loop) {
      const auto &p = placements.find(loop)->second;
      auto rep = wrapLoop<ReplicateOp>(loop, "replicateID", repId++,
                                       describeKernel(loop));
      auto unit = UnitAttr::get(loop.getContext());
      rep->setAttr("dhir.infer_delivery", unit);
      if (p.axes)
        rep->setAttr("dhir.partition_axes", unit);
      if (p.execution == KernelPlacement::NodeZero)
        rep->setAttr("dhir.node_zero", unit);
      if (p.stencil)
        rep->setAttr("pattern", StringAttr::get(loop.getContext(), "stencil"));
    };
    for (auto loop : toReplicate)
      replicate(loop);
    for (auto &time : timeLoops) {
      auto boundary = describeKernel(time.loop);
      auto observe = convergenceObservations(boundary, placements);
      auto region =
          wrapLoop<ConvergeOp>(time.loop, "ConvergeID", convergeId++, boundary);
      if (llvm::is_contained(observe, false))
        region->setAttr("dhir.observe_exit",
                        DenseBoolArrayAttr::get(func.getContext(), observe));
      else
        region->setAttr("dhir.observe_exit", UnitAttr::get(func.getContext()));
      for (auto loop : time.inner)
        replicate(loop);
    }
    IRRewriter rw(func.getContext());
    for (auto &[op, p] : placements) {
      if (!p.becomesTasks())
        continue;
      if (p.projectedLoop) {
        if (failed(materializeProjectedLoop(p, devices, repId++, rw)))
          return failure();
      } else if (isa<linalg::LinalgOp>(op) &&
                 failed(materializeMapped(p, devices, repId++, rw)))
        return failure();
    }
    if (hostOnly)
      distributeSCCs(func, repId,
                     policy.messageWork
                         ? policy.messageWork
                         : ConvertLinalgToDhirPassOptions().minWork,
                     rejected);
    reportScfRejections(func, rejected);
    return success();
  }

  void reportScfRejections(func::FuncOp func, const ScfRejections &rejected) {
    if (devices.size() > 1 && !rejected.empty())
      func.walk<WalkOrder::PreOrder>([&](scf::ForOp loop) {
        auto it = rejected.find(loop);
        if (it == rejected.end())
          return WalkResult::advance();
        fallback(loop, it->second);
        return WalkResult::skip();
      });
  }

  LogicalResult run(ModuleOp module, PrepareBands prepare) {
    SymbolTableCollection symbolTables;
    SymbolUserMap users(symbolTables, module);
    IRMapping scratch;
    OwningOpRef<ModuleOp> copy;
    DenseMap<Operation *, Reordering> reorderings;
    auto entry = [&](func::FuncOp f) {
      return !f.isDeclaration() && f.getBody().hasOneBlock() &&
             !f.getNumResults() && users.useEmpty(f);
    };
    bool raise = false;
    if (prepare && hostOnly) {
      for (auto func : module.getOps<func::FuncOp>()) {
        if (!entry(func) || func.front().getOps<affine::AffineForOp>().empty())
          continue;
        raise = true;
        OwningOpRef<func::FuncOp> original(func.clone());
        GuardPairs pairs = splitCpuOutputs(func);
        if (!pairs.empty())
          reorderings[func] = {std::move(original), std::move(pairs)};
      }
    }
    if (raise) {
      copy = cast<ModuleOp>(module->clone(scratch));
      if (failed(prepare(*copy)))
        return failure();
    }
    for (auto func : module.getOps<func::FuncOp>()) {
      if (func.isDeclaration())
        continue;
      if (entry(func)) {
        if (prepare) {
          if (failed(convertFunction(func, scratch, reorderings[func])))
            return failure();
        } else if (failed(mappedOnly(func)))
          return failure();
      } else if (prepare) {
        SmallVector<UnsplitLoop> loops;
        collectNestedLoops(func, loops);
        for (const UnsplitLoop &loop : loops) {
          if (!users.useEmpty(func))
            reportUnsplit(loop.loop,
                          "the module itself uses '" + func.getName() +
                              "', and only a function that is called from "
                              "outside it can be split into tasks");
          else
            reportUnsplit(loop.loop, loop.reason);
        }
      }
    }
    if (policy.mapped)
      for (auto scope : module.getOps<ScheduleOp>())
        if (failed(mappedOnly(scope)))
          return failure();
    return success();
  }
};
} // namespace

LogicalResult selectSourceKernels(ModuleOp module, const KernelPolicy &policy,
                                  PrepareBands prepare, bool printBands) {
  if (policy.messageWork < 0)
    return module.emitError()
           << "convert-linalg-to-dhir: min-work (distribute-min-work of the "
              "pipeline) must not be negative, but is "
           << policy.messageWork;
  SmallVector<TargetDeviceSpecAttr> devices;
  if (policy.mapped || module->hasAttr(kTargetDevicesAttrName)) {
    auto found = getTargetDevices(module);
    if (failed(found))
      return failure();
    devices = std::move(*found);
  }
  if (policy.mapped &&
      module
          .walk([](linalg::LinalgOp op) {
            if (llvm::any_of(op->getOperandTypes(),
                             llvm::IsaPred<TensorType>)) {
              op->emitError(
                  "linalg-to-dhir requires bufferized (memref) linalg ops");
              return WalkResult::interrupt();
            }
            return WalkResult::advance();
          })
          .wasInterrupted())
    return failure();
  bool hostOnly = !devices.empty() && llvm::none_of(devices, deviceHasGpus);
  Selection selection{devices, policy, printBands, hostOnly, nextRepId(module)};
  OwningOpRef<ModuleOp> trial(cast<ModuleOp>(module->clone()));
  if (failed(selection.run(*trial, prepare)) || failed(verify(*trial)))
    return failure();
  module.getBodyRegion().takeBody(trial->getBodyRegion());
  for (auto &diag : selection.diagnostics)
    module.getContext()->getDiagEngine().emit(std::move(diag));
  return success();
}

namespace {
struct ConvertAffineToDhirPass
    : public mlir::dhir::impl::ConvertAffineToDhirPassBase<
          ConvertAffineToDhirPass> {
  using ConvertAffineToDhirPassBase::ConvertAffineToDhirPassBase;
  void runOnOperation() override {
    auto prepare = [&](ModuleOp copy) {
      OpBuilder::atBlockEnd(getOperation().getBody())
          .insert(copy.getOperation());
      OpPassManager preparation(ModuleOp::getOperationName());
      preparation.addNestedPass<func::FuncOp>(
          affine::createRaiseMemrefToAffine());
      auto result = runPipeline(preparation, copy);
      copy->remove();
      return result;
    };
    KernelPolicy policy{includeMapped, profitability, printDistribution,
                        minWork};
    if (failed(
            selectSourceKernels(getOperation(), policy, prepare, printBands)))
      signalPassFailure();
  }
};
} // namespace
} // namespace dhir
} // namespace mlir
