#include "conversions/cpuLoops.h"
#include "analysis/opCost.h"
#include "conversions/linalgToDhir.h"

#include "analysis/accessDependence.h"
#include "analysis/collectiveControl.h"
#include "analysis/shardPartition.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "analysis/depGraph.h"
#include "analysis/insoutAnalysis.h"
#include "analysis/polyhedralAnalysis.h"
#include "analysis/sccDistribution.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include <set>
namespace mlir::dhir {
namespace {
struct CpuLoops {
  std::optional<ScfShardPlan> planScfLoop(scf::ForOp loop, bool allowGuards) {
    if (!hasUniformDistributionDomain(loop) || !hasSupportedScalarSources(loop))
      return std::nullopt;
    auto plan = analyzeScfShard(loop);
    if (!plan || (!allowGuards &&
                  (!plan->runtimeDisjoint.empty() || !plan->extents.empty())))
      return std::nullopt;
    for (auto [a, b] : plan->runtimeDisjoint)
      if (!supportsRuntimeDisjointMemRef(a, loop) ||
          !supportsRuntimeDisjointMemRef(b, loop))
        return std::nullopt;
    if (plan->hasReduction)
      llvm::errs() << "Exact integer reduction loop is independent\n";
    return plan;
  }

  bool
  isStencilLoop(Operation *loop, Value iv,
                const llvm::SmallVector<llvm::SmallVector<Value>> &insouts) {
    mlir::dhir::ArrayPartitioningAnalysis analysis(loop, iv);
    for (Value in : insouts[0]) {
      auto info = analysis.analyzeArray(in);
      if (info.haloLeft > 0 || info.haloRight > 0)
        return true;
    }
    for (Value out : insouts[1]) {
      auto info = analysis.analyzeArray(out);
      if (info.haloLeft > 0 || info.haloRight > 0)
        return true;
    }
    return false;
  }

  void wrapScfLoop(mlir::scf::ForOp loop, mlir::OpBuilder &builder,
                   int64_t &repId) {
    auto insouts = InsOutsAnalysis::getInsandOut(loop);
    bool isStencil = isStencilLoop(loop, loop.getInductionVar(), insouts);

    builder.setInsertionPoint(loop);
    auto replicateOp = builder.create<mlir::dhir::ReplicateOp>(
        loop.getLoc(), insouts[0], insouts[1]);
    replicateOp->setAttr("dhir.cpu_shard", builder.getUnitAttr());
    replicateOp->setAttr("replicateID", builder.getI64IntegerAttr(repId));
    replicateOp->setAttr(
        "pattern", builder.getStringAttr(isStencil ? "stencil" : "default"));

    mlir::Block *newBlock = builder.createBlock(&replicateOp.getBodyRegion());
    loop->moveBefore(newBlock, newBlock->end());
    builder.setInsertionPointToEnd(newBlock);
    builder.create<mlir::dhir::YieldOp>(builder.getUnknownLoc());
    llvm::errs() << "Wrapped SCF loop with ReplicateOp (replicateID=" << repId
                 << ")\n";
    ++repId;
  }

  // Group stores by backward slice. Shared pure ops may be cloned; DAGs or
  // shared expressions trigger the full dependence check below.
  bool splitRunByStores(
      llvm::ArrayRef<mlir::Operation *> run,
      llvm::SmallVectorImpl<llvm::SmallVector<mlir::Operation *>> &out,
      bool &needsFullProof) {
    bool extendedSlice = false;
    llvm::SmallVector<mlir::Operation *> stores;
    for (mlir::Operation *op : run)
      if (mlir::isa<mlir::affine::AffineStoreOp>(op))
        stores.push_back(op);
    if (stores.size() < 2)
      return false;

    llvm::SmallPtrSet<mlir::Operation *, 16> inRun(run.begin(), run.end());
    llvm::SmallPtrSet<mlir::Operation *, 16> claimed;
    llvm::SmallVector<llvm::SmallVector<mlir::Operation *>> groups;

    for (mlir::Operation *store : stores) {
      mlir::SetVector<mlir::Operation *> slice;
      mlir::BackwardSliceOptions options;
      options.inclusive = true;
      options.omitBlockArguments = true;
      options.filter = [&](mlir::Operation *op) { return inRun.contains(op); };
      if (mlir::failed(mlir::getBackwardSlice(store, &slice, options)))
        return false;
      for (mlir::Operation *op : slice) {
        if (!claimed.insert(op).second) {
          if (op->getNumRegions() || !mlir::isPure(op))
            return false;
          extendedSlice = true;
        }
        unsigned localUses = 0;
        for (auto &use : op->getUses())
          localUses += slice.contains(use.getOwner());
        extendedSlice |= localUses > 1;
      }

      llvm::SmallVector<mlir::Operation *> group;
      for (mlir::Operation *op : run)
        if (slice.contains(op))
          group.push_back(op);
      groups.push_back(std::move(group));
    }

    // Reject if any operation in the run is unassigned.
    for (mlir::Operation *op : run)
      if (!claimed.count(op))
        return false;

    needsFullProof |= extendedSlice;
    out.append(groups.begin(), groups.end());
    return true;
  }

  // Returns true if loop would already be partitioned as a ReplicateOp.
  bool alreadyReplicated(mlir::affine::AffineForOp loop) {
    if (loop.getNumRegionIterArgs() != 0)
      return false;
    if (loop.getInductionVar().use_empty())
      return false;
    SmallVector<BufferAccess> accesses;
    if (collectBufferAccesses(loop, accesses) ||
        findCarriedDependence(loop, accesses))
      return false;
    return llvm::all_of(accesses, [&](const BufferAccess &access) {
      return !access.isWrite || access.usesRow(loop.getInductionVar());
    });
  }

  // Returns the outermost enclosing affine.for considered by the classifier.
  mlir::affine::AffineForOp
  enclosingTopLevelAffineFor(mlir::affine::AffineForOp loop) {
    mlir::affine::AffineForOp top = loop;
    for (mlir::Operation *p = loop->getParentOp(); p; p = p->getParentOp()) {
      if (auto f = mlir::dyn_cast<mlir::affine::AffineForOp>(p))
        top = f;
      else if (mlir::isa<mlir::func::FuncOp>(p))
        return top;
      else
        return nullptr;
    }
    return nullptr;
  }

  // Attempts to fission outer into one loop per output group; records MayAlias
  // guards.
  bool tryDistributeOutputOwnedNest(
      mlir::affine::AffineForOp outer, bool canEmitMpiGuard,
      llvm::SmallVectorImpl<mlir::affine::AffineForOp> *createdOut = nullptr,
      llvm::SmallVectorImpl<std::pair<mlir::Value, mlir::Value>> *guardsOut =
          nullptr) {
    if (outer.getStepAsInt() != 1 || outer.getNumRegionIterArgs() != 0)
      return false;
    for (Operation *p = outer; p; p = p->getParentOp())
      if (p->hasAttr("dhir.serialReplicated"))
        return false;

    // Group body operations into nested loops and runs of non-loop ops.
    llvm::SmallVector<llvm::SmallVector<mlir::Operation *>> groups;
    llvm::SmallVector<mlir::Operation *> run;
    bool needsFullProof = false;
    auto flushRun = [&]() {
      if (run.empty())
        return;
      llvm::SmallVector<llvm::SmallVector<mlir::Operation *>> split;
      if (splitRunByStores(run, split, needsFullProof))
        groups.append(split.begin(), split.end());
      else
        groups.push_back(run);
      run.clear();
    };

    for (mlir::Operation &op : outer.getBody()->without_terminator()) {
      if (mlir::isa<mlir::affine::AffineForOp>(&op)) {
        flushRun();
        groups.push_back({&op});
        continue;
      }
      // Only reorder affine accesses and pure (non-trapping) ops.
      if (!mlir::isa<mlir::affine::AffineLoadOp, mlir::affine::AffineStoreOp>(
              &op) &&
          (op.getNumRegions() != 0 || !mlir::isPure(&op)))
        return false;
      run.push_back(&op);
    }
    flushRun();

    if (groups.size() < 2)
      return false;

    // Every group must contain at least one store.
    for (auto &group : groups) {
      bool stores = false;
      for (mlir::Operation *op : group)
        op->walk([&](mlir::affine::AffineStoreOp) { stores = true; });
      if (!stores)
        return false;
    }

    // Each group must contain every local SSA definition it uses;
    // shared pure ops are duplicated into each consuming group.
    llvm::SmallPtrSet<mlir::Operation *, 32> grouped;
    for (auto &group : groups)
      for (auto *op : group)
        op->walk([&](mlir::Operation *nested) { grouped.insert(nested); });
    for (auto &group : groups) {
      llvm::SmallPtrSet<mlir::Operation *, 32> local;
      for (auto *op : group)
        op->walk([&](mlir::Operation *nested) { local.insert(nested); });
      for (auto *op : local)
        for (mlir::Value value : op->getOperands())
          if (auto *def = value.getDefiningOp())
            if (grouped.contains(def) && !local.contains(def))
              return false;
    }

    // Track memref accesses and accessing groups.
    mlir::Value iv = outer.getInductionVar();
    llvm::MapVector<mlir::Value, llvm::SmallVector<mlir::Operation *>> accesses;
    llvm::DenseMap<mlir::Value, llvm::SmallDenseSet<unsigned, 4>> touchedBy;
    llvm::DenseSet<mlir::Value> written;
    SmallVector<SmallVector<Operation *>> memory(groups.size());
    bool unsupported = false;
    for (unsigned g = 0; g < groups.size(); ++g)
      for (mlir::Operation *op : groups[g])
        op->walk([&](mlir::Operation *nested) {
          auto access = getAccessOperands(nested);
          if (!access || !access->map) {
            // An unmodeled nested effect could connect any two groups.
            if (!isa<affine::AffineForOp>(nested) &&
                (nested->getNumRegions() || !isPure(nested)))
              unsupported = true;
            return;
          }
          Value m = access->buffer;
          memory[g].push_back(nested);
          accesses[m].push_back(nested);
          touchedBy[m].insert(g);
          if (access->writes)
            written.insert(m);
        });
    if (unsupported)
      return false;

    // Do not fission nests the classifier can already partition as a whole.
    mlir::affine::AffineForOp top = enclosingTopLevelAffineFor(outer);
    if (!top || alreadyReplicated(top))
      return false;

    // Reject definite aliases; defer unresolved cross-group MayAlias pairs to
    // runtime guards.
    mlir::AliasAnalysis aliases(outer->getParentOp());
    llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> neededGuards;
    auto accessItems = accesses.getArrayRef();
    for (unsigned i = 0; i < accessItems.size(); ++i)
      for (unsigned j = i + 1; j < accessItems.size(); ++j) {
        mlir::Value a = accessItems[i].first;
        mlir::Value b = accessItems[j].first;
        if (!written.count(a) && !written.count(b))
          continue;
        if (touchedBy[a].size() == 1 && touchedBy[b].size() == 1 &&
            *touchedBy[a].begin() == *touchedBy[b].begin())
          continue;
        auto sep = mlir::dhir::disjointStorage(aliases, a, b);
        if (sep.isProven())
          continue;
        if (sep.status == mlir::dhir::ProofStatus::Disproven ||
            !canEmitMpiGuard ||
            !mlir::dhir::supportsRuntimeDisjointMemRef(a, top) ||
            !mlir::dhir::supportsRuntimeDisjointMemRef(b, top))
          return false;
        if (!isa<BlockArgument>(a) || !isa<BlockArgument>(b) ||
            cast<BlockArgument>(a).getOwner() != top->getBlock() ||
            cast<BlockArgument>(b).getOwner() != top->getBlock())
          return false;
        auto pair = std::make_pair(a, b);
        auto rev = std::make_pair(b, a);
        if (!llvm::is_contained(neededGuards, pair) &&
            !llvm::is_contained(neededGuards, rev))
          neededGuards.push_back(pair);
      }

    // Legality: Fission is valid if shared written buffers are indexed
    // by the distributed loop IV on dimension 0, confining dependencies
    // to within each iteration.
    for (auto &entry : accesses) {
      mlir::Value m = entry.first;
      if (touchedBy[m].size() < 2)
        continue;
      if (!written.count(m))
        continue;
      for (mlir::Operation *acc : entry.second)
        if (!cast<MemRefType>(m.getType()).getLayout().isIdentity() ||
            accessIVOffset(acc, m, 0, iv) != 0) {
          needsFullProof = true;
        }
    }

    if (needsFullProof) {
      // Fission only reverses later-group(i) vs earlier-group(i+k) pairs.
      for (unsigned later = 1; later < memory.size(); ++later)
        for (unsigned earlier = 0; earlier < later; ++earlier)
          for (auto *src : memory[later])
            for (auto *dst : memory[earlier])
              if (!mlir::dhir::noForwardDependence(src, dst, outer, aliases)
                       .isProven())
                return false;
    }

    // Clone outer for each group and prune ops belonging to other groups.
    mlir::OpBuilder builder(outer);
    for (auto &group : groups) {
      mlir::IRMapping map;
      auto clone = mlir::cast<mlir::affine::AffineForOp>(
          builder.clone(*outer.getOperation(), map));
      llvm::SmallPtrSet<mlir::Operation *, 8> keep;
      for (mlir::Operation *op : group)
        keep.insert(map.lookupOrNull(op));
      llvm::SmallVector<mlir::Operation *> dead;
      for (mlir::Operation &op : clone.getBody()->without_terminator())
        if (!keep.count(&op))
          dead.push_back(&op);
      for (mlir::Operation *op : llvm::reverse(dead))
        op->erase();
      if (createdOut)
        createdOut->push_back(clone);
    }
    if (guardsOut) {
      for (auto pair : neededGuards) {
        auto rev = std::make_pair(pair.second, pair.first);
        if (!llvm::is_contained(*guardsOut, pair) &&
            !llvm::is_contained(*guardsOut, rev))
          guardsOut->push_back(pair);
      }
    }
    outer.erase();
    llvm::errs() << "Distributed an output-owned loop nest into "
                 << groups.size() << " per-output nests\n";
    return true;
  }

  // Recompute proofs on each new nest. The entry guard preserves one
  // ordered copy, including all rounds of fission and band permutation.
  bool distributeOutputOwnedNests(func::FuncOp func) {
    bool guarded = false;
    for (unsigned round = 0; round < 16; ++round) {
      SmallVector<affine::AffineForOp> loops;
      func.walk<WalkOrder::PostOrder>(
          [&](affine::AffineForOp loop) { loops.push_back(loop); });
      bool changed = false;
      for (auto loop : loops) {
        if (!enclosingTopLevelAffineFor(loop))
          continue;
        SmallVector<std::pair<Value, Value>> pairs;
        if (!tryDistributeOutputOwnedNest(loop, true, nullptr, &pairs))
          continue;
        guarded |= !pairs.empty();
        changed = true;
        break;
      }
      if (!changed)
        break;
    }
    return guarded;
  }
  // Preserve the predicate and its exact SSA subjects across checkpointing.
  // Lower the collective only after the schedule owns MPI setup.
  Value emitRankAgreedAliasGuard(IRRewriter &rewriter, Location loc,
                                 ArrayRef<std::pair<Value, Value>> pairs) {
    SmallVector<Value> buffers;
    for (auto [a, b] : pairs)
      buffers.append({a, b});
    return AllDisjointOp::create(rewriter, loc, rewriter.getI1Type(), buffers);
  }

  bool trySCCSplitLoop(mlir::scf::ForOp loop, int64_t &repId,
                       bool canEmitMpiGuard) {
    for (Operation *p = loop; p; p = p->getParentOp())
      if (p->hasAttr("dhir.serialReplicated") ||
          isa<mlir::dhir::ReplicateOp, mlir::dhir::ConvergeOp>(p))
        return false;

    // Never split a serial parent around a previously selected
    // replicate. Cloning it duplicates both its tasks and its ID.
    if (loop.walk([](ReplicateOp) { return WalkResult::interrupt(); })
            .wasInterrupted())
      return false;
    if (!hasUniformDistributionDomain(loop) || !hasSupportedScalarSources(loop))
      return false;
    auto plan = mlir::dhir::analyzeSCCDistribution(loop, canEmitMpiGuard);
    if (!plan.proof.isProven())
      return false;

    // Fission creates a new distributed map, temporary buffers and a
    // serial consumer on every invocation. Only the independent work
    // amortizes communication, even inside a large enclosing loop.
    if (getLoopWork(loop, plan.independentOps) <
        ConvertLinalgToDhirPassOptions().minWork)
      return false;

    for (auto [a, b] : plan.runtimeDisjoint)
      if (!supportsRuntimeDisjointLayout(a) ||
          !supportsRuntimeDisjointLayout(b))
        return false;

    auto storageTypeOf = [&](Type t) -> Type {
      if (t.isF32() || t.isF64() || t.isInteger(8) || t.isInteger(16) ||
          t.isInteger(32) || t.isInteger(64))
        return t;
      if (t.isInteger(1))
        return IntegerType::get(t.getContext(), 8);
      if (t.isIndex())
        return IntegerType::get(t.getContext(), 64);
      return {};
    };
    SmallVector<Type> storageTypes;
    for (Value v : plan.materializedValues) {
      Type st = storageTypeOf(v.getType());
      if (!st)
        return false;
      storageTypes.push_back(st);
    }

    IRRewriter rewriter(loop.getContext());
    Location loc = loop.getLoc();
    rewriter.setInsertionPoint(loop);

    auto emitSplit = [&]() -> scf::ForOp {
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      Value diff = rewriter.create<arith::SubIOp>(loc, loop.getUpperBound(),
                                                  loop.getLowerBound());
      Value count = rewriter.create<arith::MaxSIOp>(loc, diff, zero);

      SmallVector<Value> buffers;
      for (Type st : storageTypes) {
        auto memType = MemRefType::get({ShapedType::kDynamic}, st);
        buffers.push_back(
            rewriter.create<memref::AllocOp>(loc, memType, ValueRange{count}));
      }

      auto mapLoop = rewriter.create<scf::ForOp>(loc, zero, count, one);
      rewriter.setInsertionPointToStart(mapLoop.getBody());
      IRMapping mapMapping;
      Value origIV = rewriter.create<arith::AddIOp>(
          loc, mapLoop.getInductionVar(), loop.getLowerBound());
      mapMapping.map(loop.getInductionVar(), origIV);
      for (Operation *op : plan.independentOps)
        rewriter.clone(*op, mapMapping);
      for (auto [buf, val] : llvm::zip(buffers, plan.materializedValues)) {
        Value v = mapMapping.lookupOrDefault(val);
        Type st = cast<MemRefType>(buf.getType()).getElementType();
        if (v.getType().isInteger(1))
          v = rewriter.create<arith::ExtUIOp>(loc, st, v);
        else if (v.getType().isIndex())
          v = rewriter.create<arith::IndexCastOp>(loc, st, v);
        rewriter.create<memref::StoreOp>(loc, v, buf,
                                         ValueRange{mapLoop.getInductionVar()});
      }

      auto io = InsOutsAnalysis::getInsandOut(mapLoop);
      rewriter.setInsertionPoint(mapLoop);
      auto replicate =
          rewriter.create<mlir::dhir::ReplicateOp>(loc, io[0], io[1]);
      replicate->setAttr("dhir.cpu_shard", rewriter.getUnitAttr());
      replicate->setAttr("replicateID", rewriter.getI64IntegerAttr(repId++));
      replicate->setAttr("pattern", rewriter.getStringAttr("default"));
      Block *repBlock = rewriter.createBlock(&replicate.getBodyRegion());
      mapLoop->moveBefore(repBlock, repBlock->end());
      rewriter.setInsertionPointToEnd(repBlock);
      rewriter.create<mlir::dhir::YieldOp>(loc);

      rewriter.setInsertionPointAfter(replicate);
      auto foldLoop = rewriter.create<scf::ForOp>(
          loc, loop.getLowerBound(), loop.getUpperBound(), loop.getStep(),
          loop.getInitArgs());
      foldLoop->setAttr("dhir.serialReplicated", rewriter.getUnitAttr());
      if (!foldLoop.getBody()->empty() &&
          foldLoop.getBody()->back().hasTrait<OpTrait::IsTerminator>())
        foldLoop.getBody()->back().erase();
      rewriter.setInsertionPointToStart(foldLoop.getBody());
      IRMapping foldMapping;
      foldMapping.map(loop.getInductionVar(), foldLoop.getInductionVar());
      for (auto [oldArg, newArg] :
           llvm::zip(loop.getRegionIterArgs(), foldLoop.getRegionIterArgs()))
        foldMapping.map(oldArg, newArg);
      Value idx = rewriter.create<arith::SubIOp>(
          loc, foldLoop.getInductionVar(), loop.getLowerBound());
      for (auto [val, buf] : llvm::zip(plan.materializedValues, buffers)) {
        Value loaded =
            rewriter.create<memref::LoadOp>(loc, buf, ValueRange{idx})
                .getResult();
        if (val.getType().isInteger(1))
          loaded = rewriter.create<arith::TruncIOp>(loc, val.getType(), loaded);
        else if (val.getType().isIndex())
          loaded =
              rewriter.create<arith::IndexCastOp>(loc, val.getType(), loaded);
        foldMapping.map(val, loaded);
      }
      for (Operation *op : plan.cyclicOps)
        rewriter.clone(*op, foldMapping);
      rewriter.clone(*loop.getBody()->getTerminator(), foldMapping);

      rewriter.setInsertionPointAfter(foldLoop);
      for (Value buf : buffers)
        rewriter.create<memref::DeallocOp>(loc, buf);
      return foldLoop;
    };

    if (plan.runtimeDisjoint.empty()) {
      scf::ForOp foldLoop = emitSplit();
      loop.replaceAllUsesWith(foldLoop.getResults());
    } else {
      Value safe =
          emitRankAgreedAliasGuard(rewriter, loc, plan.runtimeDisjoint);
      auto branch = rewriter.create<scf::IfOp>(loc, loop.getResultTypes(), safe,
                                               /*withElseRegion=*/true);
      if (!branch.thenBlock()->empty() &&
          branch.thenBlock()->back().hasTrait<OpTrait::IsTerminator>())
        branch.thenBlock()->back().erase();
      if (!branch.elseBlock()->empty() &&
          branch.elseBlock()->back().hasTrait<OpTrait::IsTerminator>())
        branch.elseBlock()->back().erase();
      rewriter.setInsertionPointToStart(branch.thenBlock());
      scf::ForOp foldLoop = emitSplit();
      rewriter.setInsertionPointToEnd(branch.thenBlock());
      rewriter.create<scf::YieldOp>(loc, foldLoop.getResults());
      rewriter.setInsertionPointToStart(branch.elseBlock());
      auto fallback = cast<scf::ForOp>(rewriter.clone(*loop));
      fallback->setAttr("dhir.serialReplicated", rewriter.getUnitAttr());
      rewriter.create<scf::YieldOp>(loc, fallback.getResults());
      loop.replaceAllUsesWith(branch.getResults());
    }
    loop.erase();
    llvm::errs() << "[scc-distribute] separated acyclic work from cyclic loop"
                 << (plan.runtimeDisjoint.empty()
                         ? "\n"
                         : " with rank-agreed alias guard\n");
    return true;
  }

  void sccDistributeLoops(mlir::Operation *module, int64_t &repId,
                          ArrayRef<mlir::Operation *> skipAncestors) {
    auto devices =
        module->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
            "dhir.target_devices");
    bool canEmitMpiGuard = devices && !devices.empty();
    for (unsigned round = 0; round < 8; ++round) {
      llvm::SmallVector<mlir::scf::ForOp> loops;
      module->walk<mlir::WalkOrder::PreOrder>([&](mlir::scf::ForOp l) {
        for (Operation *parent = l->getParentOp(); parent;
             parent = parent->getParentOp())
          if (llvm::is_contained(skipAncestors, parent))
            return;
        loops.push_back(l);
      });
      bool changed = false;
      for (mlir::scf::ForOp l : loops) {
        if (trySCCSplitLoop(l, repId, canEmitMpiGuard)) {
          changed = true;
          break;
        }
      }
      if (!changed)
        return;
    }
  }

  void select(Operation *module, int64_t &repId) {
    OpBuilder builder(module->getContext());
    // Extracted Rodinia kernels predominantly use scf.for.  Select
    // the outermost conservatively independent loops, including
    // loops nested in serial SCF control flow.  Do not create a
    // nested replicate when an already-selected affine/SCF loop
    // owns the same computation.  A task nested under a
    // loop-carried scf.for is deliberately left serial: the
    // carried values define iteration state (including ping-pong
    // buffers), and DHIR has no contract for cloning or swapping
    // that state across shards.
    auto devicesAttr =
        module->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
            "dhir.target_devices");
    bool canGuardScf = devicesAttr && !devicesAttr.empty();
    struct ScfCandidate {
      mlir::scf::ForOp loop;
      ScfShardPlan plan;
    };
    llvm::SmallVector<ScfCandidate> scfCandidates;
    module->walk<mlir::WalkOrder::PreOrder>([&](mlir::scf::ForOp loop) {
      for (Operation *p = loop; p; p = p->getParentOp())
        if (p->hasAttr("dhir.serialReplicated") ||
            isa<mlir::dhir::ReplicateOp>(p))
          return;
      for (Operation *parent = loop->getParentOp(); parent;
           parent = parent->getParentOp()) {
        if (auto carried = dyn_cast<mlir::scf::ForOp>(parent);
            carried && !carried.getInitArgs().empty()) {
          llvm::errs() << "Leaving SCF loop under loop-carried ancestor "
                       << "unpartitioned\n";
          return;
        }
      }

      for (const auto &selected : scfCandidates)
        if (selected.loop->isProperAncestor(loop))
          return;

      if (auto plan = planScfLoop(loop, canGuardScf))
        scfCandidates.push_back({loop, std::move(*plan)});
    });

    // Both storage and extent checks must dominate the entire selected arm.
    struct GuardSet {
      GuardPairs pairs;
      SmallVector<PartitionExtent> extents;
    };
    llvm::MapVector<Operation *, GuardSet> hoistedGuards;
    llvm::DenseMap<Operation *, Operation *> savedFallbacks;
    for (auto &cand : scfCandidates) {
      if (cand.plan.runtimeDisjoint.empty() && cand.plan.extents.empty())
        continue;
      Operation *hoistRoot = nullptr;
      for (Operation *parent = cand.loop->getParentOp(); parent;
           parent = parent->getParentOp()) {
        if (!isa<scf::ForOp, scf::WhileOp>(parent))
          continue;
        if (parent->hasAttr("dhir.serialReplicated") ||
            isa<mlir::dhir::ReplicateOp>(parent))
          break;
        bool hasPriorTransform = false;
        parent->walk([&](Operation *nested) {
          if (isa<ReplicateOp, ConvergeOp, AllDisjointOp>(nested)) {
            hasPriorTransform = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
        if (hasPriorTransform)
          break;
        bool allOutside =
            llvm::all_of(cand.plan.runtimeDisjoint, [&](auto pair) {
              return mlir::dhir::supportsRuntimeDisjointMemRef(pair.first,
                                                               parent) &&
                     mlir::dhir::supportsRuntimeDisjointMemRef(pair.second,
                                                               parent);
            });
        if (!allOutside || !llvm::all_of(cand.plan.extents, [&](auto check) {
              return (!check.lower ||
                      definedOutsideScope(check.lower, parent)) &&
                     definedOutsideScope(check.upper, parent) &&
                     definedOutsideScope(check.buffer, parent);
            }))
          break;
        hoistRoot = parent;
      }
      Operation *guardTarget = hoistRoot ? hoistRoot : cand.loop.getOperation();
      auto &[list, extents] = hoistedGuards[guardTarget];
      for (auto check : cand.plan.extents)
        if (!llvm::is_contained(extents, check))
          extents.push_back(check);
      for (auto pair : cand.plan.runtimeDisjoint) {
        auto rev = std::make_pair(pair.second, pair.first);
        if (!llvm::is_contained(list, pair) && !llvm::is_contained(list, rev))
          list.push_back(pair);
      }
    }
    // A hoisted vote must also cover readers in serial code and other
    // sweeps. A single split may feed either on the next iteration.
    for (auto &[root, guards] : hoistedGuards) {
      auto &pairs = guards.pairs;
      llvm::SetVector<Value> writes;
      for (auto &candidate : scfCandidates) {
        if (!root->isProperAncestor(candidate.loop))
          continue;
        auto io = InsOutsAnalysis::getInsandOut(candidate.loop);
        writes.insert(io[1].begin(), io[1].end());
      }
      auto available = [&](Value v) {
        auto arg = dyn_cast<BlockArgument>(v);
        return arg && arg.getOwner()->getParentOp() == module &&
               isa<MemRefType>(v.getType()) && supportsRuntimeDisjointLayout(v);
      };
      for (Value a : writes)
        for (Value b : module->getRegion(0).front().getArguments())
          if (a != b && !b.use_empty() && available(a) && available(b) &&
              !llvm::is_contained(pairs, std::make_pair(a, b)) &&
              !llvm::is_contained(pairs, std::make_pair(b, a)))
            pairs.emplace_back(a, b);
    }
    // Snapshot unmodified fallbacks before wrapping any SCF loop.
    for (auto &kv : hoistedGuards)
      savedFallbacks[kv.first] = kv.first->clone();
    for (auto &cand : scfCandidates)
      wrapScfLoop(cand.loop, builder, repId);
    for (auto &kv : hoistedGuards) {
      Operation *root = kv.first;
      Operation *fallback = savedFallbacks[root];
      Operation *thenOp = root;
      if (auto rep = dyn_cast<mlir::dhir::ReplicateOp>(root->getParentOp());
          rep && rep.getBodyRegion().front().getOperations().size() == 2 &&
          &rep.getBodyRegion().front().front() == root)
        thenOp = rep;
      IRRewriter guardRewriter(thenOp->getContext());
      guardRewriter.setInsertionPoint(thenOp);
      auto loc = thenOp->getLoc();
      Value safe;
      if (!kv.second.pairs.empty())
        safe = emitRankAgreedAliasGuard(guardRewriter, loc, kv.second.pairs);
      DenseSet<Value> checkedOrigins;
      for (auto [lower, upper, buffer, axis] : kv.second.extents) {
        if (lower && checkedOrigins.insert(lower).second) {
          Value zero = arith::ConstantIndexOp::create(guardRewriter, loc, 0);
          Value valid = arith::CmpIOp::create(
              guardRewriter, loc, arith::CmpIPredicate::sge, lower, zero);
          safe = safe ? arith::AndIOp::create(guardRewriter, loc, safe, valid)
                            .getResult()
                      : valid;
        }
        Value dim = memref::DimOp::create(guardRewriter, loc, buffer, axis);
        Value fits = arith::CmpIOp::create(
            guardRewriter, loc, arith::CmpIPredicate::sle, upper, dim);
        safe = safe ? arith::AndIOp::create(guardRewriter, loc, safe, fits)
                          .getResult()
                    : fits;
      }
      auto branch = guardRewriter.create<scf::IfOp>(
          thenOp->getLoc(), thenOp->getResultTypes(), safe,
          /*withElseRegion=*/true);
      if (!branch.thenBlock()->empty() &&
          branch.thenBlock()->back().hasTrait<OpTrait::IsTerminator>())
        branch.thenBlock()->back().erase();
      if (!branch.elseBlock()->empty() &&
          branch.elseBlock()->back().hasTrait<OpTrait::IsTerminator>())
        branch.elseBlock()->back().erase();
      thenOp->moveBefore(branch.thenBlock(), branch.thenBlock()->end());
      guardRewriter.setInsertionPointToEnd(branch.thenBlock());
      if (thenOp->getNumResults() > 0)
        guardRewriter.create<scf::YieldOp>(thenOp->getLoc(),
                                           thenOp->getResults());
      else
        guardRewriter.create<scf::YieldOp>(thenOp->getLoc());
      branch.elseBlock()->getOperations().insert(branch.elseBlock()->end(),
                                                 fallback);
      fallback->setAttr("dhir.serialReplicated", guardRewriter.getUnitAttr());
      guardRewriter.setInsertionPointToEnd(branch.elseBlock());
      if (fallback->getNumResults() > 0)
        guardRewriter.create<scf::YieldOp>(thenOp->getLoc(),
                                           fallback->getResults());
      else
        guardRewriter.create<scf::YieldOp>(thenOp->getLoc());
      if (thenOp->getNumResults() > 0) {
        for (auto [oldRes, newRes] :
             llvm::zip(thenOp->getResults(), branch.getResults()))
          oldRes.replaceUsesWithIf(newRes, [&](OpOperand &use) {
            return !branch->isProperAncestor(use.getOwner());
          });
      }
      llvm::errs() << "[scf-guard] emitted rank-agreed alias guard"
                   << (thenOp == root ? " outside enclosing loop\n"
                                      : " around SCF replicate\n");
    }

    // Split remaining mixed loops without perturbing affine Replicate/Converge
    // candidates.

    sccDistributeLoops(module, repId, {});
  }
};
} // namespace

void selectCpuLoops(func::FuncOp func, int64_t &repId) {
  CpuLoops{}.select(func, repId);
}

// These are original, independent siblings of affine candidates. Only
// accept predicates discharged by the common entry check, never a guard
// that would clone a partially transformed sibling.
SmallVector<scf::ForOp> collectScfSiblings(func::FuncOp func) {
  CpuLoops analysis;
  SmallVector<scf::ForOp> result;
  for (auto loop : func.front().getOps<scf::ForOp>()) {
    if (loop->hasAttr("dhir.serialReplicated"))
      continue;
    auto plan = analysis.planScfLoop(loop, true);
    if (!plan || !plan->extents.empty())
      continue;
    auto entry = [&](Value v) {
      auto arg = dyn_cast<BlockArgument>(v);
      return arg && arg.getOwner() == &func.front();
    };
    if (llvm::all_of(plan->runtimeDisjoint, [&](auto pair) {
          return entry(pair.first) && entry(pair.second);
        }))
      result.push_back(loop);
  }
  return result;
}
void wrapScfSibling(scf::ForOp loop, int64_t &repId) {
  OpBuilder builder(loop);
  CpuLoops{}.wrapScfLoop(loop, builder, repId);
}
bool splitCpuOutputs(func::FuncOp func) {
  return CpuLoops{}.distributeOutputOwnedNests(func);
}
} // namespace mlir::dhir
