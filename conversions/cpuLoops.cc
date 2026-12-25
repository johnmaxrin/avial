#include "analysis/shardPartition.h"
#include "analysis/depGraph.h"
#include "analysis/insoutAnalysis.h"
#include "analysis/polyhedralAnalysis.h"
#include "analysis/integerScatterAnalysis.h"
#include "analysis/sccDistribution.h"
#include "conversions/runtimeMemoryGuards.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include <set>
namespace mlir::dhir {
namespace {
struct CpuLoops {
  bool isUnitStep(mlir::scf::ForOp loop) {
    return mlir::getConstantIntValue(loop.getStep()) ==
           std::optional<int64_t>(1);
  }
  // A loop whose IV is unused repeats one computation every
  // iteration (e.g. an `iters` convergence loop).  Its iterations
  // address no disjoint data, so partitioning it would make every
  // shard recompute the whole output and the combine would sum the
  // duplicates.  Never select it; let an inner loop carry the
  // parallelism.
  bool isIVInvariantBody(mlir::scf::ForOp loop) {
    return loop.getInductionVar().use_empty();
  }

  // Proves SCF loop independence using shared access/alias/slice proofs.
  // Unresolved MayAlias pairs are recorded in runtimeDisjoint when allowed.
  bool isScfLoopIndependent(
      mlir::scf::ForOp loop,
      SmallVectorImpl<std::pair<Value, Value>> *runtimeDisjoint = nullptr,
      bool allowRuntimeDisjoint = false) {
    if (!loop.getInitArgs().empty() || !isUnitStep(loop))
      return false;

    if (isIVInvariantBody(loop)) {
      llvm::errs() << "SCF loop body is invariant in its IV "
                      "(repeat loop); not partitioning it\n";
      return false;
    }

    Value iv = loop.getInductionVar();
    mlir::dhir::ArrayPartitioningAnalysis analysis(loop, iv);
    auto summary = mlir::dhir::summarizeScalarAccesses(loop, [](Operation *op) {
      return isa<mlir::scf::ForOp, mlir::scf::IfOp, mlir::scf::WhileOp>(op);
    });
    if (!summary.proof.isProven())
      return false;
    llvm::SmallVector<mlir::dhir::ScalarAccess> loads;
    llvm::SmallVector<mlir::memref::StoreOp> stores;
    for (const auto &access : summary.accesses) {
      if (isa<mlir::memref::CopyOp>(access.op) ||
          isa<mlir::affine::AffineStoreOp>(access.op))
        return false;
      if (auto store = dyn_cast<mlir::memref::StoreOp>(access.op))
        stores.push_back(store);
      else if (isa<mlir::memref::LoadOp, mlir::affine::AffineLoadOp>(access.op))
        loads.push_back(access);
      else
        return false;
    }

    if (stores.empty())
      return false;

    auto isSupportedMpiIntWidth = [](Type t) {
      auto it = dyn_cast<IntegerType>(t);
      if (!it)
        return false;
      unsigned w = it.getWidth();
      return w == 8 || w == 16 || w == 32 || w == 64;
    };

    llvm::SmallPtrSet<Value, 4> integerTargets;
    for (auto store : stores) {
      if (analysis.getUnitStrideDimensionAndOffset(store, iv))
        continue;
      if (isa<IntegerType>(store.getValue().getType())) {
        if (!isSupportedMpiIntWidth(store.getValue().getType()))
          return false;
        integerTargets.insert(store.getMemRef());
        auto matched = matchIntegerCombiner(store.getValue().getDefiningOp());
        if (!matched)
          return false;
      }
    }
    if (!integerTargets.empty()) {
      auto plan = analyzeIntegerScatter(loop, integerTargets);
      if (!plan.proof.isProven()) {
        llvm::errs() << "Integer reduction distribution refused: "
                     << plan.proof.reason << "\n";
        return false;
      }
      if (!plan.runtimeDisjoint.empty()) {
        if (!allowRuntimeDisjoint || !runtimeDisjoint) {
          llvm::errs() << "Integer reduction distribution refused: "
                          "unproven storage separation\n";
          return false;
        }
        for (auto [a, b] : plan.runtimeDisjoint) {
          if (!mlir::dhir::supportsRuntimeDisjointMemRef(a, loop) ||
              !mlir::dhir::supportsRuntimeDisjointMemRef(b, loop) ||
              !RuntimeMemoryGuards::supports(a) ||
              !RuntimeMemoryGuards::supports(b))
            return false;
        }
        for (auto pair : plan.runtimeDisjoint) {
          auto rev = std::make_pair(pair.second, pair.first);
          if (!llvm::is_contained(*runtimeDisjoint, pair) &&
              !llvm::is_contained(*runtimeDisjoint, rev))
            runtimeDisjoint->push_back(pair);
        }
      }
      for (const auto &target : plan.reductions)
        if (!cast<MemRefType>(target.buffer.getType()).getLayout().isIdentity())
          return false;
      for (Value written : plan.ordinaryWrites)
        if (!cast<MemRefType>(written.getType()).getLayout().isIdentity())
          return false;
      llvm::errs() << "Exact integer reduction loop is independent\n";
      return true;
    }

    mlir::AliasAnalysis aliases(loop->getParentOp());
    SmallVector<std::pair<Value, Value>> neededGuards;
    auto recordAlias = [&](Value a, Value b) -> bool {
      if (a == b)
        return true;
      auto sep = mlir::dhir::disjointStorage(aliases, a, b);
      if (sep.isProven())
        return true;
      if (sep.status == mlir::dhir::ProofStatus::Disproven ||
          !allowRuntimeDisjoint || !runtimeDisjoint ||
          !mlir::dhir::supportsRuntimeDisjointMemRef(a, loop) ||
          !mlir::dhir::supportsRuntimeDisjointMemRef(b, loop) ||
          !RuntimeMemoryGuards::supports(a) ||
          !RuntimeMemoryGuards::supports(b))
        return false;
      auto pair = std::make_pair(a, b);
      auto rev = std::make_pair(b, a);
      if (!llvm::is_contained(neededGuards, pair) &&
          !llvm::is_contained(neededGuards, rev))
        neededGuards.push_back(pair);
      return true;
    };

    SmallVector<std::optional<std::pair<int64_t, int64_t>>> storeAccesses;
    for (mlir::memref::StoreOp store : stores)
      storeAccesses.push_back(
          analysis.getUnitStrideDimensionAndOffset(store, iv));

    for (size_t i = 0; i < stores.size(); ++i) {
      if (!storeAccesses[i] || storeAccesses[i]->second != 0)
        return false;
      for (size_t j = i; j < stores.size(); ++j) {
        if (stores[i].getMemRef() != stores[j].getMemRef()) {
          if (!recordAlias(stores[i].getMemRef(), stores[j].getMemRef()))
            return false;
          continue;
        }
        if (bool(storeAccesses[i]) != bool(storeAccesses[j]))
          return false;
        if (storeAccesses[i]) {
          auto mt = dyn_cast<MemRefType>(stores[i].getMemRef().getType());
          if (!mt || !mt.getLayout().isIdentity())
            return false;
          if (!mlir::dhir::disjointIterationSlices(stores[i].getIndices(),
                                                   stores[j].getIndices(), iv)
                   .isProven())
            return false;
        }
      }
    }

    for (size_t i = 0; i < stores.size(); ++i) {
      mlir::memref::StoreOp store = stores[i];
      for (const auto &load : loads) {
        if (load.memref == store.getMemRef()) {
          auto mt = dyn_cast<MemRefType>(load.memref.getType());
          if (!mt || !mt.getLayout().isIdentity())
            return false;
          if (isa<mlir::affine::AffineLoadOp>(load.op) &&
              !cast<mlir::affine::AffineLoadOp>(load.op)
                   .getAffineMap()
                   .isIdentity())
            return false;
          auto loadAccess =
              analysis.getUnitStrideDimensionAndOffset(load.op, iv);
          if (!loadAccess || loadAccess->first != storeAccesses[i]->first ||
              loadAccess->second != storeAccesses[i]->second)
            return false;
          continue;
        }
        if (!recordAlias(load.memref, store.getMemRef()))
          return false;
      }
    }

    if (runtimeDisjoint) {
      for (auto pair : neededGuards) {
        auto rev = std::make_pair(pair.second, pair.first);
        if (!llvm::is_contained(*runtimeDisjoint, pair) &&
            !llvm::is_contained(*runtimeDisjoint, rev))
          runtimeDisjoint->push_back(pair);
      }
    }

    llvm::errs() << "SCF loop is conservatively independent"
                 << (neededGuards.empty()
                         ? "\n"
                         : " (requires rank-agreed alias guard)\n");
    return true;
  }

  // A rank-1 (flat) output stored as `IV*coeff + base`, coeff != 1,
  // is a scaled slab: shard [s,e) writes [s*coeff+base, e*coeff+base),
  // but the gather slices the raw [s,e) — wrong bytes.  Not fixable
  // with SUM partialReduce (disjoint overwrites, not adds), so leave
  // such loops unpartitioned (serially correct, like spmv/histo).
  // Rejects affine stores whose IV coefficient is not 1 or whose offset is
  // nonzero.
  bool hasScaledFlatSlabStore(mlir::affine::AffineForOp loop) {
    Value iv = loop.getInductionVar();
    mlir::dhir::ArrayPartitioningAnalysis part(loop, iv);
    bool unsupported = false;
    loop.walk([&](mlir::affine::AffineStoreOp store) {
      if (unsupported)
        return;
      auto memrefTy = dyn_cast<MemRefType>(store.getMemRef().getType());
      if (!memrefTy)
        return;
      if (!llvm::is_contained(store.getMapOperands(), iv) &&
          part.getDimensionForIV(store, iv) < 0)
        return;
      auto exact = part.getUnitStrideDimensionAndOffset(store, iv);
      if (!exact || exact->second != 0)
        unsupported = true;
    });
    return unsupported;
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

    // A shard nested in serial control flow may feed the next
    // iteration; force a broadcast so its writes stay ordered.
    bool forceBroadcast = loop->getParentOfType<mlir::scf::ForOp>() ||
                          loop->getParentOfType<mlir::scf::WhileOp>();

    builder.setInsertionPoint(loop);
    auto replicateOp = builder.create<mlir::dhir::ReplicateOp>(
        loop.getLoc(), insouts[0], insouts[1]);
    replicateOp->setAttr("dhir.cpu_shard", builder.getUnitAttr());
    replicateOp->setAttr("replicateID", builder.getI64IntegerAttr(repId));
    replicateOp->setAttr(
        "pattern", builder.getStringAttr(isStencil ? "stencil" : "default"));
    if (forceBroadcast)
      replicateOp->setAttr("forceBroadcast", builder.getUnitAttr());

    mlir::Block *newBlock = builder.createBlock(&replicateOp.getBodyRegion());
    loop->moveBefore(newBlock, newBlock->end());
    builder.setInsertionPointToEnd(newBlock);
    builder.create<mlir::dhir::YieldOp>(builder.getUnknownLoc());
    llvm::errs() << "Wrapped SCF loop with ReplicateOp (replicateID=" << repId
                 << ")\n";
    ++repId;
  }

  // Returns true if `loop` contains no nested affine.for operations.
  bool isInnermostAffineFor(mlir::affine::AffineForOp loop) {
    bool hasNested = false;
    loop.getBody()->walk([&](mlir::affine::AffineForOp nested) {
      if (nested != loop)
        hasNested = true;
    });
    return !hasNested;
  }

  // Fissions loops with multiple output accumulations (e.g., atax, bicg)
  // into distinct single-output nests to expose parallelism without
  // reassociating reductions.

  // Returns true if the leading dimension of memOp is indexed by iv.
  bool firstAffineIndexIsIV(mlir::Operation *memOp, mlir::Value iv) {
    AffineMap map;
    mlir::Operation::operand_range operands(memOp->getOperands());
    if (auto ld = mlir::dyn_cast<mlir::affine::AffineLoadOp>(memOp)) {
      map = ld.getAffineMap();
      operands = ld.getMapOperands();
    } else if (auto st = mlir::dyn_cast<mlir::affine::AffineStoreOp>(memOp)) {
      map = st.getAffineMap();
      operands = st.getMapOperands();
    } else
      return false;

    if (map.getNumResults() == 0)
      return false;
    auto dim = mlir::dyn_cast<mlir::AffineDimExpr>(map.getResult(0));
    if (!dim)
      return false;
    unsigned pos = dim.getPosition();
    if (pos >= map.getNumDims() || pos >= operands.size())
      return false;
    return operands[pos] == iv;
  }

  static mlir::Value affineMemRef(mlir::Operation *op) {
    if (auto ld = mlir::dyn_cast<mlir::affine::AffineLoadOp>(op))
      return ld.getMemRef();
    if (auto st = mlir::dyn_cast<mlir::affine::AffineStoreOp>(op))
      return st.getMemRef();
    return nullptr;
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
    if (hasScaledFlatSlabStore(loop))
      return false;
    SmallVector<BufferAccess> accesses;
    return !collectBufferAccesses(loop, accesses) &&
           !findCarriedDependence(loop, accesses);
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
      if (p->hasAttr("dhir.serialReplicated") ||
          p->hasAttr("dhir.rankAgreedGuard"))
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
    llvm::DenseMap<mlir::Value, llvm::SmallPtrSet<void *, 4>> touchedBy;
    llvm::DenseSet<mlir::Value> written;
    bool unsupported = false;
    for (unsigned g = 0; g < groups.size(); ++g)
      for (mlir::Operation *op : groups[g])
        op->walk([&](mlir::Operation *nested) {
          if (mlir::isa<mlir::memref::StoreOp, mlir::memref::LoadOp>(nested)) {
            // Raw memref operations cannot be verified.
            unsupported = true;
            return;
          }
          mlir::Value m = affineMemRef(nested);
          if (!m)
            return;
          accesses[m].push_back(nested);
          touchedBy[m].insert(
              reinterpret_cast<void *>(static_cast<uintptr_t>(g) + 1));
          if (mlir::isa<mlir::affine::AffineStoreOp>(nested))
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
        if (!firstAffineIndexIsIV(acc, iv)) {
          needsFullProof = true;
        }
    }

    if (needsFullProof) {
      // Fission only reverses later-group(i) vs earlier-group(i+k) pairs.
      llvm::SmallVector<llvm::SmallVector<mlir::Operation *>> memory(
          groups.size());
      bool closed = true;
      for (unsigned g = 0; g < groups.size(); ++g)
        for (auto *op : groups[g])
          op->walk([&](mlir::Operation *nested) {
            if (affineMemRef(nested))
              memory[g].push_back(nested);
            else if (!mlir::isa<mlir::affine::AffineForOp>(nested) &&
                     (nested->getNumRegions() || !mlir::isPure(nested)))
              closed = false;
          });
      if (!closed)
        return false;
      mlir::AliasAnalysis aliases(outer->getParentOp());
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
  // Emits a rank-agreed byte-interval disjointness guard via
  // MPI_Allreduce(MPI_MIN).
  Value emitRankAgreedAliasGuard(IRRewriter &rewriter, Location loc,
                                 ArrayRef<std::pair<Value, Value>> pairs) {
    Value valid = RuntimeMemoryGuards::buildDisjointOrEmptyCondition(
        rewriter, loc, pairs);
    auto slotType = MemRefType::get({1}, rewriter.getI32Type());
    Value local = rewriter.create<memref::AllocOp>(loc, slotType);
    Value agreed = rewriter.create<memref::AllocOp>(loc, slotType);
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value vote =
        rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), valid);
    rewriter.create<memref::StoreOp>(loc, vote, local, ValueRange{zero});
    Value world = rewriter.create<mpi::CommWorldOp>(
        loc, mpi::CommType::get(rewriter.getContext()));
    rewriter.create<mpi::AllReduceOp>(loc, Type(), local, agreed,
                                      mpi::MPI_ReductionOpEnum::MPI_MIN, world);
    Value decision =
        rewriter.create<memref::LoadOp>(loc, agreed, ValueRange{zero});
    rewriter.create<memref::DeallocOp>(loc, local);
    rewriter.create<memref::DeallocOp>(loc, agreed);
    return rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, decision,
        rewriter.create<arith::ConstantIntOp>(loc, 0, 32));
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
    auto plan = mlir::dhir::analyzeSCCDistribution(loop, canEmitMpiGuard);
    if (!plan.proof.isProven())
      return false;

    for (auto [a, b] : plan.runtimeDisjoint)
      if (!RuntimeMemoryGuards::supports(a) ||
          !RuntimeMemoryGuards::supports(b))
        return false;

    // Ensure every output memref fits downstream replicate partition views.
    {
      llvm::SmallPtrSet<Value, 8> indepWrites;
      for (Operation *op : plan.independentOps) {
        op->walk([&](Operation *nested) {
          if (auto st = dyn_cast<memref::StoreOp>(nested))
            indepWrites.insert(st.getMemRef());
          else if (auto cp = dyn_cast<memref::CopyOp>(nested))
            indepWrites.insert(cp.getTarget());
        });
      }
      for (Value w : indepWrites) {
        auto mt = dyn_cast<MemRefType>(w.getType());
        if (!mt || !mt.getLayout().isIdentity() || mt.getRank() < 1 ||
            mt.getRank() > 3)
          return false;
      }
      if (!indepWrites.empty() && getConstantIntValue(loop.getLowerBound()) !=
                                      std::optional<int64_t>(0))
        return false;
      if (!indepWrites.empty()) {
        mlir::dhir::ArrayPartitioningAnalysis partAnalysis(
            loop, loop.getInductionVar());
        llvm::DenseMap<Value, int64_t> writeAxes;
        for (Operation *op : plan.independentOps) {
          bool ok = true;
          op->walk([&](Operation *nested) {
            if (isa<memref::CopyOp>(nested)) {
              ok = false;
              return;
            }
            if (auto st = dyn_cast<memref::StoreOp>(nested)) {
              Value w = st.getMemRef();
              auto acc = partAnalysis.getUnitStrideDimensionAndOffset(
                  st.getOperation(), loop.getInductionVar());
              if (!acc || acc->second != 0) {
                ok = false;
                return;
              }
              auto it = writeAxes.find(w);
              if (it == writeAxes.end())
                writeAxes[w] = acc->first;
              else if (it->second != acc->first)
                ok = false;
            }
          });
          if (!ok)
            return false;
        }
        for (Operation *op : plan.independentOps) {
          bool ok = true;
          op->walk([&](memref::LoadOp ld) {
            auto it = writeAxes.find(ld.getMemRef());
            if (it == writeAxes.end())
              return;
            auto acc = partAnalysis.getUnitStrideDimensionAndOffset(
                ld.getOperation(), loop.getInductionVar());
            if (!acc || acc->first != it->second || acc->second != 0)
              ok = false;
          });
          if (!ok)
            return false;
        }
      }
    }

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
      replicate->setAttr("forceBroadcast", rewriter.getUnitAttr());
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
      branch->setAttr("dhir.rankAgreedGuard", rewriter.getUnitAttr());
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
      SmallVector<std::pair<Value, Value>> guards;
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

      SmallVector<std::pair<Value, Value>> guards;
      if (isScfLoopIndependent(loop, &guards, canGuardScf))
        scfCandidates.push_back({loop, std::move(guards)});
    });

    // Hoist rank-agreed alias guards above enclosing serial loops when safe.
    llvm::MapVector<Operation *, SmallVector<std::pair<Value, Value>>>
        hoistedGuards;
    llvm::DenseMap<Operation *, Operation *> savedFallbacks;
    for (auto &cand : scfCandidates) {
      if (cand.guards.empty())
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
          if (isa<mlir::dhir::ReplicateOp, mlir::dhir::ConvergeOp>(nested) ||
              nested->hasAttr("dhir.rankAgreedGuard")) {
            hasPriorTransform = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
        if (hasPriorTransform)
          break;
        bool allOutside = llvm::all_of(cand.guards, [&](auto pair) {
          return mlir::dhir::supportsRuntimeDisjointMemRef(pair.first,
                                                           parent) &&
                 mlir::dhir::supportsRuntimeDisjointMemRef(pair.second,
                                                           parent) &&
                 RuntimeMemoryGuards::supports(pair.first) &&
                 RuntimeMemoryGuards::supports(pair.second);
        });
        if (!allOutside)
          break;
        hoistRoot = parent;
      }
      Operation *guardTarget = hoistRoot ? hoistRoot : cand.loop.getOperation();
      auto &list = hoistedGuards[guardTarget];
      for (auto pair : cand.guards) {
        auto rev = std::make_pair(pair.second, pair.first);
        if (!llvm::is_contained(list, pair) && !llvm::is_contained(list, rev))
          list.push_back(pair);
      }
    }
    // A vote hoisted over cooperating sweeps also has to cover aliases
    // across sweeps. For example, two writers with a common read-only
    // input may still overlap one another. Check entry descriptors in the
    // same vote, before any split. Unsupported pairs stay in the graph.
    for (auto &[root, pairs] : hoistedGuards) {
      llvm::SetVector<Value> buffers, writes;
      unsigned sweeps = 0;
      for (auto &candidate : scfCandidates) {
        if (!root->isProperAncestor(candidate.loop))
          continue;
        ++sweeps;
        auto io = InsOutsAnalysis::getInsandOut(candidate.loop);
        buffers.insert(io[0].begin(), io[0].end());
        buffers.insert(io[1].begin(), io[1].end());
        writes.insert(io[1].begin(), io[1].end());
      }
      if (sweeps < 2)
        continue;
      auto available = [&](Value v) {
        auto arg = dyn_cast<BlockArgument>(v);
        return arg && arg.getOwner()->getParentOp() == module &&
               isa<MemRefType>(v.getType()) && RuntimeMemoryGuards::supports(v);
      };
      for (Value a : writes)
        for (Value b : buffers)
          if (a != b && available(a) && available(b) &&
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
      Value safe =
          emitRankAgreedAliasGuard(guardRewriter, thenOp->getLoc(), kv.second);
      auto branch = guardRewriter.create<scf::IfOp>(
          thenOp->getLoc(), thenOp->getResultTypes(), safe,
          /*withElseRegion=*/true);
      branch->setAttr("dhir.rankAgreedGuard", guardRewriter.getUnitAttr());
      SmallVector<int64_t> indices;
      for (auto [lhs, rhs] : kv.second)
        for (Value buffer : {lhs, rhs}) {
          auto arg = dyn_cast<BlockArgument>(buffer);
          if (arg && arg.getOwner()->getParentOp() == module)
            indices.push_back(arg.getArgNumber());
        }
      if (indices.size() == 2 * kv.second.size())
        branch->setAttr("dhir.guardArgs",
                        guardRewriter.getDenseI64ArrayAttr(indices));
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
GuardPairs verifyScfVote(scf::IfOp branch, ScheduleOp schedule) {
  auto indices = branch->getAttrOfType<DenseI64ArrayAttr>("dhir.guardArgs");
  if (!indices || !indices.size() || indices.size() % 2 ||
      branch.getElseRegion().empty())
    return {};
  Block &entry = schedule.getBody().front();
  GuardPairs pairs;
  for (int64_t index : indices.asArrayRef()) {
    if (index < 0 || index >= entry.getNumArguments() ||
        !RuntimeMemoryGuards::supports(entry.getArgument(index)))
      return {};
    if (pairs.empty() || pairs.back().second)
      pairs.emplace_back(entry.getArgument(index), Value());
    else
      pairs.back().second = entry.getArgument(index);
  }
  Block expected;
  IRRewriter builder(branch.getContext());
  builder.setInsertionPointToStart(&expected);
  Value result =
      CpuLoops{}.emitRankAgreedAliasGuard(builder, branch.getLoc(), pairs);
  Operation *actual = branch;
  for (auto &operation : expected) {
    actual = actual->getPrevNode();
    if (!actual)
      return {};
  }
  IRMapping mapping;
  for (auto &operation : expected) {
    if (operation.getName() != actual->getName() ||
        (!isa<memref::StoreOp, memref::LoadOp>(operation) &&
         operation.getAttrDictionary() != actual->getAttrDictionary()) ||
        operation.getResultTypes() != actual->getResultTypes() ||
        operation.getNumOperands() != actual->getNumOperands()) {
      DHIR_DEPGRAPH_LOG(llvm::errs()
                        << "[guard] expected " << operation.getName()
                        << operation.getAttrDictionary() << " got "
                        << actual->getName() << actual->getAttrDictionary()
                        << "\n");
      return {};
    }
    for (auto [source, target] :
         llvm::zip_equal(operation.getOperands(), actual->getOperands()))
      if (mapping.lookupOrDefault(source) != target) {
        DHIR_DEPGRAPH_LOG(llvm::errs() << "[guard] unexpected operand in "
                                       << *actual << "\n");
        return {};
      }
    mapping.map(operation.getResults(), actual->getResults());
    actual = actual->getNextNode();
  }
  return mapping.lookup(result) == branch.getCondition() ? pairs : GuardPairs{};
}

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
    SmallVector<std::pair<Value, Value>> guards;
    if (loop->hasAttr("dhir.serialReplicated") ||
        !analysis.isScfLoopIndependent(loop, &guards, true))
      continue;
    auto entry = [&](Value v) {
      auto arg = dyn_cast<BlockArgument>(v);
      return arg && arg.getOwner() == &func.front();
    };
    if (llvm::all_of(guards, [&](auto pair) {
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
