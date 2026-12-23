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
#include "mlir/Dialect/Arith/IR/Arith.h"

#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"
#include "includes/utils.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/Builders.h"

#include "mlir/Conversion/Passes.h"

#include "analysis/polyhedralAnalysis.h"
#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/affineBandAnalysis.h"
#include "analysis/accessDependence.h"
#include "analysis/integerScatterAnalysis.h"
#include "analysis/sccDistribution.h"
#include "conversions/runtimeMemoryGuards.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/IR/IRMapping.h"

#include <string>
#include <functional>

using namespace mlir;
using namespace dhir;

namespace mlir
{
    namespace dhir
    {

#define GEN_PASS_DEF_CONVERTAFFINETODHIRPASS

#include "dialect/Passes.h.inc"

        struct ConvertAffineToDhirPass : public mlir::dhir::impl::ConvertAffineToDhirPassBase<ConvertAffineToDhirPass>
        {
            using ConvertAffineToDhirPassBase::ConvertAffineToDhirPassBase;

            bool isUnitStep(mlir::scf::ForOp loop)
            {
                return mlir::getConstantIntValue(loop.getStep()) ==
                       std::optional<int64_t>(1);
            }

            // Checks whether `value` reads the accumulator modified by `store`.
            bool dependsOnAccumulator(Value value, mlir::memref::StoreOp store,
                                      llvm::SmallPtrSetImpl<Operation *> &seen)
            {
                Operation *def = value.getDefiningOp();
                if (!def || !seen.insert(def).second)
                    return false;
                if (def->getNumRegions() != 0)
                    return true;
                if (auto load = dyn_cast<mlir::memref::LoadOp>(def))
                    if (load.getMemRef() == store.getMemRef())
                    {
                        bool mayMatch = load.getIndices().size() !=
                                        store.getIndices().size();
                        if (!mayMatch) {
                            mayMatch = true;
                            for (auto [a, b] : llvm::zip(load.getIndices(),
                                                         store.getIndices()))
                                if (mlir::dhir::equalIndexExpressions(a, b).status ==
                                    mlir::dhir::ProofStatus::Disproven) {
                                    mayMatch = false;
                                    break;
                                }
                        }
                        if (mayMatch)
                            return true;
                    }
                for (Value operand : def->getOperands())
                    if (dependsOnAccumulator(operand, store, seen))
                        return true;
                return false;
            }

            mlir::memref::LoadOp isAdditiveReadModifyWrite(
                mlir::memref::StoreOp store, mlir::AliasAnalysis &aliases)
            {
                Operation *def = store.getValue().getDefiningOp();
                if (!def || !isa<mlir::arith::AddFOp>(def))
                    return {};
                if (def->getNumOperands() != 2 ||
                    def->getBlock() != store->getBlock() ||
                    !def->isBeforeInBlock(store))
                    return {};

                for (unsigned side = 0; side < 2; ++side)
                {
                    auto load = def->getOperand(side)
                                    .getDefiningOp<mlir::memref::LoadOp>();
                    if (!load || load.getMemRef() != store.getMemRef() ||
                        load.getIndices().size() != store.getIndices().size() ||
                        load->getBlock() != store->getBlock() ||
                        !load->isBeforeInBlock(def))
                        continue;
                    bool sameCell = true;
                    for (auto [a, b] : llvm::zip(load.getIndices(),
                                                 store.getIndices()))
                        if (!mlir::dhir::equalIndexExpressions(a, b).isProven()) {
                            sameCell = false;
                            break;
                        }
                    if (!sameCell)
                        continue;
                    bool cleanBetween = true;
                    for (Operation *between = load->getNextNode();
                         between != store; between = between->getNextNode())
                        if (!mlir::dhir::interveningOpDisjoint(
                                between, store.getMemRef(), &aliases)) {
                            cleanBetween = false;
                            break;
                        }
                    if (!cleanBetween)
                        continue;

                    llvm::SmallPtrSet<Operation *, 8> seen;
                    if (dependsOnAccumulator(def->getOperand(1 - side), store, seen))
                    {
                        llvm::errs() << "Reduction contribution depends on the "
                                        "accumulator (ordered recurrence); not "
                                        "treating it as a sum\n";
                        continue;
                    }
                    return load;
                }
                return {};
            }

            // A loop whose IV is unused repeats one computation every
            // iteration (e.g. an `iters` convergence loop).  Its iterations
            // address no disjoint data, so partitioning it would make every
            // shard recompute the whole output and the combine would sum the
            // duplicates.  Never select it; let an inner loop carry the
            // parallelism.
            bool isIVInvariantBody(mlir::scf::ForOp loop)
            {
                return loop.getInductionVar().use_empty();
            }

            // Proves SCF loop independence using shared access/alias/slice proofs.
            // Unresolved MayAlias pairs are recorded in runtimeDisjoint when allowed.
            bool isScfLoopIndependent(
                mlir::scf::ForOp loop,
                SmallVectorImpl<std::pair<Value, Value>> *runtimeDisjoint = nullptr,
                bool allowRuntimeDisjoint = false)
            {
                if (!loop.getInitArgs().empty() || !isUnitStep(loop))
                    return false;

                if (isIVInvariantBody(loop))
                {
                    llvm::errs() << "SCF loop body is invariant in its IV "
                                    "(repeat loop); not partitioning it\n";
                    return false;
                }

                Value iv = loop.getInductionVar();
                mlir::dhir::ArrayPartitioningAnalysis analysis(loop, iv);
                auto summary = mlir::dhir::summarizeScalarAccesses(
                    loop, [](Operation *op) {
                        return isa<mlir::scf::ForOp, mlir::scf::IfOp,
                                   mlir::scf::WhileOp>(op);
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
                    else if (isa<mlir::memref::LoadOp,
                                 mlir::affine::AffineLoadOp>(access.op))
                        loads.push_back(access);
                    else
                        return false;
                }

                if (stores.empty())
                    return false;

                auto isSupportedMpiIntWidth = [](Type t) {
                    auto it = dyn_cast<IntegerType>(t);
                    if (!it) return false;
                    unsigned w = it.getWidth();
                    return w == 8 || w == 16 || w == 32 || w == 64;
                };

                llvm::SmallPtrSet<Value, 4> integerTargets;
                for (auto store : stores) {
                    if (analysis.getUnitStrideDimensionAndOffset(store, iv)) continue;
                    if (isa<IntegerType>(store.getValue().getType())) {
                        if (!isSupportedMpiIntWidth(store.getValue().getType()))
                            return false;
                        integerTargets.insert(store.getMemRef());
                        auto matched = matchIntegerCombiner(
                            store.getValue().getDefiningOp());
                        if (!matched) return false;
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
                    if (a == b) return true;
                    auto sep = mlir::dhir::disjointStorage(aliases, a, b);
                    if (sep.isProven()) return true;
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

                llvm::SmallPtrSet<Operation *, 8> rmwLoads;
                for (size_t i = 0; i < stores.size(); ++i) {
                    if (!storeAccesses[i]) {
                        auto mt = dyn_cast<MemRefType>(
                            stores[i].getMemRef().getType());
                        if (!mt || !mt.getLayout().isIdentity())
                            return false;
                        auto rmwLoad = isAdditiveReadModifyWrite(stores[i], aliases);
                        if (!rmwLoad)
                            return false;
                        rmwLoads.insert(rmwLoad);
                    } else if (storeAccesses[i]->second != 0) {
                        return false;
                    }
                    for (size_t j = i; j < stores.size(); ++j) {
                        if (stores[i].getMemRef() != stores[j].getMemRef()) {
                            if (!recordAlias(stores[i].getMemRef(),
                                             stores[j].getMemRef()))
                                return false;
                            continue;
                        }
                        if (bool(storeAccesses[i]) != bool(storeAccesses[j]))
                            return false;
                        if (storeAccesses[i]) {
                            auto mt = dyn_cast<MemRefType>(
                                stores[i].getMemRef().getType());
                            if (!mt || !mt.getLayout().isIdentity())
                                return false;
                            if (!mlir::dhir::disjointIterationSlices(
                                     stores[i].getIndices(),
                                     stores[j].getIndices(), iv).isProven())
                                return false;
                        }
                    }
                }

                for (size_t i = 0; i < stores.size(); ++i) {
                    mlir::memref::StoreOp store = stores[i];
                    for (const auto &load : loads) {
                        if (load.memref == store.getMemRef()) {
                            if (!storeAccesses[i]) {
                                if (!rmwLoads.contains(load.op))
                                    return false;
                                continue;
                            }
                            auto mt = dyn_cast<MemRefType>(load.memref.getType());
                            if (!mt || !mt.getLayout().isIdentity())
                                return false;
                            if (isa<mlir::affine::AffineLoadOp>(load.op) &&
                                !cast<mlir::affine::AffineLoadOp>(load.op)
                                     .getAffineMap().isIdentity())
                                return false;
                            auto loadAccess =
                                analysis.getUnitStrideDimensionAndOffset(
                                    load.op, iv);
                            if (!loadAccess ||
                                loadAccess->first != storeAccesses[i]->first ||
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
                             << (neededGuards.empty() ? "\n"
                                 : " (requires rank-agreed alias guard)\n");
                return true;
            }

            // A rank-1 (flat) output stored as `IV*coeff + base`, coeff != 1,
            // is a scaled slab: shard [s,e) writes [s*coeff+base, e*coeff+base),
            // but the gather slices the raw [s,e) — wrong bytes.  Not fixable
            // with SUM partialReduce (disjoint overwrites, not adds), so leave
            // such loops unpartitioned (serially correct, like spmv/histo).
            // Rejects affine stores whose IV coefficient is not 1 or whose offset is nonzero.
            bool hasScaledFlatSlabStore(mlir::affine::AffineForOp loop)
            {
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

            bool isStencilLoop(Operation *loop, Value iv,
                               const llvm::SmallVector<llvm::SmallVector<Value>> &insouts)
            {
                mlir::dhir::ArrayPartitioningAnalysis analysis(loop, iv);
                for (Value in : insouts[0])
                {
                    auto info = analysis.analyzeArray(in);
                    if (info.haloLeft > 0 || info.haloRight > 0)
                        return true;
                }
                for (Value out : insouts[1])
                {
                    auto info = analysis.analyzeArray(out);
                    if (info.haloLeft > 0 || info.haloRight > 0)
                        return true;
                }
                return false;
            }

            void wrapScfLoop(mlir::scf::ForOp loop, mlir::OpBuilder &builder,
                             int &repId)
            {
                auto insouts = InsOutsAnalysis::getInsandOut(loop);
                bool isStencil =
                    isStencilLoop(loop, loop.getInductionVar(), insouts);

                // A shard nested in serial control flow may feed the next
                // iteration; force a broadcast so its writes stay ordered.
                bool forceBroadcast =
                    loop->getParentOfType<mlir::scf::ForOp>() ||
                    loop->getParentOfType<mlir::scf::WhileOp>();

                builder.setInsertionPoint(loop);
                auto replicateOp = builder.create<mlir::dhir::ReplicateOp>(
                    loop.getLoc(), insouts[0], insouts[1]);
                replicateOp->setAttr("replicateID",
                                     builder.getI64IntegerAttr(repId));
                replicateOp->setAttr(
                    "pattern",
                    builder.getStringAttr(isStencil ? "stencil" : "default"));
                if (forceBroadcast)
                    replicateOp->setAttr("forceBroadcast", builder.getUnitAttr());

                mlir::Block *newBlock =
                    builder.createBlock(&replicateOp.getBodyRegion());
                loop->moveBefore(newBlock, newBlock->end());
                builder.setInsertionPointToEnd(newBlock);
                builder.create<mlir::dhir::YieldOp>(builder.getUnknownLoc());
                llvm::errs() << "Wrapped SCF loop with ReplicateOp (replicateID="
                             << repId << ")\n";
                ++repId;
            }

            // Checks loop independence at its actual nesting depth using affine dependence and AA.
            bool isLoopIndependent(
                mlir::affine::AffineForOp loop,
                SmallVectorImpl<std::pair<Value, Value>> *runtimeDisjoint = nullptr)
            {
                if (loop.getNumRegionIterArgs() != 0)
                    return false;

                llvm::SmallVector<mlir::Operation *, 8> memOpVector;
                bool supported = true;
                loop.getBody()->walk([&](mlir::Operation *op) {
                    if (mlir::isa<mlir::affine::AffineStoreOp,
                                  mlir::affine::AffineLoadOp>(op)) {
                        memOpVector.push_back(op);
                    } else if (mlir::isa<mlir::affine::AffineForOp,
                                         mlir::affine::AffineIfOp,
                                         mlir::affine::AffineYieldOp>(op)) {
                        return;
                    } else if (op->getNumRegions() || !mlir::isMemoryEffectFree(op)) {
                        supported = false;
                    }
                });
                if (!supported || memOpVector.empty())
                    return false;

                mlir::AliasAnalysis aliases(loop->getParentOp());
                for (mlir::Operation *src : memOpVector) {
                    for (mlir::Operation *dst : memOpVector) {
                        auto proof = mlir::dhir::noForwardDependence(
                            src, dst, loop, aliases);
                        if (proof.isProven()) continue;
                        mlir::affine::MemRefAccess a(src), b(dst);
                        if (a.memref != b.memref &&
                            proof.status == mlir::dhir::ProofStatus::Unknown &&
                            runtimeDisjoint &&
                            mlir::dhir::supportsRuntimeDisjointMemRef(a.memref, loop) &&
                            mlir::dhir::supportsRuntimeDisjointMemRef(b.memref, loop)) {
                            auto pair = std::make_pair(a.memref, b.memref);
                            auto rev = std::make_pair(b.memref, a.memref);
                            if (!llvm::is_contained(*runtimeDisjoint, pair) &&
                                !llvm::is_contained(*runtimeDisjoint, rev))
                                runtimeDisjoint->push_back(pair);
                            continue;
                        }
                        return false;
                    }
                }
                return true;
            }

            // Helper function to wrap independent loops with ReplicateOp
            void wrapIndependentLoopsInConverge(
                mlir::affine::AffineForOp outerLoop,
                mlir::OpBuilder &builder,
                int &repId,
                bool allowRuntimeDisjoint = false,
                SmallVectorImpl<std::pair<Value, Value>> *outerGuards = nullptr)
            {
                llvm::SmallVector<mlir::affine::AffineForOp> allInnerLoops;

                // Collect all direct child loops of the outer loop
                // We need to check them at the same nesting level
                for (auto &op : outerLoop.getBody()->getOperations())
                {
                    if (auto innerLoop = mlir::dyn_cast<mlir::affine::AffineForOp>(op))
                    {
                        allInnerLoops.push_back(innerLoop);
                    }
                }

                // Check each inner loop for independence at its actual nesting depth.
                llvm::SmallVector<mlir::affine::AffineForOp> independentLoops;
                for (auto innerLoop : allInnerLoops)
                {
                    // iter_args are invisible to the memory-access dependence
                    // check but are a real loop-carried value dependence: each
                    // iteration feeds the next.  Partitioning such a loop would
                    // need the previous shard's state, so leave it alone.
                    if (innerLoop.getNumRegionIterArgs() != 0)
                    {
                        llvm::errs() << "Inner loop carries iter_args; not wrapping in ReplicateOp\n";
                        continue;
                    }
                    SmallVector<std::pair<Value, Value>> loopGuards;
                    auto *guardSink = (allowRuntimeDisjoint && outerGuards) ? &loopGuards : nullptr;
                    if (!isLoopIndependent(innerLoop, guardSink))
                        continue;
                    bool guardsOk = true;
                    for (auto [a, b] : loopGuards) {
                        if (!mlir::dhir::supportsRuntimeDisjointMemRef(a, outerLoop) ||
                            !mlir::dhir::supportsRuntimeDisjointMemRef(b, outerLoop) ||
                            !RuntimeMemoryGuards::supports(a) ||
                            !RuntimeMemoryGuards::supports(b)) {
                            guardsOk = false;
                            break;
                        }
                    }
                    if (!guardsOk) continue;
                    if (outerGuards) {
                        for (auto pair : loopGuards) {
                            auto rev = std::make_pair(pair.second, pair.first);
                            if (!llvm::is_contained(*outerGuards, pair) &&
                                !llvm::is_contained(*outerGuards, rev))
                                outerGuards->push_back(pair);
                        }
                    }
                    independentLoops.push_back(innerLoop);
                }

                llvm::errs() << "Found " << independentLoops.size()
                             << " independent inner loops to wrap\n";

                // Wrap each independent loop with ReplicateOp
                for (auto forOp : independentLoops)
                {
                    auto insouts = InsOutsAnalysis::getInsandOut(forOp);
                    bool isStencil = isStencilLoop(
                        forOp.getOperation(), forOp.getInductionVar(), insouts);

                    builder.setInsertionPoint(forOp);
                    auto replicateOp = builder.create<mlir::dhir::ReplicateOp>(forOp.getLoc(), insouts[0], insouts[1]);
                    replicateOp->setAttr("replicateID", builder.getI64IntegerAttr(repId));

                    if (isStencil)
                        replicateOp->setAttr("pattern", builder.getStringAttr("stencil"));
                    else
                        replicateOp->setAttr("pattern", builder.getStringAttr("default"));

                    mlir::Region &replicateRegion = replicateOp.getBodyRegion();
                    mlir::Block *newBlock = builder.createBlock(&replicateRegion);

                    forOp->moveBefore(newBlock, newBlock->end());
                    builder.setInsertionPointToEnd(newBlock);
                    builder.create<mlir::dhir::YieldOp>(builder.getUnknownLoc());

                    llvm::errs() << "Wrapped loop with ReplicateOp (replicateID=" << repId << ")\n";
                    ++repId;
                }
            }

            // Returns true if `loop` contains no nested affine.for operations.
            bool isInnermostAffineFor(mlir::affine::AffineForOp loop)
            {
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
            bool firstAffineIndexIsIV(mlir::Operation *memOp, mlir::Value iv)
            {
                AffineMap map;
                mlir::Operation::operand_range operands(memOp->getOperands());
                if (auto ld = mlir::dyn_cast<mlir::affine::AffineLoadOp>(memOp))
                {
                    map = ld.getAffineMap();
                    operands = ld.getMapOperands();
                }
                else if (auto st = mlir::dyn_cast<mlir::affine::AffineStoreOp>(memOp))
                {
                    map = st.getAffineMap();
                    operands = st.getMapOperands();
                }
                else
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

            static mlir::Value affineMemRef(mlir::Operation *op)
            {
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
                bool &needsFullProof)
            {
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

                for (mlir::Operation *store : stores)
                {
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
            bool alreadyReplicated(mlir::affine::AffineForOp loop)
            {
                if (loop.getNumRegionIterArgs() != 0)
                    return false;
                if (loop.getInductionVar().use_empty())
                    return false;
                if (hasScaledFlatSlabStore(loop))
                    return false;
                return checkLoopDependence(loop, 1) == 0;
            }

            // Returns the outermost enclosing affine.for considered by the classifier.
            mlir::affine::AffineForOp
            enclosingTopLevelAffineFor(mlir::affine::AffineForOp loop)
            {
                mlir::affine::AffineForOp top = loop;
                for (mlir::Operation *p = loop->getParentOp(); p;
                     p = p->getParentOp())
                {
                    if (auto f = mlir::dyn_cast<mlir::affine::AffineForOp>(p))
                        top = f;
                    else if (mlir::isa<mlir::func::FuncOp>(p))
                        return top;
                    else
                        return nullptr;
                }
                return nullptr;
            }

            void collectTopLevelAffineFors(
                func::FuncOp funcOp,
                llvm::SmallVectorImpl<mlir::affine::AffineForOp> &out)
            {
                if (funcOp.isExternal())
                    return;
                for (auto &op : funcOp.getBody().front().getOperations())
                {
                    if (auto forOp = mlir::dyn_cast<mlir::affine::AffineForOp>(&op))
                        out.push_back(forOp);
                    else if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(&op);
                             ifOp && ifOp->hasAttr("dhir.rankAgreedGuard"))
                        for (auto &inner : ifOp.thenBlock()->getOperations())
                            if (auto forOp =
                                    mlir::dyn_cast<mlir::affine::AffineForOp>(&inner))
                                out.push_back(forOp);
                }
            }

            // Attempts to fission outer into one loop per output group; records MayAlias guards.
            bool tryDistributeOutputOwnedNest(
                mlir::affine::AffineForOp outer,
                bool canEmitMpiGuard,
                llvm::SmallVectorImpl<mlir::affine::AffineForOp> *createdOut = nullptr,
                llvm::SmallVectorImpl<std::pair<mlir::Value, mlir::Value>> *guardsOut = nullptr)
            {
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

                for (mlir::Operation &op : outer.getBody()->without_terminator())
                {
                    if (mlir::isa<mlir::affine::AffineForOp>(&op))
                    {
                        flushRun();
                        groups.push_back({&op});
                        continue;
                    }
                    // Only reorder affine accesses and pure (non-trapping) ops.
                    if (!mlir::isa<mlir::affine::AffineLoadOp,
                                   mlir::affine::AffineStoreOp>(&op) &&
                        (op.getNumRegions() != 0 || !mlir::isPure(&op)))
                        return false;
                    run.push_back(&op);
                }
                flushRun();

                if (groups.size() < 2)
                    return false;

                // Every group must contain at least one store.
                for (auto &group : groups)
                {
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
                            if (mlir::isa<mlir::memref::StoreOp, mlir::memref::LoadOp>(nested))
                            {
                                // Raw memref operations cannot be verified.
                                unsupported = true;
                                return;
                            }
                            mlir::Value m = affineMemRef(nested);
                            if (!m)
                                return;
                            accesses[m].push_back(nested);
                            touchedBy[m].insert(reinterpret_cast<void *>(
                                static_cast<uintptr_t>(g) + 1));
                            if (mlir::isa<mlir::affine::AffineStoreOp>(nested))
                                written.insert(m);
                        });
                if (unsupported)
                    return false;

                // Do not fission nests the classifier can already partition as a whole.
                mlir::affine::AffineForOp top = enclosingTopLevelAffineFor(outer);
                if (!top || alreadyReplicated(top))
                    return false;

                // Reject definite aliases; defer unresolved cross-group MayAlias pairs to runtime guards.
                mlir::AliasAnalysis aliases(outer->getParentOp());
                llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> neededGuards;
                auto accessItems = accesses.getArrayRef();
                for (unsigned i = 0; i < accessItems.size(); ++i)
                    for (unsigned j = i + 1; j < accessItems.size(); ++j)
                    {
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
                        auto pair = std::make_pair(a, b);
                        auto rev = std::make_pair(b, a);
                        if (!llvm::is_contained(neededGuards, pair) &&
                            !llvm::is_contained(neededGuards, rev))
                            neededGuards.push_back(pair);
                    }

                // Legality: Fission is valid if shared written buffers are indexed
                // by the distributed loop IV on dimension 0, confining dependencies
                // to within each iteration.
                for (auto &entry : accesses)
                {
                    mlir::Value m = entry.first;
                    if (touchedBy[m].size() < 2)
                        continue;
                    if (!written.count(m))
                        continue;
                    for (mlir::Operation *acc : entry.second)
                        if (!firstAffineIndexIsIV(acc, iv))
                        {
                            needsFullProof = true;
                        }
                }

                if (needsFullProof) {
                    // Fission only reverses later-group(i) vs earlier-group(i+k) pairs.
                    llvm::SmallVector<llvm::SmallVector<mlir::Operation *>> memory(groups.size());
                    bool closed = true;
                    for (unsigned g = 0; g < groups.size(); ++g)
                        for (auto *op : groups[g])
                            op->walk([&](mlir::Operation *nested) {
                                if (affineMemRef(nested)) memory[g].push_back(nested);
                                else if (!mlir::isa<mlir::affine::AffineForOp>(nested) &&
                                         (nested->getNumRegions() || !mlir::isPure(nested)))
                                    closed = false;
                            });
                    if (!closed) return false;
                    mlir::AliasAnalysis aliases(outer->getParentOp());
                    for (unsigned later = 1; later < memory.size(); ++later)
                        for (unsigned earlier = 0; earlier < later; ++earlier)
                            for (auto *src : memory[later])
                                for (auto *dst : memory[earlier])
                                    if (!mlir::dhir::noForwardDependence(src, dst, outer, aliases).isProven())
                                        return false;
                }

                // Clone outer for each group and prune ops belonging to other groups.
                mlir::OpBuilder builder(outer);
                for (auto &group : groups)
                {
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
                if (guardsOut)
                {
                    for (auto pair : neededGuards)
                    {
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

            // Distributes output-owned nests innermost-first; emits one alias guard per top-level group after convergence.
            void distributeOutputOwnedNests(mlir::Operation *module)
            {
                auto devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
                bool canEmitMpiGuard = devices && !devices.empty();
                struct FissionGroup {
                    llvm::SmallVector<mlir::Operation *> roots;
                    llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> guards;
                    mlir::Operation *fallback = nullptr;
                };
                llvm::SmallVector<FissionGroup> groups;
                llvm::DenseMap<mlir::Operation *, unsigned> rootToGroup;

                const unsigned kMaxRounds = 16;
                for (unsigned round = 0; round < kMaxRounds; ++round)
                {
                    llvm::SmallVector<mlir::affine::AffineForOp> loops;
                    module->walk<mlir::WalkOrder::PostOrder>(
                        [&](mlir::affine::AffineForOp loop) { loops.push_back(loop); });
                    bool changed = false;
                    for (mlir::affine::AffineForOp loop : loops)
                    {
                        mlir::affine::AffineForOp top = enclosingTopLevelAffineFor(loop);
                        if (!top)
                            continue;
                        mlir::Operation *snapshot = nullptr;
                        unsigned gid = 0;
                        auto it = rootToGroup.find(top.getOperation());
                        if (it == rootToGroup.end())
                            snapshot = top->clone();
                        else
                            gid = it->second;

                        llvm::SmallVector<mlir::affine::AffineForOp> created;
                        llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> guards;
                        if (!tryDistributeOutputOwnedNest(loop, canEmitMpiGuard,
                                                          &created, &guards))
                        {
                            if (snapshot)
                                snapshot->erase();
                            continue;
                        }
                        if (snapshot)
                        {
                            gid = groups.size();
                            groups.emplace_back();
                            groups[gid].roots.push_back(top.getOperation());
                            groups[gid].fallback = snapshot;
                            rootToGroup[top.getOperation()] = gid;
                        }
                        auto &group = groups[gid];
                        if (loop == top)
                        {
                            rootToGroup.erase(top.getOperation());
                            auto pos = llvm::find(group.roots, top.getOperation());
                            if (pos != group.roots.end())
                            {
                                size_t idx = pos - group.roots.begin();
                                group.roots.erase(pos);
                                for (auto c : created)
                                {
                                    group.roots.insert(group.roots.begin() + idx++,
                                                       c.getOperation());
                                    rootToGroup[c.getOperation()] = gid;
                                }
                            }
                        }
                        for (auto pair : guards)
                        {
                            auto rev = std::make_pair(pair.second, pair.first);
                            if (!llvm::is_contained(group.guards, pair) &&
                                !llvm::is_contained(group.guards, rev))
                                group.guards.push_back(pair);
                        }
                        changed = true;
                        break; // Rescan after IR modification.
                    }
                    if (!changed)
                        break;
                }

                for (auto &group : groups)
                {
                    if (group.guards.empty() || group.roots.empty())
                    {
                        if (group.fallback)
                            group.fallback->erase();
                        continue;
                    }
                    mlir::IRRewriter rewriter(module->getContext());
                    mlir::Operation *first = group.roots.front();
                    rewriter.setInsertionPoint(first);
                    mlir::Value safe = emitRankAgreedAliasGuard(
                        rewriter, first->getLoc(), group.guards);
                    auto branch = rewriter.create<mlir::scf::IfOp>(
                        first->getLoc(), safe, /*withElseRegion=*/true);
                    branch->setAttr("dhir.rankAgreedGuard",
                                    rewriter.getUnitAttr());
                    for (mlir::Operation *root : group.roots)
                        root->moveBefore(branch.thenBlock()->getTerminator());
                    branch.elseBlock()->getOperations().insert(
                        branch.elseBlock()->getTerminator()->getIterator(),
                        group.fallback);
                    group.fallback->setAttr("dhir.serialReplicated",
                                            rewriter.getUnitAttr());
                    llvm::errs() << "[fission] emitted rank-agreed alias guard "
                                    "outside fissioned loop group\n";
                }
            }

            // Emits a rank-agreed byte-interval disjointness guard via MPI_Allreduce(MPI_MIN).
            Value emitRankAgreedAliasGuard(
                IRRewriter &rewriter, Location loc,
                ArrayRef<std::pair<Value, Value>> pairs) {
                Value valid = RuntimeMemoryGuards::buildDisjointOrEmptyCondition(
                    rewriter, loc, pairs);
                auto slotType = MemRefType::get({1}, rewriter.getI32Type());
                Value local = rewriter.create<memref::AllocOp>(loc, slotType);
                Value agreed = rewriter.create<memref::AllocOp>(loc, slotType);
                Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
                Value vote = rewriter.create<arith::ExtUIOp>(
                    loc, rewriter.getI32Type(), valid);
                rewriter.create<memref::StoreOp>(loc, vote, local, ValueRange{zero});
                Value world = rewriter.create<mpi::CommWorldOp>(
                    loc, mpi::CommType::get(rewriter.getContext()));
                rewriter.create<mpi::AllReduceOp>(
                    loc, Type(), local, agreed,
                    mpi::MPI_ReductionOpEnum::MPI_MIN, world);
                Value decision = rewriter.create<memref::LoadOp>(
                    loc, agreed, ValueRange{zero});
                rewriter.create<memref::DeallocOp>(loc, local);
                rewriter.create<memref::DeallocOp>(loc, agreed);
                return rewriter.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::ne, decision,
                    rewriter.create<arith::ConstantIntOp>(loc, 0, 32));
            }

            // Interchanges qualifying top-level affine bands before classification.
            LogicalResult hoistParallelReductionNests(mlir::Operation *module, int &repId)
            {
                llvm::SmallVector<mlir::affine::AffineForOp> topLevel;
                module->walk<mlir::WalkOrder::PreOrder>([&](func::FuncOp funcOp) {
                    collectTopLevelAffineFors(funcOp, topLevel);
                });
                llvm::SmallVector<mlir::affine::AffineForOp> remaining = topLevel;
                if (remaining.empty())
                    return success();

                auto devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
                bool canEmitMpiGuard = devices && !devices.empty();

                // Raise a scratch clone so global raising does not perturb SCF scatter matchers.
                IRMapping toScratch;
                OwningOpRef<ModuleOp> scratch(
                    cast<ModuleOp>(module->clone(toScratch)));
                // Temporary nested module owns its symbol table and is erased on exit.
                OpBuilder::atBlockEnd(&module->getRegion(0).front())
                    .insert(scratch->getOperation());
                OpPassManager preparation(ModuleOp::getOperationName());
                preparation.addNestedPass<func::FuncOp>(
                    affine::createRaiseMemrefToAffine());
                if (failed(runPipeline(preparation, scratch->getOperation())))
                    return failure();

                IRMapping toOriginal;
                for (const auto &entry : toScratch.getValueMap())
                    toOriginal.map(entry.second, entry.first);

                for (auto original : remaining)
                {
                    auto trace = [&](StringRef decision) {
                        if (printAffineBandDecisions())
                            llvm::errs() << "[affine-band] " << decision
                                         << " at " << original.getLoc() << "\n";
                    };
                    auto candidate = cast<affine::AffineForOp>(
                        toScratch.lookup(original.getOperation()));
                    auto plan = analyzeAffineBand(candidate, canEmitMpiGuard);
                    if (!plan.proof.isProven()) {
                        trace(plan.proof.reason);
                        continue;
                    }

                    unsigned newRoot = llvm::find(plan.permutation, 0) -
                                       plan.permutation.begin();
                    Value partitionIV = plan.loops[newRoot].getInductionVar();
                    // Require the emitter's dim-0 slab contract before exposing parallelism.
                    ArrayPartitioningAnalysis partition(candidate, partitionIV);
                    bool supported = true;
                    for (Value output : plan.outputs)
                    {
                        auto info = partition.analyzeArray(output);
                        supported &= info.strategy ==
                                         ArrayPartitioningInfo::ROW_PARTITION &&
                                     info.haloLeft == 0 && info.haloRight == 0;
                    }
                    if (!supported) {
                        trace("unsupported-transfer-layout");
                        continue;
                    }

                    SmallVector<std::pair<Value, Value>> mappedGuards;
                    for (auto [a, b] : plan.runtimeDisjoint) {
                        Value origA = toOriginal.lookupOrNull(a);
                        Value origB = toOriginal.lookupOrNull(b);
                        if (!origA || !origB ||
                            !RuntimeMemoryGuards::supports(origA) ||
                            !RuntimeMemoryGuards::supports(origB)) {
                            supported = false;
                            break;
                        }
                        mappedGuards.push_back({origA, origB});
                    }
                    if (!supported) {
                        trace("unsupported-runtime-alias-guard");
                        continue;
                    }

                    // Require every captured value to map back to the original IR.
                    IRMapping mapping;
                    candidate->walk([&](Operation *op) {
                        for (Value operand : op->getOperands()) {
                            Operation *owner = operand.getDefiningOp();
                            if (auto arg = dyn_cast<BlockArgument>(operand))
                                owner = arg.getOwner()->getParentOp();
                            if (!candidate->isAncestor(owner)) {
                                if (Value value = toOriginal.lookupOrNull(operand))
                                    mapping.map(operand, value);
                                else
                                    supported = false;
                            }
                        }
                    });
                    if (!supported) {
                        trace("unmapped-captured-value");
                        continue;
                    }

                    trace(plan.proof.reason);
                    affine::permuteLoops(plan.loops, plan.permutation);
                    if (mappedGuards.empty()) {
                        OpBuilder builder(original);
                        // Map only captures so Region::cloneInto allocates fresh IV block args.
                        builder.clone(*plan.loops[newRoot], mapping);
                    } else {
                        if (hasScaledFlatSlabStore(plan.loops[newRoot])) {
                            trace("scaled-flat-slab");
                            continue;
                        }
                        IRRewriter rewriter(original.getContext());
                        rewriter.setInsertionPoint(original);
                        Value safe = emitRankAgreedAliasGuard(
                            rewriter, original.getLoc(), mappedGuards);
                        auto branch = rewriter.create<scf::IfOp>(
                            original.getLoc(), safe, /*withElseRegion=*/true);
                        branch->setAttr("dhir.rankAgreedGuard",
                                        rewriter.getUnitAttr());
                        rewriter.setInsertionPointToStart(branch.thenBlock());
                        auto permuted = cast<affine::AffineForOp>(
                            rewriter.clone(*plan.loops[newRoot], mapping));
                        auto io = InsOutsAnalysis::getInsandOut(permuted);
                        bool isStencil = isStencilLoop(
                            permuted, permuted.getInductionVar(), io);
                        auto replicate = rewriter.create<dhir::ReplicateOp>(
                            original.getLoc(), io[0], io[1]);
                        replicate->setAttr("replicateID",
                                           rewriter.getI64IntegerAttr(repId++));
                        replicate->setAttr(
                            "pattern",
                            rewriter.getStringAttr(
                                isStencil ? "stencil" : "default"));
                        Block *repBlock = rewriter.createBlock(&replicate.getBodyRegion());
                        permuted->moveBefore(repBlock, repBlock->end());
                        rewriter.setInsertionPointToEnd(repBlock);
                        rewriter.create<dhir::YieldOp>(original.getLoc());
                        rewriter.setInsertionPointToStart(branch.elseBlock());
                        Operation *fallback = rewriter.clone(*original);
                        fallback->setAttr("dhir.serialReplicated",
                                          rewriter.getUnitAttr());
                    }
                    original.erase();
                    llvm::errs() << "Interchanged affine band ("
                                 << plan.loops.size() << " loops): exposed "
                                 << plan.parallelLoops
                                 << " outer parallel dimension(s)"
                                 << (mappedGuards.empty() ? "\n"
                                     : " with rank-agreed alias guard\n");
                }
                return success();
            }

            bool trySCCSplitLoop(mlir::scf::ForOp loop, int &repId,
                                 bool canEmitMpiGuard) {
                for (Operation *p = loop; p; p = p->getParentOp())
                    if (p->hasAttr("dhir.serialReplicated") ||
                        isa<mlir::dhir::ReplicateOp, mlir::dhir::ConvergeOp>(p))
                        return false;

                auto plan = mlir::dhir::analyzeSCCDistribution(loop, canEmitMpiGuard);
                if (!plan.proof.isProven()) return false;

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
                        if (!mt || !mt.getLayout().isIdentity() ||
                            mt.getRank() < 1 || mt.getRank() > 3)
                            return false;
                    }
                    if (!indepWrites.empty() &&
                        getConstantIntValue(loop.getLowerBound()) !=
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
                                    auto acc =
                                        partAnalysis.getUnitStrideDimensionAndOffset(
                                            st.getOperation(),
                                            loop.getInductionVar());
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
                            if (!ok) return false;
                        }
                        for (Operation *op : plan.independentOps) {
                            bool ok = true;
                            op->walk([&](memref::LoadOp ld) {
                                auto it = writeAxes.find(ld.getMemRef());
                                if (it == writeAxes.end()) return;
                                auto acc =
                                    partAnalysis.getUnitStrideDimensionAndOffset(
                                        ld.getOperation(),
                                        loop.getInductionVar());
                                if (!acc || acc->first != it->second ||
                                    acc->second != 0)
                                    ok = false;
                            });
                            if (!ok) return false;
                        }
                    }
                }

                auto storageTypeOf = [&](Type t) -> Type {
                    if (t.isF32() || t.isF64() || t.isInteger(8) ||
                        t.isInteger(16) || t.isInteger(32) || t.isInteger(64))
                        return t;
                    if (t.isInteger(1)) return IntegerType::get(t.getContext(), 8);
                    if (t.isIndex()) return IntegerType::get(t.getContext(), 64);
                    return {};
                };
                SmallVector<Type> storageTypes;
                for (Value v : plan.materializedValues) {
                    Type st = storageTypeOf(v.getType());
                    if (!st) return false;
                    storageTypes.push_back(st);
                }

                IRRewriter rewriter(loop.getContext());
                Location loc = loop.getLoc();
                rewriter.setInsertionPoint(loop);

                auto emitSplit = [&]() -> scf::ForOp {
                    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
                    Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
                    Value diff = rewriter.create<arith::SubIOp>(
                        loc, loop.getUpperBound(), loop.getLowerBound());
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
                        rewriter.create<memref::StoreOp>(
                            loc, v, buf, ValueRange{mapLoop.getInductionVar()});
                    }

                    auto io = InsOutsAnalysis::getInsandOut(mapLoop);
                    rewriter.setInsertionPoint(mapLoop);
                    auto replicate = rewriter.create<mlir::dhir::ReplicateOp>(
                        loc, io[0], io[1]);
                    replicate->setAttr("replicateID",
                                       rewriter.getI64IntegerAttr(repId++));
                    replicate->setAttr("pattern", rewriter.getStringAttr("default"));
                    replicate->setAttr("forceBroadcast", rewriter.getUnitAttr());
                    Block *repBlock = rewriter.createBlock(&replicate.getBodyRegion());
                    mapLoop->moveBefore(repBlock, repBlock->end());
                    rewriter.setInsertionPointToEnd(repBlock);
                    rewriter.create<mlir::dhir::YieldOp>(loc);

                    rewriter.setInsertionPointAfter(replicate);
                    auto foldLoop = rewriter.create<scf::ForOp>(
                        loc, loop.getLowerBound(), loop.getUpperBound(),
                        loop.getStep(), loop.getInitArgs());
                    foldLoop->setAttr("dhir.serialReplicated", rewriter.getUnitAttr());
                    if (!foldLoop.getBody()->empty() &&
                        foldLoop.getBody()->back().hasTrait<OpTrait::IsTerminator>())
                        foldLoop.getBody()->back().erase();
                    rewriter.setInsertionPointToStart(foldLoop.getBody());
                    IRMapping foldMapping;
                    foldMapping.map(loop.getInductionVar(), foldLoop.getInductionVar());
                    for (auto [oldArg, newArg] : llvm::zip(
                             loop.getRegionIterArgs(), foldLoop.getRegionIterArgs()))
                        foldMapping.map(oldArg, newArg);
                    Value idx = rewriter.create<arith::SubIOp>(
                        loc, foldLoop.getInductionVar(), loop.getLowerBound());
                    for (auto [val, buf] : llvm::zip(plan.materializedValues, buffers)) {
                        Value loaded = rewriter.create<memref::LoadOp>(
                            loc, buf, ValueRange{idx}).getResult();
                        if (val.getType().isInteger(1))
                            loaded = rewriter.create<arith::TruncIOp>(
                                loc, val.getType(), loaded);
                        else if (val.getType().isIndex())
                            loaded = rewriter.create<arith::IndexCastOp>(
                                loc, val.getType(), loaded);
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
                    Value safe = emitRankAgreedAliasGuard(
                        rewriter, loc, plan.runtimeDisjoint);
                    auto branch = rewriter.create<scf::IfOp>(
                        loc, loop.getResultTypes(), safe, /*withElseRegion=*/true);
                    branch->setAttr("dhir.rankAgreedGuard",
                                    rewriter.getUnitAttr());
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
                             << (plan.runtimeDisjoint.empty() ? "\n"
                                 : " with rank-agreed alias guard\n");
                return true;
            }

            void sccDistributeLoops(mlir::Operation *module, int &repId,
                                    ArrayRef<mlir::Operation *> skipAncestors) {
                auto devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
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
                    if (!changed) return;
                }
            }

            void runOnOperation() override
            {
                mlir::MLIRContext *context = &getContext();
                auto *module = getOperation();
                mlir::OpBuilder builder(context);

                // Expose outer parallelism (loop interchange) before the nests
                // are classified into Replicate/Converge/Task.
                // Distribute multi-output loop nests before interchange and partitioning.
                int repId = 1;
                distributeOutputOwnedNests(module);
                if (failed(hoistParallelReductionNests(module, repId))) {
                    signalPassFailure();
                    return;
                }

                llvm::SmallVector<mlir::Operation *, 4> toReplicateVector;
                llvm::SmallVector<mlir::Operation *, 4> toConvergeVector;
                llvm::SmallVector<mlir::Operation *, 4> toTaskVector;

                module->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op)
                                                        {
                    if (mlir::isa<func::FuncOp>(op))
                    {
                        auto funcOp = mlir::dyn_cast<func::FuncOp>(op);
                        llvm::SmallVector<mlir::affine::AffineForOp> affineRoots;
                        collectTopLevelAffineFors(funcOp, affineRoots);

                        for (mlir::affine::AffineForOp forOp : affineRoots)
                        {
                            {
                                
                                // Check dependence at depth 1 (outer loop)
                                int outerDep = checkLoopDependence(forOp, 1);
                                
                                // A loop whose IV never reaches its body repeats
                                // one computation (an `iters` loop).  Its
                                // iterations address no disjoint data, so the
                                // dependence test reports no conflict even though
                                // partitioning it is unsound: every shard would
                                // recompute the whole output and the reduction
                                // combine would sum those duplicates (spmv/histo
                                // came out scaled by the shard count).
                                //
                                // Distributing an *inner* loop instead was tried
                                // (route the nest to the ConvergeOp path).  With
                                // the shard-local scatter loop now kept serial it
                                // no longer races, but the MPI partialReduce
                                // combine is still wrong for these two:
                                //  - spmv writes arg8[arg7[i]] as a pure OVERWRITE.
                                //    The combine seeds shard 0 with the old arg8
                                //    and SUMS, so every output position that a
                                //    non-root shard owns comes out as
                                //    arg8_old + value (≈3/4 of outputs → 854 errs).
                                //    A disjoint overwrite must zero-seed ALL
                                //    shards, not sum onto shard 0's copy.
                                //  - histo is an i8 saturating scatter-ADD and
                                //    under-counts (24935) — its in-kernel zeroing
                                //    loop is partitioned alongside the count loop.
                                // Both need the combine reworked per scatter kind;
                                // until then keep the whole nest unpartitioned so
                                // every rank redundantly computes the correct
                                // result (correct, no speedup — like cutcp/lbm).
                                bool ivRepeatLoop = forOp.getInductionVar().use_empty();

                                if (outerDep == 1) // Outer loop has dependence
                                {
                                    // Collect all inner loops
                                    llvm::SmallVector<mlir::affine::AffineForOp> innerLoops;
                                    forOp.walk<mlir::WalkOrder::PreOrder>([&](mlir::affine::AffineForOp innerOp)
                                    {
                                        if (innerOp != forOp) // Skip the outer loop itself
                                        {
                                            innerLoops.push_back(innerOp);
                                        }
                                    });

                                    auto devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
                                    bool canGuard = devices && !devices.empty();
                                    bool hasParallelizableInner = false;
                                    for (auto innerLoop : innerLoops)
                                    {
                                        SmallVector<std::pair<Value, Value>> pairs;
                                        if (isLoopIndependent(innerLoop, canGuard ? &pairs : nullptr))
                                        {
                                            bool ok = true;
                                            for (auto [a, b] : pairs)
                                                ok &= mlir::dhir::supportsRuntimeDisjointMemRef(a, forOp) &&
                                                      mlir::dhir::supportsRuntimeDisjointMemRef(b, forOp) &&
                                                      RuntimeMemoryGuards::supports(a) &&
                                                      RuntimeMemoryGuards::supports(b);
                                            if (ok) {
                                                hasParallelizableInner = true;
                                                break;
                                            }
                                        }
                                    }
                                    
                                    // Wrap with ConvergeOp if there are parallelizable inner loops
                                    if(hasParallelizableInner)
                                        toConvergeVector.push_back(forOp);
                                    else
                                    {
                                        // If it contains dependence at both level, 
                                        // Wrap the whole loop nest with taskOp.
                                        toTaskVector.push_back(forOp); 
                                        llvm::errs() << "---- Wrapping with TaskOp ----\n";
                                    }
                                        
                                }
                                else if (outerDep == 0) // No dependence in outer loop
                                {
                                    // Fully parallelizable - wrap with ReplicateOp.
                                    // iter_args are not visible to the memory-access
                                    // dependence check, yet they carry a value from
                                    // one iteration to the next, so a loop that has
                                    // them is not parallelizable: it is left
                                    // unpartitioned and then runs, unchanged, on
                                    // every rank.
                                    if (forOp.getNumRegionIterArgs() != 0)
                                    {
                                        llvm::errs() << "Loop carries iter_args; leaving it unpartitioned\n";
                                    }
                                    else if (ivRepeatLoop)
                                    {
                                        llvm::errs() << "Loop body is invariant in its IV "
                                                        "(repeat loop); leaving it unpartitioned\n";
                                    }
                                    else if (hasScaledFlatSlabStore(forOp))
                                    {
                                        llvm::errs() << "Loop writes a scaled/offset flat slab "
                                                        "(gather cannot represent it); leaving it "
                                                        "unpartitioned\n";
                                    }
                                    else
                                        toReplicateVector.push_back(forOp);
                                }
                                else // outerDep == 2, dependence check inconclusive
                                {
                                    // The affine test could not prove independence
                                    // (e.g. lbm's ping-pong stream/collide carries a
                                    // cross-iteration dependence it can't resolve).
                                    // Previously this called exit(0), which killed
                                    // the process before the module was ever
                                    // emitted — the kernel object came out empty and
                                    // every downstream link failed with "undefined
                                    // reference".  Fall back to the same safe
                                    // behavior as the unpartitionable cases above:
                                    // leave the loop unwrapped so it runs unchanged
                                    // on every rank (correct, no speedup).
                                    llvm::errs() << "Dependence analysis inconclusive; "
                                                    "leaving it unpartitioned\n";
                                }
                            }
                        }
                    } });



                // Generate Individual Tasks
                for(auto task: toTaskVector)
                {
                    
                }
                
                // Create ReplicateOp for fully parallelizable loops
                for (auto op : toReplicateVector)
                {
                    affine::AffineForOp forOp = mlir::dyn_cast<affine::AffineForOp>(op);
                    auto insouts = InsOutsAnalysis::getInsandOut(forOp);
                    bool isStencil = isStencilLoop(
                        forOp.getOperation(), forOp.getInductionVar(), insouts);

                    builder.setInsertionPoint(forOp);
                    auto replicateOp = builder.create<mlir::dhir::ReplicateOp>(forOp.getLoc(), insouts[0], insouts[1]);
                    replicateOp->setAttr("replicateID", builder.getI64IntegerAttr(repId));
                    replicateOp->setAttr(
                        "pattern",
                        builder.getStringAttr(isStencil ? "stencil" : "default"));

                    mlir::Region &replicateRegion = replicateOp.getBodyRegion();
                    mlir::Block *newBlock = builder.createBlock(&replicateRegion);

                    forOp->moveBefore(newBlock, newBlock->end());
                    builder.setInsertionPointToEnd(newBlock);
                    builder.create<mlir::dhir::YieldOp>(builder.getUnknownLoc());
                    ++repId;
                }

                // Extracted Rodinia kernels predominantly use scf.for.  Select
                // the outermost conservatively independent loops, including
                // loops nested in serial SCF control flow.  Do not create a
                // nested replicate when an already-selected affine/SCF loop
                // owns the same computation.  A task nested under a
                // loop-carried scf.for is deliberately left serial: the
                // carried values define iteration state (including ping-pong
                // buffers), and DHIR has no contract for cloning or swapping
                // that state across shards.
                auto devicesAttr = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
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
                         parent = parent->getParentOp())
                    {
                        if (auto carried = dyn_cast<mlir::scf::ForOp>(parent);
                            carried && !carried.getInitArgs().empty())
                        {
                            llvm::errs()
                                << "Leaving SCF loop under loop-carried ancestor "
                                << "unpartitioned\n";
                            return;
                        }
                        if (llvm::is_contained(toReplicateVector, parent) ||
                            llvm::is_contained(toConvergeVector, parent))
                            return;
                    }

                    for (const auto &selected : scfCandidates)
                        if (selected.loop->isProperAncestor(loop))
                            return;

                    SmallVector<std::pair<Value, Value>> guards;
                    if (isScfLoopIndependent(loop, &guards, canGuardScf))
                        scfCandidates.push_back({loop, std::move(guards)});
                });

                // Hoist rank-agreed alias guards above enclosing serial loops when safe.
                llvm::MapVector<Operation *, SmallVector<std::pair<Value, Value>>> hoistedGuards;
                llvm::DenseMap<Operation *, Operation *> savedFallbacks;
                for (auto &cand : scfCandidates) {
                    if (cand.guards.empty())
                        continue;
                    Operation *hoistRoot = nullptr;
                    for (Operation *parent = cand.loop->getParentOp(); parent;
                         parent = parent->getParentOp()) {
                        if (!isa<scf::ForOp, scf::WhileOp>(parent)) continue;
                        if (parent->hasAttr("dhir.serialReplicated") ||
                            isa<mlir::dhir::ReplicateOp>(parent))
                            break;
                        bool hasPriorTransform = false;
                        parent->walk([&](Operation *nested) {
                            if (isa<mlir::dhir::ReplicateOp,
                                    mlir::dhir::ConvergeOp>(nested) ||
                                nested->hasAttr("dhir.rankAgreedGuard")) {
                                hasPriorTransform = true;
                                return WalkResult::interrupt();
                            }
                            return WalkResult::advance();
                        });
                        if (hasPriorTransform) break;
                        bool allOutside = llvm::all_of(cand.guards, [&](auto pair) {
                            return mlir::dhir::supportsRuntimeDisjointMemRef(pair.first, parent) &&
                                   mlir::dhir::supportsRuntimeDisjointMemRef(pair.second, parent) &&
                                   RuntimeMemoryGuards::supports(pair.first) &&
                                   RuntimeMemoryGuards::supports(pair.second);
                        });
                        if (!allOutside) break;
                        hoistRoot = parent;
                    }
                    Operation *guardTarget = hoistRoot ? hoistRoot : cand.loop.getOperation();
                    auto &list = hoistedGuards[guardTarget];
                    for (auto pair : cand.guards) {
                        auto rev = std::make_pair(pair.second, pair.first);
                        if (!llvm::is_contained(list, pair) &&
                            !llvm::is_contained(list, rev))
                            list.push_back(pair);
                    }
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
                    Value safe = emitRankAgreedAliasGuard(
                        guardRewriter, thenOp->getLoc(), kv.second);
                    auto branch = guardRewriter.create<scf::IfOp>(
                        thenOp->getLoc(), thenOp->getResultTypes(), safe,
                        /*withElseRegion=*/true);
                    branch->setAttr("dhir.rankAgreedGuard",
                                    guardRewriter.getUnitAttr());
                    if (!branch.thenBlock()->empty() &&
                        branch.thenBlock()->back().hasTrait<OpTrait::IsTerminator>())
                        branch.thenBlock()->back().erase();
                    if (!branch.elseBlock()->empty() &&
                        branch.elseBlock()->back().hasTrait<OpTrait::IsTerminator>())
                        branch.elseBlock()->back().erase();
                    thenOp->moveBefore(branch.thenBlock(), branch.thenBlock()->end());
                    guardRewriter.setInsertionPointToEnd(branch.thenBlock());
                    if (thenOp->getNumResults() > 0)
                        guardRewriter.create<scf::YieldOp>(
                            thenOp->getLoc(), thenOp->getResults());
                    else
                        guardRewriter.create<scf::YieldOp>(thenOp->getLoc());
                    branch.elseBlock()->getOperations().insert(
                        branch.elseBlock()->end(), fallback);
                    fallback->setAttr("dhir.serialReplicated",
                                      guardRewriter.getUnitAttr());
                    guardRewriter.setInsertionPointToEnd(branch.elseBlock());
                    if (fallback->getNumResults() > 0)
                        guardRewriter.create<scf::YieldOp>(
                            thenOp->getLoc(), fallback->getResults());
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

                // Split remaining mixed loops without perturbing affine Replicate/Converge candidates.
                SmallVector<mlir::Operation *> sccSkip;
                sccSkip.append(toReplicateVector.begin(), toReplicateVector.end());
                sccSkip.append(toConvergeVector.begin(), toConvergeVector.end());
                sccDistributeLoops(module, repId, sccSkip);

                // Create ConvergeOp for loops with dependencies
                auto devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
                bool canEmitMpiGuard = devices && !devices.empty();
                int taskId = 1;
                for (auto op : toConvergeVector)
                {
                    affine::AffineForOp forOp = mlir::dyn_cast<affine::AffineForOp>(op);

                    IRRewriter guardRewriter(forOp.getContext());
                    guardRewriter.setInsertionPoint(forOp);
                    Operation *savedFallback = canEmitMpiGuard ? forOp->clone() : nullptr;

                    // Wrap independent inner loops before creating ConvergeOp.
                    SmallVector<std::pair<Value, Value>> convergeGuards;
                    wrapIndependentLoopsInConverge(
                        forOp, builder, repId, canEmitMpiGuard, &convergeGuards);

                    // NOW: Create the ConvergeOp and move the outer loop into it
                    auto insouts = InsOutsAnalysis::getInsandOut(forOp);

                    builder.setInsertionPoint(forOp);
                    auto convergeOp = builder.create<mlir::dhir::ConvergeOp>(forOp.getLoc(), insouts[0], insouts[1]);
                    convergeOp->setAttr("ConvergeID", builder.getI64IntegerAttr(taskId));

                    mlir::Region &ConvergeRegion = convergeOp.getBodyRegion();
                    mlir::Block *newBlock = builder.createBlock(&ConvergeRegion);

                    forOp->moveBefore(newBlock, newBlock->end());
                    builder.setInsertionPointToEnd(newBlock);
                    builder.create<mlir::dhir::YieldOp>(builder.getUnknownLoc());

                    if (!convergeGuards.empty() && savedFallback &&
                        convergeOp->getNumResults() == 0) {
                        guardRewriter.setInsertionPoint(convergeOp);
                        Value safe = emitRankAgreedAliasGuard(
                            guardRewriter, convergeOp.getLoc(), convergeGuards);
                        auto branch = guardRewriter.create<scf::IfOp>(
                            convergeOp.getLoc(), safe, /*withElseRegion=*/true);
                        branch->setAttr("dhir.rankAgreedGuard",
                                        guardRewriter.getUnitAttr());
                        convergeOp->moveBefore(branch.thenBlock()->getTerminator());
                        branch.elseBlock()->getOperations().insert(
                            branch.elseBlock()->getTerminator()->getIterator(),
                            savedFallback);
                        savedFallback->setAttr("dhir.serialReplicated",
                                               guardRewriter.getUnitAttr());
                        llvm::errs() << "[converge] emitted rank-agreed alias guard outside loop\n";
                    } else if (savedFallback) {
                        savedFallback->erase();
                    }

                    ++taskId;
                }

            }
        };
    }
}
