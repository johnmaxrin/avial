#include "analysis/kernelPlacement.h"

#include "analysis/accessDependence.h"
#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/bodyWrites.h"
#include "analysis/bufferAvailability.h"
#include "analysis/collectiveControl.h"
#include "analysis/depGraph.h"
#include "analysis/integerScatterAnalysis.h"
#include "analysis/opCost.h"
#include "analysis/placementDemand.h"
#include "analysis/polyhedralAnalysis.h"
#include "analysis/projectedLoop.h"
#include "analysis/window.h"
#include "analysis/reduction.h"
#include "analysis/scheduleObservations.h"
#include "analysis/shardRegion.h"
#include "includes/clusterConfig.h"
#include "includes/dhirOps.h"
#include "includes/memrefLayout.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include <map>

namespace mlir::dhir {

SmallVector<bool> convergenceObservations(const KernelDescription &loop,
                                          const KernelPlacements &placements) {
  SmallVector<bool> observe(loop.outputs.size(), true);
  if (loop.unknownEffects)
    return observe;

  // Only fields written exclusively by partitioned groups use per-field
  // completion. A direct or ordered writer, even through a view, keeps the
  // exit deadline. The ownership plan must still prove any actual retention.
  Region &body = loop.source->getRegion(0);
  DenseSet<Value> partitioned, other;
  for (const auto &access : loop.accesses) {
    if (!access.writes)
      continue;
    SmallVector<Value> bases;
    if (!collectUnderlyingMemRefs(access.value, bases, &body))
      return observe;
    Operation *writer = body.front().findAncestorOpInBlock(*access.site);
    auto it = placements.find(writer);
    bool perField = it != placements.end() && it->second.axes &&
                    it->second.execution == KernelPlacement::Split;
    (perField ? partitioned : other).insert(bases.begin(), bases.end());
  }
  for (auto [i, out] : llvm::enumerate(loop.outputs))
    observe[i] = !partitioned.contains(out) || other.contains(out);
  return observe;
}

// Expose only a single exact fold to the loop builder. A reduction iterator
// alone does not justify reassociation. Inspect the actual payload and maps
// before converting, then require the ordinary scatter proof on the result.
bool canExposeIntegerFold(const KernelDescription &k) {
  if (k.domain.size() != 1 || k.domain.front().order != KernelAxis::Reduction ||
      k.domain.front().trips <= 0 || !k.purePayload || k.sideWrites ||
      k.unknownEffects || k.outputs.size() != 1 || !k.captured.empty() ||
      k.operandCount < 2 || k.accesses.size() != k.operandCount)
    return false;
  auto &out = k.operands().back();
  auto type = dyn_cast<MemRefType>(out.value.getType());
  if (!out.writes || !out.reads || !type || type.getRank() != 1 ||
      type.getDimSize(0) != 1 || !type.getLayout().isIdentity() ||
      !type.getElementType().isSignlessInteger() || !out.map ||
      out.map.getNumResults() != 1 || out.map.getResult(0) != 0)
    return false;
  for (const auto &input : k.operands().drop_back()) {
    auto mem = dyn_cast<MemRefType>(input.value.getType());
    if (!mem || input.value == out.value || input.writes || !input.map ||
        !input.map.isIdentity() || mem.getRank() != 1 ||
        mem.getDimSize(0) != k.domain.front().trips)
      return false;
  }
  auto &body = k.source->getRegion(0).front();
  auto *yield = body.getTerminator();
  if (yield->getNumOperands() != 1 || body.getNumArguments() != k.operandCount)
    return false;
  auto combiner = matchIntegerCombiner(yield->getOperand(0).getDefiningOp());
  Value prior = body.getArguments().back();
  return combiner && (combiner->lhs == prior) != (combiner->rhs == prior) &&
         llvm::all_of(prior.getUsers(), [&](Operation *user) {
           return llvm::is_contained(combiner->ops, user);
         });
}

bool hasHalo(Operation *loop) {
  auto kernel = describeKernel(loop);
  ArrayPartitioningAnalysis analysis(loop, kernel.domain.front().iv);
  return llvm::any_of(kernel.accesses, [&](const auto &access) {
    auto info = analysis.analyzeArray(access.value);
    return info.haloLeft || info.haloRight;
  });
}
// Histogram loops often use affine reads and data-dependent memref stores.
// The lowered SCF form must also pass the exact scatter check.
bool isIntegerScatter(affine::AffineForOp loop) {
  if (loop.getStepAsInt() != 1 || loop.getNumRegionIterArgs() ||
      loop.getInductionVar().use_empty())
    return false;
  llvm::SmallPtrSet<Value, 4> targets;
  auto check = loop.walk([&](Operation *op) {
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (!supportsPartitionTransfer(store.getMemRefType()) ||
          !store.getMemRefType().getLayout().isIdentity())
        return WalkResult::interrupt();
      targets.insert(store.getMemRef());
    } else if (!isa<affine::AffineForOp, affine::AffineLoadOp, memref::LoadOp,
                    scf::IfOp, scf::WhileOp>(op) &&
               !isMemoryEffectFree(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (targets.empty() || check.wasInterrupted())
    return false;
  auto proof = analyzeIntegerScatter(loop, targets);
  // The affine entry guard can compare arguments of this function only.
  auto argument = [&](Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == loop->getBlock() &&
           supportsRuntimeDisjointLayout(v);
  };
  return proof.proof.isProven() &&
         llvm::all_of(proof.runtimeDisjoint, [&](auto pair) {
           return argument(pair.first) && argument(pair.second);
         });
}

// A loop can be split if its iterations are independent and each writes only
// the row its index picks, of every buffer it writes: then the rows between
// a node's first and last iteration are all it has to send, and no other
// node writes them.
SplitCheck checkSplit(affine::AffineForOp loop, bool singleCPU) {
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
  if (constantBounds &&
      loop.getConstantUpperBound() <= loop.getConstantLowerBound()) {
    check.noWork = true;
    return cannot("it has no iterations");
  }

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
        return cannot("its bounds are not constant and it writes a buffer that "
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
  if (!writes) {
    check.noWork = true;
    return cannot("it writes no buffer");
  }
  check.canSplit = true;
  return check;
}

// The runtime alternative to proving coverage from an unconditional
// access. Hoist one test around the entire time loop, never across a
// definition of a bound or descriptor. RankAgreement has checked the
// original domain and descriptors. Only speculate pure affine maps.
bool canCheckExtent(affine::AffineForOp loop, Value out) {
  auto root = loop->getParentOfType<affine::AffineForOp>();
  if (!root)
    root = loop;
  auto map = loop.getUpperBoundMap();
  return !root.getNumResults() && loop.hasConstantLowerBound() &&
         loop.getConstantLowerBound() >= 0 && !loop.hasConstantUpperBound() &&
         map.getNumResults() == 1 && map.getResult(0).isPureAffine() &&
         definedOutsideScope(out, root) &&
         llvm::all_of(loop.getUpperBoundOperands(),
                      [&](Value v) { return definedOutsideScope(v, root); });
}

// A column or a triangular pivot may be transferable even when a
// row-only view would change the meaning of reads in the same body.
bool canShardAxis(affine::AffineForOp loop) {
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
        return !coversPartitionInterval(iv, it.first, it.second) &&
               !canCheckExtent(loop, it.first);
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

std::optional<ScfShardPlan> planScfLoop(scf::ForOp loop, bool allowGuards,
                                        StringRef *reason) {
  auto refuse = [&](StringRef why) {
    if (reason)
      *reason = why;
    return std::nullopt;
  };
  if (!hasUniformDistributionDomain(loop))
    return refuse("cannot prove uniform control, bounds and buffer shapes");
  if (!hasSupportedScalarSources(loop))
    return refuse("cannot establish scalar sources for distributed execution");
  auto plan = analyzeScfShard(loop, reason);
  if (!plan)
    return std::nullopt;
  if (!allowGuards &&
      (!plan->runtimeDisjoint.empty() || !plan->extents.empty()))
    return refuse("partitioning requires runtime alias or extent checks");
  for (auto [a, b] : plan->runtimeDisjoint)
    if (!supportsRuntimeDisjointMemRef(a, loop) ||
        !supportsRuntimeDisjointMemRef(b, loop))
      return refuse("cannot check buffer disjointness at runtime");
  return plan;
}

bool canBuildRows(scf::ForOp loop, const ScfShardPlan &proof) {
  if (proof.hasReduction || !proof.extents.empty())
    return false;
  SmallVector<BufferAccess> accesses;
  if (collectBufferAccesses(loop, accesses))
    return false;
  return llvm::all_of(accesses, [&](const BufferAccess &access) {
    return !access.isWrite ||
           (access.usesRow(loop.getInductionVar()) &&
            usesOnlyRow(loop, access.memref, loop.getInductionVar()) &&
            coversPartitionInterval(loop.getInductionVar(), access.memref, 0));
  });
}

namespace {
// A projected pointwise band needs no producer/consumer window proof. The
// loop description already checks positive static ranges, full stores and
// disjoint coordinates. Require every read to cover that same domain too.
static bool canStageBand(const KernelDescription &kernel) {
  return llvm::all_of(kernel.operands(), [&](const KernelAccess &access) {
    auto type = dyn_cast<MemRefType>(access.value.getType());
    return type && supportsSlabExchange(kernel.source, type);
  });
}

static bool isPointwiseBand(const KernelDescription &kernel) {
  if (kernel.domain.size() < 2 || !canStageBand(kernel) ||
      !llvm::all_of(kernel.domain, [](const KernelAxis &axis) {
        return axis.order == KernelAxis::Parallel;
      }))
    return false;
  for (const KernelAccess &access : kernel.operands()) {
    auto type = cast<MemRefType>(access.value.getType());
    if (!access.map || !access.map.isIdentity())
      return false;
    for (auto [dim, axis] : llvm::enumerate(kernel.domain))
      if (type.getDimSize(dim) != axis.trips)
        return false;
  }
  return true;
}

} // namespace

// Preserve the time domain when the entire body is one independent
// rectangular update of a private field. Interchanging time into each
// point would lose the zero-trip bypass and hide the per-step work.
std::optional<KernelDescription> repeatedPointwiseUpdate(Operation *loop) {
  if (!isa<scf::ForOp, affine::AffineForOp>(loop) || loop->getNumResults() ||
      !isa<func::FuncOp>(loop->getParentOp()))
    return std::nullopt;
  auto body = loop->getRegion(0).front().without_terminator();
  if (!llvm::hasSingleElement(body))
    return std::nullopt;
  auto *update = &*body.begin();
  auto kernel = describeProjectedLoop(update);
  if (!kernel || !isPointwiseBand(*kernel) || kernel->outputs.size() != 1 ||
      !kernel->operands().back().reads ||
      !isPrivateAllocation(kernel->outputs.front(), loop->getParentOp()) ||
      !definedOutsideScope(kernel->outputs.front(), loop) ||
      !hasUniformDistributionDomain(update) ||
      !hasSupportedScalarSources(update))
    return std::nullopt;
  return kernel;
}

// Prove every operand occurrence can be realized independently. Before
// bufferization we know tensor shapes and maps, but no storage layout.
int64_t projectedAxis(const KernelDescription &kernel, int64_t preferred,
                      bool windows, std::string *reason) {
  auto reject = [&](const Twine &why) -> int64_t {
    if (reason)
      *reason = why.str();
    return -1;
  };
  if (kernel.sideWrites)
    return reject("cannot partition side writes in the payload");
  if (kernel.outputs.empty())
    return -1;
  auto outermost = [](Value value) -> int64_t {
    auto type = dyn_cast<ShapedType>(value.getType());
    if (!type || !type.hasRank())
      return -1;
    auto shape = type.getShape();
    return llvm::find_if(shape, [](int64_t extent) { return extent != 1; }) -
           shape.begin();
  };
  auto first = llvm::find_if(kernel.operands(),
                             [](const KernelAccess &op) { return op.writes; });
  if (first == kernel.operands().end() || !first->map)
    return reject("missing output indexing map");
  int64_t axis = preferred >= 0 ? preferred : outermost(first->value);
  if (axis < 0 || axis >= first->map.getNumResults()) {
    if (llvm::all_of(kernel.domain,
                     [](const KernelAxis &axis) { return axis.trips == 1; }))
      return -1; // A single point has no parallel work to lose.
    return reject("no non-unit output dimension to partition");
  }
  auto projected = dyn_cast<AffineDimExpr>(first->map.getResult(axis));
  if (!projected)
    return reject("output index does not project a single iterator");
  unsigned dim = projected.getPosition();
  if (dim >= kernel.domain.size() ||
      kernel.domain[dim].order != KernelAxis::Parallel)
    return reject("output iterator is not known to be parallel");
  if (kernel.domain[dim].trips < 0)
    return reject("cannot prove a static trip count for the split");
  if (kernel.domain[dim].trips < 2)
    return -1;
  for (auto [i, operand] : llvm::enumerate(kernel.operands())) {
    Type type = operand.value.getType();
    auto slice = projectAccess(kernel, operand, dim, windows);
    if (!slice || (preferred >= 0 && isa<TensorType>(type)))
      return reject("cannot project operand " + Twine(i) + " along iterator " +
                    Twine(dim));
    if (auto memref = dyn_cast<MemRefType>(type);
        memref && slice->axis >= 0 && !memref.isStrided())
      return reject("cannot slice the layout of operand " + Twine(i));
    if (operand.writes &&
        (slice->axis < 0 ||
         (preferred < 0 && slice->axis != outermost(operand.value)) ||
         (preferred >= 0 &&
          !supportsSlabExchange(kernel.source, cast<MemRefType>(type)))))
      return reject("output operand " + Twine(i) +
                    " does not support the common split");
  }
  return dim;
}

namespace {
// Ignoring an old scalar does not prove that the writes cover the view.
// Match dynamic bounds to the actual descriptor used to drive the loop.
static bool coversInit(const KernelDescription &kernel,
                       const KernelAccess &init) {
  auto type = dyn_cast<MemRefType>(init.value.getType());
  AffineMap map = init.map;
  if (!type || !init.writes || !map ||
      !map.isProjectedPermutation(/*allowZeroInResults=*/true) ||
      llvm::is_contained(kernel.captured, init.value) ||
      kernel.unknownEffects || map.getNumResults() != type.getRank())
    return false;
  for (auto [i, result] : llvm::enumerate(map.getResults())) {
    if (isa<AffineConstantExpr>(result)) {
      if (type.getDimSize(i) != 1)
        return false;
      continue;
    }
    auto &axis = kernel.domain[cast<AffineDimExpr>(result).getPosition()];
    if (type.isDynamicDim(i)) {
      if (axis.extentOf != init.value ||
          axis.dimension != static_cast<int64_t>(i))
        return false;
    } else if (type.getDimSize(i) != axis.trips)
      return false;
  }
  for (auto [dim, axis] : llvm::enumerate(kernel.domain))
    if (!map.isFunctionOfDim(dim) && axis.trips <= 0)
      return false;
  return true;
}

static bool overwritesInit(const KernelDescription &kernel,
                           const KernelAccess &init) {
  return !init.reads && coversInit(kernel, init);
}

using Place = KernelPlacement;
using Assignment = Place::Execution;
struct Footprint {
  Value view;
  int64_t axis = -1;
  bool rootSeed = false;
  bool preserveHoles = false;
  int64_t extra = 0;
  // Preserve the occurrence when an axis trial changes a reader's map.
  unsigned operand = UINT_MAX;
};
struct Use {
  unsigned consumer;
  Footprint part;
  Operation *backedge = nullptr;
  bool viaHostCopy = false;
  bool exact = false;
};
struct Version {
  unsigned owner;
  Footprint part;
  SmallVector<Use, 2> uses;
  bool serial = false, observable = false, covers = false;
};
struct Trial {
  Place *plan;
  SmallVector<Footprint, 4> reads;
  SmallVector<unsigned, 2> produced;
  llvm::SmallSetVector<unsigned, 4> sources;
  llvm::SmallSetVector<unsigned, 2> snapshots;
  // Exact versions required by a host duplicate, apart from inputs already
  // common independently of the assignment.
  llvm::SmallSetVector<unsigned, 2> deliveries;
  bool duplicate = false, root = true;
  int64_t work = 0;
  double splitCost = 0, splitStaging = 0, rootStaging = 0;
  double multiplicity = 1;
  double retainedTrips = 1;
  bool known = true;
};

static double transferBytes(MemRefType type) {
  if (!type || !type.hasStaticShape() || !type.getElementType().isIntOrFloat())
    return 0;
  double bytes = llvm::divideCeil(type.getElementTypeBitWidth(), 8);
  for (auto n : type.getShape())
    bytes *= n;
  return bytes;
}

bool inLoop(Operation *op) {
  return op->getParentOfType<LoopLikeOpInterface>() != nullptr;
}

// Keep a uniform, independent initialization on all hosts. A mapped payload
// with constant inputs is also an initializer only for private storage outside
// a loop. Scalar captures must agree even for an otherwise pure fill.
bool commonInitializer(const KernelDescription &kernel) {
  if (!kernel.purePayload || kernel.sideWrites ||
      !hasSupportedScalarSources(kernel.source, PayloadPlacement::EveryNode))
    return false;
  for (const auto &operand : kernel.operands()) {
    if (operand.writes && operand.reads)
      return false;
    if (operand.writes || !isa<BaseMemRefType>(operand.value.getType()))
      continue;
    SmallVector<Value> bases;
    if (inLoop(kernel.source) ||
        !collectUnderlyingMemRefs(operand.value, bases, nullptr, nullptr,
                                  ViewTraversal::Contained) ||
        !llvm::all_of(bases, isDefinedConstantGlobal) ||
        !llvm::all_of(kernel.outputs, [](Value out) {
          SmallVector<Value> outputs;
          return collectUnderlyingMemRefs(out, outputs, nullptr, nullptr,
                                          ViewTraversal::Contained) &&
                 llvm::all_of(outputs, isFreshAllocation);
        }))
      return false;
  }
  return true;
}

// A source trial changes placement but never mutates the IR. Index reaching
// versions in source order. Each use is connected to its possible suppliers
// once, so a chain reusing two buffers has the same search cost as fresh SSA
// buffers. At region joins retain every possible supplier. A partial write
// cannot remove an earlier version without a coverage proof.
class PlacementSearch {
  Operation *scope;
  ArrayRef<TargetDeviceSpecAttr> devices;
  const LoopRecipes &loops;
  KernelPolicy policy;
  KernelPlacements plans;
  std::vector<Trial> trials;
  std::vector<Version> versions;
  // Each snapshot belongs to a single entry base, version and lifetime.
  // Track the number of split consumers so a move only pays for the first
  // peer (or saves the last one), without rescanning an input's fan-out.
  struct Snapshot {
    double work;
    unsigned readers = 0;
  };
  std::vector<Snapshot> snapshots;
  struct EntryBlock {
    DenseMap<Value, unsigned> acquired;
    DenseSet<Value> supplied;
    void clear() {
      acquired.clear();
      supplied.clear();
    }
  };
  struct LoopInputs {
    DenseMap<Value, unsigned> invariant;
    DenseSet<Value> writes;
    bool unknown = false;
  };
  DenseMap<Operation *, LoopInputs> loopInputs;
  DenseSet<Value> replicated;
  BufferWriters writers;
  DenseSet<Value> local;
  DenseMap<Value, AllocationEscape> escapes;
  DenseMap<Operation *, unsigned> index;
  SmallVector<double> slowness;
  bool hasGpu = false;
  // The message calibration is in CPU work units. On uniform GPU clusters
  // use the approximate 32x compute rate for MPI. Mixed deployments retain
  // the configured relative costs. Host duplication and staging retain the
  // host calibration. Convert before scaling even at INT64_MAX.
  double networkScale = 1;
  double messageWork() const { return networkScale * policy.messageWork; }
  using Live = DenseMap<Value, SmallVector<unsigned, 2>>;
  using Domain = std::tuple<int64_t, int64_t, int64_t>;
  std::map<Domain, SmallVector<DeviceChunk>> cuts;

  AllocationEscape escape(Value base) {
    auto [it, inserted] = escapes.try_emplace(base);
    if (inserted) {
      it->second = classifyAllocationEscape(base, scope);
      if (it->second != AllocationEscape::Unknown)
        local.insert(base);
    }
    return it->second;
  }

  // An input window and its unique private producer are a joint axis trial.
  // A negative preference keeps the ordinary outermost partition.
  DenseMap<Operation *, int64_t> preferred;
  DenseSet<Operation *> projectedBands;
  DenseMap<Operation *, KernelDescription> descriptions;

  void matchWindow(const KernelDescription &consumer, unsigned axis,
                   unsigned dim, const KernelAccess &input,
                   const KernelDescription &producer) {
    auto slice = projectAccess(consumer, input, dim, true);
    if (!slice || !slice->extra || producer.outputs.size() != 1 ||
        !producer.purePayload || producer.operands().empty())
      return;
    auto &output = producer.operands().back();
    if (!overwritesInit(producer, output) || output.value != input.value ||
        !isPrivateAllocation(input.value, scope) ||
        llvm::any_of(input.value.getUsers(), [&](Operation *user) {
          return !isa<memref::DeallocOp, memref::DimOp>(user) &&
                 !producer.source->isAncestor(user) &&
                 !consumer.source->isAncestor(user);
        }))
      return;
    // A common outer partition covers every spatial read locally.
    int64_t outer = projectedAxis(consumer), origin = projectedAxis(producer);
    if (outer >= 0 && origin >= 0 &&
        input.projection(outer).value_or(-1) >= 0 &&
        input.projection(outer) == output.projection(origin)) {
      preferred.try_emplace(consumer.source, -1);
      preferred.try_emplace(producer.source, -1);
      return;
    }
    if (projectedAxis(producer, slice->axis, true) < 0 ||
        projectedAxis(consumer, axis, true) != int64_t(dim))
      return;
    auto chosen = preferred.try_emplace(consumer.source, axis).first;
    if (chosen->second == int64_t(axis))
      preferred.try_emplace(producer.source, slice->axis);
  }

  void findProjections() {
    if (devices.empty())
      return;
    for (auto &block : scope->getRegion(0)) {
      DenseMap<Value, Operation *> producers;
      // A later serial reader with untraceable storage prevents the importer
      // from proving delivery of a direct output. Do not rediscover an
      // ordered writer as a pointwise task. Check the block at most once.
      Operation *lastUnresolved = nullptr;
      if (policy.projectLoops && policy.mapped && devices.size() > 1)
        for (Operation &op : llvm::reverse(block.without_terminator()))
          if (hasUnresolvedRead(&op)) {
            lastUnresolved = &op;
            break;
          }
      for (Operation &op : block.without_terminator()) {
        if (op.hasAttr("dhir.serialReplicated"))
          continue;
        bool projectBand =
            policy.mapped && policy.projectLoops &&
            (!lastUnresolved || !op.isBeforeInBlock(lastUnresolved));
        if (!hasGpu && projectBand && !loops.count(&op))
          if (auto update = repeatedPointwiseUpdate(&op)) {
            auto *inner = update->source;
            projectedBands.insert(inner);
            descriptions.try_emplace(inner, std::move(*update));
            continue;
          }
        std::optional<KernelDescription> candidate;
        if (!hasGpu && policy.mapped && isa<linalg::LinalgOp>(op)) {
          candidate = describeKernel(&op);
        } else if (policy.projectLoops) {
          candidate = describeProjectedLoop(&op);
          // Joint task formation can project a whole pointwise band. Keep
          // the standalone loop stage's ordinary replicate checkpoint.
          if (projectBand && candidate) {
            // An ordered inner fold is local to the proved output point.
            // Preserve its full serial body, including the old destination.
            // If a window producer has other uses, the outer projection is
            // still legal and ordinary delivery supplies the whole input.
            bool localFold =
                !hasGpu && candidate->outputs.size() == 1 &&
                candidate->domain.back().order == KernelAxis::Reduction &&
                candidate->operands().back().reads &&
                canStageBand(*candidate) && projectedAxis(*candidate) >= 0;
            if (isPointwiseBand(*candidate) || localFold)
              projectedBands.insert(&op);
          }
        }
        if (!candidate || (hasGpu && !projectedBands.contains(&op)))
          continue;
        auto &k =
            descriptions.try_emplace(&op, std::move(*candidate)).first->second;
        // Only host schedules support window exchange. Pointwise bands use
        // the ordinary outermost cut, on a host or a device.
        if (hasGpu)
          continue;
        for (auto &out : k.operands()) {
          if (!out.writes || !out.map)
            continue;
          for (auto [axis, expr] : llvm::enumerate(out.map.getResults())) {
            auto d = dyn_cast<AffineDimExpr>(expr);
            if (!d || d.getPosition() >= k.domain.size() ||
                k.domain[d.getPosition()].trips < 2 ||
                k.domain[d.getPosition()].order != KernelAxis::Parallel)
              continue;
            for (auto &input : k.operands())
              if (auto *producer = producers.lookup(input.value))
                matchWindow(k, axis, d.getPosition(), input,
                            descriptions.find(producer)->second);
          }
        }
        for (Value out : k.outputs)
          producers[out] = &op;
      }
    }
  }

  LogicalResult describe(Operation *op, const LoopRecipe *recipe) {
    auto &p = plans[op];
    auto candidate = descriptions.find(op);
    p.projectedLoop = !recipe && !isa<linalg::LinalgOp>(op);
    auto &k = p.kernel = !recipe && candidate != descriptions.end()
                             ? std::move(candidate->second)
                             : describeKernel(op);
    bool supported = hasSupportedScalarSources(op);
    bool uniform = hasUniformDistributionDomain(op);
    bool root = devices.empty() || !deviceHasGpus(devices.front()) ||
                supported ||
                hasSupportedScalarSources(op, PayloadPlacement::RootGPU);
    if (!uniform || !root) {
      p.fallbackReason =
          !uniform ? "cannot prove uniform control, bounds and buffer shapes"
                   : "cannot establish scalar sources for a root GPU task";
      return success();
    }
    p.execution = Place::NodeZero;
    if (recipe) {
      p.dim = 0;
      p.axes = recipe->axes;
      p.stencil = recipe->stencil;
      k.domain.front().order =
          recipe->reduction ? KernelAxis::Reduction : KernelAxis::Parallel;
    } else if (commonInitializer(k)) {
      p.execution = Place::EveryNode;
    } else if (supported) {
      auto axis = preferred.find(op);
      p.dim = projectedAxis(k, axis == preferred.end() ? -1 : axis->second,
                            axis != preferred.end(), &p.fallbackReason);
    } else {
      p.fallbackReason =
          "cannot establish scalar sources for distributed execution";
    }
    if (p.dim >= 0)
      p.execution = Place::Split;
    if (p.execution == Place::Split && !devices.empty()) {
      auto &axis = k.domain[p.dim];
      auto constant = [](OpFoldResult x) {
        return x ? getConstantIntValue(x) : std::nullopt;
      };
      auto lo = constant(axis.lower), hi = constant(axis.upper),
           step = constant(axis.step);
      if (lo && hi && step && *lo < *hi) {
        auto [it, first] = cuts.try_emplace({*lo, *hi, *step});
        if (first) {
          auto chunks = computeCostBasedChunks(op, devices, *lo, *hi, *step);
          if (failed(chunks))
            return failure();
          it->second = std::move(*chunks);
        }
        p.chunks = it->second;
      }
    }
    unsigned id = trials.size();
    index[op] = id;
    trials.emplace_back();
    auto &t = trials.back();
    t.plan = &p;
    t.root = !recipe || recipe->rows;
    auto read = [&](Value view, int64_t axis) {
      if (isa<BaseMemRefType>(view.getType()))
        t.reads.push_back({view, axis});
    };
    auto write = [&](Value view, int64_t axis) {
      t.produced.push_back(versions.size());
      versions.push_back({id, {view, axis}, {}});
    };
    if (!recipe) {
      unsigned slot = 0;
      for (auto [position, operand] : llvm::enumerate(k.operands())) {
        auto slice = p.dim >= 0 ? *projectAccess(k, operand, p.dim, !hasGpu)
                                : AccessSlice{};
        int64_t axis = slice.axis;
        p.sliceDims.push_back(axis);
        p.sliceExtra.push_back(slice.extra);
        if (operand.writes) {
          write(operand.value, axis);
          versions.back().covers = coversInit(k, operand);
          if (!operand.reads && versions.back().covers) {
            p.overwrites.push_back(slot++);
            continue;
          }
          ++slot;
        }
        // A shape operand still constrains the iteration domain and slice,
        // but its contents need no supplier. Preserve old output cells when
        // coverage is incomplete even if the scalar is unused.
        if ((operand.reads || operand.writes) &&
            isa<BaseMemRefType>(operand.value.getType()))
          t.reads.push_back({operand.value, axis, false, false, slice.extra,
                             static_cast<unsigned>(position)});
      }
      for (Value extra : ArrayRef(k.outputs).drop_front(slot))
        write(extra, -1);
      for (Value capture : k.captured)
        read(capture, -1);
      if (p.projectedLoop)
        t.work = getLoopWork(op);
      else {
        auto mapped = cast<linalg::LinalgOp>(op);
        t.work = getWork(mapped.getStaticLoopRanges(), getBodyCost(mapped));
      }
    } else {
      ArrayPartitioningAnalysis analysis(op, k.domain.front().iv);
      for (const auto &access : k.accesses)
        if (access.reads && definedOutsideScope(access.value, op))
          read(access.value, access.projection(0).value_or(-1));
      for (auto [slot, output] : llvm::enumerate(k.outputs)) {
        Value out = output;
        auto axis = analysis.analyzeArray(out).writes.axis.value_or(-1);
        write(out, axis);
        // The checked scatter consumes the original accumulator exactly once
        // at root completion. Ordinary reads still require a peer supply.
        if (recipe->reduction && axis < 0) {
          for (auto &use : t.reads)
            if (use.view == out)
              use.rootSeed = true;
          continue;
        }
        if (llvm::any_of(k.accesses, [&](const KernelAccess &a) {
              if (!a.writes || a.value != out)
                return false;
              if (fullStoreDomain(a.site) == op)
                return true;
              if (!a.map || !a.map.isPermutation() ||
                  a.map.getNumDims() != k.domain.size())
                return false;
              auto type = cast<MemRefType>(out.getType());
              Operation *enclosing = a.site;
              for (auto &dim : llvm::reverse(k.domain)) {
                enclosing = enclosing->getParentOp();
                if (dim.iv.getParentRegion()->getParentOp() != enclosing ||
                    !dim.lower || getConstantIntValue(dim.lower) != 0 ||
                    getConstantIntValue(dim.step) != 1 || dim.trips < 0)
                  return false;
              }
              for (auto [i, expr] : llvm::enumerate(a.map.getResults()))
                if (type.getDimSize(i) !=
                    k.domain[cast<AffineDimExpr>(expr).getPosition()].trips)
                  return false;
              return true;
            }))
          p.overwrites.push_back(slot);
        else
          t.reads.push_back({out, axis, false, true});
      }
      t.work = getLoopWork(op);
    }
    auto &writer = writers[op];
    for (auto use : t.reads) {
      writer.reads.push_back(use.view);
      escape(uniqueBufferBase(use.view));
    }
    writer.replicated = p.execution == Place::EveryNode;
    writer.outputs = k.outputs;
    for (Value out : k.outputs)
      escape(uniqueBufferBase(out));
    // A successful task supplies its outputs even when its payload cannot
    // be duplicated (e.g. checked reads). Captures are prerequisites above.
    // Unknown effects and extra writes still defeat the coverage proof.
    auto knownRead = [&](const KernelAccess &access) {
      if (!access.reads || access.writes)
        return false;
      Value base = uniqueBufferBase(access.value);
      if (!base || !isSameOrSafeViewOf(access.value, base))
        return false;
      if (isDefinedConstantGlobal(base))
        return true;
      if (!isFreshAllocation(base) && !isa<BlockArgument>(base))
        return false;
      // Reject untracked payload-local storage and reads through unrelated
      // aliases. The boundary read must account for the entire access.
      return llvm::any_of(writer.reads, [&](Value view) {
        return isSameOrSafeViewOf(access.value, view);
      });
    };
    if (k.unknownEffects || k.sideWrites ||
        (!recipe && !k.purePayload &&
         !llvm::all_of(ArrayRef(k.accesses).drop_front(k.operandCount),
                       knownRead)) ||
        (writer.replicated && p.overwrites.size() != k.outputs.size()))
      writers.erase(op);
    return success();
  }

  void indexLoopInputs(Operation *loop) {
    auto &inputs = loopInputs[loop];
    for (auto &region : loop->getRegions()) {
      bool unknown = false;
      auto writes = collectBodyWrites(region, &unknown);
      inputs.unknown |= unknown;
      for (Value view : writes) {
        SmallVector<Value> bases;
        if (!collectUnderlyingMemRefs(view, bases))
          inputs.unknown = true;
        inputs.writes.insert(bases.begin(), bases.end());
      }
    }
    // A write may reach an earlier reader through the next iteration.
    if (inputs.unknown)
      replicated.clear();
    else
      for (Value base : inputs.writes)
        replicated.erase(base);
  }

  // Estimate a preheader seed and one exit assembly for a single update
  // of fixed slabs. No other operation in the loop can demand an earlier
  // completion. LoopResidencyPlan checks the realized cuts and guards.
  bool fixedUpdate(const Trial &t, scf::ForOp loop, Value base) const {
    auto &p = *t.plan;
    auto type = dyn_cast<MemRefType>(base.getType());
    if (loop.getUnsignedCmp() || !loop.getInitArgs().empty() ||
        p.kernel.source->getParentOp() != loop || p.kernel.unknownEffects ||
        p.kernel.sideWrites || p.axes || p.chunks.empty() ||
        t.produced.size() != 1 || !type || !type.getLayout().isIdentity() ||
        !llvm::hasSingleElement(loop.getBody()->without_terminator()))
      return false;
    auto out = versions[t.produced.front()].part;
    return out.view == base && out.axis >= 0 &&
           llvm::all_of(t.reads, [&](Footprint read) {
             return uniqueBufferBase(read.view) != base ||
                    (read.view == base && read.axis == out.axis && !read.extra);
           });
  }

  void readEntry(EntryBlock &entries, Trial &t, Footprint use, Value base) {
    auto arg = dyn_cast<BlockArgument>(base);
    auto &p = *t.plan;
    if (!arg || arg.getOwner() != &scope->getRegion(0).front() ||
        p.execution != Place::Split || use.rootSeed || !t.multiplicity ||
        replicated.contains(base) || entries.supplied.contains(base) ||
        entries.supplied.contains(use.view) ||
        (!p.chunks.empty() && llvm::none_of(p.chunks, [](auto &c) {
          return c.deviceIndex != 0 && c.start < c.end;
        })))
      return;

    // Match planSnapshots: a private copy covers the entire entry descriptor,
    // even for a projected read. A stable loop input is acquired once outside
    // the loop. Crossing a second header requires a nonempty inner loop.
    auto *acquired = &entries.acquired;
    double count = t.multiplicity;
    for (auto *home = p.kernel.source->getParentOp(); isa<scf::ForOp>(home);
         home = home->getParentOp()) {
      auto it = loopInputs.find(home);
      if (it == loopInputs.end() || it->second.unknown)
        break;
      auto trips = cast<LoopLikeOpInterface>(home).getStaticTripCount();
      if (!trips || trips->isZero() || trips->getActiveBits() > 63)
        break;
      if (it->second.writes.contains(base)) {
        if (fixedUpdate(t, cast<scf::ForOp>(home), base)) {
          t.retainedTrips = trips->getZExtValue();
          count /= t.retainedTrips;
        }
        break;
      }
      acquired = &it->second.invariant;
      count /= trips->getZExtValue();
    }
    auto type = dyn_cast<MemRefType>(base.getType());
    t.known &=
        type && type.hasStaticShape() && type.getElementType().isIntOrFloat();
    auto [it, first] = acquired->try_emplace(base, snapshots.size());
    if (first)
      snapshots.push_back(
          {count * messageWork() * (1 + transferBytes(type) / 32768.0)});
    if (t.snapshots.insert(it->second))
      ++snapshots[it->second].readers;
  }

  // Record possible source edges only. A serial observer requires the union on
  // all hosts. Unknown aliases widen the estimate, never a legality proof.
  void observe(Live &live, Footprint use, std::optional<unsigned> reader,
               Operation *backedge = nullptr, EntryBlock *entries = nullptr,
               const DenseMap<Value, unsigned> *latest = nullptr) {
    SmallVector<Value> bases;
    if (!use.view || !isa<BaseMemRefType>(use.view.getType()) ||
        !collectUnderlyingMemRefs(use.view, bases, nullptr, nullptr,
                                  ViewTraversal::Contained)) {
      for (auto &[base, defs] : live)
        if (use.view || escape(base) == AllocationEscape::Unknown)
          for (unsigned v : defs)
            versions[v].serial = true;
      return;
    }
    for (Value base : bases) {
      if (entries && !backedge)
        readEntry(*entries, trials[*reader], use, base);
      auto it = live.find(base);
      if (it == live.end())
        continue;
      for (unsigned v : it->second) {
        auto &version = versions[v];
        if (!reader) {
          version.serial = true;
          continue;
        }
        trials[*reader].sources.insert(version.owner);
        bool exact = latest && latest->count(base) && latest->lookup(base) == v;
        version.uses.push_back({*reader, use, backedge, false, exact});
      }
    }
  }

  // An entry copy can be supplied at its original point by a single packed
  // snapshot. Register this conditional supply before solving availability.
  // The schedule independently reconstructs demand from actual peer tasks.
  DenseSet<Operation *> indexEntryCopies(ArrayRef<memref::CopyOp> copies) {
    DenseSet<Operation *> staged;
    for (auto copy : copies) {
      llvm::SmallSetVector<unsigned, 4> consumers;
      auto readOnly = [&](Operation *op, Value view) {
        auto it = index.find(op);
        if (it == index.end())
          return false;
        auto &t = trials[it->second];
        auto &k = t.plan->kernel;
        // A reader that could fall back to ordinary serial execution would
        // be entitled to its rank-local input, even if a sibling splits.
        if (!t.root || !t.plan->becomesTasks() || k.unknownEffects ||
            k.sideWrites ||
            !llvm::any_of(t.reads, [&](Footprint r) { return r.view == view; }))
          return false;
        for (Value out : k.outputs) {
          Value base = uniqueBufferBase(out);
          if (!base || base == uniqueBufferBase(view))
            return false;
        }
        consumers.insert(it->second);
        return true;
      };
      if (!hasEntryCopyReaders(copy, scope, readOnly))
        continue;
      staged.insert(copy);
      auto type = cast<MemRefType>(copy.getSource().getType());
      unsigned id = snapshots.size();
      snapshots.push_back(
          {messageWork() * (1 + transferBytes(type) / 32768.0)});
      for (unsigned i : consumers)
        trials[i].snapshots.insert(id);
    }
    return staged;
  }

  // Project every occurrence back through the copy. A reader move must
  // reconsider the source delivery even when the target is private.
  bool indexPrivateCopy(memref::CopyOp copy, const Live &live) {
    auto it = live.find(copy.getSource());
    if (it == live.end() || it->second.empty())
      return false;
    SmallVector<std::pair<unsigned, int64_t>> readers;
    auto readOnly = [&](Operation *op, Value view) {
      auto pos = index.find(op);
      if (pos == index.end())
        return false;
      auto &t = trials[pos->second];
      auto &kernel = t.plan->kernel;
      Value base = uniqueBufferBase(view);
      if (!base || kernel.unknownEffects || kernel.sideWrites ||
          llvm::any_of(kernel.outputs,
                       [&](Value v) { return uniqueBufferBase(v) == base; }))
        return false;
      bool found = false;
      for (auto f : t.reads)
        if (f.view == view) {
          bool local = !f.extra && !f.rootSeed &&
                       sameCopyAxis(base, view, f.axis) &&
                       preservesCopyAxis(copy, f.axis);
          readers.emplace_back(pos->second, local ? f.axis : -1);
          found = true;
        }
      return found;
    };
    CopyPath path;
    if (!hasPrivateCopyReaders(copy, scope, readOnly, &path))
      return false;
    if (path.forward) {
      CopyPath next;
      if (!hasPrivateCopyReaders(path.forward, scope, readOnly, &next) ||
          !next.assembly.empty())
        return false;
      for (auto &entry : readers)
        if (!preservesCopyAxis(path.forward, entry.second))
          entry.second = -1;
    }
    for (unsigned id : it->second) {
      auto &v = versions[id];
      for (auto [reader, axis] : readers) {
        trials[reader].sources.insert(v.owner);
        v.uses.push_back({reader, {copy.getSource(), axis}, nullptr, true});
      }
    }
    return true;
  }

  // Require a unique whole-field version per output. In particular, a
  // second destination through a view cannot overlap an indexed version.
  bool hasPrivateVersions(const Trial &t) {
    auto &p = *t.plan;
    if (p.execution != Place::Split || p.chunks.empty() ||
        !p.kernel.purePayload || p.kernel.sideWrites || inLoop(p.kernel.source))
      return false;
    llvm::SmallSetVector<Value, 2> outputs;
    return llvm::all_of(t.produced, [&](unsigned id) {
      auto &v = versions[id];
      return v.covers && escape(v.part.view) == AllocationEscape::Private &&
             outputs.insert(v.part.view);
    });
  }

  // Scheduled is a conditional fact. A duplicate can consume it only through
  // an exact reaching version, with full delivery checked against the current
  // assignment before the move. Keep entry snapshots, joins and copies out of
  // this proof. They may supply a task without supplying a serial host reader.
  bool indexDuplicate(Trial &t, const BufferAvailability &available,
                      const DenseMap<Value, unsigned> &latest, bool exact) {
    auto &p = *t.plan;
    Operation *op = p.kernel.source;
    if (!p.becomesTasks() || inLoop(op) || p.kernel.unknownEffects ||
        p.kernel.sideWrites ||
        (p.kernel.operandCount && !p.kernel.purePayload) || p.stencil ||
        (hasGpu && t.work >= policy.messageWork) ||
        !hasSupportedScalarSources(op, PayloadPlacement::EveryNode))
      return false;
    for (auto use : t.reads) {
      Value base = uniqueBufferBase(use.view);
      if (!base || !isSameOrSafeViewOf(use.view, base))
        return false;
      auto state = available.before(op, base);
      if (state == Availability::Replicated)
        continue;
      auto it = latest.find(base);
      if (!exact || state != Availability::Scheduled || it == latest.end())
        return false;
      t.deliveries.insert(it->second);
    }
    return true;
  }

  void indexBlock(Block &block, Live &live, const BufferAvailability &available,
                  Operation *backedge = nullptr) {
    EntryBlock entries;
    DenseMap<Value, unsigned> latest;
    for (Operation &op : block) {
      if (auto it = index.find(&op); it != index.end()) {
        unsigned id = it->second;
        Trial &t = trials[id];
        bool exact = hasPrivateVersions(t);
        t.duplicate = indexDuplicate(t, available, latest, exact);
        for (auto part : t.reads)
          observe(live, part, id, backedge, &entries, &latest);
        auto &p = *t.plan;
        if (p.kernel.unknownEffects) {
          observe(live, {}, id, backedge);
          replicated.clear();
        }
        if (p.kernel.unknownEffects || !p.becomesTasks())
          entries.clear();
        if (p.kernel.unknownEffects || p.kernel.sideWrites)
          latest.clear();
        for (auto [slot, v] : llvm::enumerate(t.produced)) {
          auto &version = versions[v];
          Value view = version.part.view;
          Value base = uniqueBufferBase(view);
          if (!base) {
            version.serial = true;
            latest.clear();
            entries.clear();
            replicated.clear();
            continue;
          }
          if (isa<BlockArgument>(base)) {
            entries.acquired.erase(base);
            replicated.erase(base);
            // A covering task supplies the next read through its own delivery
            // cost. A partial view cannot supply the rest of its parent.
            if (p.becomesTasks() &&
                (llvm::is_contained(p.overwrites, slot) ||
                 (p.kernel.operandCount && !p.kernel.sideWrites)))
              entries.supplied.insert(view);
          }
          // Unlike the may-reach set, a full RMW supplies its own new
          // version. Its old destination is a separate incoming demand.
          if (exact)
            latest[base] = v;
          else
            latest.erase(base);
          auto &defs = live[base];
          if (view == base && llvm::is_contained(p.overwrites, slot))
            defs.clear();
          if (!llvm::is_contained(defs, v))
            defs.push_back(v);
        }
        continue;
      }
      if (auto guard = dyn_cast<DisjointOp>(&op)) {
        entries.clear();
        latest.clear();
        indexBlock(guard.getDistributed().front(), live, available, backedge);
        continue;
      }
      if (!backedge && isa<LoopLikeOpInterface>(&op))
        indexLoopInputs(&op);
      if (!isa<memref::AllocOp, memref::AllocaOp>(op) &&
          !isMemoryEffectFree(&op)) {
        entries.clear();
        // A serial reader can itself justify a materialization. A write
        // invalidates the exact version through all of its aliases below.
        if (!isa<MemoryEffectOpInterface>(&op) || op.getNumRegions())
          latest.clear();
      }
      if (auto task = dyn_cast<TaskOp>(&op)) {
        for (Value value : task.getInputs())
          observe(live, {value}, std::nullopt);
      }
      if (isa<CallOpInterface>(&op) ||
          (!isa<MemoryEffectOpInterface>(&op) &&
           !op.hasTrait<OpTrait::HasRecursiveMemoryEffects>() &&
           !op.hasTrait<OpTrait::IsTerminator>())) {
        observe(live, {}, std::nullopt);
        latest.clear();
        replicated.clear();
      }
      if (auto effects = dyn_cast<MemoryEffectOpInterface>(&op)) {
        SmallVector<MemoryEffects::EffectInstance> all;
        effects.getEffects(all);
        for (auto &effect : all) {
          if (isa<MemoryEffects::Read>(effect.getEffect())) {
            auto copy = dyn_cast<memref::CopyOp>(&op);
            if (!copy || !indexPrivateCopy(copy, live))
              observe(live, {effect.getValue()}, std::nullopt);
          }
          if ((!replicated.empty() || !latest.empty()) &&
              isa<MemoryEffects::Write, MemoryEffects::Free>(
                  effect.getEffect())) {
            Value view = effect.getValue();
            SmallVector<Value> bases;
            if (!view || !collectUnderlyingMemRefs(view, bases)) {
              latest.clear();
              replicated.clear();
            }
            for (Value base : bases) {
              latest.erase(base);
              replicated.erase(base);
            }
          }
        }
      }

      for (auto &region : op.getRegions())
        for (auto &nested : region) {
          Live outgoing = live;
          indexBlock(nested, outgoing, available, backedge);
          // The exit versions can reach reads before their first replacement
          // at the next header. One extra pass closes those edges without
          // expanding trip counts. Nested loops share the outer re-entry.
          if (!backedge && isa<LoopLikeOpInterface>(&op))
            indexBlock(nested, outgoing, available, &op);
          for (auto &[base, defs] : outgoing)
            for (unsigned v : defs)
              if (!llvm::is_contained(live[base], v))
                live[base].push_back(v);
        }
    }
  }

  struct AxisCost {
    bool unknown = false;
    double work = 0, staged = 0, bytes = 0;
    double peak = 0, upload = 0, download = 0;
    unsigned launches = 0;
  };
  // A zero threshold forces splits. Still compare alternative legal cuts
  // using the ordinary startup estimate, without enabling root moves.
  double messageWeight() const {
    return policy.messageWork ? policy.messageWork : 32768;
  }

  // Estimate the rank-local launch and its staged copies from the same
  // footprints used in communication scoring. A duplicated view with a
  // different map occupies a separate staging buffer. Equal bindings share
  // one allocation and at most one copy in each direction.
  double staging(const Trial &t, unsigned node, const DeviceChunk *chunk,
                 AxisCost *axisCost = nullptr) const {
    if (!deviceHasGpus(devices[node]))
      return 0;
    struct Copies {
      bool upload = false, download = false;
    };
    DenseMap<std::pair<Value, int64_t>, Copies> copies;
    for (auto f : t.reads) {
      if (t.plan->broadcastRhs && f.operand == 1)
        f.view = t.plan->broadcastRhs;
      copies[{f.view, chunk ? f.axis : -1}].upload = true;
    }
    for (unsigned output : t.produced) {
      auto f = versions[output].part;
      copies[{f.view, chunk ? f.axis : -1}].download = true;
    }
    // One launch and wait, one allocation per binding. Use the existing
    // message model as a sensitivity bound when GPU calibration is absent.
    double cost = 2 + copies.size(), live = 0;
    for (auto &[key, directions] : copies) {
      auto type = dyn_cast<MemRefType>(key.first.getType());
      if (!type || !type.getElementType().isIntOrFloat())
        continue;
      double bytes = llvm::divideCeil(type.getElementTypeBitWidth(), 8);
      for (int64_t d = 0; d < type.getRank(); ++d) {
        auto n = (key.second == d && chunk) ? chunk->end - chunk->start
                                            : type.getDimSize(d);
        if (n < 0) {
          bytes = 0;
          break;
        }
        bytes *= n;
      }
      unsigned moves = directions.upload + directions.download;
      if (getContiguity(type) == Contiguity::NonContiguous)
        moves *= 2;
      if (axisCost) {
        live += bytes;
        axisCost->upload += directions.upload * bytes;
        axisCost->download += directions.download * bytes;
        // An inner strip needs host packing even in a dense parent.
        if (key.second > 0 && getContiguity(type) == Contiguity::Contiguous &&
            llvm::any_of(type.getShape().take_front(key.second),
                         [](int64_t n) { return n > 1; }))
          cost += moves * bytes / 32768.0;
      }
      cost += moves * (1 + bytes / 32768.0);
    }
    if (axisCost) {
      ++axisCost->launches;
      axisCost->peak = std::max(axisCost->peak, live);
      return messageWeight() * cost;
    }
    return policy.messageWork * cost;
  }

  // A partial store need not initialize its complement. A direct unit-step
  // store covers the entire one-dimensional tile. This is sufficient for
  // another projection of that interval, never for a whole-buffer load.
  bool suppliesInterval(const Place &reader, Footprint use) const {
    if (use.axis != 0 || !reader.axes || reader.kernel.domain.empty() ||
        cast<MemRefType>(use.view.getType()).getRank() != 1)
      return false;
    auto &axis = reader.kernel.domain.front();
    if (!axis.lower || !axis.upper || getConstantIntValue(axis.step) != 1)
      return false;
    auto covers = [&](const Place &writer) {
      if (!writer.axes || writer.execution != Place::Split)
        return false;
      const auto &other = writer.kernel.domain.front();
      return other.lower && other.upper &&
             getConstantIntValue(other.step) == 1 &&
             equalIndexExpressions(axis.lower, other.lower).isProven() &&
             equalIndexExpressions(axis.upper, other.upper).isProven() &&
             llvm::any_of(writer.kernel.accesses, [&](const KernelAccess &a) {
               return a.writes && a.value == use.view && a.projection(0) == 0 &&
                      a.site->getParentOp() == writer.kernel.source;
             });
    };
    if (use.preserveHoles && covers(reader))
      return true;
    Operation *prev = reader.kernel.source->getPrevNode();
    while (prev && isMemoryEffectFree(prev))
      prev = prev->getPrevNode();
    auto it = plans.find(prev);
    return it != plans.end() && covers(it->second);
  }

  void constrain(Trial &t, const BufferAvailability &available) {
    Place &p = *t.plan;
    Operation *op = p.kernel.source;
    if (p.execution == Place::EveryNode)
      return;
    auto supplied = [&](Footprint use) {
      SmallVector<Value> bases;
      return collectUnderlyingMemRefs(use.view, bases, nullptr, nullptr,
                                      ViewTraversal::Contained) &&
             llvm::all_of(bases, [&](Value base) {
               if (!isFreshAllocation(base) ||
                   available.canSupply(op, use.view, base) ||
                   (base == use.view && suppliesInterval(p, use)) ||
                   (use.rootSeed && base == use.view &&
                    available.before(op, base) == Availability::NodeZero))
                 return true;
               // Loop entry publication can supply a private copy of the
               // root version. The fixed schedule checks every co-input,
               // serial observer, bypass and backedge before publishing.
               auto *parent = op->getParentOp();
               return p.axes && isa<LoopLikeOpInterface>(parent) &&
                      !inLoop(parent) &&
                      available.before(parent, base) ==
                          Availability::NodeZero &&
                      escape(base) == AllocationEscape::Private &&
                      isSameOrSafeViewOf(use.view, base) &&
                      cast<MemRefType>(base.getType())
                          .getLayout()
                          .isIdentity() &&
                      supportsRuntimeDisjointLayout(base);
             });
    };
    if (p.execution == Place::Split)
      for (auto use : t.reads)
        if (!supplied(use)) {
          p.unavailableInput = use.view;
          p.fallbackReason =
              use.preserveHoles
                  ? "cannot supply the previous output contents to peers"
                  : "cannot prove input availability on peer nodes";
          p.execution = t.root ? Place::NodeZero : Place::Ordered;
          p.dim = -1;
          break;
        }
    if (p.execution == Place::Ordered)
      return;
    for (auto *parent = op->getParentOp(); parent != scope && parent;
         parent = parent->getParentOp())
      if (auto loop = dyn_cast<LoopLikeOpInterface>(parent)) {
        auto trips = loop.getStaticTripCount();
        if (!trips || trips->getActiveBits() > 63)
          t.known = false;
        else
          t.multiplicity *= trips->getZExtValue();
      }
    t.known &= t.work != kLargeWork;
    if (hasGpu)
      t.rootStaging = staging(t, 0, nullptr);
    priceSplit(t);
  }

  void priceSplit(Trial &t) const {
    auto &p = *t.plan;
    t.splitCost = t.splitStaging = 0;
    if (p.dim >= 0 && !p.chunks.empty()) {
      auto &axis = p.kernel.domain[p.dim];
      auto step = getConstantIntValue(axis.step).value();
      for (auto &c : p.chunks) {
        if (hasGpu)
          t.splitStaging =
              std::max(t.splitStaging, staging(t, c.deviceIndex, &c));
        double count = llvm::divideCeilSigned(c.end - c.start, step);
        t.splitCost = std::max(t.splitCost, t.work * (count / axis.trips) *
                                                slowness[c.deviceIndex]);
      }
    }
  }

  template <class F> void eachPart(const Place &p, Footprint f, F visit) const {
    if (p.execution == Place::NodeZero ||
        (f.rootSeed && p.execution == Place::Split)) {
      visit(PlacedRegion{f.view});
      return;
    }
    if (p.execution != Place::Split || p.chunks.empty()) {
      for (unsigned node = 0; node < devices.size(); ++node)
        visit(PlacedRegion{f.view, -1, {}, {}, node});
      return;
    }
    Builder b(scope->getContext());
    for (auto &c : p.chunks)
      visit(
          PlacedRegion{f.view, f.axis, b.getIndexAttr(c.start),
                       b.getIndexAttr(c.end + (c.start < c.end ? f.extra : 0)),
                       static_cast<unsigned>(c.deviceIndex)});
  }

  // Use the schedule importer's view comparison, including projected row
  // origins, strided views, reshape spans and omitted zero-work owners.
  OutputDelivery estimate(const Version &v) const {
    auto &p = *trials[v.owner].plan;
    OutputDelivery joined = OutputDelivery::Local;
    if (!p.becomesTasks())
      return joined;
    if (v.serial)
      return OutputDelivery::EveryNode;
    eachPart(p, v.part, [&](const PlacedRegion &owned) {
      if (v.observable && owned.node != 0)
        joined = std::max(joined, OutputDelivery::NodeZero);
      for (auto &use : v.uses) {
        if (joined == OutputDelivery::EveryNode)
          break;
        auto &reader = *trials[use.consumer].plan;
        if (use.viaHostCopy) {
          if (p.execution == Place::NodeZero &&
              reader.execution == Place::NodeZero)
            continue;
          if (p.execution == Place::Split && reader.execution == Place::Split &&
              !p.axes && !reader.axes && use.part.axis >= 0 &&
              v.part.view == use.part.view && v.part.axis == use.part.axis &&
              p.chunks.size() > 1 &&
              llvm::equal(p.chunks, reader.chunks, [](auto &a, auto &b) {
                return a.deviceIndex == b.deviceIndex && a.start == b.start &&
                       a.end == b.end;
              }))
            continue;
          joined = OutputDelivery::EveryNode;
          break;
        }
        auto part = use.part;
        if (part.operand != UINT_MAX)
          part.axis = reader.sliceDims[part.operand];
        eachPart(reader, part, [&](const auto &read) {
          joined = std::max(joined, delivery(owned, read, use.backedge));
        });
      }
    });
    return joined;
  }

  // A gapped descriptor may still have dense, transferable tiles. Reject a
  // move if it would first require an unavailable transport for any supplier.
  bool transferable(const Place &p, Footprint f) const {
    auto type = dyn_cast<MemRefType>(f.view.getType());
    if (!type || type.getRank() == 0 || p.axes)
      return true;
    if (p.execution != Place::Split || f.axis < 0 || p.chunks.empty())
      return getContiguity(type) != Contiguity::NonContiguous;
    if (preferred.count(p.kernel.source) &&
        supportsSlabExchange(p.kernel.source, type) &&
        f.axis < type.getRank() &&
        type.getDimSize(f.axis) == p.kernel.domain[p.dim].trips)
      return true; // A complete interval group supports strided host pairs.
    SmallVector<int64_t> shape(type.getShape());
    int64_t size = 0;
    for (auto &c : p.chunks)
      size = std::max(size, c.end - c.start);
    shape[f.axis] = size;
    return getContiguity(MemRefType::get(
               shape, type.getElementType(), type.getLayout(),
               type.getMemorySpace())) != Contiguity::NonContiguous;
  }
  struct Score {
    unsigned impossible = 0;
    double work = 0, staged = 0;
    void add(Score s) {
      impossible += s.impossible;
      work += s.work;
      staged += s.staged;
    }
    bool preferredTo(Score s, Assignment choice) const {
      if (impossible != s.impossible)
        return impossible < s.impossible;
      // Giving up a split must win with and without GPU staging. Also
      // prefer a tied split when revisiting an earlier root placement.
      if (choice == Place::Split)
        return work <= s.work && work + staged <= s.work + s.staged;
      return work < s.work && work + staged < s.work + s.staged;
    }
  };
  // Charge each directional face once, even when the payload reads the
  // view more than once. The importer rederives this from the actual views.
  std::optional<double> windowCost(const Version &v, double bytes) const {
    auto &p = *trials[v.owner].plan;
    if (!preferred.count(p.kernel.source) || p.execution != Place::Split ||
        v.serial || v.observable || v.part.axis < 0 || v.uses.empty() ||
        p.chunks.size() != devices.size() || !bytes)
      return std::nullopt;
    auto type = cast<MemRefType>(v.part.view.getType());
    if (!supportsSlabExchange(p.kernel.source, type) ||
        type.getDimSize(v.part.axis) != p.kernel.domain[p.dim].trips)
      return std::nullopt;
    Builder b(scope->getContext());
    InputHaloExchange exchange{v.part.view, v.part.axis, {}};
    for (auto [node, c] : llvm::enumerate(p.chunks)) {
      if (c.deviceIndex != static_cast<int>(node))
        return std::nullopt;
      exchange.owners.push_back(
          {b.getIndexAttr(c.start), b.getIndexAttr(c.end)});
    }
    for (auto &use : v.uses) {
      auto &consumer = *trials[use.consumer].plan;
      if (use.backedge || use.consumer != v.uses.front().consumer ||
          consumer.execution != Place::Split || use.part.axis != v.part.axis ||
          use.part.view != v.part.view || !use.part.extra)
        return std::nullopt;
      for (auto &c : consumer.chunks)
        if (c.start < c.end && !requireWindow(exchange, c.deviceIndex, c.start,
                                              c.end + use.part.extra))
          return std::nullopt;
    }
    if (!neighborsCover(exchange))
      return std::nullopt;
    double cost = 0;
    double row = bytes / type.getDimSize(v.part.axis);
    for (auto &o : exchange.owners)
      for (int64_t width : {o.left, o.right})
        if (width)
          cost += 1 + width * row / 32768.0;
    return cost;
  }

  Score transfers(unsigned i) const {
    Score cost;
    auto &t = trials[i];
    auto &p = *t.plan;
    for (unsigned slot : t.produced) {
      auto &v = versions[slot];
      if (estimate(v) == OutputDelivery::Local)
        continue;
      if (!transferable(p, v.part)) {
        ++cost.impossible;
        continue;
      }
      double bytes = transferBytes(dyn_cast<MemRefType>(v.part.view.getType()));
      if (auto faces = windowCost(v, bytes)) {
        cost.work += t.multiplicity * messageWork() * *faces;
        continue;
      }
      if (p.execution == Place::Split)
        bytes -= bytes / devices.size();
      cost.work += (t.multiplicity / t.retainedTrips) * messageWork() *
                   (1 + bytes / 32768.0);
    }
    return cost;
  }

  Score compute(unsigned i) const {
    if (!policy.messageWork)
      return {};
    auto &t = trials[i];
    if (t.plan->execution == Place::NodeZero)
      return {0, t.multiplicity * t.work * slowness.front(),
              t.multiplicity * t.rootStaging};
    if (t.plan->execution == Place::Split)
      return {0, t.multiplicity * t.splitCost, t.multiplicity * t.splitStaging};
    return {0, t.multiplicity * t.work * *llvm::max_element(slowness)};
  }

  void assign(unsigned i, Assignment choice) {
    auto &t = trials[i];
    if (t.plan->execution == choice)
      return;
    for (unsigned id : t.snapshots) {
      if (t.plan->execution == Place::Split)
        --snapshots[id].readers;
      if (choice == Place::Split)
        ++snapshots[id].readers;
    }
    t.plan->execution = choice;
  }

  bool improve(ArrayRef<unsigned> group, ArrayRef<Assignment> choices,
               std::vector<Score> &messages, bool sharedEntryOnly = false) {
    llvm::SetVector<unsigned> affected(group.begin(), group.end());
    llvm::SmallSetVector<unsigned, 4> inputs;
    double groupWork = 0;
    for (unsigned i : group) {
      const Trial &t = trials[i];
      groupWork += t.multiplicity * t.work;
      affected.insert(t.sources.begin(), t.sources.end());
      inputs.insert(t.snapshots.begin(), t.snapshots.end());
    }
    // Entry traffic can tip the decision only for a group smaller than
    // one message startup. Even then, giving up a split must win at half
    // the uncalibrated entry rate. This also wins at full cost since the
    // move can only remove snapshots. Shared snapshots still in use cancel.
    bool tiny = groupWork < messageWork();
    if (sharedEntryOnly && !tiny)
      return false;
    auto discountedEntryWork = [&]() {
      if (!tiny)
        return 0.0;
      double work = 0;
      for (unsigned id : inputs)
        if (snapshots[id].readers)
          work += snapshots[id].work;
      return work / 2;
    };
    SmallVector<Assignment> initial;
    SmallVector<Score> bestMessages;
    Score least;
    least.work = discountedEntryWork();
    for (unsigned i : group) {
      initial.push_back(trials[i].plan->execution);
      least.add(compute(i));
    }
    for (unsigned i : affected) {
      bestMessages.push_back(messages[i]);
      least.add(messages[i]);
    }
    if (!least.impossible &&
        llvm::any_of(group, [&](unsigned i) { return !trials[i].known; }))
      return false;
    const unsigned initialImpossible = least.impossible;
    std::optional<Assignment> winner;
    bool common =
        llvm::is_contained(choices, Place::EveryNode) && hasCommonInputs(group);
    for (auto choice : choices) {
      if (choice == Place::EveryNode && !common)
        continue;
      Score cost;
      for (unsigned i : group) {
        assign(i, choice);
        cost.add(compute(i));
      }
      cost.work += discountedEntryWork();
      SmallVector<Score> pending;
      for (unsigned i : affected) {
        pending.push_back(transfers(i));
        cost.add(pending.back());
      }
      if (!cost.preferredTo(least, choice))
        continue;
      winner = choice;
      least = cost;
      bestMessages = std::move(pending);
    }
    for (auto [i, before] : llvm::zip_equal(group, initial)) {
      auto place = winner.value_or(before);
      assign(i, place);
      // Compare against the incumbent, not the last trial. A group move
      // cannot explain an operation that was already on node zero.
      if (before == place)
        continue;
      if (place == Place::NodeZero && least.impossible < initialImpossible)
        trials[i].plan->fallbackReason =
            "the split requires an unsupported buffer transfer";
      else
        trials[i].plan->fallbackReason.clear();
    }
    for (auto [i, cost] : llvm::zip_equal(affected, bestMessages))
      messages[i] = cost;
    return winner.has_value();
  }

  // Check the incumbent before changing any reader. A candidate must not
  // justify its own inputs by introducing new broadcasts. Internal versions
  // in a source-ordered chain are common by induction. An external version
  // requires full delivery. An owner match or face exchange is insufficient.
  bool hasCommonInputs(ArrayRef<unsigned> group) const {
    llvm::SmallSetVector<unsigned, 4> common;
    for (unsigned i : group) {
      for (unsigned id : trials[i].deliveries) {
        auto &v = versions[id];
        auto &producer = *trials[v.owner].plan;
        if (common.contains(v.owner) || producer.execution == Place::EveryNode)
          continue;
        auto type = cast<MemRefType>(v.part.view.getType());
        if (producer.execution != Place::Split ||
            !transferable(producer, v.part) ||
            estimate(v) != OutputDelivery::EveryNode ||
            windowCost(v, transferBytes(type)))
          return false;
      }
      common.insert(i);
    }
    return true;
  }

  // Transport an existing cut through the actual read descriptor. Scaling
  // endpoints by the extent ratio only proposes an interval. Its physical
  // cells must fit in the corresponding producer tile, including at offsets
  // and through reassociation. A flattened union of strips fails this test.
  static bool inheritCut(const Place &writer, Footprint out, Value view,
                         int64_t axis, SmallVectorImpl<DeviceChunk> &chunks) {
    if (out.axis < 0 || axis < 0)
      return false;
    int64_t from = cast<MemRefType>(out.view.getType()).getDimSize(out.axis);
    int64_t to = cast<MemRefType>(view.getType()).getDimSize(axis);
    if (from < 2 || to < 2 || from != writer.kernel.domain[writer.dim].trips)
      return false;
    Builder b(view.getContext());
    chunks.clear();
    for (auto c : writer.chunks) {
      int64_t lo, hi;
      if (llvm::MulOverflow(c.start, to, lo) ||
          llvm::MulOverflow(c.end, to, hi) || lo % from || hi % from)
        return false;
      PlacedRegion owned{out.view, out.axis, b.getIndexAttr(c.start),
                         b.getIndexAttr(c.end)};
      c.start = lo / from;
      c.end = hi / from;
      if (!containsStaticRegion(owned, {view, axis, b.getIndexAttr(c.start),
                                        b.getIndexAttr(c.end)}))
        return false;
      chunks.push_back(c);
    }
    return true;
  }

  // A broadcast of an immutable matrix need not be staged once per leading
  // coordinate on every device. Find the last direct definition with the
  // exact drop-leading map, and compose that map with the RHS indexing map.
  // The broadcasted matmul still executes its original inner reduction.
  void projectBroadcast(Place &p) const {
    auto &k = p.kernel;
    auto mm = dyn_cast<linalg::BatchMatmulOp>(k.source);
    if (!mm || p.sliceDims[1] >= 0 ||
        mm.getIndexingMapsArray() !=
            linalg::BatchMatmulOp::getDefaultIndexingMaps(mm.getContext()))
      return;
    Value rhs = k.operands()[1].value;
    if (!isFreshAllocation(rhs) || !isPrivateAllocation(rhs, scope))
      return;
    // The allocation may be reused by later broadcasts. Require direct
    // uses only, excluding aliases and intervening writes through views.
    Operation *last = nullptr;
    for (Operation *user : rhs.getUsers()) {
      if (user->getBlock() != mm->getBlock() ||
          !isa<linalg::GenericOp, linalg::BatchMatmulOp, memref::DeallocOp>(
              user))
        return;
      if (user->isBeforeInBlock(mm) && (!last || last->isBeforeInBlock(user)))
        last = user;
    }
    auto copy = dyn_cast_or_null<linalg::GenericOp>(last);
    if (!copy || copy->getNumOperands() != 2 || copy->getOperand(1) != rhs ||
        !isDefinedConstantGlobal(copy->getOperand(0)) ||
        copy.getNumParallelLoops() != 3 || copy.getNumLoops() != 3 ||
        !copy.getBlock()->without_terminator().empty() ||
        copy.getBlock()->getTerminator()->getOperand(0) !=
            copy.getBlock()->getArgument(0))
      return;
    auto maps = copy.getIndexingMapsArray();
    auto type = cast<MemRefType>(rhs.getType());
    auto src = cast<MemRefType>(copy->getOperand(0).getType());
    if (!maps[1].isIdentity() || maps[0] != maps[1].getMinorSubMap(2) ||
        type.getShape().drop_front() != src.getShape() ||
        type.getElementType() != src.getElementType())
      return;
    p.broadcastRhs = copy->getOperand(0);
    p.broadcastMap = maps[0].compose(k.operands()[1].map);
  }

  // Extend a move until every branch rejoins the incumbent or ends in a
  // dense publication. Only walk exact forward versions. Copies, windows,
  // arbitrary captures and loop-carried dependences keep the old plan.
  using CutMove = std::map<unsigned, Place>;
  bool followCut(const Place &writer, Footprint out, const Use &use,
                 CutMove &move) {
    unsigned i = use.consumer;
    auto &t = trials[i];
    auto &p = *t.plan;
    auto &k = p.kernel;
    if (!use.exact || use.backedge || use.viaHostCopy || use.part.extra ||
        use.part.operand == UINT_MAX || !t.known || p.dim < 0 ||
        (p.execution != Place::Split && p.execution != Place::EveryNode) ||
        preferred.count(k.source) || p.projectedLoop || p.axes || p.stencil ||
        !k.purePayload || k.unknownEffects || k.sideWrites ||
        k.source->getBlock() != writer.kernel.source->getBlock() ||
        p.chunks.empty() || k.outputs.empty() || !t.snapshots.empty() ||
        llvm::any_of(
            k.captured,
            [](Value v) { return isa<BaseMemRefType>(v.getType()); }))
      return false;
    auto &input = k.operands()[use.part.operand];
    auto output = llvm::find_if(k.operands(), [](auto &a) { return a.writes; });
    if (output == k.operands().end() || !output->map)
      return false;
    // An owner that worked before must still work. In particular keep a
    // wider sequence/head split when a small batch would idle peers.
    for (auto &c : p.chunks)
      if (llvm::none_of(writer.chunks, [&](auto &w) {
            return w.deviceIndex == c.deviceIndex;
          }))
        return false;
    SmallVector<DeviceChunk> chunks;
    for (unsigned axis = 0; axis < output->map.getNumResults(); ++axis) {
      int64_t dim = projectedAxis(k, axis, /*windows=*/false);
      if (dim < 0)
        continue;
      auto readAxis = input.projection(dim);
      if (!readAxis || !inheritCut(writer, out, input.value, *readAxis, chunks))
        continue;
      auto same = [&](const Place &other) {
        return other.execution == Place::Split && other.dim == dim &&
               llvm::equal(chunks, other.chunks, [](auto &a, auto &b) {
                 return a.deviceIndex == b.deviceIndex && a.start == b.start &&
                        a.end == b.end;
               });
      };
      if (auto found = move.find(i); found != move.end())
        return same(found->second);
      if (same(p))
        return true;
      if (move.size() >= 32 || (move.empty() && axis == 0))
        return false;
      auto &next = move.emplace(i, p).first->second;
      next.execution = Place::Split;
      next.dim = dim;
      next.chunks = std::move(chunks);
      unsigned slot = 0;
      DenseMap<Value, int64_t> written;
      for (auto [pos, a] : llvm::enumerate(k.operands())) {
        auto slice = projectAccess(k, a, dim, false);
        if (!slice || slice->extra || !a.map ||
            !a.map.isProjectedPermutation(true))
          return false;
        next.sliceDims[pos] = slice->axis;
        next.sliceExtra[pos] = 0;
        auto type = dyn_cast<MemRefType>(a.value.getType());
        if (type && (!type.hasStaticShape() ||
                     (slice->axis >= 0 &&
                      type.getDimSize(slice->axis) != k.domain[dim].trips)))
          return false;
        if (!a.writes)
          continue;
        auto &v = versions[t.produced[slot++]];
        if (!v.covers || escape(a.value) != AllocationEscape::Private ||
            !written.try_emplace(a.value, slice->axis).second ||
            (slice->axis > 0 && (v.serial || v.observable || v.uses.empty())))
          return false;
      }
      // An in-place read may only address the tile being overwritten.
      for (auto [pos, a] : llvm::enumerate(k.operands())) {
        if (!a.reads || !isa<MemRefType>(a.value.getType()))
          continue;
        auto it = written.find(uniqueBufferBase(a.value));
        if (it != written.end() &&
            (a.value != it->first || next.sliceDims[pos] != it->second))
          return false;
      }
      if (hasGpu)
        projectBroadcast(next);
      for (unsigned id : t.produced) {
        auto &v = versions[id];
        Footprint part{v.part.view, written.lookup(v.part.view)};
        for (auto &edge : v.uses)
          if (!followCut(next, part, edge, move))
            return false;
      }
      return true;
    }
    return false;
  }

  // Swap all positions and costs as a unit. Version uses retain their
  // operand number so even repeated inputs are reprojected independently.
  void exchangeCuts(CutMove &move) {
    for (auto &[i, other] : move) {
      auto &t = trials[i];
      auto &p = *t.plan;
      std::swap(p, other);
      for (auto &read : t.reads)
        if (read.operand != UINT_MAX)
          read.axis = p.sliceDims[read.operand];
      unsigned slot = 0;
      for (auto [pos, a] : llvm::enumerate(p.kernel.operands()))
        if (a.writes)
          versions[t.produced[slot++]].part.axis = p.sliceDims[pos];
      priceSplit(t);
    }
  }

  void alignCuts() {
    for (const auto &seed : versions) {
      auto &writer = *trials[seed.owner].plan;
      if (writer.execution != Place::Split || writer.chunks.size() < 2 ||
          seed.part.axis != 0 || seed.serial || seed.observable ||
          !seed.covers || preferred.count(writer.kernel.source) ||
          writer.axes || writer.projectedLoop || seed.uses.empty() ||
          estimate(seed) == OutputDelivery::Local)
        continue;
      for (const Use &use : seed.uses) {
        // Start at a permutation of a directly supplied outer coordinate.
        if (use.part.view != seed.part.view || use.part.axis == 0 || !use.exact)
          continue;
        CutMove move;
        if (!followCut(writer, seed.part, use, move) || move.empty())
          continue;
        llvm::SmallSetVector<unsigned, 16> affected;
        for (auto &[i, p] : move) {
          affected.insert(i);
          auto &sources = trials[i].sources;
          affected.insert(sources.begin(), sources.end());
        }
        auto price = [&]() {
          AxisCost cost;
          for (auto &[i, unused] : move) {
            auto &t = trials[i];
            auto &p = *t.plan;
            if (p.execution == Place::EveryNode) {
              cost.work += t.work * *llvm::max_element(slowness);
              continue;
            }
            cost.work += t.splitCost;
            double slowest = 0;
            if (hasGpu)
              for (auto &c : p.chunks)
                slowest =
                    std::max(slowest, staging(t, c.deviceIndex, &c, &cost));
            cost.staged += slowest;
          }
          for (unsigned i : affected)
            for (unsigned id : trials[i].produced) {
              auto &v = versions[id];
              auto &p = *trials[i].plan;
              auto demand = estimate(v);
              if (demand == OutputDelivery::Local)
                continue;
              if (!transferable(p, v.part) || preferred.count(p.kernel.source))
                cost.unknown = true;
              auto bytes =
                  transferBytes(dyn_cast<MemRefType>(v.part.view.getType()));
              if (!bytes)
                cost.unknown = true;
              cost.bytes += bytes;
              cost.work += networkScale * messageWeight() *
                           (1 + bytes * (1 - 1.0 / devices.size()) / 32768.0);
            }
          return cost;
        };
        AxisCost before = price();
        exchangeCuts(move);
        AxisCost after = price();
        bool accept =
            !before.unknown && !after.unknown &&
            estimate(seed) == OutputDelivery::Local &&
            after.bytes < before.bytes && after.work < before.work &&
            after.staged + after.work < before.staged + before.work &&
            after.launches <= before.launches && after.peak <= before.peak &&
            after.upload <= before.upload && after.download <= before.download;
        if (policy.print)
          llvm::errs() << "[axis-trial] kernels=" << move.size()
                       << " bytes=" << before.bytes << "->" << after.bytes
                       << " work=" << before.work << "->" << after.work
                       << " staging=" << before.staged << "->" << after.staged
                       << " h2d=" << before.upload << "->" << after.upload
                       << " d2h=" << before.download << "->" << after.download
                       << " peak=" << before.peak << "->" << after.peak
                       << " selected=" << accept << " at "
                       << writer.kernel.source->getLoc() << "\n";
        if (accept)
          break;
        exchangeCuts(move);
      }
    }
  }

  void rank() {
    std::vector<Score> messages;
    for (unsigned i = 0; i < trials.size(); ++i)
      messages.push_back(transfers(i));
    refine(messages);
    if (!policy.messageWork)
      return;
    // Moving one chain to root can leave the same demand at each boundary.
    // Price all remaining movable splits together, then let individual
    // kernels and chains earn their splits back under that assignment.
    SmallVector<unsigned> split;
    for (auto [i, t] : llvm::enumerate(trials))
      if (t.root && t.plan->execution == Place::Split)
        split.push_back(i);
    if (split.size() > 1 && improve(split, Place::NodeZero, messages))
      refine(messages);
  }

  void refine(std::vector<Score> &messages) {
    // An opt-in fallback can duplicate only an independent payload with
    // common inputs. A serial reader alone does not establish that proof.
    auto canDuplicate = [&](unsigned i) {
      auto &t = trials[i];
      return t.duplicate &&
             (policy.messageWork ||
              (policy.profitability && !t.reads.size() && !t.produced.empty() &&
               llvm::all_of(t.produced,
                            [&](unsigned v) { return versions[v].serial; })));
    };
    for (unsigned pass = 0; pass < 4; ++pass) {
      bool changed = false;
      for (unsigned n = 0; n < trials.size(); ++n) {
        unsigned i = pass % 2 ? trials.size() - 1 - n : n;
        auto &t = trials[i];
        auto &p = *t.plan;
        if (!p.becomesTasks())
          continue;
        if (!policy.messageWork && canDuplicate(i)) {
          assign(i, Place::EveryNode);
          messages[i] = transfers(i);
          continue;
        }
        if (!policy.messageWork && !messages[i].impossible)
          continue;
        SmallVector<Assignment, 2> moves;
        if (p.execution == Place::Split && t.root)
          moves.push_back(Place::NodeZero);
        if (p.execution == Place::NodeZero && p.dim >= 0)
          moves.push_back(Place::Split);
        if (canDuplicate(i))
          moves.push_back(Place::EveryNode);
        if (!moves.empty())
          changed |= improve(i, moves, messages);
      }
      llvm::EquivalenceClasses<unsigned> chains;
      for (auto [i, t] : llvm::enumerate(trials)) {
        if (t.plan->execution != Place::Split || !t.root)
          continue;
        chains.insert(i);
        for (unsigned prev : t.sources)
          if (trials[prev].plan->execution == Place::Split &&
              trials[prev].root &&
              (!messages[prev].work || messages[prev].impossible))
            chains.unionSets(i, prev);
      }
      auto tryChains = [&](bool sharedEntryOnly) {
        std::map<unsigned, SmallVector<unsigned>> groups;
        for (auto [i, t] : llvm::enumerate(trials))
          if (t.plan->execution == Place::Split && t.root)
            groups[chains.getLeaderValue(i)].push_back(i);
        for (auto &[leader, group] : groups) {
          if (group.size() < 2)
            continue;
          SmallVector<Assignment, 2> moves{Place::NodeZero};
          if (llvm::all_of(group, canDuplicate))
            moves.push_back(Place::EveryNode);
          changed |= improve(group, moves, messages, sharedEntryOnly);
        }
      };
      tryChains(/*sharedEntryOnly=*/false);
      // Moving one of several readers to root saves no broadcast. Also try
      // moving the remaining chains that share a snapshot together.
      DenseMap<unsigned, unsigned> firstReader;
      bool joined = false;
      for (auto [i, t] : llvm::enumerate(trials)) {
        if (!policy.messageWork || t.plan->execution != Place::Split || !t.root)
          continue;
        for (unsigned id : t.snapshots) {
          auto [it, first] = firstReader.try_emplace(id, i);
          if (!first && !chains.isEquivalent(i, it->second)) {
            chains.unionSets(i, it->second);
            joined = true;
          }
        }
      }
      if (joined)
        tryChains(/*sharedEntryOnly=*/true);
      if (!changed)
        break;
    }
  }

public:
  PlacementSearch(Operation *scope, ArrayRef<TargetDeviceSpecAttr> devices,
                  const LoopRecipes &loops, KernelPolicy policy)
      : scope(scope), devices(devices), loops(loops), policy(policy) {}
  FailureOr<KernelPlacements> run() {
    for (auto device : devices) {
      auto cost =
          dyn_cast_or_null<FloatAttr>(getDeviceAttribute(device, "cost"));
      slowness.push_back(cost ? cost.getValueAsDouble() : 1.0);
      hasGpu |= deviceHasGpus(device);
    }
    if (hasGpu && llvm::all_of(devices, deviceHasGpus))
      networkScale = 32;
    findProjections();
    SmallVector<memref::CopyOp> copies;
    auto result = scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op == scope)
        return WalkResult::advance();
      if (isa<TaskOp, ReplicateOp>(op) || op->hasAttr("dhir.serialReplicated"))
        return WalkResult::skip();
      if (auto guard = op->getParentOfType<DisjointOp>())
        if (guard.getOrdered().isAncestor(op->getParentRegion()))
          return WalkResult::skip();
      if (auto copy = dyn_cast<memref::CopyOp>(op))
        copies.push_back(copy);
      if (preferred.count(op) || projectedBands.contains(op))
        return failed(describe(op, nullptr)) ? WalkResult::interrupt()
                                             : WalkResult::skip();
      auto loop = loops.find(op);
      if (loop == loops.end() && !isa<linalg::LinalgOp>(op))
        return WalkResult::advance();
      if (loop == loops.end() && !policy.mapped)
        return WalkResult::skip();
      if (failed(describe(op, loop == loops.end() ? nullptr : &loop->second)))
        return WalkResult::interrupt();
      return WalkResult::skip();
    });
    if (result.wasInterrupted())
      return failure();
    for (auto &[op, p] : plans)
      if (auto it = index.find(op); it != index.end())
        trials[it->second].plan = &p;
    if (devices.size() > 1 && !trials.empty()) {
      double fastest = *llvm::min_element(slowness);
      for (double &s : slowness)
        s /= fastest;
      BufferAvailability availability(scope, writers, local,
                                      indexEntryCopies(copies));
      for (auto &t : trials) {
        constrain(t, availability);
        if (t.plan->execution == Place::Split)
          for (unsigned id : t.snapshots)
            ++snapshots[id].readers;
      }
      Live live;
      for (auto arg : scope->getRegion(0).front().getArguments())
        if (isa<MemRefType>(arg.getType()) && hasReplicatedEntryPromise(arg))
          replicated.insert(arg);
      for (auto &block : scope->getRegion(0))
        indexBlock(block, live, availability);
      for (auto &[base, defs] : live)
        if (escape(base) != AllocationEscape::Private)
          for (unsigned v : defs)
            versions[v].observable = true;
      rank();
      alignCuts();
    }
    DenseSet<unsigned> reported;
    for (auto &[op, p] : plans) {
      if (policy.print) {
        auto it = index.find(op);
        auto *t = it == index.end() ? nullptr : &trials[it->second];
        llvm::errs() << "[distribute] P=" << devices.size() << " -> "
                     << (p.execution == Place::Split       ? "DISTRIBUTE"
                         : p.execution == Place::NodeZero  ? "ROOT"
                         : p.execution == Place::EveryNode ? "DECLINE"
                                                           : "ORDERED")
                     << " axis=" << p.dim << " chunks=" << p.chunks.size()
                     << " work=" << (t ? t->work : 0)
                     << " cost-known=" << (t && t->known)
                     << " message-work=" << policy.messageWork;
        if (networkScale != 1)
          llvm::errs() << " mpi-work=" << messageWork();
        if (t && devices.size() > 1) {
          if (p.unavailableInput)
            llvm::errs() << " unavailable-input="
                         << p.unavailableInput.getLoc();
          if (p.execution == Place::EveryNode && !t->deliveries.empty())
            llvm::errs() << " common-inputs=delivered";
          auto computeCost = compute(it->second);
          // Attribute shared snapshots once to the first selected peer read.
          double entryWork = 0;
          unsigned broadcasts = 0;
          if (p.execution == Place::Split)
            for (unsigned id : t->snapshots)
              if (reported.insert(id).second) {
                entryWork += snapshots[id].work;
                ++broadcasts;
              }
          llvm::errs() << " compute=" << computeCost.work
                       << " gpu-staging-bound=" << computeCost.staged
                       << " entry-broadcasts=" << broadcasts
                       << " entry-work=" << entryWork << " transfers="
                       << transfers(it->second).work + entryWork;
        }
        llvm::errs() << " at " << op->getLoc() << "\n";
      }
      if (p.execution != Place::Split) {
        p.dim = -1;
        p.axes = false;
        p.stencil = false;
      }
    }
    return std::move(plans);
  }
};
} // namespace

FailureOr<KernelPlacements> placeKernels(Operation *scope,
                                         ArrayRef<TargetDeviceSpecAttr> devices,
                                         const LoopRecipes &loops,
                                         const KernelPolicy &policy) {
  return PlacementSearch(scope, devices, loops, policy).run();
}
} // namespace mlir::dhir
