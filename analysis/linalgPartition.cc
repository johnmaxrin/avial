#include "analysis/linalgPartition.h"

#include "analysis/bodyWrites.h"
#include "analysis/opCost.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/memrefLayout.h"
#include "includes/workSplit.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/Support/MathExtras.h"

#include <map>
#include <optional>

namespace mlir {
namespace dhir {

int64_t getOperandSliceDim(linalg::LinalgOp op, OpOperand &opd, int64_t dp) {
  AffineMap m = op.getMatchingIndexingMap(&opd);
  for (auto [i, r] : llvm::enumerate(m.getResults()))
    if (auto d = mlir::dyn_cast<AffineDimExpr>(r))
      if (d.getPosition() == static_cast<unsigned>(dp))
        return static_cast<int64_t>(i);
  return -1;
}

// The loop dim is that of the first output's outermost dimension that is larger
// than 1. Each node then writes one contiguous part of every output, which can
// be sent, if the outputs have it as their outermost such dimension too. An op
// whose body writes memory is not distributed: which part of the buffer each
// node would write is unknown, so it could not be communicated. Nor is one with
// an operand whose layout has no strides, of which there is no subview.
int64_t chooseParallelDim(linalg::LinalgOp op) {
  if (op.getNumDpsInits() == 0)
    return -1;
  bool writesUnknown = false;
  if (!collectBodyWrites(op->getRegion(0), &writesUnknown).empty() ||
      writesUnknown)
    return -1;

  // The outermost dimension of an output that is not 1, or its rank.
  auto outermostDim = [](OpOperand &init) -> size_t {
    ArrayRef<int64_t> shape = cast<ShapedType>(init.get().getType()).getShape();
    return llvm::find_if(shape, [](int64_t size) { return size != 1; }) -
           shape.begin();
  };
  OpOperand *firstInit = op.getDpsInitOperand(0);
  AffineMap m0 = op.getMatchingIndexingMap(firstInit);
  size_t outermost = outermostDim(*firstInit);
  if (outermost >= m0.getNumResults())
    return -1;
  auto e = mlir::dyn_cast<AffineDimExpr>(m0.getResult(outermost));
  if (!e)
    return -1;
  int64_t d = e.getPosition();

  auto iters = op.getIteratorTypesArray();
  auto ranges = op.getStaticLoopRanges();
  if (d >= static_cast<int64_t>(iters.size()) ||
      iters[d] != utils::IteratorType::parallel)
    return -1;
  if (ShapedType::isDynamic(ranges[d]) || ranges[d] < 2)
    return -1;

  for (OpOperand &opd : op->getOpOperands()) {
    AffineMap m = op.getMatchingIndexingMap(&opd);
    int count = 0;
    for (AffineExpr r : m.getResults()) {
      if (auto de = mlir::dyn_cast<AffineDimExpr>(r);
          de && de.getPosition() == static_cast<unsigned>(d))
        ++count;
      else if (r.isFunctionOfDim(d))
        return -1;
    }

    if (count > 1)
      return -1;
    if (auto type = dyn_cast<MemRefType>(opd.get().getType());
        type && count == 1 && !type.isStrided())
      return -1;

    if (op.isDpsInit(&opd) && getOperandSliceDim(op, opd, d) !=
                                  static_cast<int64_t>(outermostDim(opd)))
      return -1;
  }
  return d;
}

// Whether the op's body reads none of its outputs and touches no memory, so
// that what it writes depends only on its inputs.
static bool bodyIgnoresOutputsAndIsPure(linalg::LinalgOp op) {
  Block *body = op.getBlock();
  return llvm::all_of(body->getArguments().drop_front(op.getNumDpsInputs()),
                      [](BlockArgument arg) { return arg.use_empty(); }) &&
         llvm::all_of(body->without_terminator(),
                      [](Operation &o) { return isMemoryEffectFree(&o); });
}

// Pure initializers are not turned into tasks; they later run on every rank as
// non-task ops. That is fill, or an input-less map/generic whose body ignores
// its outs and touches no memory.
static bool isPureInitLinalgOp(linalg::LinalgOp op) {
  if (isa<linalg::FillOp>(op))
    return true;
  if (op.getNumDpsInputs() != 0 || !isa<linalg::MapOp, linalg::GenericOp>(op))
    return false;
  return bodyIgnoresOutputsAndIsPure(op);
}

// Whether `v` can only point into buffers the enclosing function allocates,
// which are appended to `bases`.
static bool collectOwnAllocations(Value v, SmallVectorImpl<Value> &bases) {
  return collectUnderlyingMemRefs(v, bases) &&
         llvm::all_of(bases, [](Value base) {
           return base.getDefiningOp<memref::AllocOp>() ||
                  base.getDefiningOp<memref::AllocaOp>();
         });
}

// If the user of `use`, a memref, only gives the buffer another name that
// collectUnderlyingMemRefs traces back, adds that name to `aliases` and returns
// true.
static bool addAliasMadeBy(OpOperand &use, SmallVectorImpl<Value> &aliases) {
  Operation *user = use.getOwner();
  if (auto view = dyn_cast<ViewLikeOpInterface>(user);
      view && view.getViewSource() == use.get()) {
    aliases.append(user->result_begin(), user->result_end());
    return true;
  }
  if (auto select = dyn_cast<arith::SelectOp>(user)) {
    aliases.push_back(select.getResult());
    return true;
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(user->getParentOp());
      ifOp && isa<scf::YieldOp>(user)) {
    aliases.push_back(ifOp.getResult(use.getOperandNumber()));
    return true;
  }
  if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
    aliases.push_back(meta.getBaseBuffer());
    return true;
  }
  return false;
}

// Whether an op may read `base`, a buffer as collectUnderlyingMemRefs names it,
// that does not use it: a called function reaches a global, or a buffer that
// the caller or someone else has kept the address of. Only a buffer that the
// function allocates and whose address no op takes is safe from that.
static bool mayBeReadUnnamed(Value base) {
  if (!base.getDefiningOp<memref::AllocOp>() &&
      !base.getDefiningOp<memref::AllocaOp>())
    return true;
  SmallVector<Value> aliases{base};
  llvm::DenseSet<Value> visited;
  while (!aliases.empty()) {
    Value v = aliases.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (isa<linalg::LinalgOp, memref::DimOp, func::ReturnOp>(user) ||
          addAliasMadeBy(use, aliases))
        continue;
      // An op that reads, writes or frees the buffer does no more than that.
      // One without an effect on it may take its address.
      auto effects = dyn_cast<MemoryEffectOpInterface>(user);
      if (!effects)
        return true;
      SmallVector<MemoryEffects::EffectInstance> instances;
      effects.getEffectsOnValue(v, instances);
      if (instances.empty())
        return true;
    }
  }
  return false;
}

// Whether `op` itself (not an op nested in it) may read buffers that it does
// not use: its effects are unknown, as for a call, or it reads through
// something that is not a memref, such as an !llvm.ptr. A DHIR op does what the
// ops in it do.
static bool readsUnnamedBuffers(Operation *op) {
  if (op->hasTrait<OpTrait::IsTerminator>() ||
      isa_and_nonnull<DhirDialect>(op->getDialect()))
    return false;
  auto effects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!effects)
    return !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
  SmallVector<MemoryEffects::EffectInstance> instances;
  effects.getEffects(instances);
  return llvm::any_of(instances, [](const auto &inst) {
    Value value = inst.getValue();
    return isa<MemoryEffects::Read>(inst.getEffect()) &&
           (!value || !isa<BaseMemRefType>(value.getType()));
  });
}

static bool isConstantGlobal(Value base) {
  auto get = base.getDefiningOp<memref::GetGlobalOp>();
  if (!get)
    return false;
  auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
      get, get.getNameAttr());
  return global && global.getConstant();
}

// Ops that read only constant globals (through views) are not turned into
// tasks either, so that their result is neither gathered nor broadcast: every
// rank computes it, as for a pure initializer. That is torch-mlir's transpose
// of a weight. The op must be outside loops, write buffers the function
// allocates, and its body must read none of its outputs and touch no memory.
static bool isConstantInputLinalgOp(linalg::LinalgOp op) {
  if (op.getNumDpsInputs() == 0 || !op.hasPureBufferSemantics())
    return false;
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return false;
  for (Value in : op.getDpsInputs()) {
    SmallVector<Value> bases;
    if (!isa<BaseMemRefType>(in.getType()) ||
        !collectUnderlyingMemRefs(in, bases) ||
        !llvm::all_of(bases, isConstantGlobal))
      return false;
  }
  for (Value out : op.getDpsInits()) {
    SmallVector<Value> bases;
    if (!collectOwnAllocations(out, bases))
      return false;
  }
  return bodyIgnoresOutputsAndIsPure(op);
}

bool becomesLinalgTasks(linalg::LinalgOp op) {
  return !isPureInitLinalgOp(op) && !isConstantInputLinalgOp(op);
}

// The memrefs `op` takes as operands or that ops nested in it use from outside
// it.
static SmallVector<Value> memrefsUsedBy(Operation *op) {
  llvm::SetVector<Value> used;
  for (Value v : op->getOperands())
    used.insert(v);
  for (Region &r : op->getRegions())
    getUsedValuesDefinedAbove(r, used);
  SmallVector<Value> memrefs;
  for (Value v : used)
    if (isa<BaseMemRefType>(v.getType()))
      memrefs.push_back(v);
  return memrefs;
}

Operation *linalgDistributionScope(Operation *producer) {
  return producer->getParentWithTrait<OpTrait::IsIsolatedFromAbove>();
}

bool overwritesInit(linalg::LinalgOp op, OpOperand &init, int64_t parallelDim) {
  if (!isa<MemRefType>(init.get().getType()) ||
      !op.getMatchingBlockArgument(&init).use_empty())
    return false;
  llvm::SetVector<Value> captured;
  getUsedValuesDefinedAbove(op->getRegion(0), captured);
  if (captured.contains(init.get()))
    return false;
  AffineMap map = op.getMatchingIndexingMap(&init);
  if (!map.isProjectedPermutation())
    return false;
  if (parallelDim >= 0 && getOperandSliceDim(op, init, parallelDim) < 0)
    return false;
  // A dimension the output does not have must have an iteration, or nothing is
  // written.
  for (auto [dim, extent] : llvm::enumerate(op.getStaticLoopRanges()))
    if (!map.isFunctionOfDim(dim) &&
        (ShapedType::isDynamic(extent) || extent == 0))
      return false;
  return true;
}

int64_t getCopyRowDim(memref::CopyOp copy) {
  auto source = dyn_cast<MemRefType>(copy.getSource().getType());
  auto target = dyn_cast<MemRefType>(copy.getTarget().getType());
  if (!source || !target || !source.hasStaticShape() ||
      !target.hasStaticShape() || target.getRank() == 0)
    return -1;
  int64_t dim = 0;
  while (dim + 1 < target.getRank() && target.getDimSize(dim) == 1)
    ++dim;
  return dim;
}

// What the op writes: its outs, then the buffers its body stores into. Only a
// task's outputs reach the other nodes, so the latter are outputs too. A body
// that may write memory it cannot name may write the op's own memref operands
// as well.
static SmallVector<Value> collectOutputs(linalg::LinalgOp op) {
  llvm::SmallSetVector<Value, 4> bodyWrites;
  bool writesUnknown = false;
  for (Value written : collectBodyWrites(op->getRegion(0), &writesUnknown))
    bodyWrites.insert(written);
  if (writesUnknown)
    for (Value in : op.getDpsInputs())
      if (isa<BaseMemRefType>(in.getType()))
        bodyWrites.insert(in);
  SmallVector<Value> outputs(op.getDpsInits());
  for (Value written : bodyWrites)
    if (!llvm::is_contained(op.getDpsInits(), written))
      outputs.push_back(written);
  return outputs;
}

namespace {

// Where the elements of a memref lie in the buffer it is a view of, in
// elements from the buffer's start.
struct ViewLayout {
  Value base;
  int64_t offset;
  SmallVector<int64_t> shape, strides;

  // The first element of the view's slice [start, end) along `dim` (the whole
  // view if `dim` is -1) and the one after its last.
  std::pair<int64_t, int64_t> span(int64_t dim, int64_t start,
                                   int64_t end) const {
    int64_t first = offset, last = offset;
    for (auto [d, stride] : llvm::enumerate(strides)) {
      bool sliced = static_cast<int64_t>(d) == dim;
      first += (sliced ? start : 0) * stride;
      last += ((sliced ? end : shape[d]) - 1) * stride;
    }
    return {first, last + 1};
  }
};

} // namespace

// Nothing if the layout is not static, or the buffer is not known.
static std::optional<ViewLayout> getViewLayout(Value view) {
  auto type = dyn_cast<MemRefType>(view.getType());
  SmallVector<Value> bases;
  ViewLayout layout;
  if (!type || !type.hasStaticShape() || type.getNumElements() == 0 ||
      !collectUnderlyingMemRefs(view, bases) || bases.size() != 1 ||
      failed(type.getStridesAndOffset(layout.strides, layout.offset)) ||
      ShapedType::isDynamic(layout.offset) ||
      llvm::any_of(layout.strides, [](int64_t s) { return s <= 0; }))
    return std::nullopt;
  // These keep the buffer's pointer, so that the offset of their type counts
  // from its start. A memref.view, for one, moves it.
  while (Operation *def = view.getDefiningOp()) {
    if (!isa<memref::SubViewOp, memref::ExpandShapeOp, memref::CollapseShapeOp,
             memref::CastOp>(def))
      break;
    view = cast<ViewLikeOpInterface>(def).getViewSource();
  }
  if (view != bases.front() && !view.getDefiningOp<memref::GetGlobalOp>())
    return std::nullopt;
  layout.base = bases.front();
  llvm::append_range(layout.shape, type.getShape());
  return layout;
}

// How the linalg ops of a function are distributed, and which nodes need what
// they write.
//
// An op for which becomesLinalgTasks holds is split over the nodes (if
// chooseParallelDim finds a loop for that), runs on node 0, or is left to every
// node, like the ops for which it does not hold. Splitting it saves work, but
// may cost a message that running it in one place does not, and the reverse.
// choosePlacements starts with every op split that can be, and moves one op, a
// few that pass on rows without messages, or all of them, where that costs less
// in total.
//
// After a split op, each node has the rows it computed itself, and after an
// unsplit one, node 0 has all of them. Later ops decide whether that is enough:
// - A split op needs nothing more if each node uses only rows that it has;
//   otherwise every node needs all rows.
// - A memref.copy runs on every node. If its target is a buffer that only this
//   function can reach, a node has the rows of the copy that it had of the
//   source, and the readers of the copy decide; otherwise every node needs all
//   rows. On a cluster with GPUs, if each node uses only its own share of the
//   rows, each copies only those (partialCopies).
// - An unsplit op needs all rows on node 0, and so does the caller, if the
//   buffer is not one that only this function can reach.
// - Any other op needs all rows on every node, as every node runs it.
// Readers are the ops after the producer and, in a loop, all ops of that loop,
// the producer included, in the next iteration. There, a view that is made in
// the loop may be of other rows. If a later linalg op in the producer's block
// writes the same memref, passing on the rows is up to that op from there on.
//
// Aliases are traced through views, arith.select and scf.if; a dhir.task reads
// its operands and whatever its body uses; an op with unknown effects reads
// every buffer used in it, and those it may reach without using them
// (mayBeReadUnnamed), as does an op that reads through a pointer.
//
// One walk of the scope, before any of its linalg ops is converted, records
// the readers by the buffers they read; a query then looks only at the readers
// of its output's buffers.
class LinalgDistribution::Analysis {
public:
  static FailureOr<std::unique_ptr<Analysis>>
  get(Operation *scope, ArrayRef<TargetDeviceSpecAttr> devices,
      int64_t callWork) {
    std::unique_ptr<Analysis> result(new Analysis(devices));
    for (Region &region : scope->getRegions())
      for (Block &block : region)
        for (Operation &op : block)
          result->visit(&op, /*outerLoop=*/-1);
    if (failed(result->computeShares(scope)))
      return failure();
    if (callWork > 0 && devices.size() > 1)
      result->choosePlacements(callWork);
    if (devices.size() > 1)
      result->avoidUnsendable();
    // Now, as the conversion of the ops changes how the buffers are used.
    for (LinalgInfo &info : result->linalgOps)
      if (info.placement != Placement::EveryNode)
        for (Value out : info.outputs)
          info.needs.push_back(result->need(info, out));
    if (devices.size() > 1 && failed(result->findPartialCopies(scope)))
      return failure();
    return result;
  }

  // The queries of LinalgDistribution; see linalgPartition.h.
  bool becomesTasks(linalg::LinalgOp op) const {
    auto it = linalgIndex.find(op);
    return it != linalgIndex.end() &&
           linalgOps[it->second].placement != Placement::EveryNode;
  }

  int64_t parallelDim(linalg::LinalgOp op) const {
    const LinalgInfo &info = infoOf(op);
    return info.isSplit() ? info.splitDim : -1;
  }

  ArrayRef<Value> outputs(linalg::LinalgOp op) const {
    return infoOf(op).outputs;
  }
  ArrayRef<Need> needs(linalg::LinalgOp op) const { return infoOf(op).needs; }
  ArrayRef<PartialCopy> partialCopies() const { return copies; }

private:
  enum class Placement { Split, NodeZero, EveryNode };

  using Range = std::pair<int64_t, int64_t>;

  // The buffers a value may point into; `unknown` if it cannot be traced.
  struct Access {
    SmallVector<Value, 2> bases;
    bool unknown = false;

    bool mayTouch(ArrayRef<Value> buffers) const {
      return unknown || llvm::any_of(bases, [&](Value base) {
               return llvm::is_contained(buffers, base);
             });
    }
  };
  struct LinalgOperand {
    Value value;
    int64_t sliceDim; // If the op is split
  };
  struct LinalgInfo {
    linalg::LinalgOp op;
    unsigned position;
    int64_t outerLoop; // Position of its outermost enclosing loop, or -1
    Placement placement;
    int64_t splitDim;   // The loop dim to split, if it can be split, or -1
    int64_t extent = 0; // Of splitDim
    // What it reads: the memrefs its body captures, and its operands but for
    // the outputs it only overwrites.
    SmallVector<Value> captured;
    SmallVector<LinalgOperand> operands;
    SmallVector<Value> outputs;
    SmallVector<Need> needs; // Of `outputs`, once the placements are chosen

    bool isSplit() const { return placement == Placement::Split; }
  };
  // An op that reads buffers: a linalg op, a memref.copy, or any other, which
  // needs all rows on every node whenever it reads the buffer at all.
  struct Reader {
    Operation *op;
    unsigned position; // Preorder index of the op
    int64_t linalg = -1;
    memref::CopyOp copy = nullptr;
    int64_t outerLoop = -1; // Of a copy
  };
  // An op that writes a memref: a linalg op, or a memref.copy.
  struct Producer {
    Operation *op;
    unsigned position;
    int64_t outerLoop;
  };
  // What the nodes have of a memref after an op wrote it.
  struct Written {
    Value out;
    bool nodeZeroOnly = false; // Node 0 has all of it, the others nothing
    int64_t dim = -1;          // Otherwise, the dimension of the rows
    SmallVector<Range> rows;   // and those each node has
  };

  SmallVector<TargetDeviceSpecAttr> devices;
  std::vector<LinalgInfo> linalgOps;
  llvm::DenseMap<Operation *, size_t> linalgIndex;
  // The linalg ops that write a memref, in program order, by the memref.
  llvm::DenseMap<Value, SmallVector<size_t>> writersOf;
  std::vector<Reader> readers;
  llvm::DenseMap<Value, SmallVector<unsigned>> readersByBase;
  SmallVector<unsigned> unknownReaders;
  // The ops that may read a buffer without using it.
  SmallVector<Reader> unnamedReads;
  std::vector<unsigned> subtreeEnd; // By position: last position in the op
  llvm::DenseMap<Value, Access> accessCache;
  llvm::DenseMap<Value, std::optional<ViewLayout>> layoutCache;
  llvm::DenseMap<Value, bool> unnamedCache, privateCache, computedCache;
  // Each node's share of a split loop dim, by its extent; empty for a node
  // without one.
  std::map<int64_t, SmallVector<Range>> shares;
  SmallVector<PartialCopy> copies;

  explicit Analysis(ArrayRef<TargetDeviceSpecAttr> devices)
      : devices(devices) {}

  const LinalgInfo &infoOf(linalg::LinalgOp op) const {
    assert(becomesTasks(op) && "an op that does not become tasks");
    return linalgOps[linalgIndex.find(op)->second];
  }

  const Access &access(Value v) {
    auto [it, inserted] = accessCache.try_emplace(v);
    if (inserted)
      it->second.unknown = !collectUnderlyingMemRefs(v, it->second.bases);
    return it->second;
  }

  const std::optional<ViewLayout> &layout(Value v) {
    auto it = layoutCache.find(v);
    if (it == layoutCache.end())
      it = layoutCache.try_emplace(v, getViewLayout(v)).first;
    return it->second;
  }

  // mayBeReadUnnamed, which looks at every use of the buffer.
  bool isReadUnnamed(Value base) {
    auto [it, inserted] = unnamedCache.try_emplace(base);
    if (inserted)
      it->second = mayBeReadUnnamed(base);
    return it->second;
  }

  // Whether only this function can reach the buffer, by ops that use it.
  bool isPrivate(Value base) {
    auto [it, inserted] = privateCache.try_emplace(base);
    if (inserted)
      it->second = !isReadUnnamed(base) && !isReturned(base);
    return it->second;
  }

  static bool isReturned(Value base) {
    SmallVector<Value> aliases{base};
    llvm::DenseSet<Value> visited;
    while (!aliases.empty()) {
      Value v = aliases.pop_back_val();
      if (!visited.insert(v).second)
        continue;
      for (OpOperand &use : v.getUses())
        if (!addAliasMadeBy(use, aliases) &&
            isa<func::ReturnOp>(use.getOwner()))
          return true;
    }
    return false;
  }

  Need need(LinalgInfo &info, Value out) {
    Written written;
    written.out = out;
    written.nodeZeroOnly = !info.isSplit();
    if (info.isSplit()) {
      for (OpOperand &init : info.op.getDpsInitsMutable())
        if (init.get() == out)
          written.dim = getOperandSliceDim(info.op, init, info.splitDim);
      written.rows = shares.at(info.extent);
    }
    return needAfter({info.op, info.position, info.outerLoop}, written,
                     /*depth=*/0);
  }

  // Adds the nodes' shares of a loop dim or buffer dimension of size `extent`.
  LogicalResult computeShare(Operation *anchor, int64_t extent) {
    if (shares.count(extent))
      return success();
    auto chunks = computeCostBasedChunks(anchor, devices, 0, extent);
    if (failed(chunks))
      return failure();
    SmallVector<Range> &share = shares[extent];
    share.assign(devices.size(), {0, 0});
    for (const DeviceChunk &chunk : *chunks)
      share[chunk.deviceIndex] = {chunk.start, chunk.end};
    return success();
  }

  LogicalResult computeShares(Operation *anchor) {
    for (const LinalgInfo &info : linalgOps)
      if (info.splitDim >= 0 && failed(computeShare(anchor, info.extent)))
        return failure();
    return success();
  }

  // Finds the copies of which each node uses only the rows that it would have
  // written if the copy were split over the nodes like a linalg op. It then
  // need not copy the others, which may not be on its GPU, or not be current.
  LogicalResult findPartialCopies(Operation *anchor) {
    for (const Reader &reader : readers) {
      if (!reader.copy)
        continue;
      memref::CopyOp copy = reader.copy;
      int64_t dim = getCopyRowDim(copy);
      if (dim < 0)
        continue;
      int64_t extent =
          cast<MemRefType>(copy.getTarget().getType()).getDimSize(dim);
      if (extent < 2)
        continue;
      if (failed(computeShare(anchor, extent)))
        return failure();
      Written written;
      written.out = copy.getTarget();
      written.dim = dim;
      written.rows = shares.at(extent);
      if (needAfter({reader.op, reader.position, reader.outerLoop}, written,
                    /*depth=*/0) != Need::None)
        continue;
      PartialCopy partial{copy, {}};
      for (Range rows : written.rows)
        partial.rows.append({rows.first, rows.second});
      copies.push_back(std::move(partial));
    }
    return success();
  }

  static bool contains(Range outer, Range inner) {
    return inner.first >= inner.second ||
           (outer.first <= inner.first && inner.second <= outer.second);
  }

  // The rows of `view` along `dim`, whose elements lie one row after another,
  // that have an element in `span`; std::nullopt if they do not lie that way.
  static std::optional<Range> rowsIn(const ViewLayout &view, int64_t dim,
                                     Range span) {
    for (int64_t d = 0; d < dim; ++d)
      if (view.shape[d] != 1)
        return std::nullopt;
    auto [first, last] = view.span(dim, 0, 1);
    int64_t stride = view.strides[dim];
    if (view.shape[dim] > 1 && last - first > stride)
      return std::nullopt;
    // Row i takes [first + i * stride, last + i * stride).
    int64_t begin = llvm::divideFloorSigned(span.first - last, stride) + 1;
    int64_t end = llvm::divideCeilSigned(span.second - first, stride);
    return Range{std::max<int64_t>(begin, 0), std::min(end, view.shape[dim])};
  }

  // Whether each node has the rows of `written` that it uses if it takes the
  // slice `slices[node]` along `sliceDim` of `view` (all of it if -1).
  // `sameView`: whether `written.out`, as a value, is still the same view.
  bool hasRowsOf(const Written &written, Value view, int64_t sliceDim,
                 ArrayRef<Range> slices, bool sameView) {
    if (written.nodeZeroOnly || written.dim < 0)
      return false;
    if (sameView && view == written.out && sliceDim == written.dim)
      return llvm::all_of(llvm::zip_equal(written.rows, slices), [](auto pair) {
        return contains(std::get<0>(pair), std::get<1>(pair));
      });
    const std::optional<ViewLayout> outLayout = layout(written.out);
    const std::optional<ViewLayout> viewLayout = layout(view);
    if (!outLayout || !viewLayout || outLayout->base != viewLayout->base)
      return false;
    for (auto [rows, slice] : llvm::zip_equal(written.rows, slices)) {
      if (slice.first >= slice.second)
        continue;
      std::optional<Range> used =
          rowsIn(*outLayout, written.dim,
                 viewLayout->span(sliceDim, slice.first, slice.second));
      if (!used || !contains(rows, *used))
        return false;
    }
    return true;
  }

  // What the nodes have of the target of `copy` if they have `written`: the
  // rows whose source they have; std::nullopt if that is unknown. `sameView` as
  // for hasRowsOf.
  std::optional<Written> copied(const Written &written, memref::CopyOp copy,
                                bool sameView) {
    Value source = copy.getSource();
    Written result;
    result.out = copy.getTarget();
    result.nodeZeroOnly = written.nodeZeroOnly;
    const Access target = access(result.out);
    const Access from = access(source);
    if (target.unknown || from.unknown || target.mayTouch(from.bases) ||
        !llvm::all_of(target.bases, [&](Value b) { return isPrivate(b); }))
      return std::nullopt;
    if (written.nodeZeroOnly)
      return result;
    if (sameView && source == written.out) {
      result.dim = written.dim;
      result.rows = written.rows;
      return result;
    }

    const std::optional<ViewLayout> outLayout = layout(written.out);
    const std::optional<ViewLayout> sourceLayout = layout(source);
    if (written.dim < 0 || !outLayout || !sourceLayout ||
        outLayout->base != sourceLayout->base || sourceLayout->shape.empty())
      return std::nullopt;
    ArrayRef<int64_t> shape = sourceLayout->shape;
    result.dim = 0;
    while (result.dim + 1 < static_cast<int64_t>(shape.size()) &&
           shape[result.dim] == 1)
      ++result.dim;
    auto rowsOfOut = [&](int64_t row) {
      return rowsIn(*outLayout, written.dim,
                    sourceLayout->span(result.dim, row, row + 1));
    };
    if (!rowsOfOut(0))
      return std::nullopt;
    // A later row of the source never uses earlier rows of the output.
    auto firstRowWhere = [&](function_ref<bool(Range)> holds) {
      int64_t begin = 0, end = shape[result.dim];
      while (begin < end) {
        int64_t middle = begin + (end - begin) / 2;
        if (holds(*rowsOfOut(middle)))
          end = middle;
        else
          begin = middle + 1;
      }
      return begin;
    };
    for (Range rows : written.rows)
      result.rows.push_back(
          {firstRowWhere([&](Range used) { return used.first >= rows.first; }),
           firstRowWhere(
               [&](Range used) { return used.second > rows.second; })});
    return result;
  }

  static bool isInLoop(Region *region) {
    for (Operation *p = region->getParentOp(); p; p = p->getParentOp())
      if (isa<LoopLikeOpInterface>(p))
        return true;
    return false;
  }

  // The next linalg op of the producer's block that writes the same memref, if
  // one does. It passes on whole rows, so if it leaves some elements of them as
  // they were, it counts as a reader of those.
  std::optional<unsigned> nextWriter(const Producer &producer, Value out) {
    auto it = writersOf.find(out);
    if (it == writersOf.end())
      return std::nullopt;
    auto next = llvm::partition_point(it->second, [&](size_t index) {
      return linalgOps[index].position <= producer.position;
    });
    for (; next != it->second.end(); ++next)
      if (linalgOps[*next].op->getBlock() == producer.op->getBlock())
        return linalgOps[*next].position;
    return std::nullopt;
  }

  // Calls `visit` with each op that may read what `producer` wrote to `out`,
  // which points into `bases`, until it returns false:
  // - `reader`,
  // - `sameView`: whether `out` is then surely the view that was written. Made
  //   in a loop, it may be of other rows in the next iteration;
  // - `unnamed`: whether the op may read a buffer that it does not use.
  void forEachReader(
      const Producer &producer, Value out, ArrayRef<Value> bases,
      std::optional<unsigned> nextWriter,
      function_ref<bool(const Reader &, bool sameView, bool unnamed)> visit) {
    // In a loop, whatever is in it runs after the producer, in the next
    // iteration, and so does the producer itself. Up to the next writer, there
    // is no next iteration.
    unsigned begin = !nextWriter && producer.outerLoop >= 0
                         ? static_cast<unsigned>(producer.outerLoop) + 1
                         : producer.position + 1;
    unsigned end = nextWriter ? *nextWriter + 1 : subtreeEnd.size();
    bool madeInLoop = isInLoop(out.getParentRegion());

    auto visitIn = [&](auto &&list, auto &&readerOf, bool unnamed) {
      auto it = llvm::partition_point(list, [&](const auto &entry) {
        return readerOf(entry).position < begin;
      });
      for (; it != list.end(); ++it) {
        const Reader &reader = readerOf(*it);
        if (reader.position >= end)
          break;
        // An op that contains the producer: the ops in it are readers too.
        if (reader.position < producer.position &&
            producer.position <= subtreeEnd[reader.position])
          continue;
        bool sameView = !madeInLoop;
        if (!sameView && reader.position > producer.position) {
          // An op after the producer in its block always runs after it, in the
          // same iteration.
          Operation *op =
              producer.op->getBlock()->findAncestorOpInBlock(*reader.op);
          sameView = op && producer.op->isBeforeInBlock(op);
        }
        if (!visit(reader, sameView, unnamed))
          return false;
      }
      return true;
    };
    auto byIndex = [&](unsigned r) -> const Reader & { return readers[r]; };

    if (llvm::any_of(bases, [&](Value base) { return isReadUnnamed(base); }) &&
        !visitIn(
            unnamedReads, [](const Reader &r) -> const Reader & { return r; },
            /*unnamed=*/true))
      return;
    if (!visitIn(unknownReaders, byIndex, /*unnamed=*/false))
      return;
    for (Value base : bases)
      if (auto it = readersByBase.find(base); it != readersByBase.end())
        if (!visitIn(it->second, byIndex, /*unnamed=*/false))
          return;
  }

  // Chains of copies are short; those of a loop may have no end.
  static constexpr unsigned kMaxCopies = 8;

  // Which nodes need all of `written`, which `producer` wrote.
  Need needAfter(const Producer &producer, const Written &written,
                 unsigned depth) {
    const Access out = access(written.out);
    if (out.unknown || depth > kMaxCopies)
      return Need::EveryNode;

    std::optional<unsigned> next = nextWriter(producer, written.out);
    Need need = Need::None;
    if (!next &&
        !llvm::all_of(out.bases, [&](Value base) { return isPrivate(base); }))
      need = Need::NodeZero;
    forEachReader(producer, written.out, out.bases, next,
                  [&](const Reader &reader, bool sameView, bool unnamed) {
                    Need forReader = unnamed
                                         ? needOfUnnamed(reader)
                                         : needOf(reader, written, out.bases,
                                                  sameView, depth);
                    need = std::max(need, forReader);
                    return need != Need::EveryNode;
                  });
    return need;
  }

  // Which nodes need all of a buffer that `reader` may read without using it:
  // an unsplit linalg op reads on node 0.
  Need needOfUnnamed(const Reader &reader) const {
    return reader.linalg >= 0 &&
                   linalgOps[reader.linalg].placement == Placement::NodeZero
               ? Need::NodeZero
               : Need::EveryNode;
  }

  // Which nodes need all of `written` for `reader`, a later op.
  Need needOf(const Reader &reader, const Written &written,
              ArrayRef<Value> bases, bool sameView, unsigned depth) {
    if (reader.copy) {
      std::optional<Written> copy = copied(written, reader.copy, sameView);
      return copy ? needAfter({reader.op, reader.position, reader.outerLoop},
                              *copy, depth + 1)
                  : Need::EveryNode;
    }
    if (reader.linalg < 0)
      return Need::EveryNode;
    const LinalgInfo &info = linalgOps[reader.linalg];
    if (!info.isSplit())
      return info.placement == Placement::NodeZero ? Need::NodeZero
                                                   : Need::EveryNode;
    // Each node reads what the body captures in full.
    for (Value v : info.captured)
      if (access(v).mayTouch(bases))
        return Need::EveryNode;
    for (const LinalgOperand &opd : info.operands)
      if (access(opd.value).mayTouch(bases) &&
          !hasRowsOf(written, opd.value, opd.sliceDim, shares.at(info.extent),
                     sameView))
        return Need::EveryNode;
    return Need::None;
  }

  // Indexes reader `r` under the buffers `v` may point into.
  void index(unsigned r, Value v) {
    if (!isa<BaseMemRefType>(v.getType()))
      return;
    const Access &a = access(v);
    if (a.unknown) {
      if (unknownReaders.empty() || unknownReaders.back() != r)
        unknownReaders.push_back(r);
      return;
    }
    for (Value base : a.bases) {
      SmallVector<unsigned> &list = readersByBase[base];
      if (list.empty() || list.back() != r)
        list.push_back(r);
    }
  }

  // A reader of the memrefs among `values`.
  void addReader(Reader reader, ArrayRef<Value> values) {
    unsigned r = readers.size();
    readers.push_back(reader);
    for (Value v : values)
      index(r, v);
  }

  void visitLinalgOp(linalg::LinalgOp op, unsigned position,
                     int64_t outerLoop) {
    LinalgInfo info;
    info.op = op;
    info.position = position;
    info.outerLoop = outerLoop;
    bool isTasks = becomesLinalgTasks(op);
    // An op on tensors is an error later: a task has no buffer to send.
    bool onTensors =
        llvm::any_of(op->getOperandTypes(), llvm::IsaPred<TensorType>);
    info.splitDim = isTasks && !onTensors ? chooseParallelDim(op) : -1;
    info.placement = !isTasks             ? Placement::EveryNode
                     : info.splitDim >= 0 ? Placement::Split
                                          : Placement::NodeZero;
    if (info.splitDim >= 0)
      info.extent = op.getStaticLoopRanges()[info.splitDim];

    size_t number = linalgOps.size();
    linalgIndex[op] = number;
    // A pure initializer, or an op on constants, reads nothing that another op
    // writes.
    if (isTasks) {
      info.outputs = collectOutputs(op);
      llvm::SetVector<Value> captured;
      getUsedValuesDefinedAbove(op->getRegion(0), captured);
      for (Value v : captured)
        if (isa<BaseMemRefType>(v.getType()))
          info.captured.push_back(v);
      SmallVector<Value> read = info.captured;
      for (OpOperand &opd : op->getOpOperands()) {
        if (!isa<BaseMemRefType>(opd.get().getType()) ||
            (op.isDpsInit(&opd) && overwritesInit(op, opd, info.splitDim)))
          continue;
        info.operands.push_back(
            {opd.get(), info.splitDim < 0
                            ? -1
                            : getOperandSliceDim(op, opd, info.splitDim)});
        read.push_back(opd.get());
      }
      Reader reader{op, position};
      reader.linalg = number;
      addReader(reader, read);
      WalkResult body = op->getRegion(0).walk([](Operation *nested) {
        return readsUnnamedBuffers(nested) ? WalkResult::interrupt()
                                           : WalkResult::advance();
      });
      if (body.wasInterrupted())
        unnamedReads.push_back(reader);
    }
    for (OpOperand &init : op.getDpsInitsMutable())
      if (isTasks || overwritesInit(op, init, -1))
        writersOf[init.get()].push_back(number);
    linalgOps.push_back(std::move(info));
  }

  // Whether every node has the same `v`, which is not a memref: it is computed
  // from constants, from the function's scalar arguments, which every node is
  // called with, and from what is loaded from buffers that are computed here.
  bool isSameOnEveryNode(Value v, llvm::DenseSet<Value> &visited) {
    if (!visited.insert(v).second)
      return true;
    if (auto arg = dyn_cast<BlockArgument>(v))
      return arg.getOwner()->isEntryBlock() &&
             isa<func::FuncOp, dhir::ScheduleOp>(arg.getOwner()->getParentOp());
    Operation *def = v.getDefiningOp();
    if (auto load = dyn_cast<memref::LoadOp>(def)) {
      const Access from = access(load.getMemRef());
      if (from.unknown || !llvm::all_of(from.bases, [&](Value base) {
            return isComputedHere(base, visited);
          }))
        return false;
    } else if (!isa<memref::DimOp, affine::AffineApplyOp>(def) &&
               !isa_and_nonnull<arith::ArithDialect, math::MathDialect>(
                   def->getDialect())) {
      return false;
    }
    return llvm::all_of(def->getOperands(), [&](Value operand) {
      return isa<BaseMemRefType>(operand.getType()) ||
             isSameOnEveryNode(operand, visited);
    });
  }

  // Whether that holds for every value but memrefs that `op` or its body takes
  // from outside.
  bool usesSameScalars(linalg::LinalgOp op, llvm::DenseSet<Value> &visited) {
    llvm::SetVector<Value> used;
    used.insert(op->operand_begin(), op->operand_end());
    getUsedValuesDefinedAbove(op->getRegion(0), used);
    return llvm::all_of(used, [&](Value v) {
      return isa<BaseMemRefType>(v.getType()) || isSameOnEveryNode(v, visited);
    });
  }

  // Whether `base` only ever holds what this function computes from values that
  // every node has, or what linalg tasks write to it. The nodes then have the
  // same contents wherever need() says so. A buffer that the caller passes may
  // differ from node to node: after an earlier call, only node 0 has all of its
  // results.
  bool isComputedHere(Value base, llvm::DenseSet<Value> &visited) {
    if (auto it = computedCache.find(base); it != computedCache.end())
      return it->second;
    if (!visited.insert(base).second || isConstantGlobal(base))
      return true;
    // What `visited` cuts short may still turn out to be false, so only that is
    // known for sure.
    auto no = [&] { return computedCache[base] = false; };
    if (!isPrivate(base))
      return no();
    SmallVector<Value> aliases{base};
    llvm::DenseSet<Value> seen;
    while (!aliases.empty()) {
      Value v = aliases.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (auto op = dyn_cast<linalg::LinalgOp>(user)) {
          // Every node runs those that never become tasks.
          if (op.isDpsInit(&use) && !becomesLinalgTasks(op) &&
              !usesSameScalars(op, visited))
            return no();
          continue;
        }
        if (addAliasMadeBy(use, aliases))
          continue;
        auto effects = dyn_cast<MemoryEffectOpInterface>(user);
        if (!effects)
          return no();
        if (!effects.getEffectOnValue<MemoryEffects::Write>(v))
          continue;
        auto copy = dyn_cast<memref::CopyOp>(user);
        if (!copy)
          return no();
        const Access source = access(copy.getSource());
        if (source.unknown || !llvm::all_of(source.bases, [&](Value b) {
              return isComputedHere(b, visited);
            }))
          return no();
      }
    }
    return true;
  }

  // Whether every node may run the op, which becomes tasks otherwise. In a
  // loop, dhir-to-mpi takes no other ops between tasks.
  bool canRunOnEveryNode(const LinalgInfo &info) {
    linalg::LinalgOp op = info.op;
    if (info.outerLoop >= 0 || !info.captured.empty() ||
        !op.hasPureBufferSemantics() ||
        !llvm::all_of(op.getBlock()->without_terminator(),
                      [](Operation &o) { return isMemoryEffectFree(&o); }))
      return false;
    llvm::DenseSet<Value> visited;
    bool can =
        usesSameScalars(op, visited) &&
        llvm::all_of(info.operands, [&](const LinalgOperand &opd) {
          const Access read = access(opd.value);
          return !read.unknown && llvm::all_of(read.bases, [&](Value base) {
            return isComputedHere(base, visited);
          });
        });
    // Nothing on the way was false, so all of it is true.
    if (can)
      for (Value v : visited)
        if (isa<BaseMemRefType>(v.getType()))
          computedCache[v] = true;
    return can;
  }

  // Whether dhir-to-mpi can send what the op writes to `out` where it runs: as
  // one block, or one of each node's rows. What the type does not say is
  // checked when the program runs.
  bool canSend(const LinalgInfo &info, Value out) {
    auto type = dyn_cast<MemRefType>(out.getType());
    if (!type || type.getRank() == 0)
      return true;
    if (!info.isSplit())
      return getContiguity(type) != Contiguity::NonContiguous;
    SmallVector<int64_t> shape(type.getShape());
    for (OpOperand &init : linalg::LinalgOp(info.op).getDpsInitsMutable()) {
      if (init.get() != out)
        continue;
      int64_t &rows = shape[getOperandSliceDim(info.op, init, info.splitDim)];
      rows = 0;
      for (Range share : shares.at(info.extent))
        rows = std::max(rows, share.second - share.first);
    }
    return getContiguity(MemRefType::get(
               shape, type.getElementType(), type.getLayout(),
               type.getMemorySpace())) != Contiguity::NonContiguous;
  }

  // Whether the output `out` is sent, given which nodes need all of it.
  static bool isSent(const LinalgInfo &info, Need need) {
    return need == Need::EveryNode ||
           (need == Need::NodeZero && info.isSplit());
  }

  // Runs a split op on node 0 if its rows cannot be sent, but must be, and
  // running it there helps.
  void avoidUnsendable() {
    auto sendsUnsendable = [&](LinalgInfo &info) {
      return llvm::any_of(info.outputs, [&](Value out) {
        return !canSend(info, out) && isSent(info, need(info, out));
      });
    };
    // An op that moves may need rows on node 0 that nothing was sent before.
    for (bool changed = true; changed;) {
      changed = false;
      for (LinalgInfo &info : linalgOps) {
        if (!info.isSplit() || !sendsUnsendable(info))
          continue;
        info.placement = Placement::NodeZero;
        if (sendsUnsendable(info))
          info.placement = Placement::Split;
        else
          changed = true;
      }
    }
  }

  // For each linalg op, the others whose messages depend on where it runs:
  // those that write what it reads, also through copies.
  std::vector<SmallVector<size_t>> findProducers() {
    std::vector<llvm::SmallSetVector<size_t, 4>> found(linalgOps.size());
    for (size_t p = 0; p < linalgOps.size(); ++p) {
      const LinalgInfo &info = linalgOps[p];
      if (info.placement == Placement::EveryNode)
        continue;
      SmallVector<std::tuple<Producer, Value, unsigned>> worklist;
      for (Value out : info.outputs)
        worklist.push_back({{info.op, info.position, info.outerLoop}, out, 0});
      llvm::DenseSet<Operation *> copies;
      while (!worklist.empty()) {
        auto [producer, out, depth] = worklist.pop_back_val();
        const Access to = access(out);
        if (to.unknown || depth > kMaxCopies)
          continue;
        forEachReader(producer, out, to.bases, nextWriter(producer, out),
                      [&, depth = depth](const Reader &reader, bool, bool) {
                        if (reader.linalg >= 0)
                          found[reader.linalg].insert(p);
                        else if (reader.copy && copies.insert(reader.op).second)
                          worklist.push_back(
                              {{reader.op, reader.position, reader.outerLoop},
                               memref::CopyOp(reader.copy).getTarget(),
                               depth + 1});
                        return true;
                      });
      }
    }
    std::vector<SmallVector<size_t>> producers;
    for (auto &set : found)
      producers.push_back(llvm::to_vector(set));
    return producers;
  }

  void choosePlacements(int64_t callWork) {
    // In the time of a message without contents, about this many bytes move.
    constexpr double kBytesPerCall = 32768;
    // How many units of work a GPU does in the time a CPU node needs for one: a
    // rough, low estimate, as resnet18's kernels take about 1/60 of the time on
    // a Tesla T4 that it takes on 4 vCPUs.
    constexpr double kGpuSpeed = 32;
    // More than any program costs: what dhir-to-mpi would reject.
    constexpr double kUnsendable = 1e30;
    // The time a unit of work takes on each node, as a multiple of the least.
    SmallVector<double> slowness;
    bool anyGpu = false, allGpus = true;
    for (TargetDeviceSpecAttr device : devices) {
      auto cost =
          dyn_cast_or_null<FloatAttr>(getDeviceAttribute(device, "cost"));
      slowness.push_back(cost ? cost.getValueAsDouble() : 1.0);
      anyGpu |= deviceHasGpus(device);
      allGpus &= deviceHasGpus(device);
    }
    // With CPU nodes in the cluster too, a message counts as on a CPU cluster:
    // only "cost" says how much faster the GPUs are, and few configs give it.
    double messageWork = allGpus ? callWork * kGpuSpeed : callWork;
    double fastest = *llvm::min_element(slowness);
    for (double &s : slowness)
      s /= fastest;
    double slowest = *llvm::max_element(slowness);

    // All costs are in units of work on the fastest node.
    auto messageCost = [&](LinalgInfo &info) {
      if (info.placement == Placement::EveryNode)
        return 0.0;
      double cost = 0;
      for (Value out : info.outputs) {
        if (!isSent(info, need(info, out)))
          continue;
        if (!canSend(info, out)) {
          cost += kUnsendable;
          continue;
        }
        auto type = dyn_cast<MemRefType>(out.getType());
        double bytes = 0;
        if (type && type.hasStaticShape() &&
            type.getElementType().isIntOrFloat())
          bytes = static_cast<double>(type.getNumElements()) *
                  llvm::divideCeil(type.getElementTypeBitWidth(), 8);
        // What a node receives if the shares are equal.
        if (info.isSplit())
          bytes -= bytes / devices.size();
        cost += messageWork * (1.0 + bytes / kBytesPerCall);
      }
      return cost;
    };

    size_t numOps = linalgOps.size();
    std::vector<int64_t> work(numOps, 0);
    std::vector<bool> anywhere(numOps, false); // May run on every node
    for (auto [i, info] : llvm::enumerate(linalgOps)) {
      if (info.placement == Placement::EveryNode)
        continue;
      work[i] = getWork(info.op.getStaticLoopRanges(), getBodyCost(info.op));
      // Every node runs it on its CPU: too slow for a large op if there are
      // GPUs.
      anywhere[i] = (!anyGpu || work[i] < callWork) && canRunOnEveryNode(info);
    }
    auto computeCost = [&](size_t i) {
      const LinalgInfo &info = linalgOps[i];
      if (info.placement == Placement::NodeZero)
        return work[i] * slowness[0];
      if (info.placement == Placement::EveryNode)
        return work[i] * slowest;
      double longest = 0;
      for (auto [share, s] : llvm::zip_equal(shares.at(info.extent), slowness))
        longest = std::max(longest, (share.second - share.first) * s);
      return work[i] * longest / info.extent;
    };

    const std::vector<SmallVector<size_t>> producers = findProducers();
    std::vector<double> messages; // Of each op, where they all run now
    for (LinalgInfo &info : linalgOps)
      messages.push_back(messageCost(info));

    // Runs the ops `group` in the one of `choices` that costs least, if that is
    // less than where they run now.
    auto moveToBest = [&](ArrayRef<size_t> group, ArrayRef<Placement> choices) {
      llvm::SetVector<size_t> affected(group.begin(), group.end());
      for (size_t i : group)
        affected.insert(producers[i].begin(), producers[i].end());
      SmallVector<Placement> best;
      SmallVector<double> bestMessages;
      double least = 0;
      for (size_t i : group) {
        best.push_back(linalgOps[i].placement);
        least += computeCost(i);
      }
      for (size_t i : affected) {
        bestMessages.push_back(messages[i]);
        least += messages[i];
      }
      bool changed = false;
      for (Placement choice : choices) {
        double cost = 0;
        for (size_t i : group) {
          linalgOps[i].placement = choice;
          cost += computeCost(i);
        }
        SmallVector<double> newMessages;
        for (size_t i : affected) {
          newMessages.push_back(messageCost(linalgOps[i]));
          cost += newMessages.back();
        }
        if (cost >= least)
          continue;
        least = cost;
        best.assign(group.size(), choice);
        bestMessages = std::move(newMessages);
        changed = true;
      }
      for (auto [i, placement] : llvm::zip_equal(group, best))
        linalgOps[i].placement = placement;
      for (auto [i, cost] : llvm::zip_equal(affected, bestMessages))
        messages[i] = cost;
      return changed;
    };

    auto moveOne = [&](size_t i) {
      const LinalgInfo &info = linalgOps[i];
      // One that was left to every node here stays so.
      if (info.placement == Placement::EveryNode)
        return false;
      SmallVector<Placement, 2> choices;
      if (info.isSplit())
        choices.push_back(Placement::NodeZero);
      else if (info.splitDim >= 0)
        choices.push_back(Placement::Split);
      if (anywhere[i])
        choices.push_back(Placement::EveryNode);
      return moveToBest(i, choices);
    };

    // Split ops that pass on rows without a message: moving one of them alone
    // would only move the message at the end of the chain.
    auto moveChains = [&] {
      llvm::EquivalenceClasses<size_t> chains;
      for (size_t i = 0; i < numOps; ++i) {
        if (!linalgOps[i].isSplit())
          continue;
        chains.insert(i);
        for (size_t p : producers[i])
          if (linalgOps[p].isSplit() && messages[p] == 0)
            chains.unionSets(p, i);
      }
      std::map<size_t, SmallVector<size_t>> groups;
      for (size_t i = 0; i < numOps; ++i)
        if (linalgOps[i].isSplit())
          groups[chains.getLeaderValue(i)].push_back(i);
      bool changed = false;
      for (auto &[leader, group] : groups) {
        if (group.size() < 2)
          continue;
        SmallVector<Placement, 2> choices{Placement::NodeZero};
        if (llvm::all_of(group, [&](size_t i) { return anywhere[i]; }))
          choices.push_back(Placement::EveryNode);
        changed |= moveToBest(group, choices);
      }
      return changed;
    };

    // A move may make another one pay off, of an op before or after it: hence
    // both directions. A few passes find most of them.
    auto improve = [&] {
      constexpr int kMaxPasses = 4;
      for (int pass = 0; pass < kMaxPasses; ++pass) {
        bool changed = false;
        for (size_t i = 0; i < numOps; ++i)
          changed |= moveOne(pass % 2 == 0 ? i : numOps - 1 - i);
        changed |= moveChains();
        if (!changed)
          break;
      }
    };
    improve();

    // In a program of several small chains, moving one of them to node 0 does
    // not save its messages: the next one still needs its rows on every node.
    // Moving all of them does. Then a large op may pay for its own messages.
    SmallVector<size_t> split;
    for (size_t i = 0; i < numOps; ++i)
      if (linalgOps[i].isSplit())
        split.push_back(i);
    if (split.size() > 1 && moveToBest(split, Placement::NodeZero))
      improve();
  }

  void visit(Operation *op, int64_t outerLoop) {
    unsigned position = subtreeEnd.size();
    subtreeEnd.push_back(position);
    bool descend = true;

    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      visitLinalgOp(linalgOp, position, outerLoop);
      descend = false;
    } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      Reader reader{op, position};
      reader.copy = copy;
      reader.outerLoop = outerLoop;
      addReader(reader, copy.getSource());
    } else if (isa<dhir::TaskOp>(op)) {
      // Neither a task's operands nor its body have a memory effect interface.
      // Its nested ops are still visited, for producers inside it.
      addReader({op, position}, memrefsUsedBy(op));
    } else if (!isa<ViewLikeOpInterface>(op) &&
               !op->hasTrait<OpTrait::IsTerminator>()) {
      if (readsUnnamedBuffers(op))
        unnamedReads.push_back({op, position});
      if (op->getNumRegions() > 0)
        addReader({op, position}, llvm::to_vector(op->getOperands()));
      if (auto effects = getEffectsRecursively(op)) {
        if (op->getNumRegions() == 0)
          for (const MemoryEffects::EffectInstance &inst : *effects) {
            if (!isa<MemoryEffects::Read>(inst.getEffect()))
              continue;
            if (Value val = inst.getValue())
              addReader({op, position}, val);
            else
              addReader({op, position}, llvm::to_vector(op->getOperands()));
          }
      } else {
        // Unknown effects (e.g. a loop that calls a function): any buffer used
        // in it may be read. Its nested ops are still visited, for producers
        // inside it.
        addReader({op, position}, memrefsUsedBy(op));
      }
    }

    if (descend) {
      int64_t loop = outerLoop < 0 && isa<LoopLikeOpInterface>(op)
                         ? static_cast<int64_t>(position)
                         : outerLoop;
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (Operation &nested : block)
            visit(&nested, loop);
    }
    subtreeEnd[position] = subtreeEnd.size() - 1;
  }
};

LinalgDistribution::LinalgDistribution(std::unique_ptr<Analysis> analysis)
    : analysis(std::move(analysis)) {}

LinalgDistribution::~LinalgDistribution() = default;

FailureOr<std::unique_ptr<LinalgDistribution>>
LinalgDistribution::get(Operation *scope,
                        ArrayRef<TargetDeviceSpecAttr> devices,
                        int64_t callWork) {
  auto analysis = Analysis::get(scope, devices, callWork);
  if (failed(analysis))
    return failure();
  return std::unique_ptr<LinalgDistribution>(
      new LinalgDistribution(std::move(*analysis)));
}

bool LinalgDistribution::becomesTasks(linalg::LinalgOp op) const {
  return analysis->becomesTasks(op);
}

int64_t LinalgDistribution::parallelDim(linalg::LinalgOp op) const {
  return analysis->parallelDim(op);
}

ArrayRef<Value> LinalgDistribution::outputs(linalg::LinalgOp op) const {
  return analysis->outputs(op);
}

ArrayRef<LinalgDistribution::Need>
LinalgDistribution::needs(linalg::LinalgOp op) const {
  return analysis->needs(op);
}

ArrayRef<LinalgDistribution::PartialCopy>
LinalgDistribution::partialCopies() const {
  return analysis->partialCopies();
}

} // namespace dhir
} // namespace mlir
