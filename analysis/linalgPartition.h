#pragma once

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "analysis/bodyWrites.h"
#include "includes/dhirDialect.h"
#include "includes/utils.h"

namespace mlir {
namespace dhir {

inline int64_t getOperandSliceDim(linalg::LinalgOp op, OpOperand &opd,
                                  int64_t dp) {
  AffineMap m = op.getMatchingIndexingMap(&opd);
  for (auto [i, r] : llvm::enumerate(m.getResults()))
    if (auto d = mlir::dyn_cast<AffineDimExpr>(r))
      if (d.getPosition() == static_cast<unsigned>(dp))
        return static_cast<int64_t>(i);
  return -1;
}

// Returns the loop dim to distribute, or -1 for a single unpartitioned task.
// An op whose body writes memory is not distributed: which part of the buffer
// each node would write is unknown, so it could not be communicated.
inline int64_t chooseParallelDim(linalg::LinalgOp op) {
  if (op.getNumDpsInits() == 0)
    return -1;
  bool writesUnknown = false;
  if (!collectBodyWrites(op->getRegion(0), &writesUnknown).empty() ||
      writesUnknown)
    return -1;
  for (Type t : op->getOperandTypes())
    if (mlir::isa<TensorType>(t))
      return -1;

  AffineMap m0 = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
  if (m0.getNumResults() == 0)
    return -1;
  auto e = mlir::dyn_cast<AffineDimExpr>(m0.getResult(0));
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

    int64_t sliceDim = getOperandSliceDim(op, opd, d);
    if (sliceDim > 0)
      return -1;
    if (op.isDpsInit(&opd) && sliceDim != 0)
      return -1;
  }
  return d;
}

// Whether the op's body reads none of its outputs and touches no memory, so
// that what it writes depends only on its inputs.
inline bool bodyIgnoresOutputsAndIsPure(linalg::LinalgOp op) {
  Block *body = op.getBlock();
  return llvm::all_of(body->getArguments().drop_front(op.getNumDpsInputs()),
                      [](BlockArgument arg) { return arg.use_empty(); }) &&
         llvm::all_of(body->without_terminator(),
                      [](Operation &o) { return isMemoryEffectFree(&o); });
}

// Pure initializers are not turned into tasks; they later run on every rank as
// non-task ops. That is fill, or an input-less map/generic whose body ignores
// its outs and touches no memory.
inline bool isPureInitLinalgOp(linalg::LinalgOp op) {
  if (isa<linalg::FillOp>(op))
    return true;
  if (op.getNumDpsInputs() != 0 || !isa<linalg::MapOp, linalg::GenericOp>(op))
    return false;
  return bodyIgnoresOutputsAndIsPure(op);
}

// Whether `v` can only point into buffers the enclosing function allocates,
// which are appended to `bases`.
inline bool collectOwnAllocations(Value v, SmallVectorImpl<Value> &bases) {
  return collectUnderlyingMemRefs(v, bases) &&
         llvm::all_of(bases, [](Value base) {
           return base.getDefiningOp<memref::AllocOp>() ||
                  base.getDefiningOp<memref::AllocaOp>();
         });
}

// If the user of `use`, a memref, only gives the buffer another name that
// collectUnderlyingMemRefs traces back, adds that name to `aliases` and returns
// true.
inline bool addAliasMadeBy(OpOperand &use, SmallVectorImpl<Value> &aliases) {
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
inline bool mayBeReadUnnamed(Value base) {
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
inline bool readsUnnamedBuffers(Operation *op) {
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

// Ops that read only constant globals (through views) are not turned into
// tasks either, so that their result is neither gathered nor broadcast: every
// rank computes it, as for a pure initializer. That is torch-mlir's transpose
// of a weight. The op must be outside loops, write buffers the function
// allocates, and its body must read none of its outputs and touch no memory.
inline bool isConstantInputLinalgOp(linalg::LinalgOp op) {
  if (op.getNumDpsInputs() == 0 || !op.hasPureBufferSemantics())
    return false;
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return false;
  auto isConstantGlobal = [](Value base) {
    auto get = base.getDefiningOp<memref::GetGlobalOp>();
    if (!get)
      return false;
    auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
        get, get.getNameAttr());
    return global && global.getConstant();
  };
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

// Whether convert-linalg-to-dhir turns the op into tasks; the others run on
// every rank as non-task ops.
inline bool becomesLinalgTasks(linalg::LinalgOp op) {
  return !isPureInitLinalgOp(op) && !isConstantInputLinalgOp(op);
}

// The memrefs `op` takes as operands or that ops nested in it use from outside
// it.
inline SmallVector<Value> memrefsUsedBy(Operation *op) {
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

// The op whose body LinalgBroadcastAnalysis searches for the readers of an
// output: the producer's function, else its parent.
inline Operation *linalgBroadcastScope(Operation *producer) {
  if (auto func = producer->getParentOfType<func::FuncOp>())
    return func;
  return producer->getParentOp();
}

// Whether the rows of an output that a linalg op computes on each node must be
// broadcast after it: an op that runs on every rank (or a task on another
// node) reads more of it than the node computed. Readers are the ops after the
// producer and, in a loop, the ops before it in that loop (next iteration).
// Aliases are traced through views, arith.select and scf.if; a dhir.task reads
// its operands and whatever its body uses; an op with unknown effects reads
// every buffer used in it, and those it may reach without using them
// (mayBeReadUnnamed), as does an op that reads through a pointer.
//
// One walk of the scope, before any of its linalg ops is converted, records
// the readers by the buffers they read and the partitioning dim of every
// linalg op; a query then looks only at the readers of its output's buffers.
class LinalgBroadcastAnalysis {
public:
  explicit LinalgBroadcastAnalysis(Operation *scope) {
    for (Region &region : scope->getRegions())
      for (Block &block : region)
        for (Operation &op : block)
          visit(&op, /*outerLoop=*/-1);
  }

  // chooseParallelDim(op) as of construction.
  int64_t parallelDim(linalg::LinalgOp op) const {
    auto it = producers.find(op.getOperation());
    return it != producers.end() ? it->second.parallelDim
                                 : chooseParallelDim(op);
  }

  bool outputNeedsBroadcast(linalg::LinalgOp producer, Value out) const {
    auto producerIt = producers.find(producer.getOperation());
    if (producerIt == producers.end())
      return true; // Not in the scope, or created since
    const Producer &p = producerIt->second;
    SmallVector<Value> outBases;
    if (!collectUnderlyingMemRefs(out, outBases))
      return true;
    auto touchesOut = [&](const Access &a) {
      return a.unknown || llvm::any_of(a.bases, [&](Value b) {
               return llvm::is_contained(outBases, b);
             });
    };
    auto runsLater = [&](unsigned begin) {
      // The producer itself and the ops that contain it.
      if (begin <= p.position && p.position <= subtreeEnd[begin])
        return false;
      bool after = begin > p.position;
      bool inLoop = p.outerLoop >= 0 &&
                    static_cast<unsigned>(p.outerLoop) < begin &&
                    begin <= subtreeEnd[p.outerLoop];
      return after || inLoop;
    };
    auto needs = [&](unsigned r) {
      const Reader &reader = readers[r];
      if (!runsLater(reader.position))
        return false;
      if (!reader.isLinalg)
        return true; // It was indexed under one of outBases.
      // A partitioned consumer reads what its body captures in full, and its
      // operands by slices, which match the producer's only for the same view
      // sliced on its first dim.
      if (touchesOut(reader.body))
        return true;
      for (const LinalgOperand &opd : reader.operands)
        if (touchesOut(opd.access) &&
            (p.parallelDim < 0 || opd.value != out || opd.sliceDim != 0))
          return true;
      return false;
    };
    for (Value base : outBases)
      if (auto it = readersByBase.find(base); it != readersByBase.end())
        for (unsigned r : it->second)
          if (needs(r))
            return true;
    return llvm::any_of(unknownReaders, needs) ||
           (llvm::any_of(unnamedReads, runsLater) &&
            llvm::any_of(outBases, mayBeReadUnnamed));
  }

private:
  // The buffers a value may point into; `unknown` if it cannot be traced.
  struct Access {
    SmallVector<Value, 2> bases;
    bool unknown = false;
  };
  struct LinalgOperand {
    Value value;
    int64_t sliceDim;
    Access access;
  };
  // An op that reads buffers: a partitioned linalg op, whose operands and body
  // are told apart, or any other reader, which needs the broadcast whenever
  // it reads the output at all.
  struct Reader {
    unsigned position; // Preorder index of the op
    bool isLinalg = false;
    Access body;                         // Linalg: what its body captures
    SmallVector<LinalgOperand> operands; // Linalg: its operands
  };
  struct Producer {
    unsigned position;
    int64_t parallelDim;
    int64_t outerLoop; // Position of its outermost enclosing loop, or -1
  };

  llvm::DenseMap<Operation *, Producer> producers;
  std::vector<Reader> readers;
  llvm::DenseMap<Value, SmallVector<unsigned>> readersByBase;
  SmallVector<unsigned> unknownReaders;
  // Positions of the ops that may read a buffer without using it
  SmallVector<unsigned> unnamedReads;
  std::vector<unsigned> subtreeEnd; // By position: last position in the op
  llvm::DenseMap<Value, Access> accessCache;

  const Access &access(Value v) {
    auto [it, inserted] = accessCache.try_emplace(v);
    if (inserted)
      it->second.unknown = !collectUnderlyingMemRefs(v, it->second.bases);
    return it->second;
  }

  // Indexes reader `r` under the buffers of `a`.
  void index(unsigned r, const Access &a) {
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
  void addReader(unsigned position, ArrayRef<Value> values) {
    unsigned r = readers.size();
    readers.push_back({position});
    for (Value v : values)
      if (isa<BaseMemRefType>(v.getType()))
        index(r, access(v));
  }

  void addLinalgReader(unsigned position, linalg::LinalgOp op, int64_t dp) {
    unsigned r = readers.size();
    Reader reader{position};
    reader.isLinalg = true;
    llvm::SetVector<Value> captured;
    getUsedValuesDefinedAbove(op->getRegion(0), captured);
    for (Value v : captured) {
      if (!isa<BaseMemRefType>(v.getType()))
        continue;
      const Access &a = access(v);
      reader.body.unknown |= a.unknown;
      llvm::append_range(reader.body.bases, a.bases);
    }
    for (OpOperand &opd : op->getOpOperands())
      if (isa<BaseMemRefType>(opd.get().getType()))
        reader.operands.push_back(
            {opd.get(), getOperandSliceDim(op, opd, dp), access(opd.get())});
    index(r, reader.body);
    for (const LinalgOperand &opd : reader.operands)
      index(r, opd.access);
    readers.push_back(std::move(reader));
  }

  void visit(Operation *op, int64_t outerLoop) {
    unsigned position = subtreeEnd.size();
    subtreeEnd.push_back(position);
    bool descend = true;

    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      int64_t dp = chooseParallelDim(linalgOp);
      producers[op] = {position, dp, outerLoop};
      // An unpartitioned op runs on the root, which has every row; pure
      // initializers read nothing.
      if (dp >= 0 && !isPureInitLinalgOp(linalgOp)) {
        addLinalgReader(position, linalgOp, dp);
        WalkResult body = op->getRegion(0).walk([](Operation *nested) {
          return readsUnnamedBuffers(nested) ? WalkResult::interrupt()
                                             : WalkResult::advance();
        });
        if (body.wasInterrupted())
          unnamedReads.push_back(position);
      }
      descend = false;
    } else if (isa<dhir::TaskOp>(op)) {
      // Neither a task's operands nor its body have a memory effect interface.
      // Its nested ops are still visited, for producers inside it.
      addReader(position, memrefsUsedBy(op));
    } else if (!isa<ViewLikeOpInterface>(op) &&
               !op->hasTrait<OpTrait::IsTerminator>()) {
      if (readsUnnamedBuffers(op))
        unnamedReads.push_back(position);
      if (op->getNumRegions() > 0)
        addReader(position, llvm::to_vector(op->getOperands()));
      if (auto effects = getEffectsRecursively(op)) {
        if (op->getNumRegions() == 0)
          for (const MemoryEffects::EffectInstance &inst : *effects) {
            if (!isa<MemoryEffects::Read>(inst.getEffect()))
              continue;
            if (Value val = inst.getValue())
              addReader(position, val);
            else
              addReader(position, llvm::to_vector(op->getOperands()));
          }
      } else {
        // Unknown effects (e.g. a loop that calls a function): any buffer used
        // in it may be read. Its nested ops are still visited, for producers
        // inside it.
        addReader(position, memrefsUsedBy(op));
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

// True if nothing reads `out` after `producer` writes it, so the rows each
// node computes need not be gathered or broadcast: it is a buffer the
// function allocates (or one of several, picked by an arith.select or scf.if),
// and its other users are views, such picks, deallocs, and ops before
// `producer` in its block that write it and read nothing of it (its
// initializers). Anything else (a function argument, a producer in a loop, an
// op that lets the buffer escape, any other user) keeps it.
inline bool linalgOutputIsDead(linalg::LinalgOp producer, Value out) {
  SmallVector<Value> aliases;
  if (!collectOwnAllocations(out, aliases))
    return false;
  Operation *prod = producer.getOperation();
  Block *block = prod->getBlock();
  for (Operation *p = prod->getParentOp(); p; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return false;

  llvm::DenseSet<Value> visited;
  while (!aliases.empty()) {
    Value v = aliases.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (user == prod || isa<memref::DeallocOp>(user))
        continue;
      if (addAliasMadeBy(use, aliases))
        continue;
      Operation *ancestor = block->findAncestorOpInBlock(*user);
      auto effects = dyn_cast<MemoryEffectOpInterface>(user);
      if (!ancestor || !ancestor->isBeforeInBlock(prod) || !effects)
        return false;
      SmallVector<MemoryEffects::EffectInstance> instances;
      effects.getEffects(instances);
      bool writesIt = false;
      for (const auto &inst : instances) {
        if (inst.getValue() && inst.getValue() != v)
          continue;
        if (!isa<MemoryEffects::Write>(inst.getEffect()))
          return false;
        writesIt = true;
      }
      // An op with no effect on the buffer (e.g. one that takes its address)
      // is not an initializer: the buffer may escape through it.
      if (!writesIt)
        return false;
    }
  }
  return true;
}

} // namespace dhir
} // namespace mlir
