#include "analysis/bodyWrites.h"
#include "analysis/accessDependence.h"
#include "analysis/accessProof.h"
#include "analysis/depGraph.h"
#include "analysis/shardRegion.h"

#include "includes/dhirOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir {
namespace dhir {

// A dominating store with exactly the same SSA coordinates initializes the
// loaded cell even for a load in a serial inner reduction.
static bool initializedInTask(TaskOp task, memref::LoadOp load) {
  for (Operation *at = load; at != task; at = at->getParentOp())
    for (Operation *p = at->getPrevNode(); p; p = p->getPrevNode())
      if (auto store = dyn_cast<memref::StoreOp>(p);
          store && store.getMemRef() == load.getMemRef() &&
          llvm::equal(store.getIndices(), load.getIndices()))
        return true;
  return false;
}

void collectTaskReads(TaskOp task, TaskOpInfo &info) {
  llvm::SetVector<Value> reads, entry, covered;
  struct EntryAccess {
    Operation *op;
    Value view, base;
  };
  SmallVector<EntryAccess, 4> loads, stores;
  for (Value value :
       llvm::concat<Value>(info.reads, info.capturedReads, info.reduceTargets))
    if (isa<BaseMemRefType>(value.getType()))
      reads.insert(value);
  task.getBody().walk([&](Operation *op) {
    auto memory = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memory) {
      info.touchesUnknownMemory |=
          !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
      return;
    }
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (Operation *domain = fullStoreDomain(store);
          domain && domain->getParentOp() == task)
        covered.insert(resolveTaskOperand(task, store.getMemRef()));
    } else if (auto copy = dyn_cast<memref::CopyOp>(op);
               copy && copy->getParentOp() == task)
      covered.insert(resolveTaskOperand(task, copy.getTarget()));

    SmallVector<MemoryEffects::EffectInstance> effects;
    memory.getEffects(effects);
    for (const auto &effect : effects) {
      bool isRead = isa<MemoryEffects::Read>(effect.getEffect());
      if (!isRead && !isa<MemoryEffects::Write>(effect.getEffect()))
        continue;
      Value value = effect.getValue();
      if (!value || !isa<BaseMemRefType>(value.getType())) {
        info.touchesUnknownMemory |= isRead;
        continue;
      }
      value = resolveTaskOperand(task, value);
      SmallVector<Value> bases;
      bool traced = collectUnderlyingMemRefs(value, bases, nullptr, nullptr,
                                             ViewTraversal::Contained);
      // Use the actual effects, even when the optional shard footprint
      // analysis cannot summarize a local view. Joins can name many bases.
      for (Value base : bases)
        if (isa<BlockArgument>(base) || info.isGPU())
          (isRead ? loads : stores).push_back({op, value, base});
      if (!isRead)
        continue;
      if (!traced || bases.empty())
        info.touchesUnknownMemory = true;
      else if (llvm::all_of(bases, [&](Value base) {
                 return isFreshAllocation(base) &&
                        task->isAncestor(base.getDefiningOp());
               }))
        continue;
      else
        reads.insert(value);
      auto load = dyn_cast<memref::LoadOp>(op);
      if (!load || !initializedInTask(task, load))
        entry.insert(value);
    }
  });
  for (const auto &store : stores)
    for (const auto &load : loads) {
      bool sameBase = store.base == load.base;
      if (sameBase ? (!info.isGPU() || store.view == load.view)
                   : (!isa<BlockArgument>(store.base) ||
                      !isa<BlockArgument>(load.base)))
        continue;
      // A common serial loop can carry a dependence even if the write is
      // last in the body or in the opposite branch from the read.
      bool reaches = false;
      for (auto *at = store.op; at != task; at = at->getParentOp()) {
        if (auto *other = at->getBlock()->findAncestorOpInBlock(*load.op);
            other && other != at && at->isBeforeInBlock(other)) {
          reaches = true;
          break;
        }
        if (!at->isProperAncestor(load.op) ||
            !isa<scf::ForOp, scf::WhileOp, affine::AffineForOp>(at))
          continue;
        if (auto loop = dyn_cast<scf::ForOp>(at)) {
          auto lb = getConstantIntValue(loop.getLowerBound());
          auto ub = getConstantIntValue(loop.getUpperBound());
          auto step = getConstantIntValue(loop.getStep());
          if (lb && ub && step && *step > 0 && !loop.getUnsignedCmp() &&
              (*ub <= *lb || uint64_t(*ub) - uint64_t(*lb) <= uint64_t(*step)))
            continue;
        }
        reaches = true;
        break;
      }
      if (!reaches)
        continue;
      if (!sameBase) {
        info.entryDependences.push_back({store.view, load.view, store.op,
                                         load.op});
        continue;
      }
      // Internal views of a single binding share its device allocation.
      // Two external views are staged independently, even on node zero.
      SmallVector<Value> written, read;
      collectUnderlyingMemRefs(store.view, written, &task.getBody());
      collectUnderlyingMemRefs(load.view, read, &task.getBody());
      for (Value a : written)
        for (Value b : read)
          if (a != b && !disjointStaticSubviews(a, b) &&
              !disjointStaticSubviews(store.view, load.view))
            info.conflictingDeviceRead = load.op;
    }
  info.memoryReads.assign(reads.begin(), reads.end());
  info.entryReads.assign(entry.begin(), entry.end());
  for (Value output : info.writes)
    if (covered.contains(output))
      info.fullyWritten.push_back(output);
}

bool needsInitialContents(const TaskOpInfo &info, Value binding) {
  if (info.touchesUnknownMemory ||
      !llvm::is_contained(info.fullyWritten, binding))
    return true;
  auto &body = cast<TaskOp>(info.op).getBody();
  for (Value view : info.entryReads) {
    SmallVector<Value> bindings;
    if (!collectUnderlyingMemRefs(view, bindings, &body) ||
        llvm::is_contained(bindings, binding))
      return true;
  }
  return false;
}

bool isFreshAllocation(Value base) {
  return base && isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
                     base.getDefiningOp());
}

static AllocationEscape classifyEscape(Value base, Operation *bound) {
  AllocationEscape result = AllocationEscape::Private;
  llvm::SmallSetVector<Value, 8> aliases;
  aliases.insert(base);
  for (size_t i = 0; i < aliases.size(); ++i) {
    Value value = aliases[i];
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (!bound->isProperAncestor(user))
        return AllocationEscape::Unknown;
      if (isa<func::ReturnOp>(user) && user->getParentOp() == bound) {
        result = AllocationEscape::Returned;
        continue;
      }
      // Escape follows storage, independent of whether a view preserves
      // element coordinates or stays inside the source's logical extent.
      if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
        aliases.insert(meta.getBaseBuffer());
        continue;
      }
      if (isa<memref::TransposeOp>(user)) {
        aliases.insert(user->getResult(0));
        continue;
      }
      if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
        if (view.getViewSource() != value ||
            !(isContainedView(user) ||
              isa<memref::ReinterpretCastOp, memref::ViewOp, memref::ReshapeOp>(
                  user)))
          return AllocationEscape::Unknown;
        aliases.insert(user->getResult(0));
        continue;
      }
      if (auto select = dyn_cast<arith::SelectOp>(user)) {
        aliases.insert(select.getResult());
        continue;
      }
      if (auto branch = dyn_cast<scf::IfOp>(user->getParentOp());
          branch && isa<scf::YieldOp>(user) && branch.getOperation() != bound) {
        aliases.insert(branch.getResult(use.getOperandNumber()));
        continue;
      }
      if (auto task = dyn_cast<TaskOp>(user)) {
        // The block arguments correspond to inputs and outputs only.
        // Captures are already direct SSA uses. Metadata has no body arg.
        auto args = task.getBody().front().getArguments();
        if (use.getOperandNumber() < args.size())
          aliases.insert(args[use.getOperandNumber()]);
        continue;
      }
      // A read or write effect alone does not exclude capturing an address.
      // In particular, storing the descriptor as a value escapes it.
      if (auto access = getAccessOperands(user);
          access && access->buffer == value)
        continue;
      if (isa<linalg::LinalgOp, memref::DimOp, memref::RankOp, memref::CopyOp,
              memref::DeallocOp, AllDisjointOp, DisjointOp, ObserveOp>(user))
        continue;
      return AllocationEscape::Unknown;
    }
  }
  return result;
}

AllocationEscape classifyAllocationEscape(Value base, Operation *bound) {
  if (!bound || !isFreshAllocation(base) ||
      !bound->isProperAncestor(base.getDefiningOp()))
    return AllocationEscape::Unknown;
  return classifyEscape(base, bound);
}

// A private symbol alone is insufficient. An entry descriptor could have
// been obtained through a different getter, even for a constant table.
// Index the symbol uses once, before lowering introduces address extraction.
DenseSet<Value> unescapedGlobalBindings(Operation *scope) {
  DenseMap<StringAttr, SmallVector<Value, 1>> getters;
  for (auto global : scope->getRegion(0).getOps<memref::GlobalOp>())
    if (global.isPrivate() && !global.isExternal())
      getters.try_emplace(global.getSymNameAttr());
  if (getters.empty())
    return {};
  auto uses = SymbolTable::getSymbolUses(&scope->getRegion(0));
  if (!uses)
    return {};
  for (const auto &use : *uses) {
    auto it = getters.find(use.getSymbolRef().getRootReference());
    if (it == getters.end())
      continue;
    auto get = dyn_cast<memref::GetGlobalOp>(use.getUser());
    if (!get || get.getNameAttr() != use.getSymbolRef() ||
        classifyEscape(get, scope) != AllocationEscape::Private) {
      getters.erase(it);
      continue;
    }
    it->second.push_back(get);
  }
  DenseSet<Value> bindings;
  for (auto &entry : getters)
    bindings.insert(entry.second.begin(), entry.second.end());
  return bindings;
}

bool isPrivateAllocation(Value base, Operation *bound) {
  return classifyAllocationEscape(base, bound) == AllocationEscape::Private;
}

// The value that stands for the buffer of `get`'s global, so that two
// memref.get_global ops of one global give the same buffer: the first
// get_global of that global in the enclosing function or schedule. Nothing
// writes a constant global, so no dependence comes from one and `get` stands
// for itself: only mutable globals, which are rare, pay for the search.
static mlir::Value getGlobalBase(mlir::memref::GetGlobalOp get) {
  auto global =
      mlir::SymbolTable::lookupNearestSymbolFrom<mlir::memref::GlobalOp>(
          get, get.getNameAttr());
  mlir::Operation *scope =
      get->getParentWithTrait<mlir::OpTrait::IsIsolatedFromAbove>();
  if (!scope || (global && global.getConstant()))
    return get;
  mlir::Value first = get;
  scope->walk<mlir::WalkOrder::PreOrder>([&](mlir::memref::GetGlobalOp other) {
    if (other.getNameAttr() != get.getNameAttr())
      return mlir::WalkResult::advance();
    first = other;
    return mlir::WalkResult::interrupt();
  });
  return first;
}

bool collectUnderlyingMemRefs(mlir::Value val,
                              llvm::SmallVectorImpl<mlir::Value> &bases,
                              mlir::Region *within, mlir::Value *untraced,
                              ViewTraversal views) {
  bool traced = true;
  auto fail = [&](mlir::Value v) {
    if (untraced && traced)
      *untraced = v;
    traced = false;
  };
  llvm::SmallVector<mlir::Value> worklist{val};
  llvm::DenseSet<mlir::Value> visited;
  while (!worklist.empty()) {
    mlir::Value v = worklist.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    if (within && !within->isAncestor(v.getParentRegion())) {
      bases.push_back(v);
      continue;
    }
    mlir::Operation *defOp = v.getDefiningOp();
    if (!defOp) {
      // A schedule or function argument; region arguments (loop iter_args)
      // and those of a function's later blocks may carry any buffer. A
      // dhir.task body's argument stands for the task's input or output of its
      // index.
      mlir::Operation *owner = v.getParentRegion()->getParentOp();
      auto task = mlir::dyn_cast<mlir::dhir::TaskOp>(owner);
      auto arg = mlir::cast<mlir::BlockArgument>(v);
      unsigned index = arg.getArgNumber();
      if (mlir::isa<mlir::dhir::ScheduleOp, mlir::func::FuncOp>(owner) &&
          arg.getOwner()->isEntryBlock())
        bases.push_back(v);
      else if (task &&
               index < task.getInputs().size() + task.getOutputs().size())
        worklist.push_back(task->getOperand(index));
      else
        fail(v);
      continue;
    }
    if (auto view = mlir::dyn_cast<mlir::ViewLikeOpInterface>(defOp)) {
      if (views == ViewTraversal::Contained && !isContainedView(defOp))
        fail(v);
      else
        worklist.push_back(view.getViewSource());
      continue;
    }
    if (auto meta =
            mlir::dyn_cast<mlir::memref::ExtractStridedMetadataOp>(defOp)) {
      if (views == ViewTraversal::Contained)
        fail(v);
      else
        worklist.push_back(meta.getSource());
      continue;
    }
    if (auto select = mlir::dyn_cast<mlir::arith::SelectOp>(defOp)) {
      worklist.push_back(select.getTrueValue());
      worklist.push_back(select.getFalseValue());
      continue;
    }
    if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(defOp)) {
      unsigned idx = mlir::cast<mlir::OpResult>(v).getResultNumber();
      if (ifOp.getElseRegion().empty()) {
        fail(v);
        continue;
      }
      worklist.push_back(ifOp.thenYield().getOperand(idx));
      worklist.push_back(ifOp.elseYield().getOperand(idx));
      continue;
    }
    if (auto get = mlir::dyn_cast<mlir::memref::GetGlobalOp>(defOp)) {
      mlir::Value base = within ? v : getGlobalBase(get);
      if (!llvm::is_contained(bases, base))
        bases.push_back(base);
      continue;
    }
    // A fresh buffer (alloc, alloca) is its own base.
    auto effects = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(defOp);
    if (effects && effects.getEffectOnValue<mlir::MemoryEffects::Allocate>(v)) {
      bases.push_back(v);
      continue;
    }
    fail(v);
  }
  return traced;
}

llvm::SetVector<mlir::Value> collectBodyWrites(mlir::Region &body,
                                               bool *writesUnknown) {
  llvm::SetVector<mlir::Value> captured, writes;
  mlir::getUsedValuesDefinedAbove(body, captured);
  captured.remove_if([](mlir::Value v) {
    return !mlir::isa<mlir::BaseMemRefType>(v.getType());
  });
  // A dhir.task's body may use its inputs and outputs through its arguments.
  if (auto task = mlir::dyn_cast<mlir::dhir::TaskOp>(body.getParentOp()))
    for (mlir::BlockArgument arg : body.front().getArguments())
      if (!arg.use_empty() && mlir::isa<mlir::BaseMemRefType>(arg.getType()))
        captured.insert(task->getOperand(arg.getArgNumber()));
  bool anyUnknown = false;
  auto untraceable = [&]() {
    anyUnknown = true;
    writes.insert(captured.begin(), captured.end());
  };

  body.walk([&](mlir::Operation *op) {
    llvm::SmallVector<mlir::Value> written;
    bool writesUnknown = false;
    if (auto effects = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(op)) {
      llvm::SmallVector<mlir::MemoryEffects::EffectInstance> instances;
      effects.getEffects(instances);
      for (const mlir::MemoryEffects::EffectInstance &effect : instances) {
        if (!mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect()))
          continue;
        mlir::Value value = effect.getValue();
        if (value && mlir::isa<mlir::BaseMemRefType>(value.getType()))
          written.push_back(value);
        else if (value || !mlir::isa<mlir::cf::AssertOp, mlir::vector::PrintOp,
                                     mlir::gpu::PrintfOp>(op))
          writesUnknown = true;
      }
    } else if (!op->hasTrait<mlir::OpTrait::HasRecursiveMemoryEffects>()) {
      for (mlir::Value operand : op->getOperands()) {
        if (mlir::isa<mlir::BaseMemRefType>(operand.getType()))
          written.push_back(operand);
        else if (mlir::isa<mlir::LLVM::LLVMPointerType>(operand.getType()))
          writesUnknown = true;
      }
    }
    if (writesUnknown) {
      untraceable();
      return;
    }
    for (mlir::Value value : written) {
      llvm::SmallVector<mlir::Value> bases;
      if (!collectUnderlyingMemRefs(value, bases, &body)) {
        untraceable();
        continue;
      }
      // The other bases are buffers of the body itself.
      for (mlir::Value base : bases)
        if (captured.contains(base))
          writes.insert(base);
    }
  });
  if (writesUnknown)
    *writesUnknown = anyUnknown;
  return writes;
}

} // namespace dhir
} // namespace mlir
