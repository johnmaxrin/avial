#ifndef DHIR_RESIDENT_STENCIL_PLAN_H
#define DHIR_RESIDENT_STENCIL_PLAN_H

#include "ownership.h"
#include "scheduleAlias.h"
#include "bufferValidity.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {

struct InputHaloDemand {
  SlabRegion owned;
  int64_t left = 0, right = 0;
};

// Frozen multi-field resident stencil plan built before MPI lowering mutates
// task bodies.
class ResidentStencilPlan {
  Operation *scope;
  const DependencyGraph &graph;
  bool print;
  ArrayAttr devices;
  DenseMap<Operation *, SmallVector<InputHaloDemand>> inputs;
  llvm::SmallPtrSet<Operation *, 8> loops;
  llvm::SmallPtrSet<Operation *, 8> singleFieldLoops;

  static Value baseOf(Value value) { return uniqueBufferBase(value); }
  static OpFoldResult constant(MLIRContext *ctx, int64_t value) {
    return IntegerAttr::get(IndexType::get(ctx), value);
  }
  static std::optional<std::pair<OpFoldResult, OpFoldResult>>
  range(TaskOp task) {
    auto dynamic = task.getRangeOperands();
    if (dynamic.size() == 2)
      return std::make_pair(OpFoldResult(dynamic[0]), OpFoldResult(dynamic[1]));
    auto bounds = task.getOutRanges();
    if (dynamic.empty() && bounds.size() == 2)
      return std::make_pair(constant(task.getContext(), bounds[0]),
                            constant(task.getContext(), bounds[1]));
    return std::nullopt;
  }
  static bool matchesRange(const SlabRegion &slab, TaskOp task) {
    auto bounds = range(task);
    if (bounds && task.getRangeOperands().empty()) {
      auto cuts = task.getOutRanges();
      return getConstantIntValue(slab.offset) == cuts[0] &&
             getConstantIntValue(slab.extent) == cuts[1] - cuts[0];
    }
    if (!bounds ||
        !equalIndexExpressions(slab.offset, bounds->first).isProven())
      return false;
    auto ctx = task.getContext();
    auto map = AffineMap::get(
        2, 0, getAffineDimExpr(1, ctx) - getAffineDimExpr(0, ctx));
    SmallVector<ValueBoundsConstraintSet::Variable> args{
        ValueBoundsConstraintSet::Variable(bounds->first),
        ValueBoundsConstraintSet::Variable(bounds->second)};
    auto eq = ValueBoundsConstraintSet::areEqual(
        ValueBoundsConstraintSet::Variable(slab.extent),
        ValueBoundsConstraintSet::Variable(map, args));
    return succeeded(eq) && *eq;
  }

  // Proves an unconditional full-buffer fill covering [0, dimSize(d)) on all
  // dims.
  static bool isFullFieldFillLoop(scf::ForOp root, Value field,
                                  AliasAnalysis &aliases,
                                  ArrayRef<Value> fields) {
    auto type = dyn_cast<MemRefType>(field.getType());
    if (!type || type.getRank() < 1)
      return false;
    SmallVector<scf::ForOp> nest;
    SmallVector<Value> ivs;
    scf::ForOp cur = root;
    while (cur) {
      if (!cur.getInitArgs().empty() || cur.getUnsignedCmp() ||
          getConstantIntValue(cur.getLowerBound()) !=
              std::optional<int64_t>(0) ||
          getConstantIntValue(cur.getStep()) != std::optional<int64_t>(1))
        return false;
      int64_t d = nest.size();
      if (d >= type.getRank())
        return false;
      auto eq = ValueBoundsConstraintSet::areEqual(
          ValueBoundsConstraintSet::Variable(cur.getUpperBound()),
          ValueBoundsConstraintSet::Variable(field, d));
      if (failed(eq) || !*eq)
        return false;
      nest.push_back(cur);
      ivs.push_back(cur.getInductionVar());
      scf::ForOp next;
      bool bad = false;
      for (Operation &op : cur.getBody()->without_terminator()) {
        if (auto inner = dyn_cast<scf::ForOp>(op)) {
          if (next) {
            bad = true;
            break;
          }
          next = inner;
        } else if (d + 1 < type.getRank() &&
                   (op.getNumRegions() || !isMemoryEffectFree(&op))) {
          bad = true;
          break;
        }
      }
      if (bad)
        return false;
      cur = next;
    }
    if (int64_t(nest.size()) != type.getRank())
      return false;
    bool sawStore = false, ok = true;
    for (Operation &op : nest.back().getBody()->without_terminator()) {
      if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (st.getMemRef() != field || st.getIndices().size() != ivs.size()) {
          ok = false;
          break;
        }
        for (auto [idx, iv] : llvm::zip(st.getIndices(), ivs))
          if (idx != iv)
            ok = false;
        sawStore = true;
      } else if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        for (Value f : fields)
          if (!disjointStorage(aliases, f, baseOf(ld.getMemRef())).isProven())
            ok = false;
      } else if (op.getNumRegions() || !isMemoryEffectFree(&op)) {
        ok = false;
      }
    }
    return ok && sawStore;
  }

  bool singleFieldPlan(scf::ForOp loop) const {
    if (!devices || devices.empty() || !loop.getInitArgs().empty() ||
        !isResidentStencilLoop(loop))
      return false;
    // The legacy ping-pong path is for replicated entry fields only.
    // Private fields need the initialization dataflow in analyze().
    DenseMap<Attribute, TaskOp> owners;
    DenseMap<int64_t, unsigned> counts;
    DenseSet<Value> fields;
    for (const auto &info : graph.tasks) {
      if (!loop->isAncestor(info.op))
        continue;
      auto task = cast<TaskOp>(info.op);
      if (task->getParentOp() != loop || info.actualBuffer.size() != 1 ||
          task->hasAttr("partialReduce") || !info.capturedReads.empty() ||
          !llvm::is_contained(devices, task.getTarget()))
        return false;
      Value field = info.actualBuffer.front();
      auto arg = dyn_cast<BlockArgument>(field);
      auto dims = task->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
      if (!arg || arg.getOwner() != &scope->getRegion(0).front() || !dims ||
          dims.size() != 1 || !range(task) ||
          !cast<MemRefType>(field.getType()).getLayout().isIdentity() ||
          info.refresh.contains(field) || hasUndistributedReaderIn(loop, field))
        return false;
      fields.insert(field);
      for (Value bound : task.getRangeOperands())
        if (!isInvariantAcrossLoop(bound, loop))
          return false;
      // Neighbor exchanges follow logical node order. Reject reordered
      // owners and static gaps, even when both sweeps use the same cuts.
      unsigned node = counts[info.repId]++;
      if (node >= devices.size() || devices[node] != task.getTarget())
        return false;
      if (node) {
        auto previous = range(owners.lookup(devices[node - 1]));
        if (!previous ||
            !equalIndexExpressions(previous->second, range(task)->first)
                 .isProven())
          return false;
      }
      auto [known, inserted] = owners.try_emplace(task.getTarget(), task);
      if (!inserted) {
        auto first = range(known->second), current = range(task);
        if (!first || !current ||
            task->getAttr("outputPartitionDims") !=
                known->second->getAttr("outputPartitionDims") ||
            !equalIndexExpressions(first->first, current->first).isProven() ||
            !equalIndexExpressions(first->second, current->second).isProven())
          return false;
      }
    }
    if (fields.size() != 2 || counts.size() != 2 ||
        llvm::any_of(
            counts, [&](auto count) { return count.second != devices.size(); }))
      return false;
    for (const auto &info : graph.tasks) {
      if (!loop->isAncestor(info.op))
        continue;
      auto task = cast<TaskOp>(info.op);
      Value output = info.actualBuffer.front();
      for (Value field : fields)
        if (output != field && !graph.provesDisjoint(info.op, output, field))
          return false;
      for (auto input : info.reads) {
        if (!isa<MemRefType>(input.getType()))
          continue;
        if (baseOf(input) == output ||
            !graph.provesDisjoint(info.op, output, input))
          return false;
        if (!fields.contains(baseOf(input)))
          continue;
        if (task->hasAttr("stencil")) {
          if (input != baseOf(input) ||
              input != stencilCarriedInput(task, loop))
            return false;
        } else {
          auto dims =
              task->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
          auto slab = getSlabRegion(input, dims[0]);
          if (!slab || !matchesRange(*slab, task))
            return false;
        }
      }
    }
    // Only tasks may modify or release carried storage during residency.
    for (Operation &op : loop.getBody()->without_terminator())
      if (!isa<TaskOp>(op) && !isMemoryEffectFree(&op))
        return false;
    return true;
  }

  bool analyze(scf::ForOp loop) {
    if (!loop.getInitArgs().empty() || loop.getUnsignedCmp() ||
        getConstantIntValue(loop.getStep()) != std::optional<int64_t>(1) ||
        !devices || devices.empty())
      return false;
    SmallVector<const TaskOpInfo *> tasks;
    llvm::SetVector<Value> fields;
    for (const auto &task : graph.tasks) {
      if (!loop->isAncestor(task.op))
        continue;
      if (task.op->getParentOp() != loop || !task.shardGroup || task.isGPU() ||
          task.op->hasAttr("partialReduce"))
        return false;
      tasks.push_back(&task);
      for (Value actual : task.actualBuffer)
        fields.insert(baseOf(actual));
    }
    if (tasks.empty() || fields.empty() || fields.size() > 64)
      return false;
    AliasAnalysis aliases(scope);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
    for (Value a : fields) {
      if (!a)
        return false;
      auto type = dyn_cast<MemRefType>(a.getType());
      if (!type || !type.getLayout().isIdentity() || type.getRank() < 1 ||
          !isInvariantAcrossLoop(a, loop))
        return false;
      for (Value b : fields)
        if (a != b && !disjointStorage(aliases, a, b).isProven())
          return false;
    }
    DenseMap<Value, unsigned> ids;
    for (auto [id, field] : llvm::enumerate(fields))
      ids[field] = id;
    DenseMap<Value, SmallVector<std::optional<SlabRegion>>> owners;
    for (Value field : fields)
      owners[field].resize(devices.size());
    DenseMap<Operation *, unsigned> placements;
    DenseMap<int64_t, SmallVector<const TaskOpInfo *>> groups;
    for (const auto *info : tasks) {
      auto task = cast<TaskOp>(info->op);
      for (Value bound : task.getRangeOperands())
        if (!isInvariantAcrossLoop(bound, loop))
          return false;
      auto device = llvm::find(devices, task.getTarget());
      if (device == devices.end())
        return false;
      unsigned node = device - devices.begin();
      placements[task] = node;
      groups[*info->shardGroup].push_back(info);
      auto dims = task->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
      if (!dims || dims.size() != info->writes.size() ||
          info->writes.size() != info->actualBuffer.size())
        return false;
      for (auto [index, write] : llvm::enumerate(info->writes)) {
        auto slab = getSlabRegion(write, dims[index]);
        if (!slab || slab->axis < 0 ||
            slab->axis >= cast<MemRefType>(slab->base.getType()).getRank() ||
            slab->base != info->actualBuffer[index] || !ids.count(slab->base) ||
            !matchesRange(*slab, task))
          return false;
        auto &known = owners[slab->base][node];
        if (known &&
            !shardRegionContains(known->view, slab->view, true).isProven())
          return false;
        known = *slab;
      }
    }
    for (const auto &group : groups) {
      if (group.second.size() != devices.size())
        return false;
      llvm::SmallSet<unsigned, 8> nodes;
      SmallVector<const TaskOpInfo *> ranked(devices.size());
      llvm::SetVector<Value> expected;
      for (Value out : group.second.front()->actualBuffer)
        expected.insert(out);
      for (const auto *task : group.second) {
        if (!nodes.insert(placements[task->op]).second ||
            task->actualBuffer.size() != expected.size())
          return false;
        ranked[placements[task->op]] = task;
        for (Value out : task->actualBuffer)
          if (!expected.contains(out))
            return false;
      }
      for (unsigned node = 1; node < ranked.size(); ++node) {
        auto left = range(cast<TaskOp>(ranked[node - 1]->op));
        auto right = range(cast<TaskOp>(ranked[node]->op));
        if (!left || !right ||
            !equalIndexExpressions(left->second, right->first).isProven())
          return false;
      }
    }
    for (Value field : fields)
      for (const auto &owner : owners[field])
        if (!owner)
          return false;

    DenseMap<Operation *, SmallVector<InputHaloDemand>> demands;
    DenseMap<Operation *, SmallVector<unsigned>> reads;
    ValidityEvents events;
    bool multiple = false;
    for (const auto *info : tasks) {
      auto task = cast<TaskOp>(info->op);
      unsigned node = placements[task];
      scf::ParallelOp band;
      for (Operation &op : task.getBody().front())
        if (auto candidate = dyn_cast<scf::ParallelOp>(op)) {
          if (band)
            return false;
          band = candidate;
        }
      if (!band || band.getNumLoops() != 1 || band.getNumResults() ||
          getConstantIntValue(band.getLowerBound()[0]) !=
              std::optional<int64_t>(0) ||
          getConstantIntValue(band.getStep()[0]) != std::optional<int64_t>(1))
        return false;
      auto bounds = range(task);
      if (!bounds)
        return false;
      SmallVector<InputHaloDemand> taskDemands;
      bool legal = true;
      task.walk([&](Operation *op) {
        if (op == task || isa<dhir::YieldOp>(op))
          return;
        Value mem;
        bool write = false;
        if (auto ld = dyn_cast<memref::LoadOp>(op))
          mem = ld.getMemRef();
        else if (auto st = dyn_cast<memref::StoreOp>(op)) {
          mem = st.getMemRef();
          write = true;
        } else {
          if (isa<CallOpInterface>(op) ||
              (op->getNumRegions()
                   ? !isa<scf::ParallelOp, scf::ForOp, scf::IfOp>(op)
                   : !isMemoryEffectFree(op)))
            legal = false;
          return;
        }
        if (!band->isAncestor(op)) {
          legal = false;
          return;
        }
        if (!write && !llvm::is_contained(info->reads, mem) &&
            !llvm::is_contained(info->writes, mem)) {
          legal = false;
          return;
        }
        Value base = baseOf(mem);
        if (!ids.count(base)) {
          if (write) {
            legal = false;
            return;
          }
          for (Value field : fields)
            if (!disjointStorage(aliases, field, base).isProven())
              legal = false;
          return; // Invariant disjoint input.
        }
        const auto &owned = *owners[base][node];
        if (!equalIndexExpressions(band.getUpperBound()[0], owned.extent)
                 .isProven() ||
            !equalIndexExpressions(bounds->first, owned.offset).isProven()) {
          legal = false;
          return;
        }
        bool sliced = mem != base;
        if (sliced && !shardRegionContains(owned.view, mem, true).isProven()) {
          legal = false;
          return;
        }
        auto delta = accessDisplacement(
            op, owned.axis, band.getInductionVars()[0],
            sliced ? constant(task.getContext(), 0) : bounds->first);
        if (failed(delta) || *delta == INT64_MIN) {
          legal = false;
          return;
        }
        if (write) {
          if (!sliced || *delta != 0 || !llvm::is_contained(info->writes, mem))
            legal = false;
          events[task].write.push_back(ids[base]);
          return;
        }
        if (!llvm::is_contained(reads[task], ids[base]))
          reads[task].push_back(ids[base]);
        if (sliced) {
          if (*delta)
            legal = false;
          return;
        }
        if (!task->hasAttr("stencil") ||
            llvm::is_contained(info->actualBuffer, base)) {
          legal = false;
          return;
        }
        auto found = llvm::find_if(taskDemands, [&](const InputHaloDemand &d) {
          return d.owned.base == base;
        });
        if (found == taskDemands.end()) {
          taskDemands.push_back({owned});
          found = std::prev(taskDemands.end());
        }
        found->left = std::max(found->left, -*delta);
        found->right = std::max(found->right, *delta);
      });
      if (!legal)
        return false;
      if (task->hasAttr("stencil")) {
        if (taskDemands.empty())
          return false;
        multiple |= taskDemands.size() > 1;
        demands[task] = std::move(taskDemands);
      }
    }
    if (!multiple)
      return false; // Preserve existing single-field path.

    // Only full replicated copies outside the loop establish initial validity.
    auto invalidate = [&](Operation *op, Value value = {}) {
      for (Value field : fields)
        if (!value ||
            !disjointStorage(aliases, field, baseOf(value)).isProven())
          events[op].invalidate.push_back(ids[field]);
    };
    bool serialObservation = false;
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op == scope)
        return WalkResult::advance();
      if (placements.count(op))
        return WalkResult::skip();
      if (auto copy = dyn_cast<memref::CopyOp>(op)) {
        if (!loop->isAncestor(op) && ids.count(copy.getTarget())) {
          bool independent = llvm::all_of(fields, [&](Value f) {
            return disjointStorage(aliases, f, baseOf(copy.getSource()))
                .isProven();
          });
          if (independent)
            events[op].initialize.push_back(ids[copy.getTarget()]);
          else
            invalidate(op, copy.getTarget());
        } else
          invalidate(op, copy.getTarget());
        if (loop->isAncestor(op))
          serialObservation = true;
        return WalkResult::skip();
      }
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (!loop->isAncestor(op) && forOp != loop) {
          for (Value field : fields) {
            if (isFullFieldFillLoop(forOp, field, aliases,
                                    fields.getArrayRef())) {
              events[forOp].initialize.push_back(ids[field]);
              return WalkResult::skip();
            }
          }
        }
        return WalkResult::advance();
      }
      if (isa<scf::IfOp>(op))
        return WalkResult::advance();
      if (isa<TaskOp, CallOpInterface>(op)) {
        invalidate(op);
        return WalkResult::skip();
      }
      if (auto memory = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memory.getEffects(effects);
        for (const auto &effect : effects) {
          if (isa<MemoryEffects::Allocate>(effect.getEffect()))
            continue;
          Value value = effect.getValue();
          if (!value || !isa<MemRefType>(value.getType())) {
            invalidate(op);
            continue;
          }
          if (isa<MemoryEffects::Read>(effect.getEffect())) {
            if (loop->isAncestor(op))
              for (Value field : fields)
                if (!disjointStorage(aliases, field, baseOf(value)).isProven())
                  serialObservation = true;
          } else
            invalidate(op, value);
        }
      } else if (!isMemoryEffectFree(op) && !isa<dhir::YieldOp>(op)) {
        invalidate(op);
        return WalkResult::skip();
      }
      return WalkResult::advance();
    });
    if (serialObservation)
      return false;
    // Entry memref args start replicated; fresh local allocs start
    // uninitialized.
    SmallVector<unsigned> entryValid;
    for (Value field : fields)
      if (auto arg = dyn_cast<BlockArgument>(field);
          arg && arg.getOwner() == &scope->getRegion(0).front())
        entryValid.push_back(ids[field]);
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<BufferValidityAnalysis>(events, entryValid);
    if (failed(solver.initializeAndRun(scope)))
      return false;
    for (const auto *task : tasks) {
      auto *before = solver.lookupState<BufferValidityState>(
          solver.getProgramPointBefore(task->op));
      if (!before || !before->ready)
        return false;
      for (Value output : task->actualBuffer)
        if (!before->valid.contains(ids[output]))
          return false;
      for (unsigned id : reads[task->op])
        if (!before->valid.contains(id))
          return false;
      for (auto &demand : demands[task->op])
        if (!before->dirty.contains(ids[demand.owned.base]))
          demand.left = demand.right = 0;
    }
    auto *exit = solver.lookupState<BufferValidityState>(
        solver.getProgramPointAfter(loop));
    if (!exit || !exit->ready)
      return false;
    for (Value field : fields)
      if (!exit->valid.contains(ids[field]))
        return false;
    for (auto &entry : demands)
      inputs[entry.first] = std::move(entry.second);
    loops.insert(loop);
    if (print) {
      llvm::errs() << "[residency] checked multi-field loop: " << fields.size()
                   << " owned buffers, " << tasks.size() << " tasks\n";
      for (const auto *task : tasks)
        for (const auto &demand : lookup(task->op))
          llvm::errs() << "[halo-demand] repId=" << task->repId
                       << " node=" << placements[task->op]
                       << " field=" << ids[demand.owned.base]
                       << " left=" << demand.left << " right=" << demand.right
                       << "\n";
    }
    return true;
  }

public:
  ResidentStencilPlan(Operation *scope, const DependencyGraph &graph,
                      bool print)
      : scope(scope), graph(graph), print(print) {
    if (auto module = scope->getParentOfType<ModuleOp>())
      devices = module->getAttrOfType<ArrayAttr>("dhir.target_devices");
  }
  void build() {
    scope->walk([&](scf::ForOp loop) {
      if (!analyze(loop) && singleFieldPlan(loop)) {
        singleFieldLoops.insert(loop);
        if (print)
          llvm::errs() << "[residency] checked single-field loop\n";
      }
    });
  }
  bool singleField(Operation *loop) const {
    return singleFieldLoops.contains(loop);
  }
  bool contains(Operation *loop) const { return loops.contains(loop); }
  ArrayRef<InputHaloDemand> lookup(Operation *task) const {
    auto it = inputs.find(task);
    return it == inputs.end() ? ArrayRef<InputHaloDemand>() : it->second;
  }
};

} // namespace mlir::dhir
#endif
