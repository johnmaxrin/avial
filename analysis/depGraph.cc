#include "analysis/depGraph.h"

#include "analysis/bodyWrites.h"
#include "includes/clusterConfig.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include <map>
#include <optional>
#include <string>

namespace mlir {
namespace dhir {

static bool isDefinedInside(mlir::Operation *op, mlir::Value val) {
  mlir::Operation *owner = val.getDefiningOp()
                               ? val.getDefiningOp()
                               : val.getParentRegion()->getParentOp();
  return owner && op->isAncestor(owner);
}

// The buffers outside `op` that an access to `val`, a memref defined inside
// `op`, may touch, appended to `out`; false if they are unknown. Buffers `op`
// allocates are its own, and constant globals are never written, so neither is
// listed; another global has no value outside `op` to name it by. A value
// traced back to a block argument of a region inside `op` (a loop's iter_arg)
// may point into any buffer `op` uses from outside, as `usedOutside` lists
// them: an iter_arg starts as, and is yielded, a value `op` has. Any other
// value that cannot be traced (a memref made from a pointer or an integer, a
// loop's result) may point anywhere.
static bool collectOuterBuffers(mlir::Operation *op, mlir::Value val,
                                llvm::ArrayRef<mlir::Value> usedOutside,
                                llvm::SmallVectorImpl<mlir::Value> &out) {
  llvm::SmallVector<mlir::Value> bases;
  mlir::Value untraced;
  if (!collectUnderlyingMemRefs(val, bases, nullptr, &untraced)) {
    if (!mlir::isa<mlir::BlockArgument>(untraced) ||
        !isDefinedInside(op, untraced))
      return false;
    llvm::append_range(out, usedOutside);
    return true;
  }
  for (mlir::Value base : bases) {
    if (!isDefinedInside(op, base)) {
      out.push_back(base);
      continue;
    }
    auto get = base.getDefiningOp<mlir::memref::GetGlobalOp>();
    if (!get)
      continue; // A fresh allocation of op's own
    auto global =
        mlir::SymbolTable::lookupNearestSymbolFrom<mlir::memref::GlobalOp>(
            get, get.getNameAttr());
    if (!global || !global.getConstant())
      return false;
  }
  return true;
}

bool collectMemoryEffects(mlir::Operation *op,
                          llvm::SmallVectorImpl<mlir::Value> &reads,
                          llvm::SmallVectorImpl<mlir::Value> &writes,
                          bool &touchesUnknown) {
  auto effectsOpt = mlir::getEffectsRecursively(op);
  if (!effectsOpt) {
    touchesUnknown = true;
    for (mlir::Value operand : op->getOperands()) {
      if (mlir::isa<mlir::MemRefType>(operand.getType())) {
        reads.push_back(operand);
        writes.push_back(operand);
      }
    }
    return true;
  }

  // The memrefs op takes or that its nested ops use from outside it, computed
  // on first need.
  std::optional<llvm::SmallVector<mlir::Value>> usedOutside;
  auto getUsedOutside = [&]() -> llvm::ArrayRef<mlir::Value> {
    if (!usedOutside) {
      llvm::SetVector<mlir::Value> used(op->operand_begin(), op->operand_end());
      for (mlir::Region &region : op->getRegions())
        mlir::getUsedValuesDefinedAbove(region, used);
      usedOutside.emplace();
      for (mlir::Value v : used)
        if (mlir::isa<mlir::BaseMemRefType>(v.getType()))
          usedOutside->push_back(v);
    }
    return *usedOutside;
  };

  for (const auto &inst : *effectsOpt) {
    auto *eff = inst.getEffect();
    bool isRead = mlir::isa<mlir::MemoryEffects::Read>(eff);
    bool isWrite =
        mlir::isa<mlir::MemoryEffects::Write, mlir::MemoryEffects::Free>(eff);
    if (!isRead && !isWrite)
      continue;

    mlir::Value val = inst.getValue();
    if (!val || !mlir::isa<mlir::MemRefType>(val.getType())) {
      touchesUnknown = true;
      continue;
    }

    // A value defined inside op (a view, an arith.select or scf.if of buffers,
    // an iter_arg) stands for the buffers outside op it may point into.
    llvm::SmallVector<mlir::Value, 2> targets;
    if (!isDefinedInside(op, val))
      targets.push_back(val);
    else if (!collectOuterBuffers(op, val, getUsedOutside(), targets))
      touchesUnknown = true;

    for (mlir::Value target : targets) {
      if (isRead && !llvm::is_contained(reads, target))
        reads.push_back(target);
      if (isWrite && !llvm::is_contained(writes, target))
        writes.push_back(target);
    }
  }

  // Region ops: count every memref operand as read+write, since e.g.
  // loop-carried iter_args hide the underlying aliases behind region block
  // arguments.
  if (op->getNumRegions() > 0) {
    for (mlir::Value operand : op->getOperands()) {
      if (!mlir::isa<mlir::MemRefType>(operand.getType()))
        continue;
      if (!llvm::is_contained(reads, operand))
        reads.push_back(operand);
      if (!llvm::is_contained(writes, operand))
        writes.push_back(operand);
    }
  }
  return !reads.empty() || !writes.empty() || touchesUnknown;
}

// A task without a device spec, or whose spec has no GPUs, runs on the CPU.
static TargetType getTargetTypeFromAttr(mlir::Attribute attr) {
  auto spec = mlir::dyn_cast_or_null<mlir::TargetDeviceSpecAttr>(attr);
  return spec && deviceHasGpus(spec) ? TargetType::GPU : TargetType::CPU;
}

// Whether two boxes, given by offsets and sizes per dim, overlap. Boxes whose
// ranks differ cannot be compared, so they may overlap.
static bool rangesOverlap(llvm::ArrayRef<int64_t> offset1,
                          llvm::ArrayRef<int64_t> size1,
                          llvm::ArrayRef<int64_t> offset2,
                          llvm::ArrayRef<int64_t> size2) {
  if (offset1.size() != size1.size() || offset2.size() != size2.size() ||
      offset1.size() != offset2.size())
    return true;

  for (size_t dim = 0; dim < offset1.size(); ++dim) {
    int64_t start1 = offset1[dim];
    int64_t end1 = start1 + size1[dim];
    int64_t start2 = offset2[dim];
    int64_t end2 = start2 + size2[dim];

    // No overlap in this dimension means no overall overlap
    if (end1 <= start2 || end2 <= start1)
      return false;
  }

  return true;
}

namespace {

// The buffers a memref access may touch and, for a static unit-stride subview
// of a single buffer, the range it covers.
struct MemRefAccess {
  llvm::SmallVector<mlir::Value> bases;
  bool unknownBase = false; // May alias any buffer
  llvm::SmallVector<int64_t> offsets;
  llvm::SmallVector<int64_t> sizes;
  bool isSubview = false;
};

} // namespace

static MemRefAccess getMemRefAccess(mlir::Value val) {
  MemRefAccess access;
  access.unknownBase = !collectUnderlyingMemRefs(val, access.bases);

  auto subviewOp = val.getDefiningOp<mlir::memref::SubViewOp>();
  if (!subviewOp || access.unknownBase || access.bases.size() != 1)
    return access;

  // Nested, dynamic or strided subviews: treat as whole-buffer accesses.
  mlir::Value source = subviewOp.getSource();
  bool sourceIsBase = source == access.bases.front();
  bool hasDynamicOrStrided =
      llvm::any_of(subviewOp.getStaticOffsets(), mlir::ShapedType::isDynamic) ||
      llvm::any_of(subviewOp.getStaticSizes(), mlir::ShapedType::isDynamic) ||
      !llvm::all_of(subviewOp.getStaticStrides(),
                    [](int64_t s) { return s == 1; });
  if (sourceIsBase && !hasDynamicOrStrided) {
    access.isSubview = true;
    llvm::append_range(access.offsets, subviewOp.getStaticOffsets());
    llvm::append_range(access.sizes, subviewOp.getStaticSizes());
  }
  return access;
}

// Whether two memory accesses may touch the same memory.
static bool accessesConflict(const MemRefAccess &access1,
                             const MemRefAccess &access2) {
  if (access1.unknownBase || access2.unknownBase)
    return true;

  bool sharesBase = llvm::any_of(access1.bases, [&](mlir::Value base) {
    return llvm::is_contained(access2.bases, base);
  });
  if (!sharesBase)
    return false;

  // Only two subviews of the same single buffer can be told apart.
  if (!access1.isSubview || !access2.isSubview)
    return true;
  return rangesOverlap(access1.offsets, access1.sizes, access2.offsets,
                       access2.sizes);
}

bool &depGraphDebugEnabled() {
  static bool enabled = false;
  return enabled;
}

static bool containsTaskOp(mlir::Operation &op) {
  return op.walk([](TaskOp) { return mlir::WalkResult::interrupt(); })
      .wasInterrupted();
}

llvm::SmallVector<ScheduleStage>
getScheduleStages(mlir::dhir::ScheduleOp schedule) {
  llvm::SmallVector<ScheduleStage> stages;
  for (mlir::Operation &op : schedule.getBody().front().without_terminator()) {
    auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op);
    if (loop && containsTaskOp(op)) {
      stages.push_back({loop, {}});
      continue;
    }
    if (stages.empty() || stages.back().taskLoop)
      stages.emplace_back();
    stages.back().ops.push_back(&op);
  }
  return stages;
}

std::vector<TaskOpInfo *>
DependencyGraph::tasksAt(llvm::ArrayRef<size_t> level) {
  std::vector<TaskOpInfo *> result;
  result.reserve(level.size());
  for (size_t index : level)
    result.push_back(&tasks[index]);
  return result;
}

static TaskOpInfo makeTaskInfo(dhir::TaskOp task) {
  TaskOpInfo info;
  info.target = getTargetTypeFromAttr(task->getAttr("target"));
  info.op = task.getOperation();
  auto repIdAttr = task->getAttrOfType<mlir::IntegerAttr>("repId");
  info.repId = repIdAttr ? repIdAttr.getInt() : -1;
  for (auto in : task.getInputs())
    info.reads.push_back(in);
  for (auto out : task.getOutputs())
    info.writes.push_back(out);

  llvm::SetVector<mlir::Value> captured;
  mlir::getUsedValuesDefinedAbove(task->getRegion(0), captured);
  for (mlir::Value value : captured)
    if (mlir::isa<mlir::MemRefType>(value.getType()) &&
        !llvm::is_contained(info.reads, value) &&
        !llvm::is_contained(info.writes, value))
      info.capturedReads.push_back(value);
  for (mlir::Value value : collectBodyWrites(task->getRegion(0)))
    if (!llvm::is_contained(info.writes, value))
      info.capturedWrites.push_back(value);
  return info;
}

bool DependencyGraph::usesScheduledResult(
    mlir::Operation &op,
    const llvm::DenseSet<mlir::Operation *> &scheduledOps) {
  mlir::Block *block = op.getBlock();
  auto walkResult = op.walk([&](mlir::Operation *nested) {
    for (mlir::Value operand : nested->getOperands()) {
      mlir::Operation *def = operand.getDefiningOp();
      while (def && def->getBlock() != block)
        def = def->getParentOp();
      if (def && scheduledOps.count(def))
        return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return walkResult.wasInterrupted();
}

mlir::LogicalResult DependencyGraph::build(const ScheduleStage &stage) {
  DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Building task dependency graph\n");
  if (stage.taskLoop)
    DHIR_DEPGRAPH_LOG(llvm::errs() << "Found tasks inside scf.for loop\n");
  if (failed(stage.taskLoop ? collectLoopTasks(stage.taskLoop)
                            : collectTasks(stage.ops)))
    return mlir::failure();
  DHIR_DEPGRAPH_LOG(llvm::errs() << "Collected " << tasks.size() << " tasks\n");

  buildDependencies();
  return mlir::success();
}

mlir::LogicalResult
DependencyGraph::collectLoopTasks(mlir::scf::ForOp taskLoop) {
  mlir::Operation *lastTask = nullptr;
  for (mlir::Operation &o : taskLoop.getBody()->getOperations())
    if (mlir::isa<TaskOp>(&o))
      lastTask = &o;
  bool seenTask = false;
  for (mlir::Operation &o : taskLoop.getBody()->getOperations()) {
    if (auto task = mlir::dyn_cast<TaskOp>(&o)) {
      seenTask = true;
      tasks.push_back(makeTaskInfo(task));
      continue;
    }
    if (o.hasTrait<mlir::OpTrait::IsTerminator>())
      continue;
    if (o.getNumRegions() > 0 && containsTaskOp(o))
      return o.emitOpError(
          "nested dhir.task inside the task loop body is not supported");
    if (!seenTask || loopEpilogueStart)
      continue;
    llvm::SmallVector<mlir::Value> r, w;
    bool unk = false;
    if (!collectMemoryEffects(&o, r, w, unk))
      continue;
    if (lastTask->isBeforeInBlock(&o)) {
      loopEpilogueStart = &o;
      continue;
    }
    return o.emitOpError()
           << (unk ? "has unknown memory effects" : "has memory effects")
           << " between dhir.tasks in the task loop; hoisting would "
              "reorder it";
  }
  return mlir::success();
}

mlir::LogicalResult
DependencyGraph::collectTasks(llvm::ArrayRef<mlir::Operation *> ops) {
  llvm::DenseSet<mlir::Operation *> scheduledOps;
  for (mlir::Operation *o : ops) {
    if (auto task = mlir::dyn_cast<TaskOp>(o)) {
      tasks.push_back(makeTaskInfo(task));
      scheduledOps.insert(o);
      continue;
    }

    if (o->getNumRegions() > 0 && containsTaskOp(*o))
      return o->emitOpError(
          "has a dhir.task nested in it, which is supported only in an "
          "scf.for");

    TaskOpInfo info;
    bool hasEffects = collectMemoryEffects(o, info.reads, info.writes,
                                           info.touchesUnknownMemory);
    // A pure op is hoisted ahead of the tasks, unless it uses the result of a
    // scheduled op (e.g. the metadata of a buffer an scf.if picks): then it
    // is scheduled too, after its producer.
    if (!hasEffects && !usesScheduledResult(*o, scheduledOps))
      continue;

    info.op = o;
    info.target = TargetType::CPU;
    info.isMemoryOp = true;
    info.repId = -1;
    scheduledOps.insert(o);
    tasks.push_back(std::move(info));
  }

  // An op of a later stage may use the results: it is emitted after this one.
  llvm::DenseSet<mlir::Operation *> stageOps(ops.begin(), ops.end());
  auto topLevelInStage = [&](mlir::Operation *u) -> mlir::Operation * {
    while (u && !stageOps.contains(u))
      u = u->getParentOp();
    return u;
  };
  for (const TaskOpInfo &info : tasks) {
    if (!info.isMemoryOp)
      continue;
    for (mlir::Value res : info.op->getResults()) {
      for (mlir::Operation *user : res.getUsers()) {
        mlir::Operation *topUser = topLevelInStage(user);
        if (topUser && !scheduledOps.count(topUser))
          return info.op->emitOpError(
              "has results used by prologue-hoisted op; hoisting would "
              "reorder it before tasks");
      }
    }
  }
  return mlir::success();
}

// Each value's MemRefAccess is computed once, and accesses are bucketed by the
// buffers they may touch, so that only tasks sharing a buffer are compared; a
// task with unknown effects, or an access to an unknown buffer, is compared
// with every task.
void DependencyGraph::buildDependencies() {
  DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Analyzing task dependencies\n");
  size_t n = tasks.size();

  std::vector<MemRefAccess> accesses;
  llvm::DenseMap<mlir::Value, size_t> accessOf;
  struct Use {
    size_t task;
    size_t access;
    bool write;
  };
  llvm::DenseMap<mlir::Value, llvm::SmallVector<Use>> usesByBase;
  std::vector<bool> readsUnknown(n), writesUnknown(n), touchesMemory(n),
      writesMemory(n);
  for (size_t t = 0; t < n; ++t) {
    TaskOpInfo &task = tasks[t];
    auto addUse = [&](mlir::Value value, bool write) {
      auto [it, inserted] = accessOf.try_emplace(value, accesses.size());
      if (inserted)
        accesses.push_back(getMemRefAccess(value));
      const MemRefAccess &access = accesses[it->second];
      touchesMemory[t] = true;
      if (write)
        writesMemory[t] = true;
      if (access.unknownBase) {
        (write ? writesUnknown : readsUnknown)[t] = true;
        return;
      }
      for (mlir::Value base : access.bases)
        usesByBase[base].push_back({t, it->second, write});
    };
    for (mlir::Value value :
         llvm::concat<mlir::Value>(task.reads, task.capturedReads))
      addUse(value, false);
    for (mlir::Value value :
         llvm::concat<mlir::Value>(task.writes, task.capturedWrites))
      addUse(value, true);
  }

  // Memory conflicts, as candidates[j] = the earlier tasks j conflicts with.
  std::vector<llvm::SmallVector<size_t>> candidates(n);
  auto addConflict = [&](size_t a, size_t b) {
    if (a != b)
      candidates[std::max(a, b)].push_back(std::min(a, b));
  };
  for (size_t t = 0; t < n; ++t) {
    if (!tasks[t].touchesUnknownMemory && !writesUnknown[t] && !readsUnknown[t])
      continue;
    for (size_t u = 0; u < n; ++u)
      if (tasks[t].touchesUnknownMemory || tasks[u].touchesUnknownMemory ||
          (writesUnknown[t] && touchesMemory[u]) ||
          (readsUnknown[t] && writesMemory[u]))
        addConflict(t, u);
  }
  // Each write is compared with every other use of its buffer, so a buffer
  // many tasks write (k uses) still costs O(k^2), and a task of unknown
  // effects is compared with every task: only tasks that share nothing are
  // no longer compared.
  for (auto &entry : usesByBase) {
    llvm::ArrayRef<Use> uses = entry.second;
    for (const Use &w : uses) {
      if (!w.write)
        continue;
      for (const Use &other : uses)
        if (other.task != w.task &&
            accessesConflict(accesses[w.access], accesses[other.access]))
          addConflict(w.task, other.task);
    }
  }

  // SSA uses: the task that contains a user of i's result.
  llvm::DenseMap<mlir::Operation *, size_t> taskOf;
  for (size_t t = 0; t < n; ++t)
    taskOf[tasks[t].op] = t;
  std::vector<llvm::SmallVector<size_t>> ssaDeps(n);
  for (size_t i = 0; i < n; ++i)
    for (mlir::Value res : tasks[i].op->getResults())
      for (mlir::Operation *user : res.getUsers())
        for (mlir::Operation *o = user; o; o = o->getParentOp())
          if (auto it = taskOf.find(o); it != taskOf.end()) {
            if (it->second > i)
              ssaDeps[it->second].push_back(i);
            break;
          }

  for (size_t j = 0; j < n; ++j) {
    llvm::SmallVector<size_t> &deps = tasks[j].deps;
    deps = ssaDeps[j];
    for (size_t i : candidates[j]) {
      // Same repId means the same replicate: those tasks run in parallel.
      bool sameReplicate = !tasks[i].isMemoryOp && !tasks[j].isMemoryOp &&
                           tasks[i].repId >= 0 &&
                           tasks[i].repId == tasks[j].repId;
      if (!sameReplicate)
        deps.push_back(i);
    }
    llvm::sort(deps);
    deps.erase(std::unique(deps.begin(), deps.end()), deps.end());

    if (depGraphDebugEnabled())
      for (size_t i : deps) {
        auto nameAttrI = tasks[i].op->getAttrOfType<mlir::StringAttr>("name");
        auto nameAttrJ = tasks[j].op->getAttrOfType<mlir::StringAttr>("name");
        llvm::errs() << "  Dependency ("
                     << (llvm::is_contained(ssaDeps[j], i) ? "SSA def-use"
                                                           : "memory")
                     << "): Task " << i << " "
                     << (nameAttrI ? nameAttrI.getValue() : "unnamed")
                     << " (repId=" << tasks[i].repId << ") -> Task " << j << " "
                     << (nameAttrJ ? nameAttrJ.getValue() : "unnamed")
                     << " (repId=" << tasks[j].repId << ")\n";
      }
  }
}

void DependencyGraph::printDiGraph() {
  if (!depGraphDebugEnabled())
    return;
  llvm::errs() << "\n-- Task Dependency Graph (DOT format) --\n";
  llvm::errs() << "digraph TaskGraph {\n";
  llvm::errs() << "  rankdir=LR;\n";
  llvm::errs() << "  node [shape=box];\n";

  // Add node labels with repId information
  for (auto &task : tasks) {
    auto nameAttr = task.op->getAttrOfType<mlir::StringAttr>("name");
    std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";

    std::string label = name + "\\nrepId=" + std::to_string(task.repId);
    std::string color = task.isGPU() ? "lightblue" : "lightgray";

    llvm::errs() << "  \"" << name << "_" << task.repId << "\" [label=\""
                 << label << "\", style=filled, fillcolor=" << color << "];\n";
  }

  llvm::errs() << "\n";

  // Add edges for dependencies
  for (auto &task : tasks) {
    auto nameAttr = task.op->getAttrOfType<mlir::StringAttr>("name");
    std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";

    for (size_t depIndex : task.deps) {
      const TaskOpInfo &dep = tasks[depIndex];
      auto depNameAttr = dep.op->getAttrOfType<mlir::StringAttr>("name");
      std::string depName =
          depNameAttr ? depNameAttr.getValue().str() : "unnamed";

      llvm::errs() << "  \"" << depName << "_" << dep.repId << "\" -> \""
                   << name << "_" << task.repId << "\";\n";
    }
  }

  // Add subgraph clusters for each repId
  std::map<int64_t, std::vector<const TaskOpInfo *>> repIdGroups;
  for (const TaskOpInfo &task : tasks) {
    repIdGroups[task.repId].push_back(&task);
  }

  llvm::errs() << "\n  // Replicate groups\n";
  for (auto &[repId, taskList] : repIdGroups) {
    llvm::errs() << "  subgraph cluster_rep" << repId << " {\n";
    llvm::errs() << "    label=\"Replicate " << repId << "\";\n";
    llvm::errs() << "    style=dashed;\n";

    for (auto *task : taskList) {
      auto nameAttr = task->op->getAttrOfType<mlir::StringAttr>("name");
      std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";
      llvm::errs() << "    \"" << name << "_" << task->repId << "\";\n";
    }

    llvm::errs() << "  }\n";
  }

  llvm::errs() << "}\n";
  llvm::errs() << "-- End Task Dependency Graph --\n\n";
}

mlir::LogicalResult DependencyGraph::schedule(dhir::ScheduleOp scheduleOp) {
  DHIR_DEPGRAPH_LOG(llvm::errs()
                    << "-- Scheduling tasks using topological sort\n");

  // Kahn's algorithm, a level at a time: a level is the tasks whose
  // dependences are all in earlier levels, in program order.
  size_t n = tasks.size();
  std::vector<size_t> inDegree(n);
  std::vector<llvm::SmallVector<size_t>> successors(n);
  for (size_t j = 0; j < n; ++j) {
    inDegree[j] = tasks[j].deps.size();
    for (size_t i : tasks[j].deps)
      successors[i].push_back(j);
  }
  std::vector<size_t> currentLevel;
  for (size_t i = 0; i < n; ++i)
    if (inDegree[i] == 0)
      currentLevel.push_back(i);

  size_t numScheduled = 0;
  int level = 0;
  while (!currentLevel.empty()) {
    if (depGraphDebugEnabled()) {
      llvm::errs() << "Level " << level << ": " << currentLevel.size()
                   << " tasks\n";

      // Print tasks in this level
      for (size_t i : currentLevel) {
        auto nameAttr = tasks[i].op->getAttrOfType<mlir::StringAttr>("name");
        std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";
        llvm::errs() << "  - Task " << name << " (repId=" << tasks[i].repId
                     << ")\n";
      }
    }

    numScheduled += currentLevel.size();
    std::vector<size_t> nextLevel;
    for (size_t t : currentLevel)
      for (size_t s : successors[t])
        if (--inDegree[s] == 0)
          nextLevel.push_back(s);
    llvm::sort(nextLevel);
    levels.push_back(std::move(currentLevel));
    currentLevel = std::move(nextLevel);
    level++;
  }

  if (numScheduled < n) {
    mlir::InFlightDiagnostic diag = scheduleOp.emitError()
                                    << "dependence cycle: " << n - numScheduled
                                    << " tasks cannot be scheduled";
    for (size_t i = 0; i < n; ++i)
      if (inDegree[i] > 0)
        diag.attachNote(tasks[i].op->getLoc()) << "not scheduled";
    return diag;
  }

  DHIR_DEPGRAPH_LOG(llvm::errs()
                    << "Scheduling complete: " << level << " levels\n");
  return mlir::success();
}

} // namespace dhir
} // namespace mlir
