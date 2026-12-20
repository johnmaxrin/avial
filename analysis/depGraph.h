#pragma once

#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/PassManager.h"

#include "analysis/bodyWrites.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

enum class TargetType { CPU, GPU };

struct TaskOpInfo {
  mlir::Operation *op = nullptr;
  llvm::SmallVector<mlir::Value> reads;
  llvm::SmallVector<mlir::Value> writes;

  // Buffers a task's body uses without taking them as operands (e.g. the
  // tensor.extract of an interpolation, a load of the whole buffer), and those
  // it writes that are not among its outputs, inputs included. They count for
  // the dependences, and dhir-to-mpi stages them for a GPU task; but `writes`
  // is all it communicates, so on several nodes it rejects a task with
  // capturedWrites (linalg-to-dhir makes what a body writes an output).
  llvm::SmallVector<mlir::Value> capturedReads;
  llvm::SmallVector<mlir::Value> capturedWrites;

  // The tasks this one depends on, as indices into DependencyGraph::tasks.
  llvm::SmallVector<size_t> deps;
  TargetType target = TargetType::CPU;

  int64_t repId = -1;      // Which replicate this task came from, or -1
  bool insideLoop = false; // Whether this task is in the task loop body (all
                           // tasks of a looped schedule are)

  // Non-task memory op (e.g. memref.copy): runs on every rank, never
  // communicates.
  bool isMemoryOp = false;
  bool touchesUnknownMemory = false; // Conflicts with every other task

  bool isGPU() const { return target == TargetType::GPU; }
  bool isCPU() const { return target == TargetType::CPU; }
};

inline bool isDefinedInside(mlir::Operation *op, mlir::Value val) {
  mlir::Operation *owner = val.getDefiningOp()
                               ? val.getDefiningOp()
                               : val.getParentRegion()->getParentOp();
  return owner && op->isAncestor(owner);
}

// The buffers outside `op` that an access to `val`, a memref defined inside
// `op`, may touch, appended to `out`; false if they are unknown. Buffers `op`
// allocates are its own, and constant globals are never written, so neither is
// listed; another global has no value outside `op` to name it by. A value
// that cannot be traced (e.g. a loop's iter_arg) may point into any buffer
// `op` uses from outside, as `usedOutside` lists them.
inline bool collectOuterBuffers(mlir::Operation *op, mlir::Value val,
                                llvm::ArrayRef<mlir::Value> usedOutside,
                                llvm::SmallVectorImpl<mlir::Value> &out) {
  llvm::SmallVector<mlir::Value> bases;
  if (!collectUnderlyingMemRefs(val, bases)) {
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

// Collect memrefs `op` reads/writes outside itself; true if it touches any
// external memref or has unknown effects. Region ops with memref operands are
// conservatively treated as read+write.
inline bool collectMemoryEffects(mlir::Operation *op,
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
inline TargetType getTargetTypeFromAttr(mlir::Attribute attr) {
  auto spec = mlir::dyn_cast_or_null<mlir::TargetDeviceSpecAttr>(attr);
  return spec && deviceHasGpus(spec) ? TargetType::GPU : TargetType::CPU;
}

// Whether two boxes, given by offsets and sizes per dim, overlap. Boxes whose
// ranks differ cannot be compared, so they may overlap.
inline bool rangesOverlap(llvm::ArrayRef<int64_t> offset1,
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

// The buffers a memref access may touch and, for a static unit-stride subview
// of a single buffer, the range it covers.
struct MemRefAccess {
  llvm::SmallVector<mlir::Value> bases;
  bool unknownBase = false; // May alias any buffer
  llvm::SmallVector<int64_t> offsets;
  llvm::SmallVector<int64_t> sizes;
  bool isSubview = false;
};

inline MemRefAccess getMemRefAccess(mlir::Value val) {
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
inline bool memoryAccessesConflict(mlir::Value val1, mlir::Value val2) {
  MemRefAccess access1 = getMemRefAccess(val1);
  MemRefAccess access2 = getMemRefAccess(val2);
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

namespace mlir {
namespace dhir {

// Set by dhir-opt --debug-depgraph (LLVM_DEBUG is compiled out in release LLVM
// builds).
inline bool &depGraphDebugEnabled() {
  static bool enabled = false;
  return enabled;
}

#define DHIR_DEPGRAPH_LOG(STMT)                                                \
  do {                                                                         \
    if (::mlir::dhir::depGraphDebugEnabled()) {                                \
      STMT;                                                                    \
    }                                                                          \
  } while (0)

// Return the first top-level scf.for containing a dhir.task, or nullptr.
inline mlir::scf::ForOp findTaskLoop(mlir::dhir::ScheduleOp schedule) {
  for (mlir::Operation &innerOp : schedule.getBody().front().getOperations()) {
    if (auto forOp = mlir::dyn_cast<mlir::scf::ForOp>(innerOp)) {
      bool containsTask = false;
      forOp.getBody()->walk([&](mlir::dhir::TaskOp) { containsTask = true; });
      if (containsTask)
        return forOp;
    }
  }
  return nullptr;
}

struct DependencyGraph {
  std::vector<TaskOpInfo> tasks;
  std::vector<mlir::memref::AllocaOp> allocs;
  // The levels schedule() makes, each the indices into `tasks` of the tasks
  // that run in it, in program order.
  std::vector<std::vector<size_t>> levels;
  // The same as pointers into `tasks`, until dhirtompi.h reads `levels`.
  std::vector<std::vector<TaskOpInfo *>> levelVector;

  bool hasLoop = false; // Whether tasks are inside a loop

  // The tasks of a level; the pointers last while `tasks` is unchanged.
  std::vector<TaskOpInfo *> tasksAt(llvm::ArrayRef<size_t> level) {
    std::vector<TaskOpInfo *> result;
    result.reserve(level.size());
    for (size_t index : level)
      result.push_back(&tasks[index]);
    return result;
  }

  // Looped schedules: the first op of the task loop body that runs after the
  // tasks, and the first op of the schedule that runs after the task loop
  // (each from the first op with memory effects onward, e.g. the deallocs of
  // dhir-bufferize); null if none. dhir-to-mpi emits them after the levels
  // and after the loop, in program order.
  mlir::Operation *loopEpilogueStart = nullptr;
  mlir::Operation *scheduleEpilogueStart = nullptr;

  // True if `op` is at or after `start` in its block.
  static bool inEpilogue(mlir::Operation *op, mlir::Operation *start) {
    return start && op->getBlock() == start->getBlock() &&
           !op->isBeforeInBlock(start);
  }

  static TaskOpInfo makeTaskInfo(dhir::TaskOp task, bool insideLoop) {
    TaskOpInfo info;
    info.target = getTargetTypeFromAttr(task->getAttr("target"));
    info.op = task.getOperation();
    info.insideLoop = insideLoop;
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

  // True if `op` or an op nested in it uses a result of a scheduled op.
  static bool
  usesScheduledResult(mlir::Operation &op,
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

  static bool containsTaskOp(mlir::Operation &op) {
    bool found = false;
    op.walk([&](TaskOp) { found = true; });
    return found;
  }

  mlir::LogicalResult build(dhir::ScheduleOp schedule) {
    DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Building task dependency graph\n");

    mlir::scf::ForOp taskLoop = findTaskLoop(schedule);
    hasLoop = static_cast<bool>(taskLoop);
    if (hasLoop)
      DHIR_DEPGRAPH_LOG(llvm::errs() << "Found tasks inside scf.for loop\n");

    // Collect allocations
    for (memref::AllocaOp alloc :
         schedule.getBody().getOps<memref::AllocaOp>()) {
      if (alloc->getParentOp() == schedule)
        allocs.push_back(alloc);
    }

    mlir::Block *schedBlock = &schedule.getBody().front();
    if (hasLoop) {
      // dhir-to-mpi emits every task inside the cloned task loop and hoists the
      // other ops around it, so only shapes where that keeps program order are
      // accepted.
      bool seenTaskLoop = false;
      for (mlir::Operation &o : schedBlock->getOperations()) {
        if (&o == taskLoop.getOperation()) {
          seenTaskLoop = true;
          continue;
        }
        if (mlir::isa<mlir::dhir::YieldOp>(&o))
          continue;
        if (mlir::isa<TaskOp>(&o))
          return o.emitOpError(
              "outside the task loop is not supported in a looped schedule; "
              "it would run on every iteration");
        if (o.getNumRegions() > 0 && containsTaskOp(o))
          return o.emitOpError(
              mlir::isa<mlir::scf::ForOp>(&o)
                  ? "multiple task loops in a schedule are not supported"
                  : "nested dhir.task inside non-loop op is not supported");
        // A non-task loop has no well-defined place relative to the task loop.
        if (mlir::isa<mlir::scf::ForOp>(&o))
          return o.emitOpError(
              "non-task loop inside a looped schedule is not supported");
        // Ops after the task loop, from the first one with memory effects
        // on, run after the loop; the pure ones before it stay in the
        // prologue.
        if (seenTaskLoop && !scheduleEpilogueStart) {
          llvm::SmallVector<mlir::Value> r, w;
          bool unk = false;
          if (collectMemoryEffects(&o, r, w, unk))
            scheduleEpilogueStart = &o;
        }
      }
      for (mlir::Value res : taskLoop.getResults())
        if (!res.use_empty())
          return taskLoop.emitOpError(
              "results of the task loop are not supported");

      // Inside the loop, non-task ops are cloned ahead of all tasks, except
      // those after the last task from the first one with memory effects on,
      // which run after the tasks.
      mlir::Operation *lastTask = nullptr;
      for (mlir::Operation &o : taskLoop.getBody()->getOperations())
        if (mlir::isa<TaskOp>(&o))
          lastTask = &o;
      bool seenTask = false;
      for (mlir::Operation &o : taskLoop.getBody()->getOperations()) {
        if (auto task = mlir::dyn_cast<TaskOp>(&o)) {
          seenTask = true;
          tasks.push_back(makeTaskInfo(task, true));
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
    } else {
      // Walk straight-line schedule body in program order, interleaving tasks
      // with non-task memory ops (including effectful scf.for loops); pure
      // loops stay in the prologue.
      llvm::DenseSet<mlir::Operation *> scheduledOps;
      for (mlir::Operation &o : schedBlock->getOperations()) {
        if (auto task = mlir::dyn_cast<TaskOp>(&o)) {
          tasks.push_back(makeTaskInfo(task, false));
          scheduledOps.insert(&o);
          continue;
        }

        if (mlir::isa<mlir::dhir::YieldOp>(&o))
          continue;

        if (o.getNumRegions() > 0 && containsTaskOp(o))
          return o.emitOpError(
              "nested dhir.task inside non-loop op is not supported");

        TaskOpInfo info;
        bool hasEffects = collectMemoryEffects(&o, info.reads, info.writes,
                                               info.touchesUnknownMemory);
        // A pure op is hoisted into the prologue, unless it uses the result
        // of a scheduled op (e.g. the metadata of a buffer an scf.if picks):
        // then it is scheduled too, after its producer.
        if (!hasEffects && !usesScheduledResult(o, scheduledOps))
          continue;

        info.op = &o;
        info.target = TargetType::CPU;
        info.isMemoryOp = true;
        info.insideLoop = false;
        info.repId = -1;
        scheduledOps.insert(&o);
        tasks.push_back(std::move(info));
      }

      auto topLevelInSchedule = [&](mlir::Operation *u) -> mlir::Operation * {
        while (u && u->getBlock() != schedBlock)
          u = u->getParentOp();
        return u;
      };
      for (const TaskOpInfo &info : tasks) {
        if (!info.isMemoryOp)
          continue;
        for (mlir::Value res : info.op->getResults()) {
          for (mlir::Operation *user : res.getUsers()) {
            mlir::Operation *topUser = topLevelInSchedule(user);
            if (topUser && !scheduledOps.count(topUser))
              return info.op->emitOpError(
                  "has results used by prologue-hoisted op; hoisting would "
                  "reorder it before tasks");
          }
        }
      }
    }

    DHIR_DEPGRAPH_LOG(llvm::errs()
                      << "Collected " << tasks.size() << " tasks\n");

    // Build the dependency graph
    buildDependencies();
    return mlir::success();
  }

  void buildDependencies() {
    DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Analyzing task dependencies\n");

    for (size_t i = 0; i < tasks.size(); ++i) {
      for (size_t j = i + 1; j < tasks.size(); ++j) {
        int64_t repIdI = tasks[i].repId;
        int64_t repIdJ = tasks[j].repId;

        DHIR_DEPGRAPH_LOG(llvm::errs() << "\nChecking dependency: Task " << i
                                       << " (repId=" << repIdI << ") -> Task "
                                       << j << " (repId=" << repIdJ << ")\n");

        // Same repId means the same replicate: those tasks run in parallel.
        bool sameReplicate = !tasks[i].isMemoryOp && !tasks[j].isMemoryOp &&
                             repIdI >= 0 && repIdI == repIdJ;

        bool depends = usesResultsOf(tasks[i], tasks[j]);
        if (depends) {
          DHIR_DEPGRAPH_LOG(llvm::errs() << "  SSA def-use dependency\n");
        } else if (sameReplicate) {
          DHIR_DEPGRAPH_LOG(llvm::errs() << "  Same repId - no dependency\n");
          continue;
        } else {
          depends = checkMemoryDependency(tasks[i], tasks[j]);
          if (depends)
            DHIR_DEPGRAPH_LOG(llvm::errs()
                              << (hasLoop ? "  Loop-carried" : "  Sequential")
                              << " dependency detected\n");
        }

        if (depends) {
          tasks[j].deps.push_back(i);

          auto nameAttrI = tasks[i].op->getAttrOfType<mlir::StringAttr>("name");
          auto nameAttrJ = tasks[j].op->getAttrOfType<mlir::StringAttr>("name");
          std::string nameI =
              nameAttrI ? nameAttrI.getValue().str() : "unnamed";
          std::string nameJ =
              nameAttrJ ? nameAttrJ.getValue().str() : "unnamed";

          DHIR_DEPGRAPH_LOG(llvm::errs()
                            << "  ✓ Dependency: " << nameI
                            << " (repId=" << repIdI << ") -> " << nameJ
                            << " (repId=" << repIdJ << ")\n");
        }
      }
    }
  }

  // True if `consumer` (or an op nested in it) uses a result of `producer`.
  static bool usesResultsOf(const TaskOpInfo &producer,
                            const TaskOpInfo &consumer) {
    for (mlir::Value res : producer.op->getResults())
      for (mlir::Operation *user : res.getUsers())
        if (consumer.op->isAncestor(user))
          return true;
    return false;
  }

  bool checkMemoryDependency(TaskOpInfo &taskI, TaskOpInfo &taskJ) {
    if (taskI.touchesUnknownMemory || taskJ.touchesUnknownMemory)
      return true;

    auto conflict = [](auto first, auto second) {
      for (mlir::Value a : first)
        for (mlir::Value b : second)
          if (memoryAccessesConflict(a, b))
            return true;
      return false;
    };
    auto readsI = llvm::concat<mlir::Value>(taskI.reads, taskI.capturedReads);
    auto writesI =
        llvm::concat<mlir::Value>(taskI.writes, taskI.capturedWrites);
    auto readsJ = llvm::concat<mlir::Value>(taskJ.reads, taskJ.capturedReads);
    auto writesJ =
        llvm::concat<mlir::Value>(taskJ.writes, taskJ.capturedWrites);

    // Read-after-write: task j reads what task i writes
    if (conflict(writesI, readsJ)) {
      DHIR_DEPGRAPH_LOG(llvm::errs() << "    RAW dependency detected\n");
      return true;
    }
    // Write-after-write: both tasks write to the same or overlapping memory
    if (conflict(writesI, writesJ)) {
      DHIR_DEPGRAPH_LOG(llvm::errs() << "    WAW dependency detected\n");
      return true;
    }
    // Write-after-read: task j writes what task i reads
    if (conflict(readsI, writesJ)) {
      DHIR_DEPGRAPH_LOG(llvm::errs() << "    WAR dependency detected\n");
      return true;
    }
    return false;
  }

  void printDiGraph() {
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
                   << label << "\", style=filled, fillcolor=" << color
                   << "];\n";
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

  // Groups the tasks into `levels`. buildDependencies() only adds
  // edges from a task to later ones, so the graph has no cycle; if that ever
  // changes, a cycle is an error at `scheduleOp` rather than tasks silently
  // left out of every level.
  mlir::LogicalResult schedule(dhir::ScheduleOp scheduleOp) {
    DHIR_DEPGRAPH_LOG(llvm::errs()
                      << "-- Scheduling tasks using topological sort\n");

    std::vector<size_t> inDegree(tasks.size());
    std::vector<bool> scheduled(tasks.size(), false);
    size_t numScheduled = 0;
    for (size_t i = 0; i < tasks.size(); ++i)
      inDegree[i] = tasks[i].deps.size();

    // Topological sort with level-by-level scheduling
    int level = 0;
    while (numScheduled < tasks.size()) {
      std::vector<size_t> currentLevel;

      // Find all tasks with in-degree 0 (ready to execute)
      for (size_t i = 0; i < tasks.size(); ++i)
        if (inDegree[i] == 0 && !scheduled[i])
          currentLevel.push_back(i);

      if (currentLevel.empty()) {
        mlir::InFlightDiagnostic diag =
            scheduleOp.emitError()
            << "dependence cycle: " << tasks.size() - numScheduled
            << " tasks cannot be scheduled";
        for (size_t i = 0; i < tasks.size(); ++i)
          if (!scheduled[i])
            diag.attachNote(tasks[i].op->getLoc()) << "not scheduled";
        return diag;
      }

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

      // Mark tasks as scheduled and update in-degrees
      for (size_t t : currentLevel) {
        scheduled[t] = true;
        ++numScheduled;

        // Decrease in-degree of dependent tasks
        for (TaskOpInfo &task : tasks)
          inDegree[&task - tasks.data()] -= llvm::count(task.deps, t);
      }

      levelVector.push_back(tasksAt(currentLevel));
      levels.push_back(std::move(currentLevel));
      level++;
    }

    DHIR_DEPGRAPH_LOG(llvm::errs()
                      << "Scheduling complete: " << level << " levels\n");
    return mlir::success();
  }
};

} // namespace dhir
} // namespace mlir