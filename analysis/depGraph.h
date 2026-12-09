#pragma once

#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/PassManager.h"

#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

enum class TargetType { CPU, GPU };

struct TaskOpInfo {
  mlir::Operation *op;
  llvm::SmallVector<mlir::Value> reads;
  llvm::SmallVector<mlir::Value> writes;

  llvm::SmallVector<TaskOpInfo *> deps;
  TargetType target;

  int64_t repId;   // Which replicate this task came from
  bool insideLoop;  // Whether this task is in the task loop body (all tasks of a looped schedule are)

  // Non-task memory op (e.g. memref.copy): runs on every rank, never communicates.
  bool isMemoryOp = false;
  bool touchesUnknownMemory = false;  // Conflicts with every other task

  bool isGPU() const { return target == TargetType::GPU; }
  bool isCPU() const { return target == TargetType::CPU; }
};

inline bool isDefinedInside(mlir::Operation *op, mlir::Value val)
{
  mlir::Operation *owner = val.getDefiningOp()
      ? val.getDefiningOp()
      : val.getParentRegion()->getParentOp();
  return owner && op->isAncestor(owner);
}

// Collect memrefs `op` reads/writes outside itself; true if it touches any external memref or has
// unknown effects. Region ops with memref operands are conservatively treated as read+write.
inline bool collectMemoryEffects(mlir::Operation *op,
                                 llvm::SmallVectorImpl<mlir::Value> &reads,
                                 llvm::SmallVectorImpl<mlir::Value> &writes,
                                 bool &touchesUnknown)
{
  auto effectsOpt = mlir::getEffectsRecursively(op);
  if (!effectsOpt)
  {
    touchesUnknown = true;
    for (mlir::Value operand : op->getOperands())
    {
      if (mlir::isa<mlir::MemRefType>(operand.getType()))
      {
        reads.push_back(operand);
        writes.push_back(operand);
      }
    }
    return true;
  }

  for (const auto &inst : *effectsOpt)
  {
    auto *eff = inst.getEffect();
    bool isRead = mlir::isa<mlir::MemoryEffects::Read>(eff);
    bool isWrite = mlir::isa<mlir::MemoryEffects::Write, mlir::MemoryEffects::Free>(eff);
    if (!isRead && !isWrite)
      continue;

    mlir::Value val = inst.getValue();
    if (!val || !mlir::isa<mlir::MemRefType>(val.getType()))
    {
      touchesUnknown = true;
      continue;
    }

    if (isDefinedInside(op, val))
    {
      val = getUnderlyingMemRef(val);
      if (isDefinedInside(op, val))
        continue;
    }

    if (isRead)
      reads.push_back(val);
    if (isWrite)
      writes.push_back(val);
  }

  // Region ops: count every memref operand as read+write, since e.g. loop-carried iter_args hide
  // the underlying aliases behind region block arguments.
  if (op->getNumRegions() > 0)
  {
    for (mlir::Value operand : op->getOperands())
    {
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

TargetType getTargetTypeFromAttr(mlir::Attribute attr)
{

  if (!attr)
    return TargetType::CPU;

  if (auto dltiAttr = mlir::dyn_cast<mlir::TargetDeviceSpecAttr>(attr)) {
    auto gpucntAttr =
        mlir::dyn_cast<mlir::IntegerAttr>(dltiAttr.getEntries()[4].getValue());
    return (gpucntAttr.getInt() > 0 ? TargetType::GPU : TargetType::CPU);
  }

  return TargetType::CPU;
}

bool rangesOverlap(const std::vector<int64_t> &offset1,
                   const std::vector<int64_t> &size1,
                   const std::vector<int64_t> &offset2,
                   const std::vector<int64_t> &size2) {
  if (offset1.size() != offset2.size() || size1.size() != size2.size())
    return false;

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

// Helper function to get base memref and range from a value
struct MemRefAccess {
  mlir::Value baseMemRef;
  std::vector<int64_t> offsets;
  std::vector<int64_t> sizes;
  bool isSubview;
};

MemRefAccess getMemRefAccess(mlir::Value val) {
  MemRefAccess access;
  access.isSubview = false;

  if (auto defOp = val.getDefiningOp())
  {
    if (auto subviewOp = mlir::dyn_cast<mlir::memref::SubViewOp>(defOp))
    {
      mlir::Value source = subviewOp.getSource();
      access.baseMemRef = getUnderlyingMemRef(source);

      // Nested, dynamic or strided subviews: treat as whole-buffer accesses.
      bool sourceIsView =
          mlir::isa_and_nonnull<mlir::ViewLikeOpInterface>(
              source.getDefiningOp());
      bool hasDynamicOrStrided =
          llvm::any_of(subviewOp.getStaticOffsets(), mlir::ShapedType::isDynamic) ||
          llvm::any_of(subviewOp.getStaticSizes(), mlir::ShapedType::isDynamic) ||
          !llvm::all_of(subviewOp.getStaticStrides(), [](int64_t s) { return s == 1; });

      if (!sourceIsView && !hasDynamicOrStrided)
      {
      access.isSubview = true;
        for (auto offset : subviewOp.getStaticOffsets())
        access.offsets.push_back(offset);
        for (auto size : subviewOp.getStaticSizes())
        access.sizes.push_back(size);
      }
    }
    else if (mlir::isa<mlir::ViewLikeOpInterface>(defOp))
    {
      access.baseMemRef = getUnderlyingMemRef(val);
    }
    else
    {
      // Not a view, just a regular memref
      access.baseMemRef = val;
    }
  } else {
    // Block argument or other source
    access.baseMemRef = val;
  }

  return access;
}

// Helper function to check if two memory accesses conflict
bool memoryAccessesConflict(mlir::Value val1, mlir::Value val2) {
  MemRefAccess access1 = getMemRefAccess(val1);
  MemRefAccess access2 = getMemRefAccess(val2);

  // Check if they refer to the same base array
  if (access1.baseMemRef != access2.baseMemRef)
    return false;

  // Same base array - now check ranges
  if (!access1.isSubview && !access2.isSubview) {
    // Both access the entire array
    return true;
  } else if (!access1.isSubview || !access2.isSubview) {
    // One is subview, one is full array - they conflict
    return true;
  } else {
    // Both are subviews - check if ranges overlap
    return rangesOverlap(access1.offsets, access1.sizes, access2.offsets,
                         access2.sizes);
  }
}

namespace mlir {
namespace dhir {


namespace mlir
{
  namespace dhir
  {

    // Set by dhir-opt --debug-depgraph (LLVM_DEBUG is compiled out in release LLVM builds).
    inline bool &depGraphDebugEnabled()
    {
      static bool enabled = false;
      return enabled;
    }

#define DHIR_DEPGRAPH_LOG(STMT) \
  do { if (::mlir::dhir::depGraphDebugEnabled()) { STMT; } } while (0)

    // Return the first top-level scf.for containing a dhir.task, or nullptr.
    inline mlir::scf::ForOp findTaskLoop(mlir::dhir::ScheduleOp schedule)
    {
      for (mlir::Operation &innerOp : schedule.getBody().front().getOperations())
      {
        if (auto forOp = mlir::dyn_cast<mlir::scf::ForOp>(innerOp))
        {
          bool containsTask = false;
          forOp.getBody()->walk([&](mlir::dhir::TaskOp) { containsTask = true; });
          if (containsTask)
            return forOp;
        }
      }
      return nullptr;
    }

    struct DependencyGraph
    {
  std::vector<TaskOpInfo> tasks;
  std::vector<mlir::memref::AllocaOp> allocs;
  std::vector<std::vector<TaskOpInfo *>> levelVector;

  bool hasLoop;             // Whether tasks are inside a loop

      static TaskOpInfo makeTaskInfo(dhir::TaskOp task, bool insideLoop)
      {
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
        return info;
      }

      static bool containsTaskOp(mlir::Operation &op)
      {
        bool found = false;
        op.walk([&](TaskOp) { found = true; });
        return found;
      }

      mlir::LogicalResult build(dhir::ScheduleOp schedule)
      {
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
        if (hasLoop)
        {
          // dhir-to-mpi emits every task inside the cloned task loop and hoists the other ops
          // around it, so only shapes where that keeps program order are accepted.
          bool seenTaskLoop = false;
          for (mlir::Operation &o : schedBlock->getOperations())
          {
            if (&o == taskLoop.getOperation())
            {
              seenTaskLoop = true;
              continue;
            }
            if (mlir::isa<mlir::dhir::YieldOp>(&o))
              continue;
            if (mlir::isa<TaskOp>(&o))
              return o.emitOpError("outside the task loop is not supported in a looped schedule; "
                                   "it would run on every iteration");
            if (o.getNumRegions() > 0 && containsTaskOp(o))
              return o.emitOpError(
                  mlir::isa<mlir::scf::ForOp>(&o)
                      ? "multiple task loops in a schedule are not supported"
                      : "nested dhir.task inside non-loop op is not supported");
            // A non-task loop has no well-defined place relative to the task loop.
            if (mlir::isa<mlir::scf::ForOp>(&o))
              return o.emitOpError("non-task loop inside a looped schedule is not supported");
            if (seenTaskLoop)
            {
              llvm::SmallVector<mlir::Value> r, w;
              bool unk = false;
              if (collectMemoryEffects(&o, r, w, unk))
                return o.emitOpError() << (unk ? "has unknown memory effects" : "has memory effects")
                                       << " after task loop; hoisting would reorder it";
            }
          }

          // Inside the loop, non-task ops are cloned ahead of all tasks.
          bool seenTask = false;
          for (mlir::Operation &o : taskLoop.getBody()->getOperations())
          {
            if (auto task = mlir::dyn_cast<TaskOp>(&o))
            {
              seenTask = true;
              tasks.push_back(makeTaskInfo(task, true));
              continue;
            }
            if (o.hasTrait<mlir::OpTrait::IsTerminator>())
              continue;
            if (o.getNumRegions() > 0 && containsTaskOp(o))
              return o.emitOpError("nested dhir.task inside the task loop body is not supported");
            if (seenTask)
            {
              llvm::SmallVector<mlir::Value> r, w;
              bool unk = false;
              if (collectMemoryEffects(&o, r, w, unk))
                return o.emitOpError() << (unk ? "has unknown memory effects" : "has memory effects")
                                       << " after a dhir.task in the task loop; hoisting would reorder it";
            }
          }
        }
        else
        {
          // Walk straight-line schedule body in program order, interleaving tasks with non-task
          // memory ops (including effectful scf.for loops); pure loops stay in the prologue.
          llvm::DenseSet<mlir::Operation *> scheduledOps;
          for (mlir::Operation &o : schedBlock->getOperations())
          {
            if (auto task = mlir::dyn_cast<TaskOp>(&o))
            {
              tasks.push_back(makeTaskInfo(task, false));
              scheduledOps.insert(&o);
              continue;
            }

            if (mlir::isa<mlir::dhir::YieldOp>(&o))
              continue;

            if (o.getNumRegions() > 0 && containsTaskOp(o))
              return o.emitOpError("nested dhir.task inside non-loop op is not supported");

            TaskOpInfo info;
            if (!collectMemoryEffects(&o, info.reads, info.writes, info.touchesUnknownMemory))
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
          for (const TaskOpInfo &info : tasks)
          {
            if (!info.isMemoryOp)
              continue;
            for (mlir::Value res : info.op->getResults())
            {
              for (mlir::Operation *user : res.getUsers())
              {
                mlir::Operation *topUser = topLevelInSchedule(user);
                if (topUser && !scheduledOps.count(topUser))
                  return info.op->emitOpError("has results used by prologue-hoisted op; hoisting would reorder it before tasks");
              }
            }
          }
        }
        
        DHIR_DEPGRAPH_LOG(llvm::errs() << "Collected " << tasks.size() << " tasks\n");

    // Build the dependency graph
    buildDependencies();
        return mlir::success();
  }

      void buildDependencies()
      {
        DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Analyzing task dependencies\n");

        for (size_t i = 0; i < tasks.size(); ++i)
        {
          for (size_t j = i + 1; j < tasks.size(); ++j)
          {
        int64_t repIdI = tasks[i].repId;
        int64_t repIdJ = tasks[j].repId;

            DHIR_DEPGRAPH_LOG(llvm::errs() << "\nChecking dependency: Task " << i << " (repId=" << repIdI 
                         << ") -> Task " << j << " (repId=" << repIdJ << ")\n");

            // Same repId means the same replicate: those tasks run in parallel.
            bool sameReplicate = !tasks[i].isMemoryOp && !tasks[j].isMemoryOp &&
                                 repIdI >= 0 && repIdI == repIdJ;

            bool depends = usesResultsOf(tasks[i], tasks[j]);
                if (depends)
                {
              DHIR_DEPGRAPH_LOG(llvm::errs() << "  SSA def-use dependency\n");
            }
            else if (sameReplicate)
            {
                DHIR_DEPGRAPH_LOG(llvm::errs() << "  Same repId - no dependency\n");
            continue;
          }
            else
              {
              depends = checkMemoryDependency(tasks[i], tasks[j]);
              if (depends)
                DHIR_DEPGRAPH_LOG(llvm::errs() << (hasLoop ? "  Loop-carried" : "  Sequential")
                                               << " dependency detected\n");
        }

        if (depends) {
          tasks[j].deps.push_back(&tasks[i]);

          auto nameAttrI = tasks[i].op->getAttrOfType<mlir::StringAttr>("name");
          auto nameAttrJ = tasks[j].op->getAttrOfType<mlir::StringAttr>("name");
          std::string nameI =
              nameAttrI ? nameAttrI.getValue().str() : "unnamed";
          std::string nameJ =
              nameAttrJ ? nameAttrJ.getValue().str() : "unnamed";

              DHIR_DEPGRAPH_LOG(llvm::errs() << "  ✓ Dependency: " << nameI << " (repId=" << repIdI 
                           << ") -> " << nameJ << " (repId=" << repIdJ << ")\n");
        }
      }
    }
  }

      // True if `consumer` (or an op nested in it) uses a result of `producer`.
      static bool usesResultsOf(const TaskOpInfo &producer, const TaskOpInfo &consumer)
      {
        for (mlir::Value res : producer.op->getResults())
          for (mlir::Operation *user : res.getUsers())
            if (consumer.op->isAncestor(user))
              return true;
        return false;
      }

      bool checkMemoryDependency(TaskOpInfo &taskI, TaskOpInfo &taskJ)
      {
        if (taskI.touchesUnknownMemory || taskJ.touchesUnknownMemory)
          return true;

        // Check Read-After-Write (RAW): task j reads what task i writes
        for (auto outi : taskI.writes)
        {
          for (auto inj : taskJ.reads)
          {
            if (memoryAccessesConflict(outi, inj))
            {
              DHIR_DEPGRAPH_LOG(llvm::errs() << "    RAW dependency detected\n");
          return true;
        }
      }
    }

        // Check Write-After-Write (WAW): both tasks write to same/overlapping location
        for (auto outi : taskI.writes)
        {
          for (auto outj : taskJ.writes)
          {
            if (memoryAccessesConflict(outi, outj))
            {
              DHIR_DEPGRAPH_LOG(llvm::errs() << "    WAW dependency detected\n");
          return true;
        }
      }
    }

    // Check Write-After-Read (WAR): task j writes what task i reads
        for (auto ini : taskI.reads)
        {
          for (auto outj : taskJ.writes)
          {
            if (memoryAccessesConflict(ini, outj))
            {
              DHIR_DEPGRAPH_LOG(llvm::errs() << "    WAR dependency detected\n");
          return true;
        }
      }
    }

    return false;
  }

      void printDiGraph()
      {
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

      for (auto *dep : task.deps) {
        auto depNameAttr = dep->op->getAttrOfType<mlir::StringAttr>("name");
        std::string depName =
            depNameAttr ? depNameAttr.getValue().str() : "unnamed";

        llvm::errs() << "  \"" << depName << "_" << dep->repId << "\" -> \""
                     << name << "_" << task.repId << "\";\n";
      }
    }

    // Add subgraph clusters for each repId
    std::map<int64_t, std::vector<TaskOpInfo *>> repIdGroups;
    for (auto &task : tasks) {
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

      void schedule()
      {
        DHIR_DEPGRAPH_LOG(llvm::errs() << "-- Scheduling tasks using topological sort\n");

    std::map<TaskOpInfo *, int> inDegree;
    std::map<TaskOpInfo *, int> outDegree;
    std::set<TaskOpInfo *> scheduled;

    // Initialize in-degree and out-degree
    for (auto &task : tasks) {
      outDegree[&task] = 0;
      inDegree[&task] = task.deps.size();

      for (auto *dep : task.deps)
        outDegree[dep]++;
    }

    // Topological sort with level-by-level scheduling
    int level = 0;
    while (scheduled.size() < tasks.size()) {
      std::vector<TaskOpInfo *> currentLevel;

      // Find all tasks with in-degree 0 (ready to execute)
      for (TaskOpInfo &task : tasks) {
        if (inDegree[&task] == 0 && !scheduled.count(&task)) {
          currentLevel.push_back(&task);
        }
      }

      if (currentLevel.empty() && scheduled.size() < tasks.size()) {
        llvm::errs() << "ERROR: Cycle detected in dependency graph!\n";
        break;
      }

          if (depGraphDebugEnabled())
          {
            llvm::errs() << "Level " << level << ": " << currentLevel.size() << " tasks\n";

      // Print tasks in this level
      for (auto *t : currentLevel) {
        auto nameAttr = t->op->getAttrOfType<mlir::StringAttr>("name");
        std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";
        llvm::errs() << "  - Task " << name << " (repId=" << t->repId << ")\n";
      }
          }

      // Mark tasks as scheduled and update in-degrees
      for (auto *t : currentLevel) {
        scheduled.insert(t);

        // Decrease in-degree of dependent tasks
        for (auto &task : tasks) {
          if (std::find(task.deps.begin(), task.deps.end(), t) !=
              task.deps.end()) {
            inDegree[&task]--;
          }
        }
      }

      levelVector.push_back(currentLevel);
      level++;
    }

        DHIR_DEPGRAPH_LOG(llvm::errs() << "Scheduling complete: " << level << " levels\n");
  }
};

} // namespace dhir
} // namespace mlir