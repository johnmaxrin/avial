#ifndef DHIR_DEP_GRAPH_H
#define DHIR_DEP_GRAPH_H

#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/PassManager.h"

#include "includes/dhirDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "includes/dhirOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "analysis/accessProof.h"
#include "analysis/scheduleAlias.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "includes/utils.h"

#include <functional>
#include <limits>
#include <optional>

enum class TargetType
{
  CPU,
  GPU
};

struct TaskOpInfo
{
  mlir::Operation *op;
  llvm::SmallVector<mlir::Value> reads;
  llvm::SmallVector<mlir::Value> writes;
  llvm::SmallVector<mlir::Value> actualBuffer;

  llvm::SmallVector<mlir::Value> reduceTargets;
  llvm::SmallVector<TaskOpInfo *> deps;
  TargetType target;
  
  int64_t repId;  // Which replicate this task came from
  std::optional<int64_t> shardGroup;  // Present only on lowered replicate shards
  size_t emissionGroup;  // Consecutive tasks that can share one emission point

  bool isGPU() const { return target == TargetType::GPU; }
  bool isCPU() const { return target == TargetType::CPU; }
};

TargetType getTargetTypeFromAttr(mlir::Attribute attr)
{

  if (!attr)
    return TargetType::CPU;

  if (auto dltiAttr = mlir::dyn_cast<mlir::TargetDeviceSpecAttr>(attr))
  {
    if (auto gpucntAttr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(getDeviceAttribute(dltiAttr, "gpu_count"))) {
      return (gpucntAttr.getInt() > 0 ? TargetType::GPU : TargetType::CPU);
    }
  }

  return TargetType::CPU;
}


bool rangesOverlap(const std::vector<int64_t> &offset1, const std::vector<int64_t> &size1,
                   const std::vector<int64_t> &offset2, const std::vector<int64_t> &size2)
{
  if (offset1.size() != offset2.size() || size1.size() != size2.size())
    return true;

  for (size_t dim = 0; dim < offset1.size(); ++dim)
  {
    if (size1[dim] <= 0 || size2[dim] <= 0)
      return false;

    // Keep interval arithmetic from wrapping on extreme offsets.
    __int128 start1 = offset1[dim];
    __int128 end1 = start1 + static_cast<__int128>(size1[dim]);
    __int128 start2 = offset2[dim];
    __int128 end2 = start2 + static_cast<__int128>(size2[dim]);

    // No overlap in this dimension means no overall overlap
    if (end1 <= start2 || end2 <= start1)
      return false;
  }

  return true;
}

// Helper function to get base memref and range from a value
struct MemRefAccess
{
  mlir::Value baseMemRef;
  std::vector<int64_t> offsets;
  std::vector<int64_t> sizes;
  bool isSubview;
  bool rangeKnown;
};

MemRefAccess getMemRefAccess(mlir::Value val)
{
  MemRefAccess access;
  access.isSubview = false;
  access.rangeKnown = true;

  // Check if this is a subview
  if (auto defOp = val.getDefiningOp())
  {
    if (auto subviewOp = mlir::dyn_cast<mlir::memref::SubViewOp>(defOp))
    {
      access.isSubview = true;
      MemRefAccess source = getMemRefAccess(subviewOp.getSource());
      access.baseMemRef = source.baseMemRef;
      access.rangeKnown = source.rangeKnown;

      auto offsetsAttr = subviewOp.getStaticOffsets();
      auto sizesAttr = subviewOp.getStaticSizes();
      auto stridesAttr = subviewOp.getStaticStrides();

      // Only static, unit-stride, rank-preserving views can be compared
      // exactly.  Dynamic metadata is conservatively considered overlapping.
      if (offsetsAttr.size() != sizesAttr.size() ||
          offsetsAttr.size() != stridesAttr.size() ||
          (!source.offsets.empty() && source.offsets.size() != offsetsAttr.size()))
      {
        access.rangeKnown = false;
        return access;
      }

      for (unsigned i = 0; i < offsetsAttr.size(); ++i)
      {
        if (offsetsAttr[i] == mlir::ShapedType::kDynamic ||
            sizesAttr[i] == mlir::ShapedType::kDynamic ||
            stridesAttr[i] == mlir::ShapedType::kDynamic ||
            stridesAttr[i] != 1)
        {
          access.rangeKnown = false;
          return access;
        }

        int64_t baseOffset = source.offsets.empty() ? 0 : source.offsets[i];
        __int128 combinedOffset = static_cast<__int128>(baseOffset) + offsetsAttr[i];
        if (combinedOffset < std::numeric_limits<int64_t>::min() ||
            combinedOffset > std::numeric_limits<int64_t>::max())
        {
          access.rangeKnown = false;
          return access;
        }
        access.offsets.push_back(static_cast<int64_t>(combinedOffset));
        access.sizes.push_back(sizesAttr[i]);
      }

      if (!source.offsets.empty())
      {
        for (unsigned i = 0; i < access.sizes.size(); ++i)
        {
          if (access.offsets[i] < source.offsets[i] ||
              access.offsets[i] - source.offsets[i] > source.sizes[i] ||
              access.sizes[i] > source.sizes[i] - (access.offsets[i] - source.offsets[i]))
          {
            access.rangeKnown = false;
            return access;
          }
        }
      }
    }
    else if (auto viewOp = mlir::dyn_cast<mlir::ViewLikeOpInterface>(defOp))
    {
      // Casts, reshapes, reinterpret_casts, and other view-like operations
      // alias their source.  Their exact range/layout is not represented by
      // the subview-only interval model below, so keep the common base but
      // conservatively report an unknown range.
      MemRefAccess source = getMemRefAccess(viewOp.getViewSource());
      access.baseMemRef = source.baseMemRef;
      access.isSubview = true;
      access.rangeKnown = false;
    }
    else
    {
      // Not a subview, just a regular memref
      access.baseMemRef = val;
    }
  }
  else
  {
    // Block argument or other source
    access.baseMemRef = val;
  }

  return access;
}

enum class ConflictKind
{
  None,
  GuardedMayAlias,
  Hard
};

// Classifies memory conflict; returns GuardedMayAlias when unresolved MayAlias
// pairs can be checked via a rank-agreed guard.
inline ConflictKind classifyMemoryAccessConflict(
    mlir::Value val1, mlir::Value val2, mlir::AliasAnalysis *aliases = nullptr,
    bool allowGuardedMayAlias = false,
    llvm::SmallVectorImpl<std::pair<mlir::Value, mlir::Value>> *guardPairs =
        nullptr)
{
  MemRefAccess access1 = getMemRefAccess(val1);
  MemRefAccess access2 = getMemRefAccess(val2);

  if (access1.baseMemRef != access2.baseMemRef)
  {
    if (!aliases)
      return ConflictKind::Hard;
    auto sep = mlir::dhir::disjointStorage(*aliases, access1.baseMemRef,
                                           access2.baseMemRef);
    if (sep.isProven())
      return ConflictKind::None;
    if (sep.status == mlir::dhir::ProofStatus::Disproven ||
        !allowGuardedMayAlias ||
        !mlir::dhir::isSameOrSafeViewOf(val1, access1.baseMemRef) ||
        !mlir::dhir::isSameOrSafeViewOf(val2, access2.baseMemRef) ||
        !mlir::dhir::supportsRuntimeDisjointLayout(access1.baseMemRef) ||
        !mlir::dhir::supportsRuntimeDisjointLayout(access2.baseMemRef))
      return ConflictKind::Hard;
    if (guardPairs)
      guardPairs->emplace_back(access1.baseMemRef, access2.baseMemRef);
    return ConflictKind::GuardedMayAlias;
  }

  if (!access1.isSubview && !access2.isSubview)
    return ConflictKind::Hard;
  if (!access1.isSubview || !access2.isSubview)
    return ConflictKind::Hard;
  if (!access1.rangeKnown || !access2.rangeKnown)
    return ConflictKind::Hard;

  return rangesOverlap(access1.offsets, access1.sizes,
                       access2.offsets, access2.sizes)
             ? ConflictKind::Hard
             : ConflictKind::None;
}

inline bool memoryAccessesConflict(
    mlir::Value val1, mlir::Value val2, mlir::AliasAnalysis *aliases = nullptr)
{
  return classifyMemoryAccessConflict(val1, val2, aliases) !=
         ConflictKind::None;
}



namespace mlir
{
  namespace dhir
  {

    struct EmissionGroupPlan
    {
      std::vector<size_t> optimisticLevels;
      std::vector<std::vector<TaskOpInfo *>> conservativeLevels;
      llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> guardPairs;
    };

    struct DependencyGraph
    {
      std::vector<TaskOpInfo> tasks;
      std::vector<mlir::memref::AllocaOp> allocs;
      std::vector<std::vector<TaskOpInfo *>> levelVector;
      std::vector<llvm::SmallVector<TaskOpInfo *>> strictDeps;
      llvm::DenseMap<size_t, llvm::SmallVector<std::pair<mlir::Value, mlir::Value>>>
          groupGuardPairs;
      llvm::DenseMap<size_t, EmissionGroupPlan> guardedGroups;

      void build(dhir::ScheduleOp schedule, bool allowGuardedMayAlias = false)
      {
        llvm::errs() << "-- Building task dependency graph\n";

        tasks.clear();
        allocs.clear();
        levelVector.clear();
        strictDeps.clear();
        groupGuardPairs.clear();
        guardedGroups.clear();

        llvm::DenseMap<mlir::Operation *, size_t> taskEmissionGroups;
        size_t nextEmissionGroup = 0;

        auto isSetup = [](mlir::Operation *op) {
          return mlir::isMemoryEffectFree(op) ||
                 mlir::isa<mlir::memref::AllocOp, mlir::memref::AllocaOp>(op);
        };

        std::function<void(mlir::Block &)> assignEmissionGroups =
            [&](mlir::Block &body) {
          std::optional<size_t> activeGroup;

          for (mlir::Operation &bodyOp : body)
          {
            if (mlir::isa<mlir::dhir::YieldOp, mlir::scf::YieldOp>(bodyOp) ||
                isSetup(&bodyOp))
              continue;

            if (mlir::isa<mlir::dhir::TaskOp>(bodyOp))
            {
              if (!activeGroup)
                activeGroup = nextEmissionGroup++;
              taskEmissionGroups[&bodyOp] = *activeGroup;
              continue;
            }

            bool wrapsTasks = false;
            bodyOp.walk([&](mlir::dhir::TaskOp) { wrapsTasks = true; });
            if (wrapsTasks && bodyOp.getNumRegions() != 0)
            {
              activeGroup.reset();
              for (mlir::Region &region : bodyOp.getRegions())
                for (mlir::Block &nestedBlock : region)
                  assignEmissionGroups(nestedBlock);
              activeGroup.reset();
              continue;
            }

            // Serial work and region boundaries are ordering barriers.
            activeGroup.reset();
          }
        };

        assignEmissionGroups(schedule.getBody().front());

        // Collect allocations
        for (memref::AllocaOp alloc : schedule.getBody().getOps<memref::AllocaOp>())
        {
          if (alloc->getParentOp() == schedule)
            allocs.push_back(alloc);
        }

        // Collect all tasks (they may be inside a loop)
        schedule.getBody().walk([&](TaskOp task) {
          TaskOpInfo info;
          info.target = getTargetTypeFromAttr(task->getAttr("target"));
          info.op = task.getOperation();
          auto groupIt = taskEmissionGroups.find(task.getOperation());
          if (groupIt == taskEmissionGroups.end())
            llvm::report_fatal_error(
                "Task is nested in control flow unsupported by DHIR-to-MPI");
          info.emissionGroup = groupIt->second;
          
          // Get repId
          auto repIdAttr = task->getAttrOfType<mlir::IntegerAttr>("repId");
          info.repId = repIdAttr ? repIdAttr.getInt() : -1;
          if (auto shardGroupAttr = task->getAttrOfType<mlir::IntegerAttr>("shardGroup"))
            info.shardGroup = shardGroupAttr.getInt();
          
          // Get inputs and outputs
          for (auto in : task.getInputs())
            info.reads.push_back(in);

          for (auto out : task.getOutputs())
            info.writes.push_back(out);

          for (auto actual : task.getActualBuffer())
            info.actualBuffer.push_back(actual);

          // The partialReduce combine seeds from and accumulates into the
          // task's *actual* output buffer, which never appears in
          // getOutputs()/getInputs() — so a producer that wrote it earlier
          // shows no conflict and lands in the same level, racing its
          // not-yet-gathered writes.  Track these buffers (reduceTargets) as
          // read+write for the dependency check; keep reads/writes/actualBuffer
          // untouched since downstream code requires them aligned with the
          // getInputs()/getOutputs()/getActualBuffer() lists.
          if (auto reduceAttr =
                  task->getAttrOfType<mlir::DenseI64ArrayAttr>("partialReduce"))
          {
            auto actuals = task.getActualBuffer();
            for (int64_t idx : reduceAttr.asArrayRef())
              if (idx >= 0 && idx < (int64_t)actuals.size())
                info.reduceTargets.push_back(actuals[idx]);
          }

          tasks.push_back(std::move(info));
        });
        
        llvm::errs() << "Collected " << tasks.size() << " tasks\n";

        // Build the dependency graph
        buildDependencies(schedule, allowGuardedMayAlias);
      }
      
      void buildDependencies(dhir::ScheduleOp schedule,
                             bool allowGuardedMayAlias)
      {
        llvm::errs() << "-- Analyzing task dependencies\n";
        mlir::AliasAnalysis aliases(schedule);
        aliases.addAnalysisImplementation(
            mlir::dhir::ScheduleAllocationAliasAnalysis(schedule));
        strictDeps.assign(tasks.size(), {});

        auto appendUniquePair = [](llvm::SmallVectorImpl<std::pair<mlir::Value, mlir::Value>> &dst,
                                   mlir::Value a, mlir::Value b) {
          for (auto [x, y] : dst)
            if ((x == a && y == b) || (x == b && y == a))
              return;
          dst.emplace_back(a, b);
        };
        
        for (size_t i = 0; i < tasks.size(); ++i)
        {
          for (size_t j = i + 1; j < tasks.size(); ++j)
          {
            ConflictKind conflict = ConflictKind::None;
            llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> pairGuards;
            
            int64_t repIdI = tasks[i].repId;
            int64_t repIdJ = tasks[j].repId;

            llvm::errs() << "\nChecking dependency: Task " << i << " (repId=" << repIdI 
                         << ") -> Task " << j << " (repId=" << repIdJ << ")\n";

            // Tasks in different program-order groups cannot share a level;
            // this covers sibling loops, tasks before/after a loop, and serial
            // work between otherwise independent replicates.
            if (tasks[i].emissionGroup != tasks[j].emissionGroup)
            {
              conflict = ConflictKind::Hard;
              llvm::errs() << "  Different emission groups - preserve program order\n";
            }
            else if (tasks[i].shardGroup && tasks[j].shardGroup &&
                     tasks[i].shardGroup == tasks[j].shardGroup)
            {
              llvm::errs() << "  Same shard group - no dependency (parallel shards)\n";
              continue;
            }
            else
            {
              conflict = checkMemoryDependency(
                  tasks[i], tasks[j], aliases, allowGuardedMayAlias,
                  &pairGuards);
              if (conflict != ConflictKind::None)
                llvm::errs() << (conflict == ConflictKind::GuardedMayAlias
                                     ? "  Guarded MayAlias dependency detected\n"
                                     : "  Memory dependency detected\n");
            }

            if (conflict != ConflictKind::None)
            {
              strictDeps[j].push_back(&tasks[i]);
              if (conflict == ConflictKind::Hard)
                tasks[j].deps.push_back(&tasks[i]);
              else
              {
                auto &dst = groupGuardPairs[tasks[i].emissionGroup];
                for (auto [a, b] : pairGuards)
                  appendUniquePair(dst, a, b);
              }
              
              auto nameAttrI = tasks[i].op->getAttrOfType<mlir::StringAttr>("name");
              auto nameAttrJ = tasks[j].op->getAttrOfType<mlir::StringAttr>("name");
              std::string nameI = nameAttrI ? nameAttrI.getValue().str() : "unnamed";
              std::string nameJ = nameAttrJ ? nameAttrJ.getValue().str() : "unnamed";
              
              llvm::errs() << "  ✓ Dependency: " << nameI << " (repId=" << repIdI 
                           << ") -> " << nameJ << " (repId=" << repIdJ << ")\n";
            }
          }
        }
      }
      
      ConflictKind checkMemoryDependency(
          TaskOpInfo &taskI, TaskOpInfo &taskJ, mlir::AliasAnalysis &aliases,
          bool allowGuardedMayAlias,
          llvm::SmallVectorImpl<std::pair<mlir::Value, mlir::Value>> *guardPairs)
      {
        bool sawGuarded = false;
        auto record = [&](mlir::Value v1, mlir::Value v2,
                          const char *label) -> bool {
          ConflictKind kind = classifyMemoryAccessConflict(
              v1, v2, &aliases, allowGuardedMayAlias, guardPairs);
          if (kind == ConflictKind::Hard) {
            llvm::errs() << "    " << label << " dependency detected\n";
            return true;
          }
          if (kind == ConflictKind::GuardedMayAlias)
            sawGuarded = true;
          return false;
        };

        for (auto outi : taskI.writes)
          for (auto inj : taskJ.reads)
            if (record(outi, inj, "RAW"))
              return ConflictKind::Hard;

        for (auto outi : taskI.writes)
          for (auto outj : taskJ.writes)
            if (record(outi, outj, "WAW"))
              return ConflictKind::Hard;

        for (auto ini : taskI.reads)
          for (auto outj : taskJ.writes)
            if (record(ini, outj, "WAR"))
              return ConflictKind::Hard;

        // partialReduce combines read and write their actual output buffers.
        auto conflictsAny = [&](mlir::Value v,
                                llvm::ArrayRef<mlir::Value> group) {
          for (auto other : group)
            if (record(v, other, "reduction-target"))
              return true;
          return false;
        };
        for (auto ri : taskI.reduceTargets)
          if (conflictsAny(ri, taskJ.writes) ||
              conflictsAny(ri, taskJ.reads) ||
              conflictsAny(ri, taskJ.reduceTargets))
            return ConflictKind::Hard;
        for (auto rj : taskJ.reduceTargets)
          if (conflictsAny(rj, taskI.writes) || conflictsAny(rj, taskI.reads))
            return ConflictKind::Hard;

        return sawGuarded ? ConflictKind::GuardedMayAlias : ConflictKind::None;
      }

      void printDiGraph()
      {
        llvm::errs() << "\n-- Task Dependency Graph (DOT format) --\n";
        llvm::errs() << "digraph TaskGraph {\n";
        llvm::errs() << "  rankdir=LR;\n";
        llvm::errs() << "  node [shape=box];\n";
        
        // Add node labels with repId information
        for (auto &task : tasks)
        {
          auto nameAttr = task.op->getAttrOfType<mlir::StringAttr>("name");
          std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";
          
          std::string label = name + "\\nrepId=" + std::to_string(task.repId);
          std::string color = task.isGPU() ? "lightblue" : "lightgray";
          
          llvm::errs() << "  \"" << name << "_" << task.repId << "\" [label=\"" 
                       << label << "\", style=filled, fillcolor=" << color << "];\n";
        }
        
        llvm::errs() << "\n";
        
        // Add edges for dependencies
        for (auto &task : tasks)
        {
          auto nameAttr = task.op->getAttrOfType<mlir::StringAttr>("name");
          std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";

          for (auto *dep : task.deps)
          {
            auto depNameAttr = dep->op->getAttrOfType<mlir::StringAttr>("name");
            std::string depName = depNameAttr ? depNameAttr.getValue().str() : "unnamed";
            
            llvm::errs() << "  \"" << depName << "_" << dep->repId << "\" -> \"" 
                         << name << "_" << task.repId << "\";\n";
          }
        }
        
        // Add subgraph clusters for each repId
        std::map<int64_t, std::vector<TaskOpInfo*>> repIdGroups;
        for (auto &task : tasks)
        {
          repIdGroups[task.repId].push_back(&task);
        }
        
        llvm::errs() << "\n  // Replicate groups\n";
        for (auto &[repId, taskList] : repIdGroups)
        {
          llvm::errs() << "  subgraph cluster_rep" << repId << " {\n";
          llvm::errs() << "    label=\"Replicate " << repId << "\";\n";
          llvm::errs() << "    style=dashed;\n";
          
          for (auto *task : taskList)
          {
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
        llvm::errs() << "-- Scheduling tasks using topological sort\n";
        
        std::map<TaskOpInfo *, int> inDegree;
        std::map<TaskOpInfo *, int> outDegree;
        std::set<TaskOpInfo *> scheduled;

        // Initialize in-degree and out-degree
        for (auto &task : tasks)
        {
          outDegree[&task] = 0;
          inDegree[&task] = task.deps.size();
          
          for (auto *dep : task.deps)
            outDegree[dep]++;
        }

        // Topological sort with level-by-level scheduling
        int level = 0;
        while (scheduled.size() < tasks.size())
        {
          std::vector<TaskOpInfo *> currentLevel;

          // Find all tasks with in-degree 0 (ready to execute)
          for (TaskOpInfo &task : tasks)
          {
            if (inDegree[&task] == 0 && !scheduled.count(&task))
            {
              currentLevel.push_back(&task);
            }
          }

          if (currentLevel.empty() && scheduled.size() < tasks.size())
          {
            llvm::errs() << "ERROR: Cycle detected in dependency graph!\n";
            break;
          }

          llvm::errs() << "Level " << level << ": " << currentLevel.size() << " tasks\n";
          
          // Print tasks in this level
          for (auto *t : currentLevel)
          {
            auto nameAttr = t->op->getAttrOfType<mlir::StringAttr>("name");
            std::string name = nameAttr ? nameAttr.getValue().str() : "unnamed";
            llvm::errs() << "  - Task " << name << " (repId=" << t->repId << ")\n";
          }

          // Mark tasks as scheduled and update in-degrees
          for (auto *t : currentLevel)
          {
            scheduled.insert(t);
            
            // Decrease in-degree of dependent tasks
            for (auto &task : tasks)
            {
              if (std::find(task.deps.begin(), task.deps.end(), t) != task.deps.end())
              {
                inDegree[&task]--;
              }
            }
          }

          levelVector.push_back(currentLevel);
          level++;
        }

        // Build conservative fallback schedules for emission groups with guarded edges;
        // emit a guard only when it exposes additional parallel levels.
        for (auto &[group, pairs] : groupGuardPairs)
        {
          if (pairs.empty())
            continue;
          std::vector<size_t> optLevelIds;
          llvm::DenseSet<TaskOpInfo *> groupSet;
          for (size_t li = 0; li < levelVector.size(); ++li)
          {
            if (!levelVector[li].empty() &&
                levelVector[li][0]->emissionGroup == group)
            {
              optLevelIds.push_back(li);
              for (TaskOpInfo *t : levelVector[li])
                groupSet.insert(t);
            }
          }
          if (optLevelIds.empty())
            continue;

          std::vector<TaskOpInfo *> groupTasks;
          for (auto &task : tasks)
            if (groupSet.count(&task))
              groupTasks.push_back(&task);

          std::map<TaskOpInfo *, int> gInDegree;
          std::set<TaskOpInfo *> gScheduled;
          for (size_t idx = 0; idx < tasks.size(); ++idx)
          {
            if (!groupSet.count(&tasks[idx]))
              continue;
            int deg = 0;
            for (TaskOpInfo *dep : strictDeps[idx])
              if (groupSet.count(dep))
                ++deg;
            gInDegree[&tasks[idx]] = deg;
          }
          std::vector<std::vector<TaskOpInfo *>> consLevels;
          while (gScheduled.size() < groupTasks.size())
          {
            std::vector<TaskOpInfo *> cur;
            for (TaskOpInfo *t : groupTasks)
              if (gInDegree[t] == 0 && !gScheduled.count(t))
                cur.push_back(t);
            if (cur.empty())
              break;
            for (TaskOpInfo *t : cur)
            {
              gScheduled.insert(t);
              for (size_t idx = 0; idx < tasks.size(); ++idx)
              {
                if (!groupSet.count(&tasks[idx]) || gScheduled.count(&tasks[idx]))
                  continue;
                if (std::find(strictDeps[idx].begin(), strictDeps[idx].end(), t) !=
                    strictDeps[idx].end())
                  --gInDegree[&tasks[idx]];
              }
            }
            consLevels.push_back(std::move(cur));
          }

          bool same = (consLevels.size() == optLevelIds.size());
          if (same)
          {
            for (size_t k = 0; k < consLevels.size() && same; ++k)
            {
              const auto &optLvl = levelVector[optLevelIds[k]];
              if (consLevels[k].size() != optLvl.size())
              {
                same = false;
                break;
              }
              llvm::DenseSet<TaskOpInfo *> optSet(optLvl.begin(), optLvl.end());
              for (TaskOpInfo *t : consLevels[k])
                if (!optSet.count(t))
                {
                  same = false;
                  break;
                }
            }
          }
          if (!same)
          {
            EmissionGroupPlan plan;
            plan.optimisticLevels = std::move(optLevelIds);
            plan.conservativeLevels = std::move(consLevels);
            plan.guardPairs = pairs;
            guardedGroups[group] = std::move(plan);
          }
        }
        
        llvm::errs() << "Scheduling complete: " << level << " levels\n";
      }
    };

  }
}

#endif // DHIR_DEP_GRAPH_H
