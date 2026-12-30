#pragma once

#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir {
class Operation;
class AliasAnalysis;
namespace dhir {
using GuardPairs = SmallVector<std::pair<Value, Value>>;

// Evidence belongs to a specific guard and the current revision of its SSA
// operands. The pre-task planners and schedulers use the same lexical rules.
class ScheduleGuards {
  DenseMap<Operation *, GuardPairs> pairs;

public:
  void index(Operation *guard);
  void indexAncestors(Operation *origin);
  bool contains(Operation *op) const { return pairs.contains(op); }
  bool provesDisjoint(Operation *origin, Value lhs, Value rhs) const;
  // Also accept independent storage when both accesses stay in their bases.
  bool provesSeparated(AliasAnalysis &aliases, Operation *origin, Value lhs,
                       Value rhs) const;
};

Operation *nearestEnclosingSerialLoop(Operation *op);
// Prove a lexical predecessor cannot observe this version via a backedge.
bool precedesVersion(Operation *producer, Operation *observer);
bool inMutuallyExclusiveRankAgreedBranch(Operation *origin,
                                         Operation *candidate, Operation *scope,
                                         const ScheduleGuards &guards);
} // namespace dhir
} // namespace mlir
