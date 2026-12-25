#pragma once

namespace mlir {
class Operation;
namespace dhir {
struct DependencyGraph;

Operation *nearestEnclosingSerialLoop(Operation *op);
// Prove a lexical predecessor cannot observe this version via a backedge.
bool precedesVersion(Operation *producer, Operation *observer);
bool inMutuallyExclusiveRankAgreedBranch(Operation *origin,
                                         Operation *candidate, Operation *scope,
                                         const DependencyGraph *graph);
} // namespace dhir
} // namespace mlir
