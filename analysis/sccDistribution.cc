#include "analysis/sccDistribution.h"

#include "analysis/accessDependence.h"
#include "analysis/shardPartition.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <vector>

namespace mlir::dhir {

namespace scc_detail {

struct DepGraph {
  std::vector<SmallVector<unsigned, 4>> adj;
  unsigned entry = 0;
};

struct DepNodeRef {
  const DepGraph *graph = nullptr;
  unsigned id = 0;
  bool operator==(const DepNodeRef &o) const {
    return graph == o.graph && id == o.id;
  }
  bool operator!=(const DepNodeRef &o) const { return !(*this == o); }
};

struct DepChildIter {
  const DepGraph *graph = nullptr;
  const unsigned *ptr = nullptr;
  using iterator_category = std::forward_iterator_tag;
  using value_type = DepNodeRef;
  using difference_type = std::ptrdiff_t;
  using pointer = const DepNodeRef *;
  using reference = DepNodeRef;
  DepNodeRef operator*() const { return {graph, *ptr}; }
  DepChildIter &operator++() {
    ++ptr;
    return *this;
  }
  DepChildIter operator++(int) {
    auto tmp = *this;
    ++ptr;
    return tmp;
  }
  bool operator==(const DepChildIter &o) const { return ptr == o.ptr; }
  bool operator!=(const DepChildIter &o) const { return ptr != o.ptr; }
};

} // namespace scc_detail

} // namespace mlir::dhir

namespace llvm {
template <> struct DenseMapInfo<mlir::dhir::scc_detail::DepNodeRef> {
  using Ref = mlir::dhir::scc_detail::DepNodeRef;
  static Ref getEmptyKey() { return {nullptr, ~0u}; }
  static Ref getTombstoneKey() { return {nullptr, ~0u - 1}; }
  static unsigned getHashValue(const Ref &r) {
    return DenseMapInfo<unsigned>::getHashValue(r.id);
  }
  static bool isEqual(const Ref &a, const Ref &b) { return a == b; }
};

template <> struct GraphTraits<mlir::dhir::scc_detail::DepGraph *> {
  using NodeRef = mlir::dhir::scc_detail::DepNodeRef;
  using ChildIteratorType = mlir::dhir::scc_detail::DepChildIter;
  static NodeRef getEntryNode(mlir::dhir::scc_detail::DepGraph *g) {
    return {g, g->entry};
  }
  static ChildIteratorType child_begin(NodeRef n) {
    return {n.graph, n.graph->adj[n.id].begin()};
  }
  static ChildIteratorType child_end(NodeRef n) {
    return {n.graph, n.graph->adj[n.id].end()};
  }
};
} // namespace llvm

namespace mlir::dhir {

SCCSplitPlan analyzeSCCDistribution(scf::ForOp loop,
                                    bool allowRuntimeDisjoint) {
  SCCSplitPlan plan;
  plan.loop = loop;
  auto refuse = [&](llvm::StringLiteral reason) {
    plan.proof = {ProofStatus::Unknown, reason};
    return plan;
  };
  if (!loop.getInductionVar().getType().isIndex() || loop.getUnsignedCmp() ||
      getConstantIntValue(loop.getStep()) != std::optional<int64_t>(1))
    return refuse("scc:unsupported-loop-header");

  SmallVector<Operation *> ops;
  DenseMap<Operation *, unsigned> opIndex;
  for (Operation &op : loop.getBody()->without_terminator()) {
    opIndex[&op] = ops.size();
    ops.push_back(&op);
  }
  if (ops.size() < 2)
    return refuse("scc:too-few-ops");
  unsigned n = ops.size();

  scc_detail::DepGraph graph;
  graph.entry = n;
  graph.adj.resize(n + 1);
  for (unsigned i = 0; i < n; ++i)
    graph.adj[n].push_back(i);

  auto addEdge = [&](unsigned from, unsigned to) {
    if (!llvm::is_contained(graph.adj[from], to))
      graph.adj[from].push_back(to);
  };

  auto ownerTopLevel = [&](Value v) -> Operation * {
    Operation *def = v.getDefiningOp();
    if (auto arg = dyn_cast<BlockArgument>(v))
      def = arg.getOwner()->getParentOp();
    while (def && def->getBlock() != loop.getBody())
      def = def->getParentOp();
    return def;
  };

  SmallVector<bool> usesIterArg(n, false);
  SmallVector<bool> usesIV(n, false);
  SmallVector<bool> selfCyclic(n, false);
  llvm::SmallPtrSet<Value, 8> iterArgs(loop.getRegionIterArgs().begin(),
                                       loop.getRegionIterArgs().end());

  // 1. SSA edges.
  for (unsigned i = 0; i < n; ++i) {
    ops[i]->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        if (operand == loop.getInductionVar())
          usesIV[i] = true;
        if (iterArgs.contains(operand))
          usesIterArg[i] = true;
        if (Operation *def = ownerTopLevel(operand)) {
          auto it = opIndex.find(def);
          if (it != opIndex.end() && it->second != i)
            addEdge(it->second, i);
        }
      }
    });
  }

  // 2. Iter-arg feedback edges.
  auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
  if (!yield)
    return refuse("scc:missing-yield");
  for (auto [r, yielded] : llvm::enumerate(yield.getOperands())) {
    Value carry = loop.getRegionIterArgs()[r];
    Operation *prodOp = ownerTopLevel(yielded);
    auto prodIt = prodOp ? opIndex.find(prodOp) : opIndex.end();
    for (unsigned i = 0; i < n; ++i) {
      bool readsCarry = false;
      ops[i]->walk([&](Operation *nested) {
        if (llvm::is_contained(nested->getOperands(), carry))
          readsCarry = true;
      });
      if (!readsCarry)
        continue;
      selfCyclic[i] = true;
      if (prodIt != opIndex.end()) {
        addEdge(i, prodIt->second);
        addEdge(prodIt->second, i);
      }
    }
  }

  // 3. Memory dependence edges.
  SmallVector<ScalarAccessSummary> summaries;
  unsigned totalAccesses = 0;
  for (Operation *op : ops) {
    auto &summary = summaries.emplace_back(summarizeScfAccesses(op));
    // An opaque op in the cyclic part might observe or modify memory in the
    // map. Keeping just that op cyclic does not preserve their relative order.
    if (!summary.proof.isProven())
      return refuse("scc:unknown-effect");
    totalAccesses += summary.accesses.size();
  }
  if (totalAccesses > 512)
    return refuse("scc:access-budget");

  AliasAnalysis aliases(loop->getParentOp());
  auto recordAlias = [&](Value a, Value b) -> bool {
    auto sep = disjointStorage(aliases, a, b);
    if (sep.isProven())
      return true;
    if (sep.status == ProofStatus::Disproven || !allowRuntimeDisjoint ||
        !supportsRuntimeDisjointMemRef(a, loop) ||
        !supportsRuntimeDisjointMemRef(b, loop))
      return false;
    auto pair = std::make_pair(a, b);
    auto rev = std::make_pair(b, a);
    if (!llvm::is_contained(plan.runtimeDisjoint, pair) &&
        !llvm::is_contained(plan.runtimeDisjoint, rev))
      plan.runtimeDisjoint.push_back(pair);
    return true;
  };

  for (unsigned i = 0; i < n; ++i) {
    for (unsigned j = i; j < n; ++j) {
      bool crossConflict = false;
      bool sameIterForward = false;
      for (const auto &a : summaries[i].accesses) {
        for (const auto &b : summaries[j].accesses) {
          if (!a.writes && !b.writes)
            continue;
          if (a.memref == b.memref) {
            auto mt = dyn_cast<MemRefType>(a.memref.getType());
            if (!mt || !mt.getLayout().isIdentity() ||
                !disjointIterationSlices(a.indices, b.indices,
                                         loop.getInductionVar())
                     .isProven())
              crossConflict = true;
            if (i < j && (a.writes || b.writes))
              sameIterForward = true;
          } else if (!recordAlias(a.memref, b.memref)) {
            crossConflict = true;
            if (i < j && a.writes)
              sameIterForward = true;
          }
        }
      }
      if (crossConflict) {
        if (i == j) {
          selfCyclic[i] = true;
        } else {
          addEdge(i, j);
          addEdge(j, i);
        }
      } else if (sameIterForward) {
        addEdge(i, j);
      }
    }
  }

  // 4. Compute SCCs and propagate cyclic taint forward.
  SmallVector<bool> isCyclic(n, false);
  for (auto scc = llvm::scc_begin(&graph); !scc.isAtEnd(); ++scc) {
    if (scc->size() == 1 && (*scc)[0].id == graph.entry)
      continue;
    bool cyclic = scc->size() > 1;
    for (auto ref : *scc)
      if (ref.id < n && (selfCyclic[ref.id] || usesIterArg[ref.id]))
        cyclic = true;
    if (cyclic)
      for (auto ref : *scc)
        if (ref.id < n)
          isCyclic[ref.id] = true;
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (unsigned u = 0; u < n; ++u) {
      if (!isCyclic[u])
        continue;
      for (unsigned v : graph.adj[u]) {
        if (v < n && !isCyclic[v]) {
          isCyclic[v] = true;
          changed = true;
        }
      }
    }
  }

  for (unsigned i = 0; i < n; ++i) {
    if (isCyclic[i])
      plan.cyclicOps.push_back(ops[i]);
    else
      plan.independentOps.push_back(ops[i]);
  }
  if (plan.cyclicOps.empty() || plan.independentOps.empty())
    return refuse("scc:no-mixed-acyclic-and-cyclic-work");

  SmallVector<ScalarAccess> mapAccesses;
  bool writesAny = false;
  bool hasSubstantialWork = false;
  bool anyIVDependent = false;
  llvm::SmallPtrSet<Operation *, 16> indepSet(plan.independentOps.begin(),
                                              plan.independentOps.end());
  for (unsigned i = 0; i < n; ++i) {
    if (isCyclic[i])
      continue;
    anyIVDependent |= usesIV[i];
    writesAny |= !summaries[i].writes.empty();
    for (auto &access : summaries[i].accesses)
      mapAccesses.push_back(std::move(access));
    ops[i]->walk([&](Operation *nested) {
      if (isa<scf::ForOp, scf::WhileOp>(nested))
        hasSubstantialWork = true;
    });
  }
  if ((!hasSubstantialWork && !writesAny) || !anyIVDependent)
    return refuse("scc:trivial-independent-slice");

  llvm::SetVector<Value> crossing;
  auto checkUser = [&](Value result, Operation *user) -> bool {
    Operation *topUser = user;
    while (topUser && topUser->getBlock() != loop.getBody())
      topUser = topUser->getParentOp();
    if (!topUser)
      return true;
    if (topUser == yield.getOperation() || !indepSet.contains(topUser)) {
      if (!result.getType().isIntOrIndexOrFloat())
        return false;
      crossing.insert(result);
    }
    return true;
  };
  for (Operation *op : plan.independentOps) {
    for (Value res : op->getResults()) {
      for (Operation *user : res.getUsers())
        if (!checkUser(res, user))
          return refuse("scc:non-scalar-crossing-value");
    }
  }
  // The map uses zero-based iteration ordinals. Existing writes must belong
  // to those exact ordinals, while newly materialized scalars always do.
  if (writesAny && (getConstantIntValue(loop.getLowerBound()) != 0 ||
                    !hasLocalShardAccesses(loop, mapAccesses)))
    return refuse("scc:unsupported-shard-output");
  if (!writesAny && crossing.empty())
    return refuse("scc:no-observable-independent-output");

  // A local vote only separates accesses in the split body. A different
  // descriptor read elsewhere in an enclosing loop can observe the map's
  // output on a later iteration, even when that read lexically precedes it.
  // Decline before fission if the schedule could not deliver that version.
  if (writesAny && allowRuntimeDisjoint) {
    Operation *outer = nullptr;
    for (auto *p = loop->getParentOp(); p; p = p->getParentOp())
      if (isa<LoopLikeOpInterface>(p))
        outer = p;
    if (outer) {
      auto effects = getEffectsRecursively(outer);
      if (!effects)
        return refuse("scc:unknown-enclosing-effect");
      for (const auto &access : mapAccesses) {
        if (!access.writes)
          continue;
        for (const auto &effect : *effects) {
          if (!isa<MemoryEffects::Read>(effect.getEffect()))
            continue;
          Value read = effect.getValue();
          if (read == access.memref)
            continue;
          if (read && definedOutsideScope(read, outer) &&
              definedOutsideScope(access.memref, outer) &&
              llvm::any_of(plan.runtimeDisjoint, [&](auto pair) {
                return pair == std::make_pair(access.memref, read) ||
                       pair == std::make_pair(read, access.memref);
              }))
            continue;
          if (!read || !isa<BaseMemRefType>(read.getType()) ||
              !disjointStorage(aliases, access.memref, read).isProven())
            return refuse("scc:unproved-loop-carried-delivery");
        }
      }
    }
  }

  plan.materializedValues = crossing.takeVector();
  plan.proof = {ProofStatus::Proven, "scc:acyclic-work-separated-from-cyclic"};
  return plan;
}

} // namespace mlir::dhir
