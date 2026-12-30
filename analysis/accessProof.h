#pragma once

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/IR/OpDefinition.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>

namespace mlir::dhir {

// Unknown is not a negative proof; elide transfers or reorder only on Proven.
enum class ProofStatus { Proven, Disproven, Unknown };

struct AccessProof {
  ProofStatus status;
  llvm::StringLiteral reason;
  bool isProven() const { return status == ProofStatus::Proven; }
};

void registerAccessProofInterfaces(DialectRegistry &registry);

bool definedOutsideScope(Value value, Operation *scope);
bool supportsRuntimeDisjointLayout(Value value);
bool supportsRuntimeDisjointMemRef(Value value, Operation *scope);

// Stateless: ValueBounds constraints are invalidated by IR mutation.
AccessProof equalIndexExpressions(OpFoldResult lhs, OpFoldResult rhs);

// Compare an extent with the length of an ordered half-open interval.
// The caller proves endpoint order and in-bounds storage separately.
bool matchesIntervalSize(OpFoldResult size, OpFoldResult start,
                         OpFoldResult end);
bool matchesDimension(OpFoldResult size, Value buffer, int64_t dim);

// Proves index == iv + c modulo the target index width. Signed index casts
// through narrower integers require a proof for each intermediate value.
std::optional<int64_t> constantIVOffset(Value index, Value iv);

// Prove the neighbor predicate holds throughout [1, upper - 1).
bool provesInteriorNeighbor(Value condition, Value iv, int64_t delta);

// Checks storage disjointness; MayAlias remains Unknown.
AccessProof disjointStorage(AliasAnalysis &analysis, Value lhs, Value rhs);

// Element coordinates relative to one stable aligned pointer. Nonnegative
// offsets, positive strides and representable half-open spans are required.
struct StaticViewLayout {
  Value base;
  int64_t offset;
  SmallVector<int64_t> shape, strides;

  // A bounding interval for the whole view or a nonempty in-bounds slice.
  std::pair<int64_t, int64_t> span(int64_t dim = -1, int64_t start = 0,
                                   int64_t end = 0) const;
};
std::optional<StaticViewLayout> getStaticViewLayout(Value view);

// Only use a common coordinate system. On a loop backedge its origin must
// also be defined outside that loop.
bool disjointStaticSubviews(Value lhs, Value rhs,
                            Operation *backedge = nullptr);

// Also recognizes ordered dynamic cuts of the same identity-layout view.
bool disjointSubviews(Value lhs, Value rhs, Operation *backedge = nullptr);

// Compares direct, rank-preserving, unit-stride subviews of the same SSA
// source.
AccessProof shardRegionContains(Value owned, Value needed,
                                bool requireEqual = false);

// Rank-preserving slab in source coordinates covering full extents on other
// dims.
struct SlabRegion {
  Value view, base;
  int64_t axis;
  OpFoldResult offset, extent;
};

std::optional<SlabRegion> getSlabRegion(Value view, int64_t axis);

// The conditions implied by a true scalar i1 conjunction.
SmallVector<Value> positiveConjuncts(Value condition);

// If supplied, the caller has established 0 <= iv < checkedDomainEnd.
FailureOr<int64_t> accessDisplacement(Operation *op, int64_t axis, Value iv,
                                      OpFoldResult origin,
                                      OpFoldResult checkedDomainEnd = {});

// Recognizes one step that preserves the source element coordinates or
// selects a subset of them. Shape reassociation and permutation preserve
// the set of elements. Reinterpretations of the backing allocation do not.
bool isContainedView(Operation *op);

// Walks view ops that strictly stay inside their source's byte footprint.
// Excludes ReinterpretCastOp and ReshapeOp, which can alter bounds/offset.
bool isSameOrSafeViewOf(Value view, Value guarded);

} // namespace mlir::dhir
