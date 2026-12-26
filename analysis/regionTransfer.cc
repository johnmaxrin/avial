#include "analysis/regionTransfer.h"
#include "analysis/accessProof.h"
#include "includes/memrefLayout.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace {
// An MPI count may be zero even if an earlier size is huge. Never compute
// a product in signed host arithmetic until its range has been checked.
std::optional<int64_t> countElements(ArrayRef<int64_t> sizes) {
  if (llvm::is_contained(sizes, 0))
    return 0;
  int64_t count = 1;
  for (auto size : sizes) {
    if (size < 0 || size > INT32_MAX / count)
      return std::nullopt;
    count *= size;
  }
  return count;
}

LogicalResult checkTransport(Location loc, MemRefType type) {
  if (type.hasStaticShape() && !countElements(type.getShape()))
    return emitError(loc) << "MPI transfer of " << type
                          << ", which has more elements than an MPI count "
                             "(int32) can hold";
  if (getContiguity(type) == Contiguity::NonContiguous)
    return emitError(loc) << "MPI transfer of a non-contiguous memref is not "
                             "supported: "
                          << type;
  return success();
}

bool staticBox(memref::SubViewOp sub) {
  return sub && sub.getType().getRank() == sub.getSourceType().getRank() &&
         llvm::all_of(sub.getStaticStrides(), [](auto s) { return s == 1; }) &&
         llvm::all_of(sub.getStaticOffsets(), [](auto v) { return v >= 0; }) &&
         llvm::all_of(sub.getStaticSizes(), [](auto v) { return v > 0; }) &&
         countElements(sub.getStaticSizes());
}

MemRefType boxType(Value base, ArrayRef<int64_t> offsets,
                   ArrayRef<int64_t> sizes) {
  SmallVector<int64_t> strides(sizes.size(), 1);
  return memref::SubViewOp::inferResultType(cast<MemRefType>(base.getType()),
                                            offsets, sizes, strides);
}

// Require adjacent rectangles on one axis and a single contiguous union.
// A dynamic parent stride cannot turn two individually dense rows into an
// unconditional contiguous transfer. Preserve their individual sends.
bool appendBox(RegionTransfer &plan, memref::SubViewOp sub) {
  auto sizes = plan.sizes;
  std::optional<size_t> axis;
  for (auto [d, size] : llvm::enumerate(sizes)) {
    int64_t next = sub.getStaticSizes()[d];
    int64_t offset = sub.getStaticOffsets()[d];
    if (offset == plan.offsets[d] && size == next)
      continue;
    if (axis || offset - plan.offsets[d] != size || size > INT32_MAX - next)
      return false;
    sizes[d] += next;
    axis = d;
  }
  if (!axis || !countElements(sizes))
    return false;
  // In row-major order, if an earlier axis varies the two contributions
  // interleave. A counts table cannot encode such a transfer.
  if (llvm::any_of(ArrayRef(sizes).take_front(*axis),
                   [](int64_t size) { return size != 1; }))
    return false;
  auto merged = getContiguity(boxType(plan.base, plan.offsets, sizes));
  if (merged == Contiguity::NonContiguous ||
      (merged == Contiguity::Unknown &&
       getContiguity(boxType(plan.base, plan.offsets, plan.sizes)) ==
           Contiguity::Contiguous &&
       getContiguity(sub.getType()) == Contiguity::Contiguous))
    return false;
  plan.sizes = std::move(sizes);
  return true;
}

// A dynamic cross-section can be sent as rows only when all of it is
// covered, from the first row to the last. Each possibly distinct SSA size
// must denote the corresponding dimension of this exact destination.
bool planRows(RegionTransfer &plan, ArrayRef<TaskOutputRegion> regions,
              ArrayRef<unsigned> ids, int numNodes) {
  auto type = cast<MemRefType>(plan.base.getType());
  if (ids.size() < 2 || !regions[ids.front()].toAllNodes || !type.getRank() ||
      type.isDynamicDim(0) || type.hasStaticShape() ||
      getContiguity(type) != Contiguity::Contiguous)
    return false;
  int64_t end = 0;
  int last = -1;
  plan.counts.assign(numNodes, 0);
  for (unsigned id : ids) {
    const auto &part = regions[id];
    if (part.node <= last || part.node >= numNodes)
      return false;
    auto slab = dhir::getSlabRegion(part.buffer, 0);
    if (!slab || slab->base != plan.base ||
        getConstantIntValue(slab->offset) != end)
      return false;
    auto rows = getConstantIntValue(slab->extent);
    if (!rows || *rows < 0 || *rows > type.getDimSize(0) - end)
      return false;
    plan.counts[part.node] = *rows;
    end += *rows;
    last = part.node;
  }
  if (end != type.getDimSize(0))
    return false;
  plan.protocol = RegionTransfer::AllgatherRows;
  plan.sources.assign(ids);
  return true;
}

using Key = std::pair<Value, std::pair<int, unsigned>>;
Key exactKey(const TaskOutputRegion &r) {
  return {r.buffer, {r.node, r.toAllNodes}};
}
} // namespace

std::vector<RegionTransfer>
planRegionExchange(ArrayRef<TaskOutputRegion> regions, int numNodes) {
  std::vector<RegionTransfer> result;
  if (numNodes <= 1)
    return result;
  // All contributions here have the same deadline and path and are
  // independent. Repeated requests for the same view and owner need one
  // publication. No task or group label can authorize dropping a writer.
  llvm::DenseSet<Key> seen;
  llvm::MapVector<std::pair<Value, unsigned>, SmallVector<unsigned>> buckets;
  for (auto [i, region] : llvm::enumerate(regions)) {
    if (!seen.insert(exactKey(region)).second)
      continue;
    auto sub = region.buffer.getDefiningOp<memref::SubViewOp>();
    Value base = sub ? sub.getSource() : region.buffer;
    buckets[{base, region.toAllNodes}].push_back(i);
  }
  for (const auto &[key, indices] : buckets) {
    ArrayRef<unsigned> ids(indices);
    RegionTransfer rows{};
    rows.base = key.first;
    rows.buffer = regions[ids.front()].buffer;
    rows.node = regions[ids.front()].node;
    if (planRows(rows, regions, ids, numNodes)) {
      result.push_back(std::move(rows));
      continue;
    }
    while (!ids.empty()) {
      const auto &first = regions[ids.front()];
      RegionTransfer plan{};
      plan.buffer = first.buffer;
      plan.node = first.node;
      plan.protocol =
          first.toAllNodes ? RegionTransfer::Broadcast : RegionTransfer::ToRoot;
      plan.sources.push_back(ids.front());
      ids = ids.drop_front();
      auto view = first.buffer.getDefiningOp<memref::SubViewOp>();
      if (staticBox(view) && first.node >= 0 && first.node < numNodes) {
        plan.base = view.getSource();
        plan.offsets.assign(view.getStaticOffsets());
        plan.sizes.assign(view.getStaticSizes());
        int last = first.node;
        while (!ids.empty()) {
          const auto &next = regions[ids.front()];
          auto sub = next.buffer.getDefiningOp<memref::SubViewOp>();
          if (next.node < last || next.node >= numNodes || !staticBox(sub) ||
              sub.getSource() != plan.base || !appendBox(plan, sub))
            break;
          if (plan.counts.empty()) {
            plan.counts.assign(numNodes, 0);
            plan.counts[first.node] = *countElements(view.getStaticSizes());
          }
          plan.counts[next.node] += *countElements(sub.getStaticSizes());
          last = next.node;
          plan.sources.push_back(ids.front());
          ids = ids.drop_front();
        }
        if (plan.sources.size() == 1) {
          plan.base = {};
          plan.offsets.clear();
          plan.sizes.clear();
        } else if (last == first.node)
          plan.counts.clear();
        else
          plan.protocol = first.toAllNodes ? RegionTransfer::Allgather
                                           : RegionTransfer::Gather;
      }
      if (plan.protocol != RegionTransfer::ToRoot || plan.node != 0)
        result.push_back(std::move(plan));
    }
  }
  return result;
}

LogicalResult verifyRegionExchange(Location loc,
                                   ArrayRef<TaskOutputRegion> regions,
                                   int numNodes,
                                   ArrayRef<RegionTransfer> transfers) {
  if (numNodes <= 0)
    return emitError(loc, "exchange requires a nonempty topology");
  for (auto region : regions)
    if (!region.buffer || !isa<MemRefType>(region.buffer.getType()) ||
        region.node < 0 || region.node >= numNodes)
      return emitError(loc, "invalid exchange view or logical node");
  llvm::DenseSet<Key> supplied;
  for (const auto &plan : transfers) {
    if (numNodes == 1 || plan.sources.empty() ||
        plan.sources.front() >= regions.size())
      return emitError(loc, "exchange has no valid contributor");
    const auto &first = regions[plan.sources.front()];
    if (first.buffer != plan.buffer || first.node != plan.node)
      return emitError(loc, "exchange source binding mismatch");
    bool rows = plan.protocol == RegionTransfer::AllgatherRows;
    bool assembled = plan.sources.size() > 1;
    if (assembled != bool(plan.base) || (rows && !assembled) ||
        ((!assembled || rows) &&
         (!plan.offsets.empty() || !plan.sizes.empty())))
      return emitError(loc, "exchange has inconsistent view descriptors");
    auto type = cast<MemRefType>(first.buffer.getType());
    int64_t extent = 0;
    if (assembled) {
      auto baseType = dyn_cast<MemRefType>(plan.base.getType());
      if (!baseType || !baseType.getRank())
        return emitError(loc, "exchange missing a positive-rank assembly base");
      if (rows) {
        if (!first.toAllNodes || baseType.isDynamicDim(0) ||
            getContiguity(baseType) != Contiguity::Contiguous)
          return emitError(loc, "row gather needs a dense bounded destination");
        extent = baseType.getDimSize(0);
        type = baseType;
      } else {
        auto count = countElements(plan.sizes);
        if (!count || !*count || plan.offsets.size() != plan.sizes.size() ||
            plan.sizes.size() != size_t(baseType.getRank()))
          return emitError(loc, "invalid assembled transfer shape");
        for (auto [offset, size, limit] :
             llvm::zip_equal(plan.offsets, plan.sizes, baseType.getShape()))
          if (offset < 0 || offset > INT64_MAX - size ||
              (!ShapedType::isDynamic(limit) && offset + size > limit))
            return emitError(loc, "assembly exceeds the destination");
        extent = *count;
        type = boxType(plan.base, plan.offsets, plan.sizes);
      }
    }
    if (failed(checkTransport(loc, type)))
      return failure();

    // Independent of greedy merging, replay each contribution in the
    // assembled coordinate system. Require exactly one dense prefix in
    // logical node order, ending at the promised upper endpoint.
    SmallVector<int64_t> counts;
    if (assembled)
      counts.assign(numNodes, 0);
    int last = -1;
    int64_t cursor = 0;
    for (unsigned id : plan.sources) {
      if (id >= regions.size())
        return emitError(loc, "invalid contribution index");
      const auto &part = regions[id];
      if (part.toAllNodes != first.toAllNodes || part.node < last ||
          !supplied.insert(exactKey(part)).second)
        return emitError(loc, "conflicting exchange recipient or sender");
      last = part.node;
      if (!assembled)
        continue;
      int64_t length = 0;
      if (rows) {
        auto slab = dhir::getSlabRegion(part.buffer, 0);
        if (!slab || slab->base != plan.base ||
            getConstantIntValue(slab->offset) != cursor)
          return emitError(loc, "uncovered or shifted allgather row");
        length = getConstantIntValue(slab->extent).value_or(-1);
      } else {
        auto sub = part.buffer.getDefiningOp<memref::SubViewOp>();
        if (!staticBox(sub) || sub.getSource() != plan.base)
          return emitError(loc, "assembly requires a common static view base");
        int64_t relative = 0;
        bool varying = false;
        for (auto [d, size] : llvm::enumerate(sub.getStaticSizes())) {
          int64_t offset = sub.getStaticOffsets()[d] - plan.offsets[d];
          if (offset < 0 || size > plan.sizes[d] - offset ||
              (varying && size != plan.sizes[d]))
            return emitError(loc, "noncontiguous exchange contribution");
          varying |= size > 1;
          relative = relative * plan.sizes[d] + offset;
        }
        if (relative != cursor)
          return emitError(loc, "missing or overlapping exchange cells");
        length = *countElements(sub.getStaticSizes());
      }
      if (length < 0 || length > extent - cursor)
        return emitError(loc, "invalid exchange contribution size");
      cursor += length;
      counts[part.node] += length;
    }
    if (cursor != extent)
      return emitError(loc, "exchange omits the final cells");
    bool single = first.node == last;
    if (single)
      counts.clear();
    auto expected = single ? (first.toAllNodes ? RegionTransfer::Broadcast
                                               : RegionTransfer::ToRoot)
                    : rows ? RegionTransfer::AllgatherRows
                    : first.toAllNodes ? RegionTransfer::Allgather
                                       : RegionTransfer::Gather;
    if ((single && !first.toAllNodes && !first.node) ||
        plan.protocol != expected || counts != plan.counts)
      return emitError(loc,
                       "exchange protocol or logical node counts mismatch");
  }
  for (auto &region : regions)
    if (numNodes > 1 && (region.node || region.toAllNodes) &&
        !supplied.contains(exactKey(region)))
      return emitError(loc, "exchange omits a required delivery");
  return success();
}
