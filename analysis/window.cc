#include "analysis/window.h"
#include "analysis/bodyWrites.h"
#include "analysis/scheduleObservations.h"
#include "analysis/accessProof.h"
#include "includes/clusterConfig.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

namespace mlir::dhir {
std::optional<AccessSlice> projectAccess(const KernelDescription &kernel,
                                         const KernelAccess &access,
                                         unsigned dim, bool windows) {
  if (auto axis = access.projection(dim))
    return AccessSlice{*axis, 0};
  auto type = dyn_cast<MemRefType>(access.value.getType());
  if (!windows || access.writes || !access.map || !type ||
      !type.hasStaticShape() || dim >= kernel.domain.size() ||
      kernel.domain[dim].trips < 1 || !kernel.domain[dim].lower ||
      !kernel.domain[dim].step ||
      getConstantIntValue(kernel.domain[dim].lower) != 0 ||
      getConstantIntValue(kernel.domain[dim].step) != 1)
    return std::nullopt;
  std::optional<AccessSlice> result;
  for (auto [axis, expr] : llvm::enumerate(access.map.getResults())) {
    if (!expr.isFunctionOfDim(dim))
      continue;
    auto sum = dyn_cast<AffineBinaryOpExpr>(expr);
    if (result || !sum || sum.getKind() != AffineExprKind::Add ||
        !isa<AffineDimExpr>(sum.getLHS()) || !isa<AffineDimExpr>(sum.getRHS()))
      return std::nullopt;
    unsigned x = cast<AffineDimExpr>(sum.getLHS()).getPosition();
    unsigned y = cast<AffineDimExpr>(sum.getRHS()).getPosition();
    auto k = x == dim ? y : x;
    if (k == dim || k >= kernel.domain.size())
      return std::nullopt;
    auto &fold = kernel.domain[k];
    if (fold.order != KernelAxis::Reduction || fold.trips < 1 || !fold.lower ||
        !fold.step || getConstantIntValue(fold.lower) != 0 ||
        getConstantIntValue(fold.step) != 1 ||
        kernel.domain[dim].trips > type.getDimSize(axis) - (fold.trips - 1))
      return std::nullopt;
    result = AccessSlice{int64_t(axis), fold.trips - 1};
  }
  return result;
}

bool supportsSlabExchange(Operation *op, MemRefType type) {
  if (!type.hasStaticShape() || !type.getLayout().isIdentity() ||
      type.getMemorySpace() ||
      DataLayout::closest(op).getTypeSizeInBits(
          IndexType::get(op->getContext())) != 64)
    return false;
  // The descriptor path uses a basic MPI type and a 64-bit host index.
  Type elem = type.getElementType();
  if (!elem.isIndex() && !elem.isF16() && !elem.isBF16() && !elem.isF32() &&
      !elem.isF64() && !elem.isInteger(1) && !elem.isInteger(8) &&
      !elem.isInteger(16) && !elem.isInteger(32) && !elem.isInteger(64))
    return false;
  int64_t elements = 1;
  for (int64_t size : type.getShape()) {
    if (!size || size > INT32_MAX / elements)
      return false;
    elements *= size;
  }
  return true;
}

bool completeSlabs(const DependencyGraph &graph, const ShardRegions &regions,
                   const TaskOpInfo &writer, unsigned slot) {
  Value base = writer.actualBuffer[slot];
  auto type = cast<MemRefType>(base.getType());
  int64_t axis = regions.find(writer.op)->second[slot].axis, end = 0;
  if (axis < 0 || !supportsSlabExchange(writer.op, type))
    return false;
  for (auto &peer : graph.shards(writer)) {
    auto &r = regions.find(peer.op)->second[slot];
    if (!r.sliced() || r.logical != base || r.axis != axis ||
        getConstantIntValue(r.start) != end)
      return false;
    end = getConstantIntValue(r.end).value_or(-1);
    if (end < 0 || end < *getConstantIntValue(r.start))
      return false;
  }
  return end == type.getDimSize(axis);
}

bool requireWindow(InputHaloExchange &exchange, unsigned node, int64_t lo,
                   int64_t hi) {
  auto extent =
      cast<MemRefType>(exchange.base.getType()).getDimSize(exchange.axis);
  if (lo < 0 || hi < lo || hi > extent || node >= exchange.owners.size())
    return false;
  if (lo == hi)
    return true;
  auto &owner = exchange.owners[node];
  int64_t first = *getConstantIntValue(owner.start);
  int64_t last = *getConstantIntValue(owner.end);
  // A whole-field or disjoint consumer needs another protocol.
  if (hi - lo == extent || lo >= last || hi <= first)
    return false;
  owner.left = std::max(owner.left, first - lo);
  owner.right = std::max(owner.right, hi - last);
  return true;
}

bool neighborsCover(const InputHaloExchange &exchange) {
  auto &owners = exchange.owners;
  for (auto [node, owner] : llvm::enumerate(owners)) {
    int64_t width =
        *getConstantIntValue(owner.end) - *getConstantIntValue(owner.start);
    if ((node && owners[node - 1].right > width) ||
        (node + 1 < owners.size() && owners[node + 1].left > width))
      return false;
  }
  return true;
}

// The writer supplies the complete field in disjoint slabs. Derive the
// missing intervals solely from checked views, including after a reload.
// No intervening or additional observer may rely on a replicated field.
std::optional<WindowUse> projectWindow(const DependencyGraph &graph,
                                       const ScheduleObservations &inventory,
                                       Operation *scope,
                                       const TaskOpInfo &writer,
                                       unsigned slot) {
  Value base = writer.actualBuffer[slot];
  auto &region = inventory.regions.find(writer.op)->second[slot];
  auto group = graph.shards(writer);
  if (group.size() < 2 || region.axis < 0 || !isFreshAllocation(base) ||
      nearestEnclosingSerialLoop(writer.op) || writer.isGPU() ||
      graph.guardedGroups.contains(writer.emissionGroup) ||
      !completeSlabs(graph, inventory.regions, writer, slot) ||
      !isPrivateAllocation(base, scope))
    return std::nullopt;
  auto targets = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  if (targets.size() != group.size())
    return std::nullopt;
  InputHaloExchange exchange{base, region.axis, {}};
  for (auto [node, member] : llvm::enumerate(group)) {
    auto &part = inventory.regions.find(member.op)->second[slot];
    if (node != member.node || member.isGPU() || member.touchesUnknownMemory ||
        member.floors[slot] != OutputDelivery::Local ||
        !llvm::is_contained(member.fullyWritten, part.written))
      return std::nullopt;
    exchange.owners.push_back({part.start, part.end});
  }
  const TaskOpInfo *consumer = nullptr;
  bool valid = true;
  inventory.forPotentialUses(base, [&](const BufferObservation &use) {
    if (!valid || use.kind == BufferObservation::Release ||
        precedesVersion(writer.op, use.op))
      return;
    if (use.base != base || use.kind != BufferObservation::Task) {
      valid = false;
      return;
    }
    auto &reader = graph.tasks[graph.position.find(use.op)->second];
    if (reader.group == writer.group)
      return;
    auto slab = getSlabRegion(use.view, region.axis);
    if (!slab || slab->base != base || reader.isGPU() ||
        reader.emissionGroup != writer.emissionGroup ||
        (consumer && reader.group != consumer->group) ||
        llvm::is_contained(reader.actualBuffer, base)) {
      valid = false;
      return;
    }
    consumer = &graph.shards(reader).front();
    auto lo = getConstantIntValue(slab->offset);
    auto n = getConstantIntValue(slab->extent);
    int64_t hi;
    if (!lo || !n || llvm::AddOverflow(*lo, *n, hi)) {
      valid = false;
      return;
    }
    valid = requireWindow(exchange, reader.node, *lo, hi);
  });
  if (!valid || !consumer || !neighborsCover(exchange) ||
      llvm::none_of(exchange.owners,
                    [](const HaloOwner &o) { return o.left || o.right; }))
    return std::nullopt;
  return WindowUse{consumer->op, std::move(exchange)};
}

// Replay the actual supplies in logical coordinates. In particular, check
// both endpoints against the writer and each contributing neighbor before
// admitting a reader on a different node.
bool verifyWindow(const DependencyGraph &graph,
                  const ScheduleObservations &inventory,
                  const TaskOpInfo &writer, unsigned slot, Operation *reader,
                  ArrayRef<InputHaloExchange> inputs) {
  Value base = writer.actualBuffer[slot];
  auto peers = graph.shards(writer);
  auto found =
      llvm::find_if(inputs, [&](const auto &x) { return x.base == base; });
  if (found == inputs.end() || found->owners.size() != peers.size() ||
      !completeSlabs(graph, inventory.regions, writer, slot))
    return false;
  auto &owners = found->owners;
  for (auto [node, peer] : llvm::enumerate(peers)) {
    auto &r = inventory.regions.find(peer.op)->second[slot];
    auto &owner = owners[node];
    if (node != peer.node || found->axis != r.axis || owner.start != r.start ||
        owner.end != r.end ||
        !llvm::is_contained(peer.fullyWritten, r.written) ||
        peer.floors[slot] != OutputDelivery::Local || owner.left < 0 ||
        owner.right < 0 || (!node && owner.left) ||
        (node + 1 == peers.size() && owner.right))
      return false;
    auto size = *getConstantIntValue(r.end) - *getConstantIntValue(r.start);
    if ((node && owners[node - 1].right > size) ||
        (node + 1 < peers.size() && owners[node + 1].left > size))
      return false;
  }
  bool covered = true;
  inventory.forPotentialUses(base, [&](const BufferObservation &use) {
    if (use.kind == BufferObservation::Release ||
        precedesVersion(writer.op, use.op))
      return;
    if (use.kind != BufferObservation::Task || use.base != base) {
      covered = false;
      return;
    }
    auto &task = graph.tasks[graph.position.find(use.op)->second];
    if (task.group == writer.group)
      return;
    auto slab = getSlabRegion(use.view, found->axis);
    if (graph.tasks[task.group].op != reader || !slab || slab->base != base ||
        task.node >= owners.size()) {
      covered = false;
      return;
    }
    auto &owner = owners[task.node];
    auto lo = getConstantIntValue(slab->offset);
    auto len = getConstantIntValue(slab->extent);
    if (!lo || !len || *lo < 0 || *len < 0 ||
        (*len && (*lo < *getConstantIntValue(owner.start) - owner.left ||
                  *len > *getConstantIntValue(owner.end) + owner.right - *lo)))
      covered = false;
  });
  return covered;
}
} // namespace mlir::dhir
