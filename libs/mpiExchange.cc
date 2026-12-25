#include "includes/mpiExchange.h"
#include "includes/memrefLayout.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

#include <optional>

using namespace mlir;

static bool isContiguousRegion(ArrayRef<int64_t> offsets,
                               ArrayRef<int64_t> sizes,
                               ArrayRef<int64_t> baseShape) {
  size_t n = sizes.size();
  size_t k = 0;
  while (k < n && sizes[k] == 1)
    ++k;
  for (size_t d = k + 1; d < n; ++d) {
    if (ShapedType::isDynamic(baseShape[d]))
      continue;
    if (offsets[d] != 0 || sizes[d] != baseShape[d])
      return false;
  }
  return true;
}

static bool getStaticSubview(Value v, Value &base,
                             SmallVectorImpl<int64_t> &offsets,
                             SmallVectorImpl<int64_t> &sizes,
                             SmallVectorImpl<int64_t> &baseShape,
                             bool &unitStrides) {
  auto sv = v.getDefiningOp<memref::SubViewOp>();
  if (!sv)
    return false;
  auto srcType = dyn_cast<MemRefType>(sv.getSource().getType());
  if (!srcType)
    return false;
  auto isDyn = [](int64_t x) { return ShapedType::isDynamic(x); };
  if (llvm::any_of(sv.getStaticOffsets(), isDyn) ||
      llvm::any_of(sv.getStaticSizes(), isDyn) ||
      llvm::any_of(sv.getStaticStrides(), isDyn))
    return false;
  base = sv.getSource();
  offsets.assign(sv.getStaticOffsets().begin(), sv.getStaticOffsets().end());
  sizes.assign(sv.getStaticSizes().begin(), sv.getStaticSizes().end());
  baseShape.assign(srcType.getShape().begin(), srcType.getShape().end());
  unitStrides =
      llvm::all_of(sv.getStaticStrides(), [](int64_t s) { return s == 1; });
  return true;
}

// Errors if `buf` cannot be sent as one contiguous block of at most INT32_MAX
// elements. What its type does not decide (dynamic strides and sizes) is
// checked when the program runs.
static LogicalResult checkContiguousForMPI(OpBuilder &b, Location loc,
                                           Value buf) {
  Value base;
  SmallVector<int64_t> offs, sizes, shape;
  bool unit = true;
  if (getStaticSubview(buf, base, offs, sizes, shape, unit) &&
      (!unit || !isContiguousRegion(offs, sizes, shape)))
    return emitError(loc)
           << "MPI transfer of a non-contiguous memref region is not supported "
              "(partition dimension must be the outermost dimension of the "
              "output)";

  auto type = cast<MemRefType>(buf.getType());
  if (getContiguity(type) == Contiguity::NonContiguous)
    return emitError(loc) << "MPI transfer of a non-contiguous memref is not "
                             "supported: "
                          << type;
  if (type.hasStaticShape() &&
      type.getNumElements() > std::numeric_limits<int32_t>::max())
    return emitError(loc) << "MPI transfer of " << type
                          << ", which has more elements than an MPI count "
                             "(int32) can hold";
  return success();
}

void checkTransferEndpoints(OpBuilder &b, Location loc, Value buffer,
                            int64_t axis, Value first, Value last) {
  auto type = cast<MemRefType>(buffer.getType());
  auto lo = getConstantIntValue(first), hi = getConstantIntValue(last);
  bool ordered = lo && hi && *lo >= 0 && *lo <= *hi;
  if (ordered && (*lo == *hi ||
                  (!type.isDynamicDim(axis) && *hi <= type.getDimSize(axis))))
    return;
  Value extent = memref::DimOp::create(b, loc, buffer, axis);
  Value valid =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ule, last, extent);
  if (!ordered) {
    Value zero = arith::ConstantIndexOp::create(b, loc, 0);
    Value nonnegative =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, first, zero);
    Value inOrder =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, first, last);
    Value empty =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, first, last);
    valid = arith::AndIOp::create(
        b, loc, arith::AndIOp::create(b, loc, nonnegative, inOrder),
        arith::OrIOp::create(b, loc, empty, valid));
  }
  cf::AssertOp::create(b, loc, valid, "invalid task transfer endpoints");
}

Value axisSlab(OpBuilder &b, Location loc, Value buffer, int64_t axis,
               OpFoldResult start, OpFoldResult size) {
  if (auto width = getConstantIntValue(size)) {
    if (!*width)
      start = b.getIndexAttr(0);
  } else {
    Value zero = arith::ConstantIndexOp::create(b, loc, 0);
    Value empty = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                        cast<Value>(size), zero);
    Value offset = getValueOrCreateConstantIndexOp(b, loc, start);
    start = arith::SelectOp::create(b, loc, empty, zero, offset).getResult();
  }
  auto rank = cast<MemRefType>(buffer.getType()).getRank();
  SmallVector<OpFoldResult> offsets(rank, b.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(rank, b.getIndexAttr(1));
  SmallVector<OpFoldResult> sizes;
  offsets[axis] = start;
  for (int64_t d = 0; d < rank; ++d)
    sizes.push_back(d == axis ? size : memref::getMixedSize(b, loc, buffer, d));
  return memref::SubViewOp::create(b, loc, buffer, offsets, sizes, strides);
}

FailureOr<Value> getTaskOutputRegion(OpBuilder &b, Location loc, Value written,
                                     ArrayRef<int64_t> outRanges) {
  // A subview is the region the task wrote: linalg-to-dhir and
  // dhir-lower-replicate make one per task, along the partitioned dimension,
  // which is not always dimension 0, so outRanges cannot be checked against
  // it.
  if (written.getDefiningOp<memref::SubViewOp>())
    return written;

  auto type = dyn_cast<MemRefType>(written.getType());
  if (!type)
    return emitError(loc) << "task output is not a memref";
  if (type.getRank() == 0)
    return written;
  // TaskOp's verifier checks the shape of outRanges; these checks only guard
  // the subview below.
  if (outRanges.size() != 2 || outRanges[0] < 0 || outRanges[0] > outRanges[1])
    return emitError(loc) << "task has malformed outRanges";
  int64_t size = outRanges[1] - outRanges[0];
  if (size && !type.isDynamicDim(0) && outRanges[1] > type.getDimSize(0))
    return emitError(loc) << "task's outRanges [" << outRanges[0] << ", "
                          << outRanges[1] << ") exceed dimension 0 of its "
                          << "output " << type;

  if (size && type.isDynamicDim(0)) {
    Value first = arith::ConstantIndexOp::create(b, loc, outRanges[0]);
    Value last = arith::ConstantIndexOp::create(b, loc, outRanges[1]);
    checkTransferEndpoints(b, loc, written, 0, first, last);
  }
  return axisSlab(b, loc, written, 0, b.getIndexAttr(outRanges[0]),
                  b.getIndexAttr(size));
}

FailureOr<func::FuncOp> getOrDeclareRuntimeFunction(ModuleOp module,
                                                    OpBuilder &b, Location loc,
                                                    StringRef name,
                                                    FunctionType type) {
  Operation *existing = SymbolTable::lookupSymbolIn(module, name);
  if (!existing) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(module.getBody());
    auto decl = b.create<func::FuncOp>(loc, name, type);
    decl.setPrivate();
    return decl;
  }
  auto decl = dyn_cast<func::FuncOp>(existing);
  if (decl && decl.isDeclaration() && decl.getFunctionType() == type)
    return decl;
  InFlightDiagnostic diag =
      emitError(loc) << "the module already has a symbol '" << name
                     << "' that is not a func.func declaration of type " << type
                     << ", the DHIR runtime function the lowered "
                     << "schedule calls";
  diag.attachNote(existing->getLoc()) << "the existing symbol";
  return diag;
}

FailureOr<LLVM::GlobalOp> getOrCreateConstantGlobal(ModuleOp module,
                                                    OpBuilder &b, Location loc,
                                                    StringRef name, Type type,
                                                    Attribute value,
                                                    StringRef what) {
  Operation *existing = SymbolTable::lookupSymbolIn(module, name);
  if (!existing) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(module.getBody());
    return b.create<LLVM::GlobalOp>(loc, type, /*isConstant=*/true,
                                    LLVM::Linkage::Internal, name, value);
  }
  auto global = dyn_cast<LLVM::GlobalOp>(existing);
  if (global && global.getConstant() && global.getGlobalType() == type &&
      global.getValueAttr() == value)
    return global;
  InFlightDiagnostic diag = emitError(loc)
                            << "the module already has a symbol '" << name
                            << "', which dhir-to-mpi needs for " << what;
  diag.attachNote(existing->getLoc()) << "the existing symbol";
  return diag;
}

FailureOr<int64_t> getElementBytes(Operation *anchor, Location loc,
                                   Type elementType) {
  if (!elementType.isIntOrIndexOrFloat() && !isa<ComplexType>(elementType))
    return emitError(loc) << "a buffer of element type " << elementType
                          << " cannot be sent to other nodes";
  DataLayout layout = DataLayout::closest(anchor);
  return static_cast<int64_t>(
      llvm::alignTo(layout.getTypeSize(elementType).getFixedValue(),
                    layout.getTypeABIAlignment(elementType)));
}

Value getFirstElementPtr(OpBuilder &b, Location loc, Value buffer,
                         int64_t elementBytes) {
  auto type = cast<MemRefType>(buffer.getType());
  Value address = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, buffer);
  SmallVector<int64_t> strides;
  int64_t staticOffset = ShapedType::kDynamic;
  if (failed(type.getStridesAndOffset(strides, staticOffset)))
    staticOffset = ShapedType::kDynamic;
  if (staticOffset != 0) {
    Value bytes;
    if (ShapedType::isDynamic(staticOffset)) {
      Value offset =
          b.create<memref::ExtractStridedMetadataOp>(loc, buffer).getOffset();
      bytes = b.create<arith::MulIOp>(
          loc, offset, b.create<arith::ConstantIndexOp>(loc, elementBytes));
    } else {
      bytes =
          b.create<arith::ConstantIndexOp>(loc, staticOffset * elementBytes);
    }
    address = b.create<arith::AddIOp>(loc, address, bytes);
  }
  Value integer = b.create<arith::IndexCastOp>(loc, b.getI64Type(), address);
  return b.create<LLVM::IntToPtrOp>(
      loc, LLVM::LLVMPointerType::get(b.getContext()), integer);
}

namespace {

// One transfer of a level: the region of one task, or the adjacent regions of
// one buffer that tasks of ascending nodes wrote, merged into one.
struct RegionTransfer {
  // The region of the first task.
  Value buffer;
  // If `isStaticView`, the region is [offsets, offsets + sizes) of `base`.
  bool isStaticView = false;
  Value base;
  SmallVector<int64_t> offsets, sizes, baseShape;
  // The nodes that wrote a part of it, ascending, and how many elements; their
  // parts lie one after another. A region that is not a static view has one
  // node and no count.
  SmallVector<std::pair<int, int64_t>> parts;
  bool toAllNodes = false;
  bool merged = false;

  explicit RegionTransfer(const TaskOutputRegion &region)
      : buffer(region.buffer), toAllNodes(region.toAllNodes) {
    bool unitStrides = true;
    isStaticView = getStaticSubview(buffer, base, offsets, sizes, baseShape,
                                    unitStrides) &&
                   unitStrides;
    int64_t elements = 0;
    if (isStaticView)
      elements = llvm::product_of(sizes);
    parts.push_back({region.node, elements});
  }

  // Whether `other` is the same region, so that the later of two tasks that
  // wrote it decides its contents.
  bool sameRegion(const RegionTransfer &other) const {
    if (buffer == other.buffer)
      return true;
    return isStaticView && other.isStaticView && base == other.base &&
           offsets == other.offsets && sizes == other.sizes;
  }

  // Whether the region [offsets, offsets + regionSizes) of `base` is
  // contiguous, by its type.
  Contiguity contiguityOf(ArrayRef<int64_t> regionSizes) const {
    SmallVector<int64_t> strides(regionSizes.size(), 1);
    return getContiguity(memref::SubViewOp::inferResultType(
        cast<MemRefType>(base.getType()), offsets, regionSizes, strides));
  }

  // Appends the region of one task, `next`, if it follows this one in memory,
  // its node does not come before the last one here, and the two together can
  // be sent as each can: they are as contiguous, and few enough elements.
  bool append(const RegionTransfer &next) {
    auto [node, elements] = next.parts.front();
    if (!isStaticView || !next.isStaticView || base != next.base ||
        toAllNodes != next.toAllNodes || node < parts.back().first)
      return false;
    std::optional<size_t> along;
    for (size_t d = 0; d < sizes.size(); ++d) {
      if (offsets[d] == next.offsets[d] && sizes[d] == next.sizes[d])
        continue;
      if (along || offsets[d] + sizes[d] != next.offsets[d])
        return false;
      along = d;
    }
    if (!along)
      return false;
    // Two half rows of adjacent rows are each contiguous, but together they
    // are not.
    SmallVector<int64_t> together = sizes;
    together[*along] += next.sizes[*along];
    if (!isContiguousRegion(offsets, together, baseShape))
      return false;
    // Nor are adjacent rows if the base is itself a view with gaps between its
    // rows, which only its layout shows.
    Contiguity merging = contiguityOf(together);
    if (merging == Contiguity::NonContiguous ||
        (merging == Contiguity::Unknown &&
         contiguityOf(sizes) == Contiguity::Contiguous &&
         next.contiguityOf(next.sizes) == Contiguity::Contiguous))
      return false;
    // Each may fit an MPI count when together they do not.
    if (llvm::product_of(together) > std::numeric_limits<int32_t>::max())
      return false;
    sizes = std::move(together);
    if (parts.back().first == node)
      parts.back().second += elements;
    else
      parts.push_back({node, elements});
    merged = true;
    return true;
  }
};

} // namespace

// The rank that runs `node`.
static Value loadRankOfNode(OpBuilder &b, Location loc,
                            const ClusterValues &cluster, int node) {
  Value index = b.create<arith::ConstantIndexOp>(loc, node);
  return b.create<memref::LoadOp>(loc, cluster.nodeToRank, ValueRange{index});
}

// Sends `buffer` from the rank of `node`, which is not node 0, to node 0's.
static void emitSendToNodeZero(OpBuilder &b, Location loc,
                               const ClusterValues &cluster, Value buffer,
                               int node) {
  auto retVal = mpi::RetvalType::get(b.getContext());
  Value tag = b.create<arith::ConstantIntOp>(loc, 0, 32);
  Value rootRank = loadRankOfNode(b, loc, cluster, 0);
  Value ownerRank = loadRankOfNode(b, loc, cluster, node);
  Value isRoot = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                         cluster.rank, rootRank);
  Value isOwner = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                          cluster.rank, ownerRank);
  b.create<scf::IfOp>(
      loc, isRoot,
      [&](OpBuilder &b, Location loc) {
        b.create<mpi::RecvOp>(loc, retVal, buffer, tag, ownerRank,
                              cluster.comm);
        b.create<scf::YieldOp>(loc);
      },
      [&](OpBuilder &b, Location loc) {
        b.create<scf::IfOp>(loc, isOwner, [&](OpBuilder &b, Location loc) {
          b.create<mpi::SendOp>(loc, retVal, buffer, tag, rootRank,
                                cluster.comm);
          b.create<scf::YieldOp>(loc);
        });
        b.create<scf::YieldOp>(loc);
      });
}

// Calls the runtime library's `name` (libs/regionExchange.cc).
static LogicalResult callRuntime(OpBuilder &b, Location loc,
                                 const ClusterValues &cluster, StringRef name,
                                 ValueRange args) {
  FailureOr<func::FuncOp> callee = getOrDeclareRuntimeFunction(
      cluster.module, b, loc, name,
      b.getFunctionType(args.getTypes(), TypeRange{}));
  if (failed(callee))
    return failure();
  b.create<func::CallOp>(loc, *callee, args);
  return success();
}

// Calls dhir_comm_allgather or dhir_comm_gather for a region several nodes
// wrote a part of.
static LogicalResult emitGatherOfParts(OpBuilder &b, Location loc,
                                       const ClusterValues &cluster,
                                       const RegionTransfer &transfer,
                                       Value data, Value elementBytes) {
  SmallVector<int64_t> counts(cluster.numNodes, 0);
  for (auto [node, elements] : transfer.parts)
    counts[node] = elements;
  std::string name = "__dhir_node_counts";
  for (int64_t count : counts)
    name += "_" + std::to_string(count);
  FailureOr<LLVM::GlobalOp> global = getOrCreateConstantGlobal(
      cluster.module, b, loc, name,
      LLVM::LLVMArrayType::get(b.getI64Type(), counts.size()),
      b.getI64TensorAttr(counts), "the sizes of the nodes' parts of a buffer");
  if (failed(global))
    return failure();
  Value countsPtr = b.create<LLVM::AddressOfOp>(loc, *global);
  Value numNodes = b.create<arith::ConstantIntOp>(loc, cluster.numNodes, 32);
  return callRuntime(
      b, loc, cluster,
      transfer.toAllNodes ? "dhir_comm_allgather" : "dhir_comm_gather",
      {data, elementBytes, countsPtr, cluster.nodeToRankPtr, numNodes});
}

// Checks, when the program runs, that `buffer` is contiguous, if its type
// leaves that open.
static LogicalResult emitContiguityCheck(OpBuilder &b, Location loc,
                                         const ClusterValues &cluster,
                                         Value buffer) {
  auto type = cast<MemRefType>(buffer.getType());
  if (getContiguity(type) != Contiguity::Unknown)
    return success();
  auto metadata = b.create<memref::ExtractStridedMetadataOp>(loc, buffer);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  auto equal = [&](Value lhs, Value rhs) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lhs, rhs);
  };
  // Each dimension of size other than 1 has the stride of the elements after
  // it, or there are no elements.
  Value elements = one;
  Value contiguous = b.create<arith::ConstantIntOp>(loc, 1, 1);
  for (int64_t d = type.getRank() - 1; d >= 0; --d) {
    Value size = metadata.getSizes()[d];
    Value fits = b.create<arith::OrIOp>(
        loc, equal(size, one), equal(metadata.getStrides()[d], elements));
    contiguous = b.create<arith::AndIOp>(loc, contiguous, fits);
    elements = b.create<arith::MulIOp>(loc, elements, size);
  }
  contiguous = b.create<arith::OrIOp>(loc, contiguous, equal(elements, zero));
  Value flag = b.create<arith::ExtUIOp>(loc, b.getI32Type(), contiguous);
  return callRuntime(b, loc, cluster, "dhir_comm_check_contiguous", flag);
}

// Calls dhir_comm_bcast for a region one node wrote.
static LogicalResult emitBroadcast(OpBuilder &b, Location loc,
                                   const ClusterValues &cluster, Value buffer,
                                   int node, Value data, Value elementBytes) {
  auto type = cast<MemRefType>(buffer.getType());
  Value count;
  if (type.hasStaticShape()) {
    count = b.create<arith::ConstantIntOp>(loc, type.getNumElements(), 64);
  } else {
    Value elements = b.create<arith::ConstantIndexOp>(loc, 1);
    for (int64_t d = 0; d < type.getRank(); ++d)
      elements = b.create<arith::MulIOp>(
          loc, elements, b.create<memref::DimOp>(loc, buffer, d));
    count = b.create<arith::IndexCastOp>(loc, b.getI64Type(), elements);
  }
  Value root = loadRankOfNode(b, loc, cluster, node);
  return callRuntime(b, loc, cluster, "dhir_comm_bcast",
                     {data, elementBytes, count, root});
}

LogicalResult emitRegionExchange(OpBuilder &b, Location loc,
                                 const ClusterValues &cluster,
                                 ArrayRef<TaskOutputRegion> regions) {
  if (cluster.numNodes == 1)
    return success();

  std::vector<RegionTransfer> single;
  for (const TaskOutputRegion &region : regions) {
    RegionTransfer transfer(region);
    // Where several tasks wrote the same region, the last one's contents count.
    llvm::erase_if(single, [&](const RegionTransfer &earlier) {
      if (!earlier.sameRegion(transfer))
        return false;
      transfer.toAllNodes |= earlier.toAllNodes;
      return true;
    });
    single.push_back(std::move(transfer));
  }

  std::vector<RegionTransfer> transfers;
  for (RegionTransfer &next : single)
    if (llvm::none_of(transfers, [&](RegionTransfer &transfer) {
          return transfer.append(next);
        }))
      transfers.push_back(std::move(next));

  for (const RegionTransfer &transfer : transfers) {
    bool oneNode = transfer.parts.size() == 1;
    int firstNode = transfer.parts.front().first;
    // Node 0 has what it wrote.
    if (!transfer.toAllNodes && oneNode && firstNode == 0)
      continue;

    Value buffer = transfer.buffer;
    if (transfer.merged) {
      SmallVector<OpFoldResult> strides(transfer.sizes.size(),
                                        b.getIndexAttr(1));
      buffer = b.create<memref::SubViewOp>(
          loc, transfer.base,
          getAsIndexOpFoldResult(b.getContext(), transfer.offsets),
          getAsIndexOpFoldResult(b.getContext(), transfer.sizes), strides);
    }
    if (failed(checkContiguousForMPI(b, loc, buffer)))
      return failure();

    if (!transfer.toAllNodes && oneNode) {
      emitSendToNodeZero(b, loc, cluster, buffer, firstNode);
      continue;
    }

    auto type = cast<MemRefType>(buffer.getType());
    FailureOr<int64_t> bytes =
        getElementBytes(cluster.module, loc, type.getElementType());
    if (failed(bytes) || failed(emitContiguityCheck(b, loc, cluster, buffer)))
      return failure();
    Value data = getFirstElementPtr(b, loc, buffer, *bytes);
    Value elementBytes = b.create<arith::ConstantIntOp>(loc, *bytes, 64);
    if (failed(oneNode ? emitBroadcast(b, loc, cluster, buffer, firstNode, data,
                                       elementBytes)
                       : emitGatherOfParts(b, loc, cluster, transfer, data,
                                           elementBytes)))
      return failure();
  }
  return success();
}

// Runtime cuts are in logical node order. Keep them wide until RankParts
// translates them, and check the complete prefix before any rank sends.
LogicalResult emitShardAllgather(OpBuilder &b, Location loc,
                                 const ClusterValues &cluster, Value buffer,
                                 ValueRange starts, ValueRange sizes) {
  auto type = cast<MemRefType>(buffer.getType());
  auto bytes = getElementBytes(cluster.module, loc, type.getElementType());
  if (failed(bytes))
    return failure();
  auto table =
      MemRefType::get({2 * cluster.numNodes + type.getRank()}, b.getI64Type());
  Value bounds = b.create<memref::AllocOp>(loc, table);
  int i = 0;
  auto append = [&](Value v) {
    Value idx = b.create<arith::ConstantIndexOp>(loc, i++);
    Value n = b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
    b.create<memref::StoreOp>(loc, n, bounds, ValueRange{idx});
  };
  for (auto [start, size] : llvm::zip_equal(starts, sizes)) {
    append(start);
    append(size);
  }
  for (int d = 0; d < type.getRank(); ++d)
    append(b.create<memref::DimOp>(loc, buffer, d));
  Value data = getFirstElementPtr(b, loc, buffer, *bytes);
  Value ptr = getFirstElementPtr(b, loc, bounds, 8);
  Value width = b.create<arith::ConstantIntOp>(loc, *bytes, 64);
  Value nodes = b.create<arith::ConstantIntOp>(loc, cluster.numNodes, 32);
  Value rank = b.create<arith::ConstantIntOp>(loc, type.getRank(), 32);
  if (failed(
          callRuntime(b, loc, cluster, "dhir_comm_allgather_rows",
                      {data, width, ptr, cluster.nodeToRankPtr, nodes, rank})))
    return failure();
  b.create<memref::DeallocOp>(loc, bounds);
  return success();
}
