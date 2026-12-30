#include "conversions/gpuStaging.h"

#include "analysis/ownershipPlan.h"
#include "conversions/runtimeMemoryGuards.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "conversions/mapGpuTasks.h"
#include "includes/clusterConfig.h"
#include "includes/memrefLayout.h"
#include "includes/mpiExchange.h"
#include "libs/dhirGpuMemory.h"

#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <optional>

namespace mlir {
namespace dhir {

// The bytes from one element of a `type` to the next, if it is of a kind that
// GPU tasks can use.
static std::optional<int64_t> getElementSize(ModuleOp module, MemRefType type) {
  Type element = type.getElementType();
  if (!element.isIntOrIndexOrFloat() && !isa<ComplexType, VectorType>(element))
    return std::nullopt;
  DataLayout layout(module);
  return static_cast<int64_t>(
      llvm::alignTo(layout.getTypeSize(element).getFixedValue(),
                    layout.getTypeABIAlignment(element)));
}

// Whether the runtime can copy `type` as one block of bytes.
static bool isOneBlock(MemRefType type) {
  return !type.getMemorySpace() &&
         getContiguity(type) == Contiguity::Contiguous;
}

// The buffer that `value` is a view of, if the runtime can copy it as one
// block, else `value`. All views of a buffer should find its one device copy.
static Value getRootBuffer(ModuleOp module, Value value) {
  Value root = value;
  // A reinterpret_cast may extend beyond the logical shape of its source.
  // Only walk views whose elements must lie in the named source region.
  while (auto view = root.getDefiningOp<ViewLikeOpInterface>()) {
    if (!isa<memref::SubViewOp, memref::ViewOp, memref::CastOp,
             memref::ExpandShapeOp, memref::CollapseShapeOp,
             memref::TransposeOp>(view.getOperation()))
      break;
    root = view.getViewSource();
  }
  auto type = dyn_cast<MemRefType>(root.getType());
  return type && isOneBlock(type) && getElementSize(module, type) ? root
                                                                  : value;
}

GpuMemory::GpuMemory(ModuleOp module, const VerifiedSchedule &plan,
                     SmallVectorImpl<scf::ParallelOp> &copies)
    : module(module), enabled(plan.hasGpuTasks()), plan(plan), copies(copies) {}

static Value makeI32(OpBuilder &b, Location loc, int64_t value) {
  return b.create<arith::ConstantIntOp>(loc, value, 32);
}

void GpuMemory::call(OpBuilder &b, Location loc, StringRef name,
                     ValueRange args, Type result, Value *resultValue) {
  FailureOr<func::FuncOp> callee = getOrDeclareRuntimeFunction(
      module, b, loc, name,
      b.getFunctionType(args.getTypes(),
                        result ? TypeRange(result) : TypeRange()));
  if (mlir::failed(callee)) {
    failed = true;
    return;
  }
  auto op = b.create<func::CallOp>(loc, *callee, args);
  if (resultValue)
    *resultValue = op.getResult(0);
}

GpuMemory::Span GpuMemory::getSpan(OpBuilder &b, Location loc, Value buffer,
                                   int64_t elementBytes) {
  auto type = cast<MemRefType>(buffer.getType());
  auto constant = [&](int64_t value) -> Value {
    return arith::ConstantIntOp::create(b, loc, value, 64);
  };
  auto invalid = [&]() -> Span {
    emitError(loc, "GPU host byte span overflows int64 for ") << type;
    failed = true;
    // The transactional conversion discards the entire replacement.
    return {LLVM::ZeroOp::create(b, loc,
                                 LLVM::LLVMPointerType::get(b.getContext())),
            constant(0)};
  };
  if (llvm::is_contained(type.getShape(), 0))
    return {getFirstElementPtr(b, loc, buffer, elementBytes), constant(0)};

  // A packed tile's allocation size says nothing about the distance between
  // its first and last host elements. Check that distance independently.
  SmallVector<int64_t> strides;
  int64_t offset;
  if (mlir::failed(type.getStridesAndOffset(strides, offset)))
    return invalid();
  int64_t byteOffset;
  if (!ShapedType::isDynamic(offset) &&
      llvm::MulOverflow(offset, elementBytes, byteOffset))
    return invalid();
  Value first = getFirstElementPtr(b, loc, buffer, elementBytes);
  if (type.hasStaticShape() &&
      llvm::all_of(strides, [](int64_t stride) { return stride >= 0; })) {
    int64_t span = 1;
    for (auto [size, stride] : llvm::zip_equal(type.getShape(), strides)) {
      int64_t distance;
      if (llvm::MulOverflow(size - 1, stride, distance) ||
          llvm::AddOverflow(span, distance, span))
        return invalid();
    }
    if (llvm::MulOverflow(span, elementBytes, span))
      return invalid();
    return {first, constant(span)};
  }

  RuntimeMemoryGuards guard(b, loc);
  auto md = memref::ExtractStridedMetadataOp::create(b, loc, buffer);
  Value nonEmpty = guard.valid;
  SmallVector<Value> sizes;
  for (Value size : md.getSizes()) {
    Value n = guard.i64(size);
    guard.require(guard.cmp(arith::CmpIPredicate::sge, n, guard.zero));
    nonEmpty = arith::AndIOp::create(
        b, loc, nonEmpty, guard.cmp(arith::CmpIPredicate::ne, n, guard.zero));
    sizes.push_back(n);
  }
  // Accumulate unsigned magnitudes separately, including INT64_MIN. An
  // empty view has no displacement even if other dimensions are large.
  Value before = guard.zero, after = guard.zero;
  for (auto [size, stride] : llvm::zip_equal(sizes, md.getStrides())) {
    Value step = guard.i64(stride);
    Value count = arith::SubIOp::create(b, loc, size, guard.one);
    count = arith::SelectOp::create(b, loc, nonEmpty, count, guard.zero);
    Value neg = arith::MinSIOp::create(b, loc, step, guard.zero);
    Value pos = arith::MaxSIOp::create(b, loc, step, guard.zero);
    Value magnitude = arith::SubIOp::create(b, loc, guard.zero, neg);
    before = guard.add(before, guard.mul(count, magnitude));
    after = guard.add(after, guard.mul(count, pos));
  }
  Value scale = constant(elementBytes);
  Value backward = guard.mul(before, scale);
  Value extent = guard.add(guard.add(before, after), guard.one);
  Value bytes = guard.mul(extent, scale);
  guard.require(guard.cmp(arith::CmpIPredicate::sge, bytes, guard.zero));
  bytes = arith::SelectOp::create(b, loc, nonEmpty, bytes, guard.zero);
  Value address = LLVM::PtrToIntOp::create(b, loc, b.getI64Type(), first);
  guard.require(guard.cmp(arith::CmpIPredicate::uge, address, backward));
  guard.add(arith::SubIOp::create(b, loc, address, backward), bytes);
  cf::AssertOp::create(b, loc, guard.valid, "invalid GPU host byte span");
  Value start = arith::SubIOp::create(b, loc, guard.zero, backward);
  Value ptr = b.create<LLVM::GEPOp>(loc, first.getType(), b.getI8Type(), first,
                                    ValueRange{start});
  return {ptr, bytes};
}

void GpuMemory::hostAccess(OpBuilder &b, Location loc, Value buffer,
                           int32_t access) {
  auto type = dyn_cast<MemRefType>(buffer.getType());
  std::optional<int64_t> elementBytes;
  if (type)
    elementBytes = getElementSize(module, type);
  // No GPU task uses such elements, but the memory may be another buffer's.
  if (!elementBytes) {
    syncHost(b, loc);
    return;
  }
  Span span = getSpan(b, loc, buffer, *elementBytes);
  call(b, loc, "dhir_gpu_host_access",
       {span.ptr, span.bytes, makeI32(b, loc, access)});
}

void GpuMemory::syncHost(OpBuilder &b, Location loc) {
  call(b, loc, "dhir_gpu_sync_host", {});
}

LogicalResult GpuMemory::finish(OpBuilder &b, Location loc) {
  if (enabled)
    syncHost(b, loc);
  return failure(failed);
}

void GpuMemory::cloneHostOp(OpBuilder &b, Operation &op, IRMapping &mapping) {
  if (enabled) {
    if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      emitCopy(b, copy.getLoc(), mapping.lookup(copy.getSource()),
               mapping.lookup(copy.getTarget()));
      return;
    }
    if (auto *host = plan.hostPlan(&op); host && host->fill) {
      emitFill(b, op, mapping, cast<memref::StoreOp>(host->fill));
      return;
    }
    beforeHostOp(b, op, mapping);
  }
  b.clone(op, mapping);
}

void GpuMemory::emitFill(OpBuilder &b, Operation &op, IRMapping &mapping,
                         memref::StoreOp store) {
  auto type = cast<MemRefType>(store.getMemRef().getType());
  Value root = getRootBuffer(module, store.getMemRef());
  Location loc = op.getLoc();
  Value value = mapping.lookupOrDefault(store.getValue());
  if (type.getElementType().isF32())
    value = b.create<arith::BitcastOp>(loc, b.getI32Type(), value);
  root = mapping.lookupOrDefault(root);
  Span whole = getSpan(
      b, loc, root, *getElementSize(module, cast<MemRefType>(root.getType())));
  Span span = getSpan(b, loc, mapping.lookupOrDefault(store.getMemRef()),
                      *getElementSize(module, type));
  Value isFilled;
  call(b, loc, "dhir_gpu_fill",
       {whole.ptr, whole.bytes, span.ptr, span.bytes, value}, b.getI32Type(),
       &isFilled);
  if (!isFilled)
    return; // An error was reported.
  Value onHost = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                         isFilled, makeI32(b, loc, 0));
  b.create<scf::IfOp>(loc, onHost, [&](OpBuilder &b, Location loc) {
    beforeHostOp(b, op, mapping);
    IRMapping hostMapping = mapping;
    b.clone(op, hostMapping);
    b.create<scf::YieldOp>(loc);
  });
}

void GpuMemory::emitCopy(OpBuilder &b, Location loc, Value source, Value target,
                         bool isPart) {
  if (!enabled) {
    memref::CopyOp::create(b, loc, source, target);
    return;
  }
  if (!emitBlockCopy(b, loc, source, target) &&
      !emitCopyTask(b, loc, source, target, isPart))
    emitHostCopy(b, loc, source, target);
}

void GpuMemory::emitHostCopy(OpBuilder &b, Location loc, Value source,
                             Value target) {
  read(b, loc, source);
  write(b, loc, target);
  memref::CopyOp::create(b, loc, source, target);
}

void GpuMemory::read(OpBuilder &b, Location loc, Value buffer) {
  if (enabled)
    hostAccess(b, loc, buffer, DHIR_GPU_READ);
}

void GpuMemory::write(OpBuilder &b, Location loc, Value buffer) {
  // A strided receive, a reduction or a conditional store may preserve gaps.
  if (enabled)
    hostAccess(b, loc, buffer, DHIR_GPU_WRITE);
}

void GpuMemory::discard(OpBuilder &b, Location loc, Value buffer) {
  if (!enabled)
    return;
  auto type = dyn_cast<MemRefType>(buffer.getType());
  auto bytes = type ? getElementSize(module, type) : std::nullopt;
  if (!bytes)
    return syncHost(b, loc);
  Span span = getSpan(b, loc, buffer, *bytes);
  call(b, loc, "dhir_gpu_discard", {span.ptr, span.bytes});
}

void GpuMemory::beforeHostOp(OpBuilder &b, Operation &op,
                             const IRMapping &mapping) {
  if (!enabled)
    return;
  auto *host = plan.hostPlan(&op);
  if (!host) {
    op.emitOpError("missing verified host access plan");
    failed = true;
    return;
  }
  if (host->sync)
    return syncHost(b, op.getLoc());
  if (host->discard)
    return discard(b, op.getLoc(), mapping.lookup(host->discard));
  for (auto [view, access] : host->uses)
    hostAccess(b, op.getLoc(), mapping.lookup(view), access);
}

// A copy between buffers that are one block each: the runtime makes it, on the
// device where the device has the newer contents.
bool GpuMemory::emitBlockCopy(OpBuilder &b, Location loc, Value source,
                              Value target) {
  auto sourceType = dyn_cast<MemRefType>(source.getType());
  auto targetType = dyn_cast<MemRefType>(target.getType());
  if (!sourceType || !targetType || !isOneBlock(sourceType) ||
      !isOneBlock(targetType) || !getElementSize(module, targetType))
    return false;
  int64_t elementBytes = *getElementSize(module, targetType);
  Value root = getRootBuffer(module, target);
  Span whole = getSpan(
      b, loc, root, *getElementSize(module, cast<MemRefType>(root.getType())));
  Span to = getSpan(b, loc, target, elementBytes);
  Span from = getSpan(b, loc, source, elementBytes);
  call(b, loc, "dhir_gpu_copy",
       {whole.ptr, whole.bytes, to.ptr, from.ptr, to.bytes});
  return true;
}

// A copy to or from a buffer with gaps, such as the inside of a padded image:
// if the source is newer on the device, a kernel makes it. It uses the whole
// buffers, as the next tasks probably do, or of a copy that `isPart` of one
// split over the nodes, only the memory from its first to its last element: the
// rest may be out of date on this node.
bool GpuMemory::emitCopyTask(OpBuilder &b, Location loc, Value source,
                             Value target, bool isPart) {
  auto sourceType = dyn_cast<MemRefType>(source.getType());
  auto targetType = dyn_cast<MemRefType>(target.getType());
  if (!sourceType || !targetType || !targetType.hasStaticShape() ||
      !sourceType.hasStaticShape() || targetType.getRank() == 0 ||
      llvm::is_contained(targetType.getShape(), 0) ||
      !getElementSize(module, sourceType) ||
      !getElementSize(module, targetType))
    return false;
  Value sourceRoot = getRootBuffer(module, source);
  Value targetRoot = getRootBuffer(module, target);
  // How the elements lie from the first one on, to which the kernel gets a
  // pointer: so the offset need not be known.
  auto getLayout = [&](MemRefType type,
                       Value root) -> std::optional<StridedLayoutAttr> {
    SmallVector<int64_t> strides;
    int64_t offset;
    auto rootType = cast<MemRefType>(root.getType());
    if (!rootType.getLayout().isIdentity() || !isOneBlock(rootType) ||
        !getElementSize(module, rootType) ||
        mlir::failed(type.getStridesAndOffset(strides, offset)) ||
        llvm::any_of(strides, [](int64_t stride) { return stride < 0; }))
      return std::nullopt; // Also for a dynamic stride, a negative number.
    return StridedLayoutAttr::get(type.getContext(), /*offset=*/0, strides);
  };
  std::optional<StridedLayoutAttr> sourceLayout =
      getLayout(sourceType, sourceRoot);
  std::optional<StridedLayoutAttr> targetLayout =
      getLayout(targetType, targetRoot);
  if (!sourceLayout || !targetLayout)
    return false;

  Span from = getSpan(b, loc, source, *getElementSize(module, sourceType));
  Value onDevice;
  call(b, loc, "dhir_gpu_copies_on_device", {from.ptr, from.bytes},
       b.getI32Type(), &onDevice);
  if (!onDevice)
    return true; // An error was reported.
  Value cond = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, onDevice,
                                       makeI32(b, loc, 0));
  auto makeCopy = [&](OpBuilder &b, Location loc) {
    Value usedSource = isPart ? source : sourceRoot;
    Value usedTarget = isPart ? target : targetRoot;
    taskUses(b, loc, usedSource, sourceRoot, DHIR_GPU_READ);
    // The task also writes what lies between the copied elements, as it was.
    taskUses(b, loc, usedTarget, targetRoot, DHIR_GPU_READ | DHIR_GPU_WRITE);
    Value from = acquirePart(b, loc, source, usedSource, 0, *sourceLayout);
    Value to = acquirePart(b, loc, target, usedTarget, 1, *targetLayout);
    int64_t rank = targetType.getRank();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    SmallVector<Value> sizes;
    for (int64_t size : targetType.getShape())
      sizes.push_back(b.create<arith::ConstantIndexOp>(loc, size));
    auto loop = b.create<scf::ParallelOp>(
        loc, SmallVector<Value>(rank, zero), sizes,
        SmallVector<Value>(rank, one),
        [&](OpBuilder &b, Location loc, ValueRange indices) {
          Value element = b.create<memref::LoadOp>(loc, from, indices);
          b.create<memref::StoreOp>(loc, element, to, indices);
        });
    copies.push_back(loop);
    call(b, loc, "dhir_gpu_task_done", {});
    b.create<scf::YieldOp>(loc);
  };
  b.create<scf::IfOp>(loc, cond, makeCopy, [&](OpBuilder &b, Location loc) {
    emitHostCopy(b, loc, source, target);
    b.create<scf::YieldOp>(loc);
  });
  return true;
}

LogicalResult mapDeviceCopies(ArrayRef<scf::ParallelOp> copies) {
  for (auto loop : copies)
    if (failed(tileAndMapForGpu(loop, loop->getParentOp())))
      return failure();
  return success();
}

// Announces that the next GPU task uses `buffer`, a memref without gaps that is
// part of `root`.
void GpuMemory::taskUses(OpBuilder &b, Location loc, Value buffer, Value root,
                         int32_t access) {
  auto getWholeSpan = [&](Value value) {
    return getSpan(b, loc, value,
                   *getElementSize(module, cast<MemRefType>(value.getType())));
  };
  Span span = getWholeSpan(buffer);
  Span whole = root == buffer ? span : getWholeSpan(root);
  call(b, loc, "dhir_gpu_task_uses",
       {whole.ptr, whole.bytes, span.ptr, span.bytes, makeI32(b, loc, access)});
}

// The device memory that the task's taskUses number `index` announced; null
// after an error.
Value GpuMemory::acquirePtr(OpBuilder &b, Location loc, int index) {
  Value ptr;
  call(b, loc, "dhir_gpu_acquire", {makeI32(b, loc, index)},
       LLVM::LLVMPointerType::get(b.getContext()), &ptr);
  return ptr;
}

// The element at `ptr`, in device memory, as a memref without dimensions.
static Value getDeviceElement(OpBuilder &b, Location loc, Value ptr,
                              Type type) {
  auto elementType = MemRefType::get({}, type);
  LLVMTypeConverter converter(b.getContext());
  Value descriptor =
      MemRefDescriptor::fromStaticShape(b, loc, converter, elementType, ptr);
  auto element =
      b.create<UnrealizedConversionCastOp>(loc, elementType, descriptor);
  element->setAttr(kDeviceMemoryAttrName, b.getUnitAttr());
  return element.getResult(0);
}

// The device memory of `view`, of static shape, as a memref of its shape and
// `layout`, whose offset is 0. The task's taskUses number `index` announced
// `used`, which is `view` or a buffer that it is a part of.
Value GpuMemory::acquirePart(OpBuilder &b, Location loc, Value view, Value used,
                             int index, StridedLayoutAttr layout) {
  Value ptr = acquirePtr(b, loc, index);
  if (!ptr)
    return view; // An error was reported.
  auto type = cast<MemRefType>(view.getType());
  if (used != view) {
    // As far into the device memory as the view is into the host's. The types
    // do not say how far: a memref.view moves the pointer, not the offset.
    auto getAddress = [&](Value buffer) -> Value {
      auto bufferType = cast<MemRefType>(buffer.getType());
      Span span = getSpan(b, loc, buffer, *getElementSize(module, bufferType));
      return b.create<LLVM::PtrToIntOp>(loc, b.getI64Type(), span.ptr);
    };
    Value viewAddress = getAddress(view), usedAddress = getAddress(used);
    Value distance = b.create<arith::SubIOp>(loc, viewAddress, usedAddress);
    ptr = b.create<LLVM::GEPOp>(loc, ptr.getType(), b.getI8Type(), ptr,
                                ValueRange{distance});
  }
  return b.create<memref::ReinterpretCastOp>(
      loc, MemRefType::get(type.getShape(), type.getElementType(), layout),
      getDeviceElement(b, loc, ptr, type.getElementType()), b.getIndexAttr(0),
      getAsIndexOpFoldResult(b.getContext(), type.getShape()),
      getAsIndexOpFoldResult(b.getContext(), layout.getStrides()));
}

// The device memory of `buffer`, which the task's taskUses number `index`
// announced, as a memref of its shape and the identity layout.
Value GpuMemory::acquire(OpBuilder &b, Location loc, Value buffer, int index) {
  Value ptr = acquirePtr(b, loc, index);
  if (!ptr)
    return buffer; // An error was reported.
  auto type = cast<MemRefType>(buffer.getType());
  Value element = getDeviceElement(b, loc, ptr, type.getElementType());

  SmallVector<OpFoldResult> sizes(type.getRank()), strides(type.getRank());
  OpFoldResult stride = b.getIndexAttr(1);
  for (int64_t d = type.getRank() - 1; d >= 0; --d) {
    strides[d] = stride;
    sizes[d] = b.getIndexAttr(type.getDimSize(d));
    if (type.isDynamicDim(d))
      sizes[d] = b.create<memref::DimOp>(loc, buffer, d).getResult();
    if (d == 0)
      break;
    std::optional<int64_t> staticStride = getConstantIntValue(stride);
    if (staticStride && !type.isDynamicDim(d))
      stride = b.getIndexAttr(*staticStride * type.getDimSize(d));
    else
      stride = b.create<arith::MulIOp>(
                    loc, getValueOrCreateConstantIndexOp(b, loc, stride),
                    getValueOrCreateConstantIndexOp(b, loc, sizes[d]))
                   .getResult();
  }
  auto identityType = MemRefType::get(type.getShape(), type.getElementType());
  return b.create<memref::ReinterpretCastOp>(loc, identityType, element,
                                             b.getIndexAttr(0), sizes, strides);
}

// Dynamic allocations need the same checked product as the transfer.
// Check suffixes in descriptor order so an outer empty axis cannot hide
// an unrepresentable stride in the packed temporary.
static void checkDeviceSize(OpBuilder &b, Location loc,
                            const DeviceBinding &binding,
                            ArrayRef<Value> sizes) {
  RuntimeMemoryGuards guard(b, loc);
  Value bytes = arith::ConstantIntOp::create(b, loc, binding.elementBytes, 64);
  for (int64_t dim : llvm::reverse(binding.deviceType.getShape())) {
    Value extent;
    if (ShapedType::isDynamic(dim)) {
      extent = guard.i64(sizes.back());
      sizes = sizes.drop_back();
      guard.require(guard.cmp(arith::CmpIPredicate::sge, extent, guard.zero));
    } else
      extent = arith::ConstantIntOp::create(b, loc, dim, 64);
    bytes = guard.mul(bytes, extent);
    guard.require(guard.cmp(arith::CmpIPredicate::sge, bytes, guard.zero));
  }
  cf::AssertOp::create(b, loc, guard.valid, "invalid GPU staging extent");
}

LogicalResult GpuMemory::emitGpuTask(OpBuilder &b, Location loc,
                                     const DevicePlan &device,
                                     DeviceScope &scope, IRMapping &mapping,
                                     function_ref<void()> emitBody) {
  assert(enabled);
  DeviceScope next;
  int32_t index = 0;
  for (const auto &slot : device.buffers) {
    Value buffer = mapping.lookupOrNull(slot.value);
    if (!buffer || buffer.getType() != slot.value.getType())
      return emitError(loc,
                       "missing or incompatible host binding for GPU staging");
    if (slot.readAlias) {
      next.slots.push_back(next.slots[*slot.readAlias]);
      continue;
    }
    int32_t previous = -1;
    if (slot.fromPrevious)
      previous = scope.slots[*slot.fromPrevious].index;
    auto type = slot.deviceType;
    SmallVector<Value> sizes;
    for (int64_t i = 0; i < type.getRank(); ++i)
      if (type.isDynamicDim(i))
        sizes.push_back(memref::DimOp::create(b, loc, buffer, i));
    if (!sizes.empty())
      checkDeviceSize(b, loc, slot, sizes);
    Value host = buffer;
    int32_t access = slot.access;
    if (slot.host == HostTransfer::Pack) {
      if (slot.fromPrevious) {
        host = scope.slots[*slot.fromPrevious].host;
      } else {
        host = memref::AllocOp::create(b, loc, type, sizes);
        if (slot.upload) {
          read(b, loc, buffer);
          memref::CopyOp::create(b, loc, buffer, host);
        }
      }
      access = (access & ~DHIR_GPU_CONSTANT) | DHIR_GPU_TEMPORARY;
    }
    // Resolve the root *after* rebinding. A private peer snapshot has a
    // different lifetime and address from the caller's original argument.
    taskUses(b, loc, host, getRootBuffer(module, host), access);
    if (slot.retain || slot.fromPrevious)
      call(b, loc, "dhir_gpu_task_link",
           {makeI32(b, loc, previous), makeI32(b, loc, slot.retain),
            makeI32(b, loc, (access & DHIR_GPU_WRITE) && !slot.download)});
    next.slots.push_back({buffer, host, index++});
  }
  if (failed)
    return failure();
  for (auto [slot, storage] : llvm::zip_equal(device.buffers, next.slots)) {
    Value ptr = slot.readAlias
                    ? mapping.lookup(device.buffers[*slot.readAlias].value)
                    : acquire(b, loc, storage.host, storage.index);
    if (failed || ptr.getType() != slot.deviceType)
      return failure();
    mapping.map(slot.value, ptr);
  }
  emitBody();
  call(b, loc, "dhir_gpu_task_done", {});
  for (auto [slot, storage] : llvm::zip_equal(device.buffers, next.slots)) {
    if (slot.host != HostTransfer::Pack || slot.readAlias)
      continue;
    if (slot.download) {
      write(b, loc, storage.buffer);
      memref::CopyOp::create(b, loc, storage.host, storage.buffer);
    }
    if (!slot.retain)
      memref::DeallocOp::create(b, loc, storage.host);
  }
  scope = std::move(next);
  return failure(failed);
}

void GpuMemory::beforeExchange(OpBuilder &b, Location loc, Value region,
                               int owner, Value node, bool toAllNodes) {
  if (!enabled)
    return;
  std::optional<int64_t> elementBytes =
      getElementSize(module, cast<MemRefType>(region.getType()));
  if (!elementBytes) {
    syncHost(b, loc);
    return;
  }
  Span span = getSpan(b, loc, region, *elementBytes);
  call(b, loc, "dhir_gpu_before_exchange",
       {span.ptr, span.bytes, makeI32(b, loc, owner), node,
        makeI32(b, loc, toAllNodes)});
}

Value makeHasWork(OpBuilder &b, Location loc, const DevicePlan *device,
                  const IRMapping &mapping) {
  if (!device)
    return {};
  Value hasWork;
  for (Value write : device->work) {
    Value buffer = mapping.lookup(write);
    auto type = cast<MemRefType>(write.getType());
    Value zero = arith::ConstantIndexOp::create(b, loc, 0);
    Value hasElements;
    if (llvm::is_contained(type.getShape(), 0))
      hasElements = arith::ConstantIntOp::create(b, loc, 0, 1);
    for (int64_t i = 0; i < type.getRank(); ++i) {
      if (!type.isDynamicDim(i))
        continue;
      Value isPositive =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt,
                                memref::DimOp::create(b, loc, buffer, i), zero);
      hasElements = hasElements
                        ? arith::AndIOp::create(b, loc, hasElements, isPositive)
                        : isPositive;
    }
    hasWork = hasWork ? arith::OrIOp::create(b, loc, hasWork, hasElements)
                      : hasElements;
  }
  return hasWork;
}

} // namespace dhir
} // namespace mlir
