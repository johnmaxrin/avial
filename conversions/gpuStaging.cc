#include "conversions/gpuStaging.h"

#include "analysis/bodyWrites.h"
#include "conversions/mapGpuTasks.h"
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
#include "llvm/ADT/SetVector.h"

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
  while (auto view = root.getDefiningOp<ViewLikeOpInterface>())
    root = view.getViewSource();
  auto type = dyn_cast<MemRefType>(root.getType());
  return type && isOneBlock(type) && getElementSize(module, type) ? root
                                                                  : value;
}

// Whether `value` can only be (a view of) a constant global.
static bool isConstantData(Value value) {
  SmallVector<Value> bases;
  return collectUnderlyingMemRefs(value, bases) &&
         llvm::all_of(bases, [](Value base) {
           auto get = base.getDefiningOp<memref::GetGlobalOp>();
           if (!get)
             return false;
           auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
               get, get.getNameAttr());
           return global && global.getConstant();
         });
}

// Whether `value` can only be (a view of) a buffer the program allocates.
static bool isAllocatedHere(Value value) {
  SmallVector<Value> bases;
  return collectUnderlyingMemRefs(value, bases) &&
         llvm::all_of(bases, [](Value base) {
           return base.getDefiningOp<memref::AllocOp>() ||
                  base.getDefiningOp<memref::AllocaOp>();
         });
}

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
  Value first = getFirstElementPtr(b, loc, buffer, elementBytes);
  auto constant = [&](int64_t value) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, value);
  };
  auto toI64 = [&](Value index) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getI64Type(), index);
  };
  if (type.hasStaticShape() && type.getNumElements() == 0)
    return {first, toI64(constant(0))};

  if (getContiguity(type) == Contiguity::Contiguous) {
    if (type.hasStaticShape())
      return {first, toI64(constant(type.getNumElements() * elementBytes))};
    Value bytes = constant(elementBytes);
    for (int64_t d = 0; d < type.getRank(); ++d)
      bytes = b.create<arith::MulIOp>(loc, bytes,
                                      b.create<memref::DimOp>(loc, buffer, d));
    return {first, toI64(bytes)};
  }

  // The last element of each dimension lies (size - 1) * stride from its first,
  // which is before it if the stride is negative.
  SmallVector<int64_t> strides;
  int64_t offset;
  if (type.hasStaticShape() &&
      succeeded(type.getStridesAndOffset(strides, offset)) &&
      llvm::all_of(strides, [](int64_t stride) { return stride >= 0; })) {
    int64_t last = 0;
    for (auto [size, stride] : llvm::zip_equal(type.getShape(), strides))
      last += (size - 1) * stride;
    return {first, toI64(constant((last + 1) * elementBytes))};
  }
  auto metadata = b.create<memref::ExtractStridedMetadataOp>(loc, buffer);
  Value zero = constant(0), one = constant(1);
  Value lowest = zero, highest = one;
  Value isEmpty = b.create<arith::ConstantIntOp>(loc, 0, 1);
  for (auto [size, stride] :
       llvm::zip_equal(metadata.getSizes(), metadata.getStrides())) {
    Value distance = b.create<arith::MulIOp>(
        loc, b.create<arith::SubIOp>(loc, size, one), stride);
    lowest = b.create<arith::AddIOp>(
        loc, lowest, b.create<arith::MinSIOp>(loc, distance, zero));
    highest = b.create<arith::AddIOp>(
        loc, highest, b.create<arith::MaxSIOp>(loc, distance, zero));
    isEmpty = b.create<arith::OrIOp>(
        loc, isEmpty,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size, zero));
  }
  Value scale = constant(elementBytes);
  Value start = toI64(b.create<arith::MulIOp>(loc, lowest, scale));
  Value bytes = b.create<arith::MulIOp>(
      loc, b.create<arith::SubIOp>(loc, highest, lowest), scale);
  bytes = b.create<arith::SelectOp>(loc, isEmpty, zero, bytes);
  Value ptr = b.create<LLVM::GEPOp>(loc, first.getType(), b.getI8Type(), first,
                                    ValueRange{start});
  return {ptr, toI64(bytes)};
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

// Whether the scf.for nest `op` writes every element of `buffer`, by a store at
// the nest's induction variables.
static bool overwritesBuffer(Operation &op, Value buffer) {
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!isa<scf::ForOp>(op) || !type || !type.hasStaticShape() ||
      getContiguity(type) != Contiguity::Contiguous)
    return false;
  return op
      .walk([&](memref::StoreOp store) {
        if (store.getMemRef() != buffer)
          return WalkResult::advance();
        // The size of the buffer's dimension each loop runs over.
        llvm::SmallDenseMap<Value, int64_t> sizes;
        for (auto [index, size] :
             llvm::zip_equal(store.getIndices(), type.getShape()))
          if (!sizes.try_emplace(index, size).second)
            return WalkResult::advance();
        for (Operation *parent = store->getParentOp();;
             parent = parent->getParentOp()) {
          auto loop = dyn_cast<scf::ForOp>(parent);
          if (!loop)
            return WalkResult::advance();
          std::optional<int64_t> lower =
              getConstantIntValue(loop.getLowerBound());
          std::optional<int64_t> upper =
              getConstantIntValue(loop.getUpperBound());
          std::optional<int64_t> step = getConstantIntValue(loop.getStep());
          if (!lower || !upper || !step || *lower >= *upper)
            return WalkResult::advance();
          if (auto it = sizes.find(loop.getInductionVar()); it != sizes.end()) {
            if (*lower != 0 || *upper != it->second || *step != 1)
              return WalkResult::advance();
            sizes.erase(it);
          }
          if (parent == &op)
            break;
        }
        return sizes.empty() ? WalkResult::interrupt() : WalkResult::advance();
      })
      .wasInterrupted();
}

void GpuMemory::cloneHostOp(OpBuilder &b, Operation &op, IRMapping &mapping) {
  auto copy = dyn_cast<memref::CopyOp>(op);
  if (enabled && copy &&
      (emitBlockCopy(b, copy, mapping) || emitCopyTask(b, copy, mapping)))
    return;
  if (enabled)
    beforeHostOp(b, op, mapping);
  b.clone(op, mapping);
}

void GpuMemory::beforeHostOp(OpBuilder &b, Operation &op,
                             const IRMapping &mapping) {
  Location loc = op.getLoc();
  SmallVector<Value> reads, writes;
  bool touchesUnknown = false;
  if (!collectMemoryEffects(&op, reads, writes, touchesUnknown))
    return;

  if (auto dealloc = dyn_cast<memref::DeallocOp>(op)) {
    Value buffer = mapping.lookupOrDefault(dealloc.getMemref());
    auto type = dyn_cast<MemRefType>(buffer.getType());
    if (std::optional<int64_t> elementBytes =
            type ? getElementSize(module, type) : std::nullopt) {
      Span span = getSpan(b, loc, buffer, *elementBytes);
      call(b, loc, "dhir_gpu_discard", {span.ptr, span.bytes});
      return;
    }
    touchesUnknown = true;
  }
  if (touchesUnknown) {
    syncHost(b, loc);
    return;
  }

  llvm::SetVector<Value> used(reads.begin(), reads.end());
  used.insert(writes.begin(), writes.end());
  for (Value buffer : used) {
    int32_t access = 0;
    if (llvm::is_contained(reads, buffer))
      access |= DHIR_GPU_READ;
    if (llvm::is_contained(writes, buffer))
      access |= DHIR_GPU_WRITE;
    else if (isConstantData(buffer))
      continue;
    if (access == DHIR_GPU_WRITE && overwritesBuffer(op, buffer))
      access |= DHIR_GPU_OVERWRITE;
    if ((access & DHIR_GPU_WRITE) && isAllocatedHere(buffer))
      access |= DHIR_GPU_PAGEABLE;
    hostAccess(b, loc, mapping.lookupOrDefault(buffer), access);
  }
}

// A copy between buffers that are one block each: the runtime makes it, on the
// device where the device has the newer contents.
bool GpuMemory::emitBlockCopy(OpBuilder &b, memref::CopyOp copy,
                              const IRMapping &mapping) {
  Value source = mapping.lookupOrDefault(copy.getSource());
  Value target = mapping.lookupOrDefault(copy.getTarget());
  auto sourceType = dyn_cast<MemRefType>(source.getType());
  auto targetType = dyn_cast<MemRefType>(target.getType());
  if (!sourceType || !targetType || !isOneBlock(sourceType) ||
      !isOneBlock(targetType) || !getElementSize(module, targetType))
    return false;
  Location loc = copy.getLoc();
  int64_t elementBytes = *getElementSize(module, targetType);
  Value root = mapping.lookupOrDefault(getRootBuffer(module, copy.getTarget()));
  Span whole = getSpan(
      b, loc, root, *getElementSize(module, cast<MemRefType>(root.getType())));
  Span to = getSpan(b, loc, target, elementBytes);
  Span from = getSpan(b, loc, source, elementBytes);
  call(b, loc, "dhir_gpu_copy",
       {whole.ptr, whole.bytes, to.ptr, from.ptr, to.bytes});
  return true;
}

// Marks the loops of a copy that a GPU task makes.
static constexpr llvm::StringLiteral kDeviceCopyAttrName = "dhir.device_copy";

// A copy to or from a buffer with gaps, such as the inside of a padded image:
// if the source is newer on the device, a kernel makes it.
bool GpuMemory::emitCopyTask(OpBuilder &b, memref::CopyOp copy,
                             const IRMapping &mapping) {
  Location loc = copy.getLoc();
  auto sourceType = dyn_cast<MemRefType>(copy.getSource().getType());
  auto targetType = dyn_cast<MemRefType>(copy.getTarget().getType());
  if (!sourceType || !targetType || !targetType.hasStaticShape() ||
      !sourceType.hasStaticShape() || targetType.getRank() == 0 ||
      targetType.getNumElements() == 0)
    return false;
  // The views that lead from each buffer's root to it, outermost last.
  auto getViews = [&](Value value, Value &root) {
    root = getRootBuffer(module, value);
    SmallVector<Operation *> views;
    for (Value v = value; v != root;) {
      views.push_back(v.getDefiningOp());
      v = cast<ViewLikeOpInterface>(views.back()).getViewSource();
    }
    auto type = dyn_cast<MemRefType>(root.getType());
    return type && type.getLayout().isIdentity() && isOneBlock(type) &&
                   getElementSize(module, type)
               ? std::optional(views)
               : std::nullopt;
  };
  Value sourceRoot, targetRoot;
  auto sourceViews = getViews(copy.getSource(), sourceRoot);
  auto targetViews = getViews(copy.getTarget(), targetRoot);
  if (!sourceViews || !targetViews)
    return false;

  Span from = getSpan(b, loc, mapping.lookupOrDefault(copy.getSource()),
                      *getElementSize(module, sourceType));
  Value onDevice;
  call(b, loc, "dhir_gpu_copies_on_device", {from.ptr, from.bytes},
       b.getI32Type(), &onDevice);
  if (!onDevice)
    return true; // An error was reported.
  Value cond = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, onDevice,
                                       makeI32(b, loc, 0));
  auto makeCopy = [&](OpBuilder &b, Location loc) {
    Value sourceBuffer = mapping.lookupOrDefault(sourceRoot);
    Value targetBuffer = mapping.lookupOrDefault(targetRoot);
    taskUses(b, loc, sourceBuffer, sourceBuffer, DHIR_GPU_READ);
    // The task also writes what lies between the copied elements, as it was.
    taskUses(b, loc, targetBuffer, targetBuffer,
             DHIR_GPU_READ | DHIR_GPU_WRITE);
    // The same views of the device copies of the roots.
    auto getDeviceView = [&](Value value, Value root, Value buffer, int index,
                             ArrayRef<Operation *> views) {
      IRMapping deviceMapping = mapping;
      deviceMapping.map(root, acquire(b, loc, buffer, index));
      for (Operation *view : llvm::reverse(views))
        b.clone(*view, deviceMapping);
      return deviceMapping.lookup(value);
    };
    Value source = getDeviceView(copy.getSource(), sourceRoot, sourceBuffer, 0,
                                 *sourceViews);
    Value target = getDeviceView(copy.getTarget(), targetRoot, targetBuffer, 1,
                                 *targetViews);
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
          Value element = b.create<memref::LoadOp>(loc, source, indices);
          b.create<memref::StoreOp>(loc, element, target, indices);
        });
    loop->setAttr(kDeviceCopyAttrName, b.getUnitAttr());
    call(b, loc, "dhir_gpu_task_done", {});
    b.create<scf::YieldOp>(loc);
  };
  b.create<scf::IfOp>(loc, cond, makeCopy, [&](OpBuilder &b, Location loc) {
    beforeHostOp(b, *copy, mapping);
    IRMapping hostMapping = mapping;
    b.clone(*copy, hostMapping);
    b.create<scf::YieldOp>(loc);
  });
  return true;
}

LogicalResult mapDeviceCopies(ModuleOp module) {
  SmallVector<scf::ParallelOp> loops;
  module.walk([&](scf::ParallelOp loop) {
    if (loop->removeAttr(kDeviceCopyAttrName))
      loops.push_back(loop);
  });
  for (scf::ParallelOp loop : loops)
    if (failed(tileAndMapForGpu(loop)))
      return failure();
  return success();
}

// Whether `task` writes every element of its output `value` without reading any
// first, so that the device copy need not start with the buffer's contents.
static bool overwritesOutput(const TaskOpInfo &task, Value value) {
  if (llvm::is_contained(task.reads, value) ||
      llvm::is_contained(task.capturedReads, value) ||
      !llvm::is_contained(task.writes, value))
    return false;
  auto attr = task.op->getAttrOfType<DenseI64ArrayAttr>("overwrittenOutputs");
  if (!attr)
    return false;
  for (auto [index, write] : llvm::enumerate(task.writes))
    if (write == value &&
        !llvm::is_contained(attr.asArrayRef(), static_cast<int64_t>(index)))
      return false;
  return true;
}

// The buffers `task` uses. capturedReads: those the body uses without taking
// them as operands, such as a constant table that torch-mlir's embedding lookup
// loads from. A kernel cannot read them on the host.
static llvm::SetVector<Value> getTaskBuffers(const TaskOpInfo &task) {
  llvm::SetVector<Value> buffers;
  buffers.insert(task.writes.begin(), task.writes.end());
  buffers.insert(task.reads.begin(), task.reads.end());
  buffers.insert(task.capturedReads.begin(), task.capturedReads.end());
  return buffers;
}

// How `task` uses `buffer`. The body may also write buffers that are not
// outputs (on one node).
static int32_t getTaskAccess(const TaskOpInfo &task, Value buffer) {
  if (overwritesOutput(task, buffer))
    return DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE;
  bool isWritten = llvm::is_contained(task.writes, buffer) ||
                   llvm::is_contained(task.capturedWrites, buffer);
  return DHIR_GPU_READ | (isWritten ? DHIR_GPU_WRITE : 0);
}

void GpuMemory::beforeCpuTask(OpBuilder &b, Location loc,
                              const TaskOpInfo &task,
                              const IRMapping &mapping) {
  if (!enabled)
    return;
  // What it reads first: an output it overwrites may be the same memory as an
  // input, whose contents must be copied back before they count as old.
  llvm::SetVector<Value> buffers = getTaskBuffers(task);
  SmallVector<Value> ordered(buffers.begin(), buffers.end());
  std::stable_partition(ordered.begin(), ordered.end(), [&](Value buffer) {
    return (getTaskAccess(task, buffer) & DHIR_GPU_READ) != 0;
  });
  for (Value buffer : ordered) {
    int32_t access = getTaskAccess(task, buffer);
    if (!(access & DHIR_GPU_WRITE) && isConstantData(buffer))
      continue;
    // The elements between those of a buffer with gaps are not overwritten.
    auto type = dyn_cast<MemRefType>(buffer.getType());
    if (!type || getContiguity(type) != Contiguity::Contiguous)
      access &= ~DHIR_GPU_OVERWRITE;
    hostAccess(b, loc, mapping.lookupOrDefault(buffer), access);
  }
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

// The device memory of `buffer`, which the task's taskUses number `index`
// announced, as a memref of its shape and identity layout.
Value GpuMemory::acquire(OpBuilder &b, Location loc, Value buffer, int index) {
  auto type = cast<MemRefType>(buffer.getType());
  Value ptr;
  call(b, loc, "dhir_gpu_acquire", {makeI32(b, loc, index)},
       LLVM::LLVMPointerType::get(b.getContext()), &ptr);
  if (!ptr)
    return buffer; // An error was reported.

  auto elementType = MemRefType::get({}, type.getElementType());
  LLVMTypeConverter converter(b.getContext());
  Value descriptor =
      MemRefDescriptor::fromStaticShape(b, loc, converter, elementType, ptr);
  auto element =
      b.create<UnrealizedConversionCastOp>(loc, elementType, descriptor);
  element->setAttr(kDeviceMemoryAttrName, b.getUnitAttr());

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
  return b.create<memref::ReinterpretCastOp>(loc, identityType,
                                             element.getResult(0),
                                             b.getIndexAttr(0), sizes, strides);
}

void GpuMemory::emitGpuTask(OpBuilder &b, Location loc, const TaskOpInfo &task,
                            const IRMapping &mapping,
                            function_ref<void(IRMapping &)> emitBody) {
  assert(enabled && "a schedule with GPU tasks keeps track of device memory");
  SmallVector<Temporary> temporaries;
  // The task's buffers, and the host memory each is copied from. The library
  // hears of all of them before it gives any of them device memory, so that it
  // can tell whether they fit.
  SmallVector<std::pair<Value, Value>> used;
  for (Value original : getTaskBuffers(task)) {
    Value buffer = mapping.lookupOrNull(original);
    if (!buffer)
      continue;
    auto type = cast<MemRefType>(buffer.getType());
    std::optional<int64_t> elementBytes = getElementSize(module, type);
    if (!elementBytes) {
      emitError(loc) << "a GPU task cannot use a buffer of type " << type;
      failed = true;
      continue;
    }

    int32_t access = getTaskAccess(task, original);
    if (isOneBlock(type)) {
      if (!(access & DHIR_GPU_WRITE) && isConstantData(original))
        access |= DHIR_GPU_CONSTANT;
      taskUses(b, loc, buffer,
               mapping.lookupOrDefault(getRootBuffer(module, original)),
               access);
      used.push_back({original, buffer});
      continue;
    }

    SmallVector<Value> dynamicSizes;
    for (int64_t d = 0; d < type.getRank(); ++d)
      if (type.isDynamicDim(d))
        dynamicSizes.push_back(b.create<memref::DimOp>(loc, buffer, d));
    Value copy = b.create<memref::AllocOp>(
        loc, MemRefType::get(type.getShape(), type.getElementType()),
        dynamicSizes);
    if (access & DHIR_GPU_READ) {
      hostAccess(b, loc, buffer, DHIR_GPU_READ);
      b.create<memref::CopyOp>(loc, buffer, copy);
    }
    temporaries.push_back({buffer, copy, (access & DHIR_GPU_WRITE) != 0});
    taskUses(b, loc, copy, copy, access | DHIR_GPU_TEMPORARY);
    used.push_back({original, copy});
  }

  IRMapping taskMapping = mapping;
  for (auto [index, buffer] : llvm::enumerate(used))
    taskMapping.map(buffer.first, acquire(b, loc, buffer.second, index));
  emitBody(taskMapping);

  call(b, loc, "dhir_gpu_task_done", {});
  for (const Temporary &temporary : temporaries) {
    if (temporary.isWritten) {
      hostAccess(b, loc, temporary.buffer, DHIR_GPU_WRITE);
      b.create<memref::CopyOp>(loc, temporary.copy, temporary.buffer);
    }
    b.create<memref::DeallocOp>(loc, temporary.copy);
  }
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

Value makeHasWork(OpBuilder &b, Location loc, const TaskOpInfo &task,
                  const IRMapping &mapping) {
  if (!task.isGPU() || !task.capturedWrites.empty() ||
      llvm::any_of(task.writes, [](Value write) {
        auto type = dyn_cast<MemRefType>(write.getType());
        return !type || type.hasStaticShape();
      }))
    return nullptr;
  Value hasWork;
  for (Value write : task.writes) {
    Value buffer = mapping.lookupOrDefault(write);
    auto type = cast<MemRefType>(write.getType());
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value hasElements;
    for (int64_t i = 0; i < type.getRank(); ++i) {
      if (!type.isDynamicDim(i))
        continue;
      Value isPositive = b.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt,
          b.create<memref::DimOp>(loc, buffer, i), zero);
      hasElements = hasElements
                        ? b.create<arith::AndIOp>(loc, hasElements, isPositive)
                        : isPositive;
    }
    hasWork = hasWork ? b.create<arith::OrIOp>(loc, hasWork, hasElements)
                      : hasElements;
  }
  return hasWork;
}

} // namespace dhir
} // namespace mlir
