#include "conversions/gpuStaging.h"

#include "includes/memrefLayout.h"
#include "includes/mpiExchange.h"

#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {
namespace dhir {

// `buffer` as a memref of identity layout, or null if it has none. gpu.memcpy
// is lowered to one copy that starts at the aligned pointer, without the
// memref's offset, so a contiguous view (such as some rows of a buffer) is
// given a descriptor that points to its first element.
static Value getIdentityLayoutView(OpBuilder &b, Location loc, Value buffer) {
  auto type = cast<MemRefType>(buffer.getType());
  if (type.getLayout().isIdentity())
    return buffer;
  if (!type.hasStaticShape() || type.getMemorySpace() ||
      getContiguity(type) != Contiguity::Contiguous)
    return nullptr;
  FailureOr<int64_t> bytes = getElementBytes(
      b.getInsertionBlock()->getParentOp(), loc, type.getElementType());
  if (failed(bytes))
    return nullptr;
  auto identityType = MemRefType::get(type.getShape(), type.getElementType());
  LLVMTypeConverter converter(b.getContext());
  Value descriptor = MemRefDescriptor::fromStaticShape(
      b, loc, converter, identityType,
      getFirstElementPtr(b, loc, buffer, *bytes));
  return b.create<UnrealizedConversionCastOp>(loc, identityType, descriptor)
      .getResult(0);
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

SmallVector<StagedBuffer> stageGpuBuffers(OpBuilder &b, Location loc,
                                          const TaskOpInfo &task,
                                          IRMapping &rankMapping) {
  // capturedReads: buffers the body uses without taking them as operands, such
  // as a constant table that torch-mlir's embedding lookup loads from. The
  // kernel cannot read them on the host.
  llvm::SetVector<Value> originals;
  originals.insert(task.writes.begin(), task.writes.end());
  // Scalar inputs already have an SSA mapping and require no device buffer.
  for (Value value : task.reads)
    if (isa<MemRefType>(value.getType()))
      originals.insert(value);
  originals.insert(task.capturedReads.begin(), task.capturedReads.end());

  SmallVector<StagedBuffer> staged;
  for (Value original : originals) {
    StagedBuffer s;
    s.original = original;
    s.buffer = rankMapping.lookupOrNull(original);
    if (!s.buffer)
      continue;

    auto type = cast<MemRefType>(s.buffer.getType());
    SmallVector<Value> dynamicSizes;
    for (int64_t i = 0; i < type.getRank(); ++i)
      if (type.isDynamicDim(i))
        dynamicSizes.push_back(b.create<memref::DimOp>(loc, s.buffer, i));
    auto identityType =
        MemRefType::get(type.getShape(), type.getElementType(),
                        MemRefLayoutAttrInterface{}, type.getMemorySpace());

    bool copyIn = !overwritesOutput(task, original);
    s.host = getIdentityLayoutView(b, loc, s.buffer);
    if (!s.host) {
      s.isTemporary = true;
      s.host = b.create<memref::AllocOp>(loc, identityType, dynamicSizes);
      if (copyIn)
        b.create<memref::CopyOp>(loc, s.buffer, s.host);
    }
    s.device = b.create<gpu::AllocOp>(loc, TypeRange(identityType),
                                      ValueRange{}, dynamicSizes, ValueRange{})
                   .getMemref();
    if (copyIn)
      b.create<gpu::MemcpyOp>(loc, TypeRange{}, ValueRange{}, s.device, s.host);
    rankMapping.map(original, s.device);
    staged.push_back(s);
  }
  return staged;
}

void unstageGpuBuffers(OpBuilder &b, Location loc, const TaskOpInfo &task,
                       ArrayRef<StagedBuffer> staged) {
  for (const StagedBuffer &s : staged) {
    // The body may also write buffers that are not outputs (on one node).
    if (!llvm::is_contained(task.writes, s.original) &&
        !llvm::is_contained(task.capturedWrites, s.original))
      continue;
    b.create<gpu::MemcpyOp>(loc, TypeRange{}, ValueRange{}, s.host, s.device);
    if (s.isTemporary)
      b.create<memref::CopyOp>(loc, s.host, s.buffer);
  }
  for (const StagedBuffer &s : staged) {
    b.create<gpu::DeallocOp>(loc, TypeRange{}, ValueRange{}, s.device);
    if (s.isTemporary)
      b.create<memref::DeallocOp>(loc, s.host);
  }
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
