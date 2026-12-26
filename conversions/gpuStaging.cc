#include "conversions/gpuStaging.h"
#include "conversions/runtimeMemoryGuards.h"
#include "includes/mpiExchange.h"

#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir::dhir {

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

// gpu.memcpy uses the aligned pointer without applying the memref offset.
// The planned descriptor points to the view's first element instead.
static Value firstElementView(OpBuilder &b, Location loc, Value buffer,
                              const DeviceBinding &binding) {
  LLVMTypeConverter converter(b.getContext());
  Value descriptor = MemRefDescriptor::fromStaticShape(
      b, loc, converter, binding.deviceType,
      getFirstElementPtr(b, loc, buffer, binding.elementBytes));
  return UnrealizedConversionCastOp::create(b, loc, binding.deviceType,
                                            descriptor)
      .getResult(0);
}

LogicalResult DeviceScope::stage(OpBuilder &b, Location loc,
                                 const DevicePlan &plan,
                                 IRMapping &rankMapping) {
  for (const DeviceBinding &binding : plan.buffers) {
    Value buffer = rankMapping.lookupOrNull(binding.value);
    if (!buffer || buffer.getType() != binding.value.getType())
      return emitError(loc,
                       "missing or incompatible host binding for GPU staging");
    auto type = binding.deviceType;
    Value device;
    if (binding.readAlias) {
      device = staged[*binding.readAlias].device;
      rankMapping.map(binding.value, device);
      staged.push_back({buffer, {}, device});
      continue;
    }
    if (binding.fromPrevious) {
      device = retained[*binding.fromPrevious];
      if (!device || device.getType() != type)
        return emitError(loc, "missing planned GPU tile");
      if (!binding.download) {
        rankMapping.map(binding.value, device);
        staged.push_back({buffer, {}, device});
        continue;
      }
    }
    SmallVector<Value> sizes;
    for (int64_t i = 0; i < type.getRank(); ++i)
      if (type.isDynamicDim(i))
        sizes.push_back(memref::DimOp::create(b, loc, buffer, i));
    if (!sizes.empty())
      checkDeviceSize(b, loc, binding, sizes);
    Value host;
    if (binding.upload || binding.download) {
      switch (binding.host) {
      case HostTransfer::Direct:
        host = buffer;
        break;
      case HostTransfer::FirstElement:
        host = firstElementView(b, loc, buffer, binding);
        break;
      case HostTransfer::Pack:
        host = memref::AllocOp::create(b, loc, type, sizes);
        if (binding.upload)
          memref::CopyOp::create(b, loc, buffer, host);
        break;
      }
    }
    if (!device)
      device = gpu::AllocOp::create(b, loc, TypeRange(type), ValueRange{},
                                    sizes, ValueRange{})
                   .getMemref();
    if (binding.upload)
      gpu::MemcpyOp::create(b, loc, TypeRange{}, ValueRange{}, device, host);
    rankMapping.map(binding.value, device);
    staged.push_back({buffer, host, device});
  }
  return success();
}

void DeviceScope::finish(OpBuilder &b, Location loc, const DevicePlan &plan) {
  for (auto [binding, storage] : llvm::zip_equal(plan.buffers, staged)) {
    if (!binding.download)
      continue;
    gpu::MemcpyOp::create(b, loc, TypeRange{}, ValueRange{}, storage.host,
                          storage.device);
    if (binding.host == HostTransfer::Pack)
      memref::CopyOp::create(b, loc, storage.host, storage.buffer);
  }
  retained.clear();
  for (auto [binding, storage] : llvm::zip_equal(plan.buffers, staged)) {
    retained.push_back(binding.retain ? storage.device : Value());
    if (!binding.retain && !binding.readAlias)
      gpu::DeallocOp::create(b, loc, TypeRange{}, ValueRange{}, storage.device);
    if (binding.host == HostTransfer::Pack && storage.host)
      memref::DeallocOp::create(b, loc, storage.host);
  }
  staged.clear();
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

} // namespace mlir::dhir
