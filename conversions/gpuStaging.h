#pragma once

#include "analysis/devicePlan.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::dhir {

// All handles in this scope are defined and consumed in the same rank arm.
// Binding and lifetime decisions belong to the verified device plan.
class DeviceScope {
  struct Storage {
    Value buffer, host, device;
  };
  SmallVector<Storage> staged;
  SmallVector<Value> retained;

public:
  LogicalResult stage(OpBuilder &b, Location loc, const DevicePlan &plan,
                      IRMapping &rankMapping);
  void finish(OpBuilder &b, Location loc, const DevicePlan &plan);
};

Value makeHasWork(OpBuilder &b, Location loc, const DevicePlan *device,
                  const IRMapping &mapping);

} // namespace mlir::dhir
