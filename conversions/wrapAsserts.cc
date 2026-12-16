#include "conversions/wrapAsserts.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_WRAPASSERTSPASS
#include "dialect/Passes.h.inc"

namespace {

struct WrapAssertsPass : impl::WrapAssertsPassBase<WrapAssertsPass> {
  void runOnOperation() override {
    SmallVector<cf::AssertOp> asserts;
    getOperation().walk([&](cf::AssertOp op) {
      if (op->getParentOp()->hasTrait<OpTrait::SingleBlock>())
        asserts.push_back(op);
    });
    for (cf::AssertOp op : asserts)
      wrapAssertInExecuteRegion(op);
  }
};

} // namespace

void wrapAssertInExecuteRegion(cf::AssertOp op) {
  OpBuilder builder(op);
  auto region = scf::ExecuteRegionOp::create(builder, op.getLoc(), TypeRange{});
  Block *body = builder.createBlock(&region.getRegion());
  op->moveBefore(body, body->end());
  builder.setInsertionPointToEnd(body);
  scf::YieldOp::create(builder, op.getLoc());
}

} // namespace dhir
} // namespace mlir
