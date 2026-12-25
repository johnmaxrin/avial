#include "analysis/bufferDemand.h"
#include "analysis/bufferValidity.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace mlir::dhir;

int main() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, scf::SCFDialect>();
  MLIRContext context(registry);
  auto module = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func private @opaque()
  func.func @demand(%n: index, %condition: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %old = arith.addi %n, %c1 {test.name = "old", test.event = 0 : i64} : index
    %cut = arith.addi %n, %c0 {test.name = "cut"} : index
    scf.if %condition {
      %a = arith.addi %n, %c1 {test.event = 1 : i64} : index
    } else {
      %b = arith.addi %n, %c1 {test.event = 2 : i64} : index
    }
    scf.for %i = %c0 to %n step %c1 {
      %use = arith.addi %i, %c1 {test.event = 3 : i64} : index
      %loopcut = arith.addi %i, %c0 {test.name = "loopcut"} : index
    }
    %suffix = arith.addi %n, %c1 {test.name = "suffix", test.event = 4 : i64} : index
    func.call @opaque() {test.name = "call", test.event = 5 : i64} : () -> ()
    return
  }
}
)mlir",
                                            &context);
  if (!module)
    return 1;
  auto function = module->lookupSymbol<func::FuncOp>("demand");
  DemandEvents events;
  llvm::StringMap<Operation *> points;
  function.walk([&](Operation *op) {
    if (auto id = op->getAttrOfType<IntegerAttr>("test.event"))
      events[op].push_back(id.getInt());
    if (auto name = op->getAttrOfType<StringAttr>("test.name"))
      points[name.getValue()] = op;
  });
  SymbolTableCollection symbols;
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::SparseConstantPropagation>();
  solver.load<BufferDemandAnalysis>(symbols, events, function);
  if (failed(solver.initializeAndRun(function)))
    return 1;
  unsigned checks = 0, failures = 0;
  auto expect = [&](bool ok, StringRef label) {
    ++checks;
    if (!ok) {
      ++failures;
      llvm::errs() << "FAIL: " << label << '\n';
    }
  };
  auto after = [&](StringRef name) {
    return solver.lookupState<BufferDemandState>(
        solver.getProgramPointAfter(points.lookup(name)));
  };
  auto *cut = after("cut"), *loop = after("loopcut"), *suffix = after("suffix");
  expect(cut && cut->ready, "reachable cut is initialized");
  expect(cut && !cut->uses.contains(0),
         "earlier observations do not demand a later version");
  expect(cut && cut->uses.contains(1) && cut->uses.contains(2),
         "both executable branches demand data");
  expect(cut && cut->uses.contains(3), "loop demand reaches the producer");
  expect(loop && loop->uses.contains(3),
         "loop backedge includes the next iteration's read");
  expect(cut && cut->uses.contains(4) && loop && loop->uses.contains(4),
         "exit demand includes the zero-trip path");
  expect(suffix && suffix->uses.size() == 1 && suffix->uses.contains(5),
         "opaque call summary reaches its predecessor");
  expect(after("call") && after("call")->ready && after("call")->uses.empty(),
         "known function exit has empty demand");

  auto validityModule = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @opaque()
    func.func @validity(%n: index, %condition: i1) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %seed = arith.addi %n, %c0 {test.name = "seed"} : index
      scf.if %condition {
        %kill = arith.addi %n, %c0 {test.name = "kill"} : index
      } else {
        %write = arith.addi %n, %c0 {test.name = "write"} : index
      }
      %join = arith.addi %n, %c0 {test.name = "join"} : index
      %restore = arith.addi %n, %c0 {test.name = "restore"} : index
      scf.for %i = %c0 to %n step %c1 {
        %body = arith.addi %i, %c0 {test.name = "body"} : index
      }
      %exit = arith.addi %n, %c0 {test.name = "exit"} : index
      func.call @opaque() {test.name = "call"} : () -> ()
      return
    }
  })mlir",
                                                    &context);
  if (!validityModule)
    return 1;
  auto vf = validityModule->lookupSymbol<func::FuncOp>("validity");
  llvm::StringMap<Operation *> vp;
  vf.walk([&](Operation *op) {
    if (auto name = op->getAttrOfType<StringAttr>("test.name"))
      vp[name.getValue()] = op;
  });
  ValidityEvents changes;
  changes[vp["seed"]].initialize = {0, 1};
  changes[vp["kill"]].invalidate = {0};
  changes[vp["kill"]].write = {1};
  changes[vp["write"]].write = {0};
  changes[vp["restore"]].initialize = {0, 1};
  changes[vp["body"]].invalidate = {1};
  changes[vp["body"]].write = {0, 2};
  changes[vp["call"]].invalidate = {0, 1, 2};
  DataFlowSolver forward(DataFlowConfig().setInterprocedural(false));
  forward.load<dataflow::DeadCodeAnalysis>();
  forward.load<dataflow::SparseConstantPropagation>();
  forward.load<BufferValidityAnalysis>(changes);
  if (failed(forward.initializeAndRun(vf)))
    return 1;
  auto state = [&](StringRef name) {
    return forward.lookupState<BufferValidityState>(
        forward.getProgramPointAfter(vp[name]));
  };
  auto *seed = state("seed"), *joined = state("join"),
       *restored = state("restore"), *exited = state("exit");
  expect(seed && seed->ready && seed->valid.contains(0) &&
             seed->valid.contains(1),
         "full initialization establishes validity");
  expect(joined && !joined->valid.contains(0) && joined->valid.contains(1),
         "validity intersects both branch paths");
  expect(joined && joined->dirty.contains(0) && joined->dirty.contains(1),
         "dirtiness unions both branch paths");
  expect(restored && restored->valid.contains(0) && restored->dirty.empty(),
         "full replacement restores replicated validity");
  expect(exited && exited->valid.contains(0) && !exited->valid.contains(1),
         "loop fixed point preserves only definite validity");
  expect(exited && exited->dirty.contains(0) && !exited->valid.contains(2),
         "partial writes do not initialize an unknown region");
  expect(state("call") && state("call")->ready && state("call")->valid.empty(),
         "opaque call invalidates known regions");
  // Entry-seeded replicated validity (used by Phase 4 for entry args).
  DataFlowSolver seeded(DataFlowConfig().setInterprocedural(false));
  seeded.load<dataflow::DeadCodeAnalysis>();
  seeded.load<dataflow::SparseConstantPropagation>();
  seeded.load<BufferValidityAnalysis>(changes, SmallVector<unsigned>{1});
  if (failed(seeded.initializeAndRun(vf)))
    return 1;
  auto *sJoin = seeded.lookupState<BufferValidityState>(
      seeded.getProgramPointAfter(vp["join"]));
  auto *sCall = seeded.lookupState<BufferValidityState>(
      seeded.getProgramPointAfter(vp["call"]));
  expect(sJoin && sJoin->valid.contains(1) && !sJoin->valid.contains(0),
         "entry-seeded validity survives non-invalidating paths");
  expect(sCall && sCall->valid.empty(),
         "opaque call invalidates entry-seeded validity");
  llvm::outs() << checks - failures << '/' << checks
               << " buffer-demand checks passed\n";
  return failures ? 1 : 0;
}
