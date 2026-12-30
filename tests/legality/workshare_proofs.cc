#include "analysis/localWorkshareAnalysis.h"
#include "analysis/localExecution.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"

using namespace mlir;
using namespace mlir::dhir;

int main() {
  DialectRegistry registry;
  registry.insert<affine::AffineDialect, arith::ArithDialect, func::FuncDialect,
                  memref::MemRefDialect, scf::SCFDialect>();
  registerAccessProofInterfaces(registry);
  MLIRContext context(registry);
  unsigned checks = 0, failures = 0;
  auto policy = [&](LocalBand band, int64_t threshold, bool enabled,
                    LocalExecution::Kind kind, unsigned dims) {
    auto result = chooseLocalExecution(band, threshold, enabled);
    ++checks;
    if (result.kind != kind || result.dimensions != dims) {
      ++failures;
      llvm::errs() << "FAIL local execution policy at work=" << band.work
                   << " threshold=" << threshold << '\n';
    }
  };
  policy({95, {8, 6}, false}, 96, true, LocalExecution::Serial, 0);
  policy({96, {8, 6}, false}, 96, true, LocalExecution::Workshare, 1);
  policy({96, {8, 6}, false}, 0, false, LocalExecution::Serial, 0);
  policy({96, {8, 6}, true}, 128, true, LocalExecution::Device, 2);
  policy({96, {8, 6}, false, true}, 128, true, LocalExecution::Workshare, 2);
  policy({100000, {1, 4, 100}, false}, 1024, true, LocalExecution::Workshare,
         3);
  policy({100000, {}, false}, 0, true, LocalExecution::Serial, 0);
  auto check = [&](StringRef name, StringRef body, bool accepted,
                   bool third = false, StringRef header = "") {
    std::string source = R"mlir(module {
      func.func private @opaque()
      func.func @test(%a: memref<?x?x?xi32>, %b: memref<?x?x?xi32>, %n: index) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %v = arith.constant 1 : i32
        scf.parallel (%i) = (%zero) to (%n) step (%one) {
    )mlir";
    source += header.str();
    source += "scf.for %j = %zero to %n step %one {\n";
    if (third)
      source += "scf.for %k = %zero to %n step %one {\n";
    source += body.str();
    if (third)
      source += "\n}\n";
    source += "\n}\n}\nreturn\n}\n}";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ++checks;
    if (!module) {
      ++failures;
      return;
    }
    auto fn = module->lookupSymbol<func::FuncOp>("test");
    auto outer = *fn.getOps<scf::ParallelOp>().begin();
    auto plan = analyzeLocalWorkshare(outer);
    if (plan.proof.isProven() != accepted) {
      ++failures;
      llvm::errs() << "FAIL " << name << ": " << plan.proof.reason << '\n';
    }
    if (accepted) {
      ++checks;
      bool mentionsB =
          llvm::any_of(plan.memory.accesses, [&](const ScalarAccess &a) {
            return a.memref == fn.getArgument(1);
          });
      if (mentionsB && plan.runtimeDisjoint.empty()) {
        ++failures;
        llvm::errs() << "FAIL missing alias obligation\n";
      }
    }
  };
  check("same-cell in-place", R"(
    %old = memref.load %a[%i, %j, %zero] : memref<?x?x?xi32>
    %next = arith.addi %old, %v : i32
    memref.store %next, %a[%i, %j, %zero] : memref<?x?x?xi32>)",
        true);
  check("permuted coordinates and offsets", R"(
    %p = arith.addi %j, %one : index
    %q = arith.addi %one, %j : index
    %old = memref.load %a[%p, %zero, %i] : memref<?x?x?xi32>
    memref.store %old, %a[%q, %zero, %i] : memref<?x?x?xi32>)",
        true);
  check("different buffers need alias guard", R"(
    %old = memref.load %b[%i, %j, %zero] : memref<?x?x?xi32>
    memref.store %old, %a[%i, %j, %zero] : memref<?x?x?xi32>)",
        true);
  check("worker-axis recurrence", R"(
    %prev = arith.subi %j, %one : index
    %old = memref.load %a[%i, %prev, %zero] : memref<?x?x?xi32>
    memref.store %old, %a[%i, %j, %zero] : memref<?x?x?xi32>)",
        false);
  check("cross-store WAW", R"(
    %next = arith.addi %j, %one : index
    memref.store %v, %a[%i, %j, %zero] : memref<?x?x?xi32>
    memref.store %v, %a[%i, %next, %zero] : memref<?x?x?xi32>)",
        false);
  check("outer-axis dependence", R"(
    memref.store %v, %a[%zero, %j, %zero] : memref<?x?x?xi32>)",
        false);
  check("sequential inner reduction retains order", R"(
    %old = memref.load %a[%i, %j, %zero] : memref<?x?x?xi32>
    %next = arith.addi %old, %v : i32
    memref.store %next, %a[%i, %j, %zero] : memref<?x?x?xi32>)",
        true, true);
  check("sequential column recurrence retains order", R"(
    %prev = arith.subi %k, %one : index
    %old = memref.load %a[%i, %j, %prev] : memref<?x?x?xi32>
    memref.store %old, %a[%i, %j, %k] : memref<?x?x?xi32>)",
        true, true);
  check("opaque call", R"(
    func.call @opaque() : () -> ()
    memref.store %v, %a[%i, %j, %zero] : memref<?x?x?xi32>)",
        false);
  check("effectful header", R"(
    memref.store %v, %a[%i, %j, %zero] : memref<?x?x?xi32>)",
        false, false,
        "%x = memref.load %a[%i, %zero, %zero] : memref<?x?x?xi32>\n");
  check("narrowing IV cannot prove injectivity", R"(
    %small = arith.index_cast %j : index to i8
    %back = arith.index_cast %small : i8 to index
    memref.store %v, %a[%i, %back, %zero] : memref<?x?x?xi32>)",
        false);
  check("imperfect init store and inner iter_args reduction", R"(
    memref.store %v, %a[%i, %j, %zero] : memref<?x?x?xi32>
    %s = scf.for %k = %zero to %n step %one iter_args(%acc = %v) -> (i32) {
      %x = memref.load %b[%i, %j, %k] : memref<?x?x?xi32>
      %next = arith.addi %acc, %x : i32
      scf.yield %next : i32
    }
    memref.store %s, %a[%i, %j, %zero] : memref<?x?x?xi32>)",
        true);
  llvm::outs() << checks - failures << '/' << checks
               << " worksharing checks passed\n";
  return failures ? 1 : 0;
}
