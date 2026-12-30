// REQUIRES: tier1, mpi
// Begin at explicit placement, so selection cannot silently remove an emitter.
// The middle group reads across a cut in both directions. Serial increments
// and non-idempotent task bodies detect duplication and reordering.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --lower-replicate -o %t.tasks.mlir
// RUN: FileCheck %s --input-file=%t.tasks.mlir --implicit-check-not='"dhir.task"'
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --lower-replicate --lower-converge --dhir-to-mpi -o %t.once
// RUN: %dhir_opt %t.tasks.mlir %configs/system_config_2_cpu.json --lower-converge --dhir-to-mpi -o %t.resume
// RUN: diff -u %t.once %t.resume
// RUN: env OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %t.tasks.mlir --driver %S/mixed_checkpoint_driver.c --np 2 --config %configs/system_config_2_cpu.json
// CHECK-COUNT-2: "dhir.task"
// CHECK-NOT: shardGroup
// CHECK: memref.store {{.*}}, %arg3[
// CHECK: "dhir.task"{{.*}}shardGroup = 2
// CHECK: "dhir.task"{{.*}}shardGroup = 2
// CHECK: memref.store {{.*}}, %arg3[
// CHECK-COUNT-2: "dhir.task"
// CHECK-NOT: shardGroup
module {
  "dhir.schedule"() <{inputs = [{type = memref<8xi32>}, {type = memref<8xi32>}, {type = memref<8xi32>}, {type = memref<1xi32>}], scheduleName = "mixed_checkpoint"}> ({
  ^bb0(%a: memref<8xi32>, %b: memref<8xi32>, %c: memref<8xi32>, %s: memref<1xi32>):
    %z = arith.constant 0 : index
    %u = arith.constant 8 : index
    %last = arith.constant 7 : index
    %step = arith.constant 1 : index
    %one = arith.constant 1 : i32
    "dhir.replicate"(%a, %a) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      scf.for %i = %z to %u step %step {
        %x = memref.load %a[%i] : memref<8xi32>
        %y = arith.addi %x, %one : i32
        memref.store %y, %a[%i] : memref<8xi32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 1 : i64} : (memref<8xi32>, memref<8xi32>) -> ()
    %s0 = memref.load %s[%z] : memref<1xi32>
    %s1 = arith.addi %s0, %one : i32
    memref.store %s1, %s[%z] : memref<1xi32>
    "dhir.replicate"(%a, %b, %b) <{operandSegmentSizes = array<i32: 2, 1>}> ({
      scf.for %i = %z to %u step %step {
        %r = arith.subi %last, %i : index
        %x = memref.load %a[%r] : memref<8xi32>
        %old = memref.load %b[%i] : memref<8xi32>
        %y = arith.addi %x, %old : i32
        %v = arith.addi %y, %s1 : i32
        memref.store %v, %b[%i] : memref<8xi32>
      }
      "dhir.yield"() : () -> ()
    }) {dhir.cpu_shard, replicateID = 2 : i64} : (memref<8xi32>, memref<8xi32>, memref<8xi32>) -> ()
    %t0 = memref.load %s[%z] : memref<1xi32>
    %t1 = arith.addi %t0, %one : i32
    memref.store %t1, %s[%z] : memref<1xi32>
    "dhir.replicate"(%b, %c, %c) <{operandSegmentSizes = array<i32: 2, 1>}> ({
      scf.for %i = %z to %u step %step {
        %r = arith.subi %last, %i : index
        %x = memref.load %b[%r] : memref<8xi32>
        %old = memref.load %c[%i] : memref<8xi32>
        %y = arith.addi %x, %old : i32
        %v = arith.addi %y, %t1 : i32
        memref.store %v, %c[%i] : memref<8xi32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 3 : i64} : (memref<8xi32>, memref<8xi32>, memref<8xi32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
