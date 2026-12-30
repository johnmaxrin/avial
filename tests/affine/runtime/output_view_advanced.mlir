// REQUIRES: tier1, mpi
// Explicit advanced replicates keep the gather under test even if the selector
// sends a simple row copy to direct lowering. Resume the resulting tasks.
// The entry vote proves separation even on checkpoint reload.
// The input is already bufferized. The wrapper must skip tensor bufferization of explicit replicates.
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --std-to-dhir --lower-replicate -o %t.tasks.mlir
// RUN: FileCheck %s --check-prefix=TASK --input-file=%t.tasks.mlir
// RUN: %dhir_opt %t.tasks.mlir %configs/system_config_2_cpu.json --lower-converge --dhir-to-mpi -o %t.resume
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi -o %t.once
// RUN: diff -u %t.once %t.resume
// RUN: env DHIR_BUFFERIZE_FLAGS=--mlir-disable-threading OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %s --driver %S/output_view_advanced_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env DHIR_BUFFERIZE_FLAGS=--mlir-disable-threading OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %t.tasks.mlir --driver %S/output_view_advanced_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env DHIR_BUFFERIZE_FLAGS=--mlir-disable-threading OMP_NUM_THREADS=1 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %s --driver %S/output_view_advanced_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env DHIR_BUFFERIZE_FLAGS=--mlir-disable-threading OMP_NUM_THREADS=3 "DHIR_PIPELINE=--mpi-impl=%mpi_impl --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --lower-to-llvm" timeout 60 %run_mpi %s --driver %S/output_view_advanced_driver.c --np 2 --config %configs/system_config_2_cpu.json -- reverse
// RUN: FileCheck %s --check-prefix=MPI --input-file=%t.resume
// TASK: outRanges = array<i64: 4, 8>, outputPartitionDims = array<i64: 0>, shardGroup =
// TASK: outRanges = array<i64: 2, 3>, outputPartitionDims = array<i64: 0>, shardGroup =
// MPI-LABEL: func.func @advanced
// MPI: mpi.send(%[[VIEW:[^,]+]], {{.*}}memref<4xi32, strided<[1], offset: 6>>
// MPI: mpi.recv(%[[VIEW]], {{.*}}memref<4xi32, strided<[1], offset: 6>>
// MPI-LABEL: func.func @nested

func.func @advanced(%a: memref<8xi32>, %b: memref<12xi32>) {
  "dhir.if_disjoint"(%a, %b) ({
    %sub = memref.subview %b[2] [8] [1] : memref<12xi32> to memref<8xi32, strided<[1], offset: 2>>
    "dhir.replicate"(%a, %sub) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c8 = arith.constant 8 : index
      scf.for %i = %c0 to %c8 step %c1 {
        %v = memref.load %a[%i] : memref<8xi32>
        memref.store %v, %sub[%i] : memref<8xi32, strided<[1], offset: 2>>
      }
      "dhir.yield"() : () -> ()
    }) {dhir.cpu_shard, replicateID = 1 : i64} : (memref<8xi32>, memref<8xi32, strided<[1], offset: 2>>) -> ()
    "dhir.yield"() : () -> ()
  }, {
    %sub = memref.subview %b[2] [8] [1] : memref<12xi32> to memref<8xi32, strided<[1], offset: 2>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    scf.for %i = %c0 to %c8 step %c1 {
      %v = memref.load %a[%i] : memref<8xi32>
      memref.store %v, %sub[%i] : memref<8xi32, strided<[1], offset: 2>>
    }
    "dhir.yield"() : () -> ()
  }) : (memref<8xi32>, memref<12xi32>) -> ()
  return
}

// Uneven shares on two nodes and an empty share on four nodes. The logical
// destination starts at 1 + origin, with two untouched cells between writes.
func.func @nested(%a: memref<3xi32>, %b: memref<12xi32>, %origin: index) {
  "dhir.if_disjoint"(%a, %b) ({
    %outer = memref.subview %b[1] [10] [1] : memref<12xi32> to memref<10xi32, strided<[1], offset: 1>>
    %sub = memref.subview %outer[%origin] [3] [3] : memref<10xi32, strided<[1], offset: 1>> to memref<3xi32, strided<[3], offset: ?>>
    "dhir.replicate"(%a, %sub) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        %v = memref.load %a[%i] : memref<3xi32>
        memref.store %v, %sub[%i] : memref<3xi32, strided<[3], offset: ?>>
      }
      "dhir.yield"() : () -> ()
    }) {dhir.cpu_shard, replicateID = 2 : i64} : (memref<3xi32>, memref<3xi32, strided<[3], offset: ?>>) -> ()
    "dhir.yield"() : () -> ()
  }, {
    %outer = memref.subview %b[1] [10] [1] : memref<12xi32> to memref<10xi32, strided<[1], offset: 1>>
    %sub = memref.subview %outer[%origin] [3] [3] : memref<10xi32, strided<[1], offset: 1>> to memref<3xi32, strided<[3], offset: ?>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    scf.for %i = %c0 to %c3 step %c1 {
      %v = memref.load %a[%i] : memref<3xi32>
      memref.store %v, %sub[%i] : memref<3xi32, strided<[3], offset: ?>>
    }
    "dhir.yield"() : () -> ()
  }) : (memref<3xi32>, memref<12xi32>) -> ()
  return
}
