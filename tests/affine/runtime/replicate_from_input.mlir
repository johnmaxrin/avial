// REQUIRES: tier1, mpi
// DHIR-CATEGORY: dhir.replicate in the input
// A dhir.replicate that affine-to-dhir would not write this way, but that lower-replicate can still split correctly.
// compile/replicate_body_err.mlir has those it rejects.
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/replicate_from_input_driver.c --np 1 --config %configs/system_config_1_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/replicate_from_input_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/replicate_from_input_driver.c --np 3 --config %configs/system_config_3_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/replicate_from_input_driver.c --np 4 --config %configs/system_config_4_cpu.json
// RUN: env "DHIR_PIPELINE=--mpi-impl=%mpi_impl --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi --lower-to-llvm" %run_mpi %s --driver %S/replicate_from_input_driver.c --np 4 --config %configs/system_config_4_cpu_with_costs.json
// RUN: %dhir_opt %s %config_4_cpu --lower-replicate --task-parallel-min-work=0 | FileCheck %s

module {
  // The second replicate reads what the first wrote, so the two must not get the same ID.
  // CHECK-LABEL: scheduleName = "missing_ids"
  // CHECK-COUNT-4: repId = 6 : i64
  // CHECK-COUNT-4: repId = 7 : i64
  "dhir.schedule"() <{inputs = [{type = memref<?xf32>}, {type = memref<?xf32>}, {type = memref<?xf32>}], scheduleName = "missing_ids"}> ({
  ^bb0(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c12 = arith.constant 12 : index
    %c13 = arith.constant 13 : index
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      scf.for %i = %c0 to %c13 step %c1 {
        %x = memref.load %arg0[%i] : memref<?xf32>
        memref.store %x, %arg1[%i] : memref<?xf32>
      }
      "dhir.yield"() : () -> ()
    }) : (memref<?xf32>, memref<?xf32>) -> ()
    "dhir.replicate"(%arg1, %arg2) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      scf.for %i = %c0 to %c13 step %c1 {
        %r = arith.subi %c12, %i : index
        %x = memref.load %arg1[%r] : memref<?xf32>
        memref.store %x, %arg2[%i] : memref<?xf32>
      }
      "dhir.yield"() : () -> ()
    }) : (memref<?xf32>, memref<?xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()

  // The second replicate lists %arg1 as written but does not touch it: its nodes must not send rows of it.
  // CHECK-LABEL: scheduleName = "unwritten_output"
  // CHECK-COUNT-4: "dhir.task"(%{{[^,]*}}, %{{[^,]*}}, %arg1)
  // CHECK-COUNT-4: "dhir.task"(%{{[^,]*}}, %{{[^,]*}}, %arg2)
  "dhir.schedule"() <{inputs = [{type = memref<?xf32>}, {type = memref<?xf32>}, {type = memref<?xf32>}], scheduleName = "unwritten_output"}> ({
  ^bb0(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c12 = arith.constant 12 : index
    %c13 = arith.constant 13 : index
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      scf.for %i = %c0 to %c13 step %c1 {
        %x = memref.load %arg0[%i] : memref<?xf32>
        memref.store %x, %arg1[%i] : memref<?xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 3 : i64} : (memref<?xf32>, memref<?xf32>) -> ()
    "dhir.replicate"(%arg0, %arg1, %arg2) <{operandSegmentSizes = array<i32: 1, 2>}> ({
      scf.for %i = %c0 to %c4 step %c1 {
        %x = memref.load %arg0[%i] : memref<?xf32>
        memref.store %x, %arg2[%i] : memref<?xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 4 : i64} : (memref<?xf32>, memref<?xf32>, memref<?xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()

  // The size is that of all of %arg0, not of the rows a task gets.
  // CHECK-LABEL: scheduleName = "size_in_body"
  // CHECK: memref.dim %arg0
  // CHECK: memref.subview %arg0
  // CHECK-NOT: memref.dim
  // The ordered fallback computes the original descriptor size too.
  // CHECK: }, {
  // CHECK: memref.dim %arg0
  "dhir.schedule"() <{inputs = [{type = memref<?xf32>}, {type = memref<?xf32>}], scheduleName = "size_in_body"}> ({
  ^bb0(%arg0: memref<?xf32>, %arg1: memref<?xf32>):
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c12 = arith.constant 12 : index
    %c13 = arith.constant 13 : index
    "dhir.replicate"(%arg0, %arg1) <{operandSegmentSizes = array<i32: 1, 1>}> ({
      scf.for %i = %c0 to %c13 step %c1 {
        %n = memref.dim %arg0, %c0 : memref<?xf32>
        %k = arith.index_cast %n : index to i32
        %f = arith.sitofp %k : i32 to f32
        %x = memref.load %arg0[%i] : memref<?xf32>
        %y = arith.addf %x, %f : f32
        memref.store %y, %arg1[%i] : memref<?xf32>
      }
      "dhir.yield"() : () -> ()
    }) {replicateID = 5 : i64} : (memref<?xf32>, memref<?xf32>) -> ()
    "dhir.yield"() : () -> ()
  }) : () -> ()
}
