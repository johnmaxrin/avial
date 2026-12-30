// REQUIRES: tier0, filecheck
// DHIR-CATEGORY: linalg-partitioning
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --std-to-dhir --emit-bytecode -o %t.bc
// RUN: %dhir_opt %t.bc | FileCheck %s
// RUN: %dhir_opt %t.bc --convert-dhir-to-mpi | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %s %config_4_cpu --linalg-to-dhir --task-parallel-loops=false --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MPI
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=SPLIT

// Folding either cast inside the task would bypass the declared view.
// CHECK-LABEL: scheduleName = "cast_transpose"
// CHECK: %[[SRC:.*]] = memref.cast %arg0
// CHECK: %[[DST:.*]] = memref.cast %arg1
// CHECK: "dhir.task"(%[[SRC]], %[[DST]], %[[DST]])
// CHECK-NEXT: ^bb0(%[[IN:[^:]+]]: memref<?x2x3x?xf32>, %[[OUT:[^:]+]]: memref<?x?x2x3xf32>)
// CHECK: %[[X:.*]] = memref.load %[[IN]][
// CHECK: memref.store %[[X]], %[[OUT]][
// MPI-LABEL: func.func @cast_transpose(
// MPI: %[[SRC:.*]] = memref.cast %arg0
// MPI: %[[DST:.*]] = memref.cast %arg1
// MPI: %[[X:.*]] = memref.load %[[SRC]][
// MPI: memref.store %[[X]], %[[DST]][
// MPI: mpi.barrier
func.func @cast_transpose(%in: memref<1x2x3x4xf32>, %out: memref<1x4x2x3xf32>) {
  %src = memref.cast %in : memref<1x2x3x4xf32> to memref<?x2x3x?xf32>
  %dst = memref.cast %out : memref<1x4x2x3xf32> to memref<?x?x2x3xf32>
  linalg.transpose ins(%src : memref<?x2x3x?xf32>) outs(%dst : memref<?x?x2x3xf32>) permutation = [0, 3, 1, 2]
  return
}

// Two reads of the same cast followed by an in-place write must use
// the two input arguments and the output argument, respectively.
// CHECK-LABEL: scheduleName = "inplace"
// CHECK: %[[V:.*]] = memref.cast %arg0
// CHECK: "dhir.task"(%[[V]], %[[V]], %[[V]], %[[V]])
// CHECK-NEXT: ^bb0(%[[A:[^:]+]]: memref<?xf32>, %[[B:[^:]+]]: memref<?xf32>, %[[DST:[^:]+]]: memref<?xf32>)
// CHECK: memref.load %[[A]][
// CHECK: memref.load %[[B]][
// CHECK: %[[SUM:.*]] = arith.addf
// CHECK: memref.store %[[SUM]], %[[DST]][
func.func @inplace(%a: memref<8xf32>) {
  %v = memref.cast %a : memref<8xf32> to memref<?xf32>
  linalg.add ins(%v, %v : memref<?xf32>, memref<?xf32>) outs(%v : memref<?xf32>)
  return
}

// A captured side write must use the extra output even when the same
// cast is also an explicit input.
// CHECK-LABEL: scheduleName = "captured_cast"
// CHECK: %[[SIDE:.*]] = memref.cast %arg0
// CHECK: "dhir.task"(%[[SIDE]], %arg1, %[[SIDE]], %arg1, %[[SIDE]])
// CHECK-NEXT: ^bb0(%[[IN:[^:]+]]: memref<?xf32>, {{.*}}, %[[OUT:[^:]+]]: memref<?xf32>)
// CHECK: %[[X:.*]] = memref.load %[[IN]][
// CHECK: %[[NEG:.*]] = arith.negf %[[X]]
// CHECK: memref.store %[[NEG]], %[[OUT]][
// MPI-LABEL: func.func @captured_cast(
// MPI: %[[SIDE:.*]] = memref.cast %arg0
// MPI: memref.store {{.*}}, %[[SIDE]][
// MPI: mpi.barrier
#id = affine_map<(i) -> (i)>
func.func @captured_cast(%in: memref<8xf32>, %out: memref<8xf32>) {
  %v = memref.cast %in : memref<8xf32> to memref<?xf32>
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%v : memref<?xf32>) outs(%out : memref<8xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %i = linalg.index 0 : index
    %neg = arith.negf %x : f32
    memref.store %neg, %v[%i] : memref<?xf32>
    linalg.yield %x : f32
  }
  return
}

// Both tiles use the whole right operand. The peer must bind the cast to
// its snapshot of the root's input.
// SPLIT-LABEL: func.func @tiled_cast(
// SPLIT: %[[RHS:.*]] = memref.cast %arg1
// SPLIT: memref.copy %arg1, %[[COPY:[^ ]+]] :
// SPLIT: call @dhir_comm_bcast(
// SPLIT: memref.load %[[RHS]][
// SPLIT: %[[PEER:.*]] = memref.cast %[[COPY]] :
// SPLIT: memref.load %[[PEER]][
// SPLIT: call @dhir_comm_gather(
func.func @tiled_cast(%a: memref<8x3xf32>, %b: memref<3x4xf32>, %out: memref<8x4xf32>) {
  %rhs = memref.cast %b : memref<3x4xf32> to memref<?x4xf32>
  linalg.matmul ins(%a, %rhs : memref<8x3xf32>, memref<?x4xf32>) outs(%out : memref<8x4xf32>)
  return
}
