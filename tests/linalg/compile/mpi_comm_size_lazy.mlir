// REQUIRES: tier0
// DHIR-CATEGORY: mpi-lowering
// dhir-to-mpi asks MPI for the number of ranks, and loads the broadcast
// root's rank, only for a schedule that broadcasts. Before, every schedule
// called MPI_Comm_size, and every level loaded the root rank, used or not.
// RUN: split-file %s %t
// RUN: %dhir_opt %t/no_bcast.mlir %configs/system_config_1_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=NONE --implicit-check-not=mpi.comm_size
// RUN: %dhir_opt %t/bcast.mlir %configs/system_config_4_cpu.json --linalg-to-dhir --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=BCAST

// One load of the rank-node maps (memref<1xi32>): the rank's node.
// NONE-LABEL: func.func @add(
// NONE:         mpi.comm_rank
// NONE:         call @buildRankNodeMaps
// NONE:         memref.load %{{.*}} : memref<1xi32>
// NONE-NOT:     memref.load %{{.*}} : memref<1xi32>
// NONE:         mpi.barrier

// BCAST-LABEL: func.func @chain(
// BCAST:         mpi.comm_rank
// BCAST-NEXT:    mpi.comm_size
// BCAST-NOT:     mpi.comm_size
// BCAST:         mpi.barrier

//--- no_bcast.mlir
func.func @add(%a: memref<8xf32>, %b: memref<8xf32>, %o: memref<8xf32>) {
  linalg.add ins(%a, %b : memref<8xf32>, memref<8xf32>) outs(%o : memref<8xf32>)
  return
}

//--- bcast.mlir
// %t is broadcast for the matmul, which reads all of it.
func.func @chain(%a: memref<8x8xf32>, %b: memref<8x8xf32>, %t: memref<8x8xf32>, %o: memref<8x8xf32>) {
  linalg.add ins(%a, %b : memref<8x8xf32>, memref<8x8xf32>) outs(%t : memref<8x8xf32>)
  linalg.matmul ins(%a, %t : memref<8x8xf32>, memref<8x8xf32>) outs(%o : memref<8x8xf32>)
  return
}
