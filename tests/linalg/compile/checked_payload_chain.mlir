// REQUIRES: tier0
// DHIR-CATEGORY: linalg-partitioning
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 | FileCheck %s
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi | FileCheck %s --check-prefix=MPI

#row = affine_map<(i, j) -> (i)>
#id = affine_map<(i, j) -> (i, j)>
#vec = affine_map<(i) -> (i)>
memref.global "private" constant @table : memref<4x3xf32> =
    dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0],
           [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]>

// Each checked lookup supplies its rows to an in-place square and a row
// reduction. With both arguments replicated only the final sums need gathering.
// CHECK-LABEL: func.func @checked_chain(
// CHECK: %[[TABLE:.*]] = memref.get_global @table
// CHECK: outRanges = array<i64: 0, 3>, overwrittenOutputs = array<i64: 0>, partitioned = true
// CHECK: cf.assert {{.*}}, "index exceeds table"
// CHECK: memref.load %[[TABLE]][
// CHECK: outRanges = array<i64: 3, 6>, overwrittenOutputs = array<i64: 0>, partitioned = true
// CHECK: cf.assert {{.*}}, "index exceeds table"
// CHECK: memref.load %[[TABLE]][
// CHECK: partitioned = true
// CHECK: arith.mulf
// CHECK: partitioned = true
// CHECK: arith.mulf
// CHECK: partitioned = true
// CHECK: arith.addf
// CHECK: partitioned = true
// CHECK: arith.addf
// MPI-LABEL: func.func @checked_chain(
// MPI-NOT: call @dhir_comm_
// MPI: arith.addf
// MPI-NOT: call @dhir_comm_
// MPI: call @dhir_comm_gather(
// MPI-NOT: call @dhir_comm_
// MPI: return
func.func @checked_chain(%ids: memref<6xi32> {dhir.replicated}, %sums: memref<6xf32> {dhir.replicated}) {
  %table = memref.get_global @table : memref<4x3xf32>
  %limit = arith.constant 4 : i32
  %tmp = memref.alloc() : memref<6x3xf32>
  linalg.generic {indexing_maps = [#row, #id], iterator_types = ["parallel", "parallel"]}
      ins(%ids : memref<6xi32>) outs(%tmp : memref<6x3xf32>) {
  ^bb0(%id: i32, %unused: f32):
    %ok = arith.cmpi ult, %id, %limit : i32
    cf.assert %ok, "index exceeds table"
    %row = arith.index_cast %id : i32 to index
    %col = linalg.index 1 : index
    %x = memref.load %table[%row, %col] : memref<4x3xf32>
    linalg.yield %x : f32
  }
  linalg.mul ins(%tmp, %tmp : memref<6x3xf32>, memref<6x3xf32>) outs(%tmp : memref<6x3xf32>)
  linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
      ins(%tmp : memref<6x3xf32>) outs(%sums : memref<6xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %next = arith.addf %x, %acc : f32
    linalg.yield %next : f32
  }
  memref.dealloc %tmp : memref<6x3xf32>
  return
}

// An uninitialized private capture cannot supply either task on a peer.
// CHECK-LABEL: func.func @uninitialized_capture(
// CHECK: partitioned = false
// CHECK: memref.load
// CHECK: partitioned = false
// CHECK: arith.addf
// CHECK-NOT: partitioned = true
// CHECK: return
func.func @uninitialized_capture(%out: memref<6xf32>) {
  %table = memref.alloc() : memref<6xf32>
  %tmp = memref.alloc() : memref<6xf32>
  linalg.generic {indexing_maps = [#vec], iterator_types = ["parallel"]}
      outs(%tmp : memref<6xf32>) {
  ^bb0(%unused: f32):
    %i = linalg.index 0 : index
    %v = memref.load %table[%i] : memref<6xf32>
    linalg.yield %v : f32
  }
  linalg.add ins(%tmp, %tmp : memref<6xf32>, memref<6xf32>) outs(%out : memref<6xf32>)
  memref.dealloc %tmp : memref<6xf32>
  memref.dealloc %table : memref<6xf32>
  return
}

// A constant input and fresh output would normally allow replication. Each
// assertion must execute only on the rank that owns the corresponding rows.
// CHECK-LABEL: func.func @checked_initializer(
// CHECK: outRanges = array<i64: 0, 2>, {{.*}}partitioned = true
// CHECK: cf.assert {{.*}}, "negative weight"
// CHECK: outRanges = array<i64: 2, 4>, {{.*}}partitioned = true
// CHECK: cf.assert {{.*}}, "negative weight"
// CHECK-NOT: cf.assert
// CHECK: return
func.func @checked_initializer(%out: memref<4x3xf32>) {
  %table = memref.get_global @table : memref<4x3xf32>
  %tmp = memref.alloc() : memref<4x3xf32>
  %zero = arith.constant 0.0 : f32
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%table : memref<4x3xf32>) outs(%tmp : memref<4x3xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %ok = arith.cmpf oge, %x, %zero : f32
    cf.assert %ok, "negative weight"
    linalg.yield %x : f32
  }
  memref.copy %tmp, %out : memref<4x3xf32> to memref<4x3xf32>
  memref.dealloc %tmp : memref<4x3xf32>
  return
}

func.func private @opaque(f32)

// A call with unknown effects precludes a supply proof for the fresh result.
// CHECK-LABEL: func.func @unknown_writer(
// CHECK: partitioned = false
// CHECK: call @opaque(
// CHECK: partitioned = false
// CHECK: arith.addf
// CHECK-NOT: partitioned = true
// CHECK: return
func.func @unknown_writer(%in: memref<6xf32>, %out: memref<6xf32>) {
  %tmp = memref.alloc() : memref<6xf32>
  linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]}
      ins(%in : memref<6xf32>) outs(%tmp : memref<6xf32>) {
  ^bb0(%x: f32, %unused: f32):
    func.call @opaque(%x) : (f32) -> ()
    linalg.yield %x : f32
  }
  linalg.add ins(%tmp, %tmp : memref<6xf32>, memref<6xf32>) outs(%out : memref<6xf32>)
  memref.dealloc %tmp : memref<6xf32>
  return
}
