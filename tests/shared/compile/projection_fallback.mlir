// REQUIRES: tier0
// DHIR-CATEGORY: shared placement
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_2_cpu.json --dhir-pipeline='affine-to-dhir linalg-to-dhir distribute-min-work=0' --verify-diagnostics -o /dev/null
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --lower-converge --dhir-to-mpi --verify-diagnostics | FileCheck %s --implicit-check-not='call @dhir_comm' --implicit-check-not='mpi.send('

// CHECK-LABEL: func.func @unsupported_guard(
// CHECK: memref.load %arg0
// CHECK: arith.sitofp
// CHECK: %[[ROOT:.*]] = arith.constant 0 : i32
// CHECK: %[[OK:.*]] = arith.cmpi eq, %{{.*}}, %[[ROOT]] : i32
// CHECK: scf.if %[[OK]] {
// CHECK: memref.store {{.*}}, %arg1
// CHECK-NOT: scf.if
// CHECK: mpi.barrier
// The entry guard cannot compare the index input with the caller output.
// The private row sums depend on an input with no replication promise.
// For separate buffers with ones on rank zero and twos on rank one, the
// authoritative result is 256 in every row. A stale peer computes 512.
func.func @unsupported_guard(%x: memref<512x128xindex>, %dst: memref<512x1x1x1xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c128 = arith.constant 128 : index
  %c512 = arith.constant 512 : index
  %zero = arith.constant 0.0 : f32
  // expected-note @below {{required buffer is defined here}}
  %tmp = memref.alloc() : memref<512x1x1x1xf32>
  linalg.fill ins(%zero : f32) outs(%tmp : memref<512x1x1x1xf32>)
  // expected-warning @below {{fallback to ordered execution for 'scf.for' in @unsupported_guard (argument disjointness cannot be checked safely)}}
  scf.for %i = %c0 to %c512 step %c1 {
    scf.for %k = %c0 to %c128 step %c1 {
      %v = memref.load %x[%i, %k] : memref<512x128xindex>
      %n = arith.index_cast %v : index to i64
      %f = arith.sitofp %n : i64 to f32
      %old = memref.load %tmp[%i, %c0, %c0, %c0] : memref<512x1x1x1xf32>
      %next = arith.addf %old, %f : f32
      memref.store %next, %tmp[%i, %c0, %c0, %c0] : memref<512x1x1x1xf32>
    }
  }
  // expected-warning @below {{fallback to logical node 0 for 'linalg.add' in @unsupported_guard (cannot prove input availability on peer nodes)}}
  linalg.add ins(%tmp, %tmp : memref<512x1x1x1xf32>, memref<512x1x1x1xf32>) outs(%dst : memref<512x1x1x1xf32>)
  memref.dealloc %tmp : memref<512x1x1x1xf32>
  return
}

// CHECK-LABEL: func.func @vector_fold(
// CHECK: scf.for
// CHECK: arith.addf {{.*}} : vector<4xf32>
// CHECK: return
// Each row is independent, but the vector element has no MPI byte-count
// implementation. The source can run in order without a peer transfer.
func.func @vector_fold(%acc: memref<16x1x1x1xvector<4xf32>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c16 = arith.constant 16 : index
  // expected-warning @below {{fallback to ordered execution for 'scf.for' in @vector_fold (unsupported output shape or layout)}}
  scf.for %i = %c0 to %c16 step %c1 {
    scf.for %k = %c0 to %c3 step %c1 {
      %old = memref.load %acc[%i, %c0, %c0, %c0] : memref<16x1x1x1xvector<4xf32>>
      %next = arith.addf %old, %old : vector<4xf32>
      memref.store %next, %acc[%i, %c0, %c0, %c0] : memref<16x1x1x1xvector<4xf32>>
    }
  }
  return
}
