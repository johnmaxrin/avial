// REQUIRES: tier1, mpi
// DHIR-CATEGORY: elementwise-fusion
// The fused pointwise producer stays private. The window needs one element
// across each edge, and only the final result needs an allgather.
// RUN: %dhir_opt %s --dhir-bufferize -o %t.buf
// RUN: FileCheck %s --input-file=%t.buf --check-prefix=FUSED --implicit-check-not=linalg.generic
// RUN: %dhir_opt %s --dhir-bufferize=fuse-elementwise=false | FileCheck %s --check-prefix=OFF --implicit-check-not=linalg.generic
// RUN: %dhir_opt %t.buf %configs/system_config_2_cpu.json --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --dhir-to-mpi --print-ownership 2>&1 | FileCheck %s --check-prefix=HALO --implicit-check-not='call @dhir_comm_' --implicit-check-not='mpi.{{send|recv}}('
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=0 %run_mpi %s --driver %S/fused_window_driver.c --np 2 --config %configs/system_config_2_cpu.json
// RUN: env DHIR_DISTRIBUTE_MIN_WORK=0 DHIR_BUFFERIZE_FLAGS=--dhir-bufferize=fuse-elementwise=false %run_mpi %s --driver %S/fused_window_driver.c --np 2 --config %configs/system_config_2_cpu.json
// FUSED: linalg.generic
// FUSED: %[[SUM:.*]] = arith.addf
// FUSED-NEXT: arith.mulf %[[SUM]], %[[SUM]]
// FUSED: linalg.generic
// OFF-COUNT-3: linalg.generic
// HALO: [window] {{.*}}node=0 axis=0 owned=[0,9) left=0 right=1
// HALO: [window] {{.*}}node=1 axis=0 owned=[9,18) left=1 right=0
// HALO: RetainOwnedShard
// HALO-COUNT-2: call @dhir_comm_bcast(
// HALO: mpi.send(
// HALO: mpi.recv(
// HALO: mpi.send(
// HALO: mpi.recv(
// HALO: call @dhir_comm_allgather(
// HALO: mpi.barrier

#id = affine_map<(i) -> (i)>
#read = affine_map<(i,k) -> (i+k)>
#kernel = affine_map<(i,k) -> (k)>
#out = affine_map<(i,k) -> (i)>
func.func @fused_window(%x: tensor<18xf32>, %w: tensor<3xf32>) -> tensor<16xf32> {
  %zero = arith.constant 0.0 : f32
  %dst = tensor.empty() : tensor<16xf32>
  %init = linalg.fill ins(%zero : f32) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
  %e = tensor.empty() : tensor<18xf32>
  %a = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%x : tensor<18xf32>) outs(%e : tensor<18xf32>) {
  ^bb0(%v: f32, %old: f32):
    %p = arith.addf %v, %v : f32
    linalg.yield %p : f32
  } -> tensor<18xf32>
  %b = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : tensor<18xf32>) outs(%e : tensor<18xf32>) {
  ^bb0(%v: f32, %old: f32):
    %p = arith.mulf %v, %v : f32
    linalg.yield %p : f32
  } -> tensor<18xf32>
  %c = linalg.generic {indexing_maps = [#read, #kernel, #out], iterator_types = ["parallel", "reduction"]}
      ins(%b, %w : tensor<18xf32>, tensor<3xf32>) outs(%init : tensor<16xf32>) {
  ^bb0(%v: f32, %f: f32, %old: f32):
    %p = arith.mulf %v, %f : f32
    %s = arith.addf %old, %p : f32
    linalg.yield %s : f32
  } -> tensor<16xf32>
  return %c : tensor<16xf32>
}
