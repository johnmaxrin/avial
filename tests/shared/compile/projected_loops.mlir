// REQUIRES: tier0
// DHIR-CATEGORY: bounded windows
// RUN: %dhir_opt %s --dhir-attach-topology=config=%configs/system_config_2_cpu.json --convert-affine-to-dhir='include-mapped=true' | FileCheck %s --check-prefix=FOLD
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate -o %t.tasks
// RUN: FileCheck %s --input-file=%t.tasks --check-prefix=TILE
// RUN: %dhir_opt %t.tasks %configs/system_config_2_cpu.json --dhir-to-mpi -o %t.resumed
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --std-to-dhir --lower-replicate --dhir-to-mpi -o %t.direct
// RUN: diff -u %t.direct %t.resumed
// RUN: %dhir_opt %t.tasks --emit-bytecode | %dhir_opt --pass-pipeline='builtin.module(dhir-pipeline{dhir-to-mpi})' | FileCheck %s --check-prefix=EXCHANGE --implicit-check-not='call @dhir_comm_allgather'
// RUN: %dhir_opt %s %configs/system_config_2_cpu.json --affine-to-dhir --linalg-to-dhir --distribute-min-work=0 --task-parallel-loops=false --std-to-dhir | FileCheck %s --check-prefix=SERIAL --implicit-check-not=scf.parallel
// SERIAL: scf.for
// SERIAL: memref.load {{.*}} : memref<1x8x34x66xf32
// RUN: %python %S/projected_loop_controls.py %dhir_opt %configs/system_config_2_cpu.json %s
// RUN: FileCheck %s --input-file=%t.direct --check-prefix=EXCHANGE --implicit-check-not='call @dhir_comm_allgather'

// The two owners supply [0,33) and [33,66). Each consumer needs exactly
// one row from the other owner. The height used for the bias stays global.
// TILE-LABEL: scheduleName = "mapped_then_scf"
// TILE: %[[START:.*]] = arith.constant 32 : index
// TILE: memref.subview %{{.*}}[0, 0, 0, 0] [1, 8, 33, 66]
// TILE: memref.subview %{{.*}}[0, 0, 33, 0] [1, 8, 33, 66]
// TILE: memref.subview %{{.*}}[0, 0, 0, 0] [1, 8, 34, 66]
// TILE: memref.subview %{{.*}}[0, 0, 32, 0] [1, 8, 34, 66]
// TILE: memref.subview %{{.*}}[0, 0, 32, 0] [1, 2, 32, 64]
// TILE: %[[GLOBAL:.*]] = arith.addi {{.*}}, %[[START]] : index
// TILE: scf.for {{.*}} iter_args
// TILE: memref.load {{.*}} : memref<1x8x34x66xf32
// TILE: arith.index_cast %[[GLOBAL]] : index to i32
// EXCHANGE-LABEL: func.func @mapped_then_scf(
// EXCHANGE-COUNT-2: mpi.send({{.*}}memref<1x8x{{.*}}x66xf32
// EXCHANGE: mpi.send({{.*}}memref<1x2x{{.*}}x64xf32
// EXCHANGE: mpi.barrier
func.func @mapped_then_scf(%src: memref<1x8x66x66xf32> {dhir.replicated},
                        %filter: memref<2x8x3x3xf32> {dhir.replicated},
                        %dst: memref<1x2x64x64xf32> {dhir.replicated}) {
  %tmp = memref.alloc() : memref<1x8x66x66xf32>
  linalg.add ins(%src, %src : memref<1x8x66x66xf32>, memref<1x8x66x66xf32>) outs(%tmp : memref<1x8x66x66xf32>)
  %zero = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %n = %c0 to %c1 step %c1 {
    scf.for %f = %c0 to %c2 step %c1 {
      scf.for %h = %c0 to %c64 step %c1 {
        scf.for %w = %c0 to %c64 step %c1 {
          %total = scf.for %c = %c0 to %c8 step %c1 iter_args(%acc = %zero) -> f32 {
            %row = scf.for %ky = %c0 to %c3 step %c1 iter_args(%r = %acc) -> f32 {
              %col = scf.for %kx = %c0 to %c3 step %c1 iter_args(%v = %r) -> f32 {
                %y = arith.addi %h, %ky : index
                %x = arith.addi %w, %kx : index
                %a = memref.load %tmp[%n, %c, %y, %x] : memref<1x8x66x66xf32>
                %b = memref.load %filter[%f, %c, %ky, %kx] : memref<2x8x3x3xf32>
                %product = arith.mulf %a, %b : f32
                %s = arith.addf %v, %product : f32
                scf.yield %s : f32
              }
              scf.yield %col : f32
            }
            scf.yield %row : f32
          }
          %hi = arith.index_cast %h : index to i32
          %bias = arith.sitofp %hi : i32 to f32
          %result = arith.addf %total, %bias : f32
          memref.store %result, %dst[%n, %f, %h, %w] : memref<1x2x64x64xf32>
        }
      }
    }
  }
  memref.dealloc %tmp : memref<1x8x66x66xf32>
  return
}

// The same computation with explicit affine loads, a direct indexing map
// for height, and a composed affine.apply for width.
// FOLD-LABEL: func.func @affine_window(
// FOLD: scf.parallel
// FOLD: affine.for {{.*}} iter_args
// FOLD-NOT: affine.apply
// FOLD: memref.load {{.*}} : memref<1x8x34x66xf32
// TILE-LABEL: scheduleName = "affine_window"
// TILE: memref.subview %{{.*}}[0, 0, 0, 0] [1, 8, 33, 66]
// TILE: memref.subview %{{.*}}[0, 0, 33, 0] [1, 8, 33, 66]
// TILE: memref.subview %{{.*}}[0, 0, 0, 0] [1, 8, 34, 66]
// TILE: memref.subview %{{.*}}[0, 0, 32, 0] [1, 8, 34, 66]
// TILE: scf.for {{.*}} iter_args
// TILE: memref.load {{.*}} : memref<1x8x34x66xf32
// EXCHANGE-LABEL: func.func @affine_window(
// EXCHANGE-COUNT-2: mpi.send({{.*}}memref<1x8x{{.*}}x66xf32
// EXCHANGE: mpi.send({{.*}}memref<1x2x{{.*}}x64xf32
// EXCHANGE: mpi.barrier
#plus = affine_map<(w, k) -> (w + k)>
func.func @affine_window(%src: memref<1x8x66x66xf32> {dhir.replicated},
                         %filter: memref<2x8x3x3xf32> {dhir.replicated},
                         %dst: memref<1x2x64x64xf32> {dhir.replicated}) {
  %tmp = memref.alloc() : memref<1x8x66x66xf32>
  affine.for %n = 0 to 1 {
    affine.for %c = 0 to 8 {
      affine.for %h = 0 to 66 {
        affine.for %w = 0 to 66 {
          %a = affine.load %src[%n, %c, %h, %w] : memref<1x8x66x66xf32>
          %b = arith.addf %a, %a : f32
          affine.store %b, %tmp[%n, %c, %h, %w] : memref<1x8x66x66xf32>
        }
      }
    }
  }
  %zero = arith.constant 0.0 : f32
  affine.for %n = 0 to 1 {
    affine.for %f = 0 to 2 {
      affine.for %h = 0 to 64 {
        affine.for %w = 0 to 64 {
          %total = affine.for %c = 0 to 8 iter_args(%acc = %zero) -> f32 {
            %row = affine.for %ky = 0 to 3 iter_args(%r = %acc) -> f32 {
              %col = affine.for %kx = 0 to 3 iter_args(%v = %r) -> f32 {
                %x = affine.apply #plus(%w, %kx)
                %a = affine.load %tmp[%n, %c, %h + %ky, %x] : memref<1x8x66x66xf32>
                %b = affine.load %filter[%f, %c, %ky, %kx] : memref<2x8x3x3xf32>
                %product = arith.mulf %a, %b : f32
                %s = arith.addf %v, %product : f32
                affine.yield %s : f32
              }
              affine.yield %col : f32
            }
            affine.yield %row : f32
          }
          %hi = arith.index_cast %h : index to i32
          %bias = arith.sitofp %hi : i32 to f32
          %result = arith.addf %total, %bias : f32
          affine.store %result, %dst[%n, %f, %h, %w] : memref<1x2x64x64xf32>
        }
      }
    }
  }
  memref.dealloc %tmp : memref<1x8x66x66xf32>
  return
}

// Reverse the mixed edge. This time the accumulator is seeded by the caller.
// TILE-LABEL: scheduleName = "scf_then_mapped"
// TILE: memref.subview %{{.*}}[0, 0, 0, 0] [1, 8, 33, 66]
// TILE: memref.subview %{{.*}}[0, 0, 33, 0] [1, 8, 33, 66]
// TILE: memref.subview %{{.*}}[0, 0, 0, 0] [1, 8, 34, 66]
// TILE: memref.subview %{{.*}}[0, 0, 32, 0] [1, 8, 34, 66]
// EXCHANGE-LABEL: func.func @scf_then_mapped(
// EXCHANGE-COUNT-2: mpi.send({{.*}}memref<1x8x{{.*}}x66xf32
// EXCHANGE: mpi.send({{.*}}memref<1x2x{{.*}}x64xf32
// EXCHANGE: mpi.barrier
func.func @scf_then_mapped(%src: memref<1x8x66x66xf32> {dhir.replicated},
                           %filter: memref<2x8x3x3xf32> {dhir.replicated},
                           %dst: memref<1x2x64x64xf32> {dhir.replicated}) {
  %tmp = memref.alloc() : memref<1x8x66x66xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c66 = arith.constant 66 : index
  scf.for %n = %c0 to %c1 step %c1 {
    scf.for %c = %c0 to %c8 step %c1 {
      scf.for %h = %c0 to %c66 step %c1 {
        scf.for %w = %c0 to %c66 step %c1 {
          %x = memref.load %src[%n, %c, %h, %w] : memref<1x8x66x66xf32>
          %y = arith.addf %x, %x : f32
          memref.store %y, %tmp[%n, %c, %h, %w] : memref<1x8x66x66xf32>
        }
      }
    }
  }
  linalg.conv_2d_nchw_fchw {strides = dense<1> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}
      ins(%tmp, %filter : memref<1x8x66x66xf32>, memref<2x8x3x3xf32>)
      outs(%dst : memref<1x2x64x64xf32>)
  memref.dealloc %tmp : memref<1x8x66x66xf32>
  return
}

// A lossy coordinate cast destroys the asserted window relation. Preserve
// the original rank-four loop rather than narrowing its input descriptor.
// TILE-LABEL: func.func @narrowed_index(
// TILE-NOT: memref.subview
// TILE: arith.index_castui {{.*}} : index to i4
// TILE-NOT: memref.subview
// TILE: memref.load {{.*}} : memref<1x1x66x1xf32>
func.func @narrowed_index(%src: memref<1x1x66x1xf32> {dhir.replicated},
                          %dst: memref<1x1x64x1xf32> {dhir.replicated}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant 0.0 : f32
  scf.for %h = %c0 to %c64 step %c1 {
    %s = scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %zero) -> f32 {
      %tiny = arith.index_castui %h : index to i4
      %row = arith.index_castui %tiny : i4 to index
      %y = arith.addi %row, %k : index
      %a = memref.load %src[%c0, %c0, %y, %c0] : memref<1x1x66x1xf32>
      %v = arith.addf %acc, %a : f32
      scf.yield %v : f32
    }
    memref.store %s, %dst[%c0, %c0, %h, %c0] : memref<1x1x64x1xf32>
  }
  return
}
