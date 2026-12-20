// REQUIRES: tier1, mpi
// DHIR-CATEGORY: linalg-partitioning (a body that writes through a pointer; AN-27).
// The op's body doubles a[i] through a pointer to %a taken outside it, so its body captures no buffer at all; a
// loop then copies %a on every rank. The op must not be distributed (which rows each node writes is unknown) and
// %a, its own input, must be an output of its task, so that dhir-to-mpi broadcasts it. When the body's writes
// were looked for only among the buffers it captures, each node doubled only its rows of its own copy of %a.
// RUN: %run_mpi %s --driver %S/body_pointer_write_driver.c --np 4
// RUN: %run_mpi %s --driver %S/body_pointer_write_driver.c --np 1 --config %configs/system_config_1_cpu.json

#id = affine_map<(i) -> (i)>

// o = a; a[i] = 2 * a[i] (through %p); res = a
func.func @pointer_write(%a: memref<8xf32>, %o: memref<8xf32>, %res: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %addr = memref.extract_aligned_pointer_as_index %a : memref<8xf32> -> index
  %int = arith.index_cast %addr : index to i64
  %p = llvm.inttoptr %int : i64 to !llvm.ptr
  linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%a : memref<8xf32>) outs(%o : memref<8xf32>) {
  ^bb0(%x: f32, %y: f32):
    %i = linalg.index 0 : index
    %i64 = arith.index_cast %i : index to i64
    %q = llvm.getelementptr %p[%i64] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %d = arith.addf %x, %x : f32
    llvm.store %d, %q : f32, !llvm.ptr
    linalg.yield %x : f32
  }
  scf.for %i = %c0 to %c8 step %c1 {
    %v = memref.load %a[%i] : memref<8xf32>
    memref.store %v, %res[%i] : memref<8xf32>
  }
  return
}
