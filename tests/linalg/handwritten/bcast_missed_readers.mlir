// REQUIRES: tier1, mpi
// DHIR-CATEGORY: broadcast-analysis (readers of a partitioned output that linalg-to-dhir used to miss).
// Each producer below is partitioned, so its rows must be broadcast before something reads more of the buffer than
// a node computed. The readers are:
//   @loop_reader:   an earlier op of the same loop, whose body reads all of %buf (next iteration);
//   @select_reader: a load through arith.select of the buffer;
//   @with_call:     a load nested in a loop whose effects are unknown (it calls a function);
//   @global_in_call: a called function, which reads the global that the producer writes;
//   @pointer_reader: a load through a pointer.
// Without the broadcast, ranks other than the one that computed a row read stale data. In @rows_in_loop, by
// contrast, the earlier op of the loop reads %a by the rows each node computed itself, so no broadcast is needed.
// RUN: %run_mpi %s --driver %S/bcast_missed_readers_driver.c --np 4
// RUN: %run_mpi %s --driver %S/bcast_missed_readers_driver.c --np 1 --config %configs/system_config_1_cpu.json

#id = affine_map<(d0) -> (d0)>

func.func private @tick()

// 3 times { out[i] = buf[15 - i]; buf[i] = 2 * out[i] }
func.func @loop_reader(%buf: memref<16xf32>, %out: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c15 = arith.constant 15 : index
  scf.for %t = %c0 to %c3 step %c1 {
    linalg.generic {indexing_maps = [#id], iterator_types = ["parallel"]}
        outs(%out : memref<16xf32>) {
    ^bb0(%o: f32):
      %i = linalg.index 0 : index
      %j = arith.subi %c15, %i : index
      %v = memref.load %buf[%j] : memref<16xf32>
      linalg.yield %v : f32
    }
    linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
        ins(%out : memref<16xf32>) outs(%buf : memref<16xf32>) {
    ^bb0(%a: f32, %b: f32):
      %w = arith.addf %a, %a : f32
      linalg.yield %w : f32
    }
  }
  return
}

// a = x + x; res[0] = (c ? a : other)[5]
func.func @select_reader(%x: memref<16xf32>, %a: memref<16xf32>, %other: memref<16xf32>,
                         %res: memref<1xf32>, %c: i1) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %s = arith.select %c, %a, %other : memref<16xf32>
  %v = memref.load %s[%c5] : memref<16xf32>
  memref.store %v, %res[%c0] : memref<1xf32>
  return
}

// a = x + x; for t in 0..2 { tick(); res[t] = a[5] }
func.func @with_call(%x: memref<16xf32>, %a: memref<16xf32>, %res: memref<2xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  scf.for %t = %c0 to %c2 step %c1 {
    func.call @tick() : () -> ()
    %v = memref.load %a[%c5] : memref<16xf32>
    memref.store %v, %res[%t] : memref<2xf32>
  }
  return
}

// state = x + x; res[0] = state[5], in @peek
memref.global "private" @state : memref<16xf32> = uninitialized
func.func private @peek(%res: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %g = memref.get_global @state : memref<16xf32>
  %v = memref.load %g[%c5] : memref<16xf32>
  memref.store %v, %res[%c0] : memref<1xf32>
  return
}
func.func @global_in_call(%x: memref<16xf32>, %res: memref<1xf32>) {
  %g = memref.get_global @state : memref<16xf32>
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%g : memref<16xf32>)
  func.call @peek(%res) : (memref<1xf32>) -> ()
  return
}

// a = x + x; res[0] = a[5]
func.func @pointer_reader(%x: memref<16xf32>, %a: memref<16xf32>, %res: memref<1xf32>) {
  %c0 = arith.constant 0 : index
  linalg.add ins(%x, %x : memref<16xf32>, memref<16xf32>) outs(%a : memref<16xf32>)
  %address = memref.extract_aligned_pointer_as_index %a : memref<16xf32> -> index
  %int = arith.index_cast %address : index to i64
  %pointer = llvm.inttoptr %int : i64 to !llvm.ptr
  %element = llvm.getelementptr %pointer[5] : (!llvm.ptr) -> !llvm.ptr, f32
  %v = llvm.load %element : !llvm.ptr -> f32
  memref.store %v, %res[%c0] : memref<1xf32>
  return
}

// 3 times { t = a * b; a = t + b }, each op by rows.
func.func @rows_in_loop(%a: memref<16x16xf32>, %b: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %c3 step %c1 {
    %t = memref.alloc() : memref<16x16xf32>
    linalg.mul ins(%a, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%t : memref<16x16xf32>)
    linalg.add ins(%t, %b : memref<16x16xf32>, memref<16x16xf32>) outs(%a : memref<16x16xf32>)
    memref.dealloc %t : memref<16x16xf32>
  }
  return
}
