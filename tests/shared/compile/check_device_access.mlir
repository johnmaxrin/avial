// REQUIRES: tier0
// DHIR-CATEGORY: gpu-device-access
// dhir-check-device-access: host code may use a buffer from gpu.alloc (or a
// view of one) only through gpu.memcpy, gpu.memset, gpu.dealloc, as a
// gpu.launch_func operand, or in memref.dim. Anything else would make the host
// load or store device memory.

// RUN: %dhir_opt %s --split-input-file --dhir-check-device-access --verify-diagnostics

// Allowed: copies both ways, a view passed to a kernel, its size, the free.
module attributes {gpu.container_module} {
  gpu.module @k {
    gpu.func @k(%m: memref<4x8xf32, strided<[8, 1]>>) kernel {
      gpu.return
    }
  }
  func.func @ok(%host: memref<8x8xf32>) -> index {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %f = arith.constant 0 : i32
    %dev = gpu.alloc () : memref<8x8xf32>
    gpu.memcpy %dev, %host : memref<8x8xf32>, memref<8x8xf32>
    %top = memref.subview %dev[0, 0] [4, 8] [1, 1] : memref<8x8xf32> to memref<4x8xf32, strided<[8, 1]>>
    gpu.launch_func @k::@k blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%top : memref<4x8xf32, strided<[8, 1]>>)
    %d = memref.dim %dev, %c0 : memref<8x8xf32>
    gpu.memcpy %host, %dev : memref<8x8xf32>, memref<8x8xf32>
    gpu.dealloc %dev : memref<8x8xf32>
    return %d : index
  }
}

// -----

func.func @host_copy(%host: memref<8xf32>) {
  // expected-note @below {{device buffer allocated here}}
  %dev = gpu.alloc () : memref<8xf32>
  // expected-error @below {{'memref.copy' uses device memory on the host; only gpu.memcpy may copy between host and device}}
  memref.copy %dev, %host : memref<8xf32> to memref<8xf32>
  gpu.dealloc %dev : memref<8xf32>
  return
}

// -----

func.func @host_linalg_on_view() {
  %f = arith.constant 1.0 : f32
  // expected-note @below {{device buffer allocated here}}
  %dev = gpu.alloc () : memref<8x8xf32>
  %row = memref.subview %dev[2, 0] [1, 8] [1, 1] : memref<8x8xf32> to memref<8xf32, strided<[1], offset: 16>>
  // expected-error @below {{'linalg.fill' uses device memory on the host; only gpu.memcpy may copy between host and device}}
  linalg.fill ins(%f : f32) outs(%row : memref<8xf32, strided<[1], offset: 16>>)
  gpu.dealloc %dev : memref<8x8xf32>
  return
}

// -----

func.func @host_loop_store(%v: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  // expected-note @below {{device buffer allocated here}}
  %dev = gpu.alloc () : memref<8xf32>
  scf.for %i = %c0 to %c8 step %c1 {
    // expected-error @below {{'memref.store' uses device memory on the host; only gpu.memcpy may copy between host and device}}
    memref.store %v, %dev[%i] : memref<8xf32>
  }
  gpu.dealloc %dev : memref<8xf32>
  return
}

// -----

func.func @escapes() -> memref<8xf32> {
  // expected-note @below {{device buffer allocated here}}
  %dev = gpu.alloc () : memref<8xf32>
  // expected-error @below {{'func.return' uses device memory on the host; only gpu.memcpy may copy between host and device}}
  return %dev : memref<8xf32>
}

// -----

// A kernel operand must be device memory too: here a host buffer.
module attributes {gpu.container_module} {
  gpu.module @k {
    gpu.func @k(%m: memref<8xf32>) kernel {
      gpu.return
    }
  }
  func.func @host_operand(%host: memref<8xf32>) {
    %c1 = arith.constant 1 : index
    %table = memref.get_global @table : memref<8xf32>
    // expected-error @below {{kernel operand #0 is not device memory (from gpu.alloc or libdhir_gpu): the kernel would read host memory}}
    gpu.launch_func @k::@k blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%table : memref<8xf32>)
    return
  }
  memref.global "private" constant @table : memref<8xf32> = dense<1.0>
}

// -----

// An op that uses the buffer twice gets one error.
func.func @twice() {
  // expected-note @below {{device buffer allocated here}}
  %dev = gpu.alloc () : memref<8xf32>
  // expected-error @below {{'memref.copy' uses device memory on the host; only gpu.memcpy may copy between host and device}}
  memref.copy %dev, %dev : memref<8xf32> to memref<8xf32>
  gpu.dealloc %dev : memref<8xf32>
  return
}

// -----

// Memory from the runtime library (libdhir_gpu), as dhir-to-mpi marks it, is
// device memory too.
module attributes {gpu.container_module} {
  gpu.module @k {
    gpu.func @k(%m: memref<8xf32>) kernel {
      gpu.return
    }
  }
  func.func @runtime_memory(%desc: !llvm.struct<(ptr, ptr, i64)>, %v: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // expected-note @below {{device buffer allocated here}}
    %first = builtin.unrealized_conversion_cast %desc : !llvm.struct<(ptr, ptr, i64)> to memref<f32> {dhir.device_memory}
    %dev = memref.reinterpret_cast %first to offset: [0], sizes: [8], strides: [1] : memref<f32> to memref<8xf32>
    gpu.launch_func @k::@k blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%dev : memref<8xf32>)
    // expected-error @below {{'memref.store' uses device memory on the host; only gpu.memcpy may copy between host and device}}
    memref.store %v, %dev[%c0] : memref<8xf32>
    return
  }
  func.func @other_memory(%desc: !llvm.struct<(ptr, ptr, i64)>) {
    %c1 = arith.constant 1 : index
    %first = builtin.unrealized_conversion_cast %desc : !llvm.struct<(ptr, ptr, i64)> to memref<f32>
    %host = memref.reinterpret_cast %first to offset: [0], sizes: [8], strides: [1] : memref<f32> to memref<8xf32>
    // expected-error @below {{kernel operand #0 is not device memory (from gpu.alloc or libdhir_gpu): the kernel would read host memory}}
    gpu.launch_func @k::@k blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%host : memref<8xf32>)
    return
  }
}
