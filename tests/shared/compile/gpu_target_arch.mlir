// REQUIRES: tier0
// DHIR-CATEGORY: gpu-target
// dhir-attach-gpu-target gives each gpu.module an NVVM target for the
// architecture of the config's GPUs ("gpu_arch"), not a fixed chip. All GPUs
// must share one architecture: the program embeds one binary. Without any
// "gpu_arch" (hand-written specs), the chip is sm_61. The errors do not print
// the module, whose kernels would bury them.

// RUN: %dhir_opt %s --dhir-attach-gpu-target | FileCheck %s
// CHECK: gpu.module @kernels [#nvvm.target<{{.*}}chip = "sm_80"{{.*}}>]

// RUN: sed 's/"sm_80"\], "gpu_id" = \[0 : i32\]>\]/"sm_86"], "gpu_id" = [0 : i32]>]/' %s | not %dhir_opt --dhir-attach-gpu-target 2>&1 | FileCheck %s --check-prefix=MIXED --implicit-check-not="gpu.func" --implicit-check-not="see current operation"
// MIXED: error: the GPUs of the cluster config have different architectures (sm_80 on node 'node0', sm_86 on node 'node1'), but a program embeds one GPU binary

// A node with several GPUs is a device for each, which all list its GPUs.
// RUN: sed 's/"node0", "gpu_count" = 1 : i32, "gpu_arch" = \["sm_80"\], "gpu_id" = \[0 : i32\]/"node0:gpu0", "gpu_count" = 2 : i32, "gpu_arch" = ["sm_80", "sm_86"], "gpu_id" = [0 : i32, 1 : i32]/' %s | not %dhir_opt --dhir-attach-gpu-target 2>&1 | FileCheck %s --check-prefix=ONENODE
// ONENODE: error: the GPUs of the cluster config have different architectures (sm_80 on GPU 0 of node 'node0', sm_86 on GPU 1 of node 'node0'), but a program embeds one GPU binary

// RUN: sed 's/, "gpu_arch" = \["sm_80"\]//' %s | %dhir_opt --dhir-attach-gpu-target | FileCheck %s --check-prefix=FALLBACK
// FALLBACK: gpu.module @kernels [#nvvm.target<{{.*}}chip = "sm_61"{{.*}}>]

// RUN: sed 's/"sm_80"/"gfx90a"/g' %s | not %dhir_opt --dhir-attach-gpu-target 2>&1 | FileCheck %s --check-prefix=NOTNV --implicit-check-not="gpu.func" --implicit-check-not="see current operation"
// NOTNV: error: GPU architecture 'gfx90a' of node 'node0' is not an NVIDIA one (sm_<number>)

// A gpu.module that already has a target keeps it.
// CHECK: gpu.module @own [#nvvm.target<chip = "sm_90">]

module attributes {dhir.target_devices = [
    #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_80"], "gpu_id" = [0 : i32]>,
    #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "cpu", "gpu_count" = 0 : i32, "gpu_arch" = [], "gpu_id" = []>,
    #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node1", "gpu_count" = 1 : i32, "gpu_arch" = ["sm_80"], "gpu_id" = [0 : i32]>]} {
  gpu.module @kernels {
    gpu.func @k() kernel {
      gpu.return
    }
  }
  gpu.module @own [#nvvm.target<chip = "sm_90">] {
    gpu.func @k() kernel {
      gpu.return
    }
  }
}
