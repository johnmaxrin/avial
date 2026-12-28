// Uses libdhir_gpu's device memory functions (libs/dhirGpuMemory.h) under the
// mock GPU runtime, as a program that dhir-to-mpi forgot a call in would: with
// "device", a task reads a device copy older than the host's; with "host", the
// host reads a buffer whose newer contents are on the device, and with "write"
// it writes one. With "midtask" and "partial", a call is wrong. With "unload",
// nothing is forgotten: a constant is used, its module is unloaded, and another
// one takes its place.
#include "../../libs/dhirGpuMemory.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *__wrap_mgpuModuleLoad(void *data, size_t gpuBlobSize);
void __wrap_mgpuModuleUnload(void *module);

enum { N = 16, BYTES = N * sizeof(float) };
// From malloc: clang does not check accesses at a fixed place in a global.
static float *buffer;

static void acquire(int32_t access) {
  dhir_gpu_task_uses(buffer, BYTES, buffer, BYTES, access);
  dhir_gpu_acquire(0);
}

int main(int argc, char **argv) {
  const char *what = argc > 1 ? argv[1] : "ok";
  buffer = calloc(N, sizeof(float));
  if (!strcmp(what, "midtask")) {
    // The task has its device memory, so it would not see this write.
    acquire(DHIR_GPU_READ);
    dhir_gpu_host_access(buffer, BYTES, DHIR_GPU_WRITE);
  }
  if (!strcmp(what, "partial")) {
    // What the task leaves unwritten would come back undefined.
    acquire(DHIR_GPU_WRITE);
  }
  if (!strcmp(what, "unload")) {
    void *module = __wrap_mgpuModuleLoad("", 0);
    acquire(DHIR_GPU_READ | DHIR_GPU_CONSTANT);
    dhir_gpu_task_done();
    __wrap_mgpuModuleUnload(module);
    buffer[0] = 1.0f;
    acquire(DHIR_GPU_READ | DHIR_GPU_CONSTANT);
    dhir_gpu_task_done();
    return 0;
  }
  acquire(DHIR_GPU_READ);
  dhir_gpu_task_done();
  if (strcmp(what, "device"))
    dhir_gpu_host_access(&buffer[5], sizeof(float), DHIR_GPU_WRITE);
  buffer[5] = 1.0f;
  acquire(DHIR_GPU_READ);
  dhir_gpu_task_done();

  acquire(DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
  dhir_gpu_task_done();
  if (strcmp(what, "host"))
    dhir_gpu_host_access(&buffer[3], sizeof(float), DHIR_GPU_READ);
  printf("the host reads %g\n", *(volatile float *)&buffer[3]);
  if (!strcmp(what, "write"))
    ((volatile float *)buffer)[9] = 1.0f;
  dhir_gpu_sync_host();
  printf("the caller reads %g\n", *(volatile float *)&buffer[4]);
  return 0;
}
