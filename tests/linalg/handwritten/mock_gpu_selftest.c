// Misuses the mock GPU runtime (tests/tools/mock_gpu) on purpose, one way per
// argument, to check that it catches what it is meant to catch.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void *mgpuMemAlloc(uint64_t, void *, bool);
void mgpuMemFree(void *, void *);
void mgpuMemcpy(void *, void *, size_t, void *);
void *mgpuModuleLoadJIT(void *, int, size_t);
void *mgpuModuleGetFunction(void *, const char *);
void mgpuLaunchKernel(void *, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t,
                      intptr_t, int32_t, void *, void **, void **, size_t);

int main(int argc, char **argv) {
  const char *what = argc > 1 ? argv[1] : "ok";
  float host[16] = {0};
  float *dev = mgpuMemAlloc(sizeof host, NULL, false);
  float *other = mgpuMemAlloc(4, NULL, false);
  mgpuMemcpy(dev, host, sizeof host, NULL);
  mgpuMemcpy(host, dev + 4, 8 * sizeof(float), NULL);
  mgpuMemcpy(other, dev, 4, NULL);
  void *f = mgpuModuleGetFunction(mgpuModuleLoadJIT("ptx", 2, 3), "k");
  mgpuLaunchKernel(f, 2, 3, 1, 32, 4, 1, 0, NULL, NULL, NULL, 0);

  if (!strcmp(what, "zeros")) {
    // What was copied in before the launch does not come back.
    for (int i = 0; i < 16; i++)
      host[i] = 5.0f;
    mgpuMemcpy(dev, host, sizeof host, NULL);
    mgpuMemcpy(host, dev, sizeof host, NULL);
    printf("before: %g\n", host[15]);
    mgpuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL, 0);
    mgpuMemcpy(host, dev, sizeof host, NULL);
    printf("after: %g %g\n", host[0], host[15]);
  }
  if (!strcmp(what, "store"))
    dev[5] = 1.0f; // the host writes device memory
  if (!strcmp(what, "load"))
    printf("%f\n", other[0]);
  if (!strcmp(what, "overrun"))
    mgpuMemcpy(host, dev + 8, 9 * sizeof(float), NULL);
  if (!strcmp(what, "badfree"))
    mgpuMemFree(dev + 1, NULL);
  if (!strcmp(what, "grid"))
    mgpuLaunchKernel(f, 1, 65536, 1, 1, 1, 1, 0, NULL, NULL, NULL, 0);
  if (!strcmp(what, "block"))
    mgpuLaunchKernel(f, 1, 1, 1, 32, 64, 1, 0, NULL, NULL, NULL, 0);

  mgpuMemFree(dev, NULL);
  if (strcmp(what, "leak"))
    mgpuMemFree(other, NULL);
  return 0;
}
