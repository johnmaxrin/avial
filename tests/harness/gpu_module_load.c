// libdhir_gpu's lazy loading of a GPU module, with mocks of the CUDA runtime
// wrappers it calls. Eight threads look up a kernel at once, then the main
// thread does three times; prints each load, and the number of them.
// With the argument "fail", loading the module fails; with "retry", it does
// until device memory was freed.
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static atomic_int loads;
static int fail, retry, freed;

void *__real_mgpuModuleLoad(void *data, size_t size) {
  (void)data;
  (void)size;
  fprintf(stderr, "load\n");
  atomic_fetch_add(&loads, 1);
  usleep(50000); // as a real load takes a while, so that the threads overlap
  return fail || (retry && !freed) ? NULL : malloc(1);
}
void *__real_mgpuModuleLoadJIT(void *data, int optLevel, size_t size) {
  (void)optLevel;
  return __real_mgpuModuleLoad(data, size);
}
void *__real_mgpuModuleGetFunction(void *module, const char *name) {
  (void)name;
  if (!module)
    fprintf(stderr, "lookup in a null module\n");
  return module;
}
void __real_mgpuModuleUnload(void *module) { free(module); }
void __real_mgpuMemcpy(void *dst, void *src, size_t size, void *stream) {
  (void)dst;
  (void)src;
  (void)size;
  (void)stream;
}
void __real_mgpuStreamSynchronize(void *stream) { (void)stream; }

// In libdhir_gpu's other object file, which this program does not link.
int32_t dhir_gpu_free_unused(void) {
  fprintf(stderr, "free\n");
  return retry && !freed++;
}

void *__wrap_mgpuModuleLoadJIT(void *data, int optLevel, size_t size);
void *__wrap_mgpuModuleGetFunction(void *handle, const char *name);
void __wrap_mgpuModuleUnload(void *handle);

static void *handle;
static pthread_barrier_t start;

static void *worker(void *arg) {
  (void)arg;
  pthread_barrier_wait(&start);
  return __wrap_mgpuModuleGetFunction(handle, "main_kernel");
}

int main(int argc, char **argv) {
  fail = argc > 1 && !strcmp(argv[1], "fail");
  retry = argc > 1 && !strcmp(argv[1], "retry");
  static char ptx[] = "ptx";
  handle = __wrap_mgpuModuleLoadJIT(ptx, 2, sizeof ptx);
  pthread_barrier_init(&start, NULL, 8);
  pthread_t threads[8];
  for (int i = 0; i < 8; i++)
    pthread_create(&threads[i], NULL, worker, NULL);
  for (int i = 0; i < 8; i++)
    pthread_join(threads[i], NULL);
  for (int i = 0; i < 3; i++)
    __wrap_mgpuModuleGetFunction(handle, "main_kernel");
  printf("%d load(s) for 11 lookups\n", loads);
  __wrap_mgpuModuleUnload(handle);
  return 0;
}
