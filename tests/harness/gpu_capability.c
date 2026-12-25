// libdhir_gpu's check that the GPU can run a program's kernels, with mocks of
// the CUDA driver and of the CUDA runtime wrappers it calls. For GPU modules in
// each format that dhir-opt embeds, on GPUs of several compute capabilities,
// prints whether the check passes. The modules have only what the check reads,
// laid out as CUDA 12.9's ptxas and fatbinary do.
//
// With the argument "error", the driver has no GPU; with "late", a module is
// recorded after the check and a kernel of it is looked up. With "second", the
// process is given GPU 1, whose capability is not that of GPU 0; "stream" and
// "bound" are the same where no stream can be created on it, and where the
// wrappers were called before and stay on GPU 0.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int gpu, noDevice, queries;
static int others; // The capability of the GPUs after the first, if not 0

int cuInit(unsigned flags) {
  (void)flags;
  queries++;
  return noDevice ? 100 : 0; // CUDA_ERROR_NO_DEVICE
}
int cuDeviceGet(int *device, int ordinal) {
  *device = ordinal;
  return 0;
}
int cuDeviceGetAttribute(int *value, int attribute, int device) {
  int capability = device && others ? others : gpu;
  *value = attribute == 75 ? capability / 10 : capability % 10;
  return 0;
}

// MLIR's wrappers stay on the GPU that is the default at their first call.
static int defaultDevice, boundDevice = -1, noStream;
void mgpuSetDefaultDevice(int32_t device) { defaultDevice = device; }
void *__real_mgpuStreamCreate(void) {
  if (noStream)
    return NULL;
  if (boundDevice < 0)
    boundDevice = defaultDevice;
  return &boundDevice;
}
void __real_mgpuStreamDestroy(void *stream) { (void)stream; }
int cuDevicePrimaryCtxGetState(int device, unsigned *flags, int *active) {
  *flags = 0;
  *active = device == boundDevice;
  return 0;
}

void *__real_mgpuModuleLoad(void *data, size_t size) {
  (void)size;
  return data;
}
void *__real_mgpuModuleLoadJIT(void *data, int optLevel, size_t size) {
  (void)optLevel;
  (void)size;
  return data;
}
void *__real_mgpuModuleGetFunction(void *module, const char *name) {
  (void)name;
  return module;
}
void __real_mgpuModuleUnload(void *module) { (void)module; }

void *__wrap_mgpuModuleLoad(void *data, size_t size);
void *__wrap_mgpuModuleLoadJIT(void *data, int optLevel, size_t size);
void *__wrap_mgpuModuleGetFunction(void *handle, const char *name);
void __wrap_mgpuModuleUnload(void *handle);
int dhir_gpu_use_device(int device);

static void put(char *at, uint64_t value, size_t bytes) {
  memcpy(at, &value, bytes);
}

static size_t elf(char *out, int capability) {
  memset(out, 0, 64);
  memcpy(out, "\177ELF\2\1\1", 7);
  if (capability < 100) {
    out[8] = 7;
    put(out + 48, 0x500u | capability | capability << 16, 4);
  } else {
    out[8] = 8;
    put(out + 48, 0x6000002u | capability << 8, 4);
  }
  return 64;
}

// One entry of a fat binary, with `size` bytes that nothing reads.
static size_t entry(char *out, int kind, int capability, size_t size) {
  size_t header = kind == 1 ? 80 : 64;
  memset(out, 0, header + size);
  put(out, kind, 2);
  put(out + 4, header, 4);
  put(out + 8, size, 8);
  put(out + 28, capability, 4);
  return header + size;
}

// Machine code and, if `ptx`, PTX.
static size_t fat(char *out, int capability, int ptx) {
  size_t size = entry(out + 16, 2, capability, 1864);
  if (ptx)
    size += entry(out + 16 + size, 1, capability, 88);
  put(out, 0xba55ed50, 4);
  put(out + 4, 1, 2);
  put(out + 6, 16, 2);
  put(out + 8, size, 8);
  return 16 + size;
}

static void check(const char *what, void *module) {
  static const int gpus[] = {52, 60, 61, 62, 75, 100, 103};
  printf("%s:", what);
  for (size_t i = 0; i < sizeof gpus / sizeof *gpus; i++) {
    gpu = gpus[i];
    printf(" %d=%s", gpu, dhir_gpu_use_device(0) ? "yes" : "no");
  }
  printf("\n");
  __wrap_mgpuModuleUnload(module);
}

static void checkPtx(const char *what, char *ptx) {
  check(what, __wrap_mgpuModuleLoadJIT(ptx, 2, strlen(ptx)));
}

int main(int argc, char **argv) {
  static char ptx61[] = "//\n// Not a directive: .target sm_90\n//\n\n"
                        ".version 5.0\n.target sm_61, debug\n"
                        ".address_size 64\n";
  static char image[4096];
  noDevice = argc > 1 && !strcmp(argv[1], "error");
  if (noDevice) {
    __wrap_mgpuModuleLoadJIT(ptx61, 2, sizeof ptx61);
    printf("check: %d\n", dhir_gpu_use_device(0));
    return 0;
  }
  if (argc > 1 && !strcmp(argv[1], "late")) {
    gpu = 52;
    printf("check: %d\n", dhir_gpu_use_device(0));
    fflush(stdout);
    void *module = __wrap_mgpuModuleLoadJIT(ptx61, 2, sizeof ptx61);
    __wrap_mgpuModuleGetFunction(module, "main_kernel");
    printf("loaded\n");
    return 0;
  }
  if (argc > 1) {
    noStream = !strcmp(argv[1], "stream");
    if (!strcmp(argv[1], "bound"))
      __real_mgpuStreamCreate();
    __wrap_mgpuModuleLoadJIT(ptx61, 2, sizeof ptx61);
    gpu = 52;
    others = 61;
    printf("GPU 1: %d\n", dhir_gpu_use_device(1));
    printf("used: %d\n", boundDevice);
    return 0;
  }

  checkPtx("PTX sm_61", ptx61);
  checkPtx("PTX sm_100", ".version 8.6\n.target\tsm_100\n");
  check("ELF sm_61", __wrap_mgpuModuleLoad(image, elf(image, 61)));
  check("ELF sm_100", __wrap_mgpuModuleLoad(image, elf(image, 100)));
  check("fat ELF sm_61", __wrap_mgpuModuleLoad(image, fat(image, 61, 0)));
  check("fat ELF+PTX sm_61", __wrap_mgpuModuleLoad(image, fat(image, 61, 1)));

  // Two modules, of which the GPU must run both.
  void *first = __wrap_mgpuModuleLoadJIT(ptx61, 2, sizeof ptx61);
  check("PTX sm_61 and ELF sm_75",
        __wrap_mgpuModuleLoad(image, elf(image, 75)));
  __wrap_mgpuModuleUnload(first);

  // Nothing is known of these, so the driver decides, and is not asked now.
  queries = 0;
  checkPtx("PTX without a target", ".version 5.0\n");
  checkPtx("PTX cut short", ".version 5.0\n.target sm");
  check("ELF cut short", __wrap_mgpuModuleLoad(image, elf(image, 61) - 20));
  check("other data", __wrap_mgpuModuleLoad("unknown", 7));
  check("fat, unknown kind",
        __wrap_mgpuModuleLoad(image, (fat(image, 61, 0), image[16] = 9, 1944)));
  // The machine code's entry says that it goes on after the end of the file.
  size_t size = fat(image, 61, 1);
  put(image + 16 + 8, 1 << 20, 8);
  check("fat, wrong size", __wrap_mgpuModuleLoad(image, size));
  check("no bytes", __wrap_mgpuModuleLoad(NULL, 0));
  printf("queries: %d\n", queries);
  return 0;
}
