#include <cuda_runtime.h>
#include <stdio.h>

// TODO: get device info like max threads, blocks, (device count?), etc. for use when dispatching kernels with propper `<<<dim3>>>` values

extern "C" int init_cuda_device(int preferred_device) {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess) {
    fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
    return -1;
  }

  if (device_count == 0) {
    fprintf(stderr, "No CUDA-capable devices found.\n");
    return -1;
  }

  int target = (preferred_device >= 0 && preferred_device < device_count) ? preferred_device : 0;

  err = cudaSetDevice(target);
  if (err != cudaSuccess) {
    fprintf(stderr, "cudaSetDevice(%d) failed: %s\n", target, cudaGetErrorString(err));
    return -1;
  }

  /* Force primary context creation now instead of on first malloc/kernel */
  err = cudaFree(NULL);
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA context init failed: %s\n", cudaGetErrorString(err));
    return -1;
  }

  struct cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, target);
  printf("Using GPU %d: %s (SM %d.%d, %.1f GB)\n", target, prop.name, prop.major, prop.minor, (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

  return 0;
}
