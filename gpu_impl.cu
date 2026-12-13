#include <cuda_runtime.h>
#include <stddef.h>

#include <cassert>

#include "dat_buff.h"
#include "gpu_impl.h"
#include "gpu_utils.h"
#include "num_types.h"
#include "tensor.h"

__global__ void matmul_kernel(const f32* d_dat_a, const f32* d_dat_b, f32* d_dat_r, int I, int J, int K) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x;
  int ty = blockIdx.y * blockDim.y + threadIdx.y;

  f32 C_i_j = 0;

  for (int k = 0; k < K; ++k) {
    f32 A_i_k = d_dat_a[tx * K + k];
    f32 B_k_j = d_dat_b[k * J + ty];

    C_i_j += (A_i_k * B_k_j);
  }

  d_dat_r[tx * I + ty] = C_i_j;
}

extern "C" __host__ void gpu_matmul(const tensor_t* a, const tensor_t* b, tensor_t* r) {
  assert(a->flags.mem == OWNER && b->flags.mem == OWNER);

  const u64* dims_a = a->dims;
  const u64* dims_b = b->dims;

  int k = dims_a[1];

  assert(a->rank == 2 && b->rank == 2 && dims_b[0] == k);

  int i = dims_a[0];
  int j = dims_b[1];

  data_buff_t* a_buff = a->buff;
  data_buff_t* b_buff = b->buff;

  if (a_buff->device == CPU) a_buff = move_buff_to_gpu(a_buff);
  if (b_buff->device == CPU) b_buff = move_buff_to_gpu(b_buff);

  f32* d_dat_r = NULL;
  size_t d_r_sz = i + j * sizeof(float);
  cudaMalloc(&d_dat_r, d_r_sz);

  /**
   * max thread block (x,y,z): (1024, 1024, 64)
   * max grid size    (x,y,z): (2147483647, 65535, 65535)
   */

  /**
   * Maximum number of threads per multiprocessor: deviceProp.maxThreadsPerMultiProcessor
   * Maximum number of threads per block:          deviceProp.maxThreadsPerBlock
   * Max dim size of a thread block (x,y,z) (1024, 1024, 64):  deviceProp.maxThreadsDim[0], deviceProp.maxThreadsDim[1], deviceProp.maxThreadsDim[2]
   * Max dim size of a grid size    (x,y,z) (2147483647, 65535, 65535):  deviceProp.maxGridSize[0], deviceProp.maxGridSize[1], deviceProp.maxGridSize[2]
   */

  matmul_kernel<<<i, j>>>(a->buff->data, b->buff->data, d_dat_r, i, j, k);
  cudaDeviceSynchronize();

  r = make_uninited_from_shape(2, U_DIMS(i, j));
  cudaMemcpy(r->buff->data, d_dat_r, d_r_sz, cudaMemcpyDeviceToHost);

  cudaFree(d_dat_r);
  cudaFree(d_dat_b);
  cudaFree(d_dat_a);

  if (a->buff != a_buff) {
    cudaMemcpy(a_buff, a->buff->data, d_a_sz, cudaMemcpyDeviceToHost);
    cudaFree(a_buff);
    a->buff = a_orig;
  }
}
