#include <cuda_runtime.h>

#include <cassert>
#include <cstdlib>

#include "dat_buff.h"
#include "gpu_utils.h"

extern "C" __host__ data_buff_t* move_buff_to_gpu(const data_buff_t* buff) {
  assert(buff->device == CPU);

  data_buff_t* device_buff = (data_buff_t*)malloc(sizeof(data_buff_t));
  device_buff->device = GPU;
  device_buff->n_el = buff->n_el;
  device_buff->rc = 1;

  size_t data_sz = sizeof(float) * buff->n_el;
  cudaMalloc(&device_buff->data, data_sz);
  cudaMemcpy(device_buff->data, buff->data, data_sz, cudaMemcpyHostToDevice);

  return device_buff;
}

extern "C" __host__ data_buff_t* move_buff_to_cpu(const data_buff_t* buff) {
  assert(buff->device == GPU);

  data_buff_t* cpu_buff = make_dat_buff(buff->n_el);
  cudaMemcpy(cpu_buff->data, buff->data, sizeof(float) * buff->n_el, cudaMemcpyDeviceToHost);

  return cpu_buff;
}

extern "C" __host__ data_buff_t* clone_gpu_buff(const data_buff_t* d) {
  assert(d->device == GPU);

  data_buff_t* c = (data_buff_t*)malloc(sizeof(data_buff_t));

  c->device = GPU;
  c->n_el = d->n_el;
  c->rc = 1;

  size_t size = sizeof(float) * d->n_el;
  cudaMalloc((float**)c, size);
  cudaMemcpy(c->data, d->data, size, cudaMemcpyHostToDevice);
}
