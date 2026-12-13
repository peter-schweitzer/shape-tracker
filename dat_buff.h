#pragma once

#include <stdlib.h>
#include <string.h>

#include "gpu_utils.h"
#include "num_types.h"
#include "voodoo.h"

typedef enum data_buff_device_t { CPU = 0, GPU = 1 } data_buff_device_t;

typedef struct data_buff_t {
  f32* data;
  data_buff_device_t device;
  u64 n_el;
  u64 rc;
} data_buff_t;

// NOTE: data is not initialized and may contain garbage values
data_buff_t* make_dat_buff(u64 n_el) {
  data_buff_t* d = malloc(sizeof(data_buff_t) + (sizeof(f32) * n_el));
  d->data = (f32*)(((uintptr_t)d) + sizeof(data_buff_t));
  d->device = CPU;
  d->n_el = n_el;
  d->rc = 1;

  return d;
}

data_buff_t* inc_rc(data_buff_t* d) {
  d->rc++;
  return d;
}

void dec_rc(data_buff_t* d) {
  d->rc--;
  if (d->rc == 0) free(d);
}

data_buff_t* clone_data_buff(const data_buff_t* d) {
  u64 n_el = d->n_el;
  const size_t data_size = (sizeof(f32) * n_el);

  if (d->device == CPU) {
    data_buff_t* c = make_dat_buff(n_el);
    memcpy(c->data, d->data, data_size);
    return c;
  } else
    return clone_gpu_buff(d);
}
