#pragma once

#include <assert.h>

#include "num_types.h"
#include "ops.h"
#include "tensor.h"
#include "voodoo.h"

tensor_t* linear(tensor_t* x, tensor_t* weight, tensor_t* bias) {
  tensor_t* r = op_matmul(x, weight);

  u64* dims_r = r->dims;
  assert(dims_r[1] == bias->dims[1]);

  for (u64 i = 0; i < dims_r[0]; ++i) {
    tensor_t* s_r = op_slice(r, I_DIMS(i, 0), I_DIMS(i, -1), U_DIMS(1, 1));
    op_add_(s_r, bias);
    destroy_tensor(s_r);
  }

  return r;
}
