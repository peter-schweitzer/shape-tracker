#pragma once

#include <math.h>

#include "fmt.h"
#include "num_types.h"
#include "tensor.h"
#include "voodoo.h"

#pragma region MACROS
#define GEN_UNARY_OUT_OF_PLACE_OP(name) \
  {                                     \
  }

#define GEN_BINARY_OUT_OF_PLACE_OP(name) \
  {                                      \
  }

#define GEN_BINARY_SCALAR_OUT_OF_PLACE_OP(name) \
  {                                             \
  }
#pragma endregion

#pragma region UNARY_ELEMENTWISE_OPS
#define UNARY_ELEMENTWISE_OPS(_)                                                             \
  /* name | op */                                                                            \
  _(neg, (-v))                                                                               \
  /* trig function */                                                                        \
  _(sin, sinf(v))                                                                            \
  _(cos, cosf(v))                                                                            \
  _(tan, tanf(v))                                                                            \
  _(sinh, sinhf(v))                                                                          \
  _(cosh, coshf(v))                                                                          \
  _(tanh, tanhf(v))                                                                          \
  /* function */                                                                             \
  _(sqrt, sqrtf(v))                                                                          \
  _(log, logf(v))                                                                            \
  _(round, roundf(v))                                                                        \
  _(exp, expf(v))                                                                            \
  /* function macro */                                                                       \
  _(abs, ABS(v))                                                                             \
  /* macro */                                                                                \
  _(sqr, (v * v))                                                                            \
  _(tanh_dv, (1.0 - v * v))                                                                  \
  _(step, (v >= 0.0f ? 1.0f : 0.0f))                                                         \
  _(sigmoid, (1.0f / (1.0f + expf(-v))))                                                     \
  _(hard_sigmoid, (fminf(1.0f, fmaxf(0.0f, (v + 3.0f) / 6.0f))))                             \
  _(relu, (v > 0.0f ? v : 0.0f))                                                             \
  _(silu, (v / (1.0f + expf(-v))))                                                           \
  /* GELU(x) = 0.5x[1+erf(x/√2)] = 0.5x[1+erf((1/√2)·x)] */                                  \
  _(precise_gelu, (0.5f * v * (1.0f + erff(INV_SQRT_2 * v))))                                \
  /* GELU(x) ≃ 0.5x(1+tanh[√(2/π)(x+0.044715x^3)]) = 0.5x(1+tanh[√(2/π)·x(1+0.044715x²)]) */ \
  _(gelu, (0.5f * v * (1.0f + tanhf(SQRT_2_DIV_PI * v * (1 + GELU_COEFF * v * v)))))         \
  /* GELU(x) ≈ x·sigmoid(1.702x) */                                                          \
  _(fast_gelu, (v / (1.0f + expf(-1.702 * v))))

#define _(name, op)                      \
  tensor_t* op_##name##_(tensor_t* p) {} \
                                         \
  GEN_UNARY_OUT_OF_PLACE_OP(op_##name)
// TODO: wire impls

UNARY_ELEMENTWISE_OPS(_)
#undef _
#pragma endregion

#pragma region BINARY_ELEMENTWISE_FUNC_OPS
#define BINARY_ELEMENTWISE_FUNC_OPS(_) \
  /* name | op */                      \
  _(pow, powf)

#define _(name, op) \
  {                 \
  }                 \
                    \
  GEN_BINARY_OUT_OF_PLACE_OP(op_##name)
// TODO: wire impls

BINARY_ELEMENTWISE_FUNC_OPS(_)

#undef _
#pragma endregion

#pragma region BINARY_ELEMENTWISE_ASSIGNMENT_OPS
#define BINARY_ELEMENTWISE_ASSIGNMENT_OPS(_) \
  /* name | assignment */                    \
  _(add, +=)                                 \
  _(sub, -=)                                 \
  _(mul, *=)                                 \
  _(div, /=)

#define _(name, assignment) \
  {                         \
  }                         \
                            \
  GEN_BINARY_OUT_OF_PLACE_OP(op_##name)
// TODO: wire impls

BINARY_ELEMENTWISE_ASSIGNMENT_OPS(_)

#undef _
#pragma endregion

#pragma region BINARY_ELEMENTWISE_BROADCASTED_OPS
#define BINARY_ELEMENTWISE_BROADCASTED_OPS(_) \
  /* name | op */                             \
  _(add, (v_a + v_b))                         \
  _(sub, (v_a - v_b))                         \
  _(mul, (v_a * v_b))                         \
  _(div, (v_a / v_b))                         \
  _(pow, powf(v_a, v_b))

#define _(name, op) \
  {                 \
  }
// TODO: wire impls

BINARY_ELEMENTWISE_BROADCASTED_OPS(_)
#undef _
#pragma endregion

#pragma region BINARY_SCALAR_FUNC_OPS
#define BINARY_SCALAR_OPS(_) \
  /* name | op */            \
  _(pow_s, powf((*v_ptr), b))

#define _(name, op) \
  {                 \
  }                 \
                    \
  GEN_BINARY_SCALAR_OUT_OF_PLACE_OP(op_##name)
// TODO: wire impls

BINARY_SCALAR_OPS(_)
#undef _
#pragma endregion

#pragma region BINARY_SCALAR_ASSIGNMENT_OPS
#define BINARY_SCALAR_ASSIGNMENT_OPS(_) \
  /* name | assignment */               \
  _(add_s, +=)                          \
  _(sub_s, -=)                          \
  _(mul_s, *=)                          \
  _(div_s, /=)

#define _(name, assignment) \
  {                         \
  }                         \
                            \
  GEN_BINARY_SCALAR_OUT_OF_PLACE_OP(op_##name)
// TODO: wire impls

BINARY_SCALAR_ASSIGNMENT_OPS(_)

#undef _
#pragma endregion

#pragma region REDUCE_OPS
#define REDUCE_OPS(_)                 \
  /* name | op | initial acc value */ \
  _(sum, (acc + v), 0.0)              \
  _(prod, (acc * v), 1.0)             \
  _(min, MIN(acc, v), INFINITY)       \
  _(max, MAX(acc, v), -INFINITY)

#define _(name, op, acc_init) \
  {                           \
  }
// TODO: wire impls

REDUCE_OPS(_)
#undef _

f32 op_mean(tensor_t* p) { return op_sum(p) / p->n_el; }
#pragma endregion

#pragma region custom inplace with gen out of place
tensor_t* op_softmax_(tensor_t* p) {
  op_exp_(p);
  return op_div_s_(p, op_sum(p));
}

GEN_UNARY_OUT_OF_PLACE_OP(op_softmax)
#pragma endregion

#pragma region slice, transpose, reshape and permute
tensor_t* op_slice_(tensor_t* p, i64 froms[MAX_TENSOR_DIMS], i64 tos[MAX_TENSOR_DIMS], u64 strides[MAX_TENSOR_DIMS]) {
  // TODO: wire impls
}

tensor_t* op_slice(tensor_t* p, i64 froms[MAX_TENSOR_DIMS], i64 tos[MAX_TENSOR_DIMS], u64 strides[MAX_TENSOR_DIMS]) { return op_slice_(copy_tensor(p), froms, tos, strides); }

tensor_t* op_transpose_(tensor_t* p) {
  // TODO: wire impls
}

tensor_t* op_transpose(tensor_t* p) { return op_transpose_(copy_tensor(p)); }

tensor_t* op_reshape_(tensor_t* p, u64 rank, u64 dims[MAX_TENSOR_DIMS]) {
  // TODO: wire impls
}

tensor_t* op_reshape(tensor_t* p, u64 rank, u64 dims[MAX_TENSOR_DIMS]) {
  // TODO: wire impls
}

tensor_t* op_permute_(tensor_t* p, u64 idxs[MAX_TENSOR_DIMS]) {
  // TODO: wire impls
}

tensor_t* op_permute(const tensor_t* p, u64 idxs[MAX_TENSOR_DIMS]) { return op_permute_(clone_tensor(p), idxs); }
#pragma endregion

#pragma region matmul
tensor_t* op_matmul(const tensor_t* a, const tensor_t* b) {
  // TODO: wire impls
}
#pragma endregion

#pragma region UNDEF MACROS
#undef GEN_BINARY_SCALAR_OUT_OF_PLACE_OP
#undef GEN_BINARY_OUT_OF_PLACE_OP
#undef GEN_UNARY_OUT_OF_PLACE_OP
#pragma endregion
