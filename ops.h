#pragma once

#include <assert.h>
#include <math.h>
#include <string.h>

#include "fmt.h"
#include "num_types.h"
#include "tensor.h"
#include "voodoo.h"

#pragma region constants
#define SQRT_2_DIV_PI 0.79788456080286535587989211986876f  // actual: 0.797884583473205566f
#define GELU_COEFF 0.044715f                               // actual: 0.0447149984538555145f
#define INV_SQRT_2 0.7071067811865475f                     // actual: 0.70710676908493042f
#pragma endregion

#pragma region macros
#define LOAD_FIELD(p, field) typeof(_Generic((p)->field, u64*: (u64*)(p)->field, default: (p)->field)) field = (p)->field

#define LOAD_TENSOR_META(p) \
  u64 numel = p->n_el;      \
  LOAD_FIELD(p, rank);      \
  LOAD_FIELD(p, dims)

#define SHIFT_PAD_FRONT(t, field, pad_cnt, cpy_sz, padding) \
  memmove(t->field + pad_cnt, t->field, cpy_sz);            \
  for (u64 i = 0; i < pad_cnt; ++i) t->field[i] = padding

#define PAD_TENSOR(t, rank_t, rank)                          \
  {                                                          \
    size_t pad_cnt = rank - rank_t;                          \
    size_t cpy_sz = sizeof(u64) * rank_t;                    \
                                                             \
    t->rank = rank;                                          \
                                                             \
    SHIFT_PAD_FRONT(t, dims, pad_cnt, cpy_sz, 1);            \
    SHIFT_PAD_FRONT(t, offsets, pad_cnt, cpy_sz, 0);         \
    /* the prepended strides don't matter in this contest */ \
    /* but still get set properly for compleatness */        \
    SHIFT_PAD_FRONT(t, strides, pad_cnt, cpy_sz, t->n_el);   \
  }

#define GEN_UNARY_OUT_OF_PLACE_OP(name) \
  tensor_t* name(const tensor_t* p) { return name##_(clone_tensor(p)); }

#define GEN_BINARY_OUT_OF_PLACE_OP(name) \
  tensor_t* name(const tensor_t* a, const tensor_t* b) { return name##_(clone_tensor(a), b); }

#define GEN_BINARY_SCALAR_OUT_OF_PLACE_OP(name) \
  tensor_t* name(const tensor_t* a, f32 b) { return name##_(clone_tensor(a), b); }

#define BASE_BINARY_BASE(op)              \
  LOAD_TENSOR_META(a);                    \
  u64 idxs[MAX_TENSOR_DIMS] = DIMS(0);    \
  for (u64 idx = 0; idx < numel; ++idx) { \
    IDX2IDXS(idx, idxs, rank, dims)       \
    op                                    \
  }

#define BASE_BINARY_TENSOR(name, op)                       \
  tensor_t* op_##name##_(tensor_t* a, const tensor_t* b) { \
    assert(is_same_shape(a, b));                           \
    BASE_BINARY_BASE(op)                                   \
    return a;                                              \
  }

#define BASE_BINARY_SCALAR(name, op)                 \
  tensor_t* op_##name##_(tensor_t* a, const f32 b) { \
    BASE_BINARY_BASE(op)                             \
    return a;                                        \
  }

#define BROADCASTABLE_BASE(name, op)                                      \
  tensor_t* op_##name##_(tensor_t* a, const tensor_t* b) {                \
    if (is_same_shape(a, b)) {                                            \
      LOAD_TENSOR_META(a);                                                \
                                                                          \
      u64 idxs[MAX_TENSOR_DIMS] = DIMS(0);                                \
      for (u64 idx = 0; idx < numel; ++idx) {                             \
        IDX2IDXS(idx, idxs, rank, dims)                                   \
                                                                          \
        f32* v_a_ptr = get_ptr(a, idxs);                                  \
        f32 v_b = get(b, idxs);                                           \
                                                                          \
        op                                                                \
      }                                                                   \
    } else {                                                              \
      assert(is_broadcastable_inplace(a, b));                             \
                                                                          \
      LOAD_TENSOR_META(a);                                                \
                                                                          \
      tensor_t* c_b = copy_tensor((tensor_t*)b);                          \
      u64 rank_b = b->rank;                                               \
                                                                          \
      if (rank_b != rank) PAD_TENSOR(c_b, rank_b, rank)                   \
                                                                          \
      u64* dims_cb = c_b->dims;                                           \
                                                                          \
      u64 idxs[MAX_TENSOR_DIMS] = DIMS(0);                                \
      u64 idxs_cb[MAX_TENSOR_DIMS] = DIMS(0);                             \
      for (u64 idx = 0; idx < numel; ++idx) {                             \
        IDX2IDXS(idx, idxs, rank, dims)                                   \
                                                                          \
        for (u64 d = 0; d < rank; ++d) idxs_cb[d] = idxs[d] % dims_cb[d]; \
                                                                          \
        f32* v_a_ptr = get_ptr(a, idxs);                                  \
        f32 v_b = get(c_b, idxs_cb);                                      \
                                                                          \
        op                                                                \
      }                                                                   \
                                                                          \
      destroy_tensor(c_b);                                                \
    }                                                                     \
                                                                          \
    return a;                                                             \
  }

#define BROADCASTED_BASE(name, op)                                                        \
  tensor_t* op_##name##_b(const tensor_t* a, const tensor_t* b) {                         \
    if (is_broadcastable_inplace(a, b)) return op_##name(a, b);                           \
                                                                                          \
    assert(is_broadcastable(a, b));                                                       \
                                                                                          \
    u64 rank_a = a->rank;                                                                 \
    u64 rank_b = b->rank;                                                                 \
    u64 rank = MAX(rank_a, rank_b);                                                       \
                                                                                          \
    tensor_t* c_a = copy_tensor((tensor_t*)a);                                            \
    if (rank_a < rank) PAD_TENSOR(c_a, rank_a, rank)                                      \
                                                                                          \
    tensor_t* c_b = copy_tensor((tensor_t*)b);                                            \
    if (rank_b < rank) PAD_TENSOR(c_b, rank_b, rank)                                      \
                                                                                          \
    u64 dims[MAX_TENSOR_DIMS] = DIMS(0);                                                  \
    for (u64 dim = 0; dim < rank; ++dim) dims[dim] = MAX(c_a->dims[dim], c_b->dims[dim]); \
                                                                                          \
    tensor_t* r = make_uninited_from_shape(rank, dims);                                   \
    u64 numel = r->n_el;                                                                  \
                                                                                          \
    u64* dims_ca = c_a->dims;                                                             \
    u64* dims_cb = c_b->dims;                                                             \
                                                                                          \
    u64 idxs[MAX_TENSOR_DIMS] = DIMS(0);                                                  \
    u64 idxs_ca[MAX_TENSOR_DIMS] = DIMS(0);                                               \
    u64 idxs_cb[MAX_TENSOR_DIMS] = DIMS(0);                                               \
    for (u64 idx = 0; idx < numel; ++idx) {                                               \
      IDX2IDXS(idx, idxs, rank, dims)                                                     \
                                                                                          \
      for (u64 dim = 0; dim < rank; ++dim) {                                              \
        u64 i = idxs[dim];                                                                \
        idxs_ca[dim] = i % dims_ca[dim];                                                  \
        idxs_cb[dim] = i % dims_cb[dim];                                                  \
      }                                                                                   \
                                                                                          \
      f32 v_a = get(c_a, idxs_ca);                                                        \
      f32 v_b = get(c_b, idxs_cb);                                                        \
                                                                                          \
      set(r, idxs, op);                                                                   \
    }                                                                                     \
                                                                                          \
    destroy_tensor(c_b);                                                                  \
    destroy_tensor(c_a);                                                                  \
                                                                                          \
    return r;                                                                             \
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

#define _(name, op)                         \
  tensor_t* op_##name##_(tensor_t* p) {     \
    LOAD_TENSOR_META(p);                    \
                                            \
    u64 idxs[MAX_TENSOR_DIMS] = DIMS(0);    \
    for (u64 idx = 0; idx < numel; ++idx) { \
      IDX2IDXS(idx, idxs, rank, dims)       \
                                            \
      f32* v_ptr = get_ptr(p, idxs);        \
      f32 v = *v_ptr;                       \
      *v_ptr = op;                          \
    }                                       \
                                            \
    return p;                               \
  }                                         \
                                            \
  GEN_UNARY_OUT_OF_PLACE_OP(op_##name)

UNARY_ELEMENTWISE_OPS(_)
#undef _
#pragma endregion

#pragma region BINARY_ELEMENTWISE_FUNC_OPS
#define BINARY_ELEMENTWISE_FUNC_OPS(_) \
  /* name | op */                      \
  _(pow, powf)

#define _(name, op)                                       \
  BROADCASTABLE_BASE(name, *v_a_ptr = op(*v_a_ptr, v_b);) \
                                                          \
  GEN_BINARY_OUT_OF_PLACE_OP(op_##name)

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

#define _(name, assignment)                          \
  BROADCASTABLE_BASE(name, *v_a_ptr assignment v_b;) \
                                                     \
  GEN_BINARY_OUT_OF_PLACE_OP(op_##name)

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

#define _(name, op) BROADCASTED_BASE(name, op)

BINARY_ELEMENTWISE_BROADCASTED_OPS(_)
#undef _
#pragma endregion

#pragma region BINARY_SCALAR_FUNC_OPS
#define BINARY_SCALAR_OPS(_) \
  /* name | op */            \
  _(pow_s, powf((*v_ptr), b))

#define _(name, op)                \
  BASE_BINARY_SCALAR(name, {       \
    f32* v_ptr = get_ptr(a, idxs); \
    *v_ptr = op;                   \
  })                               \
                                   \
  GEN_BINARY_SCALAR_OUT_OF_PLACE_OP(op_##name)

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

#define _(name, assignment)                                     \
  BASE_BINARY_SCALAR(name, { *get_ptr(a, idxs) assignment b; }) \
                                                                \
  GEN_BINARY_SCALAR_OUT_OF_PLACE_OP(op_##name)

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

#define _(name, op, acc_init)               \
  f32 op_##name(tensor_t* p) {              \
    LOAD_TENSOR_META(p);                    \
                                            \
    f32 acc = (acc_init);                   \
    u64 idxs[MAX_TENSOR_DIMS] = DIMS(0);    \
    for (u64 idx = 0; idx < numel; ++idx) { \
      IDX2IDXS(idx, idxs, rank, dims)       \
                                            \
      f32 v = get(p, idxs);                 \
      acc = op;                             \
    }                                       \
                                            \
    return acc;                             \
  }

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
  u64 _n_el = 1;
  u64 _dims[MAX_TENSOR_DIMS] = DIMS(0);
  u64 _offsets[MAX_TENSOR_DIMS] = DIMS(0);
  u64 _strides[MAX_TENSOR_DIMS] = DIMS(0);

  for (u64 dim = 0; dim < p->rank; ++dim) {
    u64 d = p->dims[dim];

    i64 from = froms[dim];
    assert(from < 0 ? (u64)(-from) <= d : (u64)(from) < d);
    u64 offset = (from + d) % d;

    i64 to = tos[dim];
    assert(to < 0 ? (u64)(-to) <= d : (u64)(to) < d);
    u64 end = ((u64)(to + d)) % d;

    i64 stride = (i64)strides[dim];
    assert(stride != 0);

    i64 span = end - offset;
    if (span < 0) {
      offset = end;
      stride = -stride;
    }

    i64 _d = span / stride;
    u64 d_s = 1 + ((u64)ABS(_d));
    _n_el *= d_s;
    _dims[dim] = d_s;

    u64 s_t = p->strides[dim];
    _offsets[dim] = p->offsets[dim] + (offset * s_t);
    _strides[dim] = stride * s_t;
  }

  p->n_el = _n_el;
  p->is_view = true;
  CPY_FIELD(p, dims);
  CPY_FIELD(p, offsets);
  CPY_FIELD(p, strides);

  return p;
}

tensor_t* op_slice(tensor_t* p, i64 froms[MAX_TENSOR_DIMS], i64 tos[MAX_TENSOR_DIMS], u64 strides[MAX_TENSOR_DIMS]) { return op_slice_(copy_tensor(p), froms, tos, strides); }

tensor_t* op_transpose_(tensor_t* p) {
  u64 r = p->rank;
  assert(r >= 2);

  SWAP(p->dims[r - 2], p->dims[r - 1]);
  SWAP(p->offsets[r - 2], p->offsets[r - 1]);
  SWAP(p->strides[r - 2], p->strides[r - 1]);

  return p;
}

tensor_t* op_transpose(tensor_t* p) { return op_transpose_(copy_tensor(p)); }

tensor_t* op_reshape_(tensor_t* p, u64 rank, u64 dims[MAX_TENSOR_DIMS]) {
  u64 _offsets[MAX_TENSOR_DIMS] = DIMS(0);
  u64 _strides[MAX_TENSOR_DIMS] = DIMS(0);

  if (p->is_view) {
    u64 dims_t[MAX_TENSOR_DIMS] = DIMS(0);
    u64 r_t = 0;
    for (u64 dim = 0; dim < p->rank; ++dim) {
      _offsets[r_t] += p->offsets[dim];
      if (p->dims[dim] > 1) dims_t[r_t++] = p->dims[dim];
    }

    if (r_t == 0) {
      r_t = 1;
      dims_t[0] = 1;
    }

    u64 dims_r[MAX_TENSOR_DIMS] = DIMS(0);
    u64 r_r = 0;
    for (u64 dim = 0; dim < rank; ++dim)
      if (dims[dim] > 1) dims_r[r_r++] = dims[dim];

    if (r_r == 0) {
      r_r = 1;
      dims_r[0] = 1;
    }

    assert(r_t == r_r);
    for (u64 dim = 0; dim < r_r; ++dim) assert(dims_t[dim] == dims_r[dim]);
  }

  {
    u64 acc = 1;
    for (u64 dim = 0; dim < rank; ++dim) {
      acc *= dims[dim];
      _strides[dim] = p->n_el / acc;
    }
    assert(acc == p->n_el);
  }

  p->rank = rank;
  u64* _dims = dims;
  CPY_FIELD(p, dims);
  CPY_FIELD(p, offsets);
  CPY_FIELD(p, strides);

  return p;
}

tensor_t* op_reshape(tensor_t* p, u64 rank, u64 dims[MAX_TENSOR_DIMS]) {
  tensor_t* r;
  u64 _offsets[MAX_TENSOR_DIMS] = DIMS(0);
  u64 _strides[MAX_TENSOR_DIMS] = DIMS(0);

  if (p->is_view) {
    u64 dims_t[MAX_TENSOR_DIMS] = DIMS(0);
    u64 r_t = 0;
    for (u64 dim = 0; dim < p->rank; ++dim) {
      _offsets[r_t] += dims_t[dim];
      if (p->dims[dim] > 1) dims_t[r_t++] = dims[dim];
    }

    if (r_t == 0) {
      r_t = 1;
      dims_t[0] = 1;
    }

    u64 dims_r[MAX_TENSOR_DIMS] = DIMS(0);
    u64 r_r = 0;
    for (u64 dim = 0; dim < rank; ++dim)
      if (p->dims[dim] > 1) dims_r[r_r++] = dims[dim];

    if (r_t != r_r) {
      r = make_contiguous(p);
      FILL_BUFF(_offsets, 0);
      goto reshape;
    }

    for (u64 dim = 0; dim < r_r; ++dim)
      if (dims_t[dim] != dims_r[dim]) {
        r = make_contiguous(p);
        FILL_BUFF(_offsets, 0);
        goto reshape;
      }
  }

  r = copy_tensor(p);

reshape:
  {
    u64 acc = 1;
    for (u64 dim = 0; dim < rank; ++dim) {
      acc *= dims[dim];
      _strides[dim] = p->n_el / acc;
    }
    assert(acc == p->n_el);
  }

  r->rank = rank;
  u64* _dims = dims;
  CPY_FIELD(r, dims);
  CPY_FIELD(r, offsets);
  CPY_FIELD(r, strides);

  return r;
}

tensor_t* op_permute_(tensor_t* p, u64 idxs[MAX_TENSOR_DIMS]) {
  u64 _dims[MAX_TENSOR_DIMS] = DIMS(0);
  u64 _offsets[MAX_TENSOR_DIMS] = DIMS(0);
  u64 _strides[MAX_TENSOR_DIMS] = DIMS(0);

  LOAD_FIELD(p, rank);
  LOAD_FIELD(p, dims);
  LOAD_FIELD(p, offsets);
  LOAD_FIELD(p, strides);

  for (u64 dim = 0; dim < rank; ++dim) {
    /* Check that all axes are unique */
    for (u64 i = dim + 1; i < rank; ++i) assert(idxs[dim] != idxs[i]);

    _dims[dim] = dims[idxs[dim]];
    _offsets[dim] = offsets[idxs[dim]];
    _strides[dim] = strides[idxs[dim]];
  }

  p->is_view = true;
  CPY_FIELD(p, dims);
  CPY_FIELD(p, offsets);
  CPY_FIELD(p, strides);

  return p;
}

tensor_t* op_permute(const tensor_t* p, u64 idxs[MAX_TENSOR_DIMS]) { return op_permute_(clone_tensor(p), idxs); }
#pragma endregion

#pragma region out of place ops
tensor_t* op_matmul(const tensor_t* a, const tensor_t* b) {
  const u64* dims_a = a->dims;
  const u64* dims_b = b->dims;

  u64 k = dims_a[1];

  assert(a->rank == 2 && b->rank == 2 && dims_b[0] == k);

  u64 i = dims_a[0];
  u64 j = dims_b[1];

  tensor_t* out = make_tensor_from_shape(2, U_DIMS(i, j));

  u64 a_idx[MAX_TENSOR_DIMS] = DIMS(0);
  u64 b_idx[MAX_TENSOR_DIMS] = DIMS(0);
  u64 out_idx[MAX_TENSOR_DIMS] = DIMS(0);

  for (u64 x = 0; x < j; ++x) {
    b_idx[1] = x;
    out_idx[1] = x;

    for (u64 y = 0; y < i; ++y) {
      a_idx[0] = y;
      out_idx[0] = y;

      f32 acc = 0.0;
      for (u64 n = 0; n < k; ++n) {
        a_idx[1] = n;
        b_idx[0] = n;

        acc += get(a, a_idx) * get(b, b_idx);
      }

      set(out, out_idx, acc);
    }
  }

  return out;
}
#pragma endregion

#pragma region UNDEF MACROS
#undef BROADCASTED_BASE
#undef BROADCASTABLE_BASE
#undef BASE_BINARY_SCALAR
#undef BASE_BINARY_TENSOR
#undef BASE_BINARY_BASE
#undef GEN_BINARY_SCALAR_OUT_OF_PLACE_OP
#undef GEN_BINARY_OUT_OF_PLACE_OP
#undef GEN_UNARY_OUT_OF_PLACE_OP
#undef PAD_TENSOR
#undef SHIFT_PAD_FRONT
#undef LOAD_TENSOR_META
#undef LOAD_FIELD
#pragma endregion
