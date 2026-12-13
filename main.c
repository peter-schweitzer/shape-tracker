#include "fmt.h"
#include "ops.h"
#include "tensor.h"
#include "voodoo.h"

#undef PART_1
#undef PART_2
#undef PART_3
#undef PART_4
#undef PART_5
#define PART_6

int main(void) {
#ifdef PART_1
  {
    tensor_t* t = make_tensor_from_shape(1, U_DIMS(16));
    print(t);

    op_reshape_(t, 2, U_DIMS(4, 4));
    print_mat(t);

    op_reshape_(t, 3, U_DIMS(2, 4, 2));
    print(t);

    destroy_tensor(t);
  }
#endif

#ifdef PART_2
  {
    MAKE_TENSOR_FROM_DIMS(a, 3, 4);
    print_mat(a);

    MAKE_TENSOR_FROM_DIMS(b, 4, 2);
    print_mat(b);

    tensor_t* c = op_matmul(a, b);
    print_mat(c);

    destroy_tensor(c);
    destroy_tensor(b);
    destroy_tensor(a);
  }
#endif

#ifdef PART_3
  {
    MAKE_TENSOR_FROM_DIMS(b, 32, 32);
    tensor_t* b_s = op_slice(b, I_DIMS(0), I_DIMS(-1, -1), U_DIMS(2, 2));
    print_mat(b_s);

    destroy_tensor(b_s);
    destroy_tensor(b);
  }
#endif

#ifdef PART_4
  {
    MAKE_TENSOR_FROM_DIMS(t, 5, 5);
    print_mat(t);

    tensor_t* s = op_slice(t, I_DIMS(1, 1), I_DIMS(-2, -2), U_DIMS(2, 1));
    destroy_tensor(t);

    print(s);
    print_mat(s);

    tensor_t* c = make_contiguous(s);
    destroy_tensor(s);

    print(c);

    tensor_t* c_T = op_transpose(c);
    destroy_tensor(c);

    print_mat(c_T);
    destroy_tensor(c_T);
  }
#endif

#ifdef PART_5
  {
    init_rand();
    tensor_t* a_1 = make_rand_from_shape(2, U_DIMS(2, 4));
    tensor_t* b_1 = make_rand_from_shape(2, U_DIMS(2, 2));

    print_mat_with_name(a_1, "a([2, 4])");
    print_mat_with_name(b_1, "b([2, 2])");

    op_add_(a_1, b_1);

    print_mat_with_name(a_1, "a([2, 4]) + b([2, 2])");

    destroy_tensor(b_1);
    destroy_tensor(a_1);

    tensor_t* a_2 = make_rand_from_shape(2, U_DIMS(2, 4));
    tensor_t* b_2 = make_rand_from_shape(2, U_DIMS(2));

    print_mat_with_name(a_2, "a([2, 4])");
    print_with_name(b_2, "b([2])");

    op_add_(a_2, b_2);

    print_mat_with_name(a_2, "a([2, 4]) + b([2])");

    destroy_tensor(b_2);
    destroy_tensor(a_2);
  }
#endif

#ifdef PART_6
  {
    tensor_t* a = make_tensor_from_shape(2, U_DIMS(2, 3));
    tensor_t* b = make_tensor_from_shape(3, U_DIMS(4, 1, 6));

    print_with_name(a, "a([2, 3])");
    print_with_name(b, "b([4, 1, 6])");

    tensor_t* c = op_add_b(a, b);

    print_with_name(c, "a([2, 3]) + b([4, 1, 6])");
  }
#endif

  return 0;
}
