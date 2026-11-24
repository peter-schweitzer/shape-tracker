#include <stdio.h>

#include "loss.h"
#include "num_types.h"
#include "ops.h"
#include "tensor.h"
#include "voodoo.h"

#define FMT_PRINT_N_EL
#define FMT_F_LEN 7
#define FMT_F_PREC 5

#include "fmt.h"

#define PLOT

#ifdef PLOT
#include "plot.h"
#endif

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

void xor_forward(tensor_t** hidden, tensor_t** y_hat, tensor_t* x, tensor_t* w1, tensor_t* b1, tensor_t* w2, tensor_t* b2) {
  (*hidden) = op_tanh_(linear(x, w1, b1));
  (*y_hat) = op_tanh_(linear((*hidden), w2, b2));
}

void xor_backward(tensor_t* hidden, tensor_t* y_hat, tensor_t* x, tensor_t* y, tensor_t* w1, tensor_t* b1, tensor_t* w2, tensor_t* b2, f32 LR) {
  tensor_t* error_output;
  {
    tensor_t* y_hat_dv = op_tanh_dv(y_hat);
    error_output = op_mul_(op_sub(y_hat, y), y_hat_dv);

    destroy_tensor(y_hat_dv);
    destroy_tensor(y_hat);
  }

  tensor_t* error_hidden;
  {
    tensor_t* w2_T = op_transpose(w2);
    tensor_t* hidden_dv = op_tanh_dv(hidden);

    error_hidden = op_mul_(op_matmul(error_output, w2_T), hidden_dv);

    destroy_tensor(hidden_dv);
    destroy_tensor(w2_T);
  }

#pragma region gradient updates
  tensor_t* dw2 = op_matmul(op_transpose_(hidden), error_output);
  destroy_tensor(hidden);

  tensor_t* db2 = make_tensor_from_shape(2, U_DIMS(1, 1));
  set(db2, U_DIMS(0, 0), op_sum(error_output));
  destroy_tensor(error_output);

  tensor_t* dw1;
  {
    tensor_t* x_T = op_transpose(x);
    dw1 = op_matmul(x_T, error_hidden);
    destroy_tensor(x_T);
  }

  tensor_t* db1 = make_tensor_from_shape(2, U_DIMS(1, 2));
  {
    tensor_t* error_hidden_0 = op_slice(error_hidden, I_DIMS(0, 0), I_DIMS(-1, 0), U_DIMS(1, 1));
    tensor_t* error_hidden_1 = op_slice(error_hidden, I_DIMS(0, 1), I_DIMS(-1, 1), U_DIMS(1, 1));

    set(db1, U_DIMS(0, 0), op_sum(error_hidden_0));
    set(db1, U_DIMS(0, 1), op_sum(error_hidden_1));

    destroy_tensor(error_hidden_1);
    destroy_tensor(error_hidden_0);
    destroy_tensor(error_hidden);
  }
#pragma endregion

  op_sub_(w2, op_mul_s_(dw2, LR));
  op_sub_(b2, op_mul_s_(db2, LR));
  op_sub_(w1, op_mul_s_(dw1, LR));
  op_sub_(b1, op_mul_s_(db1, LR));

  destroy_tensor(db1);
  destroy_tensor(dw1);
  destroy_tensor(db2);
  destroy_tensor(dw2);
}

int main(void) {
#pragma region constants
  const u64 EPOCHS = 1'000;
  const u64 PRINTS = 4;
  const u64 PRINT_EACH = EPOCHS / PRINTS;
  const f32 LR = 0.1;
#pragma endregion

#pragma region init weights and biases
  init_rand();
  // set_rand_seed(3426451894); // this is a good seed I found

  tensor_t* w1 = make_rand_from_shape(2, U_DIMS(2, 2));

  tensor_t* b1 = make_tensor_from_shape(2, U_DIMS(1, 2));
  fill(b1, 0.0);

  tensor_t* w2 = make_rand_from_shape(2, U_DIMS(2, 1));
  tensor_t* b2 = make_tensor_from_shape(2, U_DIMS(1, 1));
  fill(b2, 0.0);
#pragma endregion

#pragma region input x
  tensor_t* x = make_tensor_from_shape(2, U_DIMS(4, 2));
  fill(x, 0.0);
  set(x, U_DIMS(1, 1), 1.0);
  set(x, U_DIMS(2, 0), 1.0);
  set(x, U_DIMS(3, 0), 1.0);
  set(x, U_DIMS(3, 1), 1.0);
#pragma endregion

#pragma region expected output y
  tensor_t* y = make_tensor_from_shape(2, U_DIMS(4, 1));
  fill(y, 0.0);
  set(y, U_DIMS(1, 0), 1.0);
  set(y, U_DIMS(2, 0), 1.0);
#pragma endregion

#ifdef PLOT
  f32* losses = malloc(sizeof(f32) * EPOCHS);
#endif

  for (u64 i = 0; i < EPOCHS - 1; ++i) {
    tensor_t* hidden;
    tensor_t* y_hat;
    xor_forward(&hidden, &y_hat, x, w1, b1, w2, b2);

    f32 loss = calc_MSE_loss(y_hat, y);
#ifdef PLOT
    losses[i] = loss;
#endif

    if (i % PRINT_EACH == 0) {
      print_mat(y_hat);
      printf("loss: %6.3f\n\n", loss);
    }

    xor_backward(hidden, y_hat, x, y, w1, b1, w2, b2, LR);
  }

#pragma region final result
  tensor_t* hidden;
  tensor_t* y_hat;
  xor_forward(&hidden, &y_hat, x, w1, b1, w2, b2);

  f32 loss = calc_MSE_loss(y_hat, y);
#ifdef PLOT
  losses[EPOCHS - 1] = loss;
#endif

  print_mat_with_name(x, "input");
  print_mat_with_name(y, "expected");
  print_mat_with_name(y_hat, "output");
  printf("loss: %15.13f\n", loss);

  destroy_tensor(y_hat);
  destroy_tensor(hidden);
#pragma endregion

#ifdef PLOT
  set_plot_styles('*', (TERM_STYLE){.fg_col = BLUE, .bold = ON, .fg_int = true}, (TERM_STYLE){.fg_col = RED, .bold = ON, .fg_int = true}, (TERM_STYLE){.fg_col = YELLOW, .bold = ON, .fg_int = true});
  plot(EPOCHS, losses);
#endif

#pragma region cleanup
#ifdef PLOT
  free(losses);
  reset_plot_styles();
#endif

  destroy_tensor(y);
  destroy_tensor(x);
  destroy_tensor(b2);
  destroy_tensor(w2);
  destroy_tensor(b1);
  destroy_tensor(w1);
#pragma endregion

  return 0;
}
