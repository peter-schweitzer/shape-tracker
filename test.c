#include <stdio.h>
#include <stdlib.h>

#include "device_init.h"
#include "gpu_impl.h"
#include "num_types.h"

int main(void) {
  int n = 1024;
  f32* a = malloc((size_t)n * sizeof(f32));
  f32* b = malloc((size_t)n * sizeof(f32));
  f32* c = malloc((size_t)n * sizeof(f32));

  for (int i = 0; i < n; i++) {
    a[i] = (f32)i;
    b[i] = (f32)(i * 2);
  }

  init_cuda_device(0);
  launch_vector_add(a, b, c, n);

  for (int i = 0; i < n; ++i) {
    if (i % 64 == 0) printf("c[% 4d] = %.1f\n", i, c[i]);
  }

  free(c);
  free(b);
  free(a);

  return 0;
}
