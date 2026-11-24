#include <inttypes.h>
#include <math.h>
#include <stdio.h>

#include "num_types.h"
#include "term_fmt.h"
#include "voodoo.h"

static char point_char = '*';
static char* point_style_str = NULL;
static char* loss_label_style_str = NULL;
static char* epoch_label_style_str = NULL;

// NOTE: mallocs strings that are freed in `reset_plot_styles()`
void set_plot_styles(char graph_char, TERM_STYLE point_style, TERM_STYLE loss_label_style, TERM_STYLE epoch_label_style) {
  point_char = graph_char;
  point_style_str = gen_escape_sequence(point_style);
  loss_label_style_str = gen_escape_sequence(loss_label_style);
  epoch_label_style_str = gen_escape_sequence(epoch_label_style);
}

// NOTE: frees strings that were malloc'd in `set_plot_styles()`
void reset_plot_styles() {
  point_char = '*';
  if (point_style_str != NULL) {
    free(point_style_str);
    point_style_str = NULL;
  };
  if (loss_label_style_str != NULL) {
    free(loss_label_style_str);
    loss_label_style_str = NULL;
  };
  if (epoch_label_style_str != NULL) {
    free(epoch_label_style_str);
    epoch_label_style_str = NULL;
  };
}

// NOTE: assuming default terminal size of 80 x 24
void plot(const u64 EPOCHS, const f32* losses) {
  f32 max = -INFINITY;
  f32 min = INFINITY;

  for (u64 i = 0; i < EPOCHS; ++i) {
    max = losses[i] > max ? losses[i] : max;
    min = losses[i] < min ? losses[i] : max;
  }

  const u64 PLOT_WIDTH = 71;

  f32 loss_range = (max - min);
  f32 loss_step = loss_range / 18.0f;
  f32 loss_label_step = loss_range / 10.0f;

  printf(
      "\n\
 %sLOSS\033[0m  A\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       │\n\
%5.3f ─┤\n\
       └┬──────────────────────────────────┬──────────────────────────────────┬>\n\
        0                             %7" PRIu64 "                      %sEPOCH\033[0m %7" PRIu64 "\n",
      loss_label_style_str == NULL ? "" : loss_label_style_str, max, max - loss_label_step, max - loss_label_step * 2, max - loss_label_step * 3, max - loss_label_step * 4, max - loss_label_step * 5, max - loss_label_step * 6,
      max - loss_label_step * 7, max - loss_label_step * 8, min, EPOCHS / 2, epoch_label_style_str == NULL ? "" : epoch_label_style_str, EPOCHS);

  const f32 epoch_step = (float)EPOCHS / (float)(PLOT_WIDTH + 1);
  char* ps = point_style_str == NULL ? "" : point_style_str;

  printf("\033[s\033[0G\033[3A\033[8C");  // move to front of line, save pos and move to inside the graph area (3 up, 8 over)

  u64 last_y = 0;
  for (u64 x = 0; x < PLOT_WIDTH; ++x) {
    f32 loss = losses[(u64)roundf(x * epoch_step)];
    u64 y = (u64)roundf((loss - min) / loss_step);
    if (y > last_y)
      printf("\033[%" PRIu64 "A", y - last_y);
    else if (y < last_y)
      printf("\033[%" PRIu64 "B", last_y - y);
    last_y = y;

    printf("%s%c\x1b[0m", ps, point_char);
  }

  printf("\033[u");  // restore cursor pos
}
