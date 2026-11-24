#pragma once

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum BASE_COLOR { NONE, BLACK, RED, GREEN, YELLOW, BLUE, PURPLE, CYAN, WHITE } BASE_COLOR;

typedef enum TRISTATE { UNSET, OFF, ON } TRISTATE;

typedef struct TERM_STYLE {
  BASE_COLOR fg_col;
  BASE_COLOR bg_col;

  TRISTATE bold;
  TRISTATE dim;
  TRISTATE italic;
  TRISTATE underline;
  TRISTATE strikethrough;

  bool fg_int;
  bool bg_int;
} TERM_STYLE;

// NOTE: returns NULL when no styling is done
char* gen_escape_sequence(TERM_STYLE style) {
  size_t str_parts_cnt = 0;
  char* str_parts[7] = {0};

  char fg_col[3] = {0};
  if (style.fg_col) {
    fg_col[0] = style.fg_int ? '9' : '3';
    fg_col[1] = (char)(47 + style.fg_col);
    str_parts[str_parts_cnt++] = fg_col;
  }

  char bg_col[4] = {0};
  if (style.bg_col) {
    if (style.bg_int) {
      bg_col[0] = '1';
      bg_col[1] = '0';
      bg_col[2] = (char)(47 + style.bg_col);
    } else {
      bg_col[0] = '4';
      bg_col[1] = (char)(47 + style.bg_col);
    }
    str_parts[str_parts_cnt++] = bg_col;
  }

  if (style.bold == OFF || style.dim == OFF) str_parts[str_parts_cnt++] = "22";
  if (style.bold == ON) str_parts[str_parts_cnt++] = "1";
  if (style.dim == ON) str_parts[str_parts_cnt++] = "2";

  if (style.italic) str_parts[str_parts_cnt++] = ((style.italic == ON) ? "3" : "23");
  if (style.underline) str_parts[str_parts_cnt++] = ((style.underline == ON) ? "4" : "24");
  if (style.strikethrough) str_parts[str_parts_cnt++] = ((style.strikethrough == ON) ? "9" : "29");

  if (str_parts_cnt == 0) return NULL;

  // account for CSI (2), seperating semicolons (str_parts_cnt-1), sequence end 'm' (1) and NUL (1)
  size_t len = 2 + (str_parts_cnt - 1) + 1 + 1;
  for (size_t i = 0; i < str_parts_cnt; ++i) len += strlen(str_parts[i]);

  char* str;
  {
    size_t str_sz = len * sizeof(char);
    str = malloc(str_sz);
    memset(str, 0, str_sz);
  }

  size_t cur_str_idx = 0;
  str[cur_str_idx++] = '\x1b';
  str[cur_str_idx++] = '[';

  char* part;
  size_t c;
  char ch;

#define CPY_STR(i)     \
  part = str_parts[i]; \
  ch = part[0];        \
  for (c = 1; ch; ch = part[c++]) str[cur_str_idx++] = ch

  CPY_STR(0);

  for (size_t i = 1; i < str_parts_cnt; ++i) {
    str[cur_str_idx++] = ';';

    CPY_STR(i);
  }

#undef CPY_STR

  str[cur_str_idx++] = 'm';
  str[cur_str_idx] = 0;

  return str;
}
