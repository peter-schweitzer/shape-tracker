#!/usr/bin/env bash

set -x

gcc --std=gnu23 -Wall -Wextra -pedantic -Wno-variadic-macros -lm main.c -o shapetracker

./shapetracker
