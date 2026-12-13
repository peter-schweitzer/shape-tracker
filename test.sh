#!/usr/bin/env bash

if (($# > 2)) then echo "got too many arguments, expected 0-2, got $#"; exit 1; fi

main_file="main"
bin_file="shapetracker"

if (($# > 0)) then 
  main_file="${1%.c}"
  if (($# == 2)) then bin_file="$2"; fi
fi

echo "using '$main_file' as main file"
echo "using '$bin_file' as bin file"

GCC_ARGS=("--std=gnu23" "-Wall" "-Wextra" "-pedantic" "-Wno-variadic-macros" "-lm")
NVCC_ARGS=("-c")

cuda_files=(*.cu)
echo "found ${#cuda_files[@]} cuda file(s):"
for cuda_file in "${cuda_files[@]}"; do echo "  $cuda_file"; done

for cuda_file in "${cuda_files[@]}"; do
  name="${cuda_file%.cu}"

  echo "building $name"
  nvcc ${NVCC_ARGS[@]} $cuda_file -o out/$name.o;
done

gcc ${GCC_ARGS[@]} -c $main_file.c -o out/$main_file.o

build_files=(out/*.o)
echo "linking build files:" "${build_files[@]}"
nvcc ${build_files[@]} -o $bin_file
