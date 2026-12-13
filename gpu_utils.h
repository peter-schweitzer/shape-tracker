#pragma once

#include "dat_buff.h"

extern "C" data_buff_t* move_buff_to_gpu(const data_buff_t* buff);
extern "C" data_buff_t* move_buff_to_cpu(const data_buff_t* buff);

extern "C" data_buff_t* clone_gpu_buff(const data_buff_t* d);