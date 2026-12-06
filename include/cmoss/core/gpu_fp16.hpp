#pragma once

#ifdef CMOSS_USE_ROCM
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif
