#pragma once

#include "common.cuh"

void quantize_mmq_q8_1_swiglu_cuda(
        const float * gate, const float * up, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00,
        int64_t sg1, int64_t sg2, int64_t sg3,
        int64_t su1, int64_t su2, int64_t su3,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void ggml_cuda_mul_mat_q_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * ids, ggml_tensor * dst);

void ggml_cuda_mul_mat_q_moe_reduce_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * ids, const ggml_tensor * probs,
        const ggml_tensor * prior, ggml_tensor * dst);
