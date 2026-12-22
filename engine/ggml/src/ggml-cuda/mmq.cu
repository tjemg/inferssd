#include "common.cuh"
#include "mmq.cuh"
#include "mmq-swiglu.cuh"
#include "mmq-q8-fast.cuh"
#include "mmq-q4k-fast.cuh"
#include "mmq-nvfp4-fast.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

static int mmq_ds_layout_for_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return (int) MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q3_K:
            return (int) MMQ_Q8_1_DS_LAYOUT_D2S6;
        default:
            return (int) MMQ_Q8_1_DS_LAYOUT_D4;
    }
}


static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

size_t ggml_cuda_mul_mat_q_fixup_pool_size() {
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    // the stream-k fixup of mul_mat_q_case keeps at most one tile per SM
    return ggml_cuda_pool_alloc_size(size_t(nsm) * get_mmq_x_max_host(cc) * get_mmq_y_host(cc) * sizeof(float));
}

size_t ggml_cuda_mul_mat_q_pool_size(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids) {
    const int     cc          = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);

    size_t  size = 0;
    int64_t rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (ids) {
        rows = src1->ne[2] * ids->ne[0];
        size += 2 * ggml_cuda_pool_alloc_size(rows * sizeof(int32_t)) +
                ggml_cuda_pool_alloc_size((src0->ne[2] + 1) * sizeof(int32_t));
    }
    size += ggml_cuda_pool_alloc_size(rows * ne10_padded * sizeof(block_q8_1) / QK8_1 +
                                      get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq));
    return size + ggml_cuda_mul_mat_q_fixup_pool_size();
}

static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * src1_up, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool use_stream_k = (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA)
                            || GGML_CUDA_CC_IS_CDNA(cc);

    if (!ids && src0->type == GGML_TYPE_NVFP4 &&
        ggml_cuda_try_mul_mat_nvfp4_single(ctx, src0, src1, src1_up, nullptr, dst)) {
        return;
    }

    // TODO: tighter pool buffer size vs q8 path
    const bool use_native_mxfp4 = blackwell_mma_available(cc) && src0->type == GGML_TYPE_MXFP4;

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1 +
            get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12_in = src1->nb[2] / ts_src1;
        const int64_t s13_in = src1->nb[3] / ts_src1;
        const int ds_layout = mmq_ds_layout_for_type(src0->type);

        ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
        char * src1_q8_1_ptr = nullptr;
        bool q8_hit = false;

        if (!src1_up && ctx.curr_stream_no == 0 && ctx.mmq_reuse.q8[0].buf != nullptr && nbytes_src1_q8_1 <= ctx.mmq_reuse.q8[0].cap) {
            int hit_idx = -1;
            for (int si = 0; si < ggml_backend_cuda_context::mmq_reuse_cache_t::kNumDenseQ8; ++si) {
                const auto & sl = ctx.mmq_reuse.q8[si];
                if (sl.valid && sl.ids_ptr == nullptr &&
                    sl.src1_ptr == src1_d && sl.ne10 == ne10 && sl.ne11 == ne11 &&
                    sl.ne12 == ne12 && sl.ne13 == ne13 &&
                    sl.s11 == s11 && sl.s12 == s12_in && sl.s13 == s13_in &&
                    sl.ds_layout == ds_layout && sl.is_mxfp4 == use_native_mxfp4 && !sl.is_nvfp4_fast) {
                    hit_idx = si;
                    break;
                }
            }
            if (hit_idx >= 0) {
                q8_hit = true;
                src1_q8_1_ptr = ctx.mmq_reuse.q8[hit_idx].buf;
                ctx.mmq_reuse.dense_q8_rr = hit_idx ^ 1;
            } else {
                int dst_idx = !ctx.mmq_reuse.q8[0].valid ? 0 : (!ctx.mmq_reuse.q8[1].valid ? 1 : ctx.mmq_reuse.dense_q8_rr);
                auto & slot = ctx.mmq_reuse.q8[dst_idx];
                slot.valid         = true;
                slot.src1_ptr      = src1_d;
                slot.src1_bytes    = ggml_nbytes(src1);
                slot.ids_ptr       = nullptr;
                slot.ids_bytes     = 0;
                slot.ne10 = ne10; slot.ne11 = ne11; slot.ne12 = ne12; slot.ne13 = ne13;
                slot.s11  = s11;  slot.s12  = s12_in; slot.s13 = s13_in;
                slot.n_expert_used = 0; slot.ne02 = 0;
                slot.ds_layout     = ds_layout;
                slot.is_mxfp4      = use_native_mxfp4;
                slot.is_nvfp4_fast = false;
                src1_q8_1_ptr      = slot.buf;
                ctx.mmq_reuse.dense_q8_rr = dst_idx ^ 1;
            }
        } else {
            src1_q8_1_local.alloc(nbytes_src1_q8_1);
            src1_q8_1_ptr = src1_q8_1_local.ptr;
        }

        if (!q8_hit) {
            if (src1_up) {
                const float * up_d = (const float *) src1_up->data;
                const int64_t su1 = src1_up->nb[1] / ts_src1;
                const int64_t su2 = src1_up->nb[2] / ts_src1;
                const int64_t su3 = src1_up->nb[3] / ts_src1;
                quantize_mmq_q8_1_swiglu_cuda(src1_d, up_d, nullptr, src1_q8_1_ptr, src0->type, ne10,
                                              s11, s12_in, s13_in, su1, su2, su3,
                                              ne10_padded, ne11, ne12, ne13, stream);
            } else if (use_native_mxfp4) {
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_mxfp4_cuda(src1_d, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12_in, s13_in, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12_in, s13_in, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_mxfp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) /
                                    (8 * QK_MXFP4 * sizeof(int))  // block_fp4_mmq holds 256 values (8 blocks of 32)
                                :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        if (!use_native_mxfp4 &&
            ggml_cuda_q8_fast::try_launch_q8_0_fast(
                ctx, src0, src0_d, src1_q8_1_ptr, dst_d,
                ne00, ne01, ne11, ne02, ne12, ne03, ne13, s1, stream)) {
            return;
        }

        if (!use_native_mxfp4 &&
            ggml_cuda_q4_k_fast::try_launch_q4_k_fast(
                ctx, src0, src0_d, src1_q8_1_ptr, dst_d,
                ne00, ne01, ne11, ne02, ne12, ne03, ne13, s1, stream)) {
            return;
        }

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_ptr, nullptr, nullptr, nullptr, dst_d,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            use_stream_k, ne1};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
    const int si1  = ids->nb[1] / ggml_element_size(ids);
    const int sis1 = nb12 / nb11;
    const size_t ids_need = (size_t) (2 * ne_get_rows + ne02 + 1);

    ggml_cuda_pool_alloc<int32_t> ids_src1_local(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst_local(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> expert_bounds_local(ctx.pool());
    int32_t * ids_src1_ptr      = nullptr;
    int32_t * ids_dst_ptr       = nullptr;
    int32_t * expert_bounds_ptr = nullptr;
    bool ids_hit = false;

    auto & rc = ctx.mmq_reuse;
    if (ctx.curr_stream_no == 0 && rc.ids_buf != nullptr && ids_need <= rc.ids_cap) {
        ids_src1_ptr      = rc.ids_buf;
        ids_dst_ptr       = rc.ids_buf + ne_get_rows;
        expert_bounds_ptr = rc.ids_buf + 2 * ne_get_rows;
        if (rc.ids_valid && rc.ids_ptr == ids->data && rc.ids_ne02 == ne02 &&
            rc.ids_ne12 == ne12 && rc.ids_n_expert_used == n_expert_used && rc.ids_si1 == si1 &&
            ((rc.ids_ne11 == ne11 && rc.ids_sis1 == sis1) ||
             (ne11 == n_expert_used && sis1 == n_expert_used))) {
            ids_hit = true;
            if (ne11 == n_expert_used && sis1 == n_expert_used) {
                ids_src1_ptr = ids_dst_ptr;
            }
        } else {
            rc.ids_valid         = true;
            rc.active_valid      = false;
            rc.ids_ptr           = ids->data;
            rc.ids_bytes         = ggml_nbytes(ids);
            rc.ids_ne02          = ne02;
            rc.ids_ne12          = ne12;
            rc.ids_n_expert_used = n_expert_used;
            rc.ids_ne11          = ne11;
            rc.ids_si1           = si1;
            rc.ids_sis1          = sis1;
        }
    } else {
        ids_src1_local.alloc(ne_get_rows);
        ids_dst_local.alloc(ne_get_rows);
        expert_bounds_local.alloc(ne02 + 1);
        ids_src1_ptr      = ids_src1_local.get();
        ids_dst_ptr       = ids_dst_local.get();
        expert_bounds_ptr = expert_bounds_local.get();
    }

    if (!ids_hit) {
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1_ptr, ids_dst_ptr, expert_bounds_ptr,
            ne02, ne12, n_expert_used, ne11, si1, sis1, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * sizeof(block_q8_1)/QK8_1 +
        get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12_in = src1->nb[2] / ts_src1;
    const int64_t s13_in = src1->nb[3] / ts_src1;
    const int ds_layout = mmq_ds_layout_for_type(src0->type);

    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
    char * src1_q8_1_ptr = nullptr;
    bool q8_hit = false;

    auto & slot = rc.q8[ggml_backend_cuda_context::mmq_reuse_cache_t::kMoeQ8Idx];
    if (!src1_up && ctx.curr_stream_no == 0 && slot.buf != nullptr && nbytes_src1_q8_1 <= slot.cap) {
        if (slot.valid && slot.src1_ptr == src1_d && slot.ids_ptr == ids->data &&
            slot.ne10 == ne10 && slot.ne11 == ne11 && slot.ne12 == ne12 && slot.ne13 == ne13 &&
            slot.s11 == s11 && slot.s12 == s12_in && slot.s13 == s13_in &&
            slot.n_expert_used == n_expert_used && slot.ne02 == ne02 &&
            slot.ds_layout == ds_layout && slot.is_mxfp4 == use_native_mxfp4) {
            q8_hit = true;
        } else {
            slot.valid         = true;
            slot.src1_ptr      = src1_d;
            slot.src1_bytes    = ggml_nbytes(src1);
            slot.ids_ptr       = ids->data;
            slot.ids_bytes     = ggml_nbytes(ids);
            slot.ne10 = ne10; slot.ne11 = ne11; slot.ne12 = ne12; slot.ne13 = ne13;
            slot.s11  = s11;  slot.s12  = s12_in; slot.s13 = s13_in;
            slot.n_expert_used = n_expert_used; slot.ne02 = ne02;
            slot.ds_layout     = ds_layout;
            slot.is_mxfp4      = use_native_mxfp4;
        }
        src1_q8_1_ptr = slot.buf;
    } else {
        src1_q8_1_local.alloc(nbytes_src1_q8_1);
        src1_q8_1_ptr = src1_q8_1_local.get();
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    if (!q8_hit) {
        if (src1_up) {
            const float * up_d = (const float *) src1_up->data;
            const int64_t su1 = src1_up->nb[1] / ts_src1;
            const int64_t su2 = src1_up->nb[2] / ts_src1;
            const int64_t su3 = src1_up->nb[3] / ts_src1;
            quantize_mmq_q8_1_swiglu_cuda(src1_d, up_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10,
                                          s11, s12_in, s13_in, su1, su2, su3,
                                          ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        } else if (use_native_mxfp4) {
            quantize_mmq_mxfp4_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10, s11, s12_in, s13_in,
                                    ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1_ptr, src1_q8_1_ptr, src0->type, ne10, s11, s12_in, s13_in,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t s12 = use_native_mxfp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (8 * QK_MXFP4 * sizeof(int)) :
                                           ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_ptr, ids_dst_ptr, expert_bounds_ptr, nullptr, dst_d,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        use_stream_k, ne12};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, nullptr, ids, dst);
}

bool ggml_cuda_try_mul_mat_q4_k_multi(
        ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n_proj) {
    if (n_proj < 2 || n_proj > 4 || !ggml_cuda_q4_k_fast::q4_k_fast_hw_ok()) {
        return false;
    }
    const ggml_tensor * src0 = dsts[0]->src[0];
    const ggml_tensor * src1 = dsts[0]->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dsts[0]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (ne00 != ne10 || ne00 < 256 || (ne00 % 256) != 0 || ne11 < 5 || ne12 != 1 || ne13 != 1) {
        return false;
    }
    const size_t ts_src1 = ggml_type_size(src1->type);
    if (src1->nb[0] != ts_src1) {
        return false;
    }
    for (int p = 0; p < n_proj; ++p) {
        const ggml_tensor * w = dsts[p]->src[0];
        if (!w || dsts[p]->src[1] != src1 || dsts[p]->type != GGML_TYPE_F32 ||
            w->type != GGML_TYPE_Q4_K || w->ne[0] != ne00 || w->ne[1] < 64 ||
            w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != sizeof(block_q4_K) || dsts[p]->nb[0] != sizeof(float) ||
            (w->nb[1] & 15) != 0 || (((uintptr_t) w->data) & 15u) != 0u) {
            return false;
        }
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t nbytes_src1_q8_1 = (size_t) (ne13 * ne12 * ne11 * ne10_padded) * sizeof(block_q8_1) / QK8_1 +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    const int64_t s11    = src1->nb[1] / ts_src1;
    const int64_t s12_in = src1->nb[2] / ts_src1;
    const int64_t s13_in = src1->nb[3] / ts_src1;
    const int ds_layout  = mmq_ds_layout_for_type(GGML_TYPE_Q4_K);
    const float * src1_d = (const float *) src1->data;

    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
    char * src1_q8_1_ptr = nullptr;
    bool q8_hit = false;

    if (ctx.curr_stream_no == 0 && ctx.mmq_reuse.q8[0].buf != nullptr && nbytes_src1_q8_1 <= ctx.mmq_reuse.q8[0].cap) {
        int hit_idx = -1;
        for (int si = 0; si < ggml_backend_cuda_context::mmq_reuse_cache_t::kNumDenseQ8; ++si) {
            const auto & sl = ctx.mmq_reuse.q8[si];
            if (sl.valid && sl.src1_ptr == src1_d && sl.ids_ptr == nullptr &&
                sl.ne10 == ne10 && sl.ne11 == ne11 && sl.ne12 == ne12 && sl.ne13 == ne13 &&
                sl.s11 == s11 && sl.s12 == s12_in && sl.s13 == s13_in &&
                sl.ds_layout == ds_layout && !sl.is_mxfp4 && !sl.is_nvfp4_fast) {
                hit_idx = si;
                break;
            }
        }
        if (hit_idx >= 0) {
            q8_hit = true;
            src1_q8_1_ptr = ctx.mmq_reuse.q8[hit_idx].buf;
            ctx.mmq_reuse.dense_q8_rr = hit_idx ^ 1;
        } else {
            const int dst_idx = !ctx.mmq_reuse.q8[0].valid ? 0 : (!ctx.mmq_reuse.q8[1].valid ? 1 : ctx.mmq_reuse.dense_q8_rr);
            auto & slot = ctx.mmq_reuse.q8[dst_idx];
            slot.valid         = true;
            slot.src1_ptr      = src1_d;
            slot.src1_bytes    = ggml_nbytes(src1);
            slot.ids_ptr       = nullptr;
            slot.ids_bytes     = 0;
            slot.ne10 = ne10; slot.ne11 = ne11; slot.ne12 = ne12; slot.ne13 = ne13;
            slot.s11  = s11;  slot.s12  = s12_in; slot.s13 = s13_in;
            slot.n_expert_used = 0; slot.ne02 = 0;
            slot.ds_layout     = ds_layout;
            slot.is_mxfp4      = false;
            slot.is_nvfp4_fast = false;
            src1_q8_1_ptr      = slot.buf;
            ctx.mmq_reuse.dense_q8_rr = dst_idx ^ 1;
        }
    } else {
        src1_q8_1_local.alloc(nbytes_src1_q8_1);
        src1_q8_1_ptr = src1_q8_1_local.ptr;
    }

    if (!q8_hit) {
        quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1_ptr, GGML_TYPE_Q4_K, ne10, s11, s12_in, s13_in,
                               ne10_padded, ne11, ne12, ne13, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    return ggml_cuda_q4_k_fast::try_launch_q4_k_fast_multi(
        ctx, dsts, n_proj, src1_q8_1_ptr, ne00, ne11, stream);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
static void quantize_or_reuse_nvfp4_fast(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        const ggml_tensor * src1_up,
        const int64_t K_blocks256,
        const int64_t N_eff,
        const int64_t s11,
        const int64_t su1,
        ggml_cuda_pool_alloc<char> & local_buf,
        ggml_cuda_nvfp4_fast::block_nvfp4_4 * & Y_out,
        float * & alpha_out,
        cudaStream_t stream) {
    const size_t y_bytes     = GGML_PAD((size_t) N_eff * (size_t) K_blocks256 * sizeof(ggml_cuda_nvfp4_fast::block_nvfp4_4), 16);
    const size_t alpha_bytes = GGML_PAD((size_t) N_eff * sizeof(float), 16);
    const size_t total_bytes = y_bytes + alpha_bytes;

    const float * src1_d = (const float *) src1->data;
    const int64_t ne10   = src1->ne[0];
    const int64_t ne11   = src1->ne[1];
    const int64_t ne12   = src1->ne[2];
    const int64_t ne13   = src1->ne[3];
    const size_t  ts1    = ggml_type_size(src1->type);
    const int64_t s12    = src1->nb[2] / ts1;
    const int64_t s13    = src1->nb[3] / ts1;

    char * buf_ptr = nullptr;
    bool hit = false;

    if (!src1_up && ctx.curr_stream_no == 0 && ctx.mmq_reuse.q8[0].buf != nullptr && total_bytes <= ctx.mmq_reuse.q8[0].cap) {
        int hit_idx = -1;
        for (int si = 0; si < ggml_backend_cuda_context::mmq_reuse_cache_t::kNumDenseQ8; ++si) {
            const auto & sl = ctx.mmq_reuse.q8[si];
            if (sl.valid && sl.is_nvfp4_fast && sl.ids_ptr == nullptr &&
                sl.src1_ptr == src1_d && sl.ne10 == ne10 && sl.ne11 == ne11 &&
                sl.ne12 == ne12 && sl.ne13 == ne13 &&
                sl.s11 == s11 && sl.s12 == s12 && sl.s13 == s13) {
                hit_idx = si;
                break;
            }
        }
        if (hit_idx >= 0) {
            hit = true;
            buf_ptr = ctx.mmq_reuse.q8[hit_idx].buf;
            ctx.mmq_reuse.dense_q8_rr = hit_idx ^ 1;
        } else {
            const int dst_idx = !ctx.mmq_reuse.q8[0].valid ? 0 : (!ctx.mmq_reuse.q8[1].valid ? 1 : ctx.mmq_reuse.dense_q8_rr);
            auto & slot = ctx.mmq_reuse.q8[dst_idx];
            slot.valid         = true;
            slot.src1_ptr      = src1_d;
            slot.src1_bytes    = ggml_nbytes(src1);
            slot.ids_ptr       = nullptr;
            slot.ids_bytes     = 0;
            slot.ne10 = ne10; slot.ne11 = ne11; slot.ne12 = ne12; slot.ne13 = ne13;
            slot.s11  = s11;  slot.s12  = s12;  slot.s13  = s13;
            slot.n_expert_used = 0; slot.ne02 = 0;
            slot.ds_layout     = -1;
            slot.is_mxfp4      = false;
            slot.is_nvfp4_fast = true;
            buf_ptr            = slot.buf;
            ctx.mmq_reuse.dense_q8_rr = dst_idx ^ 1;
        }
    } else {
        local_buf.alloc(total_bytes);
        buf_ptr = local_buf.ptr;
    }

    Y_out     = reinterpret_cast<ggml_cuda_nvfp4_fast::block_nvfp4_4 *>(buf_ptr);
    alpha_out = reinterpret_cast<float *>(buf_ptr + y_bytes);

    if (!hit) {
        const float * up_d = src1_up ? (const float *) src1_up->data : nullptr;
        ggml_cuda_nvfp4_fast::launch_quantize_nvfp4_fast(
            src1_d, up_d, Y_out, alpha_out, (int) K_blocks256, (int) N_eff, s11, su1, stream);
        CUDA_CHECK(cudaGetLastError());
    }
}
#endif

bool ggml_cuda_try_mul_mat_nvfp4_single(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * src1_up,
        const ggml_tensor * w_scale,
        ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!ggml_cuda_nvfp4_fast::nvfp4_fast_hw_ok()) {
        return false;
    }
    if (!src0 || !src1 || !dst ||
        src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1_up && (src1_up->type != GGML_TYPE_F32 || !ggml_are_same_shape(src1, src1_up) || src1_up->nb[0] != sizeof(float))) {
        return false;
    }
    if (w_scale && (w_scale->type != GGML_TYPE_F32 || ggml_nelements(w_scale) != 1)) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (ne00 != ne10 || ne00 < 256 || (ne00 % 256) != 0 || ne01 < 1 || ne11 < 1 || ne02 != 1 || ne03 != 1) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_nvfp4) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if ((src0->nb[1] & 15) != 0 || (((uintptr_t) src0->data) & 15u) != 0u) {
        return false;
    }
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t su1 = src1_up ? (src1_up->nb[1] / sizeof(float)) : 0;
    const int64_t s1  = dst->nb[1] / sizeof(float);
    int64_t N_eff = ne11;
    if (ne12 != 1 || ne13 != 1) {
        if (s11 != ne10 || (int64_t) (src1->nb[2] / sizeof(float)) != ne11 * s11 ||
            (int64_t) (src1->nb[3] / sizeof(float)) != ne12 * ne11 * s11) {
            return false;
        }
        if (src1_up && (su1 != ne10 || (int64_t) (src1_up->nb[2] / sizeof(float)) != ne11 * su1 ||
            (int64_t) (src1_up->nb[3] / sizeof(float)) != ne12 * ne11 * su1)) {
            return false;
        }
        if (s1 != ne01 || dst->nb[2] != (size_t) ne11 * dst->nb[1] || dst->nb[3] != (size_t) ne12 * dst->nb[2]) {
            return false;
        }
        N_eff = ne11 * ne12 * ne13;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> local_buf(ctx.pool());
    ggml_cuda_nvfp4_fast::block_nvfp4_4 * Y_ptr = nullptr;
    float * alpha_ptr = nullptr;
    quantize_or_reuse_nvfp4_fast(ctx, src1, src1_up, ne00 / 256, N_eff, s11, su1, local_buf, Y_ptr, alpha_ptr, stream);

    const float * w_s_d = w_scale ? (const float *) w_scale->data : nullptr;
    return ggml_cuda_nvfp4_fast::try_launch_nvfp4_fast(
        ctx, src0, (const char *) src0->data, Y_ptr, alpha_ptr, w_s_d, (float *) dst->data,
        ne00, ne01, N_eff, s1, stream);
#else
    GGML_UNUSED_VARS(ctx, src0, src1, src1_up, w_scale, dst);
    return false;
#endif
}

bool ggml_cuda_try_mul_mat_nvfp4_multi(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * const * mm_nodes,
        ggml_tensor * const * out_nodes,
        const ggml_tensor * const * scale_nodes,
        const int n_proj) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (n_proj < 2 || n_proj > 4 || !ggml_cuda_nvfp4_fast::nvfp4_fast_hw_ok()) {
        return false;
    }
    const ggml_tensor * src0 = mm_nodes[0]->src[0];
    const ggml_tensor * src1 = mm_nodes[0]->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || out_nodes[0]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (ne00 != ne10 || ne00 < 256 || (ne00 % 256) != 0 || ne11 < 5 || ne12 != 1 || ne13 != 1) {
        return false;
    }
    if (src1->nb[0] != sizeof(float)) {
        return false;
    }
    for (int p = 0; p < n_proj; ++p) {
        const ggml_tensor * w = mm_nodes[p]->src[0];
        const ggml_tensor * o = out_nodes[p];
        const ggml_tensor * s = scale_nodes[p];
        if (!w || !o || mm_nodes[p]->src[1] != src1 || o->type != GGML_TYPE_F32 ||
            w->type != GGML_TYPE_NVFP4 || w->ne[0] != ne00 || w->ne[1] < 64 ||
            w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != sizeof(block_nvfp4) || o->nb[0] != sizeof(float) ||
            (w->nb[1] & 15) != 0 || (((uintptr_t) w->data) & 15u) != 0u) {
            return false;
        }
        if (s && (s->type != GGML_TYPE_F32 || ggml_nelements(s) != 1)) {
            return false;
        }
    }

    cudaStream_t stream = ctx.stream();
    const int64_t s11 = src1->nb[1] / sizeof(float);
    ggml_cuda_pool_alloc<char> local_buf(ctx.pool());
    ggml_cuda_nvfp4_fast::block_nvfp4_4 * Y_ptr = nullptr;
    float * alpha_ptr = nullptr;
    quantize_or_reuse_nvfp4_fast(ctx, src1, nullptr, ne00 / 256, ne11, s11, 0, local_buf, Y_ptr, alpha_ptr, stream);

    return ggml_cuda_nvfp4_fast::try_launch_nvfp4_fast_multi(
        ctx, mm_nodes, out_nodes, scale_nodes, n_proj, Y_ptr, alpha_ptr, ne00, ne11, stream);
#else
    GGML_UNUSED_VARS(ctx, mm_nodes, out_nodes, scale_nodes, n_proj);
    return false;
#endif
}

void ggml_cuda_mul_mat_q_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, gate, up, ids, dst);
}

static void ggml_cuda_mul_mat_q_moe_reduce_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * src1_up, const ggml_tensor * ids,
        const ggml_tensor * probs, const ggml_tensor * prior, ggml_tensor * dst) {
    GGML_ASSERT(src0 != nullptr && src1 != nullptr && ids != nullptr && dst != nullptr);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(!probs || probs->type == GGML_TYPE_F32);
    GGML_ASSERT(!prior || prior->type == GGML_TYPE_F32);

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    GGML_ASSERT(ne13 == 1 && ne03 == 1);
    GGML_ASSERT(src1->nb[2] % src1->nb[1] == 0);
    GGML_ASSERT(dst->ne[0] == ne01 && dst->ne[1] == ne12);

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s03 = src0->nb[3] / ts_src0;

    const bool use_native_mxfp4 = blackwell_mma_available(cc) && src0->type == GGML_TYPE_MXFP4;

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = ne12 * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1_local(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst_local(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> expert_bounds_local(ctx.pool());
    int32_t * ids_src1_ptr      = nullptr;
    int32_t * ids_dst_ptr       = nullptr;
    int32_t * expert_bounds_ptr = nullptr;

    {
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = src1->nb[2] / src1->nb[1];
        const size_t ids_need = (size_t) (2 * ne_get_rows + ne02 + 1);
        auto & rc = ctx.mmq_reuse;
        // When ne11 == n_expert_used && sis1 == n_expert_used (down_exps), mm_ids_helper produces
        // ids_src1[k] == ids_dst[k], so we can reuse the cached gate/up ids_dst + expert_bounds directly.
        if (ctx.curr_stream_no == 0 && rc.ids_buf != nullptr && ids_need <= rc.ids_cap &&
            rc.ids_valid && rc.ids_ptr == ids->data && rc.ids_ne02 == ne02 &&
            rc.ids_ne12 == ne12 && rc.ids_n_expert_used == n_expert_used && rc.ids_si1 == si1 &&
            ne11 == n_expert_used && sis1 == n_expert_used) {
            ids_dst_ptr       = rc.ids_buf + ne_get_rows;
            ids_src1_ptr      = ids_dst_ptr;
            expert_bounds_ptr = rc.ids_buf + 2 * ne_get_rows;
        } else {
            ids_src1_local.alloc(ne_get_rows);
            ids_dst_local.alloc(ne_get_rows);
            expert_bounds_local.alloc(ne02 + 1);
            ids_src1_ptr      = ids_src1_local.get();
            ids_dst_ptr       = ids_dst_local.get();
            expert_bounds_ptr = expert_bounds_local.get();
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1_ptr, ids_dst_ptr, expert_bounds_ptr,
                ne02, ne12, n_expert_used, ne11, si1, sis1, stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    const size_t nbytes_src1_q8_1 = ne_get_rows * ne10_padded * sizeof(block_q8_1) / QK8_1 +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        if (src1_up) {
            const float * up_d = (const float *) src1_up->data;
            const int64_t su1 = src1_up->nb[1] / ts_src1;
            const int64_t su2 = src1_up->nb[2] / ts_src1;
            const int64_t su3 = src1_up->nb[3] / ts_src1;
            quantize_mmq_q8_1_swiglu_cuda(src1_d, up_d, ids_src1_ptr, src1_q8_1.get(), src0->type, ne10,
                                          s11, s12, s13, su1, su2, su3,
                                          ne10_padded, ne_get_rows, 1, 1, stream);
        } else if (use_native_mxfp4) {
            quantize_mmq_mxfp4_cuda(src1_d, ids_src1_ptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                    ne10_padded, ne_get_rows, 1, 1, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1_ptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne_get_rows, 1, 1, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t s12 = use_native_mxfp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (8 * QK_MXFP4 * sizeof(int)) :
                                           ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12 * s12;

    // Initialize dst AFTER reading/quantizing src1 (and src1_up in SwiGLU fusion), because ggml-alloc
    // may alias dst with dead gate/up buffers that ended at the fused GLU node.
    const size_t dst_bytes = ggml_nbytes(dst);
    if (prior != nullptr) {
        if (prior->data != dst->data) {
            CUDA_CHECK(cudaMemcpyAsync(dst_d, prior->data, dst_bytes, cudaMemcpyDeviceToDevice, stream));
        }
    } else {
        CUDA_CHECK(cudaMemsetAsync(dst_d, 0, dst_bytes, stream));
    }

    const int probs_stride_e = probs ? (int) (probs->nb[1] / sizeof(float)) : 0;
    const int probs_stride_t = probs ? (int) (probs->nb[2] / sizeof(float)) : 0;

    mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst_ptr, expert_bounds_ptr, nullptr, dst_d,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s1,
        ne03, ne13, s03, s13, s1,
        true, ne12};
    args.moe_reduce     = true;
    args.probs          = probs ? (const float *) probs->data : nullptr;
    args.probs_stride_e = probs_stride_e;
    args.probs_stride_t = probs_stride_t;
    args.n_expert_used  = (int) n_expert_used;

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

void ggml_cuda_mul_mat_q_moe_reduce(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * probs, const ggml_tensor * prior, ggml_tensor * dst) {
    ggml_cuda_mul_mat_q_moe_reduce_impl(ctx, src0, src1, nullptr, ids, probs, prior, dst);
}

void ggml_cuda_mul_mat_q_moe_reduce_swiglu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * ids, const ggml_tensor * probs,
        const ggml_tensor * prior, ggml_tensor * dst) {
    ggml_cuda_mul_mat_q_moe_reduce_impl(ctx, src0, gate, up, ids, probs, prior, dst);
}

#ifdef GGML_SSD_CUDA_EXECUTOR
void ggml_cuda_moe_stream_mmq(
        ggml_backend_cuda_context & ctx, ggml_type type, const char * x, int64_t ncols, int64_t nrows, int64_t stride_row_x,
        const int * y, int64_t n, float * dst, cudaStream_t stream) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const bool use_stream_k = (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA)
                            || GGML_CUDA_CC_IS_CDNA(cc);
    const bool use_native_mxfp4 = blackwell_mma_available(cc) && type == GGML_TYPE_MXFP4;

    // the operand's layout is that of ggml_cuda_mul_mat_q without ids: one channel and one sample of n columns
    const int64_t ncols_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t s12 = use_native_mxfp4 ? n * ncols_padded * sizeof(block_fp4_mmq) / (8 * QK_MXFP4 * sizeof(int)) :
                                           n * ncols_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s02 = stride_row_x * nrows;
    const int64_t s2  = n * nrows;

    const mmq_args args = {
        x, type, y, nullptr, nullptr, nullptr, dst,
        ncols, nrows, n, stride_row_x, n, nrows,
        1, 1, s02, s12, s2,
        1, 1, s02, s12, s2,
        use_stream_k, n};
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}
#endif // GGML_SSD_CUDA_EXECUTOR

void ggml_cuda_op_mul_mat_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    const int64_t row_diff = row_high - row_low;
    const int64_t stride01 = ne00 / ggml_blck_size(src0->type);

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    // The stream-k decomposition is only faster for recent NVIDIA GPUs.
    // Also its fixup needs to allocate a temporary buffer in the memory pool.
    // There are multiple parallel CUDA streams for src1_ncols != ne11 which would introduce a race condition for this buffer.
    const bool use_stream_k = ((GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA)
                            || GGML_CUDA_CC_IS_CDNA(cc))
                            && src1_ncols == ne11;
    const mmq_args args = {
        src0_dd_i, src0->type, (const int *) src1_ddq_i, nullptr, nullptr, nullptr, dst_dd_i,
        ne00, row_diff, src1_ncols, stride01, ne11, nrows_dst,
        1, 1, 0, 0, 0,
        1, 1, 0, 0, 0,
        use_stream_k, src1_ncols};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
