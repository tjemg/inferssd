#include "lightning-indexer-select.cuh"
#include "lightning-indexer.cuh"
#include "row-mask.cuh"
#include "top-k-mask.cuh"
#include "top-k.cuh"

#include <algorithm>

// Keep grid.y comfortably beneath the 65535 hardware limit in row_mask_kernel / lightning_indexer.
static constexpr int64_t CUDA_LIS_MAX_TILE_ROWS = 32768;

static ggml_tensor cuda_slice_dim(const ggml_tensor * t, int dim, int64_t r0, int64_t rows) {
    ggml_tensor s = *t;
    const size_t offset = (size_t) r0 * t->nb[dim];
    s.ne[dim] = rows;
    s.data = (char *) t->data + offset;
    if (t->view_src) {
        s.view_offs += offset;
    }
    return s;
}

static ggml_tensor cuda_scratch_2d(ggml_type type, int64_t ne0, int64_t ne1, void * data) {
    ggml_tensor t = {};
    const size_t row_bytes = ggml_row_size(type, ne0);
    t.type  = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = row_bytes;
    t.nb[2] = row_bytes * (size_t) ne1;
    t.nb[3] = t.nb[2];
    t.data  = data;
    return t;
}


static __device__ __forceinline__ uint32_t lis_float_to_ordered_u32(float v) {
    if (isnan(v)) {
        return 0u;
    }
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

// Fast unordered top-k selector for lightning_indexer_select (use_score == true):
// 1) Counts finite (> -inf) entries per row. When n_finite <= n_top (all sequences <= 2048 tokens),
//    directly compacts every finite index in a single pass (~2 us) and pads with -1 (zero sorting!).
// 2) When n_finite > n_top (long context up to 1M), uses an exact in-CTA 3-stage radix histogram
//    threshold selection (zero CUB, zero scratch pool, CUDA-graph safe).
static __global__ void lightning_indexer_topk_fast_kernel(
        const float * __restrict__ score,
        int32_t * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int k) {
    constexpr int NTHREADS  = 256;
    constexpr int NBINS_MAX = 2048;

    __shared__ uint32_t hist[NBINS_MAX];
    __shared__ uint32_t warp_sum[8];
    __shared__ uint32_t s_total;
    __shared__ uint32_t s_thresh_bin;
    __shared__ uint32_t s_above_cnt;
    __shared__ uint32_t s_out_pos;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int row = blockIdx.x; row < nrows; row += gridDim.x) {
        const float * row_x = score + (size_t) row * ncols;
        int32_t * row_dst   = dst   + (size_t) row * k;

        // Pass 1: count finite (> -INFINITY) entries per thread
        uint32_t my_cnt = 0;
        for (int i = tid; i < ncols; i += NTHREADS) {
            if (row_x[i] > -INFINITY) {
                ++my_cnt;
            }
        }

        // Warp + block exclusive prefix sum of my_cnt
        uint32_t wval = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wval, off);
            if (lane >= off) { wval += n; }
        }
        if (lane == 31) {
            warp_sum[warp] = wval;
        }
        __syncthreads();
        if (warp == 0) {
            uint32_t v = lane < 8 ? warp_sum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= off) { v += n; }
            }
            if (lane < 8) { warp_sum[lane] = v; }
            if (lane == 7) { s_total = v; }
        }
        __syncthreads();

        const uint32_t total_finite = s_total;
        if (total_finite <= (uint32_t) k) {
            // Fast path: emit all finite indices directly, pad tail with -1
            uint32_t base = (warp > 0 ? warp_sum[warp - 1] : 0u) + (wval - my_cnt);
            if (my_cnt > 0) {
                for (int i = tid; i < ncols; i += NTHREADS) {
                    if (row_x[i] > -INFINITY) {
                        row_dst[base++] = i;
                    }
                }
            }
            for (int i = (int) total_finite + tid; i < k; i += NTHREADS) {
                row_dst[i] = -1;
            }
            __syncthreads();
            continue;
        }

        // General long-context path (n_finite > k): 3-stage radix histogram selection
        uint32_t prefix_mask = 0u;
        uint32_t prefix_val  = 0u;
        int need             = k;
        if (tid == 0) { s_out_pos = 0u; }
        __syncthreads();

        constexpr int shifts[3]    = { 21, 10, 0 };
        constexpr int nbins_arr[3] = { 2048, 2048, 1024 };

        for (int stage = 0; stage < 3; ++stage) {
            const int shift      = shifts[stage];
            const int nbins      = nbins_arr[stage];
            const uint32_t bmask = uint32_t(nbins - 1);

            for (int b = tid; b < nbins; b += NTHREADS) {
                hist[b] = 0u;
            }
            __syncthreads();

            for (int i = tid; i < ncols; i += NTHREADS) {
                const float v = row_x[i];
                if (v > -INFINITY) {
                    const uint32_t key = lis_float_to_ordered_u32(v);
                    if ((key & prefix_mask) == prefix_val) {
                        const uint32_t bin = (key >> shift) & bmask;
                        atomicAdd(&hist[bin], 1u);
                    }
                }
            }
            __syncthreads();

            // Find descending threshold bin such that sum(hist[b > tb]) < need <= sum(hist[b >= tb])
            if (tid == 0) {
                uint32_t acc = 0u;
                uint32_t tb  = 0u;
                for (int b = nbins - 1; b >= 0; --b) {
                    const uint32_t c = hist[b];
                    if (acc + c >= (uint32_t) need) {
                        tb = (uint32_t) b;
                        break;
                    }
                    acc += c;
                }
                s_thresh_bin = tb;
                s_above_cnt  = acc;
            }
            __syncthreads();

            const uint32_t tb = s_thresh_bin;
            const uint32_t above_cnt = s_above_cnt;

            // Emit all elements strictly above tb in this stage
            if (above_cnt > 0u) {
                for (int i = tid; i < ncols; i += NTHREADS) {
                    const float v = row_x[i];
                    if (v > -INFINITY) {
                        const uint32_t key = lis_float_to_ordered_u32(v);
                        if ((key & prefix_mask) == prefix_val) {
                            const uint32_t bin = (key >> shift) & bmask;
                            if (bin > tb) {
                                const uint32_t pos = atomicAdd(&s_out_pos, 1u);
                                if ((int) pos < k) {
                                    row_dst[pos] = i;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                need -= (int) above_cnt;
            }

            prefix_mask |= (bmask << shift);
            prefix_val  |= (tb << shift);

            if (need <= 0) {
                break;
            }

            if (stage == 2) {
                // Emit ties with exact threshold key up to k
                for (int i = tid; i < ncols; i += NTHREADS) {
                    const float v = row_x[i];
                    if (v > -INFINITY) {
                        const uint32_t key = lis_float_to_ordered_u32(v);
                        if (key == prefix_val) {
                            const uint32_t pos = atomicAdd(&s_out_pos, 1u);
                            if ((int) pos < k) {
                                row_dst[pos] = i;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

size_t ggml_cuda_op_lightning_indexer_select_pool_size(const ggml_tensor * dst) {
    const int64_t n_tokens  = dst->src[0]->ne[2];
    const int64_t n_pool    = dst->src[1]->ne[2];
    const int32_t n_top     = ggml_get_op_params_i32(dst, 0);
    const int32_t n_tile    = ggml_get_op_params_i32(dst, 4);
    const bool    need_mask = dst->src[3]->type == GGML_TYPE_I32;

    if (n_tokens <= 0 || n_pool <= 0 || n_top <= 0 || n_tile <= 0) {
        return 0;
    }

    const int64_t tile_cap = std::min<int64_t>({ (int64_t) n_tile, n_tokens, CUDA_LIS_MAX_TILE_ROWS });
    size_t size = 0;
    if (need_mask) {
        size += ggml_cuda_pool_alloc_size(ggml_row_size(GGML_TYPE_F16, n_pool) * (size_t) tile_cap);
    }
    size += ggml_cuda_pool_alloc_size(ggml_row_size(GGML_TYPE_F32, n_pool) * (size_t) tile_cap);
    size += ggml_cuda_pool_alloc_size(ggml_row_size(GGML_TYPE_I32, n_top)  * (size_t) tile_cap);

    ggml_tensor score_t = cuda_scratch_2d(GGML_TYPE_F32, n_pool, tile_cap, nullptr);
    ggml_tensor topk_t  = cuda_scratch_2d(GGML_TYPE_I32, n_top,  tile_cap, nullptr);
    topk_t.op     = GGML_OP_TOP_K;
    topk_t.src[0] = &score_t;
    size_t topk_pool = ggml_cuda_op_top_k_pool_size(&topk_t);

    const int64_t tail = n_tokens % tile_cap;
    if (tail > 0) {
        score_t = cuda_scratch_2d(GGML_TYPE_F32, n_pool, tail, nullptr);
        topk_t  = cuda_scratch_2d(GGML_TYPE_I32, n_top,  tail, nullptr);
        topk_t.op     = GGML_OP_TOP_K;
        topk_t.src[0] = &score_t;
        topk_pool = std::max(topk_pool, ggml_cuda_op_top_k_pool_size(&topk_t));
    }

    return size + topk_pool;
}

void ggml_cuda_op_lightning_indexer_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q           = dst->src[0];
    ggml_tensor       * k           = dst->src[1];
    const ggml_tensor * w           = dst->src[2];
    const ggml_tensor * mask_or_vis = dst->src[3];
    ggml_tensor       * blocks      = dst->src[4];
    const ggml_tensor * extra       = dst->src[5];

    const int64_t n_tokens   = q->ne[2];
    const int64_t n_pool     = k->ne[2];
    const int32_t n_top      = ggml_get_op_params_i32(dst, 0);
    const int32_t n_kv       = ggml_get_op_params_i32(dst, 1);
    const int32_t idx_offset = ggml_get_op_params_i32(dst, 2);
    const int32_t flags      = ggml_get_op_params_i32(dst, 3);
    const int32_t n_tile     = ggml_get_op_params_i32(dst, 4);

    if (n_tokens == 0) {
        return;
    }

    const int64_t orig_tile_cap = std::min<int64_t>(n_tile, n_tokens);
    const int64_t tile_cap      = std::min<int64_t>(orig_tile_cap, CUDA_LIS_MAX_TILE_ROWS);
    const bool    uniform_w     = (orig_tile_cap < n_tokens) && (w->ne[1] == orig_tile_cap);
    const bool    need_mask     = mask_or_vis->type == GGML_TYPE_I32;
    const bool    use_score     = (flags & GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE) != 0;

    ggml_cuda_pool_alloc<half> mask_alloc(ctx.pool());
    if (need_mask) {
        mask_alloc.alloc((size_t) n_pool * (size_t) tile_cap);
    }
    ggml_cuda_pool_alloc<float>   score_alloc(ctx.pool(), (size_t) n_pool * (size_t) tile_cap);
    ggml_cuda_pool_alloc<int32_t> topk_alloc (ctx.pool(), (size_t) n_top  * (size_t) tile_cap);

    for (int64_t row0 = 0; row0 < n_tokens; row0 += tile_cap) {
        const int64_t n = std::min<int64_t>(tile_cap, n_tokens - row0);

        ggml_tensor vis_r;
        ggml_tensor mask_t;
        if (need_mask) {
            vis_r  = cuda_slice_dim(mask_or_vis, 0, row0, n);
            mask_t = cuda_scratch_2d(GGML_TYPE_F16, n_pool, n, mask_alloc.get());
            mask_t.op     = GGML_OP_ROW_MASK;
            mask_t.src[0] = &vis_r;
            ggml_cuda_op_row_mask(ctx, &mask_t);
        } else {
            mask_t = cuda_slice_dim(mask_or_vis, 1, row0, n);
        }

        ggml_tensor q_r = cuda_slice_dim(q, 2, row0, n);
        ggml_tensor w_r = cuda_slice_dim(w, 1, uniform_w ? 0 : row0, n);

        ggml_tensor score_t = cuda_scratch_2d(GGML_TYPE_F32, n_pool, n, score_alloc.get());
        score_t.op     = GGML_OP_LIGHTNING_INDEXER;
        score_t.src[0] = &q_r;
        score_t.src[1] = k;
        score_t.src[2] = &w_r;
        score_t.src[3] = &mask_t;
        ggml_cuda_op_lightning_indexer(ctx, &score_t);

        ggml_tensor topk_t = cuda_scratch_2d(GGML_TYPE_I32, n_top, n, topk_alloc.get());
        topk_t.op     = GGML_OP_TOP_K;
        topk_t.src[0] = &score_t;
        if (use_score && n_pool <= INT_MAX && n <= INT_MAX) {
            const int grid_x = (int) std::min<int64_t>(n, 65535);
            lightning_indexer_topk_fast_kernel<<<grid_x, 256, 0, ctx.stream()>>>(
                score_alloc.get(), topk_alloc.get(), (int) n_pool, (int) n, (int) n_top);
        } else {
            ggml_cuda_op_top_k(ctx, &topk_t);
        }

        ggml_tensor extra_r;
        if (extra) {
            extra_r = cuda_slice_dim(extra, 1, row0, n);
        }
        ggml_tensor dst_t = cuda_slice_dim(dst, 1, row0, n);
        dst_t.op     = GGML_OP_TOP_K_MASK;
        dst_t.src[0] = &topk_t;
        dst_t.src[1] = use_score ? nullptr : &mask_t;
        dst_t.src[2] = use_score ? &score_t : nullptr;
        dst_t.src[3] = blocks;
        dst_t.src[4] = extra ? &extra_r : nullptr;
        ggml_set_op_params_i32(&dst_t, 0, n_kv);
        ggml_set_op_params_i32(&dst_t, 1, idx_offset);
        ggml_cuda_op_top_k_mask(ctx, &dst_t);
    }
}
