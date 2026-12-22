#pragma once

#include "common.cuh"
#include "mmq.cuh"

#include <algorithm>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace ggml_cuda_q4_k_fast {

struct q4k_multi_desc {
    int          n_proj;
    const char * X[4];
    float      * D[4];
    int          M[4];
    int          tile_prefix[5]; // cumulative BM=64 tile counts per projection
    int64_t      x_row_stride_bytes[4];
    int64_t      d_col_stride[4];
};

static __device__ __forceinline__ void cp_async_cg_16(void * smem_ptr, const void * gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void mma_s8_m16n8k32(
        int & d0, int & d1, int & d2, int & d3,
        int a0, int a1, int a2, int a3,
        int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    GGML_UNUSED_VARS(a0, a1, a2, a3, b0, b1);
    d0 = d1 = d2 = d3 = 0;
#endif
}

static __device__ __forceinline__ void unpack_pair_sc_m(
        int p, uint32_t s0, uint32_t s1, uint32_t s2,
        int & sc0, int & m0, int & sc1, int & m1) {
    if (p == 0) {
        sc0 = s0 & 63u;        m0 = s1 & 63u;
        sc1 = (s0 >> 8) & 63u; m1 = (s1 >> 8) & 63u;
    } else if (p == 1) {
        sc0 = (s0 >> 16) & 63u; m0 = (s1 >> 16) & 63u;
        sc1 = (s0 >> 24) & 63u; m1 = (s1 >> 24) & 63u;
    } else if (p == 2) {
        sc0 = (s2 & 15u) | ((s0 >> 2) & 48u);
        m0  = ((s2 >> 4) & 15u) | ((s1 >> 2) & 48u);
        sc1 = ((s2 >> 8) & 15u) | ((s0 >> 10) & 48u);
        m1  = ((s2 >> 12) & 15u) | ((s1 >> 10) & 48u);
    } else {
        sc0 = ((s2 >> 16) & 15u) | ((s0 >> 18) & 48u);
        m0  = ((s2 >> 20) & 15u) | ((s1 >> 18) & 48u);
        sc1 = ((s2 >> 24) & 15u) | ((s0 >> 26) & 48u);
        m1  = ((s2 >> 28) & 15u) | ((s1 >> 26) & 48u);
    }
}

static __device__ __forceinline__ int find_proj_for_tile(const q4k_multi_desc & desc, const int tm) {
    int p = 0;
    if (desc.n_proj > 1 && tm >= desc.tile_prefix[1]) p = 1;
    if (desc.n_proj > 2 && tm >= desc.tile_prefix[2]) p = 2;
    if (desc.n_proj > 3 && tm >= desc.tile_prefix[3]) p = 3;
    return p;
}

// Unified single- or multi-projection (1..4 matrices sharing Y) double-buffered cp.async Q4_K x Q8_1 GEMM
// (BM=64, 4 warps, 2 CTAs/SM on Ampere+). MULTI=false compiles with zero descriptor overhead.
template <int BN, bool STREAM_K, bool MULTI>
__global__ __launch_bounds__(128, 2)
void q4_k_gemm_fast_kernel(
        const char * __restrict__ X_bytes_single,
        const block_q8_1_mmq * __restrict__ Y,
        float * __restrict__ D_single,
        float * __restrict__ tmp_fixup,
        const int M_single,
        const int N,
        const int K_blocks256,
        const int64_t x_row_stride_single,
        const int64_t d_col_stride_single,
        const q4k_multi_desc desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(sizeof(block_q4_K) == 144, "unexpected block_q4_K size");
    static_assert(sizeof(block_q8_1_mmq) == 144, "unexpected block_q8_1_mmq size");
    constexpr int BM = 64;
    constexpr int NWARPS = 4;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int NT_N = BN / 8;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int lane_r0 = lane >> 2;
    const int lane_k4 = lane & 3;
    const int lane_c  = (lane & 3) * 2;

    extern __shared__ char smem[];
    block_q4_K * sW[2];
    sW[0] = reinterpret_cast<block_q4_K *>(smem);
    sW[1] = sW[0] + BM;
    block_q8_1_mmq * sY[2];
    sY[0] = reinterpret_cast<block_q8_1_mmq *>(sW[1] + BM);
    sY[1] = sY[0] + BN;

    constexpr int W_CHUNKS = BM * 9;
    constexpr int Y_CHUNKS = BN * 9;

    const int ntm = MULTI ? desc.tile_prefix[desc.n_proj] : ((M_single + BM - 1) / BM);
    const int ntn = (N + BN - 1) / BN;
    const int total_tiles = ntm * ntn;
    const int total_iters = total_tiles * K_blocks256;

    int iter_start, iter_end;
    if constexpr (STREAM_K) {
        const int nblocks = gridDim.x;
        const int bid     = blockIdx.x;
        iter_start = (int) ((int64_t) bid * total_iters / nblocks);
        iter_end   = (int) ((int64_t) (bid + 1) * total_iters / nblocks);
    } else {
        const int tile_id = blockIdx.y * ntm + blockIdx.x;
        iter_start = tile_id * K_blocks256;
        iter_end   = iter_start + K_blocks256;
    }

    int cur_iter = iter_start;
    while (cur_iter < iter_end) {
        const int tile_id       = cur_iter / K_blocks256;
        const int kb_start      = cur_iter % K_blocks256;
        const int tile_end_iter = (tile_id + 1) * K_blocks256;
        const int kb_end        = (iter_end < tile_end_iter) ? (iter_end - tile_id * K_blocks256) : K_blocks256;

        const int tm      = tile_id % ntm;
        const int bn_base = (tile_id / ntm) * BN;

        const char * X_bytes;
        float      * D;
        int          M;
        int          bm_base;
        int64_t      x_row_stride_bytes;
        int64_t      d_col_stride;

        if constexpr (MULTI) {
            const int p = find_proj_for_tile(desc, tm);
            X_bytes            = desc.X[p];
            D                  = desc.D[p];
            M                  = desc.M[p];
            bm_base            = (tm - desc.tile_prefix[p]) * BM;
            x_row_stride_bytes = desc.x_row_stride_bytes[p];
            d_col_stride       = desc.d_col_stride[p];
        } else {
            X_bytes            = X_bytes_single;
            D                  = D_single;
            M                  = M_single;
            bm_base            = tm * BM;
            x_row_stride_bytes = x_row_stride_single;
            d_col_stride       = d_col_stride_single;
        }

        float acc[NT_N][4];
        #pragma unroll
        for (int n = 0; n < NT_N; ++n) {
            acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        }

        auto issue_W = [&](int stage, int kb) {
            char * dst = reinterpret_cast<char *>(sW[stage]);
            #pragma unroll
            for (int c = tid; c < W_CHUNKS; c += NTHREADS) {
                const int r   = c / 9;
                const int off = (c % 9) * 16;
                int gr = bm_base + r;
                if (gr >= M) gr = M - 1;
                const char * src = X_bytes + (int64_t) gr * x_row_stride_bytes + (int64_t) kb * 144 + off;
                cp_async_cg_16(dst + r * 144 + off, src);
            }
        };
        auto issue_Y = [&](int stage, int ky128) {
            char * dst = reinterpret_cast<char *>(sY[stage]);
            const block_q8_1_mmq * src_row = Y + (int64_t) ky128 * N;
            #pragma unroll
            for (int c = tid; c < Y_CHUNKS; c += NTHREADS) {
                const int col = c / 9;
                const int off = (c % 9) * 16;
                int gc = bn_base + col;
                if (gc >= N) gc = N - 1;
                const char * src = reinterpret_cast<const char *>(src_row + gc) + off;
                cp_async_cg_16(dst + col * 144 + off, src);
            }
        };

        issue_W(0, kb_start);
        issue_Y(0, kb_start * 2);
        cp_async_commit();

        const int r0_local = warp_id * 16 + lane_r0;
        const int r1_local = r0_local + 8;

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int cur = (kb - kb_start) & 1;
            const int nxt = cur ^ 1;

            cp_async_wait<0>();
            __syncthreads();

            issue_Y(1, kb * 2 + 1);
            cp_async_commit();
            if (kb + 1 < kb_end) {
                issue_W(nxt, kb + 1);
            }
            cp_async_commit();

            const block_q4_K * b0 = &sW[cur][r0_local];
            const block_q4_K * b1 = &sW[cur][r1_local];
            const float2 dm_r0 = __half22float2(b0->dm);
            const float2 dm_r1 = __half22float2(b1->dm);
            const uint32_t * p0 = reinterpret_cast<const uint32_t *>(b0->scales);
            const uint32_t * p1 = reinterpret_cast<const uint32_t *>(b1->scales);
            const uint32_t sc0_0 = p0[0], sc0_1 = p0[1], sc0_2 = p0[2];
            const uint32_t sc1_0 = p1[0], sc1_1 = p1[1], sc1_2 = p1[2];

            #pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                if (half_idx == 1) {
                    cp_async_wait<1>();
                    __syncthreads();
                    if (kb + 1 < kb_end) {
                        issue_Y(0, (kb + 1) * 2);
                    }
                    cp_async_commit();
                }
                const block_q8_1_mmq * ycur = sY[half_idx];

                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int p_idx = half_idx * 2 + pair;
                    const int qs_byte_off = p_idx * 32;

                    const uint32_t q0 = *reinterpret_cast<const uint32_t *>(b0->qs + qs_byte_off + lane_k4 * 4);
                    const uint32_t q1 = *reinterpret_cast<const uint32_t *>(b1->qs + qs_byte_off + lane_k4 * 4);
                    const uint32_t q2 = *reinterpret_cast<const uint32_t *>(b0->qs + qs_byte_off + 16 + lane_k4 * 4);
                    const uint32_t q3 = *reinterpret_cast<const uint32_t *>(b1->qs + qs_byte_off + 16 + lane_k4 * 4);

                    int sc0_lo, m0_lo, sc0_hi, m0_hi;
                    int sc1_lo, m1_lo, sc1_hi, m1_hi;
                    unpack_pair_sc_m(p_idx, sc0_0, sc0_1, sc0_2, sc0_lo, m0_lo, sc0_hi, m0_hi);
                    unpack_pair_sc_m(p_idx, sc1_0, sc1_1, sc1_2, sc1_lo, m1_lo, sc1_hi, m1_hi);

                    #pragma unroll
                    for (int nib = 0; nib < 2; ++nib) {
                        const int y_sb = pair * 2 + nib;
                        int a0, a1, a2, a3;
                        float2 dm0, dm1;
                        if (nib == 0) {
                            a0 = q0 & 0x0F0F0F0Fu;
                            a1 = q1 & 0x0F0F0F0Fu;
                            a2 = q2 & 0x0F0F0F0Fu;
                            a3 = q3 & 0x0F0F0F0Fu;
                            dm0 = make_float2(dm_r0.x * sc0_lo, -dm_r0.y * m0_lo);
                            dm1 = make_float2(dm_r1.x * sc1_lo, -dm_r1.y * m1_lo);
                        } else {
                            a0 = (q0 >> 4) & 0x0F0F0F0Fu;
                            a1 = (q1 >> 4) & 0x0F0F0F0Fu;
                            a2 = (q2 >> 4) & 0x0F0F0F0Fu;
                            a3 = (q3 >> 4) & 0x0F0F0F0Fu;
                            dm0 = make_float2(dm_r0.x * sc0_hi, -dm_r0.y * m0_hi);
                            dm1 = make_float2(dm_r1.x * sc1_hi, -dm_r1.y * m1_hi);
                        }

                        #pragma unroll
                        for (int n = 0; n < NT_N; ++n) {
                            const int c_base = n * 8;
                            const int32_t * y_qs = reinterpret_cast<const int32_t *>(ycur[c_base + lane_r0].qs);
                            const int b0_val = y_qs[y_sb * 8 + lane_k4];
                            const int b1_val = y_qs[y_sb * 8 + 4 + lane_k4];
                            const float2 ds0 = __half22float2(ycur[c_base + lane_c + 0].ds4[y_sb]);
                            const float2 ds1 = __half22float2(ycur[c_base + lane_c + 1].ds4[y_sb]);

                            int c0, c1, c2, c3;
                            mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0_val, b1_val);
                            acc[n][0] = fmaf(dm0.x * ds0.x, (float) c0, fmaf(dm0.y, ds0.y, acc[n][0]));
                            acc[n][1] = fmaf(dm0.x * ds1.x, (float) c1, fmaf(dm0.y, ds1.y, acc[n][1]));
                            acc[n][2] = fmaf(dm1.x * ds0.x, (float) c2, fmaf(dm1.y, ds0.y, acc[n][2]));
                            acc[n][3] = fmaf(dm1.x * ds1.x, (float) c3, fmaf(dm1.y, ds1.y, acc[n][3]));
                        }
                    }
                }
            }
        }

        if constexpr (STREAM_K) {
            if (kb_start > 0) {
                float * dst_f = tmp_fixup + (size_t) blockIdx.x * (BM * BN);
                #pragma unroll
                for (int n = 0; n < NT_N; ++n) {
                    const int c_loc = n * 8 + lane_c;
                    dst_f[(c_loc + 0) * BM + r0_local] = acc[n][0];
                    dst_f[(c_loc + 1) * BM + r0_local] = acc[n][1];
                    dst_f[(c_loc + 0) * BM + r1_local] = acc[n][2];
                    dst_f[(c_loc + 1) * BM + r1_local] = acc[n][3];
                }
                cur_iter = tile_id * K_blocks256 + kb_end;
                if (cur_iter < iter_end) {
                    __syncthreads();
                }
                continue;
            }
        }

        const int gr0 = bm_base + r0_local;
        const int gr1 = bm_base + r1_local;
        #pragma unroll
        for (int n = 0; n < NT_N; ++n) {
            const int gc0 = bn_base + n * 8 + lane_c;
            if (gr0 < M && gc0 < N)     D[(int64_t) gc0 * d_col_stride + gr0] = acc[n][0];
            if (gr0 < M && gc0 + 1 < N) D[(int64_t) (gc0 + 1) * d_col_stride + gr0] = acc[n][1];
            if (gr1 < M && gc0 < N)     D[(int64_t) gc0 * d_col_stride + gr1] = acc[n][2];
            if (gr1 < M && gc0 + 1 < N) D[(int64_t) (gc0 + 1) * d_col_stride + gr1] = acc[n][3];
        }

        cur_iter = tile_id * K_blocks256 + kb_end;
        if (cur_iter < iter_end) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(X_bytes_single, Y, D_single, tmp_fixup, M_single, N, K_blocks256, x_row_stride_single, d_col_stride_single, desc);
#endif
}

// Parallel coalesced float4 Stream-K fixup for both single and multi-projection Q4_K GEMM.
template <int BN, bool MULTI>
__global__ void q4_k_gemm_fast_fixup_kernel(
        const float * __restrict__ tmp_fixup,
        float * __restrict__ D_single,
        const int M_single,
        const int N,
        const int K_blocks256,
        const int64_t d_col_stride_single,
        const int nblocks,
        const q4k_multi_desc desc) {
    constexpr int BM = 64;
    const int tile_id = blockIdx.x;
    const int ntm = MULTI ? desc.tile_prefix[desc.n_proj] : ((M_single + BM - 1) / BM);
    const int ntn = (N + BN - 1) / BN;
    const int total_iters = ntm * ntn * K_blocks256;

    const int tile_start_iter = tile_id * K_blocks256;
    const int tile_end_iter   = tile_start_iter + K_blocks256;

    int b0 = (int) (((int64_t) (tile_start_iter + 1) * nblocks - 1) / total_iters);
    while (b0 + 1 < nblocks && (int) ((int64_t) (b0 + 1) * total_iters / nblocks) <= tile_start_iter) {
        ++b0;
    }
    while (b0 > 0 && (int) ((int64_t) b0 * total_iters / nblocks) > tile_start_iter) {
        --b0;
    }
    const int b0_end = (int) ((int64_t) (b0 + 1) * total_iters / nblocks);
    if (b0_end >= tile_end_iter) {
        return;
    }

    const int tm      = tile_id % ntm;
    const int bn_base = (tile_id / ntm) * BN;

    float * D;
    int     M;
    int     bm_base;
    int64_t d_col_stride;
    if constexpr (MULTI) {
        const int p = find_proj_for_tile(desc, tm);
        D            = desc.D[p];
        M            = desc.M[p];
        bm_base      = (tm - desc.tile_prefix[p]) * BM;
        d_col_stride = desc.d_col_stride[p];
    } else {
        D            = D_single;
        M            = M_single;
        bm_base      = tm * BM;
        d_col_stride = d_col_stride_single;
    }

    const int c_loc = blockIdx.y * 4 + (threadIdx.x >> 4);
    const int r_loc = (threadIdx.x & 15) * 4;
    const int gc    = bn_base + c_loc;
    const int gr    = bm_base + r_loc;
    if (gc >= N || gr >= M) {
        return;
    }

    const int idx = c_loc * BM + r_loc;
    const bool vec4_ok = (gr + 3 < M) && ((d_col_stride & 3) == 0) && ((((uintptr_t) D) & 15u) == 0u);
    if (vec4_ok) {
        float4 acc = *reinterpret_cast<const float4 *>(D + (int64_t) gc * d_col_stride + gr);
        for (int b = b0 + 1; b < nblocks; ++b) {
            const int b_start = (int) ((int64_t) b * total_iters / nblocks);
            if (b_start >= tile_end_iter) {
                break;
            }
            const float4 v = *reinterpret_cast<const float4 *>(tmp_fixup + (size_t) b * (BM * BN) + idx);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        *reinterpret_cast<float4 *>(D + (int64_t) gc * d_col_stride + gr) = acc;
    } else {
        for (int dr = 0; dr < 4 && (gr + dr) < M; ++dr) {
            float acc = D[(int64_t) gc * d_col_stride + gr + dr];
            for (int b = b0 + 1; b < nblocks; ++b) {
                const int b_start = (int) ((int64_t) b * total_iters / nblocks);
                if (b_start >= tile_end_iter) {
                    break;
                }
                acc += tmp_fixup[(size_t) b * (BM * BN) + idx + dr];
            }
            D[(int64_t) gc * d_col_stride + gr + dr] = acc;
        }
    }
}

template <int BN, bool MULTI>
static void launch_q4_k_fast_bn(
        ggml_backend_cuda_context & ctx,
        const char * X_bytes,
        const block_q8_1_mmq * Y,
        float * D,
        const int M,
        const int N,
        const int K_blocks256,
        const int64_t x_row_stride_bytes,
        const int64_t d_col_stride,
        const q4k_multi_desc & desc,
        cudaStream_t stream) {
    constexpr int BM = 64;
    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int ntm = MULTI ? desc.tile_prefix[desc.n_proj] : ((M + BM - 1) / BM);
    const int ntn = (N + BN - 1) / BN;
    const int total_tiles = ntm * ntn;
    const int total_iters = total_tiles * K_blocks256;
    const size_t smem = (size_t) (2 * BM + 2 * BN) * 144;

    const int target_blocks = 2 * nsm;
    const bool use_2d = (K_blocks256 <= 1) || (total_tiles >= 3 * nsm) || (total_tiles % target_blocks == 0);

    if (use_2d) {
        CUDA_SET_SHARED_MEMORY_LIMIT((q4_k_gemm_fast_kernel<BN, false, MULTI>), smem);
        q4_k_gemm_fast_kernel<BN, false, MULTI><<<dim3(ntm, ntn, 1), 128, smem, stream>>>(
            X_bytes, Y, D, nullptr, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc);
    } else {
        const int nblocks = std::min(target_blocks, std::min(total_iters, total_tiles * 12));
        ggml_cuda_pool_alloc<float> tmp_fixup(ctx.pool(), (size_t) nblocks * BM * BN);
        CUDA_SET_SHARED_MEMORY_LIMIT((q4_k_gemm_fast_kernel<BN, true, MULTI>), smem);
        q4_k_gemm_fast_kernel<BN, true, MULTI><<<dim3(nblocks, 1, 1), 128, smem, stream>>>(
            X_bytes, Y, D, tmp_fixup.get(), M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc);
        q4_k_gemm_fast_fixup_kernel<BN, MULTI><<<dim3(total_tiles, BN / 4, 1), 64, 0, stream>>>(
            tmp_fixup.get(), D, M, N, K_blocks256, d_col_stride, nblocks, desc);
    }
}

template <bool MULTI>
static void dispatch_q4_k_fast_by_n(
        ggml_backend_cuda_context & ctx,
        const char * X_bytes,
        const block_q8_1_mmq * Y,
        float * D,
        const int M,
        const int N,
        const int K_blocks256,
        const int64_t x_row_stride_bytes,
        const int64_t d_col_stride,
        const q4k_multi_desc & desc,
        cudaStream_t stream) {
    if (N <= 8) {
        launch_q4_k_fast_bn<8, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 16) {
        launch_q4_k_fast_bn<16, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 24) {
        launch_q4_k_fast_bn<24, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 32) {
        launch_q4_k_fast_bn<32, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 40) {
        launch_q4_k_fast_bn<40, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 48) {
        launch_q4_k_fast_bn<48, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 56) {
        launch_q4_k_fast_bn<56, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 64) {
        launch_q4_k_fast_bn<64, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 72) {
        launch_q4_k_fast_bn<72, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else if (N <= 80) {
        launch_q4_k_fast_bn<80, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    } else {
        launch_q4_k_fast_bn<64, MULTI>(ctx, X_bytes, Y, D, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, desc, stream);
    }
}

static bool q4_k_fast_hw_ok() {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
        ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    return ggml_cuda_info().devices[id].smpbo >= 45056;
}

static bool try_launch_q4_k_fast(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const char * src0_d,
        const void * src1_q8_1_ptr,
        float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11,
        int64_t ne02, int64_t ne12, int64_t ne03, int64_t ne13,
        int64_t d_col_stride,
        cudaStream_t stream) {
    if (!q4_k_fast_hw_ok()) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (ne02 != 1 || ne12 != 1 || ne03 != 1 || ne13 != 1) {
        return false;
    }
    if (ne00 < 256 || (ne00 % 256) != 0 || ne01 < 64 || ne11 < 5) {
        return false;
    }
    if (ne11 <= 8 && ne01 < 256) {
        return false;
    }
    const int64_t x_row_stride_bytes = (int64_t) src0->nb[1];
    if ((x_row_stride_bytes & 15) != 0 || (((uintptr_t) src0_d) & 15u) != 0u || (((uintptr_t) src1_q8_1_ptr) & 15u) != 0u) {
        return false;
    }

    const block_q8_1_mmq * Y = reinterpret_cast<const block_q8_1_mmq *>(src1_q8_1_ptr);
    const q4k_multi_desc dummy{};
    dispatch_q4_k_fast_by_n<false>(
        ctx, src0_d, Y, dst_d, (int) ne01, (int) ne11, (int) (ne00 / 256),
        x_row_stride_bytes, d_col_stride, dummy, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool try_launch_q4_k_fast_multi(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        const int n_proj,
        const void * src1_q8_1_ptr,
        const int64_t ne00,
        const int64_t ne11,
        cudaStream_t stream) {
    if (!q4_k_fast_hw_ok() || n_proj < 2 || n_proj > 4) {
        return false;
    }
    if (ne00 < 256 || (ne00 % 256) != 0 || ne11 < 5 || (((uintptr_t) src1_q8_1_ptr) & 15u) != 0u) {
        return false;
    }

    q4k_multi_desc desc{};
    desc.n_proj = n_proj;
    desc.tile_prefix[0] = 0;
    for (int p = 0; p < n_proj; ++p) {
        const ggml_tensor * w = dsts[p]->src[0];
        const char * x_ptr = (const char *) w->data;
        const int64_t x_stride = (int64_t) w->nb[1];
        if (w->type != GGML_TYPE_Q4_K || w->ne[0] != ne00 || w->ne[1] < 64 ||
            w->ne[2] != 1 || w->ne[3] != 1 || (x_stride & 15) != 0 || (((uintptr_t) x_ptr) & 15u) != 0u) {
            return false;
        }
        desc.X[p] = x_ptr;
        desc.D[p] = (float *) dsts[p]->data;
        desc.M[p] = (int) w->ne[1];
        desc.x_row_stride_bytes[p] = x_stride;
        desc.d_col_stride[p] = (int64_t) (dsts[p]->nb[1] / sizeof(float));
        desc.tile_prefix[p + 1] = desc.tile_prefix[p] + (desc.M[p] + 63) / 64;
    }

    const block_q8_1_mmq * Y = reinterpret_cast<const block_q8_1_mmq *>(src1_q8_1_ptr);
    dispatch_q4_k_fast_by_n<true>(
        ctx, nullptr, Y, nullptr, 0, (int) ne11, (int) (ne00 / 256), 0, 0, desc, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ggml_cuda_q4_k_fast

#else

namespace ggml_cuda_q4_k_fast {
static bool try_launch_q4_k_fast(
        ggml_backend_cuda_context &, const ggml_tensor *, const char *, const void *, float *,
        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) {
    return false;
}
static bool try_launch_q4_k_fast_multi(
        ggml_backend_cuda_context &, ggml_tensor * const *, int, const void *, int64_t, int64_t, cudaStream_t) {
    return false;
}
} // namespace ggml_cuda_q4_k_fast

#endif
