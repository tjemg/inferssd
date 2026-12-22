#pragma once

#include "common.cuh"

// High-occupancy 2-stage cp.async TF32 Split-K GEMM for small-M F32xF32 GEMMs (e.g. MoE routers [256, 80, 2048])
// where cuBLAS launches too few CTAs (e.g. grid=(8,1,4)=32 CTAs on 82 SMs).

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define MMF_ROUTER_TF32_AVAILABLE 1
#endif

static __device__ __forceinline__ void rtf32_cp_async_16(void * s, const void * g) {
#if defined(MMF_ROUTER_TF32_AVAILABLE)
    uint32_t addr = __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(g));
#endif
}
static __device__ __forceinline__ void rtf32_cp_async_commit() {
#if defined(MMF_ROUTER_TF32_AVAILABLE)
    asm volatile("cp.async.commit_group;\n");
#endif
}
template <int N>
static __device__ __forceinline__ void rtf32_cp_async_wait() {
#if defined(MMF_ROUTER_TF32_AVAILABLE)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
static __device__ __forceinline__ uint32_t rtf32_cvt(float f) {
#if defined(MMF_ROUTER_TF32_AVAILABLE)
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
#else
    return 0u;
#endif
}
static __device__ __forceinline__ void rtf32_mma_m16n8k8(float * d, const uint32_t * a, const uint32_t * b, const float * c) {
#if defined(MMF_ROUTER_TF32_AVAILABLE)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#endif
}

template <int BN_PAD>
__global__ __launch_bounds__(64, 4)
void mmf_router_tf32_splitk_kernel(
        const float * __restrict__ A,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K, const int sk) {
#if defined(MMF_ROUTER_TF32_AVAILABLE)
    constexpr int BM = 32;
    constexpr int BK = 32;
    constexpr int STR = 36;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int m0 = blockIdx.x * BM;
    const int ks = blockIdx.y;
    const int k_blocks = K / BK;
    const int kb0 = (ks * k_blocks) / sk;
    const int kb1 = ((ks + 1) * k_blocks) / sk;
    if (kb0 >= kb1) {
        return;
    }

    __shared__ float sA[2][BM][STR];
    __shared__ float sB[2][BN_PAD][STR];

    float acc[BN_PAD / 8][4];
    #pragma unroll
    for (int nb = 0; nb < BN_PAD / 8; ++nb) {
        acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    }

    auto issue_load = [&](int kb, int st) {
        const int k_off = kb * BK;
        #pragma unroll
        for (int v = tid; v < BM * (BK / 4); v += 64) {
            const int r = v >> 3;
            const int c4 = v & 7;
            rtf32_cp_async_16(&sA[st][r][c4 * 4], A + (size_t) (m0 + r) * K + k_off + c4 * 4);
        }
        #pragma unroll
        for (int v = tid; v < BN_PAD * (BK / 4); v += 64) {
            const int r = v >> 3;
            const int c4 = v & 7;
            const int rr = r < N ? r : (N - 1);
            rtf32_cp_async_16(&sB[st][r][c4 * 4], B + (size_t) rr * K + k_off + c4 * 4);
        }
        rtf32_cp_async_commit();
    };

    issue_load(kb0, 0);
    int st = 0;
    for (int kb = kb0; kb < kb1; ++kb) {
        if (kb + 1 < kb1) {
            issue_load(kb + 1, st ^ 1);
            rtf32_cp_async_wait<1>();
        } else {
            rtf32_cp_async_wait<0>();
        }
        __syncthreads();

        const int r0 = warp * 16 + grp;
        const int r1 = r0 + 8;

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            const uint32_t a[4] = {
                rtf32_cvt(sA[st][r0][kk + t4]),
                rtf32_cvt(sA[st][r1][kk + t4]),
                rtf32_cvt(sA[st][r0][kk + 4 + t4]),
                rtf32_cvt(sA[st][r1][kk + 4 + t4])
            };
            #pragma unroll
            for (int nb = 0; nb < BN_PAD / 8; ++nb) {
                const int col = nb * 8 + grp;
                const uint32_t b[2] = {
                    rtf32_cvt(sB[st][col][kk + t4]),
                    rtf32_cvt(sB[st][col][kk + 4 + t4])
                };
                rtf32_mma_m16n8k8(acc[nb], a, b, acc[nb]);
            }
        }
        st ^= 1;
        __syncthreads();
    }

    const int gr0 = m0 + warp * 16 + grp;
    const int gr1 = gr0 + 8;
    #pragma unroll
    for (int nb = 0; nb < BN_PAD / 8; ++nb) {
        const int c0 = nb * 8 + 2 * t4 + 0;
        const int c1 = c0 + 1;
        if (c0 < N) {
            atomicAdd(&C[(size_t) c0 * M + gr0], acc[nb][0]);
            atomicAdd(&C[(size_t) c0 * M + gr1], acc[nb][2]);
        }
        if (c1 < N) {
            atomicAdd(&C[(size_t) c1 * M + gr0], acc[nb][1]);
            atomicAdd(&C[(size_t) c1 * M + gr1], acc[nb][3]);
        }
    }
#endif
}

static bool ggml_cuda_try_router_tf32_splitk(
        const float * A, const float * B, float * C,
        int64_t M, int64_t N, int64_t K, int64_t ldc,
        int cc, int nsm, cudaStream_t stream) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (ldc != M || M < 64 || M > 512 || (M % 32) != 0 || K < 1024 || (K % 64) != 0 || N < 33 || N > 80) {
        return false;
    }
    if ((((uintptr_t) A) & 15u) != 0 || (((uintptr_t) B) & 15u) != 0) {
        return false;
    }
    const int n_m = (int) (M / 32);
    const int k_blocks = (int) (K / 32);
    int sk = (nsm * 2 + n_m - 1) / n_m;
    if (sk > 16) { sk = 16; }
    if (sk > k_blocks) { sk = k_blocks; }
    if (sk < 2) { return false; }

    CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) M * (size_t) N * sizeof(float), stream));
    const dim3 grid(n_m, sk, 1);
    if (N <= 48) {
        mmf_router_tf32_splitk_kernel<48><<<grid, 64, 0, stream>>>(A, B, C, (int) M, (int) N, (int) K, sk);
    } else if (N <= 64) {
        mmf_router_tf32_splitk_kernel<64><<<grid, 64, 0, stream>>>(A, B, C, (int) M, (int) N, (int) K, sk);
    } else {
        mmf_router_tf32_splitk_kernel<80><<<grid, 64, 0, stream>>>(A, B, C, (int) M, (int) N, (int) K, sk);
    }
    return true;
}
