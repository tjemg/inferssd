#pragma once

#include "common.cuh"

// Fused 2-tap grouped depthwise convolution for DFlash2 build_dflash2_conv():
// Replaces ~22 graph nodes (~11 kernels: fill, concat, 4x mul, 2x cpy, 3x add) per call
// with a single coalesced F32 kernel.
// Block-strided in-place-safe 2-tap grouped depthwise conv:
// Each thread owns (blk, h) and scans pos = 0..block_size-1 carrying prev_v in a register.
// Reads hidden once (2x fewer DRAM reads), reads base0/base1 once per block, and is 100% safe when dst == hidden!
static __global__ void dflash2_conv2_f32_kernel(
        const float * hidden,               // [hidden_size, n_tokens] contiguous (may alias dst)
        const float * __restrict__ dyn0,    // dynamic + off_c0, stride dyn_tok_stride floats per token
        const float * __restrict__ dyn1,    // dynamic + off_c1, stride dyn_tok_stride floats per token
        const float * __restrict__ base0,   // [hidden_size]
        const float * __restrict__ base1,   // [hidden_size]
        float * dst,                        // [hidden_size, n_tokens] contiguous
        const int hidden_size,
        const int block_size,
        const int group_size,
        const int dyn_tok_stride) {
    const int blk = blockIdx.x;
    const int h   = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= hidden_size) {
        return;
    }
    const int grp = h / group_size;
    const float b0 = base0[h];
    const float b1 = base1[h];
    const int tok0 = blk * block_size;

    float prev_v = 0.0f;
    for (int pos = 0; pos < block_size; ++pos) {
        const int tok = tok0 + pos;
        const float cur_v = hidden[(size_t) tok * hidden_size + h];
        float acc = cur_v * (b0 + dyn0[(size_t) tok * dyn_tok_stride + grp]);
        if (pos > 0) {
            acc += prev_v * (b1 + dyn1[(size_t) tok * dyn_tok_stride + grp]);
        }
        prev_v = cur_v;
        dst[(size_t) tok * hidden_size + h] = acc;
    }
}

static bool ggml_cuda_try_fuse_dflash2_conv(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int i,
        int & fused_end_idx) {
    // Pattern starts at term_base0 = MUL(values0, base_t0) and ends at result = ADD(term0, term1).
    // Walk forward up to 28 nodes (allowing intermediate VIEW/RESHAPE nodes) to locate the exact
    // 11 compute ops emitted by build_dflash2_conv() for n_taps == 2.
    const ggml_tensor * n0 = cgraph->nodes[i];
    if (n0->op != GGML_OP_MUL || n0->type != GGML_TYPE_F32 ||
        n0->src[0]->type != GGML_TYPE_F32 || n0->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t hidden_size = n0->ne[0];
    const int64_t n_tokens    = n0->ne[1];
    if (hidden_size <= 0 || n_tokens <= 1 || n0->ne[2] != 1 || n0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(n0) || !ggml_is_contiguous(n0->src[0]) || !ggml_is_contiguous(n0->src[1])) {
        return false;
    }
    if (n0->src[1]->ne[0] != hidden_size || n0->src[1]->ne[1] != 1) {
        return false;
    }

    // Collect the next 11 non-view compute ops in order:
    //  0: term_base0 (MUL)
    //  1: coeff_t0   (CONT)
    //  2: mul_dyn0   (MUL)
    //  3: term0      (ADD)
    //  4: zeros      (FILL == 0.0f)
    //  5: values1    (CONCAT dim=1)
    //  6: term_base1 (MUL)
    //  7: coeff_t1   (CONT)
    //  8: mul_dyn1   (MUL)
    //  9: term1      (ADD)
    // 10: result     (ADD)
    static constexpr ggml_op kOps[11] = {
        GGML_OP_MUL, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
        GGML_OP_FILL, GGML_OP_CONCAT,
        GGML_OP_MUL, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
        GGML_OP_ADD
    };
    const ggml_tensor * ops[11] = {};
    int op_idx = 0;
    int j = i;
    for (; j < cgraph->n_nodes && j < i + 32 && op_idx < 11; ++j) {
        const ggml_tensor * cur = cgraph->nodes[j];
        if (cur->op == GGML_OP_VIEW || cur->op == GGML_OP_RESHAPE) {
            continue;
        }
        if (cur->op != kOps[op_idx]) {
            return false;
        }
        ops[op_idx++] = cur;
        if (op_idx == 11) {
            break;
        }
    }
    if (op_idx != 11) {
        return false;
    }
    const int end_idx = j;

    auto unwrap_view = [](const ggml_tensor * t) -> const ggml_tensor * {
        while (t && (t->op == GGML_OP_RESHAPE)) {
            t = t->src[0];
        }
        return t;
    };

    const ggml_tensor * term_base0 = ops[0];
    const ggml_tensor * coeff_t0   = ops[1];
    const ggml_tensor * mul_dyn0   = ops[2];
    const ggml_tensor * term0      = ops[3];
    const ggml_tensor * zeros      = ops[4];
    const ggml_tensor * values1    = ops[5];
    const ggml_tensor * term_base1 = ops[6];
    const ggml_tensor * coeff_t1   = ops[7];
    const ggml_tensor * mul_dyn1   = ops[8];
    const ggml_tensor * term1      = ops[9];
    const ggml_tensor * result     = ops[10];

    // Verify ADD chain
    if (term0->src[0] != term_base0 || unwrap_view(term0->src[1]) != mul_dyn0) { return false; }
    if (term1->src[0] != term_base1 || unwrap_view(term1->src[1]) != mul_dyn1) { return false; }
    if (result->src[0] != term0 || result->src[1] != term1) { return false; }
    if (!ggml_is_contiguous(result) || result->type != GGML_TYPE_F32 ||
        result->ne[0] != hidden_size || result->ne[1] != n_tokens) { return false; }

    // Verify FILL(0.0f) and CONCAT(zeros, previous, dim=1)
    float fill_val = 1.0f;
    memcpy(&fill_val, zeros->op_params, sizeof(float));
    if (fill_val != 0.0f || zeros->type != GGML_TYPE_F32) { return false; }
    if (ggml_get_op_params_i32(values1, 0) != 1) { return false; }
    if (values1->src[0] != zeros) { return false; }
    const ggml_tensor * previous = values1->src[1];
    if (previous->op != GGML_OP_VIEW || zeros->ne[0] != hidden_size || zeros->ne[1] != 1) { return false; }
    const int64_t block_size = previous->ne[1] + 1;
    const int64_t n_blocks   = previous->ne[2];
    if (block_size <= 1 || n_blocks <= 0 || block_size * n_blocks != n_tokens) { return false; }

    // Verify hidden buffer matches between tap 0 (term_base0->src[0]) and tap 1 (previous)
    const ggml_tensor * hidden0 = term_base0->src[0];
    if (previous->data != hidden0->data) { return false; }
    if (previous->nb[0] != sizeof(float) ||
        previous->nb[1] != (size_t) hidden_size * sizeof(float) ||
        previous->nb[2] != (size_t) hidden_size * block_size * sizeof(float)) { return false; }

    // Verify tap 1 MUL inputs come from values1
    if (unwrap_view(term_base1->src[0]) != values1) { return false; }
    if (term_base1->src[1]->ne[0] != hidden_size || term_base1->src[1]->ne[1] != 1 ||
        !ggml_is_contiguous(term_base1->src[1]) || term_base1->src[1]->type != GGML_TYPE_F32) { return false; }

    // Verify grouped dynamic MULs
    if (unwrap_view(mul_dyn0->src[0]) != unwrap_view(term_base0->src[0])) { return false; }
    if (unwrap_view(mul_dyn0->src[1]) != coeff_t0) { return false; }
    if (unwrap_view(mul_dyn1->src[0]) != values1) { return false; }
    if (unwrap_view(mul_dyn1->src[1]) != coeff_t1) { return false; }

    const int64_t group_size = mul_dyn0->ne[0];
    const int64_t n_groups   = mul_dyn0->ne[1];
    if (group_size <= 0 || n_groups <= 0 || group_size * n_groups != hidden_size || mul_dyn0->ne[2] != n_tokens) {
        return false;
    }
    if (mul_dyn1->ne[0] != group_size || mul_dyn1->ne[1] != n_groups || mul_dyn1->ne[2] != n_tokens) {
        return false;
    }

    // Verify coeff_t0 & coeff_t1 are CONT of VIEW [n_groups, 1, n_tokens] over F32 dynamic
    const ggml_tensor * cv0 = coeff_t0->src[0];
    const ggml_tensor * cv1 = coeff_t1->src[0];
    if (cv0->op != GGML_OP_VIEW || cv1->op != GGML_OP_VIEW ||
        cv0->type != GGML_TYPE_F32 || cv1->type != GGML_TYPE_F32) { return false; }
    if (cv0->ne[0] != n_groups || cv0->ne[1] != 1 || cv0->ne[2] != n_tokens || cv0->nb[0] != sizeof(float)) { return false; }
    if (cv1->ne[0] != n_groups || cv1->ne[1] != 1 || cv1->ne[2] != n_tokens || cv1->nb[0] != sizeof(float)) { return false; }
    if (cv0->nb[2] != cv1->nb[2] || (cv0->nb[2] % sizeof(float)) != 0) { return false; }

    // Verify no node inside [i, end_idx - 1] is consumed outside [i, end_idx]
    for (int k = end_idx + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * later = cgraph->nodes[k];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!later->src[s]) { break; }
            for (int m = i; m < end_idx; ++m) {
                if (later->src[s] == cgraph->nodes[m]) {
                    return false;
                }
            }
        }
    }

    auto overlaps_range = [](const void * a, size_t sa, const void * b, size_t sb) -> bool {
        const uintptr_t a0 = (uintptr_t) a, a1 = a0 + sa;
        const uintptr_t b0 = (uintptr_t) b, b1 = b0 + sb;
        return a0 < b1 && b0 < a1;
    };
    const size_t res_bytes = (size_t) hidden_size * (size_t) n_tokens * sizeof(float);
    const size_t dyn_span  = (size_t) (n_tokens - 1) * cv0->nb[2] + (size_t) n_groups * sizeof(float);
    const size_t base_bytes = (size_t) hidden_size * sizeof(float);
    if (overlaps_range(result->data, res_bytes, cv0->data, dyn_span) ||
        overlaps_range(result->data, res_bytes, cv1->data, dyn_span) ||
        overlaps_range(result->data, res_bytes, term_base0->src[1]->data, base_bytes) ||
        overlaps_range(result->data, res_bytes, term_base1->src[1]->data, base_bytes)) {
        return false;
    }
    if (result->data != hidden0->data && overlaps_range(result->data, res_bytes, hidden0->data, res_bytes)) {
        return false;
    }

    const int dyn_tok_stride = (int) (cv0->nb[2] / sizeof(float));
    const dim3 grid((unsigned int) n_blocks, (unsigned int) ((hidden_size + 255) / 256), 1);
    dflash2_conv2_f32_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) hidden0->data,
        (const float *) cv0->data,
        (const float *) cv1->data,
        (const float *) term_base0->src[1]->data,
        (const float *) term_base1->src[1]->data,
        (float *) result->data,
        (int) hidden_size,
        (int) block_size,
        (int) group_size,
        dyn_tok_stride);

    fused_end_idx = end_idx;
    return true;
}
