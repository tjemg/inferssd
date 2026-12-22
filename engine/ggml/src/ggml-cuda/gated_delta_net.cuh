#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_gated_delta_net_fused(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * dst,
    ggml_tensor * s_prev_q8,
    ggml_tensor * state_dst);

struct ggml_cuda_gdn_replay_params {
    int32_t n_layers;
    int32_t n_seqs_replay;
    const int32_t * h_cell_ids;
    const int32_t * h_k_steps;
    int32_t n_rs_seq;
    int32_t S_v;
    int32_t H_v;
    int32_t H_k;
    int32_t conv_cols;
    int32_t conv_channels;
    int32_t s_prev_f16;
    float * const * h_s_live;
    const void * const * h_s_prev;
    const void * const * h_kv_buf;
    const float * const * h_gb_buf;
    float * const * h_r_live;
    const float * const * h_r_prev;
    const void * const * h_rx_buf;
    int32_t n_tiny_tensors;
    int32_t tiny_plane_stride;
    const uint32_t * h_tiny_planes;
    void * const * h_tiny_ptrs;
    const size_t * h_tiny_row_bytes;
    int32_t sync;
};

bool ggml_cuda_gdn_replay_layers(int device, const ggml_cuda_gdn_replay_params * p);
void ggml_cuda_gdn_replay_register_stream(int device, cudaStream_t stream);
void ggml_cuda_gdn_replay_unregister_stream(int device, cudaStream_t stream);
void ggml_cuda_gdn_replay_wait_stream(int device, cudaStream_t stream);
void ggml_cuda_gdn_replay_sync_host(int device);
void ggml_cuda_gdn_replay_sync_if_overlaps(int device, const void * ptr, size_t size);
void ggml_cuda_gdn_replay_sync_stream(int device, cudaStream_t stream);
