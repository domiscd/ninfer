#include "ops/linear_attention/gated_delta_net/replay/launch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/linear_attention/gated_delta_net/replay/record_io.cuh"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/host/operands.h"
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net {
namespace {
template <int Capacity>
struct alignas(16) RecordWindow {
    union {
        struct {
            __nv_bfloat16 key[Capacity][kStateDim];
            __nv_bfloat16 query[Capacity][kStateDim];
        } raw;
        struct {
            float key[Capacity][kStateDim];
            float query[Capacity][kStateDim];
        } norm;
    } qk;
    __nv_bfloat16 value[Capacity][kBlockDv];
    float delta[Capacity][kBlockDv];
    __nv_bfloat16 out[Capacity][kBlockDv];
    float gate[Capacity];
    float beta[Capacity];
    float alpha[Capacity];
};

// Stage the represented inputs while streaming state (ld.global.cs), cooperatively normalize
// Q/K once per CTA across the 4 warps, execute bit-exact interleaved 4-row butterfly transitions
// matching one-token decode (PR #59), and flush coalesced float4/uint4 records and outputs.
template <bool Masked, int Capacity, class StateT>
__global__ __launch_bounds__(128, 4) void record_window_kernel(RecordAccess<Masked, StateT> access) {
    static_assert(Capacity % kNumWarps == 0);
    constexpr int kNormSlots = Capacity / kNumWarps;
    __shared__ RecordWindow<Capacity> window;
    const auto coord       = access.coordinates();
    const int tid          = coord.warp * 32 + coord.lane;
    const int dv_tile_base = coord.state_tile * kBlockDv;
    const int valid        = access.active_columns(coord);
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    if (!Masked || valid > 0) {
        // Hoist streaming read-only initial_state fetch above PDL wait to overlap 60 MiB/row
        // state DRAM latency behind input_conv/gdn_control.
        load_state_tile_streaming(state, access.state_read_base(coord), coord);
    }
    pdl::wait_for_dependencies();
    if constexpr (Masked) {
        if (!valid) {
            for (int idx = tid; idx < access.width * 2; idx += 128) {
                const int tok = idx >> 1;
                const int vec = idx & 1;
                common::store_vec(access.output_ptr(coord, tok) + dv_tile_base + vec * 8,
                                  make_uint4(0u, 0u, 0u, 0u));
            }
            if (tid == 0) pdl::trigger_dependents();
            return;
        }
    }

    for (int i = tid; i < valid * (kStateDim / 8); i += 128) {
        const int token  = i / (kStateDim / 8);
        const int column = (i % (kStateDim / 8)) * 8;
        common::cp_async<16, Cache::ca>(&window.qk.raw.key[token][column],
                                        access.key_ptr(coord, token) + column);
        common::cp_async<16, Cache::ca>(&window.qk.raw.query[token][column],
                                        access.query_ptr(coord, token) + column);
    }
    for (int i = tid; i < valid * (kBlockDv / 8); i += 128) {
        const int token  = i >> 1;
        const int column = (i & 1) * 8;
        common::cp_async<16, Cache::ca>(&window.value[token][column],
                                        access.value_ptr(coord, token) + dv_tile_base + column);
    }
    if (tid < valid) {
        const auto gate  = access.load_gate(coord, tid);
        window.gate[tid] = gate.g;
        window.beta[tid] = gate.beta;
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();

    // Cooperative CTA Q/K pre-normalization: stage each warp's raw BF16 tokens in registers,
    // sync, then write exact normalized FP32 Q/K in place into the union while publishing records.
    common::Bf16x4Pack raw_k[kNormSlots];
    common::Bf16x4Pack raw_q[kNormSlots];
#pragma unroll
    for (int slot = 0; slot < kNormSlots; ++slot) {
        const int t = slot * kNumWarps + coord.warp;
        if (t < valid) {
            raw_k[slot] =
                common::load_vec<common::Bf16x4Pack>(&window.qk.raw.key[t][coord.dqk_base]);
            raw_q[slot] =
                common::load_vec<common::Bf16x4Pack>(&window.qk.raw.query[t][coord.dqk_base]);
        }
    }
    if (tid < valid) {
        const float a     = expf(window.gate[tid]);
        window.alpha[tid] = a;
        if (coord.state_tile == 0) {
            access.alpha_record[access.column(coord, tid) * access.heads.H_v + coord.value_head] =
                a;
        }
    }
    __syncthreads();

    const bool write_key =
        coord.state_tile == 0 &&
        (static_cast<int>(coord.value_head) % access.heads.group_size() == 0);
#pragma unroll
    for (int slot = 0; slot < kNormSlots; ++slot) {
        const int t = slot * kNumWarps + coord.warp;
        if (t < valid) {
            if (write_key) {
                __nv_bfloat16* dst =
                    access.key_record +
                    (access.column(coord, t) * access.heads.H_qk + coord.qk_head) * kStateDim;
                common::store_vec(dst + coord.dqk_base, raw_k[slot]);
            }
            float kv[kQkPerLane];
            const float2 klo = common::bf16x2_to_float2(raw_k[slot].pair[0]);
            const float2 khi = common::bf16x2_to_float2(raw_k[slot].pair[1]);
            kv[0]            = klo.x;
            kv[1]            = klo.y;
            kv[2]            = khi.x;
            kv[3]            = khi.y;
            normalize_qk_lane<true>(kv, coord.lane);
            common::store_vec(&window.qk.norm.key[t][coord.dqk_base],
                              make_float4(kv[0], kv[1], kv[2], kv[3]));

            float qv[kQkPerLane];
            const float2 qlo = common::bf16x2_to_float2(raw_q[slot].pair[0]);
            const float2 qhi = common::bf16x2_to_float2(raw_q[slot].pair[1]);
            qv[0]            = qlo.x;
            qv[1]            = qlo.y;
            qv[2]            = qhi.x;
            qv[3]            = qhi.y;
            normalize_qk_lane<true>(qv, coord.lane);
            common::store_vec(&window.qk.norm.query[t][coord.dqk_base],
                              make_float4(qv[0], qv[1], qv[2], qv[3]));
        }
    }
    __syncthreads();

    const int warp_dv = coord.warp * kDvPerWarp;
    for (int token = 0; token < valid; ++token) {
        const float4 kv   = common::load_vec<float4>(&window.qk.norm.key[token][coord.dqk_base]);
        const float4 qv   = common::load_vec<float4>(&window.qk.norm.query[token][coord.dqk_base]);
        const float alpha = window.alpha[token];
        const float beta  = window.beta[token];

        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        p0 += state[0][0] * kv.x;
        p1 += state[1][0] * kv.x;
        p2 += state[2][0] * kv.x;
        p3 += state[3][0] * kv.x;
        p0 += state[0][1] * kv.y;
        p1 += state[1][1] * kv.y;
        p2 += state[2][1] * kv.y;
        p3 += state[3][1] * kv.y;
        p0 += state[0][2] * kv.z;
        p1 += state[1][2] * kv.z;
        p2 += state[2][2] * kv.z;
        p3 += state[3][2] * kv.z;
        p0 += state[0][3] * kv.w;
        p1 += state[1][3] * kv.w;
        p2 += state[2][3] * kv.w;
        p3 += state[3][3] * kv.w;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            p0 += __shfl_xor_sync(common::kFullWarpMask, p0, offset, 32);
            p1 += __shfl_xor_sync(common::kFullWarpMask, p1, offset, 32);
            p2 += __shfl_xor_sync(common::kFullWarpMask, p2, offset, 32);
            p3 += __shfl_xor_sync(common::kFullWarpMask, p3, offset, 32);
        }

        const float d0 = beta * (__bfloat162float(window.value[token][warp_dv + 0]) - alpha * p0);
        const float d1 = beta * (__bfloat162float(window.value[token][warp_dv + 1]) - alpha * p1);
        const float d2 = beta * (__bfloat162float(window.value[token][warp_dv + 2]) - alpha * p2);
        const float d3 = beta * (__bfloat162float(window.value[token][warp_dv + 3]) - alpha * p3);
        if (coord.lane == 0) {
            window.delta[token][warp_dv + 0] = d0;
            window.delta[token][warp_dv + 1] = d1;
            window.delta[token][warp_dv + 2] = d2;
            window.delta[token][warp_dv + 3] = d3;
        }

        state[0][0] = fmaf(alpha, state[0][0], d0 * kv.x);
        state[0][1] = fmaf(alpha, state[0][1], d0 * kv.y);
        state[0][2] = fmaf(alpha, state[0][2], d0 * kv.z);
        state[0][3] = fmaf(alpha, state[0][3], d0 * kv.w);
        state[1][0] = fmaf(alpha, state[1][0], d1 * kv.x);
        state[1][1] = fmaf(alpha, state[1][1], d1 * kv.y);
        state[1][2] = fmaf(alpha, state[1][2], d1 * kv.z);
        state[1][3] = fmaf(alpha, state[1][3], d1 * kv.w);
        state[2][0] = fmaf(alpha, state[2][0], d2 * kv.x);
        state[2][1] = fmaf(alpha, state[2][1], d2 * kv.y);
        state[2][2] = fmaf(alpha, state[2][2], d2 * kv.z);
        state[2][3] = fmaf(alpha, state[2][3], d2 * kv.w);
        state[3][0] = fmaf(alpha, state[3][0], d3 * kv.x);
        state[3][1] = fmaf(alpha, state[3][1], d3 * kv.y);
        state[3][2] = fmaf(alpha, state[3][2], d3 * kv.z);
        state[3][3] = fmaf(alpha, state[3][3], d3 * kv.w);

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        o0 += state[0][0] * qv.x;
        o1 += state[1][0] * qv.x;
        o2 += state[2][0] * qv.x;
        o3 += state[3][0] * qv.x;
        o0 += state[0][1] * qv.y;
        o1 += state[1][1] * qv.y;
        o2 += state[2][1] * qv.y;
        o3 += state[3][1] * qv.y;
        o0 += state[0][2] * qv.z;
        o1 += state[1][2] * qv.z;
        o2 += state[2][2] * qv.z;
        o3 += state[3][2] * qv.z;
        o0 += state[0][3] * qv.w;
        o1 += state[1][3] * qv.w;
        o2 += state[2][3] * qv.w;
        o3 += state[3][3] * qv.w;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            o0 += __shfl_xor_sync(common::kFullWarpMask, o0, offset, 32);
            o1 += __shfl_xor_sync(common::kFullWarpMask, o1, offset, 32);
            o2 += __shfl_xor_sync(common::kFullWarpMask, o2, offset, 32);
            o3 += __shfl_xor_sync(common::kFullWarpMask, o3, offset, 32);
        }
        if (coord.lane == 0) {
            window.out[token][warp_dv + 0] = __float2bfloat16(o0 * access.scale);
            window.out[token][warp_dv + 1] = __float2bfloat16(o1 * access.scale);
            window.out[token][warp_dv + 2] = __float2bfloat16(o2 * access.scale);
            window.out[token][warp_dv + 3] = __float2bfloat16(o3 * access.scale);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < valid * 4; idx += 128) {
        const int tok = idx >> 2;
        const int vec = idx & 3;
        float* dst    = access.delta_record +
                     (access.column(coord, tok) * access.heads.H_v + coord.value_head) * kStateDim +
                     dv_tile_base + vec * 4;
        common::store_vec(dst, common::load_vec<float4>(&window.delta[tok][vec * 4]));
    }
    for (int idx = tid; idx < access.width * 2; idx += 128) {
        const int tok    = idx >> 1;
        const int vec    = idx & 1;
        const uint4 vals = (tok < valid) ? common::load_vec<uint4>(&window.out[tok][vec * 8])
                                         : make_uint4(0u, 0u, 0u, 0u);
        common::store_vec(access.output_ptr(coord, tok) + dv_tile_base + vec * 8, vals);
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <bool Masked, class StateT>
void launch_recurrent_record_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   ConstStateFieldView initial_state, const Tensor& valid_columns,
                                   const Tensor& key_record, const Tensor& delta_record,
                                   const Tensor& alpha_record, Tensor& out, cudaStream_t stream) {
    const auto heads = HeadMap::of(q.ne[1], v.ne[1]);
    dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(common::kWarpSize, kNumWarps, 1);
    RecordAccess<Masked, StateT> access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        common::operand::state_field_base<const StateT>(initial_state),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int64_t*>(initial_state.records.byte_offsets.data),
        static_cast<__nv_bfloat16*>(key_record.data),
        static_cast<float*>(delta_record.data),
        static_cast<float*>(alpha_record.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        q.ne[2],
        scale,
    };
    const auto alignment = reinterpret_cast<std::uintptr_t>(q.data) |
                           reinterpret_cast<std::uintptr_t>(k.data) |
                           reinterpret_cast<std::uintptr_t>(v.data) |
                           reinterpret_cast<std::uintptr_t>(delta_record.data) |
                           reinterpret_cast<std::uintptr_t>(out.data);
    for (std::int64_t begin = 0; begin < q.ne[3]; begin += 65535) {
        grid.y = static_cast<unsigned>(std::min<std::int64_t>(65535, q.ne[3] - begin));
        if (alignment % 16 != 0)
            recurrent_record_kernel<Masked, StateT, false><<<grid, block, 0, stream>>>(access);
        else if (begin == 0) {
            if (q.ne[2] <= 4)
                CUDA_CHECK(pdl::launch_dependent({grid, block, 0, stream},
                                                 record_window_kernel<Masked, 4, StateT>, access));
            else if (q.ne[2] <= 8)
                CUDA_CHECK(pdl::launch_dependent({grid, block, 0, stream},
                                                 record_window_kernel<Masked, 8, StateT>, access));
            else
                CUDA_CHECK(pdl::launch_dependent({grid, block, 0, stream},
                                                 record_window_kernel<Masked, 16, StateT>, access));
        } else if (q.ne[2] <= 4)
            record_window_kernel<Masked, 4, StateT><<<grid, block, 0, stream>>>(access);
        else if (q.ne[2] <= 8)
            record_window_kernel<Masked, 8, StateT><<<grid, block, 0, stream>>>(access);
        else
            record_window_kernel<Masked, 16, StateT><<<grid, block, 0, stream>>>(access);
        if (begin + grid.y < q.ne[3]) access.advance_rows(grid.y);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, ConstStateFieldView initial_state,
                             const Tensor& valid_columns, const Tensor& key_record,
                             const Tensor& delta_record, const Tensor& alpha_record, Tensor& out,
                             cudaStream_t stream) {
    const auto dispatch = [&]<class StateT>() {
        if (valid_columns.data == nullptr) {
            launch_recurrent_record_fixed<false, StateT>(q, k, v, g, beta, scale, initial_state,
                                                         valid_columns, key_record, delta_record,
                                                         alpha_record, out, stream);
        } else {
            launch_recurrent_record_fixed<true, StateT>(q, k, v, g, beta, scale, initial_state,
                                                        valid_columns, key_record, delta_record,
                                                        alpha_record, out, stream);
        }
    };
    if (initial_state.field.tensor.dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
}

} // namespace ninfer::ops::detail::gated_delta_net
