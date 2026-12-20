#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/linear/kernels/nvfp4/nvfp4_operands.h"

namespace ninfer::ops::detail {

// One warp owns all K for a 16-row by 8/16-column tile. In particular the
// reduction order is identical to the wider BF16 MMA projection. Splitting K
// between warps or using a SIMT dot for column count 1 would lose this property.
template <int K, int Columns, int Stages>
__global__ __launch_bounds__(32, 4) void nvfp4_a16_warp_kernel(Nvfp4A16Operands p,
                                                               __nv_bfloat16* output) {
    constexpr int block_k = 128, tiles = K / block_k;
    static_assert(K % block_k == 0 && tiles >= Stages);
    static_assert(Columns == 8 || Columns == 16);

    struct alignas(16) Stage {
        std::uint8_t codes[16][block_k / 2];
        std::uint8_t scales[16][block_k / 16];
        __nv_bfloat16 tokens[Columns][block_k];
    };

    __shared__ Stage storage[Stages];

    const int lane = threadIdx.x, gid = lane / 4, lid = lane % 4;
    const int row    = blockIdx.x * 16;
    const auto stage = [&](int slot, int tile) {
        auto& buffer = storage[slot];
// Four lanes load one 64-byte weight row. Swizzle its four segments
// to keep the subsequent byte loads on separate shared-memory banks.
#pragma unroll
        for (int j = 0; j < 16; j += 8) {
            const int r      = gid + j;
            const auto* from = p.codes + (row + r) * (K / 2) + tile * (block_k / 2) + lid * 16;
            common::cp_async<16, Cache::cg>(buffer.codes[r] + (lid ^ (r & 3)) * 16, from);
        }
        const int r = lane / 2, offset = (lane % 2) * 4;
        common::cp_async<4>(buffer.scales[r] + offset,
                            p.scales +
                                common::nvfp4_scale_byte_offset(row + r, tile * 8 + offset, K));
#pragma unroll
        for (int i = 0; i < Columns; i += 2) {
            const int t = i + lane / 16, off = (lane % 16) * 8;
            auto* to        = buffer.tokens[t] + common::swizzle_xor_64(t, off);
            const bool live = t < p.tokens;
            common::cp_async_zfill<16, Cache::ca>(
                to, p.x + (live ? t * K : 0) + tile * block_k + off, live ? 16 : 0);
        }
        common::cp_commit();
    };

    float acc[Columns / 8][4]{};
#pragma unroll
    for (int i = 0; i < Stages - 1; ++i) stage(i, i);

#pragma unroll 2
    for (int i = 0; i < tiles; ++i) {
        const int next = i + Stages - 1;
        if (next < tiles)
            stage(next % Stages, next);
        else
            common::cp_commit(); // Maintain the wait distance while draining.
        common::cp_wait<Stages - 1>();
        __syncwarp();
        const auto& buffer = storage[i % Stages];
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            unsigned a[4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r          = gid + 8 * j;
                const unsigned scale = buffer.scales[r][idx];
                const auto sf        = common::fp8_e4m3x2_to_bf16x2_bits(scale | (scale << 8));
                const int byte       = ((idx * 8) ^ ((r & 3) * 16)) + lid;
                a[j]                 = common::nvfp4_pair_bf16_scaled(buffer.codes[r][byte], sf);
                a[j + 2] = common::nvfp4_pair_bf16_scaled(buffer.codes[r][byte + 4], sf);
            }
#pragma unroll
            for (int t = 0; t < Columns / 8; ++t) {
                unsigned b0, b1;
                const int token = t * 8 + lane % 8;
                const int off   = common::swizzle_xor_64(token, idx * 16 + (lane / 8 % 2) * 8);
                common::ldmatrix_x2(b0, b1, common::smem_addr(&buffer.tokens[token][off]));
                auto* v = acc[t];
                common::mma_bf16(v[0], v[1], v[2], v[3], a[0], a[1], a[2], a[3], b0, b1);
            }
        }
        __syncwarp(); // All lanes have finished reading this slot before the next refill.
    }

#pragma unroll
    for (int t = 0; t < Columns / 8; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int token = 8 * t + 2 * lid + (j % 2);
            if (token < p.tokens) {
                output[token * p.rows + row + gid + (j / 2) * 8] =
                    __float2bfloat16(acc[t][j] * p.alpha);
            }
        }
    }
}

} // namespace ninfer::ops::detail
