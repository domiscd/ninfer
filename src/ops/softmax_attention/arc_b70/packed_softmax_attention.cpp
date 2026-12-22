#include "ninfer/ops/softmax_attention.h"

#include "core/layout.h"
#include "core/sycl_interop.h"
#include "ops/softmax_attention/kernels/noncausal/operands.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;
namespace sycl_mat  = sycl::ext::oneapi::experimental::matrix;
namespace intel_mat = sycl::ext::intel::experimental::matrix;
namespace oneapi_ex = sycl::ext::oneapi::experimental;
namespace intel_ex  = sycl::ext::intel::experimental;

constexpr std::int32_t kTileBr = 64;
constexpr std::int32_t kTileBc = 64;
constexpr float kLog2E         = 1.4426950408889634074f;
constexpr float kNegInf        = -std::numeric_limits<float>::infinity();

template <typename KernelFn>
struct Sg16Grf256Kernel {
    KernelFn fn;
    auto get(oneapi_ex::properties_tag) const {
        return oneapi_ex::properties{oneapi_ex::sub_group_size<16>, intel_ex::grf_size<256>};
    }
    template <typename Item>
    void operator()(Item item) const {
        fn(item);
    }
};
template <typename KernelFn>
Sg16Grf256Kernel(KernelFn) -> Sg16Grf256Kernel<KernelFn>;

struct alignas(16) NoncausalTile {
    std::int32_t q0;
    std::int32_t begin;
    std::int32_t end;
    std::int32_t reserved;
};
static_assert(sizeof(NoncausalTile) == 16);

std::int32_t scratch_tiles(std::int32_t tokens, std::int32_t segments) {
    if (segments == 1) { return 0; }
    const std::int64_t tiles =
        (static_cast<std::int64_t>(tokens) + kTileBr - 1) / kTileBr + segments - 1LL;
    if (tiles > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("packed_softmax_attention: descriptor tile count exceeds int32");
    }
    return static_cast<std::int32_t>(tiles);
}

template <class Allocator>
Tensor allocate_workspace(Allocator& allocator, std::int32_t tokens, std::int32_t segments) {
    const std::int32_t tiles = scratch_tiles(tokens, segments);
    return tiles == 0 ? Tensor{} : allocator.alloc(DType::I32, {4, tiles});
}

inline std::uint16_t f32_to_bf16_bits(float value) noexcept {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

inline Bf16 f32_to_bf16_fast(float value) noexcept {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    u += 0x7fffu + ((u >> 16) & 1u);
    return sycl::bit_cast<Bf16>(static_cast<std::uint16_t>(u >> 16));
}

inline Bf16 f32_to_bf16(float value) noexcept {
    return sycl::bit_cast<Bf16>(f32_to_bf16_bits(value));
}

inline float bf16_to_f32(Bf16 value) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(sycl::bit_cast<std::uint16_t>(value))
                                 << 16);
}

struct PrepareTilesKernel {};

template <int D, int PaddedD, bool Aligned16, bool Compensate>
struct NoncausalFlashKernel {};

void launch_prepare_tiles(sycl::queue& q, const std::int32_t* cu_seqlens, std::int32_t segments,
                          NoncausalTile* tiles, std::int32_t max_tiles, std::int32_t tokens) {
    constexpr int kThreads = 256;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<PrepareTilesKernel>(
            sycl::nd_range<1>(sycl::range<1>(kThreads), sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = static_cast<int>(item.get_local_id(0));
                for (int tile = tid; tile < max_tiles; tile += kThreads) {
                    tiles[tile] = {-1, 0, 0, 0};
                }
                sycl::group_barrier(item.get_group());
                for (int seg = tid; seg < segments; seg += kThreads) {
                    const int begin = cu_seqlens[seg];
                    const int end   = cu_seqlens[seg + 1];
                    if (begin < 0 || end <= begin || end > tokens) { continue; }
                    int next = begin / kTileBr + seg;
                    for (int q0 = begin; q0 < end && next < max_tiles; q0 += kTileBr) {
                        tiles[next++] = {q0, begin, end, 0};
                    }
                }
            });
    });
}

// High-throughput Xe2 XMX FlashAttention for bidirectional Vision attention (D in {64, 72, 96}):
// - Br=64, Bc=64, 8 SG16s/WG (128 threads/WG), M=8 query rows per SG16 -> 4 WGs/Xe2-Core in
//   256-GRF mode, compact 12 KiB pure local_accessor<Bf16, 1> SLM (zero generic pointer casts!).
// - Q[8, PaddedD] stays permanently resident in GRF across all key blocks.
// - K[64, PaddedD] stages via coalesced uint4 loads into 64B-aligned VNNI layout (ext_intel_packed).
// - Full D=64/96 tiles load Q and V directly from global memory via Xe2 hardware 2D Block Load.
template <int D, int PaddedD, bool Aligned16, bool Compensate>
void launch_noncausal_flash(sycl::queue& queue, const Tensor& q, const Tensor& k, const Tensor& v,
                            const NoncausalTile* tiles, std::int32_t uniform_segment_length,
                            std::int32_t query_tiles, Tensor& out) {
    static_assert(D == 64 || D == 72 || D == 96);
    static_assert(PaddedD % 16 == 0 && PaddedD >= D);
    constexpr int kBr           = kTileBr; // 64 = 8 SG16s x 8 rows/SG
    constexpr int kBc           = kTileBc; // 64 = 4 sub-tiles of 16 keys
    constexpr int kSgs          = kBr / 8; // 8 SG16s
    constexpr int kThreads      = kSgs * 16; // 128 threads
    constexpr int kDTiles       = PaddedD / 16; // 4 (D=64), 5 (D=72), 6 (D=96)
    constexpr int kKTiles       = kBc / 16;     // 4
    constexpr int kKVnniStride  = 2 * kBc;      // 128 BF16s (256B, 64B-aligned for LSC block load!)
    constexpr int kVVnniStride  = 2 * PaddedD;
    constexpr bool kDirect2D    = Aligned16 && (D == PaddedD);
    constexpr float kScaleLog2E =
        (D == 64 ? 0.125f : D == 96 ? 0.10206207261596575f : 0.11785113019775792073f) * kLog2E;

    const auto* q_ptr          = static_cast<const Bf16*>(q.data);
    const auto* k_ptr          = static_cast<const Bf16*>(k.data);
    const auto* v_ptr          = static_cast<const Bf16*>(v.data);
    auto* out_ptr              = static_cast<Bf16*>(out.data);
    const std::int32_t tokens  = q.ne[2];
    const std::int32_t heads   = q.ne[1];
    const std::int64_t q_sh    = q.nb[1] / 2;
    const std::int64_t q_st    = q.nb[2] / 2;
    const std::int64_t k_sh    = k.nb[1] / 2;
    const std::int64_t k_st    = k.nb[2] / 2;
    const std::int64_t v_sh    = v.nb[1] / 2;
    const std::int64_t v_st    = v.nb[2] / 2;

    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<Bf16, 1> kv_slm(sycl::range<1>(kBc * PaddedD), h);
        sycl::local_accessor<Bf16, 1> p_slm(
            sycl::range<1>(kSgs * (Compensate ? 2 : 1) * 8 * 16), h);

        h.parallel_for<NoncausalFlashKernel<D, PaddedD, Aligned16, Compensate>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(heads),
                                             static_cast<std::size_t>(query_tiles) * kThreads),
                              sycl::range<2>(1, kThreads)),
            Sg16Grf256Kernel{[=](sycl::nd_item<2> item) {
                const int head     = static_cast<int>(item.get_group(0));
                const int tile_idx = static_cast<int>(item.get_group(1));
                const int tid      = static_cast<int>(item.get_local_id(1));
                auto sg            = item.get_sub_group();
                const int sg_id    = static_cast<int>(sg.get_group_linear_id());
                const int lane     = static_cast<int>(sg.get_local_linear_id());

                NoncausalTile tile;
                if (tiles != nullptr) {
                    tile = tiles[tile_idx];
                } else if (uniform_segment_length > 0) {
                    const int tiles_per_seg = (uniform_segment_length + kBr - 1) / kBr;
                    const int seg           = tile_idx / tiles_per_seg;
                    const int local_tile    = tile_idx - seg * tiles_per_seg;
                    const int begin         = seg * uniform_segment_length;
                    tile = {begin + local_tile * kBr, begin, begin + uniform_segment_length, 0};
                } else {
                    tile = {tile_idx * kBr, 0, tokens, 0};
                }
                if (tile.q0 < 0 || tile.q0 >= tile.end) { return; }

                auto kv_slm_ptr = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto p_slm_ptr  = p_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                                 sg_id * (Compensate ? 256 : 128);
                const Bf16 zero = sycl::bit_cast<Bf16>(static_cast<std::uint16_t>(0));

                auto stage_k_vnni = [&](int key0) {
                    if constexpr (Aligned16 && (D % 8 == 0)) {
                        constexpr int kVecs       = D / 8; // 8 (D=64), 9 (D=72), 12 (D=96)
                        constexpr int kTotalPairs = PaddedD / 2;
                        for (int kr = sg_id; kr < kBc; kr += kSgs) {
                            const bool in_r = (key0 + kr) < tile.end;
                            const Bf16* src =
                                k_ptr +
                                static_cast<std::int64_t>(in_r ? (key0 + kr) : key0) * k_st +
                                static_cast<std::int64_t>(head) * k_sh;
                            if (lane < kVecs) {
                                const sycl::uint4 vec =
                                    in_r ? *reinterpret_cast<const sycl::uint4*>(src + lane * 8)
                                         : sycl::uint4(0u);
                                const auto u16 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(vec);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const int p = lane * 4 + j;
                                    kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] =
                                        sycl::bit_cast<Bf16>(u16[2 * j + 0]);
                                    kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] =
                                        sycl::bit_cast<Bf16>(u16[2 * j + 1]);
                                }
                            } else if (lane * 4 < kTotalPairs) {
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const int p = lane * 4 + j;
                                    if (p < kTotalPairs) {
                                        kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] = zero;
                                        kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] = zero;
                                    }
                                }
                            }
                        }
                    } else {
                        constexpr int kPairs = PaddedD / 2;
                        const int total      = kBc * kPairs;
                        for (int idx = tid; idx < total; idx += kThreads) {
                            const int kr  = idx / kPairs;
                            const int p   = idx % kPairs;
                            const int d0  = 2 * p;
                            const bool ok = (key0 + kr) < tile.end && (d0 + 1) < D;
                            if (ok) {
                                const Bf16* src =
                                    k_ptr + static_cast<std::int64_t>(key0 + kr) * k_st +
                                    static_cast<std::int64_t>(head) * k_sh + d0;
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] = src[0];
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] = src[1];
                            } else {
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] = zero;
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] = zero;
                            }
                        }
                    }
                };

                auto stage_v_vnni = [&](int key0) {
                    constexpr int kHalfBc = kBc / 2;
                    const int total       = kHalfBc * PaddedD;
                    for (int idx = tid; idx < total; idx += kThreads) {
                        const int p  = idx / PaddedD;
                        const int d  = idx % PaddedD;
                        const int r0 = key0 + 2 * p;
                        const int r1 = r0 + 1;
                        const Bf16 v0 =
                            (r0 < tile.end && d < D)
                                ? v_ptr[static_cast<std::int64_t>(r0) * v_st +
                                        static_cast<std::int64_t>(head) * v_sh + d]
                                : zero;
                        const Bf16 v1 =
                            (r1 < tile.end && d < D)
                                ? v_ptr[static_cast<std::int64_t>(r1) * v_st +
                                        static_cast<std::int64_t>(head) * v_sh + d]
                                : zero;
                        kv_slm_ptr[p * kVVnniStride + 2 * d + 0] = v0;
                        kv_slm_ptr[p * kVVnniStride + 2 * d + 1] = v1;
                    }
                };

                const int sg_q0 = tile.q0 + sg_id * 8;

                // Keep Q permanently resident in 256-GRF registers (16-24 GRFs).
                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                       sycl_mat::layout::row_major>
                    q_frag[kDTiles];

                const bool q_direct = kDirect2D && (tile.q0 + kBr <= tile.end);
                if (q_direct) {
                    auto q_gptr =
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            q_ptr + static_cast<std::int64_t>(sg_q0) * q_st +
                            static_cast<std::int64_t>(head) * q_sh);
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        sycl_mat::joint_matrix_load(sg, q_frag[dt], q_gptr + dt * 16,
                                                    static_cast<std::size_t>(q_st));
                    }
                } else {
                    const int total = kBr * PaddedD;
                    for (int idx = tid; idx < total; idx += kThreads) {
                        const int r = idx / PaddedD;
                        const int d = idx % PaddedD;
                        kv_slm_ptr[idx] =
                            (tile.q0 + r < tile.end && d < D)
                                ? q_ptr[static_cast<std::int64_t>(tile.q0 + r) * q_st +
                                        static_cast<std::int64_t>(head) * q_sh + d]
                                : zero;
                    }
                    sycl::group_barrier(item.get_group());
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        sycl_mat::joint_matrix_load(
                            sg, q_frag[dt], kv_slm_ptr + (sg_id * 8) * PaddedD + dt * 16, PaddedD);
                    }
                    sycl::group_barrier(item.get_group());
                }

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, 8, 16,
                                       sycl_mat::layout::dynamic>
                    acc[kDTiles];
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    sycl_mat::joint_matrix_fill(sg, acc[dt], 0.0f);
                }

                float m[8];
                float z[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    m[r] = kNegInf;
                    z[r] = 0.0f;
                }

                const int key_blocks = (tile.end - tile.begin + kBc - 1) / kBc;

                for (int kb = 0; kb < key_blocks; ++kb) {
                    const int key0      = tile.begin + kb * kBc;
                    const bool full_k   = (key0 + kBc <= tile.end);
                    const bool direct_v = kDirect2D && full_k;

                    // 1. Stage K[64, PaddedD] into 64B-aligned VNNI SLM & compute Q@K^T.
                    stage_k_vnni(key0);
                    sycl::group_barrier(item.get_group());

                    sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, 8,
                                           16, sycl_mat::layout::dynamic>
                        scores[kKTiles];
#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        sycl_mat::joint_matrix_fill(sg, scores[kt], 0.0f);
                    }

#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
#pragma unroll
                        for (int kt = 0; kt < kKTiles; ++kt) {
                            sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b, 16, 16,
                                                   sycl_mat::layout::ext_intel_packed>
                                k_frag;
                            sycl_mat::joint_matrix_load(
                                sg, k_frag, kv_slm_ptr + (dt * 8) * kKVnniStride + kt * 32,
                                kKVnniStride);
                            sycl_mat::joint_matrix_mad(sg, scores[kt], q_frag[dt], k_frag,
                                                       scores[kt]);
                        }
                    }

                    // 2. Online softmax over 64 keys.
                    const bool full_tile = (sg_q0 + 8 <= tile.end) && full_k;
                    float local_max[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) { local_max[r] = kNegInf; }

#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        const int k_base = key0 + kt * 16;
                        intel_mat::joint_matrix_apply(
                            sg, scores[kt], [&](float& x, std::size_t r, std::size_t c) {
                                const int ri = static_cast<int>(r);
                                const int ci = static_cast<int>(c);
                                float val    = x;
                                if (!full_tile) {
                                    if (sg_q0 + ri >= tile.end || k_base + ci >= tile.end) {
                                        val = kNegInf;
                                    }
                                }
                                x             = val;
                                local_max[ri] = sycl::fmax(local_max[ri], val);
                            });
                    }

                    float rescale[8];
                    float m_l2[8];
                    bool any_rescale = false;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float bmax =
                            sycl::reduce_over_group(sg, local_max[r], sycl::maximum<float>());
                        const float prev    = m[r];
                        const float next_m  = sycl::fmax(prev, bmax);
                        const float next_l2 = next_m * kScaleLog2E;
                        float alpha         = 1.0f;
                        if (prev == kNegInf) {
                            alpha = 0.0f;
                        } else if (next_m > prev) {
                            alpha = sycl::native::exp2(sycl::fma(prev, kScaleLog2E, -next_l2));
                        }
                        m[r]        = next_m;
                        m_l2[r]     = next_l2;
                        rescale[r]  = alpha;
                        any_rescale = any_rescale || (alpha != 1.0f);
                    }
                    if (any_rescale) {
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            intel_mat::joint_matrix_apply(
                                sg, acc[dt], [&](float& x, std::size_t r, std::size_t) {
                                    x *= rescale[r];
                                });
                        }
                    }

                    // 3. Stage V into VNNI SLM only when direct global 2D block load is not used.
                    if (!direct_v) {
                        sycl::group_barrier(item.get_group());
                        stage_v_vnni(key0);
                        sycl::group_barrier(item.get_group());
                    }

                    auto v_gptr =
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            v_ptr + static_cast<std::int64_t>(key0) * v_st +
                            static_cast<std::int64_t>(head) * v_sh);

                    float local_sum[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) { local_sum[r] = 0.0f; }

                    // 4. P@V across 4 K-tiles of 16.
#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        intel_mat::joint_matrix_apply(
                            sg, scores[kt], [&](float& x, std::size_t r, std::size_t c) {
                                const float p =
                                    (x > kNegInf)
                                        ? sycl::native::exp2(sycl::fma(x, kScaleLog2E, -m_l2[r]))
                                        : 0.0f;
                                local_sum[r] += p;
                                const Bf16 p_hi       = f32_to_bf16_fast(p);
                                p_slm_ptr[r * 16 + c] = p_hi;
                                if constexpr (Compensate) {
                                    p_slm_ptr[128 + r * 16 + c] =
                                        f32_to_bf16_fast(p - bf16_to_f32(p_hi));
                                }
                            });
                        sycl::group_barrier(sg);

                        sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                               sycl_mat::layout::row_major>
                            p_frag;
                        sycl_mat::joint_matrix_load(sg, p_frag, p_slm_ptr, 16);

                        sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                               sycl_mat::layout::row_major>
                            p_lo_frag;
                        if constexpr (Compensate) {
                            sycl_mat::joint_matrix_load(sg, p_lo_frag, p_slm_ptr + 128, 16);
                        }

                        if (direct_v) {
#pragma unroll
                            for (int dt = 0; dt < kDTiles; ++dt) {
                                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b, 16,
                                                       16, sycl_mat::layout::row_major>
                                    v_frag;
                                sycl_mat::joint_matrix_load(
                                    sg, v_frag,
                                    v_gptr + static_cast<std::int64_t>(kt * 16) * v_st + dt * 16,
                                    static_cast<std::size_t>(v_st));
                                sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag, acc[dt]);
                                if constexpr (Compensate) {
                                    sycl_mat::joint_matrix_mad(sg, acc[dt], p_lo_frag, v_frag,
                                                               acc[dt]);
                                }
                            }
                        } else {
#pragma unroll
                            for (int dt = 0; dt < kDTiles; ++dt) {
                                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b, 16,
                                                       16, sycl_mat::layout::ext_intel_packed>
                                    v_frag;
                                sycl_mat::joint_matrix_load(
                                    sg, v_frag, kv_slm_ptr + (kt * 8) * kVVnniStride + dt * 32,
                                    kVVnniStride);
                                sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag, acc[dt]);
                                if constexpr (Compensate) {
                                    sycl_mat::joint_matrix_mad(sg, acc[dt], p_lo_frag, v_frag,
                                                               acc[dt]);
                                }
                            }
                        }
                    }

#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float bsum =
                            sycl::reduce_over_group(sg, local_sum[r], sycl::plus<float>());
                        z[r] = sycl::fma(z[r], rescale[r], bsum);
                    }

                    if (kb + 1 < key_blocks) { sycl::group_barrier(item.get_group()); }
                }

                float inv_z[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) { inv_z[r] = z[r] > 0.0f ? (1.0f / z[r]) : 0.0f; }
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    intel_mat::joint_matrix_apply(
                        sg, acc[dt], [&](float& x, std::size_t r, std::size_t c) {
                            const int q_idx = sg_q0 + static_cast<int>(r);
                            const int d_idx = dt * 16 + static_cast<int>(c);
                            if (q_idx < tile.end && d_idx < D) {
                                const std::int64_t offset =
                                    (static_cast<std::int64_t>(q_idx) * heads + head) * D + d_idx;
                                out_ptr[offset] = f32_to_bf16(x * inv_z[r]);
                            }
                        });
                }
            }});
    });
}

template <int D, int PaddedD>
void dispatch_noncausal(sycl::queue& queue, const Tensor& q, const Tensor& k, const Tensor& v,
                        const NoncausalTile* tiles, std::int32_t uniform_segment_length,
                        std::int32_t query_tiles, Tensor& out) {
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(q.data) | reinterpret_cast<std::uintptr_t>(k.data) |
        reinterpret_cast<std::uintptr_t>(v.data) | static_cast<std::uintptr_t>(q.nb[2]) |
        static_cast<std::uintptr_t>(k.nb[2]) | static_cast<std::uintptr_t>(v.nb[2]);
    const bool aligned16  = (align_mask & 15U) == 0;
    const bool compensate = (D == 64 && q.ne[1] == 12);
    if (aligned16) {
        if (compensate) {
            launch_noncausal_flash<D, PaddedD, true, true>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        } else {
            launch_noncausal_flash<D, PaddedD, true, false>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        }
    } else {
        if (compensate) {
            launch_noncausal_flash<D, PaddedD, false, true>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        } else {
            launch_noncausal_flash<D, PaddedD, false, false>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        }
    }
}

void launch_noncausal(sycl::queue& queue, const Tensor& q, const Tensor& k, const Tensor& v,
                      const NoncausalTile* tiles, std::int32_t uniform_segment_length,
                      std::int32_t query_tiles, Tensor& out) {
    switch (q.ne[0]) {
    case 64:
        dispatch_noncausal<64, 64>(queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        return;
    case 72:
        dispatch_noncausal<72, 80>(queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        return;
    case 96:
        dispatch_noncausal<96, 96>(queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        return;
    default:
        throw std::invalid_argument("packed_softmax_attention: unsupported head_dim");
    }
}

} // namespace

void softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                       AttentionHeadGeometry geometry, float scale, MemoryArena& workspace,
                       Tensor& out, CudaExecutionView execution) {
    const std::int32_t tokens = detail::noncausal::validate_qkv(
        q, k, v, out, geometry, scale, "softmax_attention", execution.device());
    common::operand::device(workspace.device(), execution.device(), "attention", "workspace");
    const std::int32_t tiles = (tokens + kTileBr - 1) / kTileBr;
    launch_noncausal(sycl_detail::queue_from(execution), q, k, v, nullptr, 0, tiles, out);
}

std::size_t packed_softmax_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens,
                                                              std::int32_t min_segments,
                                                              std::int32_t max_segments) {
    detail::noncausal::require_geometry(geometry, "packed_softmax_attention workspace");
    if (min_tokens <= 0 || max_tokens < min_tokens || min_segments <= 0 ||
        max_segments < min_segments || min_segments > max_tokens) {
        throw std::invalid_argument(
            "packed_softmax_attention workspace: invalid execution envelope");
    }
    const std::int32_t segments = std::min(max_segments, max_tokens);
    WorkspaceLayoutBuilder layout;
    (void)allocate_workspace(layout, max_tokens, segments);
    return layout.peak_bytes(1);
}

void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale, const Tensor& cu_seqlens,
                              MemoryArena& workspace, Tensor& out, CudaExecutionView execution) {
    const std::int32_t tokens = detail::noncausal::validate_qkv(
        q, k, v, out, geometry, scale, "packed_softmax_attention", execution.device());
    common::operand::device(cu_seqlens.device, execution.device(), "packed attention", "segments");
    common::operand::device(workspace.device(), execution.device(), "packed attention",
                            "workspace");
    const std::int32_t segments = cu_seqlens.ne[0] - 1;
    if (cu_seqlens.dtype != DType::I32 || segments <= 0 || segments > tokens ||
        cu_seqlens.ne[1] != 1 || cu_seqlens.ne[2] != 1 || cu_seqlens.ne[3] != 1 ||
        !cu_seqlens.is_contiguous() || cu_seqlens.data == nullptr) {
        throw std::invalid_argument(
            "packed_softmax_attention: cu_seqlens must be contiguous I32 [S+1]");
    }
    auto& queue        = sycl_detail::queue_from(execution);
    auto scratch_scope = workspace.scope();
    Tensor tiles       = allocate_workspace(workspace, tokens, segments);
    if (tiles.data == nullptr) {
        const std::int32_t count = (tokens + kTileBr - 1) / kTileBr;
        launch_noncausal(queue, q, k, v, nullptr, 0, count, out);
        return;
    }
    const std::int32_t count = tiles.ne[1];
    auto* tile_ptr           = static_cast<NoncausalTile*>(tiles.data);
    launch_prepare_tiles(queue, static_cast<const std::int32_t*>(cu_seqlens.data), segments,
                         tile_ptr, count, tokens);
    launch_noncausal(queue, q, k, v, tile_ptr, 0, count, out);
}

void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out,
                              CudaExecutionView execution) {
    const std::int32_t tokens = detail::noncausal::validate_qkv(
        q, k, v, out, geometry, scale, "packed_softmax_attention", execution.device());
    if (segment_length <= 0 || tokens % segment_length != 0) {
        throw std::invalid_argument(
            "packed_softmax_attention: segment_length must be positive and divide tokens");
    }
    const std::int32_t segments      = tokens / segment_length;
    const std::int32_t tiles_per_seg = (segment_length + kTileBr - 1) / kTileBr;
    const std::int32_t count         = segments * tiles_per_seg;
    launch_noncausal(sycl_detail::queue_from(execution), q, k, v, nullptr,
                     segments == 1 ? 0 : segment_length, count, out);
}

} // namespace ninfer::ops
