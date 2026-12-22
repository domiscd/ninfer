#include "ops/gated_residual/mix/bf16/launch.h"
#include "gemv.h"
#include "ops/common/host/launch.h"
#include "ops/gated_residual/mix/bf16/kernel/output.cuh"
#include "ops/gated_residual/mix/bf16/kernel/up_mma_mix.cuh"
#include "ops/gated_residual/mix/bf16/kernel/up_tma_mix.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"
#include "ops/linear/kernels/bf16/bf16_split_k_launch.cuh"

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::hc::mix::bf16 {
namespace {
template <Kind Form, class Schedule>
using DownRows = std::conditional_t<Form == Kind::Block, Bf16RowTailSchedule<Schedule>, Schedule>;

template <int ResidualWidth, Kind Form, class Schedule>
using DownSchedule = DownRows<Form, Bf16ScheduleInstance<Schedule, ResidualWidth>>;

// Predication retains the compact low-rank persistent matrix.
template <int ResidualWidth, int Rank, Kind Form, class Schedule>
using DirectSchedule =
    std::conditional_t<Form == Kind::Block || Rank % Schedule::kBlockRows != 0,
                       Bf16RowTailSchedule<Bf16ScheduleInstance<Schedule, ResidualWidth>>,
                       Bf16ScheduleInstance<Schedule, ResidualWidth>>;

template <int Rows, int Tokens, int K, int MinBlocks>
using SplitSchedule =
    Bf16A16MmaSchedule<Rows, Tokens, K, 16, 8, 3, MinBlocks, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;

template <int ResidualWidth>
using DownSimt = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<8, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    ResidualWidth>;

template <int ResidualWidth>
using DownSimt4 = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<2, 2, 1, 16, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 1, 2>,
    ResidualWidth, 4>;

template <int Width, int Rank, Kind Form>
void down(Operands o, Down schedule, Scratch scratch, cudaStream_t stream) {
    constexpr int ResidualWidth = Width * kStreams;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(o.normalized),
                            static_cast<const __nv_bfloat16*>(o.down),
                            Geometry{Width, Rank}.down_rows(Form), ResidualWidth, o.columns};
    const DownOutput<Rank, Form> output{static_cast<__nv_bfloat16*>(scratch.activation),
                                        o.injection};
    const LinearIdentityEpilogue identity;
    const Bf16SplitKWorkspace partials{static_cast<float*>(scratch.partials.data),
                                       scratch.partials.bytes};
    switch (schedule) {
    case Down::Gemv:
        gemv_down(Form, o, scratch, stream);
        break;
    case Down::Simt:
        launch_bf16_a16_simt<DownSimt<ResidualWidth>>(p, output, identity, stream);
        break;
    case Down::Simt4:
        launch_bf16_a16_simt<DownSimt4<ResidualWidth>>(p, output, identity, stream);
        break;
    case Down::Direct64S6:
        launch_bf16_a16_tma_mma<DirectSchedule<
            ResidualWidth, Rank, Form,
            Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 6, 1, Bf16MmaRaster::RowFast>>>(
            p, output, identity, stream);
        break;
    case Down::Direct64S3:
        launch_bf16_a16_tma_mma<DirectSchedule<
            ResidualWidth, Rank, Form,
            Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2, Bf16MmaRaster::RowFast>>>(
            p, output, identity, stream);
        break;
    case Down::Direct128S4:
        launch_bf16_a16_tma_mma<DirectSchedule<
            ResidualWidth, Rank, Form,
            Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 4, 1, Bf16MmaRaster::RowFast>>>(
            p, output, identity, stream);
        break;
    case Down::Direct128S2:
        launch_bf16_a16_tma_mma<DirectSchedule<
            ResidualWidth, Rank, Form,
            Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 2, 2, Bf16MmaRaster::RowFast>>>(
            p, output, identity, stream);
        break;
    case Down::Split8x16:
        launch_bf16_a16_split_k_mma<
            DownSchedule<ResidualWidth, Form, SplitSchedule<16, 16, 128, 2>>, 8>(
            p, output, identity, partials, stream);
        break;
    case Down::Split8x32:
        launch_bf16_a16_split_k_mma<
            DownSchedule<ResidualWidth, Form, SplitSchedule<32, 32, 64, 1>>, 8>(
            p, output, identity, partials, stream);
        break;
    case Down::TmaSplit2:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>>, 2>(
            p, output, identity, partials, stream);
        break;
    case Down::TmaSplit4:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>>, 4>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma96Split4:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 96, 64, 16, 16, 3, 1>>, 4>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma96Split8:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 96, 64, 16, 16, 3, 1>>, 8>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma80:
        launch_bf16_a16_tma_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 80, 64, 16, 8, 5, 1>>>(
            p, output, identity, stream);
        break;
    }
}

template <int Width, int Rank, int Features, int Tokens>
void folded_up(Operands o, Scratch scratch, cudaStream_t stream) {
    using S               = FoldedUpSchedule<Features, Tokens>;
    constexpr auto kernel = up_mma_mix_kernel<Width, Rank, Features, Tokens>;
    const int bytes       = common::prepare_shared<S::kSharedBytes, kernel, true>();
    common::for_each_token_slice(o.columns, Tokens, [&](int offset, int count) {
        const unsigned blocks = (Width / Features) * common::div_up(count, Tokens);
        up_mma_mix_kernel<Width, Rank, Features, Tokens><<<blocks, S::kThreads, bytes, stream>>>(
            o, static_cast<const __nv_bfloat16*>(scratch.activation), offset);
        CUDA_CHECK(cudaGetLastError());
    });
}

template <int Width, int Rank, int Features>
void tma_folded_up(Operands o, Scratch scratch, cudaStream_t stream) {
    constexpr int ResidualWidth = Width * kStreams;
    using S =
        Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<kStreams * Features, 64, 64, 32, 16, 2, 1>,
                             Rank>;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(scratch.activation),
                            static_cast<const __nv_bfloat16*>(o.up), ResidualWidth, Rank,
                            o.columns};
    launch_bf16_a16_tma_mma<S, 1, LinearBf16Output, TmaMixEpilogue<Width>,
                            StripedTmaWeightAccess<Width, Rank>>(
        p, {static_cast<__nv_bfloat16*>(o.output), Width},
        {static_cast<const __nv_bfloat16*>(o.normalized)}, stream);
}

template <int Width, int Rank, bool Prefetched>
void tma_wide_up(Operands o, Scratch scratch, cudaStream_t stream) {
    constexpr int ResidualWidth = Width * kStreams;
    using S =
        Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 64, 64, 64, 16, 2, Prefetched ? 2 : 1>,
                             Rank>;
    using E = std::conditional_t<Prefetched, TmaEarlyMixEpilogue<Width>, TmaMixEpilogue<Width>>;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(scratch.activation),
                            static_cast<const __nv_bfloat16*>(o.up), ResidualWidth, Rank,
                            o.columns};
    launch_bf16_a16_tma_mma<S, 1, LinearBf16Output, E, StripedTmaWeightAccess<Width, Rank>>(
        p, {static_cast<__nv_bfloat16*>(o.output), Width},
        {static_cast<const __nv_bfloat16*>(o.normalized)}, stream);
}

template <int Width, int Rank>
void launch_geometry(Kind kind, Operands o, Plan p, Scratch scratch, cudaStream_t stream) {
    if (kind == Kind::Block)
        down<Width, Rank, Kind::Block>(o, p.down, scratch, stream);
    else
        down<Width, Rank, Kind::Final>(o, p.down, scratch, stream);
    switch (p.up) {
    case Up::Gemv:
        gemv_up(o, scratch, stream);
        break;
    case Up::Folded16x16:
        folded_up<Width, Rank, 16, 16>(o, scratch, stream);
        break;
    case Up::Folded32x32:
        folded_up<Width, Rank, 32, 32>(o, scratch, stream);
        break;
    case Up::TmaFolded32Warp64:
        tma_wide_up<Width, Rank, false>(o, scratch, stream);
        break;
    case Up::TmaPrefetched32Warp64:
        tma_wide_up<Width, Rank, true>(o, scratch, stream);
        break;
    case Up::TmaFolded16x64:
        tma_folded_up<Width, Rank, 16>(o, scratch, stream);
        break;
    case Up::TmaFolded32x64:
        tma_folded_up<Width, Rank, 32>(o, scratch, stream);
        break;
    }
}
} // namespace

void launch(Kind kind, Operands o, Plan p, Scratch scratch, CudaExecutionView execution) {
    if (o.geometry == kH2560)
        launch_geometry<kH2560.width, kH2560.rank>(kind, o, p, scratch, execution.stream());
    else if (o.geometry == kH2048)
        launch_geometry<kH2048.width, kH2048.rank>(kind, o, p, scratch, execution.stream());
    else
        throw std::invalid_argument("hc_mix: unsupported geometry");
}
} // namespace ninfer::ops::detail::hc::mix::bf16
