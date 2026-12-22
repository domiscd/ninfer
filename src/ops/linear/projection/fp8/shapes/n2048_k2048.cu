#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "core/target.h"
#include "ops/linear/projection/fp8/fp8_launch.cuh"
#include "ops/linear/kernels/fp8/split_k_gemv.cuh"

// FP8_E4M3FN_ROW_BF16 [2048,2048]: Qwen4 MTP dense fc_embedding / fc_hidden projections.
namespace ninfer::ops::detail {
namespace {
using Geometry   = Fp8Geometry<2048, 2048>;
using Scale      = __nv_bfloat16;
using Tma32x32   = Fp8A8TmaMmaSchedule<32, 32, 128, 1, 2, 3, 3>;
using Tma32x64   = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Tma64x64   = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>;
using Tma128x64  = Fp8A8TmaMmaSchedule<128, 64, 128, 2, 2, 3, 1>;
using Tma64x128  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Tma128x128 = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
using Tma256x128 = Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>;
using Tma128x128Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>, 170, 4, 4>;
using Tma256x128Split170 =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<256, 128, 128, 2, 4, 2, 1>, 170, 4, 4>;

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens == 1)
        return launch_fp8_a16_split_k_gemv<Geometry::kInputRows, 4, 4, 16>(
            fp8_a16_operands<Scale>(x, weight),
            LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows}, stream);
    if (tokens <= 16)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<8, 8, 2>, Scale>(x, weight, out,
                                                                                    stream);
    if (tokens <= 32)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<16, 8, 2>, Scale>(x, weight, out,
                                                                                     stream);
    if (tokens <= 64)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<32, 4, 2>, Scale>(x, weight, out,
                                                                                     stream);
    if (tokens <= 128)
        return fp8_linear_a16_mma<Geometry, Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>, Scale>(
            x, weight, out, stream);
    fp8_linear_a16_mma<Geometry, Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>, Scale>(x, weight, out,
                                                                                     stream);
}

void launch_a8(const Tensor& x, const Weight& weight, Tensor& out, Fp8A8Workspace scratch,
               cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 96)
        return launch_fp8_a8_tma<Geometry, Tma32x32, Scale>(x, weight, out, scratch, stream);
    if (tokens <= 128)
        return launch_fp8_a8_tma<Geometry, Tma32x64, Scale>(x, weight, out, scratch, stream);
    if (tokens <= 320)
        return launch_fp8_a8_tma<Geometry, Tma64x64, Scale>(x, weight, out, scratch, stream);
    if (tokens <= 448)
        return launch_fp8_a8_tma<Geometry, Tma128x64, Scale>(x, weight, out, scratch, stream);
    if (tokens <= 640)
        return launch_fp8_a8_tma<Geometry, Tma64x128, Scale>(x, weight, out, scratch, stream);
    if (tokens <= 1408)
        return launch_fp8_a8_tma<Geometry, Tma128x128, Scale>(x, weight, out, scratch, stream);
    if (tokens <= 2560)
        return launch_fp8_a8_tma<Geometry, Tma256x128, Scale>(x, weight, out, scratch, stream);
    if (tokens <= 6144)
        return launch_fp8_a8_tma<Geometry, Tma128x128Split170, Scale>(x, weight, out, scratch,
                                                                      stream);
    launch_fp8_a8_tma<Geometry, Tma256x128Split170, Scale>(x, weight, out, scratch, stream);
}

bool uses_a8(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 33; }

std::size_t partial_capacity_bytes(std::int32_t max_tokens) {
    if (max_tokens > 6144)
        return std::max(Tma128x128Split170::kPartialBytes, Tma256x128Split170::kPartialBytes);
    if (max_tokens > 2560) return Tma128x128Split170::kPartialBytes;
    return 0;
}

} // namespace

const Fp8LinearShape kFp8N2048K2048{2048,    2048,    launch_a16,           launch_a8,
                                    uses_a8, partial_capacity_bytes, QType::FP8_E4M3FN_ROW_BF16};
} // namespace ninfer::ops::detail
