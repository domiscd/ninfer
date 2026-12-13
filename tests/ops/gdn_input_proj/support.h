#pragma once

#include "core/platform.h"

#include "ninfer/ops/gdn_input_proj.h"
#include "ops/input_projection_test_common.h"
#include "ops/suite.h"

#include <optional>

namespace ninfer::test::gdn_input_conv {

struct Profile {
    QType format;
    int hidden;
    const char* name;

    int qk_rows = 2048;

    int value_rows() const {
        if (format == QType::BF16) return 2048;
        return qk_rows == 1024 ? 3072 : (hidden == 2048 ? 4096 : 6144);
    }
};

// The complete A16 Op includes BF16 output rounding. The fork retains its qualified
// snapshot gross cap; the record route must meet the same criterion.
inline constexpr ReductionCriterion kGdnInputProjConvSnapshotA16Tolerance{3.15e-3, 4.0e-3, 3.2e-3};
// Q8 A16 includes BF16 weight reconstruction and, in the composed arithmetic
// profile, BF16 projection storage before convolution. The FP64 oracle keeps
// both intermediates ideal. Allow two BF16 unit roundoffs in L2 for the projection
// and nonlinear output, with a finite gross cap; fused routes avoid the inner cast.
inline constexpr ReductionCriterion kQ8GdnInputProjConvSnapshotA16Tolerance{
    2.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
// The composed BF16 Op can round both its projection and its convolved output.
// Compare against the unrounded FP64 formula over the represented BF16 operands.
inline constexpr ReductionCriterion kBf16ConvTolerance{1.0 / 256.0, 0., 2.0 / 256.0};
inline constexpr ReductionCriterion kGdnInputProjConvSnapshotA4Tolerance{0.16, 4.0e-3, 0.16};
inline constexpr ReductionCriterion kFp8GdnInputProjConvSnapshotA16Tolerance{
    1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
inline constexpr ReductionCriterion kFp8GdnInputProjConvSnapshotA8Tolerance{0.04, 1.0 / 256.0,
                                                                            0.06};

inline bool fp8_row_format(QType format) {
    return format == QType::FP8_E4M3FN_ROW_BF16 || format == QType::FP8_E4M3FN_ROW_FP32;
}

inline const ReductionCriterion& projection_conv_criterion(Profile profile,
                                                           ops::LinearPolicy policy) {
    if (profile.format == QType::BF16) return kBf16ConvTolerance;
    if (profile.format == QType::Q8_G32_FP16) return kQ8GdnInputProjConvSnapshotA16Tolerance;
    if (fp8_row_format(profile.format))
        return policy == ops::LinearPolicy::A16Only ? kFp8GdnInputProjConvSnapshotA16Tolerance
                                                    : kFp8GdnInputProjConvSnapshotA8Tolerance;
    return policy == ops::LinearPolicy::AllowA4 ? kGdnInputProjConvSnapshotA4Tolerance
                                                : kGdnInputProjConvSnapshotA16Tolerance;
}

inline constexpr Profile profiles[]{{QType::Q4_G64_FP16, 5120, "q4_q5"},
                                    {QType::Q8_G32_FP16, 2048, "q8"},
                                    {QType::Q8_G32_FP16, 2560, "q8"},
                                    {QType::NVFP4, 5120, "nvfp4"},
                                    {QType::FP8_E4M3FN_ROW_BF16, 5120, "fp8"},
                                    // Fork FP32-row FP8 [16384,2560] parent (Flash-Next).
                                    {QType::FP8_E4M3FN_ROW_FP32, 2560, "fp8_fp32"},
                                    // Qwen4-35B-A3B FP32-row FP8 [12288,2048] parent (16QK/32V).
                                    {QType::FP8_E4M3FN_ROW_FP32, 2048, "fp8_fp32"}};

inline constexpr Profile bf16_profile{QType::BF16, 1024, "bf16"};
inline constexpr Profile local_profile{QType::Q8_G32_FP16, 2560, "q8_local", 1024};

const char* policy_name(ops::LinearPolicy policy);

struct Weights {
    Weights(Profile profile, bool record);
    ops::ProjectionWeights projection(ops::LinearPolicy policy) const;
    double project(int row, const float* input) const;
    int preserved() const;
    Profile profile;
    input_projection::DevicePackedWeight first;
    std::optional<input_projection::DevicePackedWeight> second;
};

struct RecordCase {
    int width, batch;
    std::vector<int> valid;
    unsigned seed;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

int run_record(Weights& weights, const RecordCase& c);

} // namespace ninfer::test::gdn_input_conv
