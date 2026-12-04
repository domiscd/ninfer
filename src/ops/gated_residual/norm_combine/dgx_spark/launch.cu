#include "ops/gated_residual/norm_combine/launch.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::hc {
namespace {
template <int Width, Form Kind>
Launch select_fused_norm(int columns) {
    constexpr int kVectorBlock = Width / 8;
    return columns >= 1024 ? launch_norm_rows<Width, Kind, kVectorBlock, 8>
                           : launch_norm_rows<Width, Kind>;
}

template <int Width>
Launch select_implementation(Form form, int columns) {
    constexpr int kVectorBlock = Width / 8;
    switch (form) {
    case Form::ExpandNorm:
        return columns >= 2048 ? launch_norm_rows<Width, Form::ExpandNorm, kVectorBlock, 8>
                               : launch_norm_rows<Width, Form::ExpandNorm>;
    case Form::GroupedNorm:
        return columns >= 2816 ? launch_norm_rows<Width, Form::GroupedNorm, kVectorBlock, 8, true>
                               : launch_norm_rows<Width, Form::GroupedNorm>;
    case Form::Combine:
        return launch_combine<Width, Form::Combine>;
    case Form::CombineNorm:
        return select_fused_norm<Width, Form::CombineNorm>(columns);
    case Form::AddNorm:
        return select_fused_norm<Width, Form::AddNorm>(columns);
    }
    throw std::logic_error("gated residual: invalid form");
}
} // namespace

void validate_norm_combine_width(int width) {
    if (width != 2048 && width != 2560)
        throw std::invalid_argument("gated residual: unsupported residual width");
}

void launch_norm_combine(Form form, Operands operands, CudaExecutionView execution) {
    if (operands.width == 2048)
        select_implementation<2048>(form, operands.columns)(operands, execution);
    else if (operands.width == 2560)
        select_implementation<2560>(form, operands.columns)(operands, execution);
    else
        throw std::invalid_argument("gated residual: unsupported residual width");
}
} // namespace ninfer::ops::detail::hc
