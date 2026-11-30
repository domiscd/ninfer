#include "ops/gated_residual/norm_combine/launch.cuh"
#include "ops/gated_residual/norm_combine/rtx5090/dispatch.h"

#include <stdexcept>

namespace ninfer::ops::detail::hc {
namespace {
constexpr int kDisjointMaterializeStart = 1841;
constexpr int kDisjointMaterializeEnd   = 3072;
constexpr int kInPlaceMaterializeStart  = 1824;
constexpr int kInPlaceMaterializeEnd    = 3680;

// Fork: every H=2560 norm uses the single 256-thread reduction tree, which preserves the BF16
// normalization boundary across prefill windows (chunk invariance). Upstream's 320-thread
// vector and streaming routes are not selected.
template <Form Kind>
Launch select_combine_norm(Operands o) {
    const bool in_place = o.input == o.residual;
    const bool materialize =
        in_place ? o.columns >= kInPlaceMaterializeStart && o.columns <= kInPlaceMaterializeEnd
                 : o.columns >= kDisjointMaterializeStart && o.columns <= kDisjointMaterializeEnd;
    return materialize ? launch_materialized_norm<2560, Kind> : launch_norm_rows<2560, Kind>;
}

Launch select_implementation(Form form, Operands o) {
    switch (form) {
    case Form::ExpandNorm:
        return launch_norm_rows<2560, Form::ExpandNorm>;
    case Form::GroupedNorm:
        return launch_norm_rows<2560, Form::GroupedNorm>;
    case Form::Combine:
        return launch_combine<2560, Form::Combine>;
    case Form::CombineNorm:
        return select_combine_norm<Form::CombineNorm>(o);
    case Form::AddNorm:
        return select_combine_norm<Form::AddNorm>(o);
    }
    throw std::logic_error("gated residual: invalid form");
}

} // namespace

void launch_h2560(Form form, Operands operands, CudaExecutionView execution) {
    select_implementation(form, operands)(operands, execution);
}
} // namespace ninfer::ops::detail::hc
