#include "ops/linear/projection/bf16/rtx5090/shapes/compact.cuh"
#include "ops/linear/split/bf16/launch.cuh"
#include "ops/linear/split/dispatch.h"
#include <utility>

namespace ninfer::ops::detail::linear_split {
namespace {

template <int... Rows>
void launch(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
            cudaStream_t stream) {
    static_assert(sizeof...(Rows) == 4 || sizeof...(Rows) == 2);
    using Output = LinearBf16SegmentedOutput<Rows...>;
    const auto output = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Output{{static_cast<__nv_bfloat16*>(out[I].data)...}};
    }(std::make_index_sequence<sizeof...(Rows)>{});
    bf16_compact::select<1024>(
        x.ne[1], Bf16SplitRoutes<Output>{bf16_a16_operands(x, weights.first), output, stream});
}

} // namespace

const SplitShape kBf16SplitN5120K1024{5120, 1024, kSplitRows<2048, 512, 2048, 512>,
                                       launch<2048, 512, 2048, 512>};
const SplitShape kBf16SplitN8192K1024{8192, 1024, kSplitRows<6144, 2048>,
                                       launch<6144, 2048>};

} // namespace ninfer::ops::detail::linear_split
