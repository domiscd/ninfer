#include "ops/linear/add/bf16/rtx5090/routes.cuh"
#include "ops/linear/projection/bf16/rtx5090/shapes/compact.cuh"

namespace ninfer::ops::detail {

LinearAddLaunch select_bf16_linear_add_n1024_k2048(std::int32_t tokens) {
    return bf16_compact::select<2048>(tokens, Bf16AddRoutes{});
}

LinearAddLaunch select_bf16_linear_add_n1024_k3584(std::int32_t tokens) {
    return bf16_compact::select<3584>(tokens, Bf16AddRoutes{});
}

} // namespace ninfer::ops::detail
