#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/mix/bf16/implementation.h"
#include <algorithm>
#include <stdexcept>

namespace ninfer::ops {
namespace mix = detail::hc::mix::bf16;

namespace {
Weight describe_weight(const LinearProfile& profile) {
    Weight w;
    w.qtype  = profile.qtype;
    w.layout = profile.layout;
    w.ndim   = 2;
    w.n = w.shape[0] = w.padded_shape[0] = profile.n;
    w.k = w.shape[1] = w.padded_shape[1] = profile.k;
    if (profile.n > 0 && profile.k > 0)
        w.payload_bytes = std::uint64_t(profile.n) * profile.k * sizeof(std::uint16_t);
    return w;
}

mix::Weights block_weights(const HcBf16MixWeights& w) {
    const bool valid_dims        = w.down.n > 0 && w.down.k > 0;
    const std::size_t rank_bytes = valid_dims ? std::size_t(w.down.n) * std::size_t(w.down.k) * 2 : 0;
    const std::size_t total_bytes =
        valid_dims ? std::size_t(w.down.n + detail::hc::kStreams) * std::size_t(w.down.k) * 2 : 0;
    const bool adjacent = valid_dims && w.down.qdata && w.injection.qdata &&
                          w.down.payload == w.injection.payload &&
                          w.down.payload_bytes >= total_bytes &&
                          static_cast<const std::byte*>(w.down.qdata) + rank_bytes ==
                              w.injection.qdata;
    return {adjacent ? mix::Kind::Block : mix::Kind::Final, w.down, w.up, &w.injection};
}

} // namespace

void hc_mix(const Tensor& normalized, const HcBf16MixWeights& weights, MemoryArena& workspace,
            Tensor& block_input, Tensor& injection, CudaExecutionView execution) {
    mix::execute(block_weights(weights), normalized, workspace,
                block_input, &injection, execution);
}

void hc_mix(const Tensor& normalized, const HcBf16FinalMixWeights& weights, MemoryArena& workspace,
            Tensor& sample_hidden, CudaExecutionView execution) {
    mix::execute({mix::Kind::Final, weights.down, weights.up}, normalized, workspace, sample_hidden,
                 nullptr, execution);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcBf16MixWeights& weights, std::int32_t first,
                                            std::int32_t last) {
    return mix::capacity(block_weights(weights), first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcBf16FinalMixWeights& weights,
                                            std::int32_t first, std::int32_t last) {
    return mix::capacity({mix::Kind::Final, weights.down, weights.up}, first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcBf16MixProfile& p, std::int32_t first,
                                            std::int32_t last) {
    const auto down = describe_weight(p.down), injection = describe_weight(p.injection), up = describe_weight(p.up);
    return std::max(mix::capacity({mix::Kind::Block, down, up, &injection}, first, last),
                    mix::capacity({mix::Kind::Final, down, up, &injection}, first, last));
}

std::size_t hc_mix_workspace_capacity_bytes(const HcBf16FinalMixProfile& p, std::int32_t first,
                                            std::int32_t last) {
    return hc_mix_workspace_capacity_bytes(
        HcBf16FinalMixWeights{describe_weight(p.down), describe_weight(p.up)}, first, last);
}

} // namespace ninfer::ops
