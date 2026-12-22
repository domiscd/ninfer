#pragma once

#include "ninfer/ops/softmax_attention.h"
#include "ops/common/host/operands.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::noncausal {

inline void require_geometry(AttentionHeadGeometry geometry, const char* op) {
    if (!valid_attention_head_geometry(geometry) ||
        (geometry.head_dim != 64 && geometry.head_dim != 72 && geometry.head_dim != 96) || geometry.kv_heads != geometry.query_heads ||
        (geometry.query_heads != 16 && !(geometry.head_dim == 64 && geometry.query_heads == 12))) {
        throw std::invalid_argument(std::string(op) + ": unsupported head geometry");
    }
}

inline void require_profile(AttentionHeadGeometry geometry, float scale, const char* op) {
    require_geometry(geometry, op);
    const float expected = float(1.0 / std::sqrt(double(geometry.head_dim)));
    if (!std::isfinite(scale) || std::abs(scale - expected) > 1.0e-7f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(head_dim)");
    }
}

inline void require_qkv(const Tensor& tensor, AttentionHeadGeometry geometry, std::int32_t tokens,
                        const char* op, const char* name, Device device) {
    common::operand::device(tensor.device, device, op, name);
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != geometry.head_dim || tensor.ne[1] != geometry.query_heads ||
        tensor.ne[2] != tokens || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name + " shape");
    }
    constexpr std::int64_t elem = 2;
    if (tensor.nb[0] != elem || tensor.nb[1] != elem * geometry.head_dim ||
        tensor.nb[2] < elem * geometry.head_dim * geometry.query_heads || (tensor.nb[2] % elem) != 0) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name + " strides");
    }
    if (!common::operand::aligned(tensor.data, 2)) {
        throw std::invalid_argument(std::string(op) + ": " + name +
                                    " must have natural BF16 alignment");
    }
}

inline std::int32_t validate_qkv(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& out, AttentionHeadGeometry geometry, float scale,
                                 const char* op, Device device) {
    require_profile(geometry, scale, op);
    const std::int32_t tokens = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_qkv(q, geometry, tokens, op, "q", device);
    require_qkv(k, geometry, tokens, op, "k", device);
    require_qkv(v, geometry, tokens, op, "v", device);
    require_qkv(out, geometry, tokens, op, "out", device);
    if (!out.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": out must be contiguous");
    }
    return tokens;
}

} // namespace ninfer::ops::detail::noncausal
