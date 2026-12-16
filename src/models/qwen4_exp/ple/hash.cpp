#include "models/qwen4_exp/ple/hash.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

namespace ninfer::models::qwen4_exp::ple {
namespace {

std::uint64_t u64_reciprocal(std::uint64_t divisor) noexcept {
    if (divisor == 1) return 0;
#if defined(_MSC_VER)
    std::uint64_t remainder = 0;
    return _udiv128(1ULL, 0ULL, divisor, &remainder);
#else
    return static_cast<std::uint64_t>((__uint128_t{1} << 64) / divisor);
#endif
}

std::uint64_t u64_mul_hi(std::uint64_t a, std::uint64_t b) noexcept {
#if defined(_MSC_VER)
    return __umulh(a, b);
#else
    return static_cast<std::uint64_t>((__uint128_t{a} * b) >> 64);
#endif
}

} // namespace

TokenHasher::TokenHasher(const HashControls& controls) {
    std::copy(controls.multipliers.begin(), controls.multipliers.end(), multipliers_.begin());
    for (std::size_t h = 0; h < kHeads; ++h) {
        if (controls.vocab_sizes[h] <= 0 || controls.offsets[h] < 0 ||
            std::uint64_t(controls.offsets[h]) > std::numeric_limits<std::uint32_t>::max() ||
            std::uint64_t(controls.vocab_sizes[h] - 1) >
                std::numeric_limits<std::uint32_t>::max() - std::uint64_t(controls.offsets[h]))
            throw std::invalid_argument("PLE hash head exceeds U32 rows");
        const auto vocab = static_cast<std::uint64_t>(controls.vocab_sizes[h]);
        // floor(2^64 / vocab) underestimates the unsigned quotient by at most one.
        heads_[h] = {vocab, u64_reciprocal(vocab), static_cast<std::uint32_t>(controls.offsets[h])};
    }
}

void TokenHasher::hash(std::span<const std::int32_t> ids, std::array<std::int32_t, 2> tail,
                       std::int32_t eos, std::span<std::uint32_t> output) const {
    if (output.size() / kHeads != ids.size() || output.size() % kHeads || eos < 0 || tail[0] < 0 ||
        tail[1] < 0)
        throw std::invalid_argument("invalid PLE hash operands");
    for (auto id : ids)
        if (id < 0) throw std::invalid_argument("negative PLE token ID");
    for (std::size_t t = 0; t < ids.size(); ++t) {
        const auto older = tail[1] == eos ? eos : tail[0];
        const auto pair =
            std::uint64_t(ids[t]) * multipliers_[0] ^ std::uint64_t(tail[1]) * multipliers_[1];
        const auto triple = pair ^ std::uint64_t(older) * multipliers_[2];
        for (std::size_t h = 0; h < kHeads; ++h) {
            const auto word      = h < 8 ? pair : triple;
            const bool negative  = word >> 63;
            const auto magnitude = negative ? -word : word;
            const auto& head     = heads_[h];
            std::uint64_t index  = 0;
            if (head.vocab != 1) {
                const auto quotient = u64_mul_hi(magnitude, head.reciprocal);
                index               = magnitude - quotient * head.vocab;
                if (index >= head.vocab) index -= head.vocab;
                if (negative && index) index = head.vocab - index;
            }
            output[t * kHeads + h] = head.offset + static_cast<std::uint32_t>(index);
        }
        tail = {tail[1], ids[t]};
    }
}

void hash_tokens(std::span<const std::int32_t> ids, std::array<std::int32_t, 2> tail,
                 std::int32_t eos, const HashControls& controls, std::span<std::uint32_t> output) {
    TokenHasher(controls).hash(ids, tail, eos, output);
}

} // namespace ninfer::models::qwen4_exp::ple
