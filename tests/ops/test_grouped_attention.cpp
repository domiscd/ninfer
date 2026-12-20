#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/grouped_attention.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;

namespace {
using Word      = std::uint16_t;
constexpr int d = 128, q = 4096, width = 8704, kv = 256;

Word bits(float f) {
    const auto u = std::bit_cast<std::uint32_t>(f);
    return Word((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

float value(Word w) { return std::bit_cast<float>(std::uint32_t(w) << 16); }

float rounded(double x) { return value(bits(static_cast<float>(x))); }

template <typename T>
DeviceBuffer upload(Device device, const std::vector<T>& host) {
    DeviceBuffer result(device, host.size() * sizeof(T));
    result.copy_from_host(host.data(), result.size());
    return result;
}

// Scalar reference uses the represented BF16 input words and double reductions.
// The reference never reads the normalized device projections or updated KV.
void normalize(Word* x, int p, bool rotate) {
    for (int h = 0; h < 34; ++h, x += d) {
        double sum = 0;
        for (int i = 0; i < d; ++i) sum += double(value(x[i])) * value(x[i]);
        const auto inv = 1.0 / std::sqrt(sum / d + 1.e-5);
        for (int i = 0; i < d; ++i) {
            x[i] = bits(float(value(x[i]) * inv));
            if (h < 32) x[i] = bits(value(x[i]) * 3.87f);
        }
        if (!rotate) continue;
        for (int i = 0; i < d / 2; ++i) {
            const float angle = p * (1.f / std::pow(500000.f, float(i) / 64));
            const auto c = rounded(std::cos(angle)), s = rounded(std::sin(angle));
            const auto a = value(x[i]), b = value(x[i + 64]);
            x[i]      = bits(rounded(a * c) - rounded(b * s));
            x[i + 64] = bits(rounded(a * s) + rounded(b * c));
        }
    }
}

void exercise(DeviceContext& context, bool sliding, int count, int past, bool defer) {
    constexpr int window = 2048;
    auto device          = context.device();
    auto cuda            = context.execution_view();
    std::mt19937 gen(91);
    std::uniform_real_distribution<float> uniform(-.75f, .75f);
    const auto randomize = [&](std::vector<Word>& v) {
        for (auto& word : v) word = bits(uniform(gen));
    };
    std::vector<Word> x(width * count), y(q * count);
    randomize(x);
    // Values near the FP16 subnormal boundary must round before attention,
    // including when the key and value are still inside the current chunk.
    x[q + kv]     = bits(0x1.4p-25f);
    x[q + kv + 1] = bits(-0x1.0p-26f);
    auto dx = upload(device, x), dy = upload(device, y);
    Tensor input(dx.span(), DType::BF16, {width, count}), out(dy.span(), DType::BF16, {q, count});
    std::vector<int> pos(count);
    for (int i = 0; i < count; ++i) {
        pos[i] = past + i;
        normalize(x.data() + i * width, pos[i], sliding);
        for (int j = 0; j < kv; ++j) {
            auto& word = x[i * width + q + kv + j];
            word       = bits(__half2float(__float2half_rn(value(word))));
        }
    }
    auto dp = upload(device, pos);
    const std::vector<int> cu{0, count};
    auto dc = upload(device, cu);
    auto di = upload(device, std::vector<int>(count, 0));
    auto dl = upload(device, std::vector<int>{count});
    auto dt = upload(device, std::vector<int>{0});
    const Tensor positions(dp.span(), DType::I32, {count}), lengths(dl.span(), DType::I32, {1});
    const ops::RaggedSequenceView ragged{Tensor(dc.span(), DType::I32, {2}), lengths,
                                         Tensor(di.span(), DType::I32, {count}), cu};
    const ops::GroupedAttentionBatch batch{positions, lengths, count,
                                           count > 16 ? &ragged : nullptr};
    const ops::GroupedAttentionNorm norm{1.e-5f, 3.87f, sliding ? 500000.f : 0.f};
    DeviceBuffer storage(
        device, std::max<std::size_t>(
                    256, batch.ragged ? 0 : ops::grouped_attention_decode_workspace_bytes(count)));
    MemoryArena arena(storage.span());

    // Reverse the physical page order so linear addressing cannot pass.
    const int page  = kPagedKVPageSize;
    const int pages = (past + count + page - 1) / page;
    std::vector<std::int64_t> offsets(sliding ? 1 : pages);
    std::vector<Word> history;
    StateImageBuilder builder;
    const auto layout = plan_cyclic_kv_cache(builder, 1, window, 2, d);
    const auto state  = builder.finish();
    const auto pg =
        plan_kv_page_layout({page, {{DType::BF16, d, 2, 256, 1}, {DType::FP16, d, 2, 256, 1}}});
    if (!sliding)
        for (int i = 0; i < pages; ++i) offsets[i] = (pages - i - 1) * pg.page_bytes;
    history.resize((sliding ? state.image_bytes : pg.page_bytes * pages) / 2);
    randomize(history);
    const auto v_start = sliding ? std::size_t(window * kv) : pg.planes[1].tensor.region.offset / 2;
    const auto v_word  = [&](std::size_t i) {
        return (sliding ? i : i % (pg.page_bytes / 2)) >= v_start;
    };
    auto represented = history;
    for (std::size_t i = 0; i < represented.size(); ++i)
        if (v_word(i)) {
            represented[i] = std::bit_cast<Word>(__float2half_rn(value(history[i])));
            history[i]     = bits(__half2float(std::bit_cast<__half>(represented[i])));
        }
    auto ds = upload(device, represented), mapping = upload(device, offsets);
    const Tensor ids(mapping.span(), DType::I64, {int(offsets.size())});
    DeviceBuffer pending(device, 2 * kv * count * sizeof(Word));
    CyclicKVCacheLayerView ring;
    const int accepted = defer ? 2 : count;
    if (sliding) {
        StateImageStorage image(ds.span(), state);
        ring = CyclicKVCacheView(image, layout).layer_view(0, ids);
        Tensor pk, pv;
        if (defer) {
            pk = Tensor(pending.span(), DType::BF16, {d, 2, count, 1});
            pv = Tensor(pending.span().subspan(pk.bytes(), pk.bytes()), DType::BF16,
                        {d, 2, count, 1});
        }
        ops::grouped_sliding_attention(input, batch, norm, ring, out, arena, cuda, pk, pv);
        if (defer) {
            context.synchronize();
            std::vector<Word> interim(history.size());
            ds.copy_to_host(interim.data(), ds.size());
            if (interim != represented)
                throw std::runtime_error("speculative suffix polluted ring");
            auto da = upload(device, std::vector<int>{accepted});
            ops::commit_sliding_kv(pk, pv, positions, Tensor(da.span(), DType::I32, {1}), ring,
                                   cuda);
            context.synchronize();
        }
    } else {
        const PagedRecordView records{ds.span(), ids.view({pages, 1}), page};
        const PagedKVBatchLayerView cache{
            {records, pg.planes[0]}, {records, pg.planes[1]}, {}, {}, d, 2,
            KvCacheStorage::BFloat16};
        ops::grouped_paged_attention(input, batch, norm, cache, Tensor(dt.span(), DType::I32, {1}),
                                     out, arena, cuda);
    }
    context.synchronize();
    dy.copy_to_host(y.data(), dy.size());
    std::vector<Word> normalized(x.size());
    dx.copy_to_host(normalized.data(), dx.size());
    for (int i = 0; i < count; ++i) {
        const auto v = i * width + q + kv;
        if (!std::equal(x.begin() + v, x.begin() + v + kv, normalized.begin() + v))
            throw std::runtime_error("current V differs from a round trip through the cache");
    }
    const auto index = [&](int p, int h, int channel, bool v) -> std::size_t {
        if (sliding)
            return (v ? ring.v : ring.k).field.tensor.region.offset / 2 +
                   (h * window + p % window) * d + channel;
        return offsets[p / page] / 2 + pg.planes[v].tensor.region.offset / 2 +
               (h * page + p % page) * d + channel;
    };
    const auto at = [&](int p, int h, int channel, bool v) {
        return value(p < past ? history[index(p, h, channel, v)]
                              : x[(p - past) * width + q + v * kv + h * d + channel]);
    };
    double error2 = 0, ref2 = 0, worst = 0;
    for (int t = 0; t < count; ++t) {
        if (count > 16 && t != 0 && t != count / 2 && t != count - 1) continue;
        const int end = past + t, begin = sliding ? std::max(0, end - window + 1) : 0;
        for (int h = 0; h < 32; ++h) {
            const auto* head = x.data() + t * width + h * d;
            std::vector<double> logits;
            for (int p = begin; p <= end; ++p) {
                double dot = 0;
                for (int i = 0; i < d; ++i) dot += double(value(head[i])) * at(p, h / 16, i, false);
                logits.push_back(dot / std::sqrt(double(d)));
            }
            const double high = *std::max_element(logits.begin(), logits.end());
            double z          = 0;
            for (auto& l : logits) z += l = std::exp(l - high);
            for (int i = 0; i < d; ++i) {
                double v = 0;
                for (int p = begin; p <= end; ++p) v += logits[p - begin] * at(p, h / 16, i, true);
                const double g        = value(head[q + 2 * kv + i]);
                const double expected = rounded(rounded(v / z) * rounded(1. / (1. + std::exp(-g))));
                const double diff     = value(y[t * q + h * d + i]) - expected;
                worst                 = std::max(worst, std::abs(diff));
                error2 += diff * diff;
                ref2 += expected * expected;
            }
        }
    }
    const double relative = std::sqrt(error2 / ref2);
    std::cout << (sliding ? "sliding" : "global") << " past=" << past << " count=" << count
              << " accepted=" << accepted << " max_abs=" << worst << " rel_l2=" << relative << '\n';
    if (!(relative < .012 && worst < .02)) throw std::runtime_error("attention mismatch");
    std::vector<Word> actual(history.size());
    ds.copy_to_host(actual.data(), ds.size());
    for (int t = 0; t < accepted; ++t)
        for (int v = 0; v < 2; ++v)
            for (int j = 0; j < kv; ++j)
                history[index(past + t, j / d, j % d, v)] = x[t * width + q + v * kv + j];
    for (std::size_t i = 0; i < history.size(); ++i)
        if (!(std::abs(value(history[i]) - (v_word(i)
                                                ? __half2float(std::bit_cast<__half>(actual[i]))
                                                : value(actual[i]))) <= .02f))
            throw std::runtime_error("key/value cache mismatch");
}
} // namespace

int main() {
    try {
        DeviceContext device;
        exercise(device, false, 1, 63, false);
        exercise(device, false, 6, 125, false);
        exercise(device, false, 3, 8191, false);
        exercise(device, false, 128, 3, false);
        exercise(device, true, 1, 2048, false);
        exercise(device, true, 8, 2046, true);
        exercise(device, true, 65, 2046, false);
        exercise(device, true, 2057, 2055, false);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
