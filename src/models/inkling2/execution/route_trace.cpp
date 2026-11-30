#include "models/inkling2/execution/route_trace.h"

#include "core/device.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::models::inkling2::execution {

RouteTrace::RouteTrace(Tensor device, std::int32_t* host, std::uint32_t top_k,
                       std::uint32_t experts)
    : device_(device), host_(host), top_k_(static_cast<std::int32_t>(top_k)),
      columns_(top_k ? device.ne[0] / static_cast<std::int32_t>(top_k) : 0),
      visits_(static_cast<std::uint32_t>(device.ne[1])), experts_(experts) {
    if (device_.dtype != DType::I32 || device_.data == nullptr || host_ == nullptr ||
        top_k_ <= 0 || columns_ <= 0 || device_.ne[0] != columns_ * top_k_ || visits_ == 0 ||
        !device_.is_contiguous() || experts_ == 0 ||
        experts_ > std::numeric_limits<std::uint16_t>::max())
        throw std::invalid_argument("Inkling2 routed-expert trace buffers are inconsistent");
}

Tensor RouteTrace::slice(std::uint32_t visit, std::int32_t columns) const {
    if (visit >= visits_ || columns <= 0 || columns > columns_)
        throw std::out_of_range("Inkling2 routed-expert trace slice is outside its buffer");
    auto* base = static_cast<std::int32_t*>(device_.data) +
                 static_cast<std::size_t>(visit) * top_k_ * columns_;
    return Tensor(base, device_.device, DType::I32, {top_k_, columns});
}

void RouteTrace::download(std::int32_t columns, cudaStream_t stream) const {
    if (columns <= 0 || columns > columns_)
        throw std::out_of_range("Inkling2 routed-expert trace download exceeds its columns");
    const std::size_t pitch = static_cast<std::size_t>(top_k_) * columns_ * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpy2DAsync(host_, pitch, device_.data, pitch,
                                 static_cast<std::size_t>(top_k_) * columns * sizeof(std::int32_t),
                                 visits_, cudaMemcpyDeviceToHost, stream));
}

void RouteTrace::record(ExpertRouteKind kind, std::span<const RouteTraceColumn> columns) {
    if (columns.empty() || columns.size() > static_cast<std::size_t>(columns_))
        throw std::out_of_range("Inkling2 routed-expert trace record exceeds its columns");
    RouteTraceRecord record{.kind        = kind,
                            .first_layer = 0,
                            .layer_count = static_cast<std::uint16_t>(visits_),
                            .columns     = {columns.begin(), columns.end()}};
    record.experts.reserve(columns.size() * visits_ * top_k_);
    for (const auto& column : columns) {
        if (column.source_column >= static_cast<std::uint32_t>(columns_))
            throw std::out_of_range("Inkling2 routed-expert source column exceeds the mirror");
        for (std::uint32_t visit = 0; visit < visits_; ++visit) {
            const auto* ids = host_ + static_cast<std::size_t>(visit) * top_k_ * columns_ +
                              static_cast<std::size_t>(column.source_column) * top_k_;
            // An unassigned or out-of-range id is published outside [0, experts).
            for (std::int32_t rank = 0; rank < top_k_; ++rank)
                record.experts.push_back(
                    ids[rank] >= 0 && static_cast<std::uint32_t>(ids[rank]) < experts_
                        ? static_cast<std::uint16_t>(ids[rank])
                        : std::numeric_limits<std::uint16_t>::max());
        }
    }
    records_.push_back(std::move(record));
}

std::vector<RouteTraceRecord> RouteTrace::take() noexcept { return std::exchange(records_, {}); }

} // namespace ninfer::models::inkling2::execution
