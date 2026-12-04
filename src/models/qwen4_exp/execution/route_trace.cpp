#include "models/qwen4_exp/execution/route_trace.h"

#include "core/device.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen4_exp::execution {

std::size_t route_trace_host_ids(std::int32_t columns, std::uint32_t slices,
                                 std::int32_t proposal_steps, std::int32_t proposal_columns,
                                 std::int32_t top_k) {
    return static_cast<std::size_t>(top_k) *
           (static_cast<std::size_t>(columns) * slices +
            static_cast<std::size_t>(proposal_steps) * static_cast<std::size_t>(proposal_columns));
}

RouteTrace::RouteTrace(Tensor device, std::int32_t* host, std::uint32_t text_layers, bool mtp,
                       std::int32_t proposal_steps, std::int32_t proposal_columns,
                       std::int32_t top_k, std::int32_t routed_experts)
    : device_(device), host_(host), text_layers_(text_layers),
      slices_(text_layers + (mtp ? 1U : 0U)), top_k_(top_k), routed_experts_(routed_experts),
      columns_(top_k > 0 ? device.ne[0] / top_k : 0), proposal_steps_(mtp ? proposal_steps : 0),
      proposal_columns_(mtp ? proposal_columns : 0) {
    if (device_.dtype != DType::I32 || device_.data == nullptr || host_ == nullptr ||
        text_layers_ == 0 || top_k_ <= 0 || routed_experts_ <= 0 || columns_ <= 0 ||
        device_.ne[0] != columns_ * top_k_ ||
        device_.ne[1] != static_cast<std::int32_t>(slices_) || !device_.is_contiguous() ||
        proposal_steps_ < 0 || proposal_columns_ < 0) {
        throw std::invalid_argument("routed-expert trace buffers are inconsistent");
    }
}

Tensor RouteTrace::slice(std::uint32_t layer, std::int32_t columns) const {
    if (layer >= slices_ || columns <= 0 || columns > columns_) {
        throw std::out_of_range("routed-expert trace slice is outside the planned buffer");
    }
    auto* base = static_cast<std::int32_t*>(device_.data) +
                 static_cast<std::size_t>(layer) * top_k_ * columns_;
    return Tensor(base, device_.device, DType::I32, {top_k_, columns});
}

void RouteTrace::download_text(std::int32_t columns, cudaStream_t stream) const {
    if (columns <= 0 || columns > columns_) {
        throw std::out_of_range("routed-expert trace download exceeds the planned columns");
    }
    const std::size_t pitch = static_cast<std::size_t>(top_k_) * columns_ * sizeof(int);
    CUDA_CHECK(cudaMemcpy2DAsync(host_, pitch, device_.data, pitch,
                                 static_cast<std::size_t>(top_k_) * columns * sizeof(int),
                                 text_layers_, cudaMemcpyDeviceToHost, stream));
}

void RouteTrace::download_proposal(std::int32_t step, std::int32_t columns,
                                   cudaStream_t stream) const {
    if (step < 0 || step >= proposal_steps_ || columns <= 0 || columns > proposal_columns_ ||
        columns > columns_) {
        throw std::out_of_range("routed-expert proposal trace is outside the planned slots");
    }
    std::int32_t* destination = host_ + static_cast<std::size_t>(top_k_) *
                                            (static_cast<std::size_t>(columns_) * slices_ +
                                             static_cast<std::size_t>(step) * proposal_columns_);
    CUDA_CHECK(cudaMemcpyAsync(destination, slice(mtp_layer(), columns).data,
                               static_cast<std::size_t>(top_k_) * columns * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
}

std::uint16_t RouteTrace::expert(std::int32_t id) const {
    if (id < 0 || id >= routed_experts_) {
        throw std::logic_error("routed-expert trace holds an expert id outside [0," +
                               std::to_string(routed_experts_) + ")");
    }
    return static_cast<std::uint16_t>(id);
}

void RouteTrace::record_text(ExpertRouteKind kind, std::span<const RouteTraceColumn> columns) {
    if (columns.empty() || columns.size() > static_cast<std::size_t>(columns_)) {
        throw std::out_of_range("routed-expert trace record exceeds the planned columns");
    }
    RouteTraceRecord record{.kind        = kind,
                            .first_layer = 0,
                            .layer_count = static_cast<std::uint16_t>(text_layers_),
                            .columns     = {columns.begin(), columns.end()}};
    record.experts.reserve(columns.size() * text_layers_ * top_k_);
    for (std::size_t column = 0; column < columns.size(); ++column) {
        if (columns[column].source_column >= static_cast<std::uint32_t>(columns_))
            throw std::out_of_range("routed-expert source column exceeds the mirrored buffer");
        for (std::uint32_t layer = 0; layer < text_layers_; ++layer) {
            const std::int32_t* ids = host_ +
                                      static_cast<std::size_t>(layer) * top_k_ * columns_ +
                                      columns[column].source_column * top_k_;
            for (std::int32_t rank = 0; rank < top_k_; ++rank) {
                record.experts.push_back(expert(ids[rank]));
            }
        }
    }
    records_.push_back(std::move(record));
}

void RouteTrace::record_proposal(std::int32_t step, std::span<const RouteTraceColumn> columns) {
    if (step < 0 || step >= proposal_steps_ || columns.empty() ||
        columns.size() > static_cast<std::size_t>(proposal_columns_)) {
        throw std::out_of_range("routed-expert proposal record does not match its slots");
    }
    const std::int32_t* slots =
        host_ + static_cast<std::size_t>(top_k_) * columns_ * slices_;
    RouteTraceRecord record{
        .kind        = ExpertRouteKind::MtpProposal,
        .first_layer = static_cast<std::uint16_t>(mtp_layer()),
        .layer_count = 1,
        .columns     = {columns.begin(), columns.end()}};
    record.experts.reserve(columns.size() * top_k_);
    const std::int32_t* ids =
        slots + static_cast<std::size_t>(step) * proposal_columns_ * top_k_;
    for (const auto& column : columns) {
        if (column.source_column >= static_cast<std::uint32_t>(proposal_columns_))
            throw std::out_of_range("routed-expert proposal row exceeds its mirrored slot");
        for (std::int32_t rank = 0; rank < top_k_; ++rank)
            record.experts.push_back(expert(ids[column.source_column * top_k_ + rank]));
    }
    records_.push_back(std::move(record));
}

std::vector<RouteTraceRecord> RouteTrace::take() noexcept {
    std::vector<RouteTraceRecord> out;
    out.swap(records_);
    return out;
}

} // namespace ninfer::models::qwen4_exp::execution
