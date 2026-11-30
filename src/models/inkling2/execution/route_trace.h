#pragma once

// Fork: optional routed-expert trace. Each logical MoE visit of a traced forward copies its
// top-k selection into one device slice; the Program mirrors the slices into pinned host memory
// before the forward's host synchronization and turns the mirror into records after it.

#include "core/tensor.h"
#include "models/inkling2/route_trace.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::inkling2::execution {

class RouteTrace {
public:
    // `device` is I32 [top_k * columns, visits]; `host` holds as many pinned ids.
    RouteTrace(Tensor device, std::int32_t* host, std::uint32_t top_k, std::uint32_t experts);

    [[nodiscard]] std::int32_t columns() const noexcept { return columns_; }

    // I32 [top_k, columns] device slice of one logical visit.
    [[nodiscard]] Tensor slice(std::uint32_t visit, std::int32_t columns) const;

    // Mirrors every visit's first `columns` columns into pinned host memory.
    void download(std::int32_t columns, cudaStream_t stream) const;

    // Records mirrored columns; call after the forward's host synchronization.
    void record(ExpertRouteKind kind, std::span<const RouteTraceColumn> columns);

    [[nodiscard]] std::vector<RouteTraceRecord> take() noexcept;

private:
    Tensor device_;
    std::int32_t* host_;
    std::int32_t top_k_, columns_;
    std::uint32_t visits_, experts_;
    std::vector<RouteTraceRecord> records_;
};

} // namespace ninfer::models::inkling2::execution
