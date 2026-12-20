#pragma once

#include "core/context_pool.h"
#include "models/muse_glimmer/program/planning.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::muse_glimmer::detail {
class RankProgramImpl;

[[nodiscard]] std::size_t graph_context_bytes(const ExecutionPlan&);

class GraphInputs {
public:
    explicit GraphInputs(RankProgramImpl&);
    ~GraphInputs();
    GraphInputs(const GraphInputs&)            = delete;
    GraphInputs& operator=(const GraphInputs&) = delete;

    void prepare();
    void set(std::int32_t rows, std::int32_t width, std::int32_t steps);

private:
    RankProgramImpl& owner_;
    std::unique_ptr<ContextPool> records_;
    std::vector<AllocationId> allocations_;
    std::vector<std::int64_t> states_;
    PinnedHostBuffer mapping_;
};

} // namespace ninfer::models::muse_glimmer::detail
