#include "ninfer/ops/sequence.h"
#include "ops/common/host/operands.h"

#include <climits>

namespace ninfer::ops {
namespace {

constexpr int kCandidates = 16;

struct ProposalPlanes {
    std::int32_t* ids;
    float* q;
    std::int64_t id_column, id_row, q_column, q_row;
};

__global__ void substitute_proposals_kernel(const std::int32_t* replacement, int replacement_rows,
                                            const std::int32_t* counts, std::int32_t* drafts,
                                            std::int64_t draft_column, std::int64_t draft_row,
                                            ProposalPlanes planes, int limit) {
    const std::int64_t row = blockIdx.x;
    const int count        = min(max(counts[row], 0), limit);
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        const auto token                           = replacement[row * replacement_rows + j];
        drafts[row * draft_row + j * draft_column] = token;
        if (!planes.ids) continue;
        auto* ids = planes.ids + row * planes.id_row + j * planes.id_column;
        auto* q   = planes.q + row * planes.q_row + j * planes.q_column;
        ids[0]    = token;
        q[0]      = 1.0F;
#pragma unroll
        for (int c = 1; c < kCandidates; ++c) {
            ids[c] = INT_MAX;
            q[c]   = 0.0F;
        }
    }
}

void candidate_plane(const Tensor& plane, DType dtype, int steps, int batch, const char* op,
                     const char* name, Device device) {
    common::operand::strided_tensor(plane, dtype, {kCandidates, steps, batch}, 4, op, name,
                                    device);
    if (plane.nb[0] != 4)
        throw std::invalid_argument(std::string(op) + ": candidates must be contiguous in " + name);
}

} // namespace

void substitute_proposals(const Tensor& replacement, const Tensor& counts, Tensor& drafts,
                          Tensor& candidate_ids, Tensor& proposal_q, CudaExecutionView execution) {
    using namespace common::operand;
    constexpr const char* op = "substitute_proposals";
    const auto device        = execution.device();
    const int rows = replacement.ne[0], batch = replacement.ne[1], steps = drafts.ne[0];
    if (rows < 1 || batch < 1 || steps < 1)
        throw std::invalid_argument(std::string(op) + ": invalid proposal geometry");
    tensor(replacement, DType::I32, {rows, batch}, 4, op, "replacement", device);
    tensor(counts, DType::I32, {batch}, 4, op, "counts", device);
    strided_tensor(drafts, DType::I32, {steps, batch}, 4, op, "drafts", device);
    const bool sparse = candidate_ids.data != nullptr;
    if (sparse != (proposal_q.data != nullptr))
        throw std::invalid_argument(std::string(op) + ": incomplete sparse proposal planes");
    std::array<Range, 3> writes{strided_range(drafts, op)};
    std::size_t outputs = 1;
    if (sparse) {
        candidate_plane(candidate_ids, DType::I32, steps, batch, op, "candidate IDs", device);
        candidate_plane(proposal_q, DType::FP32, steps, batch, op, "proposal q", device);
        writes[outputs++] = strided_range(candidate_ids, op);
        writes[outputs++] = strided_range(proposal_q, op);
    }
    const std::array reads{range(replacement, op), range(counts, op)};
    for (std::size_t i = 0; i < outputs; ++i) {
        for (const auto read : reads)
            if (overlaps(writes[i], read))
                throw std::invalid_argument(std::string(op) + ": outputs overlap an input");
        for (std::size_t j = i + 1; j < outputs; ++j)
            if (overlaps(writes[i], writes[j]))
                throw std::invalid_argument(std::string(op) + ": outputs overlap each other");
    }
    const ProposalPlanes planes{
        static_cast<std::int32_t*>(candidate_ids.data),
        static_cast<float*>(proposal_q.data),
        sparse ? candidate_ids.nb[1] / 4 : 0,
        sparse ? candidate_ids.nb[2] / 4 : 0,
        sparse ? proposal_q.nb[1] / 4 : 0,
        sparse ? proposal_q.nb[2] / 4 : 0,
    };
    substitute_proposals_kernel<<<batch, 32, 0, execution.stream()>>>(
        static_cast<const std::int32_t*>(replacement.data), rows,
        static_cast<const std::int32_t*>(counts.data), static_cast<std::int32_t*>(drafts.data),
        drafts.nb[0] / 4, drafts.nb[1] / 4, planes, std::min(rows, steps));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
