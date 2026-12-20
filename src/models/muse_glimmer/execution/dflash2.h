#pragma once

#include "models/muse_glimmer/execution/batch.h"
#include "models/muse_glimmer/execution/parameters.h"
#include "models/muse_glimmer/state/context.h"
#include "core/arena.h"
#include "ninfer/ops/sampling.h"

namespace ninfer::models::muse_glimmer::execution {

struct DFlash2Execution {
    const StateViews& states;
    MemoryArena& arena;
};

struct DFlash2Proposal {
    Tensor anchors, base_positions, live_rows, columns, drafts, confidences, candidate_ids,
        proposal_q;
    const ops::SamplingConfig* sampling;
};

void append_dflash2(const Parameters&, DFlash2Execution, const BatchView&, Tensor aux,
                    const Tensor& accepted, const ops::RaggedSequenceView*, CudaExecutionView);

void propose_dflash2(const Parameters&, DFlash2Execution, const BatchView&, const DFlash2Proposal&,
                     CudaExecutionView);

} // namespace ninfer::models::muse_glimmer::execution
