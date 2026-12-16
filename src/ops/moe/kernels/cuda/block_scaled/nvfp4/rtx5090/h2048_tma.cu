#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_tma.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma {
namespace {

template <class S, bool StreamWeights, int BlocksPerSm>
void dispatch_tma_contract(const ExpertMatrixDeviceView& bank, float input_divisor,
                           float product_divisor, const Storage& storage, int max_jobs, int tokens,
                           bool pdl_dependent, CudaExecutionView execution) {
    // At Step=128 (64-byte K boxes), L2 128B promotion prefetches the adjacent K-step into L2.
    // At Step=256 (128-byte K boxes), TMA already loads full 128-byte contiguous lines.
    constexpr auto promotion = (S::step_k == 128) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                  : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    launch_tma_schedule<S, StreamWeights, promotion, BlocksPerSm>(
        bank, input_divisor, product_divisor, storage, max_jobs, tokens, S::gate, pdl_dependent,
        execution);
}

} // namespace

bool supports_bank(const ExpertBankDeviceView& bank) {
    return affine_matrix(bank.gate_up, kH, 2 * kI) && affine_matrix(bank.down, kI, kH);
}

void launch_contract(bool gate, int columns, const ExpertMatrixDeviceView& bank,
                     float input_divisor, float product_divisor, const Storage& storage,
                     int max_jobs, int tokens, bool pdl_dependent, CudaExecutionView execution) {
    switch (columns) {
    case 32:
        if (gate) {
            // M = 17..127 (C=8 DFlash2 T=64): non-persistent 96-thread 32x64 TMA with L2 128B
            // promotion (zero work-cursor contention, zero task_ring sync, zero evict_first).
            dispatch_tma_contract<TmaSchedule<true, 32, 64, 2, 2, 1, false, 128>, false, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, pdl_dependent,
                execution);
        } else {
            // Non-persistent 160-thread 32x128 TMA with L2 128B promotion.
            dispatch_tma_contract<TmaSchedule<false, 32, 128, 2, 4, 1, false, 128>, false, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, pdl_dependent,
                execution);
        }
        return;
    case 64:
        if (gate) {
            // M = 128..511 (C=16 T=128, C=32 T=256): 46.2 KiB SMEM (3 stages) -> 2 CTAs/SM.
            dispatch_tma_contract<TmaSchedule<true, 64, 64, 3, 2, 2, true, 128>, false, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, pdl_dependent,
                execution);
        } else {
            // Non-persistent 288-thread 64x128 TMA with L2 128B promotion.
            dispatch_tma_contract<TmaSchedule<false, 64, 128, 2, 4, 2, false, 128>, false, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, pdl_dependent,
                execution);
        }
        return;
    case 128:
        if (gate) {
            // M >= 512 (wide prefill): 84.0 KiB SMEM (Features=128, Step=128, Stages=3,
            // 16 consumer warps + 4 producer warps) -> 1 CTA/SM.
            dispatch_tma_contract<TmaSchedule<true, 128, 128, 3, 4, 4, true, 128>, true, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, pdl_dependent,
                execution);
        } else {
            // 72.0 KiB SMEM (Features=128, Step=256, SWIZZLE_128B, 2 steps, 16 consumer warps) -> 1 CTA/SM.
            dispatch_tma_contract<TmaSchedule<false, 128, 128, 2, 4, 4, true, 256>, true, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, pdl_dependent,
                execution);
        }
        return;
    default:
        throw std::logic_error("nvfp4_h2048: invalid TMA column tile");
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma
