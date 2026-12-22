#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/ragged.h"

namespace ninfer::ops {

/** Fixed-width rows have [width] consecutive positions, of which valid_columns[row]
 * are live. Packed rows use ragged instead. Columns are contiguous within a row.
 * An inactive row can have a negative state offset or page-table index. */
struct GroupedAttentionBatch {
    Tensor positions;
    Tensor valid_columns;
    int width;
    const RaggedSequenceView* ragged;
};

struct GroupedAttentionNorm {
    float epsilon;
    float query_scale;
    float theta; // zero disables rotation
};

/** Scratch for fixed rows (up to eight rows of sixteen positions).
 * Packed prefill requires no scratch. */
[[nodiscard]] std::size_t grouped_attention_decode_workspace_bytes(int columns);

/** In-place per-head weightless RMSNorm and query scaling for BF16 [Q,K,V,gate]
 * columns of widths 4096,256,256,4096. D=128. Optional split-half RoPE.
 * Readout is BF16 [4096,columns] of sigmoid(gate)*softmax(Q K^T / sqrt(D)) V.
 * V takes the FP16 cache rounding boundary before attention. All projections are contiguous.
 * Attention uses 16 queries per KV head. Paged KV is updated for every live position. Sliding KV
 * reads the old ring and the entire current block before replacing any slot. Supplying both pending
 * outputs defers replacement to commit_sliding_kv for speculative verification.
 * Caller owns page and ring allocation, causal history, and disjoint live rows. */
void grouped_paged_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                             GroupedAttentionNorm norm, const PagedKVBatchLayerView& cache,
                             const Tensor& tables, Tensor& out, MemoryArena& workspace,
                             CudaExecutionView execution);

void grouped_sliding_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                               GroupedAttentionNorm norm, const CyclicKVCacheLayerView& cache,
                               Tensor& out, MemoryArena& workspace, CudaExecutionView execution,
                               Tensor pending_k = {}, Tensor pending_v = {});

/** Accepted prefix per row of pending K,V [128,2,width,rows]. Zero counts skip
 * inactive rows. Only committed positions are published into the 2048-slot ring. */
void commit_sliding_kv(const Tensor& k, const Tensor& v, const Tensor& positions,
                       const Tensor& counts, const CyclicKVCacheLayerView& cache,
                       CudaExecutionView execution);

} // namespace ninfer::ops
