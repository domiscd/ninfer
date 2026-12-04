#pragma once
#include "core/platform.h"

namespace ninfer::ops::detail::qsa {

template <int QueryHeads, int KvHeads>
struct HeadGeometry {
    static_assert((QueryHeads == 12 && KvHeads == 1) || (QueryHeads == 16 && KvHeads == 2) ||
                  (QueryHeads == 24 && KvHeads == 2) || (QueryHeads == 24 && KvHeads == 4));
    static constexpr int query_heads = QueryHeads;
    static constexpr int kv_heads    = KvHeads;
    static constexpr int ratio       = QueryHeads / KvHeads;
};

// Represented head geometries. Each Op admits only its implemented profiles.
inline constexpr bool supported_kv_heads(int kv) {
    if (kv == 1 || kv == 2) return true;
#if NINFER_TARGET_RTX5090
    if (kv == 4) return true;
#endif
    return false;
}

inline constexpr bool supported_head_geometry(int query, int kv) {
    if (kv == 1) return query == 12;
    if (kv == 2) return query == 16 || query == 24;
#if NINFER_TARGET_RTX5090
    if (kv == 4) return query == 24;
#endif
    return false;
}

} // namespace ninfer::ops::detail::qsa
