#include "ninfer/ops/vision_patch.h"
#include "ops/common/host/operands.h"

#include <array>
#include <cuda_bf16.h>

namespace ninfer::ops {
namespace {

using B = __nv_bfloat16;

__device__ void rotate(const B* packed, const B* bias, B* out, int i, float c, float s) {
    const float x = __bfloat162float(__hadd(packed[i], bias[i]));
    const float y = __bfloat162float(__hadd(packed[i + 48], bias[i + 48]));
    out[i]        = __float2bfloat16(x * c - y * s);
    out[i + 48]   = __float2bfloat16(x * s + y * c);
}

__global__ void split(const B* __restrict__ packed, const B* qb, const B* kb, const B* vb,
                      const int2* positions, B* q, B* k, B* v) {
    const auto t      = std::size_t(blockIdx.x);
    const int2 pos    = positions[t];
    const int f       = threadIdx.x % 48;
    const float angle = float(f < 24 ? pos.x : pos.y) * powf(10000.f, -float(f % 24) / 24.f);
    float s, c;
    sincosf(angle, &s, &c);
    s               = __bfloat162float(__float2bfloat16(s));
    c               = __bfloat162float(__float2bfloat16(c));
    const auto* src = packed + t * 4608;
    for (int head = threadIdx.x / 48; head < 16; head += 4) {
        const int i = head * 96 + f;
        rotate(src, qb, q + t * 1536, i, c, s);
        rotate(src + 1536, kb, k + t * 1536, i, c, s);
        v[t * 1536 + i]      = __hadd(src[3072 + i], vb[i]);
        v[t * 1536 + i + 48] = __hadd(src[3072 + i + 48], vb[i + 48]);
    }
}

__global__ void shuffle(const unsigned short* x, const int4* rows, ushort4* output) {
    const auto t   = std::size_t(blockIdx.x);
    const int4 src = rows[t];
    for (int h = threadIdx.x; h < 1536; h += blockDim.x)
        output[t * 1536 + h] = make_ushort4(x[1536ULL * src.x + h], x[1536ULL * src.y + h],
                                            x[1536ULL * src.z + h], x[1536ULL * src.w + h]);
}

struct Check {
    const char* op;
    Device device;

    common::operand::Range operator()(const Tensor& t, std::initializer_list<int> shape,
                                      const char* name, DType type = DType::BF16) const {
        common::operand::tensor(t, type, shape, 16, op, name, device);
        return common::operand::range(t, op);
    }
};

} // namespace

void vision_qkv_bias_rope(const Tensor& packed, const Tensor& qb, const Tensor& kb,
                          const Tensor& vb, const Tensor& positions, Tensor& q, Tensor& k,
                          Tensor& v, CudaExecutionView execution) {
    const int n = packed.ne[1];
    const Check check{"vision_qkv_bias_rope", execution.device()};
    const std::array ranges{check(packed, {4608, n}, "packed"),
                            check(qb, {1536}, "query bias"),
                            check(kb, {1536}, "key bias"),
                            check(vb, {1536}, "value bias"),
                            check(positions, {2, n}, "positions", DType::I32),
                            check(q, {96, 16, n}, "q"),
                            check(k, {96, 16, n}, "k"),
                            check(v, {96, 16, n}, "v")};
    common::operand::disjoint(ranges, check.op);
    split<<<n, 192, 0, execution.stream()>>>(
        static_cast<const B*>(packed.data), static_cast<const B*>(qb.data),
        static_cast<const B*>(kb.data), static_cast<const B*>(vb.data),
        static_cast<const int2*>(positions.data), static_cast<B*>(q.data), static_cast<B*>(k.data),
        static_cast<B*>(v.data));
    CUDA_CHECK(cudaGetLastError());
}

void vision_pixel_shuffle(const Tensor& patches, const Tensor& rows, Tensor& output,
                          CudaExecutionView execution) {
    const int f = output.ne[1];
    if (f <= 0 || f > INT32_MAX / 4) throw std::invalid_argument("vision_pixel_shuffle: invalid F");
    const Check check{"vision_pixel_shuffle", execution.device()};
    const std::array ranges{check(patches, {1536, 4 * f}, "patches"),
                            check(rows, {4, f}, "rows", DType::I32),
                            check(output, {6144, f}, "output")};
    common::operand::disjoint(ranges, check.op);
    shuffle<<<f, 256, 0, execution.stream()>>>(static_cast<const unsigned short*>(patches.data),
                                               static_cast<const int4*>(rows.data),
                                               static_cast<ushort4*>(output.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
