import mlx.core as mx


def build_kernel():
    header = r"""
template <typename T> inline float rnd1(float f) {
    return static_cast<float>(static_cast<T>(f));
}
template <typename T> inline float4 rnd4(float4 v) {
    return float4(rnd1<T>(v.x), rnd1<T>(v.y), rnd1<T>(v.z), rnd1<T>(v.w));
}
template <typename T> inline float4 ld4(const device T* p) {
    if (sizeof(T) == 4) {
        return *((const device float4*)p);
    }
    uint2 u = *((const device uint2*)p);
    if (metal::is_same<T, half>::value) {
        half2 a = as_type<half2>(u.x);
        half2 b = as_type<half2>(u.y);
        return float4(float(a.x), float(a.y), float(b.x), float(b.y));
    }
    return float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                  as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
}
template <typename T> inline float4 ld4(const constant T* p) {
    return float4(static_cast<float>(p[0]), static_cast<float>(p[1]),
                  static_cast<float>(p[2]), static_cast<float>(p[3]));
}
inline uint bf16_bits(float f) {
    uint b = as_type<uint>(f);
    return (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
}
template <typename T> inline void st4(device T* p, float4 v) {
    if (sizeof(T) == 4) {
        *((device float4*)p) = v;
        return;
    }
    uint2 u;
    if (metal::is_same<T, half>::value) {
        u.x = as_type<uint>(half2(half(v.x), half(v.y)));
        u.y = as_type<uint>(half2(half(v.z), half(v.w)));
    } else {
        u.x = bf16_bits(v.x) | (bf16_bits(v.y) << 16);
        u.y = bf16_bits(v.z) | (bf16_bits(v.w) << 16);
    }
    *((device uint2*)p) = u;
}
"""
    source = r"""
    const uint D = uint(x_shape[x_ndim - 1]);
    uint M = 1u;
    for (int d = 0; d < x_ndim - 1; ++d) { M *= uint(x_shape[d]); }
    const uint row = threadgroup_position_in_grid.x;
    if (row >= M) return;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tpg = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sid = simdgroup_index_in_threadgroup;
    const uint num_simds = (tpg + 31u) / 32u;
    const uint base = row * D;

    threadgroup float scratch[32];
    threadgroup float bcast;

    if ((D & 3u) == 0u) {
        const uint V = D >> 2;
        float4 vals[4];
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint c = tid + i * tpg;
            float4 v = float4(0.0f);
            if (c < V) {
                float4 a = ld4<T>(x + base + c * 4u);
                float4 b = ld4<T>(residual + base + c * 4u);
                v = rnd4<T>(a + b);
                st4<T>(updated_residual + base + c * 4u, v);
            }
            vals[i] = v;
            acc += metal::dot(v, v);
        }
        for (uint c = tid + 4u * tpg; c < V; c += tpg) {
            float4 a = ld4<T>(x + base + c * 4u);
            float4 b = ld4<T>(residual + base + c * 4u);
            float4 v = rnd4<T>(a + b);
            st4<T>(updated_residual + base + c * 4u, v);
            acc += metal::dot(v, v);
        }
        acc = metal::simd_sum(acc);
        if (num_simds > 1u) {
            if (lane == 0u) scratch[sid] = acc;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (sid == 0u) {
                float s = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
                if (lane == 0u) bcast = s;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            acc = bcast;
        }
        const float inv = metal::rsqrt(acc / float(D) + eps[0]);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint c = tid + i * tpg;
            if (c < V) {
                float4 w = ld4<T>(weight + c * 4u);
                st4<T>(out_normed + base + c * 4u, vals[i] * inv * w);
            }
        }
        for (uint c = tid + 4u * tpg; c < V; c += tpg) {
            float4 v = ld4<T>(updated_residual + base + c * 4u);
            float4 w = ld4<T>(weight + c * 4u);
            st4<T>(out_normed + base + c * 4u, v * inv * w);
        }
        return;
    }

    // Scalar path for D not divisible by 4.
    float vals[16];
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint c = tid + i * tpg;
        float v = 0.0f;
        if (c < D) {
            T r = static_cast<T>(static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]));
            updated_residual[base + c] = r;
            v = static_cast<float>(r);
        }
        vals[i] = v;
        acc += v * v;
    }
    for (uint c = tid + 16u * tpg; c < D; c += tpg) {
        T r = static_cast<T>(static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]));
        updated_residual[base + c] = r;
        float v = static_cast<float>(r);
        acc += v * v;
    }
    acc = metal::simd_sum(acc);
    if (num_simds > 1u) {
        if (lane == 0u) scratch[sid] = acc;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sid == 0u) {
            float v = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
            if (lane == 0u) bcast = v;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        acc = bcast;
    }
    const float inv = metal::rsqrt(acc / float(D) + eps[0]);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint c = tid + i * tpg;
        if (c < D) {
            out_normed[base + c] = static_cast<T>(vals[i] * inv * static_cast<float>(weight[c]));
        }
    }
    for (uint c = tid + 16u * tpg; c < D; c += tpg) {
        float v = static_cast<float>(updated_residual[base + c]);
        out_normed[base + c] = static_cast<T>(v * inv * static_cast<float>(weight[c]));
    }
    """
    return mx.fast.metal_kernel(
        name="fused_residual_rmsnorm",
        input_names=["x", "residual", "weight", "eps"],
        output_names=["out_normed", "updated_residual"],
        source=source,
        header=header,
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, residual, weight, eps=1e-6, **kwargs):
    shape = x.shape
    D = shape[-1]
    M = 1
    for s in shape[:-1]:
        M *= s
    if D % 4 == 0:
        V = D // 4
        tg = ((V + 3) // 4 + 31) // 32 * 32
    else:
        tg = ((D + 15) // 16 + 31) // 32 * 32
    tg = max(32, min(1024, tg))
    eps_arr = mx.array([eps], dtype=mx.float32)
    outs = kernel(
        inputs=[x, residual, weight, eps_arr],
        template=[("T", x.dtype)],
        grid=(M * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[x.dtype, x.dtype],
    )
    return (outs[0], outs[1])
