import mlx.core as mx

_SOURCE = r"""
uint total = 1u;
for (int d = 0; d < gate_ndim; ++d) { total *= uint(gate_shape[d]); }
const uint base = thread_position_in_grid.x * 4u;
if (base + 3u < total) {
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        uint idx = base + u;
        float g = static_cast<float>(gate[idx]);
        float uv = static_cast<float>(up[idx]);
        float s = 1.0f / (1.0f + metal::exp(-g));
        out[idx] = static_cast<T>(g * s * uv);
    }
} else {
    for (uint u = 0u; u < 4u; ++u) {
        uint idx = base + u;
        if (idx < total) {
            float g = static_cast<float>(gate[idx]);
            float uv = static_cast<float>(up[idx]);
            float s = 1.0f / (1.0f + metal::exp(-g));
            out[idx] = static_cast<T>(g * s * uv);
        }
    }
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="fused_silu_mul",
        input_names=["gate", "up"],
        output_names=["out"],
        source=_SOURCE,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, gate, up, **scalars):
    total = 1
    for s in gate.shape:
        total *= int(s)
    n_threads = (total + 3) // 4
    tg = 256
    grid_x = ((n_threads + tg - 1) // tg) * tg
    outs = kernel(
        inputs=[gate, up],
        template=[("T", gate.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )
    return outs[0]
