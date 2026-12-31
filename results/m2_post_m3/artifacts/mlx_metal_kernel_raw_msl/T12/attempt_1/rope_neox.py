import mlx.core as mx


def build_kernel():
    source = r"""
    const uint D = uint(x_shape[x_ndim - 1]);
    const uint S = uint(x_shape[x_ndim - 2]);
    const uint half_d = D / 2u;
    uint total = 1u;
    for (int d = 0; d < x_ndim; ++d) { total *= uint(x_shape[d]); }
    const uint npairs = total / 2u;
    const uint idx = thread_position_in_grid.x;
    if (idx >= npairs) return;

    const uint i = idx % half_d;
    const uint r = idx / half_d;      // flattened (b, h, s) row
    const uint s = r % S;

    const float c  = static_cast<float>(cos_t[s * half_d + i]);
    const float sn = static_cast<float>(sin_t[s * half_d + i]);
    const uint base = r * D + i;
    const float x1 = static_cast<float>(x[base]);
    const float x2 = static_cast<float>(x[base + half_d]);
    out[base]          = static_cast<T>(x1 * c - x2 * sn);
    out[base + half_d] = static_cast<T>(x2 * c + x1 * sn);
    """
    return mx.fast.metal_kernel(
        name="rope_neox_k",
        input_names=["x", "cos_t", "sin_t"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, cos, sin, offset=0, **scalars):
    # cos/sin tables are already [S, D/2] for the positions to rotate.
    npairs = x.size // 2
    tg = 256
    grid_x = ((npairs + tg - 1) // tg) * tg
    cos = cos.astype(x.dtype) if cos.dtype != x.dtype else cos
    sin = sin.astype(x.dtype) if sin.dtype != x.dtype else sin
    outs = kernel(
        inputs=[x, cos, sin],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
