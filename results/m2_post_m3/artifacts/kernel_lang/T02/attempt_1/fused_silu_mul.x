kernel fused_silu_mul<T: float>(
    gate: in tensor<T>[M, D],
    up: in tensor<T>[M, D],
    out: out tensor<T>[M, D],
) {
    parallel (r, c) in (0..M, 0..D) {
        let g = cast<f32>(gate[r, c]);
        let u = cast<f32>(up[r, c]);
        let s = 1.0 / (1.0 + exp(-g));
        out[r, c] = cast<T>(g * s * u);
    }
}
