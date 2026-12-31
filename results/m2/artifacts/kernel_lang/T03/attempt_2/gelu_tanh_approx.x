kernel gelu_tanh_approx<T: float>(
    x: in tensor<T>[M, D],
    out: out tensor<T>[M, D],
) {
    parallel (r, c) in (0..M, 0..D) {
        let v = cast<f32>(x[r, c]);
        let v3 = v * v * v;
        let inner = 0.7978845608028654 * fma(0.044715, v3, v);
        let y = 0.5 * v * (1.0 + tanh(inner));
        out[r, c] = cast<T>(y);
    }
}
