kernel gelu_tanh_approx<T: float>(
    x: in tensor<T>[N],
    out: out tensor<T>[N],
) {
    parallel i in 0..N {
        let v = cast<f32>(x[i]);
        let v3 = v * v * v;
        let inner = 0.7978845608028654 * fma(0.044715, v3, v);
        let y = 0.5 * v * (1.0 + tanh(inner));
        out[i] = cast<T>(y);
    }
}
