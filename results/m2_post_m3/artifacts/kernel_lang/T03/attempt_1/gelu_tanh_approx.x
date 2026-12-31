kernel gelu_tanh_approx<T: float>(
    x: in tensor<T>[...],
    out: out tensor<T>[...],
) {
    parallel i in 0..numel(x) {
        let v = cast<f32>(x[i]);
        out[i] = cast<T>(gelu(v));
    }
}
