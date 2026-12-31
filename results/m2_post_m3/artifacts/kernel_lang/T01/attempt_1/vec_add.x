kernel vec_add<T: float>(
    a: in tensor<T>[...],
    b: in tensor<T>[...],
    out: out tensor<T>[...],
) {
    parallel i in 0..numel(a) {
        out[i] = cast<T>(cast<f32>(a[i]) + cast<f32>(b[i]));
    }
}
