kernel rmsnorm<T: float>(
    x: in tensor<T>[M, D],
    weight: in tensor<T>[D],
    eps: scalar<f32>,
    out: out tensor<T>[M, D],
) {
    parallel r in 0..M {
        let sum_sq = reduce_sum<f32>(c in 0..D) {
            let v = cast<f32>(x[r, c]);
            v * v
        };
        let inv_rms = rsqrt(sum_sq / cast<f32>(D) + eps);
        for c in 0..D {
            out[r, c] = cast<T>(cast<f32>(x[r, c]) * inv_rms * cast<f32>(weight[c]));
        }
    }
}
