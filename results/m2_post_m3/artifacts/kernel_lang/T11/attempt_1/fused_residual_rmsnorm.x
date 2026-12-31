kernel fused_residual_rmsnorm<T: float>(
    x: in tensor<T>[M, D],
    residual: in tensor<T>[M, D],
    weight: in tensor<T>[D],
    eps: scalar<f32>,
    normed: out tensor<T>[M, D],
    updated_residual: out tensor<T>[M, D],
) {
    parallel r in 0..M {
        let sum_sq = reduce_sum<f32>(c in 0..D) {
            let s = cast<T>(cast<f32>(x[r, c]) + cast<f32>(residual[r, c]));
            let v = cast<f32>(s);
            v * v
        };
        let inv = rsqrt(sum_sq / cast<f32>(D) + eps);
        for c in 0..D {
            let s = cast<T>(cast<f32>(x[r, c]) + cast<f32>(residual[r, c]));
            updated_residual[r, c] = s;
            normed[r, c] = cast<T>(cast<f32>(s) * inv * cast<f32>(weight[c]));
        }
    }
}
