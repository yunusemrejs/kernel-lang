kernel layernorm<T: float>(
    x: in tensor<T>[M, D],
    weight: in tensor<T>[D],
    bias: in tensor<T>[D],
    eps: scalar<f32>,
    out: out tensor<T>[M, D],
) {
    parallel r in 0..M {
        let s = reduce_sum<f32>(c in 0..D) {
            cast<f32>(x[r, c])
        };
        let mu = s / cast<f32>(D);
        let sq = reduce_sum<f32>(c in 0..D) {
            let d = cast<f32>(x[r, c]) - mu;
            d * d
        };
        let var = sq / cast<f32>(D);
        let inv = rsqrt(var + eps);
        for c in 0..D {
            let v = (cast<f32>(x[r, c]) - mu) * inv;
            out[r, c] = cast<T>(v * cast<f32>(weight[c]) + cast<f32>(bias[c]));
        }
    }
}
