kernel masked_causal_softmax<T: float>(
    scores: in tensor<T>[BH, S, S],
    scale: scalar<f32>,
    probs: out tensor<T>[BH, S, S],
) {
    parallel (b, i) in (0..BH, 0..S) {
        let m = reduce_max<f32>(j in 0..(i + 1)) {
            cast<f32>(scores[b, i, j]) * scale
        };
        let s = reduce_sum<f32>(j in 0..(i + 1)) {
            exp(cast<f32>(scores[b, i, j]) * scale - m)
        };
        let inv_s = 1.0 / s;
        for j in 0..S {
            let valid = j <= i;
            let v = exp(cast<f32>(scores[b, i, select(valid, j, i)]) * scale - m) * inv_s;
            probs[b, i, j] = cast<T>(select(valid, v, 0.0));
        }
    }
}
