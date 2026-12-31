kernel row_l2_norm<T: float>(
    x: in tensor<T>[M, N],
    eps: scalar<f32>,
    out: out tensor<T>[M],
) {
    parallel r in 0..M {
        let sum_sq = reduce_sum<f32>(c in 0..N) {
            let v = cast<f32>(x[r, c]);
            v * v
        };
        out[r] = cast<T>(sqrt(sum_sq + eps));
    }
}
