kernel row_sum<T: float>(
    x: in tensor<T>[M, N],
    out: out tensor<T>[M],
) {
    parallel r in 0..M {
        let total = reduce_sum<f32>(c in 0..N) {
            cast<f32>(x[r, c])
        };
        out[r] = cast<T>(total);
    }
}
