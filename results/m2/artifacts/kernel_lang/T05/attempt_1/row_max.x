kernel row_max<T: float>(
    x: in tensor<T>[M, N],
    out: out tensor<T>[M],
) {
    parallel r in 0..M {
        let m = reduce_max<f32>(c in 0..N) {
            cast<f32>(x[r, c])
        };
        out[r] = cast<T>(m);
    }
}
