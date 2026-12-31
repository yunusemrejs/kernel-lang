// M1 Reduction Kernel (Eval Task T04): out[r] = sum_{c=0..N-1} fp32(x[r, c])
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
