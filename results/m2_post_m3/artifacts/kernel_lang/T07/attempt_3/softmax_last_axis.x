kernel softmax_last_axis<T: float>(
    x: in tensor<T>[..., N],
    out: out tensor<T>[..., N],
) {
    parallel r in 0..batch(x) {
        shared buf: tensor<f32>[4096];
        for c in 0..N {
            buf[c] = cast<f32>(x[r, c]);
        }
        barrier();
        let m = reduce_max<f32>(c in 0..N) { buf[c] };
        let s = reduce_sum<f32>(c in 0..N) { exp(buf[c] - m) };
        let inv_s = 1.0 / s;
        for c in 0..N {
            out[r, c] = cast<T>(exp(buf[c] - m) * inv_s);
        }
    }
}
