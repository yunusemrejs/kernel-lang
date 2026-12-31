// M3 Numerically Stable Last-Axis Softmax (FP32 accumulation, tunable TG/unroll/TG-SRAM cache)
kernel softmax<T: float>(
    x: in tensor<T>[M, N],
    out: out tensor<T>[M, N],
) {
    parallel r in 0..M {
        let m = reduce_max<f32>(c in 0..N) {
            cast<f32>(x[r, c])
        };
        let s = reduce_sum<f32>(c in 0..N) {
            exp(cast<f32>(x[r, c]) - m)
        };
        let inv_s = 1.0 / s;
        for c in 0..N {
            out[r, c] = cast<T>(exp(cast<f32>(x[r, c]) - m) * inv_s);
        }
    }
}
