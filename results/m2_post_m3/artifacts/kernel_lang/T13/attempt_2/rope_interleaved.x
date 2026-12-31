kernel rope_interleaved<T: float>(
    x: in tensor<T>[B, H, S, D],
    cos: in tensor<T>[S, HD],
    sin: in tensor<T>[S, HD],
    offset: scalar<i32>,
    out: out tensor<T>[B, H, S, D],
) {
    parallel (b, h, s) in (0..B, 0..H, 0..S) {
        for k in 0..HD {
            let c = cast<f32>(cos[s, k]);
            let sn = cast<f32>(sin[s, k]);
            let x0 = cast<f32>(x[b, h, s, 2 * k]);
            let x1 = cast<f32>(x[b, h, s, 2 * k + 1]);
            out[b, h, s, 2 * k] = cast<T>(x0 * c - x1 * sn);
            out[b, h, s, 2 * k + 1] = cast<T>(x1 * c + x0 * sn);
        }
    }
}
