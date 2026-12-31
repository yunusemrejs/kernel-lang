kernel rope_neox<T: float>(
    x: in tensor<T>[B, H, S, D],
    cos: in tensor<T>[S, HD],
    sin: in tensor<T>[S, HD],
    offset: scalar<i32>,
    out: out tensor<T>[B, H, S, D],
) {
    parallel (b, h, s, k) in (0..B, 0..H, 0..S, 0..HD) {
        let x1 = cast<f32>(x[b, h, s, k]);
        let x2 = cast<f32>(x[b, h, s, k + HD]);
        let c = cast<f32>(cos[s, k]);
        let sn = cast<f32>(sin[s, k]);
        out[b, h, s, k] = cast<T>(x1 * c - x2 * sn);
        out[b, h, s, k + HD] = cast<T>(x2 * c + x1 * sn);
    }
}
