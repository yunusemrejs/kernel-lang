kernel rope_neox<T: float>(
    x: in tensor<T>[..., D],
    cos: in tensor<T>[S, HD],
    sin: in tensor<T>[S, HD],
    offset: scalar<i32>,
    out: out tensor<T>[..., D],
) {
    parallel r in 0..batch(x) {
        let s = r % S;
        for c in 0..HD {
            let x1 = cast<f32>(x[r, c]);
            let x2 = cast<f32>(x[r, c + HD]);
            let cv = cast<f32>(cos[s, c]);
            let sv = cast<f32>(sin[s, c]);
            out[r, c] = cast<T>(x1 * cv - x2 * sv);
            out[r, c + HD] = cast<T>(x2 * cv + x1 * sv);
        }
    }
}
