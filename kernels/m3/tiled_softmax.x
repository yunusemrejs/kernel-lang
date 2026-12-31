// M3 Explicit Tiled + Threadgroup Shared-Memory Softmax
// Exercises `shared`, `for ... in tile(...)`, `tile_load`, `barrier()`, `tg_load`/`tg_store`, and `tile_store`.
kernel tiled_softmax<T: float>(
    x: in tensor<T>[M, N],
    out: out tensor<T>[M, N],
) {
    parallel r in 0..M {
        shared tile_buf: tensor<f32>[256];
        let m = reduce_max<f32>(c in 0..N) {
            cast<f32>(x[r, c])
        };
        let s = reduce_sum<f32>(c in 0..N) {
            exp(cast<f32>(x[r, c]) - m)
        };
        let inv_s = 1.0 / s;
        for t in tile(0..N, 256) {
            tile_load(tile_buf, x, r, t, 256, N, 0.0);
            barrier();
            for k in 0..256 {
                tile_buf[k] = exp(tile_buf[k] - m) * inv_s;
            }
            barrier();
            tile_store(out, tile_buf, r, t, 256, N);
            barrier();
        }
    }
}
