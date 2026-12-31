// M4 Explicit Double-Buffered Dense GEMM (fits within Apple7 32 KB threadgroup SRAM).
// NOTE: This is a DENSE fp16/bf16/fp32 GEMM kernel, NOT the quantized 4-bit op.
kernel gemm_double_buf<T: float>(
    a: in tensor<T>[M, K],
    b: in tensor<T>[K, N],
    c: out tensor<T>[M, N],
) {
    parallel (bm, bn) in (tile(0..M, 64), tile(0..N, 64)) {
        shared sa: tensor<T>[2, 64, 16];
        shared sb: tensor<T>[2, 16, 64];
        let acc = tile_zeros<f32>(64, 64);
        for kt in tile(0..K, 16) {
            tile_load(sa, a, bm, kt, 64, 16, M, K, 0.0);
            tile_load(sb, b, kt, bn, 16, 64, K, N, 0.0);
            barrier();
            gemm_tile(sa, sb, acc);
            barrier();
        }
        tile_store(c, acc, bm, bn, 64, 64, M, N);
    }
}
