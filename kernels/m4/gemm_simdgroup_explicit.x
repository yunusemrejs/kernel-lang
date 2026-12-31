// M4 Explicit 8x8 simdgroup_matrix MMA Dense GEMM
// Exercises direct `simdgroup_zeros`, `simdgroup_load`, `simdgroup_mma`, and `simdgroup_store` primitives.
// NOTE: Dense fp16/bf16/fp32 GEMM (NOT quantized 4-bit), FP32 accumulated, odd-shape safe via shared tiles.
kernel gemm_simdgroup_explicit<T: float>(
    a: in tensor<T>[M, K],
    b: in tensor<T>[K, N],
    c: out tensor<T>[M, N],
) {
    parallel (bm, bn) in (tile(0..M, 8), tile(0..N, 8)) {
        shared sa: tensor<f32>[8, 8];
        shared sb: tensor<f32>[8, 8];
        shared sc: tensor<f32>[8, 8];
        let acc = simdgroup_zeros<f32, 8, 8>();
        for kt in tile(0..K, 8) {
            tile_load(sa, a, bm, kt, 8, 8, M, K, 0.0);
            tile_load(sb, b, kt, bn, 8, 8, K, N, 0.0);
            barrier();
            let fa = simdgroup_load<f32, 8, 8>(sa, 0, 0, 8);
            let fb = simdgroup_load<f32, 8, 8>(sb, 0, 0, 8);
            simdgroup_mma(acc, fa, fb);
            barrier();
        }
        simdgroup_store(acc, sc, 0, 0, 8);
        barrier();
        tile_store(c, sc, bm, bn, 8, 8, M, N);
    }
}
