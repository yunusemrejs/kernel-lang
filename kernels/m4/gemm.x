// M4 Dense GEMM (FP16/BF16/FP32 inputs with mandatory FP32 simdgroup_matrix MMA accumulation).
// NOTE: This is a DENSE fp16/bf16/fp32 GEMM kernel, NOT the quantized 4-bit op (Q4_0 / MLX 4-bit affine quantized_matmul).
// Uses 2D blocked threadgroup tiles, coalesced tile loads, barrier synchronization, and Apple7 8x8 simdgroup MMA.
kernel gemm<T: float>(
    a: in tensor<T>[M, K],
    b: in tensor<T>[K, N],
    c: out tensor<T>[M, N],
) {
    parallel (bm, bn) in (tile(0..M, 64), tile(0..N, 64)) {
        shared sa: tensor<T>[64, 32];
        shared sb: tensor<T>[32, 64];
        let acc = tile_zeros<f32>(64, 64);
        for kt in tile(0..K, 32) {
            tile_load(sa, a, bm, kt, 64, 32, M, K, 0.0);
            tile_load(sb, b, kt, bn, 32, 64, K, N, 0.0);
            barrier();
            gemm_tile(sa, sb, acc);
            barrier();
        }
        tile_store(c, acc, bm, bn, 64, 64, M, N);
    }
}
