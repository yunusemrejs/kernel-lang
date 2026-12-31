// M5 4-Bit Affine Quantized Matmul (exact MLX format: group_size=64, bits=4, transpose=True, mode="affine").
// Weights w_packed: u32 [N, K/8], 8 little-endian 4-bit unsigned nibbles per u32 word.
// Scales & biases: T (bf16/f16/f32) [N, K/64], dequantized weight w[n, k] = scales[n, k//64] * q + biases[n, k//64].
// Activations x: T [M, K], output y: T [M, N], mandatory FP32 simdgroup_matrix accumulation per Contract v0.2.
kernel qmm_4bit_affine<T: float>(
    x: in tensor<T>[M, K],
    w_packed: in tensor<u32>[N, K_packed],
    scales: in tensor<T>[N, K_groups],
    biases: in tensor<T>[N, K_groups],
    y: out tensor<T>[M, N],
) {
    parallel (bm, bn) in (tile(0..M, 64), tile(0..N, 64)) {
        shared sa: tensor<f16>[64, 32];
        shared sb: tensor<f16>[32, 64];
        let acc = tile_zeros<f32>(64, 64);
        for kt in tile(0..K, 32) {
            tile_load(sa, x, bm, kt, 64, 32, M, K, 0.0);
            tile_dequant_q4(sb, w_packed, scales, biases, bn, kt, 64, 32, N, K, 64);
            barrier();
            gemm_tile(sa, sb, acc);
            barrier();
        }
        tile_store(y, acc, bm, bn, 64, 64, M, N);
    }
}
