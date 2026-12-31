// M1 Elementwise Kernel (Eval Task T01): out[i] = a[i] + b[i]
kernel vec_add<T: float>(
    a: in tensor<T>[N],
    b: in tensor<T>[N],
    out: out tensor<T>[N],
) {
    parallel i in 0..N {
        out[i] = a[i] + b[i];
    }
}
