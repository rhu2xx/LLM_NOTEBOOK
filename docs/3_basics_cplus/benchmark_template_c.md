# CUTLASS-Style C++ Template Patterns for CUDA Benchmarking

Reference implementation: [profile_cuda_gemm_fp16.cu](https://github.com/leimao/CUDA-GEMM-Optimization/blob/main/src/profile_cuda_gemm_fp16.cu)

---

## The Goal

We want to benchmark several GEMM kernel implementations and compare their performance. The ideal workflow looks like:

```
define all kernels → loop over them → for each kernel: time it → print bandwidth / TFLOPS
```

Translating this into C++ raises three concrete problems, each solved by a different template technique:

| Problem | Solution |
|---|---|
| 1. How to write a reusable, zero-overhead timer for *any* kernel? | `template <typename Func>` + universal reference |
| 2. How to store kernels with different internal types in one `vector`? | `using` alias + `std::function` type erasure |
| 3. How to make `profile_gemm` only compile for FP types, not `int` etc.? | `std::enable_if` SFINAE |

These three problems appear in sequence as you build the profiling framework bottom-up.

---

## Step 1: A Zero-Overhead Timer (`template <typename Func>`)

The timer needs to call a kernel repeatedly. The naive approach — take a `std::function<void(cudaStream_t)>` — adds heap allocation and an indirect call inside the hot loop. Instead, we template on the callable type so the compiler can **inline the kernel call**:

```cpp
template <typename Func>
float measure_performance(Func&& func, cudaStream_t stream,
                          int warmup = 10, int repeats = 100)
{
    for (auto i = 0; i < warmup; i++) { func(stream); }
    cudaStreamSynchronize(stream);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, stream);
    for (auto i = 0; i < repeats; i++) { func(stream); }   // Func inlined here
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / repeats;
}
```

`Func&&` is a *universal reference*: the compiler deduces `Func` from whatever you pass in — a lambda, a functor, a function pointer. You should **never** specify `Func` explicitly:

```cpp
// ✓ Compiler deduces Func = <unique lambda type> → can inline
float t = measure_performance([&](cudaStream_t s) {
    my_gemm_kernel(s);
}, stream);

// ✗ Forces Func = std::function<...> → heap alloc + indirect call every iteration
float t = measure_performance<std::function<void(cudaStream_t)>>([&](cudaStream_t s) {
    my_gemm_kernel(s);
}, stream);
```

At this point the timer works perfectly for a *single* kernel. The next problem arises when we want to loop over many kernels.

---

## Step 2: Storing Multiple Kernels — the Type Erasure Problem

`launch_gemm_kernel_v00<__half>`, `launch_gemm_kernel_v01<__half>`, ... are all distinct C++ types (different template specializations). A `std::vector` can only hold one type. We need to **erase** their individual types down to a common signature.

`std::function` does exactly this — it stores any callable matching a given signature, at the cost of a potential heap allocation:

```cpp
// Give the common signature a readable name
using GemmFp16LaunchFunc = std::function<void(
    size_t m, size_t n, size_t k,
    const __half* alpha, const __half* A, size_t lda,
                         const __half* B, size_t ldb,
    const __half* beta,        __half* C, size_t ldc,
    cudaStream_t stream
)>;
```

Now all kernel launchers can be stored together and iterated:

```cpp
std::vector<std::pair<std::string, GemmFp16LaunchFunc>> kernels{
    {"Custom GEMM Kernel V00", launch_gemm_kernel_v00<__half>},
    {"Custom GEMM Kernel V01", launch_gemm_kernel_v01<__half>},
    {"Custom GEMM Kernel V02", launch_gemm_kernel_v02<__half>},
};

for (auto const& [name, launch_fn] : kernels) {
    std::cout << name << std::endl;
    profile_gemm<__half>(m, n, k, lda, ldb, ldc, launch_fn, ...);
}
```

**The critical interaction with Step 1:** `launch_fn` is now a `std::function` — if we pass it directly into `measure_performance`, `Func` is deduced as `std::function<...>` and we pay the indirect-call overhead *inside* the timing loop. The fix is to **wrap it in a lambda at the call site**:

```cpp
// Inside profile_gemm:
float latency = measure_performance(
    [&](cudaStream_t s) {      // ← new lambda, Func deduced as lambda type → inlined
        launch_fn(             // ← std::function called once per repeat, cost is minor
            m, n, k, &alpha, A_device, lda,
            B_device, ldb, &beta, C_device, ldc, s);
    },
    stream, num_repeats, num_warmups
);
```

The lambda is what gets inlined; the `std::function` call inside it is one indirect call per kernel invocation, which is negligible compared to the kernel runtime itself.

---

## Step 3: Constraining `profile_gemm` to Floating-Point Types (SFINAE)

`profile_gemm` is templated on element type `T` (to handle `float`, `double`, `__half`). Without constraints, `profile_gemm<int>(...)` would compile but produce garbage results. CUTLASS uses `std::enable_if` to make the template invisible to the compiler for unsupported types — this is called **SFINAE** (Substitution Failure Is Not An Error):

```cpp
template <
    typename T,
    typename std::enable_if<
        std::is_same<T, float>::value  ||
        std::is_same<T, double>::value ||
        std::is_same<T, __half>::value,
    bool>::type = true          // ← this parameter only exists when T is valid
>
std::pair<float, float> profile_gemm(
    size_t m, size_t n, size_t k,
    size_t lda, size_t ldb, size_t ldc,
    GemmFp16LaunchFunc launch_fn,
    T abs_tol, double rel_tol,
    size_t num_repeats = 10, size_t num_warmups = 10,
    unsigned int seed = 0U)
{
    // ... allocate host/device buffers, fill with random data ...

    float latency = measure_performance(      // Step 1 timer
        [&](cudaStream_t s) {                 // Step 2 lambda wrapper
            launch_fn(m, n, k,
                      &alpha, A_device, lda,
                      B_device, ldb,
                      &beta, C_device, ldc, s);
        },
        stream, num_repeats, num_warmups
    );

    print_performance_result<T>(m, n, k, latency);
    // ... verify correctness, free resources ...
    return {latency, error_metric};
}
```

`profile_gemm<int>(...)` now causes a clean compile error ("no matching function") rather than silent wrong results.

**C++20 equivalent** — `requires` clause is much more readable:
```cpp
template <typename T>
    requires std::is_same_v<T, float>  ||
             std::is_same_v<T, double> ||
             std::is_same_v<T, __half>
std::pair<float, float> profile_gemm(...){}
```

---

## Appendix: Metrics Helpers

The bandwidth formula needs `sizeof(T)`, so the helper is templated purely for that:

```cpp
template <typename T>
float compute_effective_bandwidth(size_t m, size_t n, size_t k, float latency_ms)
{
    // bytes: A(m×k) + B(k×n) + C(m×n), all read or written once
    return static_cast<float>((m * k + k * n + m * n) * sizeof(T))
           / (latency_ms * 1e-3f) / 1e9f;   // GB/s
}

float compute_effective_tflops(size_t m, size_t n, size_t k, float latency_ms)
{
    return (2.0f * m * k * n) / (latency_ms * 1e-3f) / 1e12f;  // 2*m*k*n MACs
}

template <typename T>
void print_performance_result(size_t m, size_t n, size_t k, float latency_ms)
{
    std::cout << "Latency:             " << latency_ms << " ms\n"
              << "Effective Bandwidth: "
              << compute_effective_bandwidth<T>(m, n, k, latency_ms) << " GB/s\n"
              << "Effective TFLOPS:    "
              << compute_effective_tflops(m, n, k, latency_ms) << " TFLOPS\n";
}
```

---

## How the Three Steps Connect

```
Goal: loop over N kernels and time each one
         │
         ▼
Step 2: kernels have different types → std::function erases them into GemmFp16LaunchFunc
         │
         │  but std::function passed to timer → indirect call in hot loop
         │
         ▼
Step 1: timer uses template <typename Func> → deduces lambda type → inlines hot loop
         │  (lambda wraps the std::function call, paying type-erasure cost only once)
         │
         ▼
Step 3: profile_gemm<T> constrained by std::enable_if → compile error for wrong T
```
