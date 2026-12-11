+++
title = 'Road to Flash Attention 1: Shared Memory'
date = 2026-04-04T12:00:00+05:30
topic = "GPU programming"
seriesName = "Road to Flash Attention"
seriesTitle = "Shared Memory"
topicOrder = 1
traceLabel = "Shared mem"
draft = false
math = true
ShowToc = true
aliases = ['/posts/flasht-attention-1/']
+++

You can find Part 2 [here](../flash-attention-2/) and Part 3 [here](../flash-attention-3)

## Introduction

This post is the first in a short series that builds toward writing a Flash Attention–style kernel. 

Here the focus is PTX: the async copy family (`cp.async`, …) that production attention kernels lean on to pipeline global→shared loads.

The C++ below is taken from `cp_async.cuh` from the [**SageAttention**](https://github.com/thu-ml/SageAttention) repo, stripped down to the PTX bodies; no architecture guards, no host-side fallbacks.

**What helps going in:** familiarity with **tiling** (blocking for reuse in registers and shared memory) and **basic CUDA** (grids, blocks, warps, shared vs global). For the memory hierarchy and how high-performance matmul kernels are put together, Aleksa Gordić’s [*Inside NVIDIA GPUs: Anatomy of high performance matmul kernels*](https://www.aleksagordic.com/blog/matmul) is a strong starting point. For the tiling and optimization loop around GEMM-style code, Simon Boehm’s [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM) remains the usual reference walkthrough.

---

In CUDA kernels, **data movement** limits you before arithmetic does. The practical aim is blunt: keep Tensor Cores busy while data loads.

`cp.async` (async copy) plus an **N-stage pipeline** is one example of overlap fetch with compute so global-memory latency has somewhere to hide.

## The `cp_async` API

```c++
namespace cp_async {

enum class SharedMemFillMode {
  kFillZero,
  kNoFill
};

enum class PrefetchMode {
  kNoPrefetch,
  kPrefetch
};

__device__ __forceinline__ void commit_group() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <size_t n>
__device__ __forceinline__ void wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}

__device__ __forceinline__ void wait_all() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(0));
}

template <size_t n = 0>
__device__ __forceinline__ void commit_and_wait() {
  commit_group();
  wait_group<n>();
}

template <PrefetchMode prefetch_mode, typename T>
__device__ __forceinline__ void load_128b(T* smem_ptr, const T* gmem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if constexpr (prefetch_mode == PrefetchMode::kPrefetch) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
                 "l"(gmem_ptr), "n"(16), "r"(16));
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
                 "l"(gmem_ptr), "n"(16), "r"(16));
  }
}

template <PrefetchMode prefetch_mode, SharedMemFillMode fill_mode, typename T>
__device__ __forceinline__ void pred_load_128b(T* smem_ptr, const T* gmem_ptr, bool predicate) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if constexpr (fill_mode == SharedMemFillMode::kFillZero) {
    int src_in_bytes = predicate ? 16 : 0;
    if constexpr (prefetch_mode == PrefetchMode::kPrefetch) {
      asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
                   "l"(gmem_ptr), "n"(16), "r"(src_in_bytes));
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
                   "l"(gmem_ptr), "n"(16), "r"(src_in_bytes));
    }
  } else {
    if constexpr (prefetch_mode == PrefetchMode::kPrefetch) {
      asm volatile(
          "{\n"
          " .reg .pred p;\n"
          " setp.ne.b32 p, %0, 0;\n"
          " @p cp.async.cg.shared.global.L2::128B [%1], [%2], %3;\n"
          "}\n" ::"r"((int)predicate),
          "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16));
    } else {
      asm volatile(
          "{\n"
          " .reg .pred p;\n"
          " setp.ne.b32 p, %0, 0;\n"
          " @p cp.async.cg.shared.global [%1], [%2], %3;\n"
          "}\n" ::"r"((int)predicate),
          "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16));
    }
  }
}

} // namespace cp_async
```

## 1. Sync vs Async

Older pattern: the thread shuttles bytes. Global Memory (HBM) → registers, then registers → Shared Memory.

Costs stack up. Register pressure rises. Until the load completes, that lane is stuck.

**The Solution (`cp.async`):**
This instruction tells the hardware's "Async Copy Engine" (a dedicated DMA unit) to move the data asynchronously.
- **Direct Route:** Global Memory $\rightarrow$ L2 Cache $\rightarrow$ Shared Memory.
- **The Benefit:** The data **bypasses the registers** entirely. 

## 2. Code Breakdown: `load_128b`

The wrapper below is what `cp_async.cuh` exposes. Bandwidth tends to favor wide, aligned accesses. Here each active thread moves 16 bytes (128 bits).

```c++
template <PrefetchMode prefetch_mode, typename T>
__device__ __forceinline__ void load_128b(T* smem_ptr, const T* gmem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  
  if constexpr (prefetch_mode == PrefetchMode::kPrefetch) {
    // The "Smart" Load with L2 Hint
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" 
                 ::"r"(smem_int_ptr), "l"(gmem_ptr), "n"(16), "r"(16));
  } else {
    // The Standard Async Load
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" 
                 ::"r"(smem_int_ptr), "l"(gmem_ptr), "n"(16), "r"(16));
  }
}
```

### `L2::128B` (Prefetch Mode)
While `cp.async` bypasses the L1 cache using the `.cg` (Cache Global) modifier, it interacts with the enormous unified L2 cache. When `prefetch_mode` is enabled, `.L2::128B` hint is added. This is a massive optimization for bandwidth.
-  A Warp (32 threads) requests continuous data. Each thread wants 16 bytes. Total = 512 bytes.
-  The small chunks might be fetched, leading to many separate transactions.
-  We tell the hardware to fetch a full 128B cache line.
    - Thread 0's request pulls in 128 bytes to L2.
    - Threads 1–7 request the rest of that same cache line and find their data already waiting in L2.
    - Hence, the entire warp is served in just **4 unified transactions** instead of many small ones.

## 3. Handling Edge Cases: `pred_load_128b`

Tiles do not always line up with matrix bounds. Near edges, some lanes map past valid storage. An ordinary global load in that situation can fault the kernel. `pred_load_128b` carries a per-thread `predicate` so invalid lanes can skip the read without classic warp-divergent branching patterns around the load itself.

```c++
template <PrefetchMode prefetch_mode, SharedMemFillMode fill_mode, typename T>
__device__ __forceinline__ void pred_load_128b(T* smem_ptr, const T* gmem_ptr, bool predicate) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
// ...
```

First, we safely cast the shared memory pointer into a 32-bit integer (`smem_int_ptr`). Shared memory only requires a 32-bit address space, unlike Global Memory which requires 64-bit pointers.

### Strategy A: `kFillZero` (Safe Mode)

In matrix multiplication, an out-of-bounds element mathematically represents a boundary. If we fill it with `0.0`, the dot-product matrix multiplication ($C += A \times 0$) behaves correctly and acts as zero-padding.

```c++
  if constexpr (fill_mode == SharedMemFillMode::kFillZero) {
    int src_in_bytes = predicate ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" 
                 ::"r"(smem_int_ptr), "l"(gmem_ptr), "n"(16), "r"(src_in_bytes));
  }
```

**Breaking it down:**
1. `int src_in_bytes = predicate ? 16 : 0;` evaluates locally per thread lane. Valid threads request `16` bytes. Out-of-bounds threads request `0` bytes.
2. **`[%0], [%1]`** Our C++ variables are pushed into the raw hardware registers. 
   - `%0` maps to the 32-bit `smem_int_ptr` using the `"r"` (Standard 32-bit register) constraint, our output register
   - `%1` maps to the 64-bit `gmem_ptr` using the `"l"` (64-bit, long register) constraint, our input register
3. **`%2`** Hardcoded statically using the `"n"` (immediate numerical constant) constraint to `16`. This tells the Shared Memory allocator to "reserve" a 16-byte "landing pad" for this data footprint.
4. **`%3`** The runtime value of `src_in_bytes` mapped to `"r"`, representing the size of data.
   - If `%3` evaluates to `0` instead of the expected `16`, the `cp.async` DMA hardware notices the mismatch. It drops the Global Memory read entirely (saving bandwidth and avoiding the segfault) and automatically dumps physical Z=zeros across the 16-byte Shared Memory "landing pad".

### Strategy B: `kNoFill` (Speed/Skip Mode)

With `kFillZero`, an out-of-bounds lane still runs a `cp.async` that writes zeros into its 16-byte slot.

With `kNoFill`, an out-of-bounds lane does not issue the copy at all (`@p` guards the instruction). Its slot in shared memory is left unchanged.

So `kNoFill` is only safe if you never read that slot in a way that affects the answer. Two common cases: 
    - You zeroed (or initialized) the whole tile in shared memory before the loop, so “don't load" lanes still see zeros. 
    - Your math only use valid indices, so the garbage in unused slots is never multiplied or accumulated into the result.

```c++
  } else {
    asm volatile(
        "{\n"
        " .reg .pred p;\n"
        " setp.ne.b32 p, %0, 0;\n"
        " @p cp.async.cg.shared.global [%1], [%2], %3;\n"
        "}\n" ::"r"((int)predicate), "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16));
  }
```

**Breaking it down:**
1. **`{\n ... }\n`:** This limits the scope of any temporary PTX variables we manually define inside avoiding namespace collisions across the overall kernel compilation block.
2. **`.reg .pred p;`:** We explicitly declare an abstract PTX predicate register named `p`. Predicate registers are efficient single-bit hardware flags (`true` / `false`).
3. **`setp.ne.b32 p, %0, 0;`:** We load the boolean `predicate` C++ variable using the `%0` mapping constraint `"r"`. This specialized PTX instruction sets our predicate flag `p` to `true` only if `%0` is **n**ot **e**qual (`.ne`) to `0` (using 32-bit comparison `.b32`).
4. **`@p cp.async...`:** The `@p` symbol is an execution guard. The instruction directly following it *only physically executes* if the predicate flag `p` evaluates to `true`.
   - If `p` is `false`, the warp thread simply ignores the line entirely.
   - The Shared Memory slot is completely bypassed and continues to hold whatever garbage data was sitting there previously.

## 4. Commit and Wait

`cp.async` is asynchronous by design: you still need a way to know when shared memory is safe to read. CUDA organizes asynchronous copies into **groups**.

### `commit_group()`
```c++
asm volatile("cp.async.commit_group;\n" ::);
```
Semantics: everything issued since the previous commit becomes one batch. The hardware can treat that batch as a unit for later waits.

### `wait_group<N>()`
```c++
asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
```
This pauses the thread until the number of pending groups in flight is $\le N$.

## 5. The N-Stage Pipeline

The goal of the **N-Stage Pipeline** is to keep the Tensor Cores running 100% of the time by always having data ready.

We use **Circular Buffers** in Shared Memory (e.g., `As[0]`, `As[1]`, `As[2]` for a 3-stage pipeline).

### The Setup (N=3 Example)
We have 3 buffers:
- **Batch 0:** Being computed on (Math).
- **Batch 1:** Ready and waiting.
- **Batch 2:** Being copied from Global Memory.

### The Workflow (Inside the Kernel Loop)

1. **Prelude:** Before the main loop starts, we issue async loads for Batch 0 and Batch 1, committing them.
    - *Pending Groups: 2*
        
2. **The Loop (`nStage`):**
    - `wait_group<1>()`. We wait until only 1 group is pending. This guarantees **Batch 0** has arrived and is safe to use.
    - `__syncthreads()` ensures all threads in the block see the data.
    - The Tensor Cores processes the data in **Batch 0**.
    - While the math is happening, we issue `cp_async` commands to fetch **Batch 2** into the empty slot.
    - We call `commit_group()` to seal Batch 2.
        - *Pending Groups: 2 (Batch 1 is still waiting, Batch 2 is now in flight).*
    - By the time the math on Batch 0 finishes, the loop restarts.
    - We call `wait_group<1>()` again.
    - Now, **Batch 1** (which was pending) is guaranteed to be ready.
    - We Compute on Batch 1, and Load Batch 3.

### Code Example: 3-Stage Pipeline Loop

Here is a simplified structural overview of what a 3-stage pipeline looks like in practice. Notice how the prior setup steps orchestrate the prelude to populate the pipeline, and the loop handles overlapping math with memory loads.

```c++
// Constants for a 3-stage pipeline
constexpr int N_STAGES = 3;
__shared__ float smem_buffer[N_STAGES][TILE_SIZE];

// 1. Prelude: Load the first two stages to fill the pipeline
// Fetch for Stage 0 (Batch 0)
cp_async::load_128b<PrefetchMode::kNoPrefetch>(&smem_buffer[0][0], &gmem_ptr[0]);
cp_async::commit_group(); // Commit Batch 0

// Fetch for Stage 1 (Batch 1)
cp_async::load_128b<PrefetchMode::kNoPrefetch>(&smem_buffer[1][0], &gmem_ptr[TILE_SIZE]);
cp_async::commit_group(); // Commit Batch 1

// We currently have 2 pending groups in flight.

// 2. The Main Loop
for (int i = 0; i < num_tiles - (N_STAGES - 1); ++i) {
    // Wait until there is only 1 pending group left in flight.
    // This blocks the thread warp until the oldest batch has completely arrived.
    cp_async::wait_group<1>();
    __syncthreads(); // Memory barrier to ensure data is visible to all threads in the block

    // Compute on the ready data
    int math_stage = i % N_STAGES;
    compute_tensor_cores(smem_buffer[math_stage]);

    // Ensure compute finishes reading before we overwrite this SMEM slot later
    __syncthreads(); 

    // While math is executing/finished, issue the load for the next needed tile
    int copy_stage = (i + N_STAGES - 1) % N_STAGES;
    cp_async::load_128b<PrefetchMode::kNoPrefetch>(&smem_buffer[copy_stage][0], &gmem_ptr[(i + N_STAGES - 1) * TILE_SIZE]);
    
    // Commit this new load to become a group
    cp_async::commit_group(); 
}

// 3. Epilogue: Drain the remaining stages
cp_async::wait_group<0>(); // Wait for all remaining copies to finish (Pending: 0)
__syncthreads();

// Compute on the second-to-last tile (Batch N-2)
compute_tensor_cores(smem_buffer[(num_tiles - 2) % N_STAGES]);
__syncthreads();

// Compute on the very final tile (Batch N-1)
compute_tensor_cores(smem_buffer[(num_tiles - 1) % N_STAGES]);
```
## What's Next?

**[Part 2: `ldmatrix` and MMA](../flash-attention-2/)** — load fragments from shared memory with `ldmatrix`, then run `mma.sync` and unpack the accumulator layout across the warp.

## References

- NVIDIA. [*Parallel Thread Execution ISA*](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (PTX reference manual).
- [SageAttention](https://github.com/thu-ml/SageAttention) — source repo for the attention kernels and utilities referenced above.
