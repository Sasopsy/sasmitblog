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

When a kernel spends time waiting for tiles, the practical aim is simple: keep the Tensor Cores busy with one tile while the next tile loads.

`cp.async` (async copy) plus an **N-stage pipeline** is one example of overlap fetch with compute so global-memory latency has somewhere to hide.

## The `cp_async` API

{{< collapse summary="Full `cp_async` listing" >}}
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
{{< /collapse >}}

## 1. Sync vs Async

With a global load followed by a shared store, each thread first loads the payload into registers. The store has to wait until the value is available. Independent instructions can still run.

With `cp.async`, each thread issues a hardware-supported copy directly into shared memory. The source and destination addresses still use registers. The **copied values** skip the temporary register step. The thread can work on an earlier tile while the new copy is outstanding.

{{< copy-figure "paths" >}}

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

Picture one warp copying a **16×16 FP16 tile** out of a row-major matrix `X[64,128]`, starting at row 16, column 32. Assume both allocations are 16-byte aligned and the entire tile is valid. Each lane copies eight adjacent values into an ordinary row-major shared tile `S`. Two lanes fill a row, so the shared row is `lane / 2` (integer division) and the starting column is `8 * (lane % 2)`.

{{< copy-figure "lanes" >}}

### `L2::128B` (Prefetch Mode)
The lowercase **b** in `load_128b` means bits: 128 bits is the **16 bytes** written to shared memory. The uppercase **B** in `.L2::128B` means bytes: it suggests a **128-byte prefetch size** to L2. Both branches use `.cg` for L2 caching and write the same 16-byte chunk.

{{< copy-figure "prefetch" >}}

Nearby bytes may be useful on a later access. If the accesses are sparse, fetching extra data can waste bandwidth. A full warp of adjacent 16-byte copies requests 512 bytes in total. Coalescing also works without the hint; the number of memory transactions and any speedup depend on the workload.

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
   - `%0` maps to the 32-bit `smem_int_ptr` using the `"r"` (Standard 32-bit register) constraint, holding the destination address
   - `%1` maps to the 64-bit `gmem_ptr` using the `"l"` (64-bit, long register) constraint, holding the source address
3. **`%2`** Hardcoded statically using the `"n"` (immediate numerical constant) constraint to `16`. This is the copy size in bytes. The caller has already allocated the shared slot.
4. **`%3`** The runtime value of `src_in_bytes` mapped to `"r"`, representing the size of data.
- If `%3` is zero, the instruction takes zero bytes from the source and fills the entire 16-byte shared destination with zeros.

### Strategy B: `kNoFill` (Speed/Skip Mode)

With `kFillZero`, an out-of-bounds lane still runs a `cp.async` that writes zeros into its 16-byte slot.

With `kNoFill`, an out-of-bounds lane does not issue the copy at all (`@p` guards the instruction). Its slot in shared memory is left unchanged.

For a skipped slot, either exclude it from the math or make sure it already holds the value you need. A buffer zeroed once can hold a previous tile’s nonzero data by the time you reuse it.

{{< copy-figure "edge" >}}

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
The issuing thread groups its outstanding uncommitted copy instructions for a later wait. Copies start at issue; committing records the group boundary.

### `wait_group<N>()`
```c++
asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
```
After this wait returns, all groups older than the newest N committed by this thread are complete. Any of the newest N may already have finished too.

{{< copy-figure "groups" >}}

## 5. The N-Stage Pipeline

The goal of the **N-stage pipeline** is to give a copy time to finish while computing on a different tile. If the copy is still outstanding when its tile is needed, the consumer waits.

We use **Circular Buffers** in Shared Memory (e.g., `As[0]`, `As[1]`, `As[2]` for a 3-stage pipeline).

### The Setup (N=3 Example)
A **tile** names a piece of the input. A **slot** names a reusable region of shared memory. Tile `i` lives in slot `i % 3`, so tiles 0 and 3 use the same physical addresses at different times.

{{< copy-figure "pipeline" >}}

### The Workflow (Inside the Kernel Loop)

1. **Warm up.** Issue T0 into slot 0 and T1 into slot 1. Each producer commits its own group for each tile. Either copy may finish before the loop starts.
2. **Wait, then read.** At `i = 0`, `wait_group<1>()` guarantees T0 is ready for each producer. After the block barrier, threads can consume one another’s portions of T0. T1 may still be copying.
3. **Release, then refill.** The next barrier ensures the block has finished reading T0. This listing then issues T2 into slot 2 and commits it. On the next iteration, the block computes on T1 while T2 may still be in flight, then issues T3 into the released slot 0.
4. **Drain.** After the last issue, `wait_group<0>()` and a block barrier establish readiness for the two remaining tiles.

### Code Example: 3-Stage Pipeline Loop

This is a scheduling sketch for at least two full tiles. Each load below stands in for the cooperating lanes’ copies with distinct, aligned pointers, as in the lane diagram. The listing shows when to issue, wait, consume, and reuse a slot.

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

// Two groups have been committed; either may already be complete.

// 2. The Main Loop
for (int i = 0; i < num_tiles - (N_STAGES - 1); ++i) {
    // Allow at most the newest committed group to remain pending.
    // Earlier groups from this thread are complete when the wait returns.
    cp_async::wait_group<1>();
    __syncthreads(); // Memory barrier to ensure data is visible to all threads in the block

    // Compute on the ready data
    int math_stage = i % N_STAGES;
    compute_tensor_cores(smem_buffer[math_stage]);

    // Ensure compute finishes reading before we overwrite this SMEM slot later
    __syncthreads(); 

    // Issue the future tile before the next iteration computes.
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
- NVIDIA. [*Ampere Tuning Guide*, asynchronous copies](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#asynchronous-data-copy-from-global-memory-to-shared-memory).

## Changelog

**December 11, 2026**

- Added six diagrams covering the data path, warp-to-tile mapping, L2 prefetch hint, boundary fills, copy groups, and three-slot pipeline. Match a lane’s source and destination, toggle the L2 hint, change the wait count, or step through slot reuse. Each figure includes its own worked example.
- Clarified register bypass, stale values on buffer reuse, and which groups a wait guarantees complete. Corrected the earlier four-transaction claim and matched the pipeline walkthrough to the code’s issue order.
- Made the opening `cp_async` listing expandable so readers can go straight to the illustrated walkthrough.
