+++
title = 'Road to Flash Attention 2: ldmatrix and MMA'
date = 2026-04-11T12:00:00+05:30
topic = "GPU programming"
seriesName = "Road to Flash Attention"
seriesTitle = "ldmatrix and MMA"
topicOrder = 2
traceLabel = "MMA"
draft = false
math = true
ShowToc = true
aliases = ['/posts/flasht-attention-2/']
+++

You can find Part 1 [here](../flash-attention-1/) and Part 3 [here](../flash-attention-3/)

## Introduction

This is **Part 2** of the series that started with [Road to Flash Attention 1: Shared Memory](../flash-attention-1/). In Part 1 we looked at **shared memory**.

Part 2 is where we walk through:

1. **`ldmatrix`** — warp-coherent loads from shared memory into those fragments.
2. **`mma.sync`** — the `m16n8k16` style matrix multiply–accumulate that consumes those fragments, plus how the accumulator is laid out and how helpers in `mma.cuh` map lanes to matrix coordinates.

The big listing below is adapted from **`mma.cuh`** in [**FlashInfer**](https://github.com/flashinfer-ai/flashinfer) (as used by [**SageAttention**](https://github.com/thu-ml/SageAttention)).

## The `mma` API

```c++
namespace mma {

enum class MMAMode {
  kInit = 0U,
  kInplaceUpdate = 1U,
};

enum class FragKind { C, A, B };

template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x2(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(R[0]), "=r"(R[1])
               : "r"(smem_int_ptr));
}

template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
               : "r"(smem_int_ptr));
}

template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
               : "r"(smem_int_ptr));
}

template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x2_trans(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.trans.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(R[0]), "=r"(R[1])
               : "r"(smem_int_ptr));
}

template <MMAMode mma_mode = MMAMode::kInplaceUpdate>
__device__ __forceinline__ void mma_sync_m16n8k16_row_col_f16f16f32(float* C, uint32_t* A, uint32_t* B) {
  if constexpr (mma_mode == MMAMode::kInplaceUpdate) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "f"(C[0]), "f"(C[1]),
          "f"(C[2]), "f"(C[3]));
  } else if constexpr (mma_mode == MMAMode::kInit) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "f"(0.f), "f"(0.f),
          "f"(0.f), "f"(0.f));
  }
}

template <MMAMode mma_mode = MMAMode::kInplaceUpdate>
__device__ __forceinline__ void mma_sync_m16n8k16_row_col_f16f16f16(uint32_t* C, uint32_t* A, uint32_t* B) {
  if constexpr (mma_mode == MMAMode::kInplaceUpdate) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,  %1},"
        "{%2,  %3,  %4,  %5},"
        "{%6,  %7},"
        "{%8,  %9};\n"
        : "=r"(C[0]), "=r"(C[1])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(C[0]), "r"(C[1]));
  } else if constexpr (mma_mode == MMAMode::kInit) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,  %1},"
        "{%2,  %3,  %4,  %5},"
        "{%6,  %7},"
        "{%8,  %9};\n"
        : "=r"(C[0]), "=r"(C[1])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(0), "r"(0));
  }
}

template <FragKind K>
__host__ __device__ __forceinline__
int frag_get_row(int lane_id, int reg_idx = 0) {
  if constexpr (K == FragKind::C)
    return (lane_id >> 2) + (reg_idx & 2) * 4;
  else if constexpr (K == FragKind::A)
    return ((lane_id / 8) & 1) * 8 + (lane_id % 8);
  else
    return lane_id % 16;
}

template <FragKind K>
__host__ __device__ __forceinline__
int frag_get_col(int lane_id, int reg_idx = 0) {
  if constexpr (K == FragKind::C)
    return (lane_id & 3) * 2 + (reg_idx & 1);
  else if constexpr (K == FragKind::A)
    return (lane_id / 8) >> 1;
  else
    return 0;
}

__device__ __forceinline__
void frag_store_f32(const float* C, float* out, int lane_id, int stride) {
  const int row_top    = lane_id >> 2;
  const int row_bottom = row_top + 8;
  const int col        = (lane_id & 3) * 2;

  *reinterpret_cast<float2*>(&out[row_top    * stride + col]) = make_float2(C[0], C[1]);
  *reinterpret_cast<float2*>(&out[row_bottom * stride + col]) = make_float2(C[2], C[3]);
}

__device__ __forceinline__
void frag_store_f16(const uint32_t* C, half* out, int lane_id, int stride) {
  const int row_top    = lane_id >> 2;
  const int row_bottom = row_top + 8;
  const int col        = (lane_id & 3) * 2;

  *reinterpret_cast<uint32_t*>(&out[row_top    * stride + col]) = C[0];
  *reinterpret_cast<uint32_t*>(&out[row_bottom * stride + col]) = C[1];
}

template <typename Func>
__host__ __device__ __forceinline__
void frag_apply_f32(float* C, int lane_id, Func&& fn) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    fn(C[i], frag_get_row<FragKind::C>(lane_id, i), frag_get_col<FragKind::C>(lane_id, i));
  }
}

template <typename Func>
__host__ __device__ __forceinline__
void frag_apply_f16(uint32_t* C, int lane_id, Func&& fn) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    half2 pair = *reinterpret_cast<half2*>(&C[i]);
    half lo = __low2half(pair);
    half hi = __high2half(pair);
    fn(lo, frag_get_row<FragKind::C>(lane_id, i * 2),     frag_get_col<FragKind::C>(lane_id, i * 2));
    fn(hi, frag_get_row<FragKind::C>(lane_id, i * 2 + 1), frag_get_col<FragKind::C>(lane_id, i * 2 + 1));
    C[i] = *reinterpret_cast<uint32_t*>(&__halves2half2(lo, hi));
  }
}

} // namespace mma
```

---

## 1. `ldmatrix`: The Warp-Level Loader

Standard memory loads move data into individual thread registers using a 1-to-1 mapping. Tensor Cores require a specific "fragment" layout distributed across the warp.

The `ldmatrix` instruction bridges this gap. It moves data from Shared Memory into the required distributed format.

Given a Shared Memory setup:

```c++
__shared__ uint4 hugeTile[128][16];
```

- **Logical View:** A $128 \times 128$ matrix of `half` (FP16) elements.
- **Physical View:** A `uint4` is 128 bits (16 bytes), holding **8 `half` elements**.
- **The Benefit:** One `uint4` equals one contiguous row of an $8 \times 8$ matrix tile. We can fetch exactly what a Tensor Core tile needs in a single 16-byte transaction.

### Loading a 16x16 Patch: `ldmatrix.x4`
`ldmatrix.m8n8.x4` loads four $8 \times 8$ matrices into the warp's registers. This is used to load the $A$ matrix.
```c++
template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
               : "r"(smem_int_ptr));
}
```

**The Input Mapping:**
To feed this instruction, the warp is split into 4 groups of 8 threads. Each thread calculates a specific address pointing to a single row in an $8 \times 8$ quadrant.
```c++
int lane_id = threadIdx.x % 32;
int group = lane_id / 8;           // Ranges 0 to 3
int thread_in_group = lane_id % 8; // Ranges 0 to 7
```

| **Group** | **Threads** | **Target Quadrant** | **Pointer Address - Thread** |
| --------- | ----------- | ------------------- | -------------------------------------- |
| **0**     | 0 - 7       | **Top-Left**        | `&hugeTile[0][0]` + `thread_in_group`  |
| **1**     | 8 - 15      | **Bottom-Left**     | `&hugeTile[8][0]` + `thread_in_group`  |
| **2**     | 16 - 23     | **Top-Right**       | `&hugeTile[0][1]` + `thread_in_group`  |
| **3**     | 24 - 31     | **Bottom-Right**    | `&hugeTile[8][1]` + `thread_in_group`  |

**The Output Mapping:**
The hardware does _not_ load the requested row into that thread's register. Instead, it performs a complex **shuffle** while loading:
- Columns are striped across the warp.
- This interleaving aligns with the physical layout of the Tensor Core math units.
```mermaid
flowchart TD
    subgraph out["Register distribution after ldmatrix.x4"]
        G0["Threads 0-7"] -->|Hold| C01["Cols 0-1, all 4 tiles"]
        G1["Threads 8-15"] -->|Hold| C23["Cols 2-3, all 4 tiles"]
        G2["Threads 16-23"] -->|Hold| C45["Cols 4-5, all 4 tiles"]
        G3["Threads 24-31"] -->|Hold| C67["Cols 6-7, all 4 tiles"]
    end
```
Hence each register in a given thread holds 8 elements.

### Loading a 16x8 Patch: `ldmatrix.x2`
`ldmatrix.x2` loads two vertically stacked $8 \times 8$ tiles.
**Key Differences:**
- **Active Threads:** Only the first 16 threads provide valid addresses.
- **Ignored Threads:** Pointers from threads 16–31 are ignored by the hardware.
- **Register Fill:** Uses the exact same logic as `x4`, but only fills 2 registers per thread instead of 4.

### `ldmatrix.trans`
When dealing with the $B$ matrix ($D = A \times B + C$), source data often resides in global memory in row-major order. Pulling this into Shared Memory keeps it row-major, but the Tensor Core might demand column-major format.

Instead of an expensive software transpose, PTX provides a `.trans` modifier:

```c++
template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  // Notice the `.trans` modifier added to the instruction
  asm volatile("ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
               : "r"(smem_int_ptr));
}
```

During the memory load, the hardware transposes the $8 \times 8$ matrices on the fly without using any extra instructions for transposing it.

## 2. MMA: `mma.sync`
With data in our registers, we invoke the Tensor Cores. A staple instruction is `mma.sync.aligned.m16n8k16`:
- Computes $D = A \times B + C$.
- Matrix $A$: $16 \times 16$ (M $\times$ K) — row-major in registers (`.row`).
- Matrix $B$: $16 \times 8$ (K $\times$ N) — column-major in registers (`.col`). The *shape* is still K×N = 16×8 as defined by the PTX ISA (`B is a KxN matrix`); `.col` means its elements are laid out column-first across the warp, not that the dimensions are flipped.
- Matrices $C$ and $D$: $16 \times 8$ (M $\times$ N).

Here is the `f16 * f16 * f16` wrapper from `mma.cuh`, which accumulates into FP16 values:

```c++
template <MMAMode mma_mode = MMAMode::kInplaceUpdate>
__device__ __forceinline__ void mma_sync_m16n8k16_row_col_f16f16f16(uint32_t* C, uint32_t* A, uint32_t* B) {
  if constexpr (mma_mode == MMAMode::kInplaceUpdate) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,  %1},"                  // D (Output/Accum): 2x 32-bit registers (4x FP16)
        "{%2,  %3,  %4,  %5},"        // A (Input):  4x 32-bit registers (8x FP16)
        "{%6,  %7},"                  // B (Input):  2x 32-bit registers (4x FP16)
        "{%8,  %9};\n"                // C (Accumulator Input):  2x 32-bit registers (4x FP16)
        : "=r"(C[0]), "=r"(C[1])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), 
          "r"(C[0]), "r"(C[1]));
  }
}
```

### Operands and Layouts

- The operands match our `ldmatrix` outputs ($A$ uses 4 registers, $B$ uses 2).
- The `.row.col` modifier: `.row` = A is row-major in registers; `.col` = B's elements are laid out column-major across the warp. This is why we would use `ldmatrix.trans` on B if we are doing traditional matrix multiplication. It loads from row-major shared memory and at the same time transposes into the column-major fragment layout that `.col` expects.
- **Accumulator Array:** The output array `C` is passed as two 32-bit registers (`uint32_t`). Since each register holds 32 bits, it packs two 16-bit `half` floats.
- **`MMAMode`:** 
	- **`kInit`:** The first step hardcodes the $C$ input registers to `0`.
    - **`kInplaceUpdate`:** Subsequent steps feed the current $C$ values back in to accumulate the sum.
        

## 3. Output Fragment Layout

The `mma.sync` instruction returns a fragmented $16 \times 8$ tile of `half` (FP16) values distributed across the warp.
- **Total Elements:** 128 FP16s ($16 \text{ rows} \times 8 \text{ columns}$).
- **Per Thread:** 4 FP16s distributed into 2 packed 32-bit registers.

### The Register Map

Unlike the `ldmatrix` input mapping which groups the warp into 4 sets of 8 threads, the MMA output organizes the warp into **8 groups of 4 threads**. 

The $16 \times 8$ output fragment is logically treated as two vertically stacked $8 \times 8$ tiles: a **Top Tile** and a **Bottom Tile**. Every individual thread holds data from the identical row in *both* tiles. 

Each group of 4 threads works together to completely compute specific rows.

| **Group** | **Threads** | **Target Row in Top Tile** | **Target Row in Bottom Tile** |
| --------- | ----------- | -------------------------- | ----------------------------- |
| **0**     | 0 - 3       | Row 0                      | Row 8                         |
| **1**     | 4 - 7       | Row 1                      | Row 9                         |
| **2**     | 8 - 11      | Row 2                      | Row 10                        |
| **...**   | ...         | ...                        | ...                           |
| **7**     | 28 - 31     | Row 7                      | Row 15                        |

Within a single group of 4 threads, the matrix columns are chunked into contiguous pairs. So for any given parallel row a thread group owns:
- **Thread 0 in group:** Holds Columns 0 & 1
- **Thread 1 in group:** Holds Columns 2 & 3
- **Thread 2 in group:** Holds Columns 4 & 5
- **Thread 3 in group:** Holds Columns 6 & 7

Because each thread holds two adjacent columns of FP16 values per tile, they are packed into standard 32-bit registers.
- **`C[0]`**: Packs two adjacent columns for the thread's row in the **Top Tile**.
- **`C[1]`**: Packs two adjacent columns for the thread's row in the **Bottom Tile**.


## 4. Code Breakdown: MMA Helper Functions

### Coordinate Resolution: `frag_get_row` and `frag_get_col`

When dealing with a fragmented `16x8` math output, a thread holds 4 logically adjacent elements packed into 2 registers. But what are the exact row and column coordinates of those elements? The physical location depends on the thread's lane ID (`threadIdx.x % 32`) and the "logical index" (`reg_idx`, 0 to 3) of the stored fragment.

Let's look at `FragKind::C`, representing the output accumulator:

```c++
template <FragKind K>
__host__ __device__ __forceinline__
int frag_get_row(int lane_id, int reg_idx = 0) {
  if constexpr (K == FragKind::C)
    return (lane_id >> 2) + (reg_idx & 2) * 4;
// ...
```

**Breaking it down:**
1. **`lane_id >> 2`:** This mathematically divides the thread ID by 4. Threads are organized into operating chunks of 4. This division evaluates to the thread's "Group ID" (0–7), which corresponds to the **base row** the thread operates on in the Top Tile.
2. **`reg_idx & 2`:** The `reg_idx` (ranging 0 to 3) identifies which of the 4 partial sums the thread is evaluating. 
   - If `reg_idx` is `0` or `1`, `reg_idx & 2` is `0`. 
   - If `reg_idx` is `2` or `3`, `reg_idx & 2` is `2`.
3. **`* 4`:** 
   - For `reg_idx` 0 and 1: `0 * 4 = 0`. The evaluated row remains the base row (The Top Tile).
   - For `reg_idx` 2 and 3: `2 * 4 = 8`. The evaluated row is shifted downward by 8 rows (The Bottom Tile).

```c++
template <FragKind K>
__host__ __device__ __forceinline__
int frag_get_col(int lane_id, int reg_idx = 0) {
  if constexpr (K == FragKind::C)
    return (lane_id & 3) * 2 + (reg_idx & 1);
// ...
```

**Breaking it down:**
1. **`lane_id & 3`:** This isolates the lowest 2 bits of the thread ID. This is mathematically equivalent to `lane_id % 4`. This determines the thread's horizontal position *within* its 4-thread group (the `groupLaneID` from 0 to 3).
2. **`* 2`:** Because a thread handles an entire pair of adjacent columns, we multiply the `groupLaneID` by 2 to jump across the matrix in horizontal strides of two. (Thread 0 starts at col 0, Thread 1 starts at col 2, etc.).
3. **`reg_idx & 1`:** The `reg_idx` dictates which exact element of the column pair we are touching.
   - If `reg_idx` is even (`0` or `2`), `reg_idx & 1` is `0` (Left column of the pair).
   - If `reg_idx` is odd (`1` or `3`), `reg_idx & 1` is `1` (Right column of the pair).

### Safe Element-wise Operations: `frag_apply_f16`

Accumulators are sometimes modified before they are written out to memory (e.g., applying a ReLU activation, scaling by an alpha term factor, adding biases). In FP16 mode, the 4 fragments per thread are packed into two standard 32-bit registers. You cannot apply standard math operations directly to a 32-bit register containing two values.

```c++
template <typename Func>
__host__ __device__ __forceinline__
void frag_apply_f16(uint32_t* C, int lane_id, Func&& fn) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    half2 pair = *reinterpret_cast<half2*>(&C[i]);
    half lo = __low2half(pair);
    half hi = __high2half(pair);
```
1. **The Loop:** `i` iterates over the two 32-bit registers, `C[0]` (Top Tile bounds) and `C[1]` (Bottom Tile bounds).
2. **Unpacking:** The raw `uint32_t` is cast and safely reinterpreted as a vectorized `half2` type. The `__low2half` and `__high2half` PTX intrinsics splinter the 32-bit integer data into two discrete and mathematically usable 16-bit `half` floats (`lo` and `hi`).

```c++
    fn(lo, frag_get_row<FragKind::C>(lane_id, i * 2),     frag_get_col<FragKind::C>(lane_id, i * 2));
    fn(hi, frag_get_row<FragKind::C>(lane_id, i * 2 + 1), frag_get_col<FragKind::C>(lane_id, i * 2 + 1));
```
3. **Applying the Functor (`fn`):** The custom lambda/functor `fn` is executed on each element individually by-reference.
   - For `lo` (Left column), the logical index `reg_idx` corresponds to `i * 2` (Evaluating to `0` or `2`). The helpers are invoked to pass the precise `(row, col)` coordinate into your lambda so your mathematical logic can be cleanly position-aware.
   - For `hi` (Right column), `reg_idx` corresponds to `i * 2 + 1` (Evaluating to `1` or `3`).

```c++
    C[i] = *reinterpret_cast<uint32_t*>(&__halves2half2(lo, hi));
  }
}
```
4. **Repacking:** After `fn` modifies `lo` and `hi`, `__halves2half2` stitches the individual floats back together into a `half2` vector block, which is then cast back to `uint32_t` and written backward into the C array. 

### Vectorized Output: `frag_store_f16`

Writing the final matrix tile out to global or shared memory requires performance care. Issuing 128 individual 16-bit stores across a warp is quite inefficient. We need coalesced, wide hardware transactions to extract peak memory bandwidth out of the SM. 

```c++
__device__ __forceinline__
void frag_store_f16(const uint32_t* C, half* out, int lane_id, int stride) {
  const int row_top    = lane_id >> 2;         // i.e., groupID
  const int row_bottom = row_top + 8;          // Bottom Tile offset
  const int col        = (lane_id & 3) * 2;    // i.e., groupLaneID * 2
```

1. **Calculate Base Offsets:** We re-use the same math principles from `frag_get_row` and `frag_get_col`, but we bypass calculating `reg_idx`. Because we intend to write the packed `half2` pair directly in a single operation, we only need the starting column (`col`) and the specific row for both the Top and Bottom boundary tiles.

```c++
  *reinterpret_cast<uint32_t*>(&out[row_top    * stride + col]) = C[0];
  *reinterpret_cast<uint32_t*>(&out[row_bottom * stride + col]) = C[1];
}
```

2. **The Vectorized Store Cast:** The destination `half* out` represents the starting address of the output tile for this particular warp. The `stride` parameter denotes the row-to-row distance (or total width) in memory, ensuring that `row * stride` correctly drops the pointer down to subsequent rows of the full layout. `out` is typed as a pointer to `half` (16-bit memory). We cast the resulting destination memory address to a raw `uint32_t*` pointer.
3. **Executing the Write Demand:** 
   - We assign `C[0]` (containing 32 full bits, or two `half` values) directly against the casted `uint32_t*` address. 
   - This forces the GPU to compile a wider **32-bit vector store instruction** traversing down to the HBM instead of issuing two sequential and slower 16-bit store instructions.
4. **Coalescing the Hardware Warp:** Because the 4 parallel threads in an active operating group own mathematically contiguous logical column pairs in the exact same output row (Cols 0-1, 2-3, 4-5, 6-7), their simultaneous 32-bit store instructions stitch together into a single aligned 16-byte transaction.

## What's Next?

**[Part 3: Permuted Shared Memory](../flash-attention-3/)** — XOR-swizzle shared-memory tiles so `ldmatrix` and `cp.async` avoid bank conflicts; `smem_t` in `permuted_smem.cuh` ties swizzle offsets to Part 1’s async loads and Part 2’s fragment layout.

## References

- NVIDIA. [*Parallel Thread Execution ISA*](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (PTX reference).
- FlashInfer [`mma.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/mma.cuh) (Apache 2.0), as adapted in [SageAttention](https://github.com/thu-ml/SageAttention).