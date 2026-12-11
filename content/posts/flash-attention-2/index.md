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

For this walkthrough I’ve adapted the coordinate helpers to use `FragLayout`. The [helper section](#fragment-layouts) walks through how the same tile layout gives us both a shared-memory address and a register element’s coordinates.

## The `mma` API

{{< collapse summary="Full `mma` listing" >}}
```c++
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mma {

enum class MMAMode {
  kInit = 0U,
  kInplaceUpdate = 1U,
};

enum class FragLayout { X1 = 1, X2 = 2, X4 = 4 };

struct FragAddress { int row, chunk; };  // chunk counts 16-byte uint4s
struct FragCoord   { int row, col; };    // col counts individual elements

__host__ __device__ constexpr FragCoord tile_origin(int tile) {
  return {8 * (tile % 2), 8 * (tile / 2)};
}

template <FragLayout Layout>
__host__ __device__ constexpr FragAddress frag_get_address(int lane_id) {
  constexpr int tiles = static_cast<int>(Layout);
  assert(0 <= lane_id && lane_id < 32);
  const int tile = (lane_id / 8) % tiles;
  const auto base = tile_origin(tile);
  return {base.row + lane_id % 8, base.col / 8};
}

template <FragLayout Layout, bool Transposed = false>
__host__ __device__ constexpr FragCoord frag_get_coord(int lane_id, int elem_idx) {
  constexpr int tiles = static_cast<int>(Layout);
  assert(0 <= lane_id && lane_id < 32);
  assert(0 <= elem_idx && elem_idx < 2 * tiles);
  const auto base = tile_origin(elem_idx / 2);
  const int row = lane_id / 4;
  const int col = 2 * (lane_id % 4) + elem_idx % 2;
  if constexpr (Transposed) {
    return {base.row + col, base.col + row};
  }
  return {base.row + row, base.col + col};
}

template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x1(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
               : "=r"(R[0])
               : "r"(smem_int_ptr));
}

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
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
               : "r"(smem_int_ptr));
}

template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x1_trans(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n"
               : "=r"(R[0])
               : "r"(smem_int_ptr));
}

template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x2_trans(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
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

__device__ __forceinline__
void frag_store_f32(const float* C, float* out, int lane_id, int stride) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto pos = frag_get_coord<FragLayout::X2>(lane_id, 2 * i);
    *reinterpret_cast<float2*>(&out[pos.row * stride + pos.col]) =
        make_float2(C[2 * i], C[2 * i + 1]);
  }
}

__device__ __forceinline__
void frag_store_f16(const uint32_t* C, half* out, int lane_id, int stride) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto pos = frag_get_coord<FragLayout::X2>(lane_id, 2 * i);
    *reinterpret_cast<uint32_t*>(&out[pos.row * stride + pos.col]) = C[i];
  }
}

template <typename Func>
__host__ __device__ __forceinline__
void frag_apply_f32(float* C, int lane_id, Func&& fn) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto pos = frag_get_coord<FragLayout::X2>(lane_id, i);
    fn(C[i], pos.row, pos.col);
  }
}

template <typename Func>
__host__ __device__ __forceinline__
void frag_apply_f16(uint32_t* C, int lane_id, Func&& fn) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    half2 pair;
    memcpy(&pair, &C[i], sizeof(pair));
    half lo = __low2half(pair);
    half hi = __high2half(pair);

    const auto left  = frag_get_coord<FragLayout::X2>(lane_id, 2 * i);
    const auto right = frag_get_coord<FragLayout::X2>(lane_id, 2 * i + 1);
    fn(lo, left.row, left.col);
    fn(hi, right.row, right.col);

    pair = __halves2half2(lo, hi);
    memcpy(&C[i], &pair, sizeof(pair));
  }
}

} // namespace mma
```
{{< /collapse >}}

---

## 1. `ldmatrix`: The Warp-Level Loader

With an ordinary scalar load, a lane supplies an address and gets the value at that address. With `ldmatrix`, the warp supplies row addresses together and the instruction distributes **fragments** (small pieces of each matrix) into the lanes’ registers.

Keep two questions separate as you read the wrappers: **Which row does this lane point to? Which values land in its registers?**

Given a Shared Memory setup:

```c++
__shared__ uint4 hugeTile[128][16];
```

- **Logical View:** A $128 \times 128$ matrix of `half` (FP16) elements.
- **Physical View:** A `uint4` is 128 bits (16 bytes), holding **8 `half` elements**.
- **The Benefit:** One aligned `uint4` holds the eight FP16 values in one row of an 8 × 8 tile. In this layout, `hugeTile[r][j]` contains FP16 columns `8*j` through `8*j+7` of row `r`.

{{< ldmatrix-figure "row" >}}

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

**Supplying row addresses.** Each 8 × 8 tile needs eight row starts. For `.x4`, four groups of eight lanes supply them, one group per tile and one row address per lane in that group.
```c++
int lane_id = threadIdx.x % 32;
int group = lane_id / 8;           // Ranges 0 to 3
int thread_in_group = lane_id % 8; // Ranges 0 to 7
```

| **Group** | **Threads** | **Target Quadrant** | **Pointer Address - Thread** |
| --------- | ----------- | ------------------- | -------------------------------------- |
| **0**     | 0 - 7       | **Top-Left**        | `&hugeTile[thread_in_group][0]`  |
| **1**     | 8 - 15      | **Bottom-Left**     | `&hugeTile[8 + thread_in_group][0]`  |
| **2**     | 16 - 23     | **Top-Right**       | `&hugeTile[thread_in_group][1]`  |
| **3**     | 24 - 31     | **Bottom-Right**    | `&hugeTile[8 + thread_in_group][1]`  |

The second subscript counts 16-byte chunks. To move down one matrix row, increment the **first** subscript. Adding one to a `uint4*` moves across one chunk in the current row.

**Receiving values in registers.** For a standard load, each lane receives two adjacent FP16 values from each tile. An eight-element row therefore fills one packed register in each of **four consecutive lanes**. Lanes 0–3 split row 0 into column pairs 0–1, 2–3, 4–5 and 6–7. Lanes 4–7 split row 1 the same way. For lane `L`, the local row is `L / 4` (integer division) and the first column is `2 * (L % 4)`.

Take lane 13. As an address provider it belongs to lanes 8–15 and points to row 5 of the bottom-left tile. As a receiver it belongs to lanes 12–15 and holds row 3, columns 2–3 **within each tile**. R0 through R3 hold one pair apiece, in the tile order shown above.

### Loading a 16x8 Patch: `ldmatrix.x2`
In this example the pointers select two vertically stacked 8 × 8 matrices. Lanes 0–7 provide the first matrix’s eight row starts and lanes 8–15 provide the second’s. **All 32 lanes execute** and receive two 32-bit registers apiece.

{{< ldmatrix-figure "x2" >}}

On `sm_75`, even lanes 16–31 need valid address operands. For `.x2` they can repeat the addresses from lanes 0–15. This preserves the two-matrix mapping.

Follow lane 13 again with this standard `.x2` load. It supplies `&hugeTile[13][0]`, the start of row 13. R0 receives columns 2–3 of row 3, and R1 receives columns 2–3 of row 11. The second pair sits eight rows below the first because the two tiles are stacked vertically.

{{< ldmatrix-figure "x4" >}}

### `ldmatrix.trans`
When dealing with the $B$ matrix ($D = A \times B + C$), source data often resides in global memory in row-major order. Pulling this into Shared Memory keeps it row-major, but the Tensor Core might demand column-major format.

Instead of an expensive software transpose, PTX provides a `.trans` modifier:

```c++
template <typename T>
__device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t* R, T* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  // Notice the `.trans` modifier added to the instruction
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
               : "r"(smem_int_ptr));
}
```

{{< ldmatrix-figure "transpose" >}}

The row-address groups and register counts follow the [PTX ISA description of `ldmatrix`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix).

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

The FP16 output of `mma.sync.m16n8k16` uses the same lane-to-coordinate mapping as our [standard `.x2` load of two vertically stacked tiles](#fig-x4). MMA writes the computed pairs directly into each lane’s registers. In the wrapper, `C[0]` holds the pair from the top eight rows and `C[1]` holds the pair eight rows below it.

For lane 13, the columns are still 2–3. `C[0]` holds those two results from row 3 and `C[1]` holds them from row 11. The filled cells in the diagram show where those four results belong in the output tile.

{{< ldmatrix-figure "output-fragment" >}}

## 4. Code Breakdown: MMA Helper Functions

### From one 8 × 8 tile to `.x1`, `.x2` and `.x4` {#fragment-layouts}

Look at lane 13 in the [standard load diagram](#fig-x4). Switch from `.x1` to `.x2` to `.x4`. Its first pair stays at row 3, columns 2–3. Each extra tile adds a pair at **the same local coordinates**. We can calculate those coordinates once and add the origin of whichever tile we want.

The PTX suffix counts matrices. Our row pointers place the tiles down the left side of the patch first, then down the right. That choice gives us these three layouts.

| Layout | Patch | Tile origins in register order | Valid `elem_idx` |
| --- | --- | --- | --- |
| `X1` | 8 × 8 | (0, 0) | 0–1 |
| `X2` | 16 × 8 | (0, 0), (8, 0) | 0–3 |
| `X4` | 16 × 16 | (0, 0), (8, 0), (0, 8), (8, 8) | 0–7 |

```c++
enum class FragLayout { X1 = 1, X2 = 2, X4 = 4 };

struct FragAddress { int row, chunk; };  // chunk counts 16-byte uint4s
struct FragCoord   { int row, col; };    // col counts individual elements

__host__ __device__ constexpr FragCoord tile_origin(int tile) {
  return {8 * (tile % 2), 8 * (tile / 2)};
}
```

`tile_origin(tile)` returns the **(row, column) of the tile’s top-left element** within the patch. For example, `tile_origin(2)` returns `(0, 8)`.

If we laid two `.x2` tiles side by side, the second tile would also start at (0, 8). That choice belongs in the tile origins. The lane math inside an 8 × 8 tile stays the same.

#### Which row address does a lane supply?

```c++
template <FragLayout Layout>
__host__ __device__ constexpr FragAddress frag_get_address(int lane_id) {
  constexpr int tiles = static_cast<int>(Layout);
  assert(0 <= lane_id && lane_id < 32);
  const int tile = (lane_id / 8) % tiles;
  const auto base = tile_origin(tile);
  return {base.row + lane_id % 8, base.col / 8};
}
```

Eight lanes supply the eight row starts for one tile. `lane_id / 8` selects the group and `lane_id % 8` selects its row. For `.x1` and `.x2`, the extra lanes repeat valid addresses using `% tiles`, as in the [PTX guidance for older targets](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix).

The result indexes our `uint4` array. Each chunk spans eight FP16 columns, so the tile starting at column 8 starts at **chunk 1**.

```c++
const auto addr = frag_get_address<FragLayout::X4>(lane_id);
ldmatrix_m8n8x4(R, &hugeTile[addr.row][addr.chunk]);
```

#### Which element does a lane hold?

```c++
template <FragLayout Layout, bool Transposed = false>
__host__ __device__ constexpr FragCoord frag_get_coord(int lane_id, int elem_idx) {
  constexpr int tiles = static_cast<int>(Layout);
  assert(0 <= lane_id && lane_id < 32);
  assert(0 <= elem_idx && elem_idx < 2 * tiles);
  const auto base = tile_origin(elem_idx / 2);
  const int row = lane_id / 4;
  const int col = 2 * (lane_id % 4) + elem_idx % 2;
  if constexpr (Transposed) {
    return {base.row + col, base.col + row};
  }
  return {base.row + row, base.col + col};
}
```

Here `elem_idx` counts individual values in the lane. Divide by two to pick a tile, then use the remainder to pick one element of the pair. Four lanes share a row, so `lane_id / 4` gives the local row and `2 * (lane_id % 4)` gives the pair’s first column.

With `.trans`, we swap the local row and column **before** adding the origin. Try lane 13 with element 4. It belongs to tile 2, which starts at (0, 8). The standard load takes local (3, 2), giving (3, 10). The transposed load takes local (2, 3), giving (2, 11). Both land in R2.

```c++
const auto first = frag_get_coord<FragLayout::X1>(13, 0);        // (3, 2)
const auto below = frag_get_coord<FragLayout::X2>(13, 2);        // (11, 2)
const auto right = frag_get_coord<FragLayout::X4>(13, 4);        // (3, 10)
const auto trans = frag_get_coord<FragLayout::X4, true>(13, 4);  // (2, 11)
```

{{< ldmatrix-figure "fragment-calc" >}}

This is where the [MMA output map](#fig-output-fragment) pays off. The 16 × 8 accumulator uses the same coordinates as our standard `X2` layout. The wrapper can call `frag_get_coord` directly because the results already live in registers.

### Safe Element-wise Operations: `frag_apply_f16`

Suppose we want to add the row and column indices to each result. We can pass a function that updates its first argument by reference. For this example, the update is `value = value + row + col`. The helper unpacks each pair, looks up the coordinates of each element, calls `fn` twice and packs the updated values back into the register.

```c++
template <typename Func>
__host__ __device__ __forceinline__
void frag_apply_f16(uint32_t* C, int lane_id, Func&& fn) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    half2 pair;
    memcpy(&pair, &C[i], sizeof(pair));
    half lo = __low2half(pair);
    half hi = __high2half(pair);

    const auto left  = frag_get_coord<FragLayout::X2>(lane_id, 2 * i);
    const auto right = frag_get_coord<FragLayout::X2>(lane_id, 2 * i + 1);
    fn(lo, left.row, left.col);
    fn(hi, right.row, right.col);

    pair = __halves2half2(lo, hi);
    memcpy(&C[i], &pair, sizeof(pair));
  }
}
```

Try lane 13 with both values in `C[1]` set to 1. The first call adds row 11 and column 2 to give `1 + 11 + 2 = 14`. The second uses column 3, giving `1 + 11 + 3 = 15`. With FP32 accumulation the same four logical elements occupy four registers, and `frag_apply_f32` can pass each one directly to `fn`.

### Vectorized Output: `frag_store_f16`

A store can use the pair’s first coordinate because the two FP16 results occupy adjacent columns. For each register, `2 * i` picks that first element.

```c++
__device__ __forceinline__
void frag_store_f16(const uint32_t* C, half* out, int lane_id, int stride) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto pos = frag_get_coord<FragLayout::X2>(lane_id, 2 * i);
    *reinterpret_cast<uint32_t*>(&out[pos.row * stride + pos.col]) = C[i];
  }
}
```

`stride` counts FP16 elements between successive rows. For lane 13 the stores start at offsets `3 * stride + 2` and `11 * stride + 2`. Each writes a packed 32-bit pair, so both destinations must be four-byte aligned. A four-byte-aligned base and an even stride satisfy that requirement here.

## What's Next?

**[Part 3: Permuted Shared Memory](../flash-attention-3/)** — XOR-swizzle shared-memory tiles so `ldmatrix` and `cp.async` avoid bank conflicts; `smem_t` in `permuted_smem.cuh` ties swizzle offsets to Part 1’s async loads and Part 2’s fragment layout.

## References

- NVIDIA. [*Parallel Thread Execution ISA*](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (PTX reference).
- FlashInfer [`mma.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/mma.cuh) (Apache 2.0), as adapted in [SageAttention](https://github.com/thu-ml/SageAttention).

## Changelog

**December 12, 2026**

- Added six diagrams covering FP16 packing, standard and transposed `ldmatrix` loads, the MMA output layout, and fragment coordinates. Pick a lane and switch between `.x1`, `.x2`, and `.x4` to compare the row address it supplies with the pairs it receives.
- Clarified why eight lanes supply row addresses for a tile while four lanes share each row’s values in a standard load. Traced lane 13 through a stacked `.x2` load and the matching MMA output layout.
- Reworked the helpers around `FragLayout`. The interactive calculator shows each formula in `frag_get_address` and `frag_get_coord`, then substitutes the lane, layout, and element index you select.
- Made the opening `mma` listing expandable so readers can jump straight to the walkthrough.
