+++
title = 'Road to Flash Attention 3: Permuted Shared Memory'
date = 2026-04-12T12:00:00+05:30
topic = "GPU programming"
seriesName = "Road to Flash Attention"
seriesTitle = "Permuted Shared Memory"
topicOrder = 3
traceLabel = "Swizzle"
draft = false
math = true
ShowToc = true
aliases = ['/posts/flasht-attention-3/']
+++

## Introduction

Why can `ldmatrix` slow down even when the tile is already in shared memory? We’ll trace a bank conflict and see how `permuted_smem.cuh` uses XOR to spread accesses across the 32 banks.

[Trace a warp’s reads](#fig-bank-stride) or [inspect an `ldmatrix` tile](#fig-tile-banks).

The listing below is adapted from FlashInfer’s [`permuted_smem.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/permuted_smem.cuh) (as used in [SageAttention](https://github.com/thu-ml/SageAttention); Apache 2.0), stripped to the device-side helpers the post walks through.

## The `smem_t` API

{{< collapse summary="Full `smem_t` listing" >}}
```c++
enum class SwizzleMode {
  k32B,
  k64B,
  k128B,
};

using b128_t = uint4;

template <SwizzleMode swizzle_mode, uint32_t stride>
struct smem_t {
  b128_t* base;

  __device__ __forceinline__ smem_t() : base(nullptr) {}
  template <typename T>
  __device__ __forceinline__ smem_t(T* base) : base((b128_t*)base) {}

  template <typename T>
  __device__ __forceinline__ void set_base(T* new_base) {
    base = (b128_t*)new_base;
  }

  static __device__ __forceinline__ uint32_t get_permuted_offset(const uint32_t& i, const uint32_t& j) {
    if constexpr (swizzle_mode == SwizzleMode::k128B) {
      return i * stride + (j ^ (i % 8));
    } else if constexpr (swizzle_mode == SwizzleMode::k64B) {
      return i * stride + (j ^ ((i / 2) % 4));
    } else {
      return i * stride + j;
    }
  }

  template <uint32_t step_size>
  static __device__ __forceinline__ uint32_t advance_offset_by_column(const uint32_t& offset) {
    return offset + step_size;
  }

  template <uint32_t step_size>
  static __device__ __forceinline__ uint32_t advance_offset_by_column(const uint32_t& offset, const uint32_t& step_idx) {
    if constexpr (swizzle_mode == SwizzleMode::k128B) {
      if constexpr (step_size == 2) {
        return (offset ^ (0x2 + (0x4 * (step_idx % 2 == 1)))) + (step_idx % 4 == 3) * 8;
      } else if constexpr (step_size == 4) {
        return (offset ^ 0x4) + (step_idx % 2 == 1) * 8;
      } else {
        return offset + step_size;
      }
    } else if constexpr (swizzle_mode == SwizzleMode::k64B) {
      if constexpr (step_size == 2) {
        return (offset ^ 0x2) + (step_idx % 2 == 1) * 4;
      } else {
        return offset + step_size;
      }
    } else {
      return offset + step_size;
    }
  }

  template <uint32_t step_size>
  static __device__ __forceinline__ uint32_t advance_offset_by_row(const uint32_t& offset) {
    if constexpr (swizzle_mode == SwizzleMode::k128B) {
      if constexpr (step_size == 4) {
        return (offset ^ 0x4) + step_size * stride;
      } else {
        return offset + step_size * stride;
      }
    } else if constexpr (swizzle_mode == SwizzleMode::k64B) {
      if constexpr (step_size == 4) {
        return (offset ^ 0x2) + step_size * stride;
      } else {
        return offset + step_size * stride;
      }
    } else {
      return offset + step_size * stride;
    }
  }

  __device__ __forceinline__ void ldmatrix_m8n8x2(const uint32_t& offset, uint32_t* R) const {
    mma::ldmatrix_m8n8x2(R, base + offset);
  }

  __device__ __forceinline__ void ldmatrix_m8n8x4(const uint32_t& offset, uint32_t* R) const {
    mma::ldmatrix_m8n8x4(R, base + offset);
  }

  __device__ __forceinline__ void ldmatrix_m8n8x4_trans(const uint32_t& offset, uint32_t* R) const {
    mma::ldmatrix_m8n8x4_trans(R, base + offset);
  }

  __device__ __forceinline__ void ldmatrix_m8n8x2_trans(const uint32_t& offset, uint32_t* R) const {
    mma::ldmatrix_m8n8x2_trans(R, base + offset);
  }

  static __device__ __forceinline__
  uint32_t get_a_offset(int lane_id, uint32_t base_row, uint32_t base_col) {
    const auto addr = mma::frag_get_address<mma::FragLayout::X4>(lane_id);
    return get_permuted_offset(base_row + addr.row, base_col + addr.chunk);
  }

  static __device__ __forceinline__
  uint32_t get_b_offset(int lane_id, uint32_t base_row, uint32_t base_col) {
    const auto addr = mma::frag_get_address<mma::FragLayout::X2>(lane_id);
    return get_permuted_offset(base_row + addr.row, base_col + addr.chunk);
  }

  __device__ __forceinline__
  void load_a_tile_async(int lane_id, const half* gmem_base, int gmem_ld,
                         uint32_t base_row = 0, uint32_t base_col = 0) const {
    uint32_t offset = get_a_offset(lane_id, base_row, base_col);
    const auto addr = mma::frag_get_address<mma::FragLayout::X4>(lane_id);
    load_128b_async(offset, gmem_base + addr.row * gmem_ld + addr.chunk * 8);
  }

  __device__ __forceinline__
  void load_b_tile_async(int lane_id, const half* gmem_base, int gmem_ld,
                         uint32_t base_row = 0, uint32_t base_col = 0) const {
    if (lane_id < 16) {
      uint32_t offset = get_b_offset(lane_id, base_row, base_col);
      const auto addr = mma::frag_get_address<mma::FragLayout::X2>(lane_id);
      load_128b_async(offset, gmem_base + addr.row * gmem_ld);
    }
  }

  template <typename T>
  __device__ __forceinline__ void load_128b_async(const uint32_t& offset, const T* gptr) const {
    cp_async::load_128b<cp_async::PrefetchMode::kPrefetch>(base + offset, reinterpret_cast<const b128_t*>(gptr));
  }

  template <typename T>
  __device__ __forceinline__ void store_128b(const uint32_t& offset, T* gptr) const {
    *reinterpret_cast<b128_t*>(gptr) = *(base + offset);
  }
};
```
{{< /collapse >}}

## 1. Banks and Conflicts

Imagine two lanes reading floats 128 bytes apart. The words are far apart in memory, but **the same bank has to serve both reads**. Why 128?

Shared memory on the NVIDIA GPUs we’re looking at has **32 banks**. Each consecutive 4-byte word goes to the next bank. After $32 \times 4 = 128$ bytes, we’re back at the first bank.

For the examples below, assume the array starts at bank 0. Using integer division, we get `bank = (byte_offset / 4) % 32`. So byte 0 maps to bank 0, byte 4 to bank 1, and byte 128 to bank 0 again.

{{< bank-figure "bank-map" >}}

### Example Conflict Scenario: `smem[tid]` vs `smem[tid * 2]`

Let `tid` be the lane ID, from 0 to 31. Each lane reads one `float`, so the array index is already a word index. We can use `bank = index % 32`.

- **Stride 1** — With `smem[tid]`, lane 0 reads word 0 and lane 16 reads word 16. All 32 lanes reach different banks.
- **Stride 2** — With `smem[tid * 2]`, lane 16 reads word 32. Now lanes 0 and 16 both need bank 0. Lanes 1 and 17 both need bank 2. The pattern repeats across all 16 even-numbered banks.

{{< bank-figure "bank-stride" >}}

To spot a [bank conflict](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks), count the **distinct words** each bank must read in one request. At stride 2, each busy bank serves two different words, so the request splits into two conflict-free requests. That’s a **2-way conflict**. The count tells us how much work the bank has to do. It doesn’t give us the instruction’s latency in cycles.

What if every lane reads `smem[0]`? Bank 0 reads just one word and **broadcasts** it to the entire warp. Try **Same word** above.

## 2. Why `ldmatrix` hits the same banks {#2-ldmatrix-instruction-issue}

### Setup: The "Huge Tile"

In [Part 2](../flash-attention-2/#fig-x4), we followed the FP16 pairs into registers. This time, follow the **row addresses** that the lanes supply. We’ll use a $128 \times 128$ FP16 matrix, stored in row-major order.

```c++
__shared__ uint4 hugeTile[128][16];
```

One `uint4` holds eight FP16 values. That’s **16 bytes**, exactly one row of an $8 \times 8$ tile. Each aligned chunk spans **four consecutive banks**.

The full matrix row is much wider. It contains 16 chunks, so moving down one row adds $16 \times 16 = 256$ bytes. That’s **two full trips through the 32 banks**.

### `ldmatrix.x4`: Loading a 16x16 Patch

We’ll load four $8 \times 8$ tiles, 512 bytes in total. Each group of eight lanes supplies the eight row addresses for one tile. **G0** and **G1** supply the top and bottom tiles on the left. **G2** and **G3** do the same on the right.

Start with **G0**. To find the byte offset of `hugeTile[row][chunk]`, multiply the row by 256 bytes and add 16 bytes per chunk. For this tile, `chunk = 0` throughout.

| Lane | Row address | Byte offset | Banks |
| ---: | :--- | ---: | :--- |
| 0 | `&hugeTile[0][0]` | 0 | 0–3 |
| 1 | `&hugeTile[1][0]` | 256 | 0–3 |
| 2 | `&hugeTile[2][0]` | 512 | 0–3 |
| … | … | … | … |
| 7 | `&hugeTile[7][0]` | 1,792 | 0–3 |

Read down the last column. Each of banks 0–3 has to serve **eight different words** for this tile. That’s the **8-way conflict**. Moving right by one chunk puts the top-right tile, **G2**, on banks 4–7. The same conflict happens there.

### `ldmatrix.x2`: Loading a 16x8 patch {#ldmatrixx2-the-half-warp-loader-16x8-patch}

For `.x2`, keep the two tiles on the left. Lanes 0–7 supply the top tile’s addresses and lanes 8–15 supply the bottom tile’s. [All 32 lanes execute the instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix) and each receives two registers. On `sm_75`, lanes 16–31 still need valid addresses and can repeat those from lanes 0–15.

Switch between `.x4` and `.x2` below. Halving the patch leaves the 256-byte row stride unchanged, so each tile still has the same conflict.

{{< bank-figure "tile-banks" >}}

### The Solution

Select **G0** and switch from **Row-major** to **Spread rows**. Row 0 still starts at bank 0. Row 1 now starts at bank 4, row 2 at bank 8, and so on. The eight chunks use all 32 banks exactly once.

The trick is to change **where each row stores its chunk** while keeping the logical tile intact. The writer and reader need a cheap way to agree on that location. That’s where XOR comes in.

## 3. XOR Swizzling
*Swizzling* means deliberately storing data in a different physical layout than the logical layout the algorithm expects. Rather than placing element `(row, col)` at the obvious linear address, we apply a deterministic permutation. Adjacent logical elements end up scattered across different memory banks. 

When the hardware later reads that data (e.g., via `ldmatrix`), those scrambled addresses map to different banks. Conflicts avoided.

The bitwise **XOR** (Exclusive OR) operator (`^`) is used here.

**A Quick XOR Refresher:**
At the bit level, XOR compares two bits and outputs a `1` if they differ, a `0` if they match:
- `0 ^ 0 = 0`
- `0 ^ 1 = 1`
- `1 ^ 0 = 1`
- `1 ^ 1 = 0`

Why XOR?
- **1-to-1 Mapping:** Never overwrites data; every input maps to a unique output.
- **Reversibility:** $(A \oplus B) \oplus B = A$.

### Key Properties of XOR in Swizzling

- **Jump a full block without changing the swizzle.**
  - For $0 \leq X < 8$, XOR with `X` affects only the lowest three bits of `j`. Adding `8` leaves those bits unchanged.
  - The order doesn’t matter because `((j + 8) ^ X) == ((j ^ X) + 8)`.
  - In general, for $k \geq 1$ and $0 \leq X < 2^k$,
    $$((j + 2^k) \oplus X) = (j \oplus X) + 2^k$$
  - Write $j = q \cdot 2^k + r$, where $0 \leq r < 2^k$. Adding $2^k$ advances the block index $q$ by one. XOR can change only the position $r$ within the block.

{{< bank-figure "xor-jump" >}}

- **Flip one bit to update the row key.**
  - Adding `4` modulo `8` flips the highest of the three low bits. The `% 8` discards any carry into the next block.
  - For example, `(6 + 4) % 8` and `6 ^ 4` both give `2`. In binary, `110` becomes `010`.
  - For any nonnegative row index `i`, `(i + 4) % 8 == ((i % 8) ^ 4)`.
  - More generally, for $k \geq 1$,
    $$(i + 2^{k-1}) \bmod 2^k = (i \bmod 2^k) \oplus 2^{k-1}$$

{{< bank-figure "xor-flip" >}}

- **Undo the swizzle with the same key.**
  - The second XOR flips the same bits back, so `((j ^ X) ^ X) == j`.
  - For example, key `3` maps logical column `5` to physical column `6`. Applying `6 ^ 3` recovers `5`.

{{< bank-figure "xor-inverse" >}}

### Visualizing the Swizzle

Imagine eight lanes reading the same column of an **8 × 8** matrix, one word per row. In this simplified model, each row spans **eight banks**.

- **Row-major.** The bank is just the column `j`. Reading column 0 sends eight requests for different words to bank 0.
- **XOR swizzle.** Store the word at `(i, j)` in bank `j ^ i`. For column 0, rows 0 through 7 now use banks 0 through 7, one word per bank.

{{< bank-figure "bank-swizzle" >}}

The same idea scales to the [32 banks in our earlier tile](#fig-tile-banks). A 16-byte chunk spans four banks, so the row key picks one of eight groups of four banks.

## 4. Code Breakdown: The `smem_t` Struct and Methods
The core of `permuted_smem.cuh` is the `smem_t` struct, a stateless wrapper around a shared memory pointer.
- **Statelessness:** It holds only the `base` pointer (`b128_t* base`). It does not track current thread positions internally, which saves register space.
- **Templates:** `<SwizzleMode swizzle_mode, uint32_t stride>` resolves the heavy math at compile time. 
- **Granularity:** Every offset calculation and memory operation treats **1 unit = 16 bytes (`b128_t`)**.

A functional summary of the `smem_t` methods:
### I. Initialization
- **`smem_t()` and `set_base(T* new_base)`**: Initialize the struct and set the shared memory base pointer. Compile-time `static_assert` checks ensure `stride` matches the required `SwizzleMode` (e.g., stride must be a multiple of 8 for `k128B`).
### II. Core Swizzling
- **`get_permuted_offset(i, j)`**: Generates the initial scrambled physical offset from logical coordinates `(i, j)` based on stride requirements. More detail in a later section.
### III. Pointer Advancement (Stateless Navigation)
Recalculating the swizzle from scratch in a loop would require tracking `i` and `j`. These methods instead modify the existing physical offset directly using XOR bit flips.
- **`advance_offset_by_row<step_size>(offset)`**: Jumps vertically down `step_size` rows.
- **`advance_offset_by_column<step_size>(offset)`**: Leaps full horizontal swizzle blocks.
- **`advance_offset_by_column<step_size>(offset, step_idx)`**: Sub-block horizontal leaps. 
### IV. Hardware Interfaces (Loads & Stores)
- **`load_128b_async(...)`**: Wraps `cp.async` to pull 128-bit chunks from Global Memory into the swizzled Shared Memory space in the background. A variant with a `predicate` handles boundaries.
- **`ldmatrix_m8n8x2`, `ldmatrix_m8n8x4`, `ldmatrix_m8n8x4_trans`**: Execute the Tensor Core matrix loads. With swizzled underlying memory, these 512-byte and 256-byte loads complete without bank conflicts.
- **`store_128b(offset, gptr)`**: Writes a 128-bit element from swizzled shared memory back to global memory.

## 5. `get_permuted_offset`

`get_permuted_offset` translates a logical 2D matrix coordinate `(i, j)` into its physical 1D offset in the scrambled shared memory.

```c++
  static __device__ __forceinline__ uint32_t get_permuted_offset(const uint32_t &i, const uint32_t &j) {
    if constexpr (swizzle_mode == SwizzleMode::k128B) {
      return i * stride + (j ^ (i % 8));
    } else if constexpr (swizzle_mode == SwizzleMode::k64B) {
      return i * stride + (j ^ ((i / 2) % 4));
    } else if constexpr (swizzle_mode == SwizzleMode::k32B) {
      return i * stride + j;
    }
  }
```

Coordinates `i` (row) and `j` (column) are expressed in units of `128-bit` (`16-byte`) words, not individual elements.
### Linear Base: `i * stride`
Every offset calculation starts with `i * stride`, regardless of swizzle mode.
- `stride` dictates how many `128-bit` words comprise a single row in shared memory.
- `i * stride` gives the starting position of logical row `i` if memory were laid out linearly, without scrambling.
Scrambling depends entirely on what we do next to the column index `j`.
### `SwizzleMode::k128B`
**The Requirement:** `stride` must be a multiple of 8.  
**The Equation:** `i * stride + (j ^ (i % 8))`

In 128B mode, 128 bytes of data match the width of shared memory (32 banks $\times$ 4 bytes). In 16-byte units (`128-bit`), 8 units fill the 32 memory banks.
- `i % 8`: The XOR key comes from the row index, repeating every 8 rows. Eight permutation patterns.
- `j ^ (i % 8)`: The column index `j` is scrambled by XORing it with this repeating key. 

The permutation window (8 units) matches the memory bank boundary. Every unit within the row shifts in a regular way.

**Example (Consecutive Rows, Same Column `j = 0`):**
- **Row 0 (`i = 0`)**: The XOR key is `0 % 8 = 0`. The physical chunk offset within the row is `0 ^ 0 = 0`.
- **Row 1 (`i = 1`)**: The XOR key is `1 % 8 = 1`. The physical chunk offset within the row is `0 ^ 1 = 1`.
- **Row 2 (`i = 2`)**: The XOR key is `2 % 8 = 2`. The physical chunk offset within the row is `0 ^ 2 = 2`.

Looking down the same logical column (`j = 0`), the physical chunk position shifts from 0 to 1 to 2. Vertically stacked elements spread across different hardware banks conflicts during multi-row loads are avoided.
### `SwizzleMode::k64B`
**The Requirement:** `stride` must be exactly 4.  
**The Equation:** `i * stride + (j ^ ((i / 2) % 4))`

In 64B mode, one row spans 64 bytes—4 units in 16-byte terms. Sixty-four bytes cover only 16 banks (half the total). A simple `i % 4` swizzle would still cause conflicts between rows. Vertical accesses can overlap within the same 16-bank region.

Why `(i / 2) % 4`:
1. `i / 2`: Integer division makes adjacent paired rows share the same XOR key (`i = 0` and `i = 1` both yield key `0`).
2. Grouping by twos: Row 0 starts at physical unit 0, Row 1 at unit 4 (`stride = 4`). Row 0 covers units 0–3, Row 1 covers 4–7. No shared banks—no conflict.
3. They can share the same scrambling pattern safely.
4. `% 4` cycles this shared pattern over 4 paired groups.

**Example (Consecutive Rows, Same Column `j = 0`):**
- **Row 0 (`i = 0`)**: The XOR key is `(0 / 2) % 4 = 0`. The row offset is `0 * 4 = 0`. Total physical offset: `0 + (0 ^ 0) = 0` (starts at Bank 0).
- **Row 1 (`i = 1`)**: The XOR key is `(1 / 2) % 4 = 0`. The row offset is `1 * 4 = 4`. Total physical offset: `4 + (0 ^ 0) = 4` (starts at Bank 16).
  - *Note:* Row 0 and Row 1 share the same key because their offsets (0 and 4) hit entirely different, non-conflicting banks natively.
- **Row 2 (`i = 2`)**: The XOR key is `(2 / 2) % 4 = 1`. The row offset is `2 * 4 = 8`. Total physical offset: `8 + (0 ^ 1) = 9` (starts at Bank 4).
### `SwizzleMode::k32B`
**The Requirement:** `stride` must be exactly 2.  
**The Equation:** `i * stride + j`

At 32-byte width, each row is only two 16-byte chunks. Data density per row is low enough that `ldmatrix` accesses stay within a single warp transaction—one that already respects the 32-bank hardware boundaries. An XOR permutation here would waste an instruction cycle without benefit. This mode uses a linear layout.

The stride is small (32 bytes). Reading consecutive vertical rows maps to adjacent chunks of hardware memory banks; overlap is avoided naturally.

{{< bank-figure "permuted-offset" >}}

### How `cp.async` and `ldmatrix` share an address

An FP16 value takes **2 bytes**. We swizzle a whole **16-byte `uint4`** at a time. That’s eight consecutive FP16 values, exactly one row of an 8 × 8 FP16 tile. The eight values keep their order inside the chunk.

So when do we swizzle? **When we choose the destination of [`cp.async`](../flash-attention-1/#2-code-breakdown-load_128b).** Each lane computes its shared memory address before it issues the copy. The chunk lands in its final slot in one step.

For the [standard `ldmatrix.x4` load](../flash-attention-2/#fig-x4), use `k128B`, a stride of eight `uint4` chunks and a tile starting at `(0, 0)`. We’ll call the shared array `smem` and assume it starts at bank 0.

In **G0**, lanes 0–7 supply the addresses of logical chunk 0 in rows 0–7. Since `0 ^ i = i`, each row uses a different physical slot. Each slot spans four banks, so the eight rows cover all 32 banks once.

Follow **lane 2** through the A-tile helpers above.

1. **Copy.** Lane 2 takes row 2, columns 0–7 from global memory. That’s logical chunk `j = 0`. The physical slot is `0 ^ (2 % 8) = 2`, so `cp.async` writes to `&smem[2][2]`.
2. **Read.** Once the copies have completed and the warp has synchronized, lane 2 supplies **that same address** to [`ldmatrix.x4`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix). Both instructions use `base + 18`, since `2 * 8 + 2 = 18` and `base` points to `uint4` chunks.
3. **Distribute.** The warp splits those eight values into four FP16 pairs. Lanes 8–11 each receive one pair in `R0`. Lane 2 supplied the row address. Its own `R0` comes from row 0.

This **16 × 16 FP16 tile** has just two logical chunks per row. In row 4, `c[4,0]` holds columns 0–7 and `c[4,1]` holds columns 8–15. The shared memory stride is eight slots, so XOR places these two chunks in slots 4 and 5. The other six slots in that row fall outside this tile.

{{< bank-figure "shared-address" >}}

Start at **`c[2,0]`** (G0, lane 2). Pick **`c[2,1]`** to move right to G2, lane 18. Both chunks belong to row 2. The shared slot changes from 2 to 3, and lanes 8–11 receive the second chunk’s pairs in `R2`.

Now compare **`c[10,0]`** (G1) and **`c[10,1]`** (G3). Row 10 uses the same XOR key as row 2, but those slots belong to a different row in shared memory.

## 6. Advancing the Pointer
We already have the physical offset for `A[i, j]`. Can we move down four rows in the same logical column without keeping `i` and `j` in registers?

```c++
template <uint32_t step_size>
static __device__ __forceinline__ uint32_t advance_offset_by_row(const uint32_t &offset) {
  if constexpr (swizzle_mode == SwizzleMode::k128B) {
    static_assert(step_size == 4 || step_size % 8 == 0, "Unsupported step size");
    if constexpr (step_size == 4) {
      return (offset ^ 0x4) + step_size * stride;
    } else {
      // step_size % 8 == 0
      return offset + step_size * stride;
    }
  } else if constexpr (swizzle_mode == SwizzleMode::k64B) {
    static_assert(step_size == 4 || step_size % 8 == 0, "Unsupported step size");
    if constexpr (step_size == 4) {
      return (offset ^ 0x2) + step_size * stride;
    } else {
      // step_size % 8 == 0
      return offset + step_size * stride;
    }
  } else if constexpr (swizzle_mode == SwizzleMode::k32B) {
    return offset + step_size * stride;
  }
}
```

### `SwizzleMode::k128B`

**Why can we apply `^ 0x4` to the whole offset?** The row key is `i % 8`. The full `offset` includes both the row base `i * stride` and the swizzled column `j ^ (i % 8)`.

Since `stride` is a multiple of eight, the low three bits of `i * stride` are always `000`. Flipping the 4s bit of `offset` therefore changes only the swizzled column. Since XOR is associative, we can group `^ 4` with `i % 8` to get the [new row key](#fig-xor-flip). Meanwhile, `4 * stride` advances the row base.

```text
(offset ^ 4) + 4 * stride
= ((i * stride + (j ^ (i % 8))) ^ 4) + 4 * stride  // Substitute the formula for offset.
= i * stride + ((j ^ (i % 8)) ^ 4) + 4 * stride    // ^ 4 skips the base (low bits 000).
= (i + 4) * stride + (j ^ ((i % 8) ^ 4))           // Factor stride and regroup the XORs.
= (i + 4) * stride + (j ^ ((i + 4) % 8))           // Adding 4 mod 8 flips the 4s bit.
```

The last line is exactly `get_permuted_offset(i + 4, j)`. We’ve moved down four rows in the **same logical column** using only the original `offset` and `stride`.

**For a multiple of eight rows**, the key repeats. The slot stays the same, so we only add `step_size * stride`.

### `SwizzleMode::k64B`

**Why does moving down four rows use `^ 0x2` here?** The key is `(i / 2) % 4`. Integer division groups rows into pairs. Moving down **four rows** advances the pair index by **two** because `(i + 4) / 2 == i / 2 + 2`. Adding two modulo four flips only the 2s bit of the key, exactly what `^ 2` does.

With `stride = 4`, the low two bits of `i * stride` are always `00`. As in `k128B`, we can apply the flip to the full offset because it changes only the swizzled column.

```text
(offset ^ 2) + 4 * stride
= ((i * stride + (j ^ ((i / 2) % 4))) ^ 2) + 4 * stride  // Expand the offset formula.
= i * stride + ((j ^ ((i / 2) % 4)) ^ 2) + 4 * stride    // The base ends in 00.
= (i + 4) * stride + (j ^ (((i / 2) % 4) ^ 2))           // Factor stride, regroup XORs.
= (i + 4) * stride + (j ^ (((i + 4) / 2) % 4))           // +2 mod 4 flips the 2s bit.
```

The last line is `get_permuted_offset(i + 4, j)`. The row base advances by `4 * stride`, and the new key keeps us in the **same logical column**.

**For a multiple of eight rows**, the pair index advances by a multiple of four. The key repeats, so we only add `step_size * stride`.

### `SwizzleMode::k32B`
No XOR scrambling in 32B mode. Return `offset + step_size * stride`.

{{< bank-figure "advance-row" >}}

## 7. Advancing Columns: Simple Block Jump

```c++
template <uint32_t step_size>
static __device__ __forceinline__ uint32_t advance_offset_by_column(const uint32_t &offset) {
  if constexpr (swizzle_mode == SwizzleMode::k128B) {
    static_assert(step_size % 8 == 0,
                  "Unsupported step size");
    return offset + step_size;
  } else if constexpr (swizzle_mode == SwizzleMode::k64B) {
    static_assert(step_size == 4, "Unsupported step size");
    return offset + step_size;
  } else if constexpr (swizzle_mode == SwizzleMode::k32B) {
    static_assert(step_size == 2, "Unsupported step size");
    return offset + step_size;
  }
}
```

**Why does `offset + step_size` work?** A whole block jump preserves the physical slot **within the block**. Each step counts 16-byte chunks.

For `k128B`, the key `i % 8` changes only the low three bits of the column. Adding eight leaves those bits alone. Using the [full-block XOR identity](#fig-xor-jump), we can move the addition inside the XOR.

```text
offset + 8
= i * stride + (j ^ (i % 8)) + 8
= i * stride + ((j + 8) ^ (i % 8))
```

As long as `j + 8 < stride`, this is `get_permuted_offset(i, j + 8)`. The same argument works for any multiple of eight that stays in the row.

**What if one block fills the row?** With the strides from Section 5, a full jump then lands in the same physical slot of the next row.

- **`k64B`** adds four chunks. If the next row has a different XOR key, the column at that slot changes. To recover it, XOR the slot with the **destination row’s key**.
- **`k32B`** adds two chunks. The layout is linear, so the column stays the same.

{{< bank-figure "advance-column" >}}

## 8. Advancing Columns: `step_idx`
Inside a block, a jump of two logical columns can move the physical pointer **backwards**. How do we find the next offset without recomputing the swizzle?

- **`step_size`** is the number of 16-byte chunks per jump. We’ll start with `k128B` and a step size of `2` (32 bytes).
- **`step_idx`** counts completed jumps. Starting at column 0, step 0 takes us from 0 to 2, and step 3 takes us from 6 to 8.

```c++
template <uint32_t step_size> // step_size = 2
static __device__ __forceinline__ uint32_t advance_offset_by_column(const uint32_t &offset, const uint32_t &step_idx) {
  if constexpr (swizzle_mode == SwizzleMode::k128B) {
    if constexpr (step_size == 2) {
      return (offset ^ (0x2 + (0x4 * (step_idx % 2 == 1)))) + (step_idx % 4 == 3) * 8;
    } 
  }
}

```

### Deriving the Progression
Follow columns `0, 2, 4, 6, 8, …` in one row with a stride of 32 chunks. The **row key** `MASK = i % 8` stays fixed. Ignoring the row base, the current physical slot is `P = j ^ MASK`.

Which **step mask** $X$ turns the current slot into the one for column `j + 2`?
$$P \oplus X = (j + 2) \oplus \text{MASK}$$
Substitute $P = j \oplus \text{MASK}$ into the left side.
$$\small (j \!\oplus\! \text{MASK}) \!\oplus\! X \!=\! (j \!+\! 2) \!\oplus\! \text{MASK}$$

**Why XOR both sides?** We want to isolate $X$, the bits we need to flip in the current slot. XOR undoes itself. Two copies of the same value cancel, and XOR with zero leaves a value unchanged.

**1. Cancel the row key.** Both columns use the same row key. XOR both sides with `MASK`. We can reorder and regroup the XORs, so each side contains $\text{MASK} \oplus \text{MASK} = 0$.

$$
\begin{aligned}
j \oplus X \oplus 0 &= (j + 2) \oplus 0 \\
j \oplus X &= j + 2
\end{aligned}
$$

**2. Isolate the step mask.** XOR both sides with $j$. The two copies of $j$ on the left cancel.

$$
\begin{aligned}
(j \oplus j) \oplus X &= j \oplus (j + 2) \\
0 \oplus X &= j \oplus (j + 2) \\
X &= j \oplus (j + 2)
\end{aligned}
$$

This gives us exactly the bits where the two logical columns differ. The row key flips the same bits in both columns, so it leaves that difference unchanged. That’s why **every row can use the same step mask** for a given column transition.

1. **Step 0 (`step_idx = 0`): Transition `j = 0` $\rightarrow$ `2`**
   - $X = 0 \oplus 2$
   - Binary: `000` $\oplus$ `010` = `010` (Target: **`2`**)
   - Required Operation: `offset ^ 0x2`

2. **Step 1 (`step_idx = 1`): Transition `j = 2` $\rightarrow$ `4`**
   - $X = 2 \oplus 4$
   - Binary: `010` $\oplus$ `100` = `110` (Target: **`6`**)
   - Required Operation: `offset ^ 0x6`

3. **Step 2 (`step_idx = 2`): Transition `j = 4` $\rightarrow$ `6`**
   - $X = 4 \oplus 6$
   - Binary: `100` $\oplus$ `110` = `010` (Target: **`2`**)
   - Required Operation: `offset ^ 0x2`

4. **Step 3 (`step_idx = 3`): Transition `j = 6` $\rightarrow$ `8`**
   - `6 ^ 8 = 14` works for this first boundary. But at the next boundary, `14 ^ 16 = 30`. The carry can change more bits each time, so a single fixed XOR mask won’t handle every crossing.
   - Instead, **wrap within the block**. XOR with `6` changes the in-block column from `110` to `000` while preserving the row key. In the first block, `(6 ^ MASK) ^ 6 = 0 ^ MASK`.
   - Then **advance one block**. Adding `8` preserves that slot in the next block. Steps 3 and 7 can both use `(offset ^ 0x6) + 8`.

### Combining the Two Operations {#collapsing-into-a-single-instruction}
The final line combines both pieces into one expression. The XOR and the `+ 8` are **separate terms** with different conditions:

**Step mask** — generates the repeating sequence `[2, 6, 2, 6]`:
- Base value is always `2` (`0x2`).
- On odd steps (`step_idx % 2 == 1`), add `4` (`0x4`) to get `6`.
- The step mask is `0x2 + (0x4 * (step_idx % 2 == 1))`.

**Block leap** — added only when `step_idx % 4 == 3` (Steps 3, 7, 11, …):
- `(step_idx % 4 == 3) * 8` evaluates to `8` on those steps and `0` on all others.

Putting it together:
`return (offset ^ (0x2 + (0x4 * (step_idx % 2 == 1)))) + (step_idx % 4 == 3) * 8;`

Compare **steps 3 and 7** at the default settings. Both use `^ 6` followed by `+ 8`, even though the offsets differ. Each step starts from the previous step’s result.

The figure starts the cycle at `step_idx = 0`. With a step size of two, start at column 0 for the even columns or column 1 for the odd ones. If a jump crosses a row boundary, the destination row’s key tells us which column occupies the new slot.

{{< bank-figure "column-step" >}}

## References

- NVIDIA. [*Parallel Thread Execution ISA*](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (PTX reference).
- FlashInfer [`permuted_smem.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/permuted_smem.cuh) (Apache 2.0), as adapted in [SageAttention](https://github.com/thu-ml/SageAttention).
- [Part 1: Shared Memory](../flash-attention-1/) · [Part 2: `ldmatrix` and MMA](../flash-attention-2/)

## Changelog

**December 14, 2026**

- Added twelve interactive diagrams. [Trace a warp’s bank accesses](#fig-bank-stride), inspect the addresses supplied to `ldmatrix`, or compare row-major and XOR-swizzled layouts.
- Illustrated how `cp.async` and `ldmatrix` use the [same shared-memory address](#fig-shared-address). Pick a lane to follow one 16-byte chunk from global memory to four register pairs.
- Added an [offset calculator](#fig-permuted-offset) for `k128B`, `k64B`, and `k32B`. Compare row advances and full column jumps with a fresh calculation of the destination offset.
- Derived the XOR step mask and corrected the explanation of block crossings. [Compare steps 3 and 7](#fig-column-step) to see why both use `^ 6` followed by `+ 8` when advancing two chunks at a time in `k128B`.
