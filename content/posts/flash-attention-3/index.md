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

You can find Part 1 [here](../flash-attention-1/) and Part 2 [here](../flash-attention-2/).

## Introduction

This is **Part 3** of the series.

- **[Part 1](../flash-attention-1/)** — `cp.async`: shared memory and how to fill it without stalling SMs.
- **[Part 2](../flash-attention-2/)** — **`ldmatrix`** and **`mma.sync`**: load fragments from shared memory into warp registers and run Tensor Core MMA.

Part 3 closes a gap Part 2 left open: **`ldmatrix` can bank-conflict** if shared memory is laid out naively. **`permuted_smem.cuh`** XOR-swizzles tile storage so warp-wide `ldmatrix` / `cp.async` traffic spreads across all 32 shared-memory banks.

The listing below is adapted from SageAttention's’s [`permuted_smem.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/permuted_smem.cuh) (as used in [SageAttention](https://github.com/thu-ml/SageAttention); Apache 2.0), stripped to the device-side helpers the post walks through.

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

NVIDIA GPUs organize shared memory into 32 independent memory banks.

Each bank is exactly 4 bytes (32 bits) wide. They wrap around sequentially. At 128 bytes (32 banks $\times$ 4 bytes), the mapping wraps back to Bank 0.

The layout looks like:

| **Bank ID** | **Primary Byte Range** | **Wrap-around Byte Range** |
| :---------: | :-------------------: | :------------------------: |
| **Bank 0**  | Bytes 0-3              | Bytes 128-131              |
| **Bank 1**  | Bytes 4-7              | Bytes 132-135              |
| **Bank 2**  | Bytes 8-11             | Bytes 136-139              |
| ...         | ...                    | ...                        |
| **Bank 31** | Bytes 124-127          | Bytes 252-255              |

A hardware intersection called a **Crossbar Switch** connects the 32 threads in a warp to these 32 banks.

**The Rule of 32:** When a warp (32 threads) executes a memory read instruction, the hardware attempts to route all 32 requests through the crossbar concurrently.
- **Maximum Speed (1 Cycle):** All 32 threads request addresses mapping to 32 **different** banks.
- **Serialization / Stall (N Cycles):** Multiple threads hit the **same** bank for different physical addresses. Conflicting threads are forced to wait in line.

A 2-way bank conflict can drop shared memory bandwidth by 50%. An 8-way conflict may drop it to 12.5%.

### Example Conflict Scenario: `smem[tid]` vs `smem[tid * 2]`

Let's assume a 1D `float` array (4 bytes per element):

| **Scenario**   | **Code Pattern**        | **Thread 0 Reads** | **Thread 16 Reads**  | **Resulting Latency**             |
| :------------: | :--------------------: | :----------------: | :------------------: | :-------------------------------: |
| **Optimal**    | `smem[threadIdx.x]`     | Bank 0 (Element 0) | Bank 16 (Element 16) | **1 Cycle** (Perfect mapping)     |
| **Bottleneck** | `smem[threadIdx.x * 2]` | Bank 0 (Element 0) | Bank 0 (Element 32)  | **2 Cycles** (Conflict at Bank 0) |

## 2. `ldmatrix` instruction issue

### Setup: The "Huge Tile"
Assume a large chunk of Shared Memory containing a $128 \times 128$ matrix of `half` (FP16) elements:

```c++
__shared__ uint4 hugeTile[128][16]; 
```

- **Physical View:** `uint4` is 128 bits (16 bytes). A single 16-byte read natively spans **4 entire memory banks**.
- **Logical View:** Because one `uint4` holds **8 `half` elements**, one `uint4` equals one complete row of an $8 \times 8$ matrix tile.

### `ldmatrix.x4`: Loading a 16x16 Patch

Tensor Cores use instructions like `ldmatrix_m8n8x4` to grab four $8 \times 8$ tiles at once ($16 \times 16$ patch, or 512 bytes). The hardware splits the warp into 4 groups of 8 threads, assigning each group a specific quadrant.

| **Group** | **Threads** | **Target Quadrant** | **Pointer Address**     |
| :-------: | :---------: | :-----------------: | :---------------------: |
| **0**     | 0 - 7       | **Top-Left**        | `&hugeTile[0][0]` + row |
| **1**     | 8 - 15      | **Bottom-Left**     | `&hugeTile[8][0]` + row |
| **2**     | 16 - 23     | **Top-Right**       | `&hugeTile[0][1]` + row |
| **3**     | 24 - 31     | **Bottom-Right**    | `&hugeTile[8][1]` + row |

**The Conflict:** Focus on Group 0. Threads 0–7 grab the 8 rows of the Top-Left quadrant.
- **T0** requests `&hugeTile[0][0]`
- **T1** requests `&hugeTile[1][0]`
- ...
- **T7** requests `&hugeTile[7][0]`.

With data laid out normally in memory (row-major order) and a matrix width that is a multiple of 128 bytes, `hugeTile[0][0]` and `hugeTile[1][0]` vertically align and fall into the **same memory bank**. Eight threads ask for the same bank at once when `ldmatrix` runs which an 8-way bank conflict.

### `ldmatrix.x2`: The Half-Warp Loader (16x8 Patch)

This instruction loads two $8 \times 8$ tiles stacked vertically. Only the first 16 threads provide addresses (Groups 0 and 1), pointing to the Top Tile and Bottom Tile. Threads 16–31 are ignored. Output distribution logic stays the same; it fills 2 registers instead of 4.
### The Solution: 
Scramble the memory. Store data deliberately in the "wrong" places. By offsetting where data sits based on its row, when `ldmatrix` Group 0 reads a logical column (`hugeTile[0][0]` to `hugeTile[7][0]`), the physical addresses spread diagonally across 32 different banks. The 512-byte load executes without conflicts.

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
Computer memory scales in powers of 2. Bitwise XOR interacts with addition in predictable ways that `permuted_smem` relies on:

1. **Leap over Disjoint Bits:**
   Consider `(j ^ X)` where `X < 8`. In binary, `X` occupies only the lowest 3 bits (the 1s, 2s, and 4s places). 
   Adding exactly `8` to `j` modifies only the `8s` place and higher (bit 3 and up). 
   `X` touches bits 0–2; `+ 8` touches bit 3 and higher. They operate in separate bit ranges. The addition of 8 introduces no carries into the lower 3 bits.
   The addition passes through the XOR unchanged:
   `((j + 8) ^ X) == (j ^ X) + 8`
   This generalizes to: for any $k \geq 1$ and $X < 2^k$,
   $$((j + 2^k) \oplus X) = (j \oplus X) + 2^k$$
   Split $j = q \cdot 2^k + r$ where $r = j \% 2^k$. Here $r$ is the **low part** (bits $0$ through $k-1$) and $q \cdot 2^k$ is the **high part** (bit $k$ and above). Adding $2^k$ bumps $q$ but leaves $r$ untouched—no carry into the low $k$ bits. XOR with $X < 2^k$ only scrambles $r$. Because each operation touches a different region, order does not matter: add $2^k$ then XOR, or XOR then add $2^k$.

2. **The Modular Bit-Flip:**
   Adding a power of 2 at the mid-point boundary of a modulo operation can match an XOR flip. 
   For example, `(i + 4) % 8 == (i % 8) ^ 4`. Adding `4` (`100` in binary) to a 3-bit space flips the top bit - `1`. Any carry into the `8s` place is removed by `% 8`, reproducing the no-carry behavior. This generalizes to: 
   $$(i+2^{k-1})\%2^k = (i\%2^k)\oplus 2^{k-1}$$
   

3. **Stateless Reversibility:**
   `(A ^ B) ^ B = A`, applying the XOR key again undoes it.

### Visualizing the Swizzle

Consider a simplified 4x4 matrix where each cell represents a memory bank number.

**Row-Major (Unswizzled):** Reading down Column 0 produces a 4-way collision at Bank 0.

| **Logical Row** | **Col 0** | **Col 1** | **Col 2** | **Col 3** |
| :-------------: | :-------: | :-------: | :-------: | :-------: |
| **Row 0**       | Bank 0    | Bank 1    | Bank 2    | Bank 3    |
| **Row 1**       | Bank 0    | Bank 1    | Bank 2    | Bank 3    |
| **Row 2**       | Bank 0    | Bank 1    | Bank 2    | Bank 3    |

**Swizzled (XOR applied):**
Apply the formula `Col ^ Row`. Column 0 spreads across Banks 0, 1, and 2.

| **Logical Row (Key)** | **Col 0** | **Col 1** | **Col 2** | **Col 3** |
| :-------------------: | :-------: | :-------: | :-------: | :-------: |
| **Row 0** (XOR 0)     | Bank 0    | Bank 1    | Bank 2    | Bank 3    |
| **Row 1** (XOR 1)     | Bank 1    | Bank 0    | Bank 3    | Bank 2    |
| **Row 2** (XOR 2)     | Bank 2    | Bank 3    | Bank 0    | Bank 1    |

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

## 6. Advancing the Pointer
Storing logical coordinates `i` and `j` in local variables for every thread—just to recalculate the swizzled offset consumes registers that could hold matrix tiles. 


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

**The Logic by Swizzle Mode:**
### `SwizzleMode::k128B`
From `get_permuted_offset`, the logical column `j` was scrambled by XORing it with the key `i % 8`. That key acts as a mask, flipping specific bits of the column index to produce the physical memory offset.
- **`step_size == 4`:** Moving down 4 rows, the new XOR key (mask) must be `(i + 4) % 8`. As discussed before, adding 4 (`100` in binary) to a 3-bit number flips the highest bit while lower bits stay put. XOR flips a specific bit. So `(i + 4) % 8 == (i % 8) ^ 4`. Applying `offset ^ 0x4` flips that bit in the already scrambled value, updating the XOR pattern for the new row. Then add `step_size * stride` to move the pointer down linearly.
- **`step_size % 8 == 0`:** Moving down by a multiple of 8 rows, `(i + 8) % 8 == i % 8`. The XOR key repeats. No XOR manipulation needed—just add `step_size * stride`.
### `SwizzleMode::k64B`
Here the physical column was scrambled using the XOR key (mask) `(i / 2) % 4`.
- **`step_size == 4`:** Moving down 4 rows, the logical row becomes `i + 4`. 
  - The new mask: `((i + 4) / 2) % 4 == (i / 2 + 2) % 4`. 
  - Adding 2 (`010` in binary) to a 2-bit number flips the `2s` bit. 
  - So `(i / 2 + 2) % 4 == ((i / 2) % 4) ^ 2`. Compute `offset ^ 0x2` to reach the correct scrambled pattern for the new row.
- **`step_size % 8 == 0`:** Moving down 8 rows, the new mask `((i + 8) / 2) % 4 == (i / 2 + 4) % 4 == (i / 2) % 4`. The XOR key repeats. Again, just add `step_size * stride`.
### `SwizzleMode::k32B`
No XOR scrambling in 32B mode. Return `offset + step_size * stride`.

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

At a swizzled `offset`, we jump forward in the same row. Why is it a simple addition (`offset + step_size`) instead of something more complex?

The strict `static_assert(step_size % 8 == 0)` matters. `step_size` must be a multiple of the swizzle block size (8 units = 128 bytes).

The `XOR_KEY` scrambling pattern repeats every 8 units. Jumping horizontally by 8 skips the scrambled intermediate columns. You leave the current swizzle block and land in the same relative position (same XOR pattern) in the next memory block.

From the "Key Properties" section: `(j + 8) ^ X` (where `X < 8`) simplifies to `(j ^ X) + 8`.

## 8. Advancing Columns: `step_idx`
The most complex algorithm in the file. Used when iterating horizontally across a matrix tile in the inner MMA pipeline loop. 

First, lets distinguish these two variables:

- **`step_size` (the "Stride"):** How wide the jump is. Fixed at `2` units (32 bytes) in this code, we always move forward by 2 logical units.
- **`step_idx` (the "Step Counter"):** How many jumps we have taken so far (step 0, step 1, step 2, etc.).

Memory is scrambled. The distance between addresses changes over time. You cannot just add `2`. You need to know which step you are on (`step_idx`) so the formula can apply the correct XOR mask.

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
We want logical column `j` to progress as `0, 2, 4, 6, 8...`
The physical pointer offset `P` is scrambled. Ignoring the row base, the offset is effectively `P = j ^ MASK`.

- $P$ is the scrambled physical pointer
- $\text{MASK}$ is the XOR scramble.
- $j$ is the logical column
- So, $P=j\oplus \text{MASK}$

We want to transition from `j` to `j + 2` purely by XORing the current offset by some value `X`:
$$P \oplus X = (j + 2) \oplus \text{MASK}$$
Substitute $P$:
$$(j \oplus \text{MASK}) \oplus X = (j + 2) \oplus \text{MASK}$$
XOR is commutative; the mask cancels when applied to both sides. Isolate `X`:
$$X = j \oplus (j + 2)$$
Compute $X = j \oplus (j + 2)$ for each in-block step to find the required XOR operations. This works whenever the next column $j + 2$ still lies in the same 8-unit swizzle block ($j + 2 < 8$):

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
   - The formula above **breaks** here: $X = 6 \oplus 8 = 14$ (`1110`). A single `offset ^ 14` does not reach $(8 \oplus \text{MASK})$, $j = 8$ sits in the **next** 8-unit swizzle block, not the current one.
   - This step needs **two independent pieces** in the final instruction:
     - **XOR key `6`** — still from the repeating `[2, 6, 2, 6]` cycle (`step_idx % 2 == 1`), same as Step 1. It is *not* $6 \oplus 8$.
     - **Block leap `+ 8`** — added only when `step_idx % 4 == 3` (remainder 3 after dividing by 4). Steps 0–2 never add 8; Step 3 does because four jumps of `2` have exhausted columns `0, 2, 4, 6` in the current block.
   - Why `(offset ^ 6) + 8` works together:
     1. `^ 6` resets the in-block column: $(6 \oplus \text{MASK}) \oplus 6 = 0 \oplus \text{MASK}$.
     2. `+ 8` leaps to the next swizzle block. By the disjoint-bits property: $(0 \oplus \text{MASK}) + 8 = (8 \oplus \text{MASK})$.
   - Required Operation: `(offset ^ 0x6) + (step_idx % 4 == 3) * 8` → at `step_idx = 3`, this is `(offset ^ 0x6) + 8`.

### Collapsing into a Single Instruction
The final line combines both pieces into one expression. The XOR and the `+ 8` are **separate terms** with different conditions:

**XOR key** — generates the repeating sequence `[2, 6, 2, 6]`:
- Base value is always `2` (`0x2`).
- On odd steps (`step_idx % 2 == 1`), add `4` (`0x4`) to get `6`.
- XOR key: `0x2 + (0x4 * (step_idx % 2 == 1))`

**Block leap** — added only when `step_idx % 4 == 3` (Steps 3, 7, 11, …):
- `(step_idx % 4 == 3) * 8` evaluates to `8` on those steps and `0` on all others.

Putting it together:
`return (offset ^ (0x2 + (0x4 * (step_idx % 2 == 1)))) + (step_idx % 4 == 3) * 8;`

## References

- NVIDIA. [*Parallel Thread Execution ISA*](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (PTX reference).
- FlashInfer [`permuted_smem.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/permuted_smem.cuh) (Apache 2.0), as adapted in [SageAttention](https://github.com/thu-ml/SageAttention).
- [Part 1: Shared Memory](../flash-attention-1/) · [Part 2: `ldmatrix` and MMA](../flash-attention-2/)
