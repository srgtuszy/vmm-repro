# ROCm VMM Bug Reproducer & Fix Verification

Standalone reproduction, verification, and benchmarking toolkit for the AMD ROCm/HIP Virtual Memory Management (VMM) issue where `hipMemSetAccess` returns `hipErrorInvalidValue` on RDNA4 GPUs (`gfx1201`).

This bug is a blocker for running inference libraries (`llama.cpp`, `vLLM`) with VMM enabled on ROCm 7.1.0 / 7.2.4.

## Related Issues

- **ROCm Systems Issue:** [ROCm/rocm-systems#2516](https://github.com/ROCm/rocm-systems/issues/2516)
- **Fix PR:** [srgtuszy/rocm-systems — users/srgtuszy/fix-vmm-rdna4-develop-2516](https://github.com/srgtuszy/rocm-systems/tree/users/srgtuszy/fix-vmm-rdna4-develop-2516)

---

## Root Cause

Two bugs combine to break VMM on RDNA4:

1. **Granularity alignment (RDNA4-specific):** `hipMemGetAllocationGranularity` reports 4 KB for device memory, but the RDNA4 GMC page-table walker requires 2 MB huge-page alignment. 4 KB mappings cause hardware `WALKER_ERROR` page faults when matrix-core instructions touch unaligned boundaries.

2. **Sub-buffer validation (all architectures):** The `hipMemSetAccess` validation loop accumulates sub-buffer sizes starting from index 0, so any `hipMemSetAccess` call targeting a sub-buffer at offset > 0 fails with `hipErrorInvalidValue`.

---

## Repository Contents

| File | Description |
|------|-------------|
| `issue2516_repro.cpp` | Minimal C++ reproducer — maps 3 contiguous VMM regions and sets access |
| `range_validation_test.cpp` | Exhaustive sub-buffer boundary validation test |
| `main.cpp` | Original VMM reproducer from issue #2516 |
| `verify_fix.py` | **End-to-end script:** reproduces the bug, cherry-picks the fix, and verifies it |
| `run_benchmarks.py` | **Benchmark script:** builds VMM-enabled and VMM-disabled `llama-bench`, runs both, and compares |
| `benchmark_server.py` | Concurrent inference benchmark against a running llama.cpp server |
| `build.sh` | Simple build helper for the C++ reproducers |

---

## Quick Start

### Prerequisites

- AMD GPU with ROCm 7.2.x installed at `/opt/rocm`
- `hipcc` on `PATH`
- Python 3.8+
- ~6 GB disk for the sparse monorepo clone + build artifacts

### 1. Reproduce the bug & verify the fix

```bash
python3 verify_fix.py
```

This will:
1. Sparse-clone `ROCm/rocm-systems` (`projects/clr` only) at `release/rocm-rel-7.2`
2. Build the **unpatched** CLR runtime
3. Compile & run `issue2516_repro.cpp` — expects `hipErrorInvalidValue` (**reproduces the bug**)
4. Cherry-pick the fix commit from `srgtuszy/rocm-systems`
5. Rebuild the **patched** CLR runtime
6. Run the reproducer again — expects `SUCCESS` (**verifies the fix**)

Options:
```bash
python3 verify_fix.py --workdir /tmp/vmm-verify -j 16   # custom location, 16 threads
python3 verify_fix.py --skip-clone                       # reuse existing clone
```

### 2. Run performance benchmarks (VMM vs non-VMM)

```bash
python3 run_benchmarks.py
```

This will:
1. Build `llama-bench` with VMM **enabled** (`-DGGML_HIP_NO_VMM=OFF`)
2. Build `llama-bench` with VMM **disabled** (`-DGGML_HIP_NO_VMM=ON`)
3. Run both at depths 0 / 16k / 65k / 127k
4. Output a Markdown comparison table to `benchmark_comparison.md`

Options:
```bash
python3 run_benchmarks.py \
    --model /path/to/model.gguf \
    --llama-dir /path/to/llama.cpp \
    --lib-dir /path/to/patched/hip/lib \
    --threads 16
```

### 3. Manual reproducer build & run

```bash
./build.sh                    # compile main.cpp → vmm_reproducer
./vmm_reproducer              # run against system-installed HIP runtime
```

Or compile the standalone issue reproducer directly:
```bash
hipcc -O3 -std=c++17 issue2516_repro.cpp -o issue2516_repro
./issue2516_repro
```

### 4. Server benchmark

```bash
export LLAMA_API_KEY="your-api-key"   # optional, omit if server has no auth
python3 benchmark_server.py
```

