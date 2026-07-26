# ROCm VMM hipMemSetAccess Bug Reproducer

This is a standalone C++ reproduction project for the AMD ROCm/HIP Virtual Memory Management (VMM) issue where `hipMemSetAccess` unexpectedly returns `hipErrorInvalidValue` (invalid argument) when setting access permissions on mapped sub-buffers within a reserved virtual address space.

This bug is a blocker for running machine learning frameworks (such as `llama.cpp` and `vLLM`) with VMM enabled on ROCm 7.1.0 and 7.2.4.

## Related Issues
*   **ROCm Core Issue:** [ROCm/ROCm#6521](https://github.com/ROCm/ROCm/issues/6521)
*   **ROCm Systems Issue:** [ROCm/rocm-systems#2516](https://github.com/ROCm/rocm-systems/issues/2516)

---

## Technical Details

In the VMM workflow, virtual memory management is split into three steps:
1.  **Reserve Address Space:** Reserve a large contiguous range of virtual addresses (e.g. 32 GB for KV caches) using `hipMemAddressReserve`.
2.  **Create and Map Handles:** Dynamically create physical memory handles with `hipMemCreate` and map them to consecutive offsets in the reserved virtual memory pool using `hipMemMap`.
3.  **Set Access Flags:** Enable read/write access permissions on the mapped sub-buffers using `hipMemSetAccess`.

### Root Cause
Under ROCm 7.1.0/7.2.4, the validation check inside `hipMemSetAccess` incorrectly compares the requested target `size` to the *accumulated* buffer size of all mappings in the virtual address space (e.g. `if (accumulated_buffer_size != size)`) rather than checking against the individual mapped handle's size. Once multiple blocks are mapped, subsequent sub-buffer calls fail validation and return `hipErrorInvalidValue`.

---

## Build and Run Instructions

### Prerequisites
*   AMD GPU with VMM support.
*   ROCm/HIP toolkit installed (usually in `/opt/rocm`).

### Step 1: Compile the Reproducer
Run the build script:
```bash
./build.sh
```
*(Note: The build script automatically pins compilation to the GCC 13 toolchain to bypass missing C++ cmath/cstdlib headers under GCC 14 on Ubuntu 24.04).*

### Step 2: Run the Reproducer
```bash
./vmm_reproducer
```

---

## Expected Output

### Bug Triggered (Unpatched ROCm)
On an unpatched ROCm runtime, the program successfully maps the first two segments but fails on the third mapping step:

```log
Device recommended VMM granularity: 4096 bytes
Reserved virtual memory pool at 0x70c8b2000000
[0] Mapping & setting access for 2379776 bytes at 0x70c8b2000000
[1] Mapping & setting access for 7864320 bytes at 0x70c8b2245000
[2] Mapping & setting access for 6533120 bytes at 0x70c8b29c5000
Error: hipErrorInvalidValue: invalid argument at line 62
```

### Bug Fixed (Patched ROCm)
Once the validation checks are corrected in `hipamd/src/hip_vm.cpp` to validate individual sub-buffers correctly, the output will succeed:

```log
Device recommended VMM granularity: 4096 bytes
Reserved virtual memory pool at 0x70c8b2000000
[0] Mapping & setting access for 2379776 bytes at 0x70c8b2000000
[1] Mapping & setting access for 7864320 bytes at 0x70c8b2245000
[2] Mapping & setting access for 6533120 bytes at 0x70c8b29c5000
Success! VMM check passed.
```
