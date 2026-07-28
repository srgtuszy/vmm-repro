#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define HIP_CHECK(fn) { hipError_t err = fn; if(err != hipSuccess){fprintf(stderr, "Error: %s: %s at line %d\n", hipGetErrorName(err), hipGetErrorString(err), __LINE__); exit(1);} }

void run_test(const char* label, void* ptr, size_t size, bool expect_success) {
    hipMemAccessDesc access = {};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = 0;
    access.flags = hipMemAccessFlagsProtReadWrite;

    hipError_t err = hipMemSetAccess(ptr, size, &access, 1);
    if (expect_success) {
        if (err == hipSuccess) {
            printf("[PASS] %s: hipMemSetAccess succeeded as expected for size %zu\n", label, size);
        } else {
            fprintf(stderr, "[FAIL] %s: hipMemSetAccess failed with %s for size %zu (expected success)\n", label, hipGetErrorName(err), size);
            exit(1);
        }
    } else {
        if (err != hipSuccess) {
            printf("[PASS] %s: hipMemSetAccess failed as expected with %s for size %zu\n", label, hipGetErrorName(err), size);
        } else {
            fprintf(stderr, "[FAIL] %s: hipMemSetAccess succeeded for size %zu (expected failure)\n", label, size);
            exit(1);
        }
    }
}

int main()
{
    size_t granularity;
    hipMemAllocationProp alloc_prop = {};
    alloc_prop.type = hipMemAllocationTypePinned;
    alloc_prop.location.type = hipMemLocationTypeDevice;
    alloc_prop.location.id = 0;
    HIP_CHECK(hipMemGetAllocationGranularity(&granularity, &alloc_prop, hipMemAllocationGranularityRecommended));
    printf("Granularity: %zu\n", granularity);

    // Reserve 16MB virtual address space (4 * granularity)
    const size_t segment_size = granularity;
    const size_t num_segments = 4;
    const size_t reserve_size = segment_size * num_segments;

    hipDeviceptr_t pool_addr = 0;
    HIP_CHECK(hipMemAddressReserve(&pool_addr, reserve_size, 0, 0, 0));
    printf("Reserved address: %p\n", pool_addr);

    hipMemAllocationProp prop = {};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = 0;

    // Create and map 4 physical memory segments
    hipMemGenericAllocationHandle_t handles[num_segments];
    for (size_t i = 0; i < num_segments; ++i) {
        HIP_CHECK(hipMemCreate(&handles[i], segment_size, &prop, 0));
        void* map_addr = static_cast<char*>(pool_addr) + i * segment_size;
        HIP_CHECK(hipMemMap(map_addr, segment_size, 0, handles[i], 0));
        HIP_CHECK(hipMemRelease(handles[i]));
    }

    printf("\n--- Running validation tests ---\n");

    // Case 1: Set access on a single sub-buffer
    run_test("Single sub-buffer", pool_addr, segment_size, true);

    // Case 2: Set access on a contiguous subset (segments 2 and 3, size = 2 * segment_size)
    void* subset_addr = static_cast<char*>(pool_addr) + segment_size;
    run_test("Contiguous subset of 2 segments", subset_addr, 2 * segment_size, true);

    // Case 3: Set access on the entire mapped range (all 4 segments)
    run_test("Full mapped range (4 segments)", pool_addr, reserve_size, true);

    // Case 4: Set access on an unaligned/partial sub-buffer boundary (offset is not a multiple of segment_size)
    void* unaligned_addr = static_cast<char*>(pool_addr) + segment_size / 2;
    run_test("Unaligned start address", unaligned_addr, segment_size, false);

    // Case 5: Set access extending past mapped bounds
    run_test("Size extending past mapped bounds", pool_addr, reserve_size + segment_size, false);

    printf("\n--- Cleaning up ---\n");
    for (size_t i = 0; i < num_segments; ++i) {
        void* unmap_addr = static_cast<char*>(pool_addr) + i * segment_size;
        HIP_CHECK(hipMemUnmap(unmap_addr, segment_size));
    }
    HIP_CHECK(hipMemAddressFree(pool_addr, reserve_size));

    printf("ALL TESTS PASSED SUCCESSFULLY!\n");
    return 0;
}
