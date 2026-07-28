#include <hip/hip_runtime.h>
#include <stdio.h>
#include <vector>
#include <cstdlib>

#define HIP_CHECK(fn) { \
    hipError_t err = fn; \
    if (err != hipSuccess) { \
        fprintf(stderr, "Error: %s: %s at line %d\n", hipGetErrorName(err), hipGetErrorString(err), __LINE__); \
        exit(1); \
    } \
}

int main() {
    size_t granularity = 0;
    hipMemAllocationProp alloc_prop = {};
    alloc_prop.type = hipMemAllocationTypePinned;
    alloc_prop.location.type = hipMemLocationTypeDevice;
    alloc_prop.location.id = 0;

    HIP_CHECK(hipMemGetAllocationGranularity(&granularity, &alloc_prop, hipMemAllocationGranularityRecommended));
    printf("Device recommended VMM granularity: %zu bytes\n", granularity);

    // Reserve 32 GB of Virtual Address Space (same as llama.cpp)
    constexpr size_t maxSize = 1ull << 35;
    hipDeviceptr_t pool_addr = 0;
    HIP_CHECK(hipMemAddressReserve(&pool_addr, maxSize, 0, 0, 0));
    printf("Reserved virtual memory pool at %p\n", pool_addr);

    hipMemAllocationProp prop = {};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = 0;

    // Simulate allocating 3 consecutive sub-buffers of different sizes (GB scale)
    std::vector<size_t> regions = {2ull * 1024 * 1024 * 1024, 4ull * 1024 * 1024 * 1024, 2ull * 1024 * 1024 * 1024};

    // Round regions to granularity alignment
    for (size_t &size : regions) {
        if (size % granularity != 0) {
            size = granularity * ((size / granularity) + 1);
        }
    }

    size_t pool_size = 0;
    for (size_t i = 0; i < regions.size(); ++i) {
        hipDeviceptr_t start_ptr = static_cast<char*>(pool_addr) + pool_size;
        printf("[%zu] Mapping & setting access for %zu bytes at %p\n", i, regions[i], start_ptr);

        hipMemGenericAllocationHandle_t handle;
        HIP_CHECK(hipMemCreate(&handle, regions[i], &prop, 0));
        HIP_CHECK(hipMemMap(start_ptr, regions[i], 0, handle, 0));
        HIP_CHECK(hipMemRelease(handle));

        // Define access permissions
        hipMemAccessDesc access = {};
        access.location.type = hipMemLocationTypeDevice;
        access.location.id = 0;
        access.flags = hipMemAccessFlagsProtReadWrite;

        // CRITICAL BUG TRIGGER: Calling hipMemSetAccess on a sub-buffer within the reserved VA range
        HIP_CHECK(hipMemSetAccess(start_ptr, regions[i], &access, 1));

        // Test GPU access by copying data to the VMM address
        std::vector<char> host_data(1024, 0x55);
        HIP_CHECK(hipMemcpyHtoD(start_ptr, host_data.data(), host_data.size()));
        printf("Successfully copied 1024 bytes to VMM address %p\n", start_ptr);

        pool_size += regions[i];
    }

    // Clean up
    pool_size = 0;
    for (size_t size : regions) {
        HIP_CHECK(hipMemUnmap(static_cast<char*>(pool_addr) + pool_size, size));
        pool_size += size;
    }
    HIP_CHECK(hipMemAddressFree(pool_addr, maxSize));

    printf("Success! VMM check passed.\n");
    return 0;
}
