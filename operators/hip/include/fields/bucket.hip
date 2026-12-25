#pragma once

#include <cassert>
#include <cstdint>
#include <vector>

#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/sort.h>

#include "msm/msm_common.hip"
#include "utils.hip"

template <typename FieldT, typename HostFT, typename key_t = uint16_t>
class BucketContext {
    TypedGpuArena arena;

    static __global__ void canonicalize(FieldT *values, size_t count)
    {
        const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) values[i].from();
    }

    static __global__ void extract_windows(
        const FieldT *values, key_t *keys, uint32_t *indices, size_t scale,
        size_t window_bits, size_t windows_count, bool signed_windows)
    {
        const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= scale) return;
        const uint32_t wb = static_cast<uint32_t>(window_bits);
        for (size_t window = 0; window < windows_count; ++window) {
            const uint32_t offset =
                static_cast<uint32_t>(window * window_bits);
            uint32_t magnitude = 0;
            uint32_t index = static_cast<uint32_t>(i);
            if (signed_windows) {
                const uint32_t overlap =
                    window == 0
                        ? get_window_by_ptr(values + i, 0, wb) << 1
                        : get_window_by_ptr(values + i, offset - 1, wb + 1);
                const uint32_t sign = overlap >> wb;
                const int32_t digit =
                    static_cast<int32_t>((overlap + 1) >> 1) -
                    static_cast<int32_t>(sign << wb);
                magnitude = digit < 0 ? static_cast<uint32_t>(-digit)
                                      : static_cast<uint32_t>(digit);
                if (digit < 0) index |= 1u << 31;
            } else {
                magnitude = get_window_by_ptr(values + i, offset, wb);
            }
            keys[window * scale + i] = static_cast<key_t>(magnitude);
            indices[window * scale + i] = index;
        }
    }

    static __global__ void scatter_offsets(
        const key_t *keys, uint32_t *offsets, size_t scale,
        size_t windows_count, size_t buckets_count, size_t log_scale)
    {
        const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= windows_count * buckets_count) return;

        const size_t window = tid / buckets_count;
        const key_t *window_keys = keys + window * scale;
        const key_t bucket = static_cast<key_t>(tid % buckets_count);
        uint32_t left = 0;
        uint32_t right = static_cast<uint32_t>(scale);
        if (window_keys[0] > bucket) {
            right = 0;
        } else {
            for (size_t bit = log_scale; bit > 0; --bit) {
                const uint32_t middle = left + ((right - left) >> 1);
                const bool above = window_keys[middle] > bucket;
                left = above ? left : middle;
                right = above ? middle : right;
            }
        }
        offsets[tid] = right;
    }

public:
    FieldT *scalars = nullptr;
    key_t *window_scalars_as_keys = nullptr;
    uint32_t *indices_as_vals = nullptr;
    uint32_t *buckets_size = nullptr;
    uint32_t *buckets_off = nullptr;

    size_t scale;
    size_t window_bits;
    bool signed_windows;
    size_t windows_count, buckets_count;

    BucketContext(size_t scale_, size_t window_bits_,
                  bool signed_windows_ = true)
        : scale(scale_), window_bits(window_bits_),
          signed_windows(signed_windows_),
          windows_count(ceil_div(FieldT::nbits + signed_windows_, window_bits_)),
          buckets_count((size_t{1} << (window_bits_ - signed_windows_)) +
                        signed_windows_)
    {
        arena.register_alloc(scalars, scale);
        arena.register_alloc(window_scalars_as_keys, windows_count * scale);
        arena.register_alloc(indices_as_vals, windows_count * scale);
        arena.register_alloc(buckets_size, windows_count * buckets_count);
        arena.register_alloc(buckets_off, windows_count * buckets_count);
        arena.commit("DCU BucketContext");
    }

    void load_scalars(const HostFT *host_scalars)
    {
        HIP_CHECK(hipMemcpy(scalars, host_scalars, scale * sizeof(FieldT),
                            hipMemcpyHostToDevice));
    }

    void load_scalars(const FieldT *device_scalars)
    {
        HIP_CHECK(hipMemcpy(scalars, device_scalars, scale * sizeof(FieldT),
                            hipMemcpyDeviceToDevice));
    }

    void process(bool from = true, bool extraction = true,
                 bool sort = true, bool scatter = true)
    {
        constexpr size_t block = 256;
        if (from) {
            canonicalize<<<ceil_div(scale, block), block>>>(scalars, scale);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());
        }

        std::vector<hipStream_t> streams(windows_count);
        for (auto &stream : streams) HIP_CHECK(hipStreamCreate(&stream));
        std::vector<decltype(thrust::hip::par.on(streams[0]))> policies;
        policies.reserve(windows_count);
        for (auto stream : streams)
            policies.push_back(thrust::hip::par.on(stream));

        if (extraction) {
            extract_windows<<<ceil_div(scale, block), block, 0, streams[0]>>>(
                scalars, window_scalars_as_keys, indices_as_vals, scale,
                window_bits, windows_count, signed_windows);
        }
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipGetLastError());

        if (sort) {
            #pragma omp parallel for num_threads(4)
            for (size_t window = 0; window < windows_count; ++window) {
                thrust::sort_by_key(
                    policies[window],
                    window_scalars_as_keys + window * scale,
                    window_scalars_as_keys + (window + 1) * scale,
                    indices_as_vals + window * scale);
            }
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipGetLastError());
        }

        if (scatter) {
            assert((scale & (scale - 1)) == 0 &&
                   "MSM scale must be a power of two");
            const size_t log_scale =
                static_cast<size_t>(__builtin_ctzll(scale));
            scatter_offsets<<<ceil_div(windows_count * buckets_count, block),
                              block>>>(
                window_scalars_as_keys, buckets_off, scale, windows_count,
                buckets_count, log_scale);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipGetLastError());
        }

        for (auto stream : streams) HIP_CHECK(hipStreamDestroy(stream));
    }
};
