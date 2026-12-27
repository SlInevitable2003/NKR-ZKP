#pragma once

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#include "fields/bucket.hip"
#include "msm/msm_kernel.hip"
#include "utils.hip"

// HIP port of the CUDA bucketed Pippenger MSM. Bucket scheduling uses
// atomic task claims with shared-memory broadcasts because the DCU path
// must not rely on warp shuffle; the host-side interface mirrors the CUDA
// context.
template <typename FieldT, typename AffT, typename ProjT, typename XYZZT,
          typename HostFT, typename HostPT, size_t elastic = 2>
class MSMContext {
    static constexpr bool isolate_top_window = !std::is_same_v<FieldT, alt_bn128::fr_t>;

    AffT *bases = nullptr;
    XYZZT *bucket_sums_per_lane = nullptr;
    XYZZT *bucket_sums = nullptr;
    ProjT *window_sums = nullptr;
    uint32_t *g_task_id = nullptr;
    XYZZT *top_bucket_sum_WWR = nullptr;
    XYZZT *top_buckets_sum = nullptr;
    uint32_t *top_g_task_id = nullptr;
    TypedGpuArena arena;
    int compute_units = 1;

public:
    size_t scale;
    size_t window_bits;
    bool signed_windows;
    size_t windows_count, buckets_count;
    size_t lo_windows_count;
    size_t last_window_buckets_count;
    size_t top_virtual_buckets = 0;
    size_t top_sub_buckets = 1;

    MSMContext(size_t scale, size_t window_bits, bool signed_windows = true)
        : scale(scale), window_bits(window_bits), signed_windows(signed_windows),
          windows_count(ceil_div(FieldT::nbits + signed_windows, window_bits)),
          buckets_count((1 << (window_bits - signed_windows)) + signed_windows),
          lo_windows_count(ceil_div(windows_count, elastic))
    {
        static_assert(sizeof(ProjT) == sizeof(HostPT),
                      "device and host projective layouts must match");
        size_t effective_bits = FieldT::nbits + signed_windows;
        size_t last_window_bits = effective_bits - (windows_count - 1) * window_bits;
        last_window_buckets_count = (1 << (last_window_bits - signed_windows)) + signed_windows;

        if constexpr (isolate_top_window) {
            size_t full_window_buckets = buckets_count - 1;
            size_t top_buckets = last_window_buckets_count - 1;
            top_sub_buckets = (top_buckets && full_window_buckets % top_buckets == 0)
                            ? full_window_buckets / top_buckets : 1;
            top_virtual_buckets = top_buckets * top_sub_buckets;
        }

        arena.register_alloc(bases, elastic * scale);
        arena.register_alloc(bucket_sums_per_lane,
                             lo_windows_count * buckets_count * 32);
        arena.register_alloc(bucket_sums,
                             lo_windows_count * buckets_count);
        arena.register_alloc(window_sums, lo_windows_count);
        arena.register_alloc(g_task_id, lo_windows_count);
        if constexpr (isolate_top_window) {
            arena.register_alloc(top_bucket_sum_WWR, (top_virtual_buckets + 1) * 32);
            arena.register_alloc(top_buckets_sum, top_virtual_buckets + 1);
            arena.register_alloc(top_g_task_id, 1);
        }
        arena.commit("DCU MSMContext");

        int device = 0;
        hipDeviceProp_t properties{};
        HIP_CHECK(hipGetDevice(&device));
        HIP_CHECK(hipGetDeviceProperties(&properties, device));
        compute_units = std::max(1, properties.multiProcessorCount);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipGetLastError());
    }

    void load_bases(const HostPT *host_bases)
    {
        std::vector<AffT> buffer(scale);
        std::memset(buffer.data(), 0, buffer.size() * sizeof(AffT));
        #pragma omp parallel for
        for (size_t i = 0; i < scale; ++i) {
            if (!host_bases[i].is_zero())
                std::memcpy(&buffer[i], &host_bases[i], sizeof(AffT));
        }
        HIP_CHECK(hipMemcpy(bases, buffer.data(),
                            scale * sizeof(AffT), hipMemcpyHostToDevice));

        const size_t doubling_offset = lo_windows_count * window_bits;
        for (size_t copy = 1; copy < elastic; ++copy) {
            AffT *current = bases + copy * scale;
            const AffT *previous = bases + (copy - 1) * scale;
            HIP_CHECK(hipMemcpy(current, previous, scale * sizeof(AffT),
                                hipMemcpyDeviceToDevice));
            dcu_lift_bases<<<ceil_div(scale, size_t{256}), 256>>>(
                current, scale, doubling_offset);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipGetLastError());
        }
    }

    void msm(BucketContext<FieldT, HostFT>& bkt_ctx, HostPT *result = 0)
    {
        hipStream_t stream;
        HIP_CHECK(hipStreamCreate(&stream));
        const size_t valid_buckets_count = buckets_count - 1;

        HIP_CHECK(hipMemsetAsync(g_task_id, 0,
                                 lo_windows_count * sizeof(uint32_t), stream));

        const int accumulation_blocks =
            compute_units * DCU_MSM_BLOCKS_PER_CU;
        dim3 accumulation_grid(accumulation_blocks, lo_windows_count);
        dcu_intra_bucket_accumulation<AffT, XYZZT>
            <<<accumulation_grid, DCU_MSM_BLOCK_SIZE, 0, stream>>>(
                bkt_ctx.buckets_off,
                bkt_ctx.indices_as_vals,
                bases, bucket_sums_per_lane,
                static_cast<uint32_t>(buckets_count),
                static_cast<uint32_t>(windows_count - isolate_top_window),
                static_cast<uint32_t>(scale),
                static_cast<uint32_t>(isolate_top_window ? buckets_count : last_window_buckets_count),
                static_cast<uint32_t>(lo_windows_count),
                g_task_id);
        HIP_CHECK(hipGetLastError());

        const size_t lane_reduce_jobs =
            lo_windows_count * valid_buckets_count;
        dcu_msm_lane_reduce<<<ceil_div(lane_reduce_jobs, size_t{256}),
                              256, 0, stream>>>(
            bucket_sums_per_lane, bucket_sums,
            static_cast<uint32_t>(buckets_count),
            static_cast<uint32_t>(lo_windows_count));
        HIP_CHECK(hipGetLastError());

        constexpr size_t reduction_block = 256 / XYZZT::degree;
        dcu_msm_bucket_reduce<ProjT, XYZZT, reduction_block>
            <<<lo_windows_count, reduction_block, 0, stream>>>(
                bucket_sums, window_sums,
                static_cast<uint32_t>(buckets_count),
                static_cast<uint32_t>(buckets_count), 1, false);

        if constexpr (isolate_top_window) {
            size_t top_window = windows_count - 1;
            size_t top_group = top_window % lo_windows_count;
            size_t top_copy = top_window / lo_windows_count;

            HIP_CHECK(hipMemsetAsync(top_g_task_id, 0, sizeof(uint32_t), stream));
            dim3 top_grid(accumulation_blocks, 1);
            dcu_top_intra_bucket_accumulation<AffT, XYZZT>
                <<<top_grid, DCU_MSM_BLOCK_SIZE, 0, stream>>>(
                    bkt_ctx.buckets_off + top_window * buckets_count,
                    bkt_ctx.indices_as_vals + top_window * scale,
                    bases + top_copy * scale,
                    top_bucket_sum_WWR,
                    static_cast<uint32_t>(top_virtual_buckets),
                    static_cast<uint32_t>(top_sub_buckets),
                    top_g_task_id);
            HIP_CHECK(hipGetLastError());

            dcu_msm_lane_reduce<<<ceil_div(top_virtual_buckets, size_t{256}),
                                  256, 0, stream>>>(
                top_bucket_sum_WWR, top_buckets_sum,
                static_cast<uint32_t>(top_virtual_buckets + 1), 1);
            HIP_CHECK(hipGetLastError());

            dcu_msm_bucket_reduce<ProjT, XYZZT, reduction_block>
                <<<1, reduction_block, 0, stream>>>(
                    top_buckets_sum, window_sums + top_group,
                    static_cast<uint32_t>(last_window_buckets_count),
                    static_cast<uint32_t>(top_virtual_buckets + 1),
                    static_cast<uint32_t>(top_sub_buckets), true);
            HIP_CHECK(hipGetLastError());
        }

        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamDestroy(stream));

        if (result) {
            std::vector<HostPT> sums(lo_windows_count);
            HIP_CHECK(hipMemcpy(sums.data(), window_sums,
                                lo_windows_count * sizeof(ProjT),
                                hipMemcpyDeviceToHost));
            HostPT total = HostPT::zero();
            for (size_t window = lo_windows_count; window-- > 0;) {
                for (size_t bit = 0; bit < window_bits; ++bit)
                    total = total.dbl();
                total = total + sums[window];
            }
            *result = total;
        }
    }

    const ProjT* windows_sum_ptr() const { return window_sums; }

private:
    static __global__ void dcu_lift_bases(
        AffT *points, size_t count, size_t doubling_offset)
    {
        const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count) return;
        ProjT point = points[i];
        for (size_t bit = 0; bit < doubling_offset; ++bit) point.dbl();
        points[i] = point;
    }
};
