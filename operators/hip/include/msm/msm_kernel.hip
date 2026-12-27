#pragma once

#include "msm/msm_common.hip"

#define DCU_MSM_BLOCK_SIZE 256
#define DCU_MSM_BLOCKS_PER_CU 3

// Buckets are claimed dynamically, one atomic per warp. The claimed bucket
// ids are published through shared memory and read back after a block barrier,
// so no warp-shuffle or warp-synchronous primitive is required.
template <typename AffT, typename XYZZT>
__global__ __launch_bounds__(DCU_MSM_BLOCK_SIZE, DCU_MSM_BLOCKS_PER_CU)
void dcu_intra_bucket_accumulation(
    const uint32_t *bucket_offsets, const uint32_t *indices,
    const AffT *points, XYZZT *bucket_sums_per_lane,
    uint32_t buckets_count, uint32_t windows_count, uint32_t scale,
    uint32_t last_window_buckets_count, uint32_t low_windows_count,
    uint32_t *g_task_id)
{
    const uint32_t low_window = blockIdx.y;
    constexpr uint32_t warp_size = 32;
    constexpr uint32_t warps_per_block = DCU_MSM_BLOCK_SIZE / warp_size;
    const uint32_t lane = threadIdx.x % warp_size;
    const uint32_t warp_in_block = threadIdx.x / warp_size;
    const uint32_t valid_buckets_count = buckets_count - 1;
    __shared__ uint32_t bucket_claim[warps_per_block];

    for (;;) {
        if (lane == 0)
            bucket_claim[warp_in_block] =
                atomicAdd(&g_task_id[low_window], 1u);
        __syncthreads();

        const uint32_t bucket = bucket_claim[warp_in_block];
        if (bucket < valid_buckets_count) {
            XYZZT sum;
            sum.inf();
            const AffT *window_points = points;
            const uint32_t current_windows_count =
                windows_count - (bucket >= last_window_buckets_count - 1);
            for (uint32_t window = low_window; window < current_windows_count;
                 window += low_windows_count, window_points += scale) {
                const uint32_t start =
                    bucket_offsets[window * buckets_count + bucket];
                const uint32_t end =
                    bucket_offsets[window * buckets_count + bucket + 1];
                for (uint32_t position = start + lane; position < end;
                     position += warp_size) {
                    uint32_t index = indices[window * scale + position];
                    const bool negative = (index & 0x80000000u) != 0;
                    index &= 0x7fffffffu;
                    AffT point = window_points[index];
                    point.cneg(negative);
                    sum.pacc(point);
                }
            }
            bucket_sums_per_lane[
                low_window * buckets_count * warp_size +
                bucket * warp_size + lane] = sum;
        }

        bool any_valid = false;
        #pragma unroll
        for (uint32_t w = 0; w < warps_per_block; ++w)
            any_valid |= (bucket_claim[w] < valid_buckets_count);
        __syncthreads();
        if (!any_valid) break;
    }
}

template <typename XYZZT>
__global__ void dcu_msm_lane_reduce(
    const XYZZT *bucket_sums_per_lane, XYZZT *bucket_sums,
    uint32_t buckets_count, uint32_t low_windows_count)
{
    constexpr uint32_t warp_size = 32;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t valid_buckets_count = buckets_count - 1;
    const uint32_t valid_threads = low_windows_count * valid_buckets_count;
    if (tid >= valid_threads) return;

    const uint32_t bucket = tid % valid_buckets_count;
    const uint32_t window = tid / valid_buckets_count;
    XYZZT sum;
    sum.inf();
    const XYZZT *partials =
        bucket_sums_per_lane + window * buckets_count * warp_size +
        bucket * warp_size;
    for (uint32_t lane = 0; lane < warp_size; ++lane) sum.add(partials[lane]);
    bucket_sums[window * buckets_count + bucket] = sum;
}

template <typename ProjT, typename XYZZT, size_t BlockSize>
__global__ __launch_bounds__(BlockSize) void dcu_msm_bucket_reduce(
    XYZZT *bucket_sums, ProjT *window_sums, uint32_t buckets_count,
    uint32_t input_window_stride, uint32_t sub_buckets, bool accumulate)
{
    const uint32_t valid_buckets_count = buckets_count - 1;
    const uint32_t window = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t window_base = window * input_window_stride;
    uint32_t buckets_per_thread = buckets_count / BlockSize;
    buckets_per_thread += buckets_per_thread == 0;

    const uint32_t start = lane * buckets_per_thread;
    uint32_t end = (lane + 1) * buckets_per_thread;
    end = end < valid_buckets_count ? end : valid_buckets_count;

    XYZZT sum;
    XYZZT scan;
    sum.inf();
    scan.inf();
    __shared__ XYZZT shared[BlockSize];

    if (valid_buckets_count == 1) {
        // All sub-buckets have weight one. Keep the whole block active for to_jacobian().
        for (uint32_t i = lane; i < sub_buckets; i += BlockSize)
            scan.add(bucket_sums[window_base + i]);
    } else {
        for (int bucket = static_cast<int>(end) - 1;
             bucket >= static_cast<int>(start); --bucket) {
            if (sub_buckets == 1) {
                sum.add(bucket_sums[window_base + bucket]);
            } else {
                XYZZT bucket_sum;
                bucket_sum.inf();
                const uint32_t base = window_base + bucket * sub_buckets;
                for (uint32_t k = 0; k < sub_buckets; k++)
                    bucket_sum.add(bucket_sums[base + k]);
                sum.add(bucket_sum);
            }
            scan.add(sum);
        }
    }

    shared[lane] = scan;
    __syncthreads();

    for (uint32_t offset = 1; offset < BlockSize; offset <<= 1) {
        scan = shared[lane ^ offset];
        __syncthreads();
        shared[lane].add(scan);
        __syncthreads();
    }

    scan = shared[lane];
    scan.to_jacobian();
    __syncthreads();
    if (lane == 0) {
        ProjT value = *reinterpret_cast<ProjT *>(&scan);
        if (accumulate) window_sums[window].add(value);
        else window_sums[window] = value;
    }
    if (valid_buckets_count == 1) return;
    __syncthreads();

    shared[BlockSize - 1 - lane] = sum;
    __syncthreads();
    for (uint32_t offset = 1; offset < BlockSize; offset <<= 1) {
        if (lane >= offset)
            scan = shared[lane - offset];
        else
            scan.inf();
        __syncthreads();
        shared[lane].add(scan);
        __syncthreads();
    }

    if (lane == 0) shared[BlockSize - 1].inf();
    __syncthreads();
    for (uint32_t offset = 1; offset < BlockSize; offset <<= 1) {
        scan = shared[lane ^ offset];
        __syncthreads();
        shared[lane].add(scan);
        __syncthreads();
    }

    sum = shared[lane];
    sum.to_jacobian();
    __syncthreads();
    if (lane == 0) {
        ProjT correction = *reinterpret_cast<ProjT *>(&sum);
        for (uint32_t i = 1; i < buckets_per_thread; i <<= 1)
            correction.dbl();
        window_sums[window].add(correction);
    }
}

template <typename AffT, typename XYZZT>
__global__ __launch_bounds__(DCU_MSM_BLOCK_SIZE, DCU_MSM_BLOCKS_PER_CU)
void dcu_top_intra_bucket_accumulation(
    const uint32_t *bucket_offsets, const uint32_t *indices,
    const AffT *points, XYZZT *bucket_sums_per_lane,
    uint32_t virtual_buckets, uint32_t sub_buckets,
    uint32_t *g_task_id)
{
    constexpr uint32_t warp_size = 32;
    constexpr uint32_t warps_per_block = DCU_MSM_BLOCK_SIZE / warp_size;
    const uint32_t lane = threadIdx.x % warp_size;
    const uint32_t warp_in_block = threadIdx.x / warp_size;
    __shared__ uint32_t bucket_claim[warps_per_block];

    for (;;) {
        if (lane == 0)
            bucket_claim[warp_in_block] = atomicAdd(g_task_id, 1u);
        __syncthreads();

        const uint32_t bucket = bucket_claim[warp_in_block];
        if (bucket < virtual_buckets) {
            const uint32_t logical = bucket / sub_buckets;
            const uint32_t part = bucket - logical * sub_buckets;
            const uint32_t logical_start = bucket_offsets[logical];
            const uint32_t len = bucket_offsets[logical + 1] - logical_start;
            const uint32_t start =
                logical_start + uint32_t((uint64_t(part) * len) / sub_buckets);
            const uint32_t end =
                logical_start + uint32_t((uint64_t(part + 1) * len) / sub_buckets);
            XYZZT sum;
            sum.inf();
            for (uint32_t position = start + lane; position < end;
                 position += warp_size) {
                uint32_t index = indices[position];
                const bool negative = (index & 0x80000000u) != 0;
                index &= 0x7fffffffu;
                AffT point = points[index];
                point.cneg(negative);
                sum.pacc(point);
            }
            bucket_sums_per_lane[bucket * warp_size + lane] = sum;
        }

        bool any_valid = false;
        #pragma unroll
        for (uint32_t w = 0; w < warps_per_block; ++w)
            any_valid |= (bucket_claim[w] < virtual_buckets);
        __syncthreads();
        if (!any_valid) break;
    }
}

template <typename FieldT, typename AffT, typename ProjT>
__global__ void dcu_fixed_base_msm(
    const AffT *base, const FieldT *scalars, ProjT *out, size_t count)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    FieldT scalar = scalars[i];
    scalar.from();
    ProjT result;
    result.inf();
    for (int bit = static_cast<int>(FieldT::nbits) - 1; bit >= 0; --bit) {
        result.dbl();
        if (get_bit(scalar, static_cast<size_t>(bit))) result.add(base[0]);
    }
    out[i] = result;
}
