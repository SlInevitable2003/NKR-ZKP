#pragma once
#include "fields/bucket.cuh"
#include "msm/msm_kernel.cuh"
#include "utils/arena.cuh"
#include "utils/arith.cuh"
#include "utils/cuda_check.cuh"
#include "utils/gpu_config.cuh"
#include "utils/kernel.cuh"

#include <vector>

template <typename FieldT, typename AffT, typename ProjT, typename XYZZT,
        typename HostFT, typename HostPT, size_t elastic = 2>
class MSMContext {
    ProjT infty;

    AffT *bases;

    XYZZT *buckets_sum_WWR;
    XYZZT *buckets_sum;
    ProjT *windows_sum;

    uint32_t *g_task_id;
    XYZZT *top_bucket_sum_WWR;
    XYZZT *top_buckets_sum;
    XYZZT *top_collapsed_buckets;
    uint32_t *top_bucket_off;
    ProjT *top_windows_sum;
    uint32_t *top_g_task_id;

    TypedGpuArena arena;
    GPUConfig gpu;

public:
    size_t scale;
    size_t window_bits;
    bool signed_windows;
    size_t windows_count, buckets_count;
    
    size_t lo_windows_count;
    size_t last_window_buckets_count;
    size_t top_virtual_buckets;
    size_t top_sub_buckets;

    MSMContext(size_t scale, size_t window_bits, bool signed_windows = true)
        : scale(scale), window_bits(window_bits), signed_windows(signed_windows),
        windows_count(ceil_div(FieldT::nbits + signed_windows, window_bits)), buckets_count((1 << (window_bits - signed_windows)) + signed_windows),
        lo_windows_count(ceil_div(windows_count, elastic))
    {
        size_t effective_bits = FieldT::nbits + signed_windows;
        size_t last_window_bits = effective_bits - (windows_count - 1) * window_bits;
        last_window_buckets_count = (1 << (last_window_bits - signed_windows)) + signed_windows;

        size_t full_window_buckets = buckets_count - 1;
        size_t top_buckets = last_window_buckets_count - 1;
        top_sub_buckets = (top_buckets && full_window_buckets % top_buckets == 0)
                        ? full_window_buckets / top_buckets : 1;
        top_virtual_buckets = top_buckets * top_sub_buckets;

        arena.register_alloc(bases, elastic * scale);
        arena.register_alloc(buckets_sum_WWR, lo_windows_count * buckets_count * 32);
        arena.register_alloc(buckets_sum, lo_windows_count * buckets_count);
        arena.register_alloc(windows_sum, lo_windows_count);
        arena.register_alloc(g_task_id, lo_windows_count); // 可以共用1个g_task_id，但就这么写吧
        arena.register_alloc(top_bucket_off, top_virtual_buckets + 1);
        arena.register_alloc(top_bucket_sum_WWR, (top_virtual_buckets + 1) * 32);
        arena.register_alloc(top_buckets_sum, top_virtual_buckets + 1);
        arena.register_alloc(top_collapsed_buckets, last_window_buckets_count);
        arena.register_alloc(top_windows_sum, 1);
        arena.register_alloc(top_g_task_id, 1);
        arena.commit("MSMContext");

        cudaDeviceSynchronize();
        CUDA_CHECK(cudaGetLastError());
    }

    void load_bases(const HostPT *host_bases)
    {
        std::vector<AffT> buffer(scale);
        memset(buffer.data(), 0, buffer.size() * sizeof(AffT));
        #pragma omp parallel for
        for (size_t i = 0; i < scale; i++) if (!host_bases[i].is_zero()) memcpy(&buffer[i], &host_bases[i], sizeof(AffT));
        cudaMemcpy(bases, buffer.data(), scale * sizeof(AffT), cudaMemcpyHostToDevice);
        
        for (size_t i = 1; i < elastic; i++) {
            cudaMemcpy(bases + i * scale, bases + (i - 1) * scale, scale * sizeof(AffT), cudaMemcpyDeviceToDevice);

            size_t scale = this->scale;
            size_t dbl_off = lo_windows_count * window_bits;
            kernel<<<ceil_div(scale, GA_BLK_SIZ), GA_BLK_SIZ>>>([=] __device__ (AffT *points) {
                namespace cg = cooperative_groups;
                cg::grid_group g = cg::this_grid();
                int idx = g.thread_rank();
                if (idx >= scale) return;

                ProjT p = points[idx];
                for (int i = 0; i < dbl_off; i++) p.dbl();
                points[idx] = p;
            }, bases + i * scale);

            cudaDeviceSynchronize();
            CUDA_CHECK(cudaGetLastError());
        }

    }

public:
    void msm(BucketContext<FieldT, HostFT>& bkt_ctx, HostPT *result = 0)
    {
        cudaStream_t stream;
        cudaStreamCreate(&stream);

        size_t valid_buckets_count = buckets_count - 1;

        cudaMemset(g_task_id, 0, lo_windows_count * sizeof(uint32_t));
        dim3 intra_grid(gpu.sm_count * IBA_BLK_PER_SM, lo_windows_count);
        (intra_bucket_accumulation<AffT, XYZZT>)<<<intra_grid, GA_BLK_SIZ, 0, stream>>>(
            bkt_ctx.buckets_off, bkt_ctx.indices_as_vals, bases, buckets_sum_WWR,
            buckets_count, windows_count - 1, scale,
            lo_windows_count,
            g_task_id
        );

        warp_reduce<<<ceil_div(lo_windows_count * valid_buckets_count, GA_BLK_SIZ), GA_BLK_SIZ, 0, stream>>>
            (buckets_sum_WWR, buckets_sum, buckets_count, windows_count - 1,
             lo_windows_count, last_window_buckets_count);

        const size_t blk_siz = GA_BLK_SIZ / XYZZT::degree;
        (bucket_reduce<ProjT, XYZZT, blk_siz>)<<<lo_windows_count, blk_siz, 0, stream>>>
            (buckets_sum, windows_sum, buckets_count, last_window_buckets_count);

        size_t top_window = windows_count - 1;
        size_t top_group = top_window % lo_windows_count;
        size_t top_copy = top_window / lo_windows_count;
        size_t top_buckets = last_window_buckets_count - 1;

        if (top_sub_buckets > 1) {
            build_top_sub_buckets<<<ceil_div(top_virtual_buckets + 1, GA_BLK_SIZ), GA_BLK_SIZ, 0, stream>>>(
                bkt_ctx.buckets_off + top_window * buckets_count,
                top_bucket_off, uint32_t(top_buckets), uint32_t(top_sub_buckets)
            );
        }
        uint32_t *top_off = (top_sub_buckets > 1)
                          ? top_bucket_off
                          : bkt_ctx.buckets_off + top_window * buckets_count;

        cudaMemsetAsync(top_g_task_id, 0, sizeof(uint32_t), stream);
        dim3 top_grid(gpu.sm_count * IBA_BLK_PER_SM, 1);
        (intra_bucket_accumulation<AffT, XYZZT>)<<<top_grid, GA_BLK_SIZ, 0, stream>>>(
            top_off,
            bkt_ctx.indices_as_vals + top_window * scale,
            bases + top_copy * scale,
            top_bucket_sum_WWR,
            uint32_t(top_virtual_buckets + 1),
            1, scale, 1,
            top_g_task_id
        );
        warp_reduce<<<ceil_div(top_virtual_buckets, GA_BLK_SIZ), GA_BLK_SIZ, 0, stream>>>(
            top_bucket_sum_WWR, top_buckets_sum, uint32_t(top_virtual_buckets + 1),
            1, 1, 1);

        if (top_sub_buckets > 1) {
            collapse_top_buckets<XYZZT, TOP_COLLAPSE_BLK><<<top_buckets, TOP_COLLAPSE_BLK, 0, stream>>>(
                top_buckets_sum, top_collapsed_buckets, uint32_t(top_buckets), uint32_t(top_sub_buckets)
            );
            (bucket_reduce<ProjT, XYZZT, blk_siz>)<<<1, blk_siz, 0, stream>>>(
                top_collapsed_buckets, top_windows_sum, last_window_buckets_count,
                last_window_buckets_count);
        } else {
            (bucket_reduce<ProjT, XYZZT, blk_siz>)<<<1, blk_siz, 0, stream>>>(
                top_buckets_sum, top_windows_sum, last_window_buckets_count,
                last_window_buckets_count);
        }
        add_top_window<ProjT><<<1, 1, 0, stream>>>(windows_sum, top_windows_sum, top_group);

        cudaStreamSynchronize(stream);
        CUDA_CHECK(cudaGetLastError());
        cudaStreamDestroy(stream);

        if (result) {
            std::vector<HostPT> buffer(lo_windows_count);
            cudaMemcpy(buffer.data(), windows_sum, lo_windows_count * sizeof(ProjT), cudaMemcpyDeviceToHost);
            HostPT res = HostPT::zero();
            for (int k = lo_windows_count - 1; k >= 0; k--) {
                for (int l = 0; l < window_bits; l++) res = res.dbl();
                res = res + buffer[k];
            }
            *result = res;
        }
    }

    const ProjT* windows_sum_ptr() const { return windows_sum; }
};
