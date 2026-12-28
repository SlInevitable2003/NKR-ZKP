#pragma once
#include "fields/bucket.cuh"
#include "msm/msm_kernel.cuh"
#include "utils/arena.cuh"
#include "utils/arith.cuh"
#include "utils/cuda_check.cuh"
#include "utils/gpu_config.cuh"
#include "utils/kernel.cuh"

#include <type_traits>
#include <vector>

template <typename FieldT, typename AffT, typename ProjT, typename XYZZT,
        typename HostFT, typename HostPT, size_t elastic = 2>
class MSMContext {
    static_assert(std::is_same_v<FieldT, alt_bn128::fr_t> &&
                  (std::is_same_v<ProjT, alt_bn128::g1_t> || std::is_same_v<ProjT, alt_bn128::g2_t>),
                  "MSMContext only supports BN254 G1 and G2");

    ProjT infty;

    AffT *bases;

    XYZZT *buckets_sum_WWR;
    XYZZT *buckets_sum;
    ProjT *windows_sum;

    uint32_t *g_task_id;

    TypedGpuArena arena;
    GPUConfig gpu;

public:
    size_t scale;
    size_t window_bits;
    bool signed_windows;
    size_t windows_count, buckets_count;
    
    size_t lo_windows_count;
    size_t last_window_buckets_count;

    MSMContext(size_t scale, size_t window_bits, bool signed_windows = true)
        : scale(scale), window_bits(window_bits), signed_windows(signed_windows),
        windows_count(ceil_div(FieldT::nbits + signed_windows, window_bits)), buckets_count((1 << (window_bits - signed_windows)) + signed_windows),
        lo_windows_count(ceil_div(windows_count, elastic))
    {
        size_t effective_bits = FieldT::nbits + signed_windows;
        size_t last_window_bits = effective_bits - (windows_count - 1) * window_bits;
        last_window_buckets_count = (1 << (last_window_bits - signed_windows)) + signed_windows;

        arena.register_alloc(bases, elastic * scale);
        arena.register_alloc(buckets_sum_WWR, lo_windows_count * buckets_count * 32);
        arena.register_alloc(buckets_sum, lo_windows_count * buckets_count);
        arena.register_alloc(windows_sum, lo_windows_count);
        arena.register_alloc(g_task_id, lo_windows_count); // 可以共用1个g_task_id，但就这么写吧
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
                // Affine conversion uses a warp shuffle, including in the tail warp.
                AffT base;
                if (idx < scale) base = points[idx];
                else base.inf();

                ProjT p = base;
                for (int i = 0; i < dbl_off; i++) p.dbl();
                base = p;
                if (idx < scale) points[idx] = base;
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
            buckets_count, windows_count, scale, last_window_buckets_count,
            lo_windows_count,
            g_task_id
        );

        warp_reduce<<<ceil_div(lo_windows_count * valid_buckets_count, GA_BLK_SIZ), GA_BLK_SIZ, 0, stream>>>
            (buckets_sum_WWR, buckets_sum, buckets_count, lo_windows_count);

        const size_t blk_siz = GA_BLK_SIZ / XYZZT::degree;
        (bucket_reduce<ProjT, XYZZT, blk_siz>)<<<lo_windows_count, blk_siz, 0, stream>>>
            (buckets_sum, windows_sum, buckets_count);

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
};
