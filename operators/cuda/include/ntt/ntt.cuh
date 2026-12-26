#include "fields/alt_bn128-fp2.cuh"
#include "ntt/ntt_kernel.cuh"
#include "utils/arena.cuh"
#include "utils/arith.cuh"
#include "utils/cuda_check.cuh"
#include "utils/kernel.cuh"

#include <thrust/tuple.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>

template <typename FieldT>
__global__ void power_computing(FieldT *arr, size_t len)
{
    arr[0] = FieldT::one();
    FieldT fact = arr[1];
    for (int i = 2; i < len; i++) arr[i] = arr[i - 1] * fact;
}

template<typename FieldT, typename HostFT>
class NTTContext {
    size_t scale;
    FieldT *scale_inverse;
    FieldT *omega_power_table, *coset_power_table;
    FieldT *imega_power_table, *ioset_power_table;
    FieldT *buffer; // TODO: 让调用者维护这个 buffer
    
    TypedGpuArena arena;

    void allocate()
    {
        arena.register_alloc(scale_inverse, 1);
        arena.register_alloc(omega_power_table, scale);
        arena.register_alloc(coset_power_table, scale + 1);
        arena.register_alloc(imega_power_table, scale);
        arena.register_alloc(ioset_power_table, scale);
        arena.register_alloc(buffer, scale);
        arena.commit("NTTContext");
    }

    void stockham_ntt(FieldT *poly, bool inverse, bool coset)
    {
        const FieldT *roots = inverse ? imega_power_table : omega_power_table;
        const FieldT *factors = inverse ? ioset_power_table : coset_power_table;
        const FieldT *normalizer = inverse ? scale_inverse : nullptr;
        const unsigned log_size = log2_floor(scale);
        const unsigned grid = (scale / 2) / 128;
        FieldT *src = poly;
        FieldT *dst = buffer;
        unsigned remaining = log_size;
        for (unsigned pass = 0; pass < 4; pass++) {
            const unsigned rounds = remaining / (4 - pass);
            remaining -= rounds;
            if (rounds == 5)
                stockham_stage<5><<<grid, 128>>>(
                    src, dst, roots, log_size, remaining,
                    coset ? factors : nullptr, pass == 3 ? normalizer : nullptr,
                    pass == 0 && coset && !inverse,
                    pass == 3 && coset && inverse);
            else
                stockham_stage<6><<<grid, 128>>>(
                    src, dst, roots, log_size, remaining,
                    coset ? factors : nullptr, pass == 3 ? normalizer : nullptr,
                    pass == 0 && coset && !inverse,
                    pass == 3 && coset && inverse);
            FieldT *tmp = src;
            src = dst;
            dst = tmp;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }

    void initialize_scale_inverse()
    {
        HostFT scale_in_field(static_cast<long>(scale));
        scale_in_field.invert();
        CUDA_CHECK(cudaMemcpy(scale_inverse, &scale_in_field, sizeof(FieldT),
                              cudaMemcpyHostToDevice));
    }

public:
    NTTContext(size_t scale_, HostFT omega, HostFT coset) : scale(scale_) {
        assert((scale & (scale - 1)) == 0 && "Scale must be a power of 2");
        assert(scale >= 2 && "Scale must be at least 2");

        allocate();

        static_assert(sizeof(HostFT) == sizeof(FieldT), "HostFT and FieldT must have the same size");
        initialize_scale_inverse();
        CUDA_CHECK(cudaMemcpy(omega_power_table + 1, &omega, sizeof(FieldT),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(coset_power_table + 1, &coset, sizeof(FieldT),
                              cudaMemcpyHostToDevice));
        
        omega.invert();
        coset.invert();
        CUDA_CHECK(cudaMemcpy(imega_power_table + 1, &omega, sizeof(FieldT),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ioset_power_table + 1, &coset, sizeof(FieldT),
                              cudaMemcpyHostToDevice));

        power_computing<<<1, 1>>>(omega_power_table, scale);
        power_computing<<<1, 1>>>(coset_power_table, scale + 1);
        power_computing<<<1, 1>>>(imega_power_table, scale);
        power_computing<<<1, 1>>>(ioset_power_table, scale);

        cudaDeviceSynchronize();
        CUDA_CHECK(cudaGetLastError());
    }

    NTTContext(size_t scale_,
               const HostFT *omega_powers,
               const HostFT *coset_powers,
               const HostFT *inverse_omega_powers,
               const HostFT *inverse_coset_powers)
        : scale(scale_)
    {
        assert((scale & (scale - 1)) == 0 && "Scale must be a power of 2");
        assert(scale >= 2 && "Scale must be at least 2");
        static_assert(sizeof(HostFT) == sizeof(FieldT),
                      "HostFT and FieldT must have the same size");

        allocate();
        initialize_scale_inverse();
        CUDA_CHECK(cudaMemcpy(omega_power_table, omega_powers,
                              scale * sizeof(FieldT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(coset_power_table, coset_powers,
                              (scale + 1) * sizeof(FieldT),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(imega_power_table, inverse_omega_powers,
                              scale * sizeof(FieldT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ioset_power_table, inverse_coset_powers,
                              scale * sizeof(FieldT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }

    const FieldT *omega_powers() const { return omega_power_table; }

    void ntt(FieldT *poly, bool inverse = false) 
    {
        if (scale >= (size_t(1) << 20) && scale <= (size_t(1) << 24)) {
            stockham_ntt(poly, inverse, false);
            return;
        }
        FieldT *omegas = inverse ? imega_power_table : omega_power_table;
        constexpr size_t block = 256;
        FieldT *src = poly;
        FieldT *dst = buffer;
        for (size_t L = 1; L < scale; L <<= 1) {
            stockham_round<<<ceil_div(scale / 2, block), block>>>(
                src, dst, omegas, scale, L);
            FieldT *tmp = src;
            src = dst;
            dst = tmp;
        }
        if (src != poly)
            CUDA_CHECK(cudaMemcpy(poly, src, scale * sizeof(FieldT), cudaMemcpyDeviceToDevice));
        if (inverse) {
            kernel<<<ceil_div(scale, block), block>>>([=] __device__ (FieldT *values, FieldT *factor, size_t count) {
                const size_t i = threadIdx.x + blockIdx.x * blockDim.x;
                if (i < count) values[i] *= factor[0];
            }, poly, scale_inverse, scale);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }

    void intt(FieldT *poly) { ntt(poly, true); }

    void coset_ntt(FieldT *poly) {
        if (scale >= (size_t(1) << 20) && scale <= (size_t(1) << 24)) {
            stockham_ntt(poly, false, true);
            return;
        }
        thrust::transform(thrust::device, poly, poly + scale, coset_power_table, poly, [] __device__ (FieldT a, FieldT b) { return a * b; });
        ntt(poly);
    }
    void coset_intt(FieldT *poly) {
        if (scale >= (size_t(1) << 20) && scale <= (size_t(1) << 24)) {
            stockham_ntt(poly, true, true);
            return;
        }
        intt(poly);
        thrust::transform(thrust::device, poly, poly + scale, ioset_power_table, poly, [] __device__ (FieldT a, FieldT b) { return a * b; });
    }

    void A_times_B_minus_C_divided_by_Z(FieldT *polyA, FieldT *polyB, FieldT *polyC) {
        thrust::transform(
            thrust::device,
            thrust::make_zip_iterator(thrust::make_tuple(polyA, polyB, polyC)),
            thrust::make_zip_iterator(thrust::make_tuple(polyA, polyB, polyC)) + scale,
            polyA,
            [] __device__ (const thrust::tuple<FieldT, FieldT, FieldT>& t) {
                FieldT a = thrust::get<0>(t);
                FieldT b = thrust::get<1>(t);
                FieldT c = thrust::get<2>(t);
                return a * b - c;
            }
        );

        FieldT *coset_power_table = this->coset_power_table;
        const size_t element_count = scale;
        thrust::for_each(thrust::device, polyA, polyA + scale, [coset_power_table, element_count] __device__ (FieldT &val) {
            FieldT factor = coset_power_table[element_count] - FieldT::one();
            val /= factor;
        });
    }
};
