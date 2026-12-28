#pragma once

#include <cassert>

#include "fields/alt_bn128-fp2.hip"
#include "ntt/ntt_kernel.hip"
#include "polynomial/polynomial.hip"
#include "utils.hip"

template <typename FieldT>
__global__ void initialize_power_table_kernel(FieldT *table, size_t count, FieldT base)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) table[i] = i == 0 ? FieldT::one() : base;
}

template <typename FieldT>
__global__ void quotient_relation_kernel(
    FieldT *a, const FieldT *b, const FieldT *c,
    const FieldT *z_inverse, size_t count)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    a[i] = (a[i] * b[i] - c[i]) * z_inverse[0];
}

template <typename FieldT, typename HostFT>
class NTTContext {
    size_t scale;
    FieldT *scale_inverse = nullptr;
    FieldT *quotient_denominator_inverse = nullptr;
    FieldT *omega_power_table = nullptr;
    FieldT *coset_power_table = nullptr;
    FieldT *inverse_omega_power_table = nullptr;
    FieldT *inverse_coset_power_table = nullptr;
    FieldT *buffer = nullptr;
    TypedGpuArena arena;

    void allocate()
    {
        arena.register_alloc(scale_inverse, 1);
        arena.register_alloc(quotient_denominator_inverse, 1);
        arena.register_alloc(omega_power_table, scale);
        arena.register_alloc(coset_power_table, scale + 1);
        arena.register_alloc(inverse_omega_power_table, scale);
        arena.register_alloc(inverse_coset_power_table, scale);
        arena.register_alloc(buffer, scale);
        arena.commit("DCU NTTContext");
    }

    void stockham_ntt(FieldT *polynomial, bool inverse, bool coset)
    {
        const FieldT *roots = inverse ? inverse_omega_power_table : omega_power_table;
        const FieldT *factors = inverse ? inverse_coset_power_table : coset_power_table;
        const FieldT *normalizer = inverse ? scale_inverse : nullptr;
        const unsigned log_size = static_cast<unsigned>(log2_floor(scale));
        const unsigned grid = static_cast<unsigned>((scale / 2) / 128);
        FieldT *src = polynomial;
        FieldT *dst = buffer;
        unsigned remaining = log_size;
        for (unsigned pass = 0; pass < 4; pass++) {
            const unsigned rounds = remaining / (4 - pass);
            remaining -= rounds;
            if (rounds == 5)
                stockham_stage<5><<<grid, 128>>>(
                    src, dst, roots, log_size, remaining,
                    coset ? factors : nullptr,
                    pass == 3 ? normalizer : nullptr,
                    pass == 0 && coset && !inverse,
                    pass == 3 && coset && inverse);
            else
                stockham_stage<6><<<grid, 128>>>(
                    src, dst, roots, log_size, remaining,
                    coset ? factors : nullptr,
                    pass == 3 ? normalizer : nullptr,
                    pass == 0 && coset && !inverse,
                    pass == 3 && coset && inverse);
            FieldT *tmp = src;
            src = dst;
            dst = tmp;
        }
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipGetLastError());
    }

    void initialize_scale_inverse()
    {
        HostFT inverse = HostFT(static_cast<long>(scale)).inverse();
        HIP_CHECK(hipMemcpy(scale_inverse, &inverse, sizeof(FieldT),
                            hipMemcpyHostToDevice));
    }

    void initialize_quotient_denominator_inverse(const HostFT &coset_to_scale)
    {
        const HostFT inverse = (coset_to_scale - HostFT::one()).inverse();
        HIP_CHECK(hipMemcpy(quotient_denominator_inverse, &inverse,
                            sizeof(FieldT), hipMemcpyHostToDevice));
    }

public:
    NTTContext(size_t scale_, HostFT omega, HostFT coset) : scale(scale_)
    {
        assert((scale & (scale - 1)) == 0 && scale >= 2);
        static_assert(sizeof(HostFT) == sizeof(FieldT));
        allocate();
        initialize_scale_inverse();
        initialize_quotient_denominator_inverse(
            coset ^ static_cast<unsigned long>(scale));

        dcu::ScanContext<FieldT> scan(scale + 1);
        const FieldT one = device_value<FieldT>(HostFT::one());
        auto fill_powers = [&](FieldT *table, size_t count, const HostFT &base) {
            constexpr size_t block = 256;
            initialize_power_table_kernel<<<ceil_div(count, block), block>>>(
                table, count, device_value<FieldT>(base));
            HIP_CHECK(hipGetLastError());
            scan.inclusive(table, table, count, FieldMultiply<FieldT>{}, one);
        };

        fill_powers(omega_power_table, scale, omega);
        fill_powers(coset_power_table, scale + 1, coset);
        omega.invert();
        coset.invert();
        fill_powers(inverse_omega_power_table, scale, omega);
        fill_powers(inverse_coset_power_table, scale, coset);

        HIP_CHECK(hipDeviceSynchronize());
    }

    NTTContext(size_t scale_, const HostFT *omega_powers,
               const HostFT *coset_powers, const HostFT *inverse_omega_powers,
               const HostFT *inverse_coset_powers)
        : scale(scale_)
    {
        assert((scale & (scale - 1)) == 0 && scale >= 2);
        static_assert(sizeof(HostFT) == sizeof(FieldT));
        allocate();
        initialize_scale_inverse();
        HIP_CHECK(hipMemcpy(omega_power_table, omega_powers,
                            scale * sizeof(FieldT), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(coset_power_table, coset_powers,
                            (scale + 1) * sizeof(FieldT), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(inverse_omega_power_table, inverse_omega_powers,
                            scale * sizeof(FieldT), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(inverse_coset_power_table, inverse_coset_powers,
                            scale * sizeof(FieldT), hipMemcpyHostToDevice));
        initialize_quotient_denominator_inverse(coset_powers[scale]);
    }

    const FieldT *omega_powers() const { return omega_power_table; }

    void ntt(FieldT *polynomial, bool inverse = false)
    {
        if (scale >= (size_t(1) << 20) && scale <= (size_t(1) << 24)) {
            stockham_ntt(polynomial, inverse, false);
            return;
        }
        FieldT *omegas = inverse ? inverse_omega_power_table : omega_power_table;
        constexpr size_t block = 256;
        FieldT *src = polynomial;
        FieldT *dst = buffer;
        for (size_t L = 1; L < scale; L <<= 1) {
            stockham_round<<<ceil_div(scale / 2, block), block>>>(
                src, dst, omegas, scale, L);
            FieldT *tmp = src;
            src = dst;
            dst = tmp;
        }
        if (src != polynomial)
            HIP_CHECK(hipMemcpy(polynomial, src, scale * sizeof(FieldT),
                                hipMemcpyDeviceToDevice));
        if (inverse)
            multiply_constant_kernel<<<ceil_div(scale, block), block>>>(
                polynomial, scale_inverse, scale);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipGetLastError());
    }

    void intt(FieldT *polynomial) { ntt(polynomial, true); }
    void coset_ntt(FieldT *polynomial)
    {
        if (scale >= (size_t(1) << 20) && scale <= (size_t(1) << 24)) {
            stockham_ntt(polynomial, false, true);
            return;
        }
        constexpr size_t block = 256;
        multiply_table_kernel<<<ceil_div(scale, block), block>>>(
            polynomial, coset_power_table, scale);
        ntt(polynomial);
    }
    void coset_intt(FieldT *polynomial)
    {
        if (scale >= (size_t(1) << 20) && scale <= (size_t(1) << 24)) {
            stockham_ntt(polynomial, true, true);
            return;
        }
        intt(polynomial);
        constexpr size_t block = 256;
        multiply_table_kernel<<<ceil_div(scale, block), block>>>(
            polynomial, inverse_coset_power_table, scale);
    }

    void A_times_B_minus_C_divided_by_Z(
        FieldT *a, FieldT *b, FieldT *c)
    {
        constexpr size_t block = 256;
        quotient_relation_kernel<<<ceil_div(scale, block), block>>>(
            a, b, c, quotient_denominator_inverse, scale);
        HIP_CHECK(hipGetLastError());
    }
};
