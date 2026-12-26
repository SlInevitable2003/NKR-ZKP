#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

template <typename FieldT>
__global__ void stockham_round(const FieldT *src, FieldT *dst,
                               const FieldT *omegas, size_t scale, size_t L)
{
    const size_t b = threadIdx.x + blockIdx.x * blockDim.x;
    if (b >= scale / 2) return;
    const size_t p = b / L;
    const size_t q = b % L;
    const FieldT u = src[b];
    const FieldT v = src[b + scale / 2] * omegas[q * (scale / (2 * L))];
    dst[p * 2 * L + q] = u + v;
    dst[p * 2 * L + q + L] = u - v;
}

// DCU has no CUDA-style warp shuffle, so every Stockham exchange goes through
// shared memory. Double-buffering keeps one __syncthreads per radix stage.
template <unsigned Rounds, typename FieldT>
__global__ __launch_bounds__(128)
void stockham_stage(const FieldT *src, FieldT *dst, const FieldT *roots,
                    unsigned log_size, unsigned batch_bits,
                    const FieldT *factors, const FieldT *normalizer,
                    bool apply_before, bool apply_after)
{
    constexpr unsigned field_words = sizeof(FieldT) / sizeof(uint32_t);
    constexpr unsigned radix = 1u << Rounds;
    __shared__ uint32_t exchange_buffer[2][field_words][128];

    const unsigned b =
        (blockIdx.x * (128 / radix) + threadIdx.x / radix) * 2
        + threadIdx.x % 2;
    const unsigned shuffle_idx = (threadIdx.x % radix) / 2;
    const unsigned stride = 1u << (log_size - Rounds);
    const unsigned batch_idx = b & ((1u << batch_bits) - 1);
    const unsigned inner_idx = b >> batch_bits;
    const unsigned rev_shuffle_idx = __brev(shuffle_idx << 1) >> (32 - Rounds);
    const unsigned i0 = ((inner_idx * radix + rev_shuffle_idx) << batch_bits)
                      | batch_idx;
    const unsigned i1 = i0 + ((radix / 2) << batch_bits);

    FieldT lower = src[i0];
    FieldT upper = src[i1];
    if (apply_before) {
        lower *= factors[i0];
        upper *= factors[i1];
    }

    const unsigned first_exponent = inner_idx << batch_bits;
    unsigned exponent = first_exponent << (Rounds - 1);
    if (exponent != 0) upper *= roots[exponent];
    FieldT a = lower;
    lower = a + upper;
    upper = a - upper;

    #pragma unroll
    for (unsigned round = 1; round < Rounds; ++round) {
        const unsigned half = 1u << round;
        const unsigned shuffle_bit = half >> 1;
        const unsigned shuffle_mask = shuffle_bit * 2;
        const bool shuffle_lower = (shuffle_idx & shuffle_bit) == 0;
        FieldT neighbor = FieldT::csel(upper, lower, shuffle_lower);

        const unsigned buffer_idx = round & 1u;
        #pragma unroll
        for (unsigned limb = 0; limb < field_words; ++limb)
            exchange_buffer[buffer_idx][limb][threadIdx.x] = neighbor[limb];
        __syncthreads();
        #pragma unroll
        for (unsigned limb = 0; limb < field_words; ++limb)
            neighbor[limb] =
                exchange_buffer[buffer_idx][limb][threadIdx.x ^ shuffle_mask];

        lower = FieldT::csel(lower, neighbor, shuffle_lower);
        upper = FieldT::csel(neighbor, upper, shuffle_lower);

        exponent = (first_exponent + (shuffle_idx & (half - 1)) * stride)
                   << (Rounds - 1 - round);
        if (exponent != 0) upper *= roots[exponent];
        a = lower;
        lower = a + upper;
        upper = a - upper;
    }

    const unsigned o0 = b + shuffle_idx * stride;
    const unsigned o1 = o0 + (radix / 2) * stride;
    if (normalizer) {
        lower *= normalizer[0];
        upper *= normalizer[0];
    }
    if (apply_after) {
        lower *= factors[o0];
        upper *= factors[o1];
    }
    dst[o0] = lower;
    dst[o1] = upper;
}

template <typename FieldT>
__global__ void multiply_table_kernel(
    FieldT *values, const FieldT *factors, size_t count)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] *= factors[i];
}

template <typename FieldT>
__global__ void multiply_constant_kernel(
    FieldT *values, const FieldT *factor, size_t count)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] *= factor[0];
}
