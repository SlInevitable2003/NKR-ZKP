#pragma once

#include <cstddef>

namespace nkr::operators {

// Shared window-size policy for the device MSM contexts.  The imported
// implementation allocates one bucket table per MSM.  A fixed window is
// wasteful for small circuits and can consume several GiB across the five
// simultaneous contexts used by Groth16 proving.  Large circuits use a wider
// 15-bit window: keys stay below 2^15, which fits the uint16_t key type used
// by the bucket pass.
inline unsigned choose_window_bits(const std::size_t terms)
{
    if (terms <= 4096) return 8;
    if (terms <= 65536) return 11;
    return 15;
}

} // namespace nkr::operators
