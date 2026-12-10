#pragma once

// Device-side operator aggregator for the Groth16 HIP backend.  It pulls in
// the header-only kernels (MSM, NTT, spMVM, QAP) this library instantiates.
// This is not the protocol-level API; that lives in groth16/api.hpp.

#include "nkr/operators/hip.hpp"
#include "spmvm/spmvm.hip"
#include "r1cs/qap.hip"
#include "r1cs/r1cs.hpp"
#include "r1cs/spmat_kernel.hip"
