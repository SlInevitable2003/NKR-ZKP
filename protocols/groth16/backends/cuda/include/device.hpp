#pragma once

// Device-side operator aggregator for the Groth16 CUDA backend.  It pulls in
// the header-only kernels (MSM, NTT, spMVM, QAP) this library instantiates.
// This is not the protocol-level API; that lives in groth16/api.hpp.

#include "nkr/operators/cuda.hpp"
#include "spmvm/spmvm.cuh"
#include "r1cs/r1cs.hpp"
#include "r1cs/qap.cuh"
#include "r1cs/spmat_kernel.cuh"
