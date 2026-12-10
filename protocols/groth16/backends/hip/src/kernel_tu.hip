// Explicit instantiation unit: compiling this file is what emits the
// header-only device operators into the static library, so the host-side
// backend translation unit (backend.hip) only has to link against them.

#include "device.hpp"
