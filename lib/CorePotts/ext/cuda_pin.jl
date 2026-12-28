# Which host buffers of the frames are pinned on CUDA, and what happens when that fails. No
# CUDA.jl here, so that a host test checks every branch (cuda_pin_tests.jl).

"""
The smallest host buffer, in bytes, that is pinned: 16 pages of 4 KiB. Pinning works on
whole pages, and a smaller array (a value per cell, a model value) can share all of its
pages with other small arrays.
"""
const PIN_MIN_BYTES = 64 * 1024

"""
    _pin_or_warn!(pin!, supported, a::Array) -> Bool

Pin `a` with `pin!(a)` and return whether it is pinned. An array of less than
`PIN_MIN_BYTES` is skipped, and neither function is called. When `supported()` is false, or
when one of the two throws, `a` stays pageable: its copies are correct but slower, and may
block the run. A warning says so, once per process for each of the two causes. It names
`CUDA.reclaim()`: the buffers of finished runs stay pinned until CUDA.jl reclaims memory,
and CUDA.jl does not reclaim them to retry a pin that ran out of memory. An
`InterruptException` is not caught.
"""
function _pin_or_warn!(pin!::F, supported::G, a::Array) where {F, G}
    sizeof(a) >= PIN_MIN_BYTES || return false
    try
        if supported()
            pin!(a)
            return true
        end
        @warn "FrameWritingCallback: this CUDA device cannot pin host memory. The frames \
            are copied through pageable memory, which is slower" maxlog = 1
    catch err
        err isa InterruptException && rethrow()
        @warn "FrameWritingCallback: a host buffer of $(sizeof(a)) bytes could not be \
            pinned. The frames are copied through pageable memory, which is slower. The \
            buffers of finished runs can still be pinned: `CUDA.reclaim()` before the run \
            releases them" exception = err maxlog = 1
    end
    return false
end
