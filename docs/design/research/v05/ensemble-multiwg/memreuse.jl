# Memory probes of a GPU with KernelAbstractions only (no PottsDynamics), from the root:
#   POTTS_GPU=cuda|rocm julia --startup-file=no --project=benchmark <this file>
# Each of 2^20 work items makes 64 reads of 4 bytes at hashed, independent positions.
#   A  positions uniform over a buffer of W MB: the largest W at 80 % of the best rate or more
#      is the usable cache.
#   B  positions uniform over the same 2 MB of cache lines (16384 lines of 128 bytes), one line
#      at a hashed place in each of 16384 equal slots of a span of 2 MB to 4 GB: the lines fit
#      in any cache, so a fall of the rate is address translation or cache-set conflicts.
#   0  the same loop without a read: the bound that the hashing sets.
# The rate is the best of 9 launches after 2 untimed ones; the median is printed next to it.
using KernelAbstractions, Printf, Statistics
const BE = if get(ENV, "POTTS_GPU", "rocm") == "cuda"
    @eval using CUDA
    CUDABackend()
else
    @eval using AMDGPU
    ROCBackend()
end
const ITEMS, READS, LINES, LINE = 2^20, 64, 2^14, 128
@inline function mix(x::UInt32)
    x = (x ⊻ (x >> 16)) * 0x85ebca6b
    x = (x ⊻ (x >> 13)) * 0xc2b2ae35
    return x ⊻ (x >> 16)
end
# a hashed integer in 0:(n - 1)
@inline below(h::UInt32, n::UInt32) = ((UInt64(h) * n) >> 32) % UInt32
@inline spot(h, ::Val{:A}, n, slot) = below(h, n)
@inline function spot(h, ::Val{:B}, n, slot)
    line = h & UInt32(LINES - 1)
    at = below(mix(line + 0x9e3779b9), slot)       # the line's place in its slot
    return (line * slot + at) * UInt32(LINE ÷ 4) + ((h >> 14) & UInt32(LINE ÷ 4 - 1))
end
@inline word(buf, i, ::Val{true}) = @inbounds buf[i % Int + 1]     # i < length(buf): spot
@inline word(buf, i, ::Val{false}) = i
@kernel function reads!(out, @Const(buf), form, n::UInt32, slot::UInt32, seed::UInt32, mem)
    i = @index(Global, Linear) % UInt32
    s = UInt32(0)
    for k in UInt32(1):UInt32(READS)
        s += word(buf, spot(mix(i * 0x9e3779b1 + k * 0x7f4a7c15 + seed), form, n, slot), mem)
    end
    @inbounds out[i] = s
end
const OUT = KernelAbstractions.zeros(BE, UInt32, ITEMS)
function rate(buf, form, n, slot, mem = Val(true))
    k = reads!(BE, 256)
    ts = map(1:11) do j
        @elapsed begin
            k(OUT, buf, form, n % UInt32, slot % UInt32, j % UInt32, mem; ndrange = ITEMS)
            KernelAbstractions.synchronize(BE)
        end
    end
    g(t) = ITEMS * READS / t / 1.0e9
    return g(minimum(ts[3:end])), g(median(ts[3:end]))
end
function main()
    buf = KernelAbstractions.allocate(BE, UInt32, 2^30)
    fill!(buf, 0x00000001)
    KernelAbstractions.synchronize(BE)
    r0 = rate(buf, Val(:A), 2^18, 0, Val(false))
    @printf("0\tno read\tGreads/s=%.3f\tmedian=%.3f\n", r0...)
    Ws = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4095)
    A = map(W -> rate(buf, Val(:A), W * 2^18, 0), Ws)
    # `best` over the sizes from 2 MB
    best = maximum(first, A[2:end])
    for (W, (r, m)) in zip(Ws, A)
        @printf("A\tW=%d MB\tGreads/s=%.3f\tmedian=%.3f\tof best=%.2f\n", W, r, m, r / best)
    end
    ok = [W for (W, (r, _)) in zip(Ws, A) if r >= 0.8best]
    println("A\tknee (largest W at 80 % of the best rate)\t", maximum(ok), " MB")
    spans = 2 .^ (1:12)
    B = map(S -> rate(buf, Val(:B), 0, S * 2^20 ÷ (LINES * LINE)), spans)
    for (S, (r, m)) in zip(spans, B)
        @printf(
            "B\tspan=%d MB\tGreads/s=%.3f\tmedian=%.3f\tof best=%.2f\n",
            S, r, m, r / maximum(first, B)
        )
    end
    return nothing
end
main()
