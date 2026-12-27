# One 3D Graner-Glazier tissue on the device of POTTS_GPU, timed and then checked on the
# host (LARGE_3D_RESULTS.md), from the repository root (a probe, not a gate):
#   POTTS_GPU=rocm julia -t 8 --project=benchmark <this file> <nx,ny,nz> <MCS per window>
#       <windows>
# The runs of the page: 128,128,128 3 2; 256,256,256 20 4; 512,512,512 5 4;
# 1024,1024,1024 5 4 (about 19 GiB of host memory and 5 GiB of GPU memory).
# Cells of 4 x 4 x 5 = 80 sites, two kinds, in a medium margin of 1/32 per side. Float32.
# On ROCm, the memory numbers are those of the whole device `card0`.
const T0 = time()
const DIMS = Tuple(parse.(Int, split(ARGS[1], ',')))
const NW, WINDOWS = parse(Int, ARGS[2]), parse(Int, ARGS[3])
using PottsDynamics, Printf
import CorePotts as CP
push!(LOAD_PATH, joinpath(pwd(), "test"))
include(joinpath(pwd(), "test", "shared", "devices.jl"))
const PKG = PottsDevices.PKG
const BE = PottsDevices.device_backend()
sync() = PottsDevices.device_sync()
function status(key)
    s = read("/proc/self/status", String)
    return parse(Int, match(Regex(key * ":\\s+(\\d+)"), s)[1])
end
rss() = round(status("VmRSS") / 2^20; digits = 2)
hwm() = round(status("VmHWM") / 2^20; digits = 2)
function vram()
    if PottsDevices.NAME == "cuda"
        q = "memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu"
        s = readchomp(`nvidia-smi --query-gpu=$q --format=csv,noheader`)
        return @sprintf(
            "live=%.3f GiB cached=%.3f GiB smi=[%s]",
            PKG.used_memory() / 2^30, PKG.cached_memory() / 2^30, s
        )
    end
    d = "/sys/class/drm/card0/device/"
    mib(f) = parse(Int, readchomp(d * f)) / 2^30
    return @sprintf(
        "device total: vram=%.2f GiB gtt=%.2f GiB busy=%s%%",
        mib("mem_info_vram_used"), mib("mem_info_gtt_used"),
        readchomp(d * "gpu_busy_percent")
    )
end
say(a...) = (println(@sprintf("[%7.1f s] ", time() - T0), a...); flush(stdout))
@potts_model BigGG begin
    @structural_parameters begin
        lattice = (32, 32, 32)
    end
    @kinds medium dark light
    @parameters begin
        J[kind, kind] = [0 16 16; 16 2 11; 16 11 14]
        λ = 1.0
        V₀ = 80.0
        T = 10.0
    end
    @lattice Lattice(lattice; neighborhood = Moore(1))
    @energy begin
        cells => λ * (volume - V₀)^2
        contacts => J[kind, neighbor_kind]
    end
    @sweep Metropolis(; temperature = T)
end
function tissue(dims, side = (4, 4, 5))
    m = max.(dims .÷ 32, 2)
    n = (dims .- 2 .* m) .÷ side
    σ = zeros(Int32, dims)
    Threads.@threads for k in 0:(n[3] * side[3] - 1)
        c3 = k ÷ side[3]
        for j in 0:(n[2] * side[2] - 1)
            c2 = j ÷ side[2]
            for i in 0:(n[1] * side[1] - 1)
                σ[m[1] + 1 + i, m[2] + 1 + j, m[3] + 1 + k] =
                    1 + i ÷ side[1] + n[1] * (c2 + n[2] * c3)
            end
        end
    end
    N = prod(n)
    return σ, [1 + (k * 7 % 13) % 2 for k in 1:N], N
end
function main()
    say(
        "threads=", Threads.nthreads(), " dims=", DIMS, " sites=", prod(DIMS),
        " rss=", rss(), " GiB ", vram()
    )
    PottsDevices.NAME == "rocm" && say(
        "device: ", PKG.device(), "  AMDGPU.jl ", pkgversion(PKG),
        "  Julia ", VERSION, "  override=",
        get(ENV, "HSA_OVERRIDE_GFX_VERSION", "none")
    )
    σ, kinds, N = tissue(DIMS)
    say("tissue: ", N, " cells, ", count(!iszero, σ), " cell voxels, rss=", rss())
    prob = PottsProblem(
        BigGG(; name = :big, lattice = DIMS), [ownership => σ, kind => kinds], (0, 10^7);
        T = Float32
    )
    say("problem built, rss=", rss(), " peak=", hwm())
    σ = kinds = nothing; GC.gc()
    ig = init(
        prob, CheckerboardCPM(); backend = BE,
        save_start = false, save_everystep = false, save_end = false
    )
    sync()
    say("init done, rss=", rss(), " peak=", hwm(), " ", vram())
    L = ig.cache.layout
    say(
        "blocks=", CP.nblocks(L), " phases=", length(ig.cache.order),
        " layout: nblocks=", L.nblocks, " k=", L.k
    )
    total = 0
    function stats()
        s = ig.stats
        code = s.fields.code
        return (; s.mcs, s.attempts, s.accepted, s.committed, s.launches, code)
    end
    for w in 1:2
        t = @elapsed (step!(ig); sync())
        total += 1
        say("warm-up MCS ", w, ": ", round(1.0e3t; digits = 2), " ms (the first compiles)")
    end
    say("stats after warm-up: ", stats())
    a0 = stats()
    ts = Float64[]
    for w in 1:WINDOWS
        sync()
        t = @elapsed begin
            for _ in 1:NW
                step!(ig)
            end
            sync()
        end
        total += NW
        push!(ts, t / NW)
        say(
            "window ", w, ": ", NW, " MCS, ",
            @sprintf(
                "%.3f ms/MCS, %.4f G site-attempts/s  ",
                1.0e3t / NW, prod(DIMS) * NW / t / 1.0e9
            ), vram()
        )
    end
    a1 = stats()
    say(
        "timed windows: MCS=", a1.mcs - a0.mcs,
        " accepted/MCS=", (a1.accepted - a0.accepted) / (a1.mcs - a0.mcs),
        " committed/MCS=", (a1.committed - a0.committed) / (a1.mcs - a0.mcs),
        " attempts/MCS=", (a1.attempts - a0.attempts) / (a1.mcs - a0.mcs)
    )
    singles = map(1:5) do _
        total += 1
        1.0e3 * @elapsed (step!(ig); sync())
    end
    say("single synchronized MCS (ms): ", round.(singles; digits = 3))
    m = sum(ts) / length(ts)
    @printf(
        "RESULT\tdims=%s\tcells=%d\tMCS timed=%d\tms/MCS mean=%.3f min=%.3f max=%.3f\t\
        G site-attempts/s mean=%.4f\n",
        join(DIMS, 'x'), N, NW * WINDOWS, 1.0e3m, 1.0e3minimum(ts), 1.0e3maximum(ts),
        prod(DIMS) / m / 1.0e9
    )
    say("stats: ", stats())
    say("retcode=", ig.sol === nothing ? "?" : ig.sol.retcode)
    return ig, N, total
end
const IG, NCELLS, TOTAL = main()
# checks on the host copy, apart from the timing
function checks(ig, N, total)
    st = CP.current_state(ig)
    σ = Array(st.ownership)
    say("ownership on host, rss=", rss())
    say("ids in range: ", all(x -> 0 <= x <= N, σ), "  extrema=", extrema(σ))
    v = zeros(Int32, N)
    for x in σ
        x > 0 && (v[x] += 1)
    end
    vd = Array(st.cell.volume)[1:N]
    say(
        "tracked volumes equal a recount: ", vd == v,
        "  mean=", sum(v) / N, " extrema=", extrema(v), " empty=", count(iszero, v)
    )
    kd = Array(st.cell.kind)[1:N]
    Ev = sum(x -> (Float64(x) - 80)^2, v)
    J = [0 16 16; 16 2 11; 16 11 14]
    kk(x) = x == 0 ? 1 : Int(kd[x]) + 1
    # each unordered pair of the 26 neighbors once; bounded lattice wraps are read from prob
    half = [(a, b, c) for a in -1:1, b in -1:1, c in -1:1 if (c, b, a) > (0, 0, 0)]
    nx, ny, nz = size(σ)
    per = ig.prob.lattice.periodic
    say("periodic: ", per)
    acc = zeros(Int, nz)
    wrap = all(per)
    @assert wrap || !any(per)
    Threads.@threads for z in 1:nz
        s = 0
        for y in 1:ny, x in 1:nx
            a = σ[x, y, z]
            for (dx, dy, dz) in half
                X, Y, Z = x + dx, y + dy, z + dz
                if wrap
                    X, Y, Z = mod1(X, nx), mod1(Y, ny), mod1(Z, nz)
                elseif !(1 <= X <= nx && 1 <= Y <= ny && 1 <= Z <= nz)
                    continue
                end
                b = σ[X, Y, Z]
                a != b && (s += J[kk(a), kk(b)])
            end
        end
        acc[z] = s
    end
    Ec = sum(acc)
    say(
        "recomputed energy (Float64/Int64, host): volume=", Ev,
        " contact (each pair once)=", Ec, " total=", Ev + Ec,
        " finite=", isfinite(Ev + Ec)
    )
    say("kinds present: ", sort(unique(kd)))
    if N < 10^6        # the package's own host fold, on small lattices
        say("total_energy: ", total_energy(ig.prob, CP.current_state(ig)))
    end
    return nothing
end
checks(IG, NCELLS, TOTAL)
say("DONE peak rss=", hwm(), " ", vram())
