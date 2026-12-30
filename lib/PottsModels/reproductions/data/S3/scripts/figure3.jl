# The numbers of the Seifert (1991) panels of Figure 3: every run, the mean ± standard
# deviation between runs, and the number of runs `n`, beside the exact value.
#
#     julia -t 4 --project=lib/PottsModels/test \
#         lib/PottsModels/reproductions/data/S3/scripts/figure3.jl [--out DIR]
#
# It prints the tables. `--out DIR` also writes them to `DIR/runs.tsv` (one row per run) and
# `DIR/summary.tsv`. `../figure3-2026-12-30/` is the record of the manuscript. The run
# takes about 14 minutes of CPU time. The model page docs/models/seifert1991.jl shows the
# same protocol.
#
# Protocol: CPU, `SequentialCPM(; skip_interior = true)`, Float64. Replicate `r` has the seed
# `r` in the warm start (3000 MCS at T = 4.5) and `100 + r` in the measured run. "Exact" is
# `seifert_shape` or `seifert_fluctuations`: the paper's equations, solved numerically.
using PottsDynamics, PottsModels
using Statistics: mean, std

const ALG = SequentialCPM(; skip_interior = true)
const ROWS = NamedTuple[]         # panel, case, quantity, start, replicate, value
const EXACT = Dict{NTuple{3, String}, Float64}()

"The operating point `op` with the entries of `new` in place of its own."
function with_entries(op, new...)
    names = first.(new)
    return [filter(p -> !any(n -> isequal(n, first(p)), names), op); new...]
end

"The states of the measured run at the temperature `T`, after the warm start."
function relax(sys, op; T, replicate, from = 15_000, to = 40_000)
    warm = PottsProblem(sys, with_entries(op, :T => 4.5), (0, 3000); seed = replicate)
    u = solve(warm, ALG; save_everystep = false).u[end]
    cold = with_entries(op, ownership => Array(ownership(u)), :T => T)
    prob = PottsProblem(sys, cold, (0, to); seed = 100 + replicate)
    return solve(prob, ALG; saveat = from:250:to, save_start = false)
end

function record!(panel, case, start, replicate, values)
    for (quantity, value) in pairs(values)
        push!(ROWS, (; panel, case, quantity = String(quantity), start, replicate, value))
    end
    return nothing
end
function exact!(panel, case, values)
    for (quantity, value) in pairs(values)
        EXACT[(panel, case, String(quantity))] = value
    end
    return nothing
end

# Free vesicles: 12 replicates from a short ellipse and 12 from a long one
function free_shapes()
    raw = SeifertVesicle(; name = :v)
    sys = mtkcompile(raw)
    cases = [
        (0.95, 60.0, 0.8), (0.78, 60.0, 0.8), (0.52, 60.0, 0.8), (0.52, 0.0, 0.8),
        (0.52, 60.0, 4.5),
    ]
    function run(ν, B, T, stretch, replicate)
        op = with_entries(seifert_state(raw; ν, stretch), :B => B)
        o = [seifert_observables(ownership(u)) for u in relax(sys, op; T, replicate).u]
        L = sqrt(4π * 1000 / ν)
        return (;
            waist_over_lobe = mean(x -> x.ratio, o),
            width_over_L = mean(x -> x.width, o) / L,
            waist_over_L = mean(x -> x.waist, o) / L,
        )
    end
    for (ν, B, T) in cases
        case = "nu=$ν B=$(round(Int, B)) T=$T"
        plan = [(a, r) for a in (1.35, 1.9) for r in 1:12]
        found = fetch.([Threads.@spawn run($ν, $B, $T, $a, $r) for (a, r) in plan])
        foreach(((a, r), x) -> record!("shape", case, "stretch=$a", r, x), plan, found)
        s = seifert_shape(ν)
        exact!(
            "shape", case, (;
                waist_over_lobe = s.waist / s.lobe, width_over_L = s.width / 2π,
                waist_over_L = s.waist / 2π,
            )
        )
    end
    return nothing
end

# Contact curvature: ν = 0.8, R = 25, T = 1, over the adhesion strength
function contact_curvatures()
    rows, area, ν, R = 8, 1571, 0.8, sqrt(1571 / 0.8π)
    raw = SeifertVesicle(; name = :v, lattice = seifert_dims(area; ν, wall = rows))
    sys = mtkcompile(raw)
    function run(C, replicate)
        op = with_entries(seifert_state(raw; area, ν, wall = rows), :W => 60 * C^2)
        sol = relax(sys, op; T = 1.0, replicate)
        nx, ny = sol[sys.nx], sol[sys.ny]
        contours = [
            seifert_contour(ownership(u), nx[i], ny[i]) for (i, u) in enumerate(sol.u)
        ]
        o = [seifert_observables(ownership(u); wall = rows) for u in sol.u]
        return (;
            curvature = seifert_contact_curvature(contours; base = rows + 0.5),
            contact_length = mean(x -> x.contact, o),
        )
    end
    # a flush wall has 11 pairs per site, against the mean Σ|o|/π over the directions
    flush = 11π / (4 * (1 + sqrt(2) + 2 + 2 * sqrt(5)))
    for C in (0.07, 0.1, 0.14, 0.17, 0.2)
        case = "sqrt(W/B)=$C"
        found = fetch.([Threads.@spawn run($C, $r) for r in 1:4])
        foreach((r, x) -> record!("contact", case, "stretch=1.35", r, x), 1:4, found)
        s = seifert_shape(ν; w = flush * C^2 * R^2 / 2, radius = R)
        curvature = seifert_contact_curvature([s.contour]; base = 0.0)
        exact!("contact", case, (; curvature, contact_length = s.contact))
    end
    return nothing
end

"The slope of `log(P)` against `log(k)`."
function loglog_slope(k, P)
    x, y = log.(k), log.(P)
    return sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
end

# The replicates of the spectra, the same for both values of B. The list was fixed before the
# run: it extends an earlier list, 1:4, whose slope at B = 0 a review found to be favorable.
const SPECTRUM_REPLICATES = 1:24

# Fluctuations of a round vesicle: R = 45, line tension 1, T = 2. The exponent is that of the
# modes 5 to 14 without 8 and 12: the square lattice raises the modes 4 and 8.
function spectra()
    R, tension, T, modes = 45, 1.0, 2.0, 4:14
    fitted = findall(k -> k > 4 && k % 4 != 0, modes)
    raw = SeifertVesicle(; name = :v, lattice = (120, 120))
    sys = mtkcompile(raw)
    named(P) = (;
        exponent = loglog_slope(modes[fitted], P[fitted]),
        (Symbol(:P, k) => p for (k, p) in zip(modes, P))...,
    )
    function run(B, replicate)
        op = with_entries(
            seifert_state(raw; area = π * R^2, ν = 1, stretch = 1),
            :L₀ => 0.0, :λ_L => tension / (4π * R), :B => B, :T => T
        )
        prob = PottsProblem(sys, op, (0, 50_000); seed = replicate)
        sol = solve(prob, ALG; saveat = 5000:50:50_000, save_start = false)
        return named(seifert_spectrum([ownership(u) for u in sol.u], modes; radius = R))
    end
    for B in (60.0, 0.0)
        case = "B=$(round(Int, B))"
        found = fetch.([Threads.@spawn run($B, $r) for r in SPECTRUM_REPLICATES])
        foreach(
            (r, x) -> record!("spectrum", case, "disk", r, x), SPECTRUM_REPLICATES, found
        )
        theory = [seifert_fluctuations(k; radius = R, B, T, tension) for k in modes]
        exact!("spectrum", case, named(theory))
    end
    return nothing
end

# The bending energy of a painted disk against 2πB / R: the spread is that over 256 places of
# the disk between the sites
function disk_energies()
    raw = SeifertVesicle(; name = :v, lattice = (80, 80))
    sys = mtkcompile(raw)
    op = seifert_state(raw; area = 100, ν = 1, stretch = 1)
    function run(R, i, j)
        inside(x, y) = hypot(x - 40 - i / 16, y - 40 - j / 16) <= R
        σ = [inside(x, y) ? 1 : 0 for x in 1:80, y in 1:80]
        E(B) = total_energy(
            PottsProblem(sys, with_entries(op, ownership => σ, :B => B), (0, 1))
        )
        return (; bending_energy = E(60.0) - E(0.0))
    end
    for R in (15.0, 20.0, 30.0)
        found = fetch.([Threads.@spawn run($R, $i, $j) for i in 0:15 for j in 0:15])
        foreach((n, x) -> record!("disk", "R=$R", "place", n, x), 1:256, found)
        exact!("disk", "R=$R", (; bending_energy = 120π / R))
    end
    return nothing
end

digits10(x) = string(round(x; sigdigits = 10))
function summary_rows()
    keys = unique((r.panel, r.case, r.quantity) for r in ROWS)
    return map(keys) do key
        v = [r.value for r in ROWS if (r.panel, r.case, r.quantity) == key]
        e = EXACT[key]
        return [
            key..., string(length(v)), digits10.((mean(v), std(v), extrema(v)..., e))...,
            digits10(mean(v) / e),
        ]
    end
end
const SUMMARY_HEAD = [
    "panel", "case", "quantity", "n", "mean", "sd", "min", "max", "exact", "mean/exact",
]
const RUN_HEAD = ["panel", "case", "quantity", "start", "replicate", "value"]
function run_rows()
    return map(ROWS) do r
        [r.panel, r.case, r.quantity, r.start, string(r.replicate), digits10(r.value)]
    end
end

function print_table(io, head, rows)
    println(io, join(head, '\t'))
    foreach(r -> println(io, join(r, '\t')), rows)
    return nothing
end

function main(args)
    isempty(args) || (length(args) == 2 && args[1] == "--out") ||
        error("usage: figure3.jl [--out DIR]")
    foreach(f -> f(), (free_shapes, contact_curvatures, spectra, disk_energies))
    # the runs of the panels; those of the disk are only in the file
    print_table(stdout, RUN_HEAD, filter(r -> r[1] != "disk", run_rows()))
    println()
    print_table(stdout, SUMMARY_HEAD, summary_rows())
    isempty(args) && return nothing
    out = mkpath(args[2])
    for (file, head, rows) in (
            ("runs.tsv", RUN_HEAD, run_rows()), ("summary.tsv", SUMMARY_HEAD, summary_rows()),
        )
        open(io -> print_table(io, head, rows), joinpath(out, file), "w")
    end
    return nothing
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
