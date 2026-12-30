# The numbers of the Mori (2008) panels of Figure 3: every run, beside the predictions of
# `mori_front`.
#
#     julia -t 4 --project=lib/PottsModels/test \
#         lib/PottsModels/reproductions/data/S2/scripts/figure3.jl [--out DIR]
#
# It prints the tables. `--out DIR` also writes `DIR/runs.tsv` (one row per run and time) and
# `DIR/summary.tsv` (the moving cells: mean ± standard deviation between runs).
# `../figure3-2026-12-30/` is the record of the page docs/models/mori2008.jl,
# which shows the same protocol.
#
# Protocol: CPU, `SequentialCPM()`, Float64, 5 s per MCS with 100 substeps. The cells of the
# kind `disc` are frozen, so those runs are deterministic. A run of the moving cell has the
# seed `replicate`, and its front starts at 1 μm (odd) or -1 μm (even).
# φ is the fraction of the sites of the cell with `active` above a_T(b_c) = 0.61425, a
# threshold that was fixed before the runs.
using PottsDynamics, PottsModels
using Printf: @sprintf
using Statistics: mean, std

const ROWS = NamedTuple[]
const REPLICATES = 1:12
const THRESHOLD = mori_front(2.2683312).threshold
const COLUMNS = (
    :panel, :case, :total, :D_a, :spacing, :start, :substeps, :replicate, :time, :phi, :b,
    :volume, :sum_error, :angle, :sharp, :arc, :wide, :b_arc,
)

"The operating point `op` with the entries of `new` in place of its own."
function with_entries(op, new...)
    names = first.(new)
    return [filter(p -> !any(n -> isequal(n, first(p)), names), op); new...]
end

"The mean position of the sites of `on`, in sites."
center(on) = ntuple(d -> mean(I[d] for I in findall(on)), 2)

"""
The direction from the center of the cell to that of its active region, in degrees from the
first axis: 0 at the start. `NaN` without a front.
"""
function direction(σ, a)
    cell = σ .== 1
    active = cell .& (a .> THRESHOLD)
    0 < count(active) < count(cell) || return NaN
    dx, dy = center(active) .- center(cell)
    return round(atand(dy, dx); digits = 2) + 0.0
end

"The measures of a saved state. `sum_error` is the relative error of the total of both forms."
function measure(sol, k, M)
    σ, a = ownership(sol.u[k]), sol[:active][k]
    inside = a[σ .== 1]
    n, b = length(inside), only(sol[:inactive][k])
    return (;
        phi = count(>(THRESHOLD), inside) / n, b, volume = n,
        sum_error = (sum(inside) + n * b) / M - 1, angle = direction(σ, a),
    )
end

# One run is a NamedTuple of its settings. Systems are built once per spacing and control.
const SYSTEMS = Dict{Tuple{Float64, Bool}, Any}()
function system(spacing, conserved)
    return get!(SYSTEMS, (spacing, conserved)) do
        raw = MoriWavePinning(;
            name = :m, spacing, conserved, lattice = mori_dims(; spacing)
        )
        (raw, mtkcompile(raw))
    end
end
function plan(;
        panel, case, times, total = 2.2683312, D_a = 0.1, spacing = 0.25, start = 1.0,
        substeps = 100, conserved = true, b_fixed = 2.0, replicate = 0
    )
    raw, sys = system(spacing, conserved)
    op = with_entries(
        mori_state(raw; total, front = start, moving = replicate > 0),
        :D_a => D_a, :b_fixed => b_fixed
    )
    prob = PottsProblem(
        sys, op, (0, maximum(times) ÷ 5); seed = max(replicate, 1),
        field_solver = ExplicitEuler(; substeps)
    )
    settings = (; panel, case, total, D_a, spacing, start, substeps, replicate)
    return (; prob, times, settings, conserved, M = only(op[4].second))
end
function execute(p)
    sol = solve(p.prob, SequentialCPM(); saveat = p.times .÷ 5, save_start = false)
    return map(eachindex(p.times)) do k
        m = measure(sol, k, p.M)
        p.conserved || (m = (; m..., sum_error = NaN))      # the total is not kept
        # the total per site of this state: a moving cell changes its volume
        f = mori_front(
            p.M / m.volume; p.settings.D_a, radius = sqrt(m.volume / pi) * p.settings.spacing
        )
        (; p.settings..., time = p.times[k], m..., f.sharp, f.arc, f.wide, f.b_arc)
    end
end

function plans()
    out = []
    add(; kw...) = push!(out, plan(; kw...))
    # (a) the disc in time, with the shared pool and with the inactive form held
    times = [5, 10, 20, 60, 120, 300]
    add(; panel = "time", case = "pool", times)
    add(; panel = "time", case = "b held at 2.0", times, conserved = false)
    # (b) the position over the total: two starts, three spacings, half the time step, and
    # the smaller diffusivity
    totals = (2.05, 2.1, 2.12, 2.15, 2.2, 2.2683312, 2.35, 2.45, 2.55, 2.65, 2.7, 2.75, 2.8)
    for total in totals, start in (-1.0, 1.0)
        for spacing in (0.25, 0.5)
            add(; panel = "total", case = "pool", times = [300, 600], total, spacing, start)
        end
        add(;
            panel = "total", case = "half the time step", times = [300, 600], total, start,
            substeps = 200
        )
        # 0.025 s per substep, for the stability of the finer lattice
        add(;
            panel = "total", case = "finer lattice", times = [300, 600], total, start,
            spacing = 0.125, substeps = 200
        )
        add(;
            panel = "total", case = "D_a = 0.01", times = [1500, 3000], total, start,
            D_a = 0.01
        )
    end
    add(; panel = "control", case = "D_a = 0", times = [300], D_a = 0.0)
    # does the lattice hold the front? b just above b_c
    for (spacing, D_a) in ((0.25, 0.1), (0.5, 0.1), (0.25, 0.01), (0.5, 0.01))
        add(;
            panel = "lattice", case = "b held at 1.82", times = [300, 600, 1200, 2400],
            D_a, spacing, conserved = false, b_fixed = 1.82
        )
    end
    # (c) the moving cell, with its two controls
    for replicate in REPLICATES
        times, start = 30:30:600, isodd(replicate) ? 1.0 : -1.0
        add(; panel = "moving", case = "pool", times, replicate, start)
        add(;
            panel = "moving", case = "b held at 2.0", times, replicate, start,
            conserved = false
        )
        add(; panel = "moving", case = "D_a = 0", times, replicate, start, D_a = 0.0)
    end
    return out
end

digits8(x) = x isa AbstractFloat ? @sprintf("%.8g", x) : string(x)
const SUMMARY_HEAD = ["case", "start", "quantity", "n", "mean", "sd", "min", "max"]
function summary_rows()
    rows = Vector{String}[]
    late = filter(r -> r.panel == "moving" && r.time > 300, ROWS)
    quantities = (
        ("phi", r -> r.phi), ("b", r -> r.b), ("volume", r -> r.volume),
        ("phi - sharp", r -> r.phi - r.sharp), ("phi - wide", r -> r.phi - r.wide),
        ("b - b_arc", r -> r.b - r.b_arc), ("|sum_error|", r -> abs(r.sum_error)),
    )
    for case in unique(r.case for r in late), start in ("both", 1.0, -1.0)
        # per run: the mean over the second half
        mine = filter(r -> r.case == case && (start == "both" || r.start == start), late)
        ids = unique(r.replicate for r in mine)
        runs = [filter(r -> r.replicate == i, mine) for i in ids]
        for (name, f) in quantities
            v = [mean(f, run) for run in runs]
            any(isnan, v) && continue
            values = (mean(v), std(v), extrema(v)...)
            push!(rows, [case, string(start), name, string(length(v)), digits8.(values)...])
        end
    end
    return rows
end
function print_table(io, head, rows)
    println(io, join(head, '\t'))
    foreach(r -> println(io, join(r, '\t')), rows)
    return nothing
end

function main(args)
    isempty(args) || (length(args) == 2 && args[1] == "--out") ||
        error("usage: figure3.jl [--out DIR]")
    # build serially, solve in parallel
    found = fetch.([Threads.@spawn execute($p) for p in plans()])
    foreach(rows -> append!(ROWS, rows), found)
    rows = [[digits8(r[c]) for c in COLUMNS] for r in ROWS]
    still = [r for (r, x) in zip(rows, ROWS) if x.panel != "moving"]
    print_table(stdout, COLUMNS, still)
    println()
    print_table(stdout, SUMMARY_HEAD, summary_rows())
    isempty(args) && return nothing
    out = mkpath(args[2])
    for (file, head, table) in (
            ("runs.tsv", COLUMNS, rows), ("summary.tsv", SUMMARY_HEAD, summary_rows()),
        )
        open(io -> print_table(io, head, table), joinpath(out, file), "w")
    end
    return nothing
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
