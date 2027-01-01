# The figures of the paper from saved results: Figures 4 and 5 and Supplementary Figures S1
# to S4, as PDF and SVG. It reads CSV files only, needs no GPU and runs no simulation. Its
# packages are an overlay of their own (`plot`: CairoMakie and nothing of this checkout).
#
#     julia benchmark/paper/08_plot_paper_figures.jl <result dir> [<result dir>…] \
#         [--out <dir>] [--env-dir <dir>] [--png]
#
# Each result directory is one device (a run of the modules 01 to 07, in part or whole).
# Without `--out` the figures go to `<first dir>/figures`. A panel whose rows are missing
# says so. Only rows with the status `ok` are drawn as measurements; `projected` ones have
# open markers. The other rows (`oom_skip`, `unsupported`, …) have no mark. A figure from a
# smoke run carries the words "smoke run, not a measurement". Two directories with the same
# module on the same device are an error: one mark would stand for two measurements.
include("common.jl")

const LABELS = Dict("rocm" => "ROCm", "cuda" => "CUDA", "metal" => "Metal", "cpu" => "CPU")

function plot_args(args)
    dirs, opts = String[], Dict{String, String}()
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--png"
            opts["png"] = "true"
        elseif a in ("--out", "--env-dir")
            i < length(args) || error("$a needs a value")
            opts[a[3:end]] = args[i += 1]
        elseif startswith(a, "--")
            error("unknown option $a: the options are --out, --env-dir and --png")
        else
            push!(dirs, a)
        end
        i += 1
    end
    isempty(dirs) && error("give at least one result directory")
    for d in dirs
        isfile(joinpath(d, "metadata.toml")) ||
            error("$(basename(d)) has no metadata.toml: not a result directory")
    end
    return dirs, opts
end
const DIRS, OPTS = plot_args(ARGS)
PaperBench.GPUEnv.activate!("plot"; dir = get(OPTS, "env-dir", nothing))
using CairoMakie

# ---------------------------------------------------------------------------------------
# The rows

const NUMBERS = Set(
    (
        :sites, :cells, :trajectories, :threads, :mcs_per_block, :n_blocks, :ms_per_mcs,
        :ms_per_mcs_q25, :ms_per_mcs_q75, :gattempts_per_s, :ensemble_mcs_per_s,
        :vram_bytes_per_site, :roofline_pct_peak_bw, :value, :value_lo, :value_hi,
    )
)
value_of(k, s) = k in NUMBERS ? something(tryparse(Float64, s), NaN) : s

function load(dirs)
    rows, smoke = Dict{Symbol, Any}[], false
    seen, hosts = Dict{Any, String}(), Dict{Any, String}()
    for d in dirs
        meta = PaperBench.TOML.parsefile(joinpath(d, "metadata.toml"))["module"]
        smoke |= any(m -> m["smoke"], values(meta))
        for (stem, m) in sort!(collect(meta); by = first)
            f = joinpath(d, stem * ".csv")
            isfile(f) || continue
            key = (stem, m["backend"], m["device"])
            haskey(seen, key) && error(
                "$(basename(seen[key])) and $(basename(d)) both hold $stem of the device \
                $(m["device"]) ($(m["backend"])): give one of them"
            )
            seen[key] = d
            for r in PaperBench.read_csv(f)
                x = Dict{Symbol, Any}(k => value_of(k, v) for (k, v) in r)
                # where the row ran, which is not the run's device for a host baseline
                x[:label] = "$(get(LABELS, r[:backend], r[:backend])), $(r[:device])"
                x[:file], x[:dir] = stem, d
                x[:queues] = get(m, "gpu_max_hw_queues", 0)
                # Two GPU runs on one host have the same host baselines: drawn once (`pick`)
                k = (stem, x[:label], x[:panel], x[:case], x[:variant], x[:metric])
                x[:twin] = r[:backend] != m["backend"] && get!(hosts, k, d) != d
                push!(rows, x)
            end
        end
    end
    return rows, smoke
end
const ROWS, IS_SMOKE = load(DIRS)
short(device) = replace(device, r"\((R|TM)\)" => "", r" (w/|with) .*" => "")
device(r) = short(r[:label])
gpu(r) = !startswith(r[:label], "CPU")
# the device with the number type, and with the sweep too
typed(r) = isempty(r[:float_type]) ? device(r) : "$(device(r)), $(r[:float_type])"
engine(r) = join(
    filter(!isempty, [device(r), r[:algorithm], r[:float_type]]), ", "
)
# GPUs first: the panels that show one device take the first
const DEVICES = sort!(unique(r[:label] for r in ROWS); by = d -> startswith(d, "CPU"))

# The color and marker of the `i`-th series `s`: a device, or a device with its number type
# or its sweep, has the same ones in every panel, also where another device has no data
const ENGINES = unique(
    (; engine = engine(r), typed = typed(r), device = device(r)) for d in DEVICES
        for r in ROWS if r[:label] == d && r[:status] in ("ok", "projected") &&
        endswith(r[:algorithm], "CPM") && r[:panel] != "precision"
)
slot(s, i) = something(findfirst(e -> s in values(e), ENGINES), i)
engines() = unique(e.engine for e in ENGINES)
typed_devices(rows) = filter(in(typed.(rows)), unique(e.typed for e in ENGINES))
# "Float64, 1 thread": the threads of the rows of a CPU series, for its legend entry
function with_threads(name, rows, f)
    n = sort!(
        unique(
            Int(r[:threads]) for r in rows if f(r) == name && !gpu(r) &&
                isfinite(r[:threads])
        )
    )
    isempty(n) && return name
    return "$name, $(join(n, " or ")) $(n == [1] ? "thread" : "threads")"
end

drawn(r) = r[:status] in ("ok", "projected") && !r[:twin]
pick(; kw...) = filter(
    r -> drawn(r) && all(r[k] == string(v) || r[k] == v for (k, v) in kw), ROWS
)
timed(; kw...) = filter(r -> isfinite(r[:ms_per_mcs]), pick(; kw...))
metric(name; kw...) = filter(r -> isfinite(r[:value]), pick(; metric = name, kw...))
values_of(rows, k) = unique(r[k] for r in rows)
# the lines of panels side by side: all that one of them has data for
shared_order(row, sets...) = unique(row(r) for rows in sets for r in rows)

# ---------------------------------------------------------------------------------------
# The look

# the categorical colors in their fixed order (validated for color vision deficiency on
# white between neighbors; markers and names carry identity too)
const COLORS = [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
]
const MARKERS =
    [:circle, :rect, :utriangle, :diamond, :dtriangle, :pentagon, :hexagon, :cross]
const STYLES = [:solid, :dash, :dot, :dashdot, :dashdotdot]
const INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
at(v, i) = v[mod1(i, length(v))]
marker_of(i) =
    MarkerElement(; color = at(COLORS, i), marker = at(MARKERS, i), markersize = 7)

set_theme!(
    Theme(;
        fontsize = 9, backgroundcolor = :white, textcolor = INK,
        Axis = (;
            xgridcolor = GRID, ygridcolor = GRID, xgridwidth = 0.75, ygridwidth = 0.75,
            topspinevisible = false, rightspinevisible = false, leftspinecolor = INK2,
            bottomspinecolor = INK2, xtickcolor = INK2, ytickcolor = INK2, titlesize = 9,
            titlefont = :regular, titlealign = :left, xlabelcolor = INK2,
            ylabelcolor = INK2, xtickalign = 0, spinewidth = 0.75, xtickwidth = 0.75,
            ytickwidth = 0.75,
        ),
        Legend = (;
            framevisible = false, labelsize = 8, titlesize = 8, titlefont = :bold,
            patchsize = (16, 8), rowgap = 0, padding = (0, 0, 0, 0), titlehalign = :left,
            gridshalign = :left,
        ),
    )
)

panel_letter!(pos, s) = Label(
    pos[1, 1, TopLeft()], s; font = :bold, fontsize = 13, halign = :left,
    padding = (0, 14, 6, 0)
)
function empty_panel!(pos, title)
    ax = Axis(pos; title)
    hidedecorations!(ax)
    hidespines!(ax)
    text!(ax, 0.5, 0.5; text = "no data", align = (:center, :center), color = INK2)
    limits!(ax, 0, 1, 0, 1)
    return ax
end
pow10(v) = [
    x == 0 ? "1" : rich("10", superscript(string(round(Int, x)))) for x in log10.(v)
]
# Ticks of a logarithmic axis: at most about `most` powers of ten, and 1, 2, 5 when the data
# span less than two decades
function log_ticks(v; most = 6)
    a, b = minimum(v), maximum(v)
    if b / a >= 100
        lo, hi = floor(Int, log10(a)), ceil(Int, log10(b))
        t = 10.0 .^ (lo:max(1, cld(hi - lo, most)):hi)
        return (t, pow10(t))
    end
    # one tick on each side of the data at most
    decades = floor(Int, log10(a)):ceil(Int, log10(b))
    all_t = [m * 10.0^k for k in decades for m in (1, 2, 5)]
    lo = something(findlast(<=(a), all_t), 1)
    hi = something(findfirst(>=(b), all_t), length(all_t))
    t = all_t[lo:hi]
    return (t, [plain(x) for x in t])
end
plain(x) = x >= 1 ? string(round(Int, x)) : string(round(x; sigdigits = 1))

"""
    lines_panel!(pos, rows; x, y, lo, hi, series, style, ...)

Lines with markers on two logarithmic axes: a color and a marker for each `series`, a line
style for each `style`. Bars show `lo` to `hi`. Returns the legend's entries.
"""
function lines_panel!(
        pos, rows; x, y, lo = nothing, hi = nothing, series, style = _ -> "", title = "",
        xlabel = "", ylabel = "", order = unique(series.(rows)),
        styles = unique(style.(rows)), legend = pos[1, 2], names = identity,
        style_names = identity
    )
    rows = filter(r -> isfinite(y(r)) && y(r) > 0 && x(r) > 0, rows)
    isempty(rows) && return empty_panel!(pos[1, 1], title)
    ax = Axis(
        pos[1, 1]; title, xlabel, ylabel, xscale = log10, yscale = log10,
        xticks = log_ticks(x.(rows)), yticks = log_ticks(y.(rows))
    )
    used = String[]
    for (i, s) in enumerate(order), (j, st) in enumerate(styles)
        rs = sort(filter(r -> series(r) == s && style(r) == st, rows); by = x)
        isempty(rs) && continue
        s in used || push!(used, s)
        c, xs, ys = at(COLORS, i), x.(rs), y.(rs)
        if lo !== nothing
            l, h = lo.(rs), hi.(rs)
            ok = isfinite.(l) .& isfinite.(h) .& (l .> 0)
            any(ok) && rangebars!(ax, xs[ok], l[ok], h[ok]; color = c, linewidth = 1)
        end
        lines!(ax, xs, ys; color = c, linewidth = 1.5, linestyle = at(STYLES, j))
        open = [r[:status] == "projected" for r in rs]
        scatter!(
            ax, xs, ys; marker = at(MARKERS, i), markersize = 7, strokewidth = 1,
            color = [o ? :white : Makie.to_color(c) for o in open],
            strokecolor = [o ? Makie.to_color(c) : Makie.to_color(:white) for o in open]
        )
    end
    if legend !== nothing
        el = [
            [
                LineElement(; color = at(COLORS, i), linewidth = 1.5),
                marker_of(i),
            ] for (i, s) in enumerate(order) if s in used
        ]
        st = filter(!isempty, collect(styles))
        labels = String[names(s) for s in order if s in used]
        if length(st) > 1 && style_names !== nothing
            for (j, style_name) in enumerate(styles)
                isempty(style_name) && continue
                l = LineElement(; color = INK2, linewidth = 1.5, linestyle = at(STYLES, j))
                push!(el, [l])
                push!(labels, style_names(style_name))
            end
        end
        Legend(legend, el, labels; tellheight = false, valign = :top)
    end
    return ax
end

"""
    dots_panel!(pos, rows; row, series, x, order = nothing, ...)

A dot for each row on a horizontal axis: a line of the panel for each `row(r)`, a color and
a marker for each `series(r)`, bars from `lo` to `hi`. The lines are `order`, all of them,
also those without data: panels side by side share one set of labels, so they need the same
lines. Without `order` they are the rows that have data.
"""
function dots_panel!(
        pos, rows; row, series, x, lo = nothing, hi = nothing, title = "", xlabel = "",
        order = nothing, sorder = unique(series.(rows)), log = true,
        ref = nothing, xlim = nothing, most_ticks = 6, row_names = identity,
        legend = pos[1, 2], names = identity, labels = true, below = false
    )
    rows = filter(r -> isfinite(x(r)) && (!log || x(r) > 0), rows)
    if isempty(rows)
        ax = empty_panel!(pos[1, 1], title)
        # the panels beside this one count on its labels
        if labels && order !== nothing && !isempty(order)
            n = length(order)
            ylims!(ax, n + 0.6, 0.4)
            ax.yticks = (1:n, row_names.(order))
            ax.yticklabelsvisible = true
        end
        return ax
    end
    order = something(order, unique(row.(rows)))
    n = length(order)
    wide = log && maximum(x.(rows)) / minimum(x.(rows)) > 2
    ticks = wide ? (; xticks = log_ticks(x.(rows); most = most_ticks)) :
        (; xticks = WilkinsonTicks(4))
    ax = Axis(
        pos[1, 1]; title, xlabel, xscale = log ? log10 : identity,
        yticks = (1:n, labels ? row_names.(order) : fill("", n)), yreversed = true,
        ygridvisible = true, yticksvisible = false, leftspinevisible = false, ticks...
    )
    ylims!(ax, n + 0.6, 0.4)
    xlim === nothing || xlims!(ax, xlim...)
    ref === nothing || vlines!(ax, ref; color = INK2, linewidth = 1, linestyle = :dash)
    m = length(sorder)
    for (i, s) in enumerate(sorder)
        rs = filter(r -> series(r) == s, rows)
        isempty(rs) && continue
        d = m == 1 ? 0.0 : 0.5 * ((i - 1) / (m - 1) - 0.5)
        ys = [findfirst(==(row(r)), order) + d for r in rs]
        k = slot(s, i)
        c = at(COLORS, k)
        if lo !== nothing
            l, h = lo.(rs), hi.(rs)
            ok = isfinite.(l) .& isfinite.(h) .& (.!log .| (l .> 0))
            any(ok) && rangebars!(
                ax, ys[ok], l[ok], h[ok]; color = c, linewidth = 1.2, direction = :x
            )
        end
        open = [r[:status] == "projected" for r in rs]
        scatter!(
            ax, x.(rs), ys; marker = at(MARKERS, k), markersize = 7, strokewidth = 1,
            color = [o ? :white : Makie.to_color(c) for o in open],
            strokecolor = [o ? Makie.to_color(c) : Makie.to_color(:white) for o in open]
        )
    end
    if m > 1 && legend !== nothing
        Legend(
            legend, [marker_of(slot(s, i)) for (i, s) in enumerate(sorder)],
            names.(string.(sorder)); tellheight = below, tellwidth = !below,
            valign = :top
        )
    end
    return ax
end

ms(r) = r[:ms_per_mcs]
q25(r) = r[:ms_per_mcs_q25]
q75(r) = r[:ms_per_mcs_q75]
val(r) = r[:value]
vlo(r) = r[:value_lo]
vhi(r) = r[:value_hi]
case_name(r) = replace(r[:case], '_' => ' ')
# the rows of the first GPU with data, else of the CPU's checkerboard
function first_device(rows)
    for d in DEVICES
        rs = filter(r -> r[:label] == d, rows)
        isempty(rs) || return rs
    end
    return rows
end

function save_figure(fig, name, out)
    IS_SMOKE && Label(
        fig[0, 1:max(1, size(fig.layout)[2])], "smoke run, not a measurement"; color = INK2,
        font = :italic, halign = :right, tellwidth = false
    )
    mkpath(out)
    for ext in (haskey(OPTS, "png") ? ("pdf", "svg", "png") : ("pdf", "svg"))
        kw = ext == "png" ? (; px_per_unit = 3) : (;)
        save(joinpath(out, "$name.$ext"), fig; kw...)
    end
    println("wrote ", name)
    return fig
end

# ---------------------------------------------------------------------------------------
# Figure 4

# A model of the atlas with the marks of its start and of the length of its full run
const LENGTH_MARKS = Dict("reproduction" => "†", "pilot" => "‡", "example" => "‡")
function atlas_name(model; lengths = false)
    basis(m) = unique(r[:basis] for r in m if !isempty(r[:basis]))
    name = "synthetic" in basis(pick(; panel = "atlas", model)) ? "$model*" : model
    lengths || return name
    full = basis(metric("full_run_h"; panel = "atlas", model))
    return name * join(get(LENGTH_MARKS, b, "") for b in full)
end

model_name(r) = isempty(r[:variant]) ? r[:model] : "$(r[:model]), $(r[:variant])"

function figure4(out)
    fig = Figure(; size = (760, 1000))
    a = fig[1, 1:2] = GridLayout()
    # every GPU, and of the CPU the sequential sweep
    sweeps = filter(
        r -> gpu(r) || r[:algorithm] == "SequentialCPM",
        filter(r -> r[:panel] in ("2d", "3d"), timed(; figure = "4A"))
    )
    es = filter(in(engine.(sweeps)), engines())
    for (j, p, title) in ((1, "2d", "2D lattices"), (2, "3d", "3D lattices"))
        lines_panel!(
            GridLayout(a[1, j]), filter(r -> r[:panel] == p, sweeps); x = r -> r[:sites],
            y = ms, lo = q25, hi = q75, series = model_name, style = engine, styles = es,
            title, xlabel = "Lattice sites", ylabel = j == 1 ? "ms per MCS" : "",
            style_names = nothing
        )
    end
    isempty(es) || row_legend!(
        a[2, 1:2],
        [
            LineElement(; color = INK2, linewidth = 1.5, linestyle = at(STYLES, j))
                for j in eachindex(es)
        ],
        [with_threads(e, sweeps, engine) for e in es]
    )
    panel_letter!(a, "A")

    b = fig[2, 1:2] = GridLayout()
    all_b = filter(
        r -> r[:panel] in ("batched", "threads", "cpu") &&
            r[:algorithm] == "CheckerboardCPM" && r[:file] == "02_ensemble_batched",
        timed(; figure = "4B")
    )
    rows = first_device(all_b)
    where_ = isempty(rows) ? "" : ", $(with_threads(typed(first(rows)), rows, typed))"
    for (j, class) in enumerate(("fused", "per-phase"))
        rs = filter(r -> r[:variant] == class, rows)
        lines_panel!(
            GridLayout(b[1, j]), rs; x = r -> r[:trajectories],
            y = r -> r[:ensemble_mcs_per_s],
            series = r -> r[:case], style = r -> r[:ensemble],
            title = (class == "fused" ? "At most" : "More than") * " 1024 blocks" *
                (j == 1 ? where_ : ""),
            xlabel = "Trajectories",
            ylabel = j == 1 ? "MCS per second, all trajectories" : ""
        )
    end
    panel_letter!(b, "B")

    c = fig[3, 1] = GridLayout()
    atlas = timed(; figure = "4C")
    dots_panel!(
        c, atlas; row = r -> r[:model], row_names = atlas_name, series = engine, x = ms,
        lo = q25, hi = q75, sorder = filter(in(engine.(atlas)), engines()),
        title = "Models at published size (* synthetic start)", xlabel = "ms per MCS",
        legend = c[2, 1], below = true, names = e -> with_threads(e, atlas, engine)
    )
    panel_letter!(c, "C")

    d = fig[3, 2] = GridLayout()
    w = first_device(timed(; figure = "4D", panel = "waterfall"))
    base = Dict(r[:case] => ms(r) for r in w if r[:variant] == "per phase")
    w = filter(r -> haskey(base, r[:case]), w)
    # per trajectory, so that a batch compares with a single run
    speedup(r) = base[r[:case]] * r[:trajectories] / ms(r)
    dots_panel!(
        GridLayout(d[1, 1]), w; row = r -> r[:model], series = r -> r[:variant],
        x = speedup, title = "Speed per trajectory, one launch per phase = 1",
        xlabel = "Speedup", ref = 1, sorder = ["per phase", "fused MCS", "batched"]
    )
    lines_panel!(
        GridLayout(d[2, 1]), first_device(metric("scan_wall_s"; panel = "remake"));
        x = r -> r[:trajectories], y = val, lo = vlo, hi = vhi, series = r -> r[:variant],
        title = "A scan of N parameter points (open: projected)", xlabel = "Points N",
        ylabel = "Seconds"
    )
    panel_letter!(d, "D")
    rowsize!(fig.layout, 3, Relative(0.46))
    return save_figure(fig, "figure4", out)
end

# ---------------------------------------------------------------------------------------
# Figure 5

function figure5(out)
    fig = Figure(; size = (760, 760))
    a = fig[1, 1:2] = GridLayout()
    rows = metric("half_time_ratio"; panel = "relaxation")
    tds = typed_devices(rows)
    for (j, d) in enumerate(("2D", "3D"))
        case, title = "droplets_$d", "Relaxation of droplets, $d"
        dots_panel!(
            a[1, j], filter(r -> r[:case] == case, rows); row = r -> r[:variant],
            series = typed, sorder = tds, x = val, lo = vlo, hi = vhi, log = false,
            ref = 1, title, xlabel = "Half time relative to SequentialCPM", legend = nothing
        )
    end
    device_legend!(a[2, 1:2], rows, typed)
    left_out = lost_runs()
    isempty(left_out) || Label(
        a[3, 1:2], left_out; fontsize = 7, color = INK2, halign = :left, tellwidth = false,
        justification = :left, word_wrap = true
    )
    panel_letter!(a, "A")

    b = fig[2, 1:2] = GridLayout()
    race = first_device(filter(r -> r[:variant] != "seq2", pick(; panel = "race")))
    # the stiffest cell that was run (λ = 10 after λ = 1)
    case = isempty(race) ? "" : last(sort(values_of(race, :case)))
    race = filter(r -> r[:case] == case, race)
    # the control of the same run, which ran on the host
    control = filter(
        r -> !isempty(race) && r[:dir] == first(race)[:dir] && r[:panel] == "race" &&
            r[:case] == case && r[:variant] == "seq2" && r[:metric] == "boundary_ratio" &&
            r[:status] == "ok", ROWS
    )
    pareto!(b[1, 1], race, control)
    pairs = first_device(metric("equal_pairs"; panel = "control"))
    dots_panel!(
        GridLayout(b[1, 2]), pairs; row = r -> r[:variant], series = r -> r[:case],
        x = r -> 100 * r[:value] / r[:trajectories], log = false,
        title = "Two runs of one seed end equal", xlabel = "Equal pairs (%)",
        xlim = (-5, 105)
    )
    colsize!(b, 1, Relative(0.5))
    panel_letter!(b, "B")

    c = fig[3, 1:2] = GridLayout()
    names = ("volume_ratio", "surface_ratio", "accepted_ratio")
    sets = map(m -> metric(m; panel = "global"), names)
    order = shared_order(r -> r[:variant], sets...)
    tds = typed_devices(reduce(vcat, sets))
    titles = ("Mean cell volume", "Boundary", "Accepted copies")
    for (j, (set, title)) in enumerate(zip(sets, titles))
        dots_panel!(
            c[1, j], set; row = r -> r[:variant], order, series = typed, sorder = tds,
            x = val, lo = vlo, hi = vhi, log = false, ref = 1, title,
            xlabel = "Relative to Global(), sequential", legend = nothing, labels = j == 1
        )
    end
    device_legend!(c[2, 1:3], reduce(vcat, sets), typed)
    panel_letter!(c, "C")
    return save_figure(fig, "figure5", out)
end

# The arms of 5A of which some runs did not reach half of their elongation: they have no
# half time, so the arm's mean leaves its slowest runs out
function lost_runs()
    out = String[]
    for r in ROWS
        r[:panel] == "relaxation" && r[:metric] == "half_time" && !r[:twin] || continue
        r[:status] in ("ok", "failed") || continue
        n = isfinite(r[:n_blocks]) ? Int(r[:n_blocks]) : 0
        R = Int(r[:trajectories])
        n < R && push!(
            out, "$(last(split(r[:case], '_'))) $(r[:variant]) ($(typed(r))): " *
                "$(R - n) of $R"
        )
    end
    isempty(out) && return ""
    return "Runs that did not reach half of their elongation, left out: $(join(out, "; "))"
end

function device_legend!(pos, rows, f = device; width = WIDE)
    ds = filter(in(f.(rows)), unique([typed_devices(rows); f.(rows)]))
    length(ds) > 1 && row_legend!(
        pos, [marker_of(slot(d, i)) for (i, d) in enumerate(ds)], ds; width
    )
    return nothing
end

# A legend below panels: one row, or as many as its entries need to stay within `width`.
# (A legend is not cut to its cell, so a long row runs over the edge of the figure)
const WIDE = 600
function row_legend!(pos, entries, labels; width = WIDE)
    l = Legend(pos, entries, labels; orientation = :horizontal, tellwidth = false)
    while l.layoutobservables.autosize[][1] > width && l.nbanks[] < length(labels)
        l.nbanks[] += 1
    end
    return l
end

# The bias of the stiff cell's boundary against the time per MCS, one dot per arm
function pareto!(pos, rows, control)
    stiffness = isempty(rows) ? "" : ", λ = " * last(split(first(rows)[:case], 'λ'))
    title = "Stiff cell$stiffness: bias against cost"
    t = Dict(r[:variant] => r for r in rows if isfinite(ms(r)))
    e = Dict(r[:variant] => r for r in rows if r[:metric] == "boundary_ratio")
    all_arms = ("live", "region 3", "split", "claims")
    arms = [v for v in all_arms if haskey(t, v) && haskey(e, v)]
    isempty(arms) && return empty_panel!(pos, title)
    ax = Axis(
        pos[1, 1]; title, xlabel = "ms per MCS", ylabel = "Boundary bias (%)",
        xscale = log10,
        xticks = WilkinsonTicks(4)
    )
    pct(x) = 100 * (x - 1)
    hlines!(ax, 0; color = INK2, linewidth = 1, linestyle = :dash)
    if !isempty(control)
        r = first(control)
        hspan!(ax, pct(vlo(r)), pct(vhi(r)); color = (INK2, 0.12))
    end
    xs = [ms(t[v]) for v in arms]
    for (i, v) in enumerate(arms)
        c = at(COLORS, i)
        y, lo, hi = pct(val(e[v])), pct(vlo(e[v])), pct(vhi(e[v]))
        rangebars!(ax, [xs[i]], [lo], [hi]; color = c, linewidth = 1.2)
        rangebars!(ax, [y], [q25(t[v])], [q75(t[v])]; color = c, direction = :x)
        scatter!(ax, xs[i], y; color = c, marker = at(MARKERS, i), markersize = 9)
    end
    names = [v in ("split", "claims") ? "$v (prototype)" : v for v in arms]
    Legend(
        pos[2, 1], [marker_of(i) for i in eachindex(arms)], names;
        orientation = :horizontal, tellwidth = false
    )
    xlims!(ax, minimum(xs) / 1.3, maximum(xs) * 1.3)
    ys = [pct(f(e[v])) for v in arms for f in (vlo, vhi)]
    pad = 0.18 * max(maximum(ys) - minimum(ys), 1)
    ylims!(ax, min(minimum(ys), 0) - pad, max(maximum(ys), 0) + pad)
    return ax
end

# ---------------------------------------------------------------------------------------
# The supplementary figures

function figure_s1(out)
    fig = Figure(; size = (900, 520))
    atlas = timed(; figure = "4C")
    peak = metric("peak_device_bytes"; panel = "atlas")
    full = metric("full_run_h"; panel = "atlas")
    order = shared_order(r -> r[:model], atlas, peak, full)
    ss = filter(in(engine.(atlas)), engines())
    kw = (;
        row = r -> r[:model], row_names = m -> atlas_name(m; lengths = true),
        series = engine, order, sorder = ss, legend = nothing,
    )
    panels = (
        (atlas, r -> r[:gattempts_per_s], "Throughput", "10⁹ attempts per second"),
        (atlas, r -> r[:vram_bytes_per_site], "State and scratch", "Bytes per site"),
        (peak, r -> val(r) / 1.0e6, "Peak device memory", "MB"),
        (full, val, "Full run (projected)", "Hours"),
    )
    for (j, (rows, x, title, xlabel)) in enumerate(panels)
        dots_panel!(fig[1, j], rows; kw..., x, title, xlabel, labels = j == 1)
    end
    length(ss) > 1 && row_legend!(
        fig[2, 1:4], [marker_of(slot(s, i)) for (i, s) in enumerate(ss)],
        [with_threads(s, atlas, engine) for s in ss]
    )
    Label(
        fig[3, 1:4], "* synthetic start, no published length.  The full run has the length \
        of the paper's run, of our reproduction (†), or of a pilot or example (‡)";
        fontsize = 8, color = INK2, tellwidth = false
    )
    unread = no_peak()
    isempty(unread) || Label(
        fig[4, 1:4], unread; fontsize = 8, color = INK2, tellwidth = false, word_wrap = true
    )
    return save_figure(fig, "figureS1", out)
end

# The models that ran but have no valid peak memory. (Older results say 0 and `ok`)
function no_peak()
    rs = filter(
        r -> r[:metric] == "peak_device_bytes" && !r[:twin] && !(r[:value] > 0) &&
            r[:status] in ("ok", "not_available"), ROWS
    )
    isempty(rs) && return ""
    per = [
        "$(join(unique(r[:model] for r in rs if device(r) == d), ", ")) ($d)"
            for d in unique(device.(rs))
    ]
    return "No valid reading of the peak device memory: $(join(per, "; "))"
end

function figure_s2(out)
    fig = Figure(; size = (760, 760))
    a = fig[1, 1:2] = GridLayout()
    big(rows) = isempty(rows) ? rows :
        filter(r -> r[:sites] == maximum(q -> q[:sites], rows), rows)
    pde = timed(; figure = "S2", panel = "pde")
    size_of(rows) = isempty(rows) ? "" : " ($(first(rows)[:dims]) sites)"
    dots_panel!(
        a[1, 1], big(pde); row = r -> r[:variant], series = device, x = ms, lo = q25,
        hi = q75, title = "One window of a stiff field$(size_of(big(pde)))", xlabel = "ms",
        legend = nothing
    )
    dots_panel!(
        a[1, 2], metric("rel_error"; figure = "S2"); row = r -> r[:variant],
        series = device, x = val, title = "Error after one window",
        xlabel = "Relative 2-norm", legend = nothing
    )
    panel_letter!(a, "A")
    b = fig[2, 1:2] = GridLayout()
    synthetic(r) = startswith(r[:case], r"cells|binding")
    name(r) = synthetic(r) ? r[:variant] : "$(r[:model]), $(r[:variant])"
    for (j, p, title) in
        ((1, "cell", "Dynamics in each cell"), (2, "site", "One ODE per site"))
        rows = timed(; figure = "S2", panel = p)
        sides = unique(r[:dims] for r in rows if synthetic(r))
        keep = isempty(sides) ? "" : last(sides)
        rows = filter(r -> r[:dims] == keep || !synthetic(r), rows)
        dots_panel!(
            b[1, j], rows; row = name, series = device, x = ms, lo = q25, hi = q75,
            title = isempty(keep) ? title : "$title ($keep sites)", xlabel = "ms per MCS",
            legend = nothing
        )
    end
    panel_letter!(b, "B")
    device_legend!(fig[3, 1:2], pde)
    return save_figure(fig, "figureS2", out)
end

function figure_s3(out)
    fig = Figure(; size = (760, 620))
    for (i, p, title) in ((1, "solo", "One run"), (2, "batch", "Ensemble"))
        # both panels show one device
        both = first_device(pick(; figure = "S3", panel = p))
        named(m) = filter(r -> r[:metric] == m && isfinite(r[:value]), both)
        o, b = named("overhead_pct"), named("bytes_per_frame")
        order = shared_order(r -> r[:variant], o, b)
        cases = shared_order(case_name, o, b)
        every = isempty(o) ? "a frame every 10 MCS" : first(o)[:note]
        g = fig[i, 1:2] = GridLayout()
        where_ = isempty(o) ? "" : ", $(device(first(o)))"
        dots_panel!(
            g[1, 1], o; row = r -> r[:variant], order, series = case_name, sorder = cases,
            x = val, log = false, ref = 0, title = "$title, $every$where_",
            xlabel = "Added time (%)",
            legend = nothing
        )
        dots_panel!(
            g[1, 2], b; row = r -> r[:variant], order, series = case_name, sorder = cases,
            x = val,
            title = "On disk", xlabel = "Bytes per frame", legend = g[1, 3], labels = false
        )
        panel_letter!(g, i == 1 ? "A" : "B")
    end
    c = fig[3, 1] = GridLayout()
    dots_panel!(
        c, first_device(metric("checkpoint_ms"; figure = "S3")); row = r -> r[:variant],
        series = case_name, x = val, lo = vlo, hi = vhi, title = "Checkpoints",
        xlabel = "ms"
    )
    panel_letter!(c, "C")
    d = fig[3, 2] = GridLayout()
    rows = metric("overhead_pct"; figure = "S3")
    filter!(r -> r[:panel] in ("tables", "pinned"), rows)
    dots_panel!(
        d, rows; row = r -> r[:variant], series = device, x = val, log = false, ref = 0,
        title = "Tables and frame buffers", xlabel = "Added time (%)"
    )
    panel_letter!(d, "D")
    return save_figure(fig, "figureS3", out)
end

# The throughput on 8 hardware queues over that on 4, for each device and case, at the
# largest number of trajectories that both passes have
function queue_gain(rows)
    out = Dict{Symbol, Any}[]
    for key in unique((r[:label], r[:case]) for r in rows)
        speed(n) = Dict(
            r[:trajectories] => r[:ensemble_mcs_per_s] for r in rows
                if (r[:label], r[:case]) == key && r[:queues] == n
        )
        a, b = speed(8), speed(4)
        both = intersect(keys(a), keys(b))
        isempty(both) && continue
        R = maximum(both)
        push!(
            out, Dict{Symbol, Any}(
                :label => key[1], :case => key[2], :status => "ok", :value => a[R] / b[R]
            )
        )
    end
    return out
end

function figure_s4(out)
    fig = Figure(; size = (760, 690))
    a = fig[1, 1] = GridLayout()
    dots_panel!(
        a, metric("speedup"; panel = "skip_interior");
        row = case_name, series = device, x = val, ref = 1,
        log = false,
        title = "SequentialCPM(; skip_interior = true)", xlabel = "Speedup"
    )
    panel_letter!(a, "A")
    b = fig[1, 2] = GridLayout()
    q = filter(r -> r[:queues] in (4, 8), timed(; figure = "4B", panel = "threads"))
    dots_panel!(
        b, queue_gain(q); row = r -> r[:case], series = device, x = val, ref = 1,
        log = false, title = "EnsembleThreads, 8 against 4 hardware queues",
        xlabel = "Speedup at the most trajectories"
    )
    panel_letter!(b, "B")
    c = fig[2, 1] = GridLayout()
    t = pick(; panel = "ttfx")
    filter!(r -> startswith(r[:metric], "ttfx_") && isfinite(r[:value]), t)
    dots_panel!(
        c, t; row = r -> replace(r[:variant], '_' => ' '), series = device, x = val,
        lo = vlo, hi = vhi, title = "A fresh process", xlabel = "Seconds", most_ticks = 3
    )
    panel_letter!(c, "C")
    d = fig[2, 2] = GridLayout()
    p = timed(; panel = "precision")
    dots_panel!(
        GridLayout(d[1, 1]), p; row = r -> r[:variant], series = device, x = ms,
        lo = q25, hi = q75, title = "Number type", xlabel = "ms per MCS", legend = nothing
    )
    e = metric("rel_error"; panel = "precision")
    dots_panel!(
        GridLayout(d[2, 1]), e; row = r -> "$(r[:variant]), $(r[:dims])",
        series = device, x = r -> max(val(r), 1.0e-9), title = "Error of a population mean",
        xlabel = "Relative error (floor 10⁻⁹)", legend = nothing
    )
    device_legend!(d[3, 1], [p; e]; width = 300)
    rowsize!(fig.layout, 2, Auto(1.5))      # two panels and a legend
    panel_letter!(d, "D")
    # two panels that only some machines have
    compiler = timed(; panel = "cuda")
    several = timed(; panel = "devices")
    isempty(compiler) && isempty(several) && return save_figure(fig, "figureS4", out)
    resize!(fig, 760, 940)
    e = fig[3, 1] = GridLayout()
    dots_panel!(
        e, compiler; row = r -> r[:model], series = r -> r[:variant], x = ms, lo = q25,
        hi = q75, title = "Options of the CUDA compiler", xlabel = "ms per MCS",
        legend = e[2, 1], below = true
    )
    panel_letter!(e, "E")
    f = fig[3, 2] = GridLayout()
    dots_panel!(
        f, several; row = case_name, series = r -> r[:variant],
        x = r -> r[:ensemble_mcs_per_s], title = "EnsembleBatched on several devices",
        xlabel = "MCS per second, all trajectories", legend = f[2, 1], below = true
    )
    panel_letter!(f, "F")
    return save_figure(fig, "figureS4", out)
end

const OUT = abspath(expanduser(get(OPTS, "out", joinpath(first(DIRS), "figures"))))
if abspath(PROGRAM_FILE) == @__FILE__
    for f in (figure4, figure5, figure_s1, figure_s2, figure_s3, figure_s4)
        f(OUT)
    end
end
