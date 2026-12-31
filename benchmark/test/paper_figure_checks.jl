# Run by `paper_suite_tests.jl` in a process of its own, for it needs the packages of the
# overlay `plot`. `<dir>` holds the atlas of a run on "Fake GPU" with gaps, and the rows of
# `paper_row_checks.jl`:
#
#     julia benchmark/test/paper_figure_checks.jl <dir>
#
# The figures: panels side by side have the same lines, and a host baseline is no GPU.
using Test
const DIR = only(ARGS)
const PAPER_DIR = joinpath(@__DIR__, "..", "paper")

empty!(ARGS)
append!(ARGS, [DIR, "--out", joinpath(DIR, "figures")])
include(joinpath(PAPER_DIR, "08_plot_paper_figures.jl"))

axes_of(fig) = filter(x -> x isa Axis, fig.content)
titled(fig, t) = only(filter(a -> startswith(a.title[], t), axes_of(fig)))
labels_of(ax) = String.(ax.yticks[][2])
# the lines on which an axis has dots. (Two series lie 0.25 beside their line)
lines_of(ax) = sort!(
    unique(
        round(Int, p[2]) for s in ax.scene.plots if s isa Makie.Scatter
            for p in s[1][]
    )
)
legend_labels(fig) = String[
    e.label[] for l in fig.content if l isa Legend
        for (_, es) in l.entrygroups[] for e in es
]

@testset "the lines of panels side by side" begin
    fig = figure_s1(OUT)
    first_, bytes, peak, full = titled.(
        Ref(fig), ("Throughput", "State and scratch", "Peak device", "Full run")
    )
    @test startswith.(labels_of(first_), ["A", "B", "C", "D"]) == trues(4)
    @test lines_of(first_) == lines_of(bytes) == [1, 2, 3]
    @test lines_of(peak) == [1, 2]
    @test lines_of(full) == [1, 3, 4]       # C and D stay beside their own names
    for ax in (bytes, peak, full)
        @test length(ax.yticks[][1]) == 4 && all(isempty, labels_of(ax))
        @test ax.limits[] == first_.limits[] || ax.limits[][2] == first_.limits[][2]
    end

    fig = figure5(OUT)
    v, s, a = titled.(Ref(fig), ("Mean cell volume", "Boundary", "Accepted copies"))
    names = labels_of(v)
    @test Set(names) == Set(["Global()", "Local()", "Simple()", "no rule"])
    at_(ax) = Set(names[lines_of(ax)])
    @test at_(v) == Set(["Global()", "Local()", "no rule"])
    @test at_(s) == Set(names)
    @test at_(a) == Set(["Global()", "no rule"])
end

@testset "a host baseline is no GPU point" begin
    fig = figure5(OUT)
    said = legend_labels(fig)
    @test any(l -> startswith(l, "ROCm, Fake GPU"), said)
    @test any(l -> startswith(l, "CPU, "), said)
    ax = titled(fig, "Relaxation of droplets, 2D")
    dots = [
        (names = labels_of(ax)[round(Int, p[2])], marker = s.marker[])
            for s in ax.scene.plots if s isa Makie.Scatter for p in s[1][]
    ]
    host = only(d for d in dots if d.names == "seq2")
    @test all(d -> d.marker != host.marker, filter(d -> d.names != "seq2", dots))
    # the runs without a half time are in the figure
    texts = [String(l.text[]) for l in fig.content if l isa Label]
    @test any(contains("region 3 (ROCm, Fake GPU, Float32): 3 of 8"), texts)
end
println("all figure checks passed")
