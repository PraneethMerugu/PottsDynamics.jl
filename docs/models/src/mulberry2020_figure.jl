# The record figure of docs/models/mulberry2020.jl (its `<<figure>>`): the layer order over
# time in the committed ensembles, with the rate equations and with the jump twin.
using Statistics: mean, std

record_dir = pkgdir(PottsModels, "reproductions", "data", "S1")
lines_of(file) = split.(readlines(joinpath(record_dir, file)), '\t')
table = lines_of("ensembles.tsv")
record = [Dict(zip(table[1], row)) for row in table[2:end]]
time_units = sort(unique(parse(Int, r["mcs"]) for r in record)) ./ 1000
## the values of one measure at each time, over the runs of one arm
function series(measure, circuit, arm)
    rows = [r for r in record if r["circuit"] == circuit && r["arm"] == arm]
    return map(time_units) do t
        values = [r[measure] for r in rows if parse(Int, r["mcs"]) == round(Int, 1000t)]
        [parse(Float64, v) for v in values if v != "missing"]
    end
end
arms = [
    "ode" => ("rate equations", :royalblue4),
    "ssa" => ("jumps, Ω = 1", :darkorange),
    "ssa_noisy" => ("jumps, Ω = 0.1", :firebrick),
    "no_adhesion" => ("control: s_E = 0", :gray50),
]
titles = [
    "two_layer" => "two layers", "three_layer" => "three layers",
    "single_genotype" => "one genotype",
]
fig = Figure(size = (900, 330))
for (j, (circuit, title)) in enumerate(titles)
    ax = Axis(
        fig[1, j]; title, xlabel = "time (1000 MCS)", limits = (nothing, (0, 1.02)),
        ylabel = j == 1 ? "layer order" : ""
    )
    hlines!(ax, 0.5; color = :gray70, linestyle = :dash)
    for (arm, (label, color)) in arms
        y = series("layer_order", circuit, arm)
        kept = findall(!isempty, y)
        isempty(kept) && continue
        m = mean.(y[kept])
        ## 95 % intervals; 2.13 is the t quantile of 16 runs
        e = [length(v) > 1 ? 2.13 * std(v) / sqrt(length(v)) : 0.0 for v in y[kept]]
        band!(ax, time_units[kept], m .- e, m .+ e; color = (color, 0.2))
        lines!(ax, time_units[kept], m; color, linewidth = 2, label)
    end
    j == 1 && Legend(fig[1, 4], ax)
end
fig
