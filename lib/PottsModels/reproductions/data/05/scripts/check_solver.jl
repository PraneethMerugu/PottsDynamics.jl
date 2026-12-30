# The error of the field solver of `run.jl`: the first 20 MCS of a baseline run, against a
# solve to a relative residual of 1e-9. It prints the largest difference in V, in pg, and
# whether the two runs hold the same cells.
#
#   julia -t 1 --project=lib/PottsModels/test <this file>
using PottsDynamics, PottsModels
fast = BackwardEuler(;
    linsolve = LatticeMultigrid(; cycle = (1, 1), cycles = 1),
    nlsolve = LatticeNewton(; max_iter = 1, check_div = false)
)
tight = BackwardEuler(; linsolve = LatticePCG(; maxiters = 40, reltol = 1.0e-9))
ends = map((fast, tight)) do field_solver
    prob = PottsProblem(
        Bauer2009(; name = :bauer), bauer2009_state(), (0, 20); seed = 1, capacity = 256,
        field_solver
    )
    solve(prob, SequentialCPM(; skip_interior = true); save_everystep = false)
end
println("largest error of V: ", maximum(abs, ends[1][:V][end] .- ends[2][:V][end]), " pg")
println("change of V in 20 MCS: ", maximum(abs, ends[2][:V][end] .- ends[2][:V][1]), " pg")
println("same cells: ", ends[1].u[end].ownership == ends[2].u[end].ownership)
