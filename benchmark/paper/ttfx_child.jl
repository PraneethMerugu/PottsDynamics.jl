# A fresh process that times its own first run, for module 06:
#
#     julia ttfx_child.jl <backend> <overlay directory> <hardware queues>
#
# It prints one line `name seconds` for each step.
include("GPUEnv.jl")
const BACKEND, ENVDIR, QUEUES = ARGS[1], ARGS[2], parse(Int, ARGS[3])
empty!(LOAD_PATH)
append!(LOAD_PATH, GPUEnv.LOAD)
report(name, t) = println(name, ' ', t)

t0 = time_ns()
using PottsDynamics, PottsModels
const PKG = BACKEND == "cpu" ? nothing : GPUEnv.load_backend!(
        BACKEND; hw_queues = QUEUES, override = true
    )
report("using", (time_ns() - t0) * 1.0e-9)

const CP = PottsDynamics.CorePotts
const KW = PKG === nothing ? (;) : (; backend = GPUEnv.backend_object(BACKEND, PKG))
const T = PKG === nothing ? Float64 : Float32
problem() = PottsProblem(
    GranerGlazier(; name = :sorting),
    let (σ, k) = graner_glazier_state(1)
        [ownership => σ, kind => k]
    end,
    (0, 10); T, seed = 1
)
run!(prob) = CP.solve(prob, CP.CheckerboardCPM(); save_everystep = false, KW...)
report("problem", @elapsed prob = problem())
report("first_solve", @elapsed run!(prob))
report("second_solve", @elapsed run!(prob))
report("second_problem", @elapsed problem())
