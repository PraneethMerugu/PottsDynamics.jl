# Shared by the tests of `SeifertVesicle` on the CPU and on the device: the run of the page
# (a warm start at T = 4.5, then the measured run) for a problem and its start.

const SEIFERT_ALG = SequentialCPM(; skip_interior = true)

"The operating point `op` with the entries of `new` in place of its own."
function with_entries(op, new...)
    names = [first(n) for n in new]
    return [filter(p -> !any(n -> isequal(n, first(p)), names), op); new...]
end

"The saved states from MCS `from` to `to` at the temperature `T`, after a warm start."
function seifert_run(sys, op; T, seed, from, to, every = 250, warm = 3000)
    start = PottsProblem(sys, with_entries(op, :T => 4.5), (0, warm); seed)
    u = solve(start, SEIFERT_ALG; save_everystep = false).u[end]
    prob = PottsProblem(
        sys, with_entries(op, ownership => Array(ownership(u)), :T => T), (0, to);
        seed = seed + 100
    )
    return solve(prob, SEIFERT_ALG; saveat = from:every:to, save_start = false)
end

"The slope of `log(P)` against `log(k)`."
function loglog_slope(k, P)
    x, y = log.(k), log.(P)
    mx, my = sum(x) / length(x), sum(y) / length(y)
    return sum((x .- mx) .* (y .- my)) / sum(abs2, x .- mx)
end
