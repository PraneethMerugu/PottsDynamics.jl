# Two estimates of the steady lactate in a spheroid, made before any spheroid run. Lengths
# are in μm, times in hours and concentrations in mM.
#
# 1. `lactate_bound`: with the uptake law of the Appendix, the lactate made from the oxygen
#    and glucose that diffuse in cannot exceed this value, at any size of the spheroid.
# 2. `center_lactate`: the value at the center of a ball with a rim of proliferating cells
#    (`shell` wide) and quiescent cells inside, by finite volumes on `n` spherical shells.
#
# The factor `f` of `center_lactate` multiplies every rate. The lactate rates alone enter
# linearly, so `lactate_factor` is 8 mM over the center value at the paper's onset diameter.
function lactate_bound(o2, glucose; b_P = 216.0)
    from_oxygen = max(240 / 108, 110 / 50) / 2 * 5.94e6 * (o2 - 0.02)
    from_glucose = max(240 / b_P, 110 / 80) / 2 * 1.52e5 * (glucose - 0.06)
    return (from_oxygen + from_glucose) / 2.124e5
end
function center_lactate(f, R; shell = 25.0, b_P = 216.0, o2 = 0.08, glc = 5.5, n = 400)
    h = R / n
    r = [(i - 0.5) * h for i in 1:n]
    P = r .> R - shell
    # D ∇²u − k u + s = 0 inside, u(R) = u_M, by the Thomas algorithm
    function steady(D, k, s, uM)
        up = [((i * h) / r[i])^2 * D / h^2 for i in 1:n]
        dn = [(((i - 1) * h) / r[i])^2 * D / h^2 for i in 1:n]
        dg, b = -(up .+ dn) .- k, -s
        dg[n] -= up[n]                       # the ghost value 2 u_M − u at the surface
        b[n] -= 2up[n] * uM
        for i in 2:n
            w = dn[i] / dg[i - 1]
            dg[i] -= w * up[i - 1]
            b[i] -= w * b[i - 1]
        end
        u = zeros(n)
        u[n] = b[n] / dg[n]
        for i in (n - 1):-1:1
            u[i] = (b[i] - up[i] * u[i + 1]) / dg[i]
        end
        return u
    end
    O = steady(5.94e6, f .* ifelse.(P, 108.0, 50.0) ./ 0.26, zeros(n), o2 - 0.02)
    G = steady(1.52e5, f .* ifelse.(P, b_P, 80.0) ./ 5.44, zeros(n), glc - 0.06)
    q = f .* ifelse.(P, 240.0, 110.0) .* (O ./ 0.26 .+ G ./ 5.44) ./ 2
    return steady(2.124e5, zeros(n), q, 0.0)[1]
end
lactate_factor(; D = 555.0, kw...) = 8 / center_lactate(1, D / 2; kw...)
