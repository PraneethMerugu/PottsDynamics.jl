# Errors and messages a new modeler meets (#265 part A: the first fresh-modeler
# walkthrough's F6, F20, F23 and F25, the `@divide` empty plane, the `Frame` hint and the
# role words of messages)

@testsetup module DevexSetup
using PottsDynamics
export DxTwo, dx_problem, dx_error, dx_build_error

@potts_model DxTwo begin
    @kinds medium dark light
    @parameters begin
        T = 10.0
        λ = 1.0
    end
    @variables age(cell) = 0.0
    @observed big ~ volume > 20
    @lattice Lattice((16, 16))
    @energy cells(dark, light) => λ * (volume - 25.0)^2
    @after_mcs age ~ Pre(age) + 1
    @sweep Metropolis(; temperature = T)
end

function dx_problem(; capacity = nothing)
    σ = zeros(Int32, 16, 16)
    σ[3:7, 3:7] .= 1
    σ[10:14, 10:14] .= 2
    op = [ownership => σ, kind => [:dark, :light]]
    return PottsProblem(DxTwo(; name = :two), op, (0, 2); seed = 1, capacity)
end

# the message of the error `f()` throws (`nothing` when it throws none)
function dx_error(f)
    return try
        f()
        nothing
    catch err
        while err isa LoadError
            err = err.error
        end
        err
    end
end

# the error of evaluating `ex` (a model definition, a build) in a scratch module
function dx_build_error(ex)
    mod = Module(:DevexScratch)
    Core.eval(mod, :(using PottsDynamics))
    return dx_error(() -> Core.eval(mod, ex))
end
end

@testitem "remake(prob; capacity) says that capacity is set when the problem is built \
    (#265 F6)" setup = [DevexSetup] tags = [:potts, :symbolic] begin
    using PottsDynamics
    prob = dx_problem(; capacity = 4)
    e = dx_error(() -> remake(prob; capacity = 8))
    @test e isa ArgumentError
    msg = sprint(showerror, e)
    @test occursin("`capacity`", msg) && occursin("when the problem is built", msg) &&
        occursin("PottsProblem(", msg) && occursin("capacity = 8", msg) &&
        occursin("no recompilation", msg) || (println(msg); false)
    # another unknown keyword keeps the list of supported keywords
    msg = sprint(showerror, dx_error(() -> remake(prob; capacty = 8)))
    @test occursin("unknown keyword `capacty`", msg) && occursin("`tspan`", msg)
end

@testitem "?PottsProblem shows the model-level method first (#265 F20)" tags = [
    :potts, :symbolic,
] begin
    using PottsDynamics, REPL
    md = string(Base.Docs.doc(Base.Docs.Binding(PottsDynamics, :PottsProblem)))
    i = findfirst("PottsProblem(sys, op, tspan", md)
    j = findfirst("PottsProblem(f::CPMFunction, u0::CPMState", md)
    @test i !== nothing && j !== nothing && first(i) < first(j)
    # a lookup by signature still finds its own docstring only
    md = string(
        Base.Docs.doc(
            Base.Docs.Binding(PottsDynamics, :PottsProblem),
            Tuple{PottsDynamics.PottsSystem, Any, Any}
        )
    )
    @test occursin("PottsProblem(sys, op, tspan", md) &&
        !occursin("PottsProblem(f::CPMFunction", md)
end

@testitem "a misspelled name lists the model's names (#265 F23)" setup = [
    DevexSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    prob = dx_problem()
    sol = solve(prob, SequentialCPM(); save_everystep = false)
    integ = init(prob, SequentialCPM())
    # a quantity read by name: `sol[:volum]`, `observe(sol, :volum)`, `integ[:volum]`
    for f in (
            () -> sol[:volum], () -> observe(sol, :volum), () -> prob[:volum],
            () -> integ[:volum],
        )
        e = dx_error(f)
        @test e isa ArgumentError
        msg = sprint(showerror, e)
        @test occursin("`volum`", msg) && occursin("`volume`", msg) &&
            occursin("`age`", msg) && occursin("`big`", msg) && occursin("`T`", msg) ||
            (println(msg); false)
    end
    # a parameter by name: `remake(prob; p)`, `setp`
    for f in (
            () -> remake(prob; p = [:Tmp => 5.0]),
            () -> PottsDynamics.SymbolicIndexingInterface.setp(prob, :Tmp)(prob, 5.0),
        )
        msg = sprint(showerror, dx_error(f))
        @test occursin("`Tmp`", msg) && occursin("`T`", msg) && occursin("`λ`", msg) ||
            (println(msg); false)
    end
    # a kind name in the model body: refused when the model is built, naming the kinds
    e = dx_build_error(
        quote
            @potts_model DxBad begin
                @kinds medium dark light
                @lattice Lattice((16, 16))
                @energy cells(drak) => (volume - 25.0)^2
                @sweep Metropolis(; temperature = 10.0)
            end
            DxBad(; name = :bad)
        end
    )
    @test e isa ArgumentError
    msg = sprint(showerror, e)
    @test occursin("`drak`", msg) && occursin("DxBad", msg) && occursin("kinds", msg) &&
        occursin("`medium`, `dark`, `light`", msg) && occursin("`dark`?", msg) ||
        (println(msg); false)
    # an undefined name that the model body does not write is not translated
    e = dx_build_error(
        quote
            dx_helper() = undefined_in_helper + 1
            @potts_model DxHelper begin
                @kinds medium A
                @lattice Lattice((16, 16))
                @energy cells => (volume - dx_helper())^2
                @sweep Metropolis(; temperature = 10.0)
            end
            DxHelper(; name = :h)
        end
    )
    @test e isa UndefVarError && e.var === :undefined_in_helper
    # nor is the undefined name of a function in another module, when the body writes the
    # same name (here the keyword `temperature`): the `UndefVarError` passes unchanged
    # (`:toplevel`, as a `module` is not allowed inside a block)
    ex = quote
        module DxHelpers
        dx_temperature() = temperature + 1.0
        end
        @potts_model DxOther begin
            @kinds medium A
            @lattice Lattice((16, 16))
            @energy cells => (volume - DxHelpers.dx_temperature())^2
            @sweep Metropolis(; temperature = 10.0)
        end
        DxOther(; name = :o)
    end
    e = dx_build_error(Expr(:toplevel, ex.args...))
    @test e isa UndefVarError && e.var === :temperature &&
        e.scope isa Module && nameof(e.scope) === :DxHelpers
end

@testitem "a variable named `a` gives the reason for its name only (#265 F25)" setup = [
    DevexSetup,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    model(decl) = quote
        @potts_model DxA begin
            @kinds medium A
            @variables $decl = 0.0
            @lattice Lattice((16, 16))
            @energy cells => (volume - 9.0)^2
            @sweep Metropolis(; temperature = 1.0)
        end
    end
    msg = sprint(showerror, dx_build_error(model(:(a(model)))))
    @test occursin("`a` is reserved", msg) && occursin("link", msg) &&
        occursin("`a₀`", msg) && !occursin("pivot", msg) || (println(msg); false)
    # the names that an angle term binds give that reason, not the one of a built-in
    for k in (:pivot, :angle, :curvature)
        msg = sprint(showerror, dx_build_error(model(:($k(model)))))
        @test occursin("`$k` is reserved", msg) && occursin("angle terms", msg) &&
            occursin("`$(k)₀`", msg) && !occursin("`a` and `b`", msg) &&
            !occursin("built-in", msg) || (println(msg); false)
    end
end

@testitem "@divide: an empty plane, `normal = ()` or `along = ()`, is an error at \
    expansion (#265)" setup = [DevexSetup] tags = [:potts, :symbolic] begin
    using PottsDynamics
    for opt in (:(normal = ()), :(along = ()))
        for ex in (
                # the last option, and an option before a rule
                :(@divide cells(A) when = volume > 50, $opt),
                :(@divide cells(A) when = volume > 50, $opt, age => 0.0),
            )
            e = dx_build_error(
                quote
                    @potts_model DxDiv begin
                        @kinds medium A
                        @variables age(cell) = 0.0
                        @lattice Lattice((16, 16))
                        @energy cells => (volume - 9.0)^2
                        $ex
                        @sweep Metropolis(; temperature = 1.0)
                    end
                end
            )
            @test e isa ArgumentError
            msg = sprint(showerror, e)
            @test occursin("@divide", msg) && occursin("`$opt`", msg) &&
                occursin("normal = (1.0, 0.0)", msg) && occursin("minor_axis()", msg) ||
                (println(msg); false)
        end
    end
end

@testitem "a leftover `Frame` names `Border` (#265)" tags = [:potts] begin
    using PottsDynamics
    msg = sprint(showerror, UndefVarError(:Frame, Main))
    @test occursin("`Border`", msg) && occursin("PottsDynamics.Layouts", msg)
    # the error a script meets
    e = try
        Core.eval(Module(:DevexFrame), :(Frame(2; width = 1)))
    catch err
        err
    end
    @test e isa UndefVarError && occursin("`Border`", sprint(showerror, e))
    # other undefined names get no hint
    @test !occursin("Border", sprint(showerror, UndefVarError(:Frames, Main)))
end

@testitem "the role of a link variable is `:link` (#265)" setup = [DevexSetup] tags = [
    :potts, :symbolic,
] begin
    using PottsDynamics
    @potts_model DxLink begin
        @kinds medium A
        @variables rest(link) = 12.0
        @relationship bond(cell, cell) capacity = 2
        @lattice Lattice((16, 16))
        @energy cells => (volume - 9.0)^2
        @after_mcs rest ~ Pre(rest) + 1
        @sweep Metropolis(; temperature = 1.0)
    end
    sys = DxLink(; name = :m)
    @test only(PottsDynamics.updates(sys)).scope === :link
    @test PottsDynamics.get_potts_entity(sys.rest).role === :link
    x = only(PottsDynamics.Symbolics.@variables x(PottsDynamics.t))
    @test PottsDynamics.info(PottsDynamics.variable(x, :link)).role === :link
    @test :link in PottsDynamics.SCOPES && !(:edge in PottsDynamics.SCOPES)
end

@testitem "messages name a quantity's role with a noun: `x` is a link variable, a field \
    (#265)" setup = [DevexSetup] tags = [:potts, :symbolic] begin
    using PottsDynamics
    @test PottsDynamics._role_noun(:link) == "a link variable"
    @test PottsDynamics._role_noun(:field) == "a field"
    @test PottsDynamics._role_noun(:cell) == "a cell variable"
    e = dx_build_error(
        quote
            @potts_model DxRole begin
                @kinds medium A B
                @variables rest(link) = 12.0
                @relationship bond(cell, cell) capacity = 2
                @lattice Lattice((16, 16))
                @energy cells => (volume - 9.0)^2
                @transition cells(A) => B when = mcs == 2, rest => 1.0
                @sweep Metropolis(; temperature = 1.0)
            end
            mtkcompile(DxRole(; name = :m))
        end
    )
    msg = sprint(showerror, e)
    @test occursin("`rest` is a link variable", msg) || (println(msg); false)
end

# a model of kinds `medium A` with the statements `body`, defined and built (and compiled)
@testsetup module DevexModels
using PottsDynamics, Test

module DxSys
    using PottsDynamics: PottsDynamics
    using PottsDynamics.Fields
    using PottsDynamics.ModelingToolkitBase: System, t_nounits, D_nounits
    @variables c(..) src(..) [input = true]
    function field()
        t = PottsDynamics.t
        @variables x y
        @parameters Dc = 0.2
        C, S = c(t, x, y), src(t, x, y)
        return PDESystem(
            [Differential(t)(C) ~ Dc * laplacian(C) + S], [],
            lattice_domain(t, (x, y), (12, 12)), [t, x, y], [C, S], [Dc]; name = :f
        )
    end
    function receptor()
        @variables R(t_nounits) = 1.0 P(t_nounits) = 0.0
        ps = @parameters ku = 0.1
        return System(
            [D_nounits(R) ~ -ku * R, D_nounits(P) ~ R - P], t_nounits, [R, P], ps;
            name = :receptor
        )
    end
end

"""The message of the error of defining, building and compiling a model with the
`statements` (`nothing` when it compiles)."""
function dx_message(statements...)
    ex = quote
        @potts_model DxM begin
            @kinds medium A
            @lattice Lattice((12, 12))
            $(statements...)
            @sweep Metropolis(; temperature = 1.0)
        end
        mtkcompile(DxM(; name = :m))
    end
    mod = Module(:DevexScratch)
    Core.eval(mod, :(using PottsDynamics))
    Core.eval(mod, :(const DxSys = $DxSys))
    try
        foreach(x -> Core.eval(mod, x), ex.args)
    catch err
        while err isa LoadError
            err = err.error
        end
        return sprint(showerror, err)
    end
    return nothing
end
says(msg, parts...) = msg !== nothing && all(p -> occursin(p, msg), parts) ||
    (println(msg); false)
export dx_message, says
end

@testitem "a reserved name says what it means and what to write" setup = [
    DevexModels,
] tags = [:potts, :symbolic] begin
    using PottsDynamics
    page = "\"Reserved names\""
    parameter(k) = dx_message(:(@parameters $k = 1.0))
    @test says(
        parameter(:D), "parameter `D` has the name of a built-in", "differential operator",
        "`diffusivity`", page
    )
    @test says(
        dx_message(:(@variables volume(cell) = 1.0)), "variable `volume`",
        "a built-in quantity of every model", "`volume₀`", page
    )
    @test says(parameter(:mean), "`mean`", "a word of the model language", page)
    @test says(parameter(:Pre), "previous-value operator", page)
    @test says(parameter(:t), "ModelingToolkit's time", page)
    # `a` and `b` stay reserved, with the link scope as the reason
    for k in (:a, :b)
        @test says(
            parameter(k), "`$k` is reserved in every model", "the two cells of a link",
            "`$(k)₀`", page
        )
    end
    # a kind class, and a name that is free
    @test says(PottsDynamics._reserved_message("kind class", :cells), "kind class `cells`")
    @test parameter(:T) === nothing
    # every reserved name has a meaning, and the manual has the box that the message names
    @test all(
        k -> !isempty(PottsDynamics._reserved_meaning(k)), PottsDynamics._reserved_names()
    )
    docs = joinpath(pkgdir(PottsDynamics), "docs", "src")
    manual = read(joinpath(docs, "manual", "variables.md"), String)
    @test occursin("\"Reserved names\"", manual) && occursin("Variables and scopes", manual)
end

@testitem "`position` in a scope of one cell names `centroid`" setup = [
    DevexModels,
] tags = [:potts, :symbolic] begin
    q = :(@variables q(cell) = 0.0)
    for body in (
            (q, :(@after_mcs q ~ position[1])),
            (:(@remove cells(A) when = position[1] > 5),),
            (:(@divide cells(A) when = position[1] > 5),),
        )
        @test says(
            dx_message(body...), "`position` is not available in", "once per cell",
            "`centroid(k)`", "`centroid(1)`", "integral("
        )
    end
    # a rule value, also one inside a fold over cells
    big = :(volume > 50)
    for (rule, scope) in (
            (:(@divide cells(A) when = $big, q => position[1]), "a division rule"),
            (
                :(@divide cells(A) when = $big, kind => ifelse(position[1] > 5, A, A)),
                "a division rule",
            ),
            (
                :(@transition cells(A) => A when = $big, q => position[1]),
                "a transition rule",
            ),
            (
                :(
                    @transition cells(A) => A when = $big,
                        q => sum(position[1] for k in cells)
                ), "a transition rule",
            ),
        )
        @test says(
            dx_message(q, rule), "`position` is not available in $scope", "once per cell",
            "`centroid(1)`", "integral("
        )
    end
    # these rule values compile: a centroid, a sum over the cell's sites, a fold over sites
    for v in (
            :(centroid(1)), :(integral(position[1])), :(sum(position[1] for s in sites)),
            :(sum(centroid(k, 1) for k in cells)), 1.0,
        )
        @test dx_message(q, :(@transition cells(A) => A when = $big, q => $v)) === nothing
    end
    @test dx_message(q, :(@divide cells(A) when = $big, q => centroid(1))) === nothing
    # a model update is evaluated once: the body of its fold is what is per cell
    g = :(@variables g(model) = 0.0)
    msg = dx_message(g, :(@after_mcs g ~ sum(position[1] for k in cells)))
    @test says(
        msg, "`position` is not available in a model update",
        "the body of a fold over cells is evaluated once per cell", "`centroid(1)`"
    )
    @test !occursin("a model update is evaluated", msg)
    # `sites => …` takes the medium or a cell, so the message proposes no coordinate; its
    # condition is a cell expression
    msg = dx_message(:(@remove cells(A) when = $big, sites => position[1]))
    @test says(msg, "names the medium (`medium`) or a reference of the removed cell")
    @test !occursin("centroid", msg)
    m = :(@variables m(cell)::CellRef)
    to(c) = :(@remove cells(A) when = $big, sites => ifelse($c > 5, m, medium))
    msg = dx_message(m, to(:(position[1])))
    @test says(msg, "`sites => …` of @remove", "`centroid(1)`")
    @test dx_message(m, to(:(centroid(1)))) === nothing
    # an energy has no centroid either: the route is a stored variable
    msg = dx_message(:(@energy cells(A) => position[1]))
    @test says(msg, "`position` is not available in a cell term", "no ΔH", "`@before_mcs`")
    # both routes compile
    routes = (
        :(@before_mcs q ~ centroid(1)), :(@before_mcs w ~ integral(position[1])),
        :(@energy cells(A) => q * volume),
    )
    @test dx_message(q, :(@variables w(cell) = 0.0), routes...) === nothing
end

@testitem "a binding of @fields that misreads a component gives the form to write" setup = [
    DevexModels,
] tags = [:potts, :symbolic] begin
    fields(binding) = :(@fields c = DxSys.field() (src => $binding))
    hep = :(@components cells(A) hep = DxSys.receptor())
    @test dx_message(hep, fields(:(hep.R[owner]))) === nothing
    # no such unknown: the ones there are
    @test says(
        dx_message(hep, fields(:(hep.Q[owner]))), "`hep.Q`",
        "the unknowns of the component `hep` are", "`hep.R`", "`hep.P`"
    )
    # a parameter at a cell
    @test says(
        dx_message(hep, fields(:(hep.ku[owner]))),
        "reads the parameter `hep.ku` at an index", "one value for the model",
        "write `hep.ku` without an index"
    )
    @test dx_message(hep, fields(:(hep.ku * (kind == A)))) === nothing
    # an unknown without a cell, and one of a model component with a cell
    @test says(
        dx_message(hep, fields(:(hep.R))), "reads `hep.R` without an index",
        "`hep.R[owner]`"
    )
    # in a fold over sites, the owner of the fold's site: `hep.R[owner]` is one cell's value
    for fold in (
            :(sum(hep.R for n in Moore(1)(site))),
            :(count(hep.R > 1 for n in Moore(1)(site))),
            :(sum(1.0 for n in Moore(1)(site) if hep.R > 1)),
            :(sum(hep.R for s in sites)),
        )
        msg = dx_message(hep, fields(fold))
        @test says(msg, "reads `hep.R` without an index", "`hep.R[owner[n]]`")
        @test !occursin("`hep.R[owner]`", msg)
    end
    for fold in (
            :(sum(hep.R[owner[n]] for n in Moore(1)(site))),
            :(sum(hep.R[owner[s]] for s in sites)), :(sum(hep.R for k in cells)),
        )
        @test dx_message(hep, fields(fold)) === nothing
    end
    pk = :(@components model hep = DxSys.receptor())
    @test says(
        dx_message(pk, fields(:(hep.R[owner]))), "model component `hep`",
        "write `hep.R` without an index"
    )
    # `@fields` above the `@components` line that it reads
    @test says(
        dx_message(fields(:(hep.R[owner])), hep), "reads the component `hep`",
        "`@components` declares on a later line",
        "move the `@components` line above the `@fields` line"
    )
    # control: a component that no binding reads can come later
    @test dx_message(fields(:(volume[owner])), hep) === nothing
end

@testitem "an algebraic `Chemotaxis` strength names the variable to store" setup = [
    DevexModels,
] tags = [:potts, :symbolic] begin
    head = (
        :(
            @variables begin
                c(site) = 0.0
                y(cell)
                v(cell) = 0.0
            end
        ), :(@equations y ~ 2 * volume),
    )
    for drive in (
            :(@drive Chemotaxis(c; strength = y)),
            :(@drive Chemotaxis(c; strength = y[new])),
        )
        msg = dx_message(head..., drive)
        @test says(msg, "`y` is defined by an algebraic equation", "`@before_mcs v ~ y`")
        @test !occursin("read bare", msg)
    end
    stored = (:(@before_mcs v ~ y), :(@drive Chemotaxis(c; strength = v)))
    @test dx_message(head..., stored...) === nothing
end

@testitem "`cluster` without compartments names `Group` and `overlay`" setup = [
    DevexSetup, DevexModels,
] tags = [:potts, :symbolic] begin
    using PottsDynamics, PottsDynamics.Layouts
    m = DxTwo(; name = :two)
    layer = Group(Fill(:dark; region = (3:7, 3:7)), Fill(:light; region = (8:9, 3:7)))
    msg = sprint(showerror, dx_error(() -> PottsProblem(m, layout(layer, m), (0, 1))))
    @test says(msg, "uses no compartments", "`Group(…)`", "`overlay(…)`", "cluster[owner]")
    same = overlay(Fill(:dark; region = (3:7, 3:7)), Fill(:light; region = (8:9, 3:7)))
    @test PottsProblem(m, layout(same, m), (0, 1)) isa PottsProblem
end
