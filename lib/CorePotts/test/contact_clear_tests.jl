# The rebuild of the contact table clears only the filled slots of each row. Every rebuilt
# table must equal, bit for bit, one built in a table cleared whole.

@testsetup module CP_contact_clear
using Test, CorePotts, Random
using CorePotts: ContactPhase, contact_columns, empty_contacts, RNGKey, MODEL_STATUS,
    STATUS_CONTACT_OVERFLOW
include("shared/gg_model.jl")

const CC_KEY = RNGKey(0)
const CC_LAT = Lattice((16, 16))
cc_inverse_distance(o) = 1 / sqrt(sum(abs2, o))

"""A state of `n` cells over `σ` with the contact table `table`."""
function cc_state(σ, n, table)
    return initial_state(
        σ, ones(Int32, n); cell = (; anchor = ones(Int32, 2, n), table...),
        model = (; MODEL_STATUS => zeros(UInt32, 1))
    )
end
"""`n` cells at random places, some of them absent and some medium: new rows each time."""
function cc_owners(rng, n)
    σ = zeros(Int32, size(CC_LAT))
    absent = rand(rng, 1:n)
    for J in CartesianIndices((1:4:16, 1:4:16))
        c = rand(rng, 0:n)
        σ[J:(J + CartesianIndex(3, 3))] .= c == absent ? 0 : c
    end
    return σ
end
cc_table(st) = map(k -> copy(getfield(st.cell, k)), filter(in(keys(st.cell)), cc_names()))
cc_names() = values(contact_columns())
cc_full(ph) = CorePotts._at_init(ph)
# A backend that is not the host and launches nothing: it tells which body a device takes,
# and what the host allocates for the launches.
struct CCDevice end
const CC_SEEN = Ref(0)
# not inlined and it reads its arguments, so the compiler cannot drop a boxed one
@noinline function CorePotts._run_launch!(::CCDevice, body::F, n, args) where {F}
    CC_SEEN[] += n + length(args[1])
    return nothing
end
"""Whether `#contact_filled` says of every row whether it holds a neighbor."""
function cc_flags(cell)
    return cell[contact_columns().filled] == Int32.(cell.contact_nbr[1, :] .!= 0)
end
include("shared/export_all.jl")
end

@testitem "contact table: a rebuild equals one in a cleared table" setup = [
    CP_contact_clear,
] tags = [:corepotts, :spatial] begin
    n = 9
    serial = Threads.nthreads() == 1
    for (rel, T) in (
                (VonNeumann(1), Float32), (Moore(2), Float64), (Moore(1), Float16),
                (Weighted(Moore(1), cc_inverse_distance), Float32),
                (Weighted(Moore(1), cc_inverse_distance), Float64),
            ), points in (0, 2), slots in (n, 2)
        ctx = (; lattice = CC_LAT, contact = relation(rel, CC_LAT))
        empty() = empty_contacts(slots, n; T, points)
        rng = Xoshiro(7)
        st = cc_state(zeros(Int32, size(CC_LAT)), n, empty())
        ph = ContactPhase()
        weighted = CorePotts.contact_scratch(T, ctx.contact)
        dropped = false
        for round in 1:12
            st.ownership .= cc_owners(rng, n)
            # a division between two rebuilds: a daughter takes its parent's whole row
            if round % 3 == 0
                a, d = randperm(rng, n)[1:2]
                for k in cc_names()
                    haskey(st.cell, k) && !CorePotts._is_scratch_column(k) &&
                        CorePotts._copy_column!(getfield(st.cell, k), a, d)
                end
            end
            @test ph(st, nothing, ctx, CC_KEY, 0, CPU()) == 3 + weighted
            fresh = cc_state(copy(st.ownership), n, empty())
            @test cc_full(ph)(fresh, nothing, ctx, CC_KEY, 0, CPU()) ==
                7 + weighted + (points > 0)
            dropped |= any(>(0), st.cell.contact_overflow)
            # in a full row, the neighbors kept depend on the order of the threads
            (serial || slots == n) && @test cc_table(st) == cc_table(fresh)
            # rows without a gap, which the next clear relies on
            @test all(r -> issorted(r; by = iszero), eachcol(st.cell.contact_nbr))
            @test cc_flags(st.cell)
        end
        @test dropped == (slots == 2)
        @test (st.model[MODEL_STATUS][1] & STATUS_CONTACT_OVERFLOW != 0) == dropped
    end
end

# A cell that dies keeps its row until the next rebuild, with volume 0, and a daughter in
# its slot takes another one: the flag of a row goes with the row.
@testitem "contact table: the flag of a row goes with the row" setup = [
    CP_contact_clear,
] tags = [:corepotts, :spatial] begin
    n, filled = 4, contact_columns().filled
    @test !CorePotts._is_scratch_column(filled) && CorePotts._lc_copied(filled)
    @test !CorePotts._is_scratch_column(contact_columns(:far).filled)
    ctx = (; lattice = CC_LAT, contact = relation(Moore(1), CC_LAT))
    st = cc_state(zeros(Int32, 16, 16), n, empty_contacts(n, n))
    run!(st) = ContactPhase()(st, nothing, ctx, CC_KEY, 0, CPU())
    st.ownership[3:6, 3:6] .= 1
    st.ownership[7:10, 3:6] .= 2
    run!(st)
    @test st.cell[filled] == [1, 1, 0, 0] && cc_flags(st.cell)
    # cell 2 dies: the rebuild clears its row
    st.ownership[7:10, 3:6] .= 0
    run!(st)
    @test all(iszero, st.cell.contact_nbr) && all(iszero, st.cell[filled])
    @test st.cell.contact_medium[1] > 0 == st.cell.contact_medium[2]
    # a daughter of cell 1 in slot 3, with a copy of its row, dies before the next rebuild
    st.ownership[7:10, 3:6] .= 2
    run!(st)
    foreach(k -> CorePotts._copy_column!(getfield(st.cell, k), 1, 3), cc_names()[1:5])
    @test st.cell.contact_nbr[1, 3] == 2 && cc_flags(st.cell)
    run!(st)
    @test all(iszero, st.cell.contact_nbr[:, 3]) && st.cell[filled] == [1, 1, 0, 0]
    # the control: without the flag the row of the copy stays
    foreach(k -> CorePotts._copy_column!(getfield(st.cell, k), 1, 3), cc_names()[1:4])
    run!(st)
    @test st.cell.contact_nbr[1, 3] == 2
    # a table without the column is refused, by its name
    cols = empty_contacts(n, n)
    bare = Base.structdiff(cols, NamedTuple{(filled,)})
    err = try
        run!(cc_state(zeros(Int32, 16, 16), n, bare))
    catch e
        e
    end
    @test err isa ArgumentError && occursin("#contact_filled", err.msg)
end

# The bodies that a device runs, one work item after the other, against the host's table
@testitem "contact table: the device's bodies give the host's table" setup = [
    CP_contact_clear,
] tags = [:corepotts, :spatial] begin
    n = 12
    for (rel, T) in (
            (Moore(2), Float32), (Moore(1), Float16),
            (Weighted(Moore(1), cc_inverse_distance), Float32),
        )
        r = relation(rel, CC_LAT)
        ctx = (; lattice = CC_LAT, contact = r)
        st, d = (cc_state(zeros(Int32, 16, 16), n, empty_contacts(n, n; T)) for _ in 1:2)
        u = CorePotts._units_for(T, r, length(st.ownership), CPU())
        c = NamedTuple{keys(contact_columns())[1:8]}(map(k -> d.cell[k], cc_names()[1:8]))
        sc = u === nothing ? nothing : (; c.acc, c.lo, c.hi)
        rng = Xoshiro(3)
        for _ in 1:8
            st.ownership .= cc_owners(rng, n)
            ContactPhase()(st, nothing, ctx, CC_KEY, 0, CPU())
            for a in 1:n
                CorePotts._contact_clear_body!(
                    a, c.nbr, c.measure, c.medium, c.overflow, c.filled, nothing, Val(3)
                )
            end
            for i in eachindex(st.ownership)
                CorePotts._contact_links_body!(
                    i, c.nbr, c.measure, c.medium, c.overflow, c.filled, st.ownership,
                    CC_LAT, r, u, sc, d.model[MODEL_STATUS]
                )
            end
            u === nothing || for a in 1:n
                CorePotts._contact_fold_body!(
                    a, c.nbr, c.measure, c.medium, c.filled, sc, u, false
                )
            end
            foreach(
                a -> CorePotts._contact_rank_body!(a, c.nbr, c.measure, c.filled), 1:n
            )
            @test cc_table(d) == cc_table(st) && cc_flags(d.cell)
        end
    end
end

# Base's `map` over 32 entries gives a `Vector{Any}` inside, which no device compiles: a
# relation of 32 offsets takes the loop over the links.
@testitem "contact table: 32 offsets take a body without allocations" setup = [
    CP_contact_clear,
] tags = [:corepotts, :spatial] begin
    dims, n = (12, 12, 12), 20
    lat = Lattice(dims)
    links_first(r, u) = CorePotts._reads_links_first(CCDevice(), r, u, nothing, Float32)
    bytes(f::F, args...) where {F} = @allocated f(args...)
    # the helpers of the body that reads every owner first, at its longest relation
    K = CorePotts._CONTACT_LINKS_MAX
    owners, q = ntuple(k -> Int32(k % 5), K), ntuple(Int64, K)
    for (f, args) in (
            (CorePotts._next_owner, (owners, Int32(1), Int32(-1))),
            (CorePotts._links, (owners, Int32(2))),
            (CorePotts._links_weight, ((; q), owners, Int32(2), Float32)),
        )
        @test isconcretetype(only(Base.return_types(f, typeof.(args))))
        bytes(f, args...)
        @test bytes(f, args...) == 0
    end
    @test K == 31 && links_first(relation(Moore(1), lat), nothing)
    for spec in (NeighborOrder(4), Weighted(NeighborOrder(4), cc_inverse_distance))
        r = relation(spec, lat)
        u = CorePotts._units_for(Float32, r, prod(dims), CPU())
        @test length(r) == 32 && !links_first(r, u)
        σ = repeat(rand(Xoshiro(2), Int32.(0:n), 4, 4, 4); inner = (3, 3, 3))
        st = initial_state(σ, ones(Int32, n); cell = empty_contacts(n, n))
        ctx = (; lattice = lat, contact = r)
        ContactPhase()(st, nothing, ctx, CC_KEY, 0, CPU())
        g = contact_graph(σ, lat, r, n)
        nbr, m = st.cell.contact_nbr, st.cell.contact_measure
        for a in 1:n
            row = filter(!=(0), nbr[:, a])
            @test row == CorePotts.contact_neighbors(g, a)
            @test m[eachindex(row), a] ≈
                [CorePotts.contact_measure(g, a, b) for b in row]
            @test st.cell.contact_medium[a] ≈ CorePotts.contact_measure(g, a, 0)
        end
        @test any(!=(0), nbr) && all(iszero, st.cell.contact_overflow)
        # the body that a device takes at 32 offsets
        c = NamedTuple{keys(contact_columns())[1:8]}(map(k -> st.cell[k], cc_names()[1:8]))
        sc = u === nothing ? nothing : (; c.acc, c.lo, c.hi)
        args = (
            findfirst(!=(0), vec(σ)), c.nbr, c.measure, c.medium, c.overflow, c.filled, σ,
            lat, r, u, sc, nothing, nothing,
        )
        @test only(Base.return_types(CorePotts._contact_body!, typeof.(args))) === Nothing
        bytes(CorePotts._contact_body!, args...)
        @test bytes(CorePotts._contact_body!, args...) == 0
    end
end

# The weight units of a relation must have a concrete type where the launches are made, or
# each launch boxes its arguments (a warm `step!` allocates nothing).
@testitem "contact table: the host allocates nothing for the launches" setup = [
    CP_contact_clear,
] tags = [:corepotts, :spatial] begin
    bytes(ph, st, ctx) = @allocated CorePotts._contact_table!(ph, st, ctx, CCDevice())
    for dims in ((16, 16), (12, 12, 12)), T in (Float32, Float16), points in (0, 1),
            spec in (Moore(1), Weighted(Moore(1), cc_inverse_distance)),
            paired in (false, true)

        lat, N = Lattice(dims), length(dims)
        ctx = (; lattice = lat, contact = relation(spec, lat))
        st = initial_state(
            zeros(Int32, dims), ones(Int32, 4); cell = (;
                anchor = ones(Int32, N, 4),
                empty_contacts(4, 4; T, points = points * N)...,
            )
        )
        CorePotts._FORCE_PAIRED[] = paired
        try
            bytes(ContactPhase(), st, ctx)
            @test bytes(ContactPhase(), st, ctx) == 0
        finally
            CorePotts._FORCE_PAIRED[] = false
        end
    end
end

@testitem "contact table: the start of a run clears a supplied table whole" setup = [
    CP_contact_clear,
] tags = [:corepotts, :spatial] begin
    using SciMLBase: remake, reinit!
    σ, kinds = blocks((24, 24), 5; gap = 0)
    lat, n = Lattice((24, 24)), length(kinds)
    # a row with a gap: nothing here leaves one, but a state can be written by hand
    bad = empty_contacts(8, n)
    bad.contact_nbr[5, :] .= 3
    bad.contact_measure[5:6, :] .= 7
    function table(cell; at_init, run = identity)
        f = CPMFunction(
            gg_delta_H; temperature = gg_temperature,
            phases = Phases(; end_mcs = (ContactPhase(),), at_init)
        )
        st = initial_state(σ, kinds; cell)
        prob = PottsProblem(f, st, lat, (0, 4), gg_params(); contact = Moore(1), seed = 3)
        integ = run(init(prob, SequentialCPM()))
        foreach(_ -> step!(integ), 1:3)
        return (; integ.u.cell.contact_nbr, integ.u.cell.contact_measure)
    end
    good = table(empty_contacts(8, n); at_init = (ContactPhase(),))
    @test table(bad; at_init = (ContactPhase(),)) == good
    # `reinit!` and a checkpoint run the phases at the start of a run again
    @test table(bad; at_init = (ContactPhase(),), run = ig -> (step!(ig); reinit!(ig))) ==
        good
    resumed = function (ig)
        ck = CorePotts.checkpoint(ig)
        ck.state.cell.contact_nbr .= bad.contact_nbr
        ck.state.cell.contact_measure .= bad.contact_measure
        return init(ig.prob, SequentialCPM(); checkpoint = ck)
    end
    @test table(empty_contacts(8, n); at_init = (ContactPhase(),), run = resumed) == good
    # the control: without a rebuild at the start the supplied rows stay
    @test table(bad; at_init = ()) != good
end
