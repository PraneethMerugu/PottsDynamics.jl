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
                6 + weighted + (points > 0)
            dropped |= any(>(0), st.cell.contact_overflow)
            # in a full row, the neighbors kept depend on the order of the threads
            (serial || slots == n) && @test cc_table(st) == cc_table(fresh)
            # rows without a gap, which the next clear relies on
            @test all(r -> issorted(r; by = iszero), eachcol(st.cell.contact_nbr))
        end
        @test dropped == (slots == 2)
        @test (st.model[MODEL_STATUS][1] & STATUS_CONTACT_OVERFLOW != 0) == dropped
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
