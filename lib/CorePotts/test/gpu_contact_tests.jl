# The contact table on a device (`ContactPhase`): every rebuilt table equals the host's bit
# for bit, over the relations, element types and row lengths that take a kernel of their own.

@testitem "contact tables on the device equal the host bit for bit" setup = [CP_gpu] tags = [
    :corepotts, :spatial, :gpu, :device, :gpu_only,
] begin
    using CorePotts: ContactPhase, RNGKey, contact_columns, empty_contacts
    using Random: Xoshiro, randperm
    backend = PottsDevices.device_backend()
    key = RNGKey(0)
    distance(o) = 1 / sqrt(sum(abs2, o))
    """`n` cells in blocks of `b` sites a side, at random places; 0 outside `mask`."""
    function owners(rng, dims, b, n, mask)
        ids = rand(rng, 0:n, map(d -> cld(d, b), dims))
        σ = [
            Int32(ids[CartesianIndex(map(x -> cld(x, b), Tuple(I)))])
                for I in CartesianIndices(dims)
        ]
        mask === nothing || (σ[.!mask] .= 0)
        return σ
    end
    """A cell that touches `k` others: a strip along one axis, each neighbor two sites."""
    function star(dims, k)
        σ = zeros(Int32, dims)
        σ[:, 3:4] .= 1
        order = randperm(Xoshiro(5), k)
        for (j, c) in enumerate(order)
            σ[(2j - 1):2j, 5:6] .= c + 1
        end
        return σ
    end
    function state(σ, n, slots, T, points)
        return initial_state(
            σ, ones(Int32, n);
            cell = (;
                anchor = ones(Int32, length(size(σ)), n),
                empty_contacts(slots, n; T, points)...,
            ),
            model = (; CorePotts.MODEL_STATUS => zeros(UInt32, 1))
        )
    end
    names_(st) = filter(in(keys(st.cell)), values(contact_columns()))
    table(st) = map(k -> Array(getfield(st.cell, k)), names_(st))
    """Rebuilds over `σs` on the device and the host: equal tables and launch counts."""
    function compare(σs, n, slots, rel, lat; T = Float32, points = 0)
        ctx = (; lattice = lat, contact = relation(rel, lat))
        dctx = CorePotts._to_backend(backend, ctx)
        h = state(copy(first(σs)), n, slots, T, points)
        d = CorePotts._to_backend(backend, h)
        ph = ContactPhase()
        return map(σs) do σ
            h.ownership .= σ
            copyto!(d.ownership, σ)
            a = ph(h, nothing, ctx, key, 0, CPU())
            b = ph(d, nothing, dctx, key, 0, backend)
            return h, d, a == b
        end
    end
    disk(dims) = [
        sum(abs2, Tuple(I) .- (dims .+ 1) ./ 2) < (minimum(dims) / 2 - 1)^2
            for I in CartesianIndices(dims)
    ]
    dims, n = (48, 40), 30
    lattices = (
        Lattice(dims), Lattice(dims; boundary = Closed()),
        Lattice(dims; boundary = Closed(), domain = disk(dims)),
    )
    @testset "$T, $(points) axes of points, $(nameof(typeof(rel)))" for (rel, T) in (
                (VonNeumann(1), Float32), (Moore(2), Float32), (NeighborOrder(3), Float32),
                (Moore(1), Float16), (Weighted(Moore(2), distance), Float32),
            ), points in (0, 2)
        for lat in lattices
            rng = Xoshiro(11)
            σs = [owners(rng, dims, 4, n, lat.mask) for _ in 1:3]
            for σ in σs
                h, d, same = only(compare([σ], n, n, rel, lat; T, points))
                @test same && table(h) == table(d)
                @test any(!=(0), h.cell.contact_nbr) && all(iszero, h.cell.contact_overflow)
            end
            # a rebuild in the table of the rebuild before
            h, d, same = last(compare(σs, n, n, rel, lat; T, points))
            @test same && table(h) == table(d)
        end
    end
    # 32 offsets are one more than the body that reads every owner first can take
    @testset "3-D, $(nameof(typeof(rel))), $(length(relation(rel, Lattice((16, 16, 12))))) \
        offsets" for rel in (
            Moore(1), Moore(2), NeighborOrder(4), Weighted(Moore(1), distance),
            Weighted(NeighborOrder(4), distance),
        )
        lat = Lattice((16, 16, 12))
        σs = [owners(Xoshiro(s), (16, 16, 12), 4, n, nothing) for s in 1:2]
        h, d, same = last(compare(σs, n, n, rel, lat))
        @test same && table(h) == table(d) && any(!=(0), h.cell.contact_nbr)
    end
    # rows shorter than, as long as and longer than the ones sorted in registers
    @testset "a row of $k neighbors" for k in (1, 2, 7, 8, 9, 40)
        big = (2k + 8, 8)
        for rel in (Moore(1), Weighted(Moore(1), distance)), slots in (k, k + 3, 64)
            h, d, same = only(compare([star(big, k)], k + 1, slots, rel, Lattice(big)))
            @test same && table(h) == table(d)
            @test h.cell.contact_nbr[1:k, 1] == 2:(k + 1)
        end
    end
    # a full row drops links: which neighbors stay depends on the order, the sums do not
    @testset "an overflowing row, $(nameof(typeof(rel)))" for rel in (
            Moore(1), Weighted(Moore(1), distance),
        )
        k, slots = 30, 5
        big = (2k + 8, 8)
        h, d, _ = only(compare([star(big, k)], k + 1, slots, rel, Lattice(big)))
        r = relation(rel, Lattice(big))
        g = contact_graph(h.ownership, Lattice(big), r, k + 1)
        links = contact_graph(
            h.ownership, Lattice(big), relation(Moore(1), Lattice(big)), k + 1
        )
        nbr, m = Array(d.cell.contact_nbr), Array(d.cell.contact_measure)
        @test all(>(0), nbr[:, 1]) && issorted(nbr[:, 1]) && allunique(nbr[:, 1])
        @test all(s -> m[s, 1] ≈ contact_measure(g, 1, nbr[s, 1]), 1:slots)
        kept = sum(s -> contact_measure(links, 1, nbr[s, 1]), 1:slots)
        total = sum(b -> contact_measure(links, 1, b), 2:(k + 1))
        @test Array(d.cell.contact_overflow)[1] == total - kept > 0
        @test Array(d.model[CorePotts.MODEL_STATUS])[1] &
            CorePotts.STATUS_CONTACT_OVERFLOW != 0
        # a rebuild of a table that overflowed
        empty_ = zeros(Int32, big)
        copyto!(d.ownership, empty_)
        ctx = CorePotts._to_backend(
            backend, (; lattice = Lattice(big), contact = relation(rel, Lattice(big)))
        )
        ContactPhase()(d, nothing, ctx, key, 0, backend)
        @test all(x -> all(iszero, x), table(d))
    end
end
