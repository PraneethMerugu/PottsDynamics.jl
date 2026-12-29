# Layout layers from data (`FromImage`, `FromMask`, `FromTable`): the paint against a direct
# reading of the array or table, and the errors that a wrong file gives.

@testitem "layouts: FromImage paints a label image" setup = [LayoutsSetup] tags = [
    :potts,
    :layouts,
] begin
    using PottsDynamics.Layouts
    # sparse values, 2D and 3D: site by site, and the cells in the order of the values
    for (labels, dims) in (
            ([0 0 9 9; 4 4 9 9; 4 4 0 -3], (3, 4)),
            (reshape([mod(i, 7) * 10 for i in 1:60], 5, 4, 3), (5, 4, 3)),
            (Float32[0 1.5; 2.5 1.5], (2, 2)), ([true false; false true], (2, 2)),
        )
        op, rows = layout(FromImage(labels; kinds = [:a, :b, :c]), dims; report = true)
        σ, k = _op(op, ownership), _op(op, kind)
        values = sort(filter(!=(0), unique(labels)))
        @test σ == [something(findfirst(==(v), values), 0) for v in labels]
        @test k == [(:a, :b, :c)[mod1(i, 3)] for i in eachindex(values)]
        r = only(rows)
        @test (r.type, r.requested, r.painted, r.clipped) ==
            (:FromImage, length(values), length(values), 0)
    end
    # kinds by value, another medium, and an image that is a view of a larger one
    big = fill(255, 6, 6)
    big[2:3, 2:5] .= 7
    big[5, 2:5] .= 0
    l = FromImage(view(big, 1:5, 1:6); kinds = Dict(0 => :light, 7 => :dark), medium = 255)
    op = layout(l, (5, 6))
    @test _op(op, kind) == [:light, :dark]
    @test _op(op, ownership) == map(v -> v == 255 ? 0 : v == 0 ? 1 : 2, big[1:5, 1:6])
    # values that are not numbers: any type with `==`, in the order of their first site
    red, blue, black = (1, 0, 0), (0, 0, 1), (0, 0, 0)
    colors = [black blue; red blue]
    l = FromImage(colors; kinds = Dict(red => :r, blue => :b), medium = black)
    op = layout(l, (2, 2))
    @test _op(op, ownership) == [0 2; 1 2] && _op(op, kind) == [:r, :b]
    # the layer keeps what is under the medium, and a later layer can cover it
    under = overlay(Fill(:bg), FromImage([0 1; 0 0]; kinds = [:a]))
    @test _op(layout(under, (2, 2)), ownership) == [1 2; 1 1]
    # an image from a file: rows from the top. The mark at the top right is at x = 3, y = 2
    image = [0 0 5; 0 0 0]
    σ = _op(layout(FromImage(rotr90(image); kinds = [:a]), (3, 2)), ownership)
    @test findall(>(0), σ) == [CartesianIndex(3, 2)]
    @test_throws "rotr90" layout(FromImage(image; kinds = [:a]), (3, 2))
    # sites outside the domain are left out and counted
    lat = PottsDynamics.Lattice((3, 3); domain = [x != 2 for x in 1:3, _ in 1:3])
    l = FromImage([1 1 1; 1 1 2; 0 0 1]; kinds = [:a, :b])
    op, rows = layout(l, lat; report = true)
    @test _op(op, ownership) == [1 1 1; 0 0 0; 0 0 1]
    @test (only(rows).clipped, only(rows).dropped) == (3, 1)
    # `remake`, and the layer's own copy of the array
    a = [1 0; 0 2]
    l = FromImage(a; kinds = [:a])
    a .= 0
    @test _op(layout(l, (2, 2)), ownership) == [1 0; 0 2]
    @test _op(layout(remake(l; kinds = [:b]), (2, 2)), kind) == [:b, :b]
end

@testitem "layouts: FromImage and FromMask refuse a wrong array" setup = [
    LayoutsSetup,
] tags = [
    :potts,
    :layouts,
] begin
    using PottsDynamics.Layouts
    refused(msg, f) = (@test_throws ArgumentError f(); @test_throws msg f())
    wide = FromImage([1 2 3; 0 0 1]; kinds = [:a])
    refused("size (2, 3), the lattice (2, 2)", () -> layout(wide, (2, 2)))
    refused("the lattice (2, 2)", () -> layout(FromImage([1, 2]; kinds = [:a]), (2, 2)))
    refused("missing or NaN", () -> FromImage([1.0 NaN]; kinds = [:a]))
    refused("give `medium`", () -> FromImage([missing 1]; kinds = [:a]))
    refused("missing or NaN", () -> FromImage([missing 1]; kinds = [:a], medium = 0))
    refused("give `medium`", () -> FromImage([(0, 0) (1, 1)]; kinds = [:a]))
    refused("`kinds` is empty", () -> FromImage([1 2]; kinds = Symbol[]))
    some = FromImage([1 2 3]; kinds = Dict(1 => :a))
    refused("no entry for the values 2, 3", () -> layout(some, (1, 3)))
    refused("takes an array", () -> FromImage("cells.png"; kinds = [:a]))
    refused("is empty", () -> FromImage(zeros(0, 3); kinds = [:a]))
    refused("the lattice (4, 4)", () -> layout(FromMask(trues(3, 3); kind = :a), (4, 4)))
    refused("no true site", () -> layout(FromMask(falses(3, 3); kind = :a), (3, 3)))
    refused("NaN", () -> FromMask([NaN 1.0]; kind = :a))
    refused("image .== color", () -> FromMask([(0, 0) (1, 1)]; kind = :a))
    refused("one kind", () -> FromMask(trues(2, 2); kind = [:a, :b]))
end

@testitem "layouts: FromMask paints one cell" setup = [LayoutsSetup] tags = [
    :potts,
    :layouts,
] begin
    using PottsDynamics.Layouts
    mask = [(x - 4)^2 + (y - 5)^2 <= 9 for x in 1:9, y in 1:8]
    for m in (mask, BitMatrix(mask), Int.(mask) .* 255, 0.5 .* mask)
        op = layout(overlay(Fill(:bg), FromMask(m; kind = :wall)), (9, 8))
        @test _op(op, ownership) == 1 .+ mask && _op(op, kind) == [:bg, :wall]
    end
    # the same mask as the domain of the lattice, and a layer that it clips
    lat = PottsDynamics.Lattice((9, 8); domain = mask)
    op, rows = layout(FromMask(trues(9, 8); kind = :a), lat; report = true)
    @test _op(op, ownership) == mask
    @test only(rows).clipped == count(!, mask) && only(rows).requested == 1
    @test _op(layout(remake(FromMask(mask; kind = :a); kind = :b), (9, 8)), kind) == [:b]
end

@testitem "layouts: FromTable places the rows" setup = [LayoutsSetup] tags = [
    :potts,
    :layouts,
] begin
    using PottsDynamics.Layouts
    cols = (;
        x = [4, 12.0, 5], y = [4, 6.5, 5], kind = ["dark", "light", "dark"], r = [2, 3.0, 2],
    )
    rows = [map(c -> c[i], cols) for i in 1:3]
    # the paint is that of `Objects` with the same balls
    balls = [Circle(Point(cols.x[i], cols.y[i]), cols.r[i]) for i in 1:3]
    inside(b, x, y) = (x - b.center[1])^2 + (y - b.center[2])^2 <= b.r^2 + 1.0e-9
    σ0 = [something(findfirst(b -> inside(b, x, y), balls), 0) for x in 1:16, y in 1:12]
    for t in (cols, rows)
        op, report = layout(FromTable(t; radius = :r), (16, 12); report = true)
        @test _op(op, ownership) == σ0
        @test _op(op, kind) == [:dark, :light, :dark]
        @test only(report).requested == 3
    end
    points = [Point(4.0, 4.0), Point(12.0, 6.5), Point(5.0, 5.0)]
    a = layout(FromTable(cols; radius = 2), (16, 12))
    ball = Circle(Point(0.0, 0.0), 2.0)
    b = layout(Objects(ball, points; kinds = [:dark, :light]), (16, 12))
    @test _same(a, b)
    # one site per row, through a periodic edge and lost at a closed one, and two rows at one
    # site
    t = (; x = [0, 3.4, 3.4, 5], y = [2, 2, 2, 9])
    lat = PottsDynamics.Lattice((6, 5); boundary = (Periodic(), Closed()))
    op, report = layout(FromTable(t; kinds = [:a, :b]), lat; report = true)
    @test findall(>(0), _op(op, ownership)) == CartesianIndex.([(3, 2), (6, 2)])
    @test _op(op, ownership)[6, 2] == 1 && _op(op, kind) == [:a, :b]
    @test (only(report).dropped, only(report).clipped) == (2, 1)
    # 1D and 3D by the position columns
    @test _op(layout(FromTable((; x = [2]); kinds = [:a]), (4,)), ownership) == [0, 1, 0, 0]
    t3 = (; x = [2], y = [3], z = [1])
    @test findall(>(0), _op(layout(FromTable(t3; kinds = [:a]), (3, 3, 3)), ownership)) ==
        [CartesianIndex(2, 3, 1)]
    # on a hexagonal lattice the positions are Cartesian
    hexl = PottsDynamics.Lattice((12, 12); geometry = Hexagonal())
    q = PottsDynamics.points([Point(8.0, 6 * sqrt(3) / 2)], hexl)
    th = (; x = [first(q)[1]], y = [first(q)[2]])
    @test findall(>(0), _op(layout(FromTable(th; kinds = [:a]), hexl), ownership)) ==
        [CartesianIndex(5, 6)]
end

@testitem "layouts: FromTable takes the nearest site" setup = [LayoutsSetup] tags = [
    :potts,
    :layouts,
] begin
    using PottsDynamics.Layouts
    using Random: MersenneTwister
    n = 12
    site(p, lat) = findall(
        >(0),
        _op(layout(FromTable((; x = [p[1]], y = [p[2]]); kinds = [:a]), lat), ownership)
    )
    # brute force over the lattice, and over its images through periodic edges
    embedding = Dict(
        Hexagonal => (q, r) -> (q + r / 2, r * sqrt(3) / 2), Square => (q, r) -> (q, r),
    )
    function nearest(p, G, images)
        dist(i, a, b) =
            hypot((embedding[G](i[1] + n * a, i[2] + n * b) .- p)...)
        return argmin(CartesianIndices((n, n))) do i
            minimum(dist(i, a, b) for a in images, b in images)
        end
    end
    rounded(q, r) = CartesianIndex(round(Int, q), round(Int, r))
    rng = MersenneTwister(1)
    for G in (Hexagonal, Square), periodic in (false, true)
        edge = periodic ? Periodic() : Closed()
        lat = PottsDynamics.Lattice((n, n); geometry = G(), boundary = (edge, edge))
        images = periodic ? (-1:1) : (0:0)
        differs = 0
        for _ in 1:150
            # (off center; on the closed lattice, away from the edges)
            q, r = periodic ? 0.5 .+ n .* rand(rng, 2) : 2 .+ (n - 3) .* rand(rng, 2)
            p = embedding[G](q, r)
            i = nearest(p, G, images)
            @test site(p, lat) == [i]
            differs += rounded(q, r) != i && !periodic
        end
        # negative control: rounding the indices is wrong for some points, on this lattice
        periodic || @test (differs > 0) == (G === Hexagonal)
    end
    # a point by hand: at the index (5.4, 5.4) the rounded site (5, 5) is 0.69 away, and
    # (6, 5) and (5, 6) are 0.53 away: the first index wins
    hexl = PottsDynamics.Lattice((n, n); geometry = Hexagonal())
    @test site(embedding[Hexagonal](5.4, 5.4), hexl) == [CartesianIndex(6, 5)]
    @test site(embedding[Hexagonal](5.45, 5.35), hexl) == [CartesianIndex(6, 5)]
    @test site(embedding[Hexagonal](5.35, 5.45), hexl) == [CartesianIndex(5, 6)]
end

@testitem "layouts: FromTable passes columns to a problem" setup = [LayoutsSetup] tags = [
    :potts,
    :layouts,
] begin
    using PottsDynamics.Layouts
    @potts_model FromTableProbe begin
        @kinds medium dark light
        @lattice Lattice((20, 20); boundary = Closed(), neighborhood = Moore(1))
        @variables V_target(cell) = 25.0
        @energy cells(dark, light) => (volume - V_target)^2
        @sweep Metropolis(; temperature = 10.0)
    end
    sys = FromTableProbe(; name = :probe)
    t = (; x = [5, 14], y = [5, 14], kind = ["light", "dark"], V_target = [9.0, 30.0])
    op = layout(FromTable(t; radius = 2, columns = (:V_target,)), sys)
    @test _op(op, :V_target) == [9.0, 30.0]
    prob = PottsProblem(sys, op, (0, 2))
    sol = solve(prob, SequentialCPM(); saveat = 1)
    @test sol[:V_target][1] == [9.0, 30.0]
    # negative control: without `columns`, the default
    prob = PottsProblem(sys, layout(FromTable(t; radius = 2), sys), (0, 2))
    @test solve(prob, SequentialCPM(); saveat = 1)[:V_target][1] == [25.0, 25.0]
    # rows with one cluster value are one compartment cell
    c = (; x = [2, 4, 9], y = [2, 2, 9], id = 1:3, cluster = ["a", "b", "a"])
    op = layout(FromTable(c; kinds = [:dark], columns = :cluster), (12, 12))
    @test _op(op, PottsDynamics.cluster) == [1, 2, 1]
end

@testitem "layouts: FromTable refuses a wrong table" setup = [LayoutsSetup] tags = [
    :potts,
    :layouts,
] begin
    using PottsDynamics.Layouts
    refused(msg, f) = (@test_throws ArgumentError f(); @test_throws msg f())
    t = (; x = [1, 2], y = [1, 2], kind = [:a, :b])
    refused("no column `kind`", () -> FromTable((; x = [1], y = [1])))
    refused("no column `x`", () -> FromTable((; kind = [:a], cx = [1])))
    refused("no column `r` (`radius`)", () -> FromTable(t; radius = :r))
    refused("no column `V` (`columns`)", () -> FromTable(t; columns = (:V,)))
    refused("have the lengths", () -> FromTable((; x = [1], y = [1, 2])))
    refused("a table is a `NamedTuple`", () -> FromTable("cells.csv"))
    refused("rows must be `NamedTuple`s", () -> FromTable([1 => 2]))
    refused("`y` holds missing", () -> FromTable((; x = [1], y = [missing], kind = [:a])))
    refused("`x` holds NaN", () -> FromTable((; x = [NaN], y = [1], kind = [:a])))
    refused("a `radius` is", () -> FromTable(t; radius = -1))
    refused("a `radius` is", () -> FromTable(merge(t, (; r = [1, -2])); radius = :r))
    refused("positions x, y, the lattice is 3D", () -> layout(FromTable(t), (4, 4, 4)))
end
