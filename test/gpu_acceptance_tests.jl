# PottsModels acceptance files on device backends (each file's `:device` items, through
# shared/pottsmodels_test_file.jl) and standalone ROCm device IR scan (D-157). The host
# items of these files run in the PottsModels suite; here they would only repeat that work.

# The Boolean-network acceptance file (its device testset runs only where a
# device backend is loaded: here), then discrete components with couplings and model scope
# on the device.
@testitem "boolean network: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module BooleanNetworkOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "boolean_network_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test BooleanNetworkOnDevice.N_ITEMS >= 1
end

# The transfer-counter acceptance file, whose device testset runs only where
# a device backend is loaded (here)
@testitem "transfer counters: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module TransferCountersOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "transfer_counters_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test TransferCountersOnDevice.N_ITEMS >= 1
end

# The column-copy acceptance file (device testsets run only here)
@testitem "column copies: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module ColumnCopiesOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "column_copies_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test ColumnCopiesOnDevice.N_ITEMS >= 1
end

# The custom-rule refresh acceptance file (device testsets run only here)
@testitem "frozen kind refresh bytes: the acceptance file on the device" setup = [
    GpuSetup,
] tags = [
    :potts, :gpu, :device,
] begin
    module FrozenKindRefreshBytesOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "frozen_kind_refresh_bytes_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test FrozenKindRefreshBytesOnDevice.N_ITEMS >= 1
end

# The device-lifecycle acceptance file, whose device testsets run only where
# a device backend is loaded (here).
@testitem "device lifecycle: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module DeviceLifecycleOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "device_lifecycle_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test DeviceLifecycleOnDevice.N_ITEMS >= 1
end

# The OpenVT algorithm comparison on the device: CheckerboardCPM (Float32, on the device)
# against SequentialCPM (CPU) on the reference monolayer's growth, with its negative control.
# Only the device item: the file's CPU items run in the PottsModels suite.
@testitem "openvt algorithms: the device comparison on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module OpenVTAlgorithmsOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test", "openvt_algorithms_tests.jl"
        );
        only = r"on the device"
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test OpenVTAlgorithmsOnDevice.N_ITEMS >= 1
end

# Launch fusion and no counted host traffic in device→device copies. The acceptance file's
# device testsets run only where a device backend is loaded (here).
@testitem "launch fusion: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module LaunchFusionOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "launch_fusion_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test LaunchFusionOnDevice.N_ITEMS >= 1
end

# The library's device wait (D-179). The acceptance file's device testsets (the
# helper on the device, its allocations, results on every gate case; on ROCm hostcalls and
# the read-point timing) run only where a device backend is loaded (here)
@testitem "device wait: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module DeviceWaitOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "device_wait_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test DeviceWaitOnDevice.N_ITEMS >= 1
end

# The ODE-expansion acceptance file; its device testsets run only where a device backend is
# loaded (here).
@testitem "ODE expansion: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module ODEExpansionOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "ode_expansion_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test ODEExpansionOnDevice.N_ITEMS >= 1
end

# The staged-form handover after the fused `before` ran (D-108); device testsets here
@testitem "lifecycle launch fusion: the acceptance file on the device" setup = [
    GpuSetup,
] tags = [
    :potts, :gpu, :device,
] begin
    module LifecycleLaunchFusionOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "lifecycle_launch_fusion_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test LifecycleLaunchFusionOnDevice.N_ITEMS >= 1
end

# A population fold reading `time` inside a cell ODE (unhoisted) on the device (D-119);
# the acceptance file's device testsets run only where a device backend is loaded (here)
@testitem "time fold metal: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module TimeFoldMetalOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "time_fold_metal_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test TimeFoldMetalOnDevice.N_ITEMS >= 1
end

# Kind classes lower to constant kind comparisons, so the class gates compile for
# the device and match the CPU run in Float32 (D-135)
@testitem "kind classes: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module KindClassesOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "kind_classes_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test KindClassesOnDevice.N_ITEMS >= 1
end

# The topology/track acceptance file; its device testset (the ΔH track in
# Float32, no per-MCS sync) runs only where a device backend is loaded (here)
@testitem "topology tracking: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module TopologyTrackingOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "topology_tracking_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test TopologyTrackingOnDevice.N_ITEMS >= 1
end

# The OpenVT Table S1 file; its device testset (contact counts exact, draws per
# daughter and the model's free-surface fraction, CheckerboardCPM in Float32) runs only
# where a device backend is loaded (here)
@testitem "OpenVT Table S1: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module OpenVTTableS1OnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "openvt_table_s1_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test OpenVTTableS1OnDevice.N_ITEMS >= 1
end

# Acceptance files whose device testsets (a cell ODE across cells,
# a partner killed during a device run, boundaries and the schedule) were not wired into the
# GPU group before D-157; they run only where a device backend is loaded (here)
@testitem "cell ODE Jacobi: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module CellODEJacobiOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "cell_ode_jacobi_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test CellODEJacobiOnDevice.N_ITEMS >= 1
end

@testitem "killing copy energy: the acceptance file on the device" setup = [
    GpuSetup,
] tags = [
    :potts, :gpu, :device,
] begin
    module KillingCopyEnergyOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "killing_copy_energy_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test KillingCopyEnergyOnDevice.N_ITEMS >= 1
end

@testitem "boundary schedule: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module BoundaryScheduleOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "boundary_schedule_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test BoundaryScheduleOnDevice.N_ITEMS >= 1
end

# The Seifert (1991) vesicles: a batch over the adhesion strength (its item runs only where a
# device backend is loaded: here)
@testitem "Seifert vesicle: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module SeifertOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "seifert1991_device_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test SeifertOnDevice.N_ITEMS >= 1
end

# The Mulberry (2020) layers: neighbor means and batches with the rate equations and with the
# jumps (its item runs only where a device backend is loaded: here)
@testitem "Mulberry layers: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module MulberryOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "mulberry2020_device_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test MulberryOnDevice.N_ITEMS >= 1
end

# Wave pinning (Mori et al. 2008): a batch over the total and a moving cell (its item runs only
# where a device backend is loaded: here)
@testitem "Mori wave pinning: the acceptance file on the device" setup = [GpuSetup] tags = [
    :potts, :gpu, :device,
] begin
    module MoriOnDevice
    include(joinpath(@__DIR__, "shared", "pottsmodels_test_file.jl"))
    const N_ITEMS = PottsModelsTestFile.run_file(
        @__MODULE__,
        joinpath(
            @__DIR__, "..", "lib", "PottsModels", "test",
            "acceptance", "mori2008_device_tests.jl"
        );
        tags = [:device]
    )
    end
    # the filter selected at least one item: a typo cannot make this item vacuous
    @test MoriOnDevice.N_ITEMS >= 1
end

# A model with 32 or more copied cell columns (`kind` and 31 or more variables): the
# lifecycle's walk over the columns is device code past the length that Base's `map`
# specializes (test/many_cell_vars_tests.jl)
@testitem "many cell variables: divide, remove, transition, create on the device" setup = [
    GpuSetup, ManyCellVarsSetup,
] tags = [
    :potts, :gpu, :device,
] begin
    sol = solve(
        mv_problem(; T = Float32), CheckerboardCPM();
        backend = PottsDevices.device_backend(), save_everystep = true
    )
    @test eltype(sol.u[end].cell.a1) === Float32
    mv_check(sol)
end

# `@create … at = Weighted(w; within)`: the race on the device draws the sites of the CPU
# oracle, and a batch those of its solo runs (test/create_weighted_tests.jl has the CPU
# items). The scan at the end of this file checks the IR of its kernels: no `double` and no
# call into the Julia runtime.
@testitem "weighted creation: the race on the device" setup = [
    GpuSetup, CreateWeightedSetup,
] tags = [
    :potts, :gpu, :device,
] begin
    using PottsDynamics.CorePotts: CorePotts
    using SciMLBase: SciMLBase, ReturnCode
    backend = PottsDevices.device_backend()
    kw = (; backend, save_everystep = false)
    # one site per MCS, against the oracle and a run on the CPU
    n = 200
    w = cw_weights((8, 8))
    prob = cw_problem(CWPoint(; name = :cw), w; T = Float32, tspan = (0, n), seed = 3)
    sol = solve(prob, CW_CB; backend, saveat = 1)
    @test eltype(sol.u[end].site.w) === Float32
    sites = [cw_site(u) for u in sol.u[2:end]]
    key = init(prob, CW_CB; CW_KW...).key
    @test sites == [cw_oracle(Float32.(w), key, m, 1) for m in 0:(n - 1)]
    @test sites == first(cw_run(prob, CW_CB, n))
    # the region, the owner, the position and the MCS in the weight; replicas
    m = 40
    prob = cw_problem(
        CWLog(; name = :cw), cw_weights((12, 10)); T = Float32, tspan = (0, m + 2),
        capacity = m + 4
    )
    # a batch of `probs` against the solo runs on the device, at each save (the CPU refuses
    # a batch; its host form is in create_weighted_tests.jl)
    function check_batch(probs, solos; kw...)
        PottsDevices.on_device() || return nothing
        # replica 0: an ensemble numbers a trajectory again that has its problem's replica
        base = remake(first(probs); replica = 0)
        batch = solve(
            SciMLBase.EnsembleProblem(base; prob_func = (p, ctx) -> probs[ctx.sim_id]),
            CW_CB, CorePotts.EnsembleBatched(); trajectories = length(probs), kw...
        )
        owners(us) = [Array(u.ownership) for u in us]
        kinds(us) = [Array(u.cell.kind) for u in us]
        for (b, x) in zip(batch.u, solos)
            @test b.retcode == x.retcode
            @test owners(b.u[end:end]) == owners(x.u[end:end])
            # a failed run ends at a read point of the status word: its last state only
            x.retcode == ReturnCode.Failure && continue
            @test b.t == x.t
            @test cw_stats(b) == cw_stats(x)
            @test owners(b.u) == owners(x.u)
            @test kinds(b.u) == kinds(x.u)
        end
        return nothing
    end
    # the last replica has negative weights: its run fails, and the others run on
    probs = cw_replicas(prob)
    solos = @test_logs (:warn, r"weight of a site") match_mode = :any map(probs) do q
        solve(q, CW_CB; kw...)
    end
    @test [x.retcode == ReturnCode.Success for x in solos] == [1, 1, 1, 1, 1, 0]
    for (q, x) in zip(probs[1:5], solos)
        u = solve(q, CW_CB; save_everystep = false).u[end]
        @test cw_sites(x.u[end], m) == cw_sites(u, m)
    end
    check_batch(probs, solos; kw...)
    # the region and the ball of the new cell (radius > 0), by lattice, at each MCS
    v = cw_weights((20, 16))
    @testset "$name" for (name, disc) in CW_DISCS[2:end]
        prob = cw_problem(
            CWDisc(; name = :cw, disc...), v; T = Float32, tspan = (0, 40), capacity = 8
        )
        probs = [
            remake(prob; replica = r, p = [:reach => 3.0 + r / 2, :rcell => 1.0 + r / 2])
                for r in 1:3
        ]
        solos = [solve(q, CW_CB; backend, saveat = 1) for q in probs]
        for (q, x) in zip(probs, solos)
            c = solve(q, CW_CB; saveat = 1)
            @test all(>(1), [count(!=(0), Array(u.ownership)) for u in x.u[2:end]])
            @test [Array(u.ownership) for u in x.u] == [u.ownership for u in c.u]
            @test [Array(u.cell.kind) for u in x.u] == [u.cell.kind for u in c.u]
        end
        check_batch(probs, solos; backend, saveat = 1)
    end
    # no weight: no cell; a bad weight: the run fails, and the site is not drawn
    sol = solve(cw_problem(CWPoint(; name = :cw), zeros(8, 8); T = Float32), CW_CB; kw...)
    @test sol.stats.lifecycle.create_empty == 100 && sol.retcode == ReturnCode.Success
    for bad in (-1.0, NaN)
        w = ones(8, 8)
        w[1, 1] = bad
        q = cw_problem(CWPoint(; name = :cw), w; T = Float32, tspan = (0, 3))
        sol = @test_logs (:warn, r"weight of a site") match_mode = :any solve(
            q, CW_CB; kw...
        )
        @test sol.retcode == ReturnCode.Failure && cw_site(sol.u[end]) > 1
    end
end

# `EnsembleBatched` on a lattice with a domain: four fields that stop at the domain edge, a
# stiff component in each cell, a weighted creation, frozen kinds and observables in one
# batch, bit for bit the solo runs (test/masked_batch_tests.jl has the CPU items)
@testitem "a batch on a masked domain: a multiscale model on the device" setup = [
    GpuSetup, MaskedBatchSetup,
] tags = [
    :potts, :gpu, :device, :gpu_only,
] begin
    CP = CorePotts
    backend = PottsDevices.device_backend()
    verdicts() = isdefined(Main, :DeviceIRScan) ?
        Base.invokelatest(Main.DeviceIRScan.verdicts) : ()
    compiled = Set(first.(verdicts()))
    R, N = 8, 30
    @testset "$(nameof(typeof(geometry)))" for geometry in (Square(), Hexagonal())
        prob = mb_problem(; geometry, T = Float32)
        domain = prob.lattice.mask
        probs = mb_replicas(prob, R)
        B = CP._batch_build(probs, MB_CB; backend, MB_NOSAVE..., observe = MB_OBSERVE)
        mask = B.integs[1].ctx.lattice.mask
        @test !(mask isa Array) && all(ig -> ig.ctx.lattice.mask === mask, B.integs)
        # the sweep, the fields, the components and the lifecycle, all in batched launches
        @test B.phases && B.whole
        entries = mb_entries(B.order)
        @test !any(e -> e isa CP._ReplicaPhase, entries)
        @test count(e -> e isa CP.BatchedFieldCache, entries) == 1
        foreach(_ -> CP._bstep!(B), 1:N)
        values = CP._batch_observed(B.observer, B.integs)
        solos = [init(q, MB_CB; backend, MB_NOSAVE...) for q in probs]
        for (r, (b, s)) in enumerate(zip(B.integs, solos))
            foreach(_ -> step!(s), 1:N)
            @test isempty(mb_differ(b.state, s.state))
            foreach(CP._fold_all!, (b, s))
            @test mb_counts(b) == mb_counts(s)
            @test b.stats.committed == s.stats.committed > 0
            @test Array(b.ctx.mobility.frozen) == Array(s.ctx.mobility.frozen)
            σ, volume = Array(s.state.ownership), Array(s.state.cell.volume)
            o = values(r)
            folds = mb_folds(σ, volume, domain)
            @test (; medium = o.medium[N], alive = o.alive[N]) == folds
            @test all(σ[.!domain] .== 0)
        end
        total = mapreduce(mb_counts, (a, b) -> map(+, a, b), solos)
        @test all(>(0), (total.divisions, total.removals))
        @test all(>(0), (total.transitions, total.creations))
        # a warm batched MCS allocates nothing of ours
        stepped(B) = @allocated CP._bstep!(B)
        C = CP._batch_build(probs, MB_CB; backend, MB_NOSAVE...)
        foreach(_ -> stepped(C), 1:6)
        @test PottsDevices.launches_only(minimum(stepped(C) for _ in 1:6))
    end
    # `solve`: the trajectories of the ensemble, and a trajectory with another domain
    prob = mb_problem(; T = Float32)
    less = copy(prob.lattice.mask)
    less[findfirst(less)] = false
    other = mb_problem(; T = Float32, domain = less)
    alg = CP.EnsembleBatched(; observe = MB_OBSERVE, every = 5)
    kw = (; backend, trajectories = 4, save_everystep = false)
    ens = SciMLBase.EnsembleProblem(prob)
    a = solve(ens, MB_CB, alg; kw...)
    b = solve(ens, MB_CB, SciMLBase.EnsembleSerial(); kw...)
    for (x, y) in zip(a.u, b.u)
        @test x.retcode == y.retcode == ReturnCode.Success
        @test isempty(mb_differ(x.u[end], y.u[end]))
        @test x.observables.t == 5:5:30
    end
    mixed = SciMLBase.EnsembleProblem(
        prob; prob_func = (q, ctx) -> ctx.sim_id == 3 ? other : q
    )
    @test_throws "lattice differs from the first's" solve(mixed, MB_CB, alg; kw...)
    # each verdict: the kernel, its lines with `double`, its calls into the Julia runtime
    if PottsDevices.device_name() in ("rocm", "cuda")
        mine = filter(r -> !(r[1] in compiled), collect(verdicts()))
        @test !isempty(mine)
        @test isempty([r[1] => r[2] for r in mine if !isempty(r[2])])
        @test isempty([r[1] => r[3] for r in mine if !isempty(r[3])])
        @info "device IR (a batch on a masked domain)" kernels = length(mine)
    end
end

# D-157, ROCm: no `double` in any kernel this suite compiled (each kernel is checked when
# it is built; shared/device_ir_scan.jl). It is an item of its own, tagged `:device_scan`:
# it reports the verdicts after every other device item, in the process that compiled
# those kernels (the last pass of test/runner/PottsTestRunner.jl).
@testitem "device IR: no double in any kernel this suite compiled (ROCm)" setup = [
    GpuSetup,
] tags = [
    :potts, :gpu, :device, :gpu_only, :device_scan,
] begin
    if PottsDevices.device_name() in ("rocm", "cuda")
        isdefined(Main, :DeviceIRScan) ||
            Base.include(Main, joinpath(@__DIR__, "shared", "device_ir_scan.jl"))
        Base.invokelatest(Main.DeviceIRScan.check, "PottsDynamics")
    end
end
