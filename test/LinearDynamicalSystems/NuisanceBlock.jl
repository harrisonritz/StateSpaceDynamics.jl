#=============================================================================
A held nuisance block beside a Gaussian LDS: `NuisanceBlock`, `NuisanceLDS`.

The joint smoother of `[x; z]` and the signal model's own M-step on the
statistics of `y − C_n z` (and `x_{t+1} − L ν_t`). Tested against the joint
Gaussian model it describes, against the signal model alone where the block
cannot matter, and on a simulated signal with low-rank autocorrelated
interference, where the held block is what separates the two.

Self-contained (its fixtures are `nb_*`).
=============================================================================#

using Test, StateSpaceDynamics, LinearAlgebra, Random, StableRNGs, Statistics
const NBSSD = StateSpaceDynamics

nb_rot(ρ, θ) = ρ .* [cos(θ) -sin(θ); sin(θ) cos(θ)]
nb_nondecreasing(trace) = all(diff(collect(trace)) .>= -1e-8 * abs(last(trace)))

function nb_state(k; B=zeros(k, 0), kwargs...)
    A = k == 2 ? nb_rot(0.9, 0.25) : Matrix(0.8I, k, k)
    return GaussianStateModel(;
        A,
        Q=Matrix(0.1I, k, k),
        b=zeros(k),
        x0=zeros(k),
        P0=Matrix(1.0I, k, k),
        B,
        kwargs...,
    )
end

# Slow, strongly autocorrelated interference on `m` latents.
function nb_block(rng, p, m; C=randn(rng, p, m), kwargs...)
    A = Matrix(Diagonal(range(0.97, 0.7; length=m)))
    Q = Matrix(Diagonal(range(0.6, 0.3; length=m)))
    return NuisanceBlock(; C, A, Q, kwargs...)
end

# The joint Gaussian LDS a signal model and a block describe, for simulating.
function nb_truth(sm, C, block; noise=0.5, cross=zeros(size(C, 2), size(block.C, 2)))
    k, m = size(C, 2), size(block.C, 2)
    p = size(C, 1)
    signal = LinearDynamicalSystem(
        sm, GaussianObservationModel(; C=copy(C), R=Matrix(noise * I, p, p), d=zeros(p))
    )
    model = NuisanceLDS(signal, block)
    model.cross .= cross
    return joint_model(model)
end

function nb_signal(rng, p, k; kind=:gaussian, r=p, B=zeros(k, 0), gauge=:bound, kwargs...)
    sm = nb_state(k; B, kwargs...)
    if kind === :gaussian
        om = GaussianObservationModel(;
            C=randn(rng, p, k), R=Matrix(1.0I, p, p), d=zeros(p)
        )
        return LinearDynamicalSystem(sm, om)
    end
    Φ = Matrix(qr(randn(rng, p, r)).Q)[:, 1:r]
    H = randn(rng, r, k)
    if kind === :constrained
        om = ConstrainedGaussianObservationModel(; basis=Φ, H, R=Matrix(1.0I, p, p))
        return LinearDynamicalSystem(sm, om)
    end
    prior = KernelPrior([
        Kernel(Matrix(1.0I, r, r); name="identity"),
        Kernel(randn(rng, r, 2); name="low", factor=true),
    ])
    om = ConstrainedKernelGaussianObservationModel(;
        basis=Φ, prior, H, R=Matrix(1.0I, p, p), gauge
    )
    return LinearDynamicalSystem(sm, om)
end

function nb_kernels(d)
    return KernelPrior([
        Kernel(Matrix(1.0I, d, d); name="noise"),
        Kernel([exp(-(i - j)^2 / 4) for i in 1:d, j in 1:d]; name="smooth"),
    ])
end

@testset "NuisanceBlock: the bound is the joint model's" begin
    rng = StableRNG(101)
    p, k, m, q = 7, 2, 3, 2
    block = nb_block(rng, p, m)
    truth = nb_truth(nb_state(k), randn(rng, p, k), block)
    ys = rand(rng, truth, fill(40, 5))[2]
    ux = [randn(rng, q, 40) for _ in 1:5]

    # With a Gaussian emission and no priors the smoother is exact, so the
    # bound is the log-likelihood of the joint model of [x; z] ...
    model = NuisanceLDS(nb_signal(rng, p, k; B=0.3 .* randn(rng, k, q)), block)
    @test elbo(model, ys; ux) ≈ loglikelihood(joint_model(model), ys; ux) rtol = 1e-10
    @test loglikelihood(model, ys; ux) ≈ loglikelihood(joint_model(model), ys; ux)
    # ... also with a cross block of the process noise and a scaled block,
    model.cross .= 0.3 .* randn(rng, k, m)
    model.block.scale = 1.8
    joint = joint_model(model)
    @test elbo(model, ys; ux) ≈ loglikelihood(joint, ys; ux) rtol = 1e-10
    # which is the model the docstring writes down.
    Qn = 1.8 .* block.Q
    @test joint.state_model.A == cat(model.signal.state_model.A, block.A; dims=(1, 2))
    @test joint.state_model.Q[1:k, (k + 1):end] ≈ model.cross * Qn
    @test joint.state_model.Q[1:k, 1:k] ≈
        model.signal.state_model.Q + model.cross * Qn * model.cross'
    @test joint.state_model.Q[(k + 1):end, (k + 1):end] ≈ Qn
    @test joint.state_model.P0[(k + 1):end, (k + 1):end] ≈ 1.8 .* block.P0
    @test iszero(joint.state_model.B[(k + 1):end, :])
    @test joint.obs_model.C == hcat(model.signal.obs_model.C, block.C)

    # The split smoother is the joint one.
    out = smooth(model, ys; ux)
    xs, _ = smooth(joint, ys; ux)
    @test out.x[2] ≈ xs[2][1:k, :] && out.z[2] ≈ xs[2][(k + 1):end, :]
    @test out.nuisance[3] ≈ block.C * out.z[3]
    one_trial = smooth(model, ys[1]; ux=ux[1])
    @test one_trial.x ≈ out.x[1] && size(one_trial.nuisance) == size(ys[1])
end

@testset "NuisanceBlock: a block that cannot matter changes nothing" begin
    rng = StableRNG(102)
    p, k, m = 8, 2, 2
    truth = nb_truth(nb_state(k), randn(rng, p, k), nb_block(rng, p, m))
    ys = rand(rng, truth, fill(40, 6))[2]
    builders = (
        gaussian=() -> nb_signal(StableRNG(5), p, k),
        constrained=() -> nb_signal(StableRNG(5), p, k; kind=:constrained, r=5),
        kernel=() -> nb_signal(StableRNG(5), p, k; kind=:kernel, r=5),
        moment=() -> nb_signal(StableRNG(5), p, k; kind=:kernel, r=5, gauge=:moment),
        dynamics=() -> nb_signal(
            StableRNG(5),
            p,
            k;
            kind=:constrained,
            r=5,
            A_prior=KernelMNPrior(nb_kernels(5), nb_kernels(5)),
            Q_prior=KernelIWPrior(nb_kernels(5)),
        ),
    )
    for (name, build) in pairs(builders)
        alone = build()
        expected = fit!(alone, ys; max_iter=8, tol=0.0, progress=false)
        # a block that does not load on the observations, and one with no latents
        silent = nb_block(StableRNG(6), p, m; C=zeros(p, m))
        empty = NuisanceBlock(; C=zeros(p, 0), A=zeros(0, 0), Q=zeros(0, 0))
        for block in (silent, empty)
            model = NuisanceLDS(build(), block)
            trace = fit!(model, ys; max_iter=8, tol=0.0, progress=false)
            fitted = model.signal
            @testset "$name, $(size(block.C, 2)) latents" begin
                @test collect(trace) ≈ collect(expected) rtol = 1e-9
                @test fitted.obs_model.C ≈ alone.obs_model.C rtol = 1e-7
                @test fitted.obs_model.R ≈ alone.obs_model.R rtol = 1e-7
                @test fitted.state_model.A ≈ alone.state_model.A rtol = 1e-7
                @test fitted.state_model.Q ≈ alone.state_model.Q rtol = 1e-7
            end
        end
    end
end

@testset "NuisanceBlock: held to the bit, the bound never decreases" begin
    rng = StableRNG(103)
    p, k, m, q = 8, 2, 2, 1
    block0 = nb_block(rng, p, m)
    truth = nb_truth(nb_state(k), randn(rng, p, k), block0)
    ys = rand(rng, truth, fill(40, 6))[2]
    ys_test = rand(rng, truth, fill(40, 2))[2]
    for kind in (:gaussian, :constrained, :kernel),
        options in
        ((;), (; fit_scale=true), (; fit_cross=true), (; fit_scale=true, fit_cross=true))

        block = nb_block(StableRNG(7), p, m; C=copy(block0.C), b=[0.01, -0.02])
        held = deepcopy(block)
        model = NuisanceLDS(nb_signal(StableRNG(8), p, k; kind, r=6), block; options...)
        trace = fit!(
            model, ys; max_iter=25, tol=0.0, progress=false, y_test=ys_test, test_every=6
        )
        @testset "$kind $(keys(options))" begin
            for field in (:C, :A, :Q, :b, :x0, :P0)
                @test getfield(block, field) == getfield(held, field)
            end
            @test get(options, :fit_scale, false) != (block.scale == 1)
            @test get(options, :fit_cross, false) != iszero(model.cross)
            @test nb_nondecreasing(trace)
            @test elbo(model, ys) ≈ last(trace) rtol = 1e-10
            @test trace.test_iters == [1, 7, 13, 19, 25]
            @test last(trace.test) ≈ elbo(model, ys_test) rtol = 1e-10
            # the joint model keeps its zero blocks
            sm = joint_model(model).state_model
            @test iszero(sm.A[1:k, (k + 1):end]) && iszero(sm.A[(k + 1):end, 1:k])
            @test iszero(sm.P0[1:k, (k + 1):end])
            get(options, :fit_cross, false) || @test iszero(sm.Q[1:k, (k + 1):end])
        end
    end

    # A callback sees the model at every scored iterate and can stop the fit.
    model = NuisanceLDS(nb_signal(StableRNG(8), p, k), nb_block(StableRNG(7), p, m))
    seen = Int[]
    trace = fit!(
        model,
        ys;
        max_iter=20,
        tol=0.0,
        progress=false,
        callback=(mod, i) -> (push!(seen, i); mod === model && i == 4),
    )
    @test seen == 1:4 && length(trace) == 4
end

@testset "NuisanceBlock: each step is the maximiser it claims to be" begin
    # At a fixed q(x, z) the expected complete-data log-likelihood is the bound
    # less the entropy; the signal's M-step, then `cross`, then `scale` must
    # each not lower it, and each must be a maximum in its own parameters.
    rng = StableRNG(104)
    p, k, m, q = 6, 2, 2, 1
    block = nb_block(rng, p, m)
    truth = nb_truth(
        nb_state(k),
        randn(rng, p, k),
        nb_block(StableRNG(9), p, m; C=copy(block.C), scale=2.0);
        cross=[0.5 0.0; 0.0 -0.4],
    )
    ys = rand(rng, truth, fill(50, 6))[2]
    ux = [randn(rng, q, 50) for _ in 1:6]
    model = NuisanceLDS(
        nb_signal(rng, p, k; B=0.2 .* randn(rng, k, q)),
        block;
        fit_scale=true,
        fit_cross=true,
    )
    fit!(model, ys; ux, max_iter=3, tol=0.0, progress=false)
    state = NBSSD._nuisance_fit_state(model, ys; ux)
    NBSSD._nuisance_estep!(state)
    # the bound at the held q, for the model's current parameters
    function value()
        NBSSD._signal_statistics!(state.suf_s, model, state.suf, state.mom)
        return NBSSD._nuisance_bound!(state)
    end
    before = value()
    NBSSD.mstep!(model.signal, state.suf_s, state.sws_s)
    after_signal = value()
    @test after_signal >= before - 1e-9 * abs(before)
    sm, om = model.signal.state_model, model.signal.obs_model
    for target in (sm.A, sm.b, sm.B, om.C, om.d)
        saved = copy(target)
        for _ in 1:5
            target .= saved .+ 1e-3 .* randn(rng, size(target)...)
            @test value() <= after_signal + 1e-9 * abs(after_signal)
        end
        target .= saved
    end
    NBSSD._update_nuisance_cross!(model, state.suf, state.mom)
    after_cross = value()
    @test after_cross >= after_signal - 1e-9 * abs(after_signal)
    saved = copy(model.cross)
    for _ in 1:5
        model.cross .= saved .+ 1e-3 .* randn(rng, k, m)
        @test value() <= after_cross + 1e-9 * abs(after_cross)
    end
    model.cross .= saved
    NBSSD._update_nuisance_scale!(model, state.suf, state.mom)
    after_scale = value()
    @test after_scale >= after_cross - 1e-9 * abs(after_cross)
    best = model.block.scale
    for factor in (0.98, 1.02)
        model.block.scale = best * factor
        @test value() <= after_scale
    end
    model.block.scale = best
end

@testset "NuisanceBlock: the scale and the cross block are recovered" begin
    rng = StableRNG(105)
    p, k, m = 10, 2, 2
    C = randn(rng, p, k)
    block = nb_block(rng, p, m)
    loud = nb_block(StableRNG(9), p, m; C=copy(block.C), scale=4.0)
    L = [0.6 0.0; 0.0 -0.5]
    truth = nb_truth(nb_state(k), C, loud; cross=L)
    ys = rand(rng, truth, fill(200, 10))[2]
    start() = LinearDynamicalSystem(
        nb_state(k),
        GaussianObservationModel(;
            C=C .+ 0.2 .* randn(StableRNG(10), p, k), R=Matrix(1.0I, p, p), d=zeros(p)
        ),
    )

    free = NuisanceLDS(start(), deepcopy(block); fit_scale=true, fit_cross=true)
    fit!(free, ys; max_iter=60, tol=0.0, progress=false)
    @test free.block.scale ≈ 4.0 rtol = 0.2
    # `x` has a free gauge, `C L` does not
    @test free.signal.obs_model.C * free.cross ≈ C * L rtol = 0.25

    # Held at independence, the cross statistic says so: the innovations of the
    # two blocks are canonically correlated well beyond its sampling error ...
    held = NuisanceLDS(start(), deepcopy(block); fit_scale=true)
    fit!(held, ys; max_iter=60, tol=0.0, progress=false)
    stat = nuisance_cross(held, ys)
    @test stat.n == 10 * 199
    @test size(stat.covariance) == (k, m) && length(stat.canonical) == min(k, m)
    @test stat.canonical[1] > 0.3
    @test loglikelihood(free, ys) > loglikelihood(held, ys) + 20
    # ... and is within it for data whose blocks are independent.
    independent = rand(rng, nb_truth(nb_state(k), C, loud), fill(200, 10))[2]
    null = NuisanceLDS(start(), deepcopy(block); fit_scale=true)
    fit!(null, independent; max_iter=60, tol=0.0, progress=false)
    @test nuisance_cross(null, independent).canonical[1] < 5 / sqrt(10 * 199)
end

@testset "NuisanceBlock: the held block separates signal from interference" begin
    # A signal LDS, low-rank autocorrelated interference and white noise; the
    # block is fitted to a recording of the interference alone.
    rng = StableRNG(106)
    p, k, m = 16, 2, 3
    C = randn(rng, p, k)
    interference = nb_block(rng, p, m; C=3.0 .* randn(rng, p, m))
    truth = nb_truth(nb_state(k), C, interference; noise=0.5)
    xs, ys = rand(rng, truth, fill(120, 12))
    xs_test, ys_test = rand(rng, truth, fill(120, 6))
    signal_of(x) = C * x[1:k, :]

    # the "empty room": the same interference and white noise, no signal
    room = LinearDynamicalSystem(
        GaussianStateModel(;
            A=copy(interference.A),
            Q=copy(interference.Q),
            b=zeros(m),
            x0=zeros(m),
            P0=copy(interference.P0),
        ),
        GaussianObservationModel(;
            C=copy(interference.C), R=Matrix(0.5I, p, p), d=zeros(p)
        ),
    )
    recording = rand(rng, room, fill(120, 12))[2]
    room_fit = LinearDynamicalSystem(
        GaussianStateModel(;
            A=Matrix(0.8I, m, m),
            Q=Matrix(0.3I, m, m),
            b=zeros(m),
            x0=zeros(m),
            P0=Matrix(1.0I, m, m),
        ),
        GaussianObservationModel(;
            C=interference.C .+ randn(StableRNG(11), p, m), R=Matrix(1.0I, p, p), d=zeros(p)
        ),
    )
    fit!(room_fit, recording; max_iter=80, tol=0.0, progress=false)
    block = NuisanceBlock(room_fit)
    @test block.P0 ≈ block.A * block.P0 * block.A' + block.Q        # stationary

    start(n) = LinearDynamicalSystem(
        GaussianStateModel(;
            A=Matrix(0.8I, n, n),
            Q=Matrix(0.1I, n, n),
            b=zeros(n),
            x0=zeros(n),
            P0=Matrix(1.0I, n, n),
        ),
        GaussianObservationModel(;
            C=hcat(C, randn(StableRNG(12), p, n - k)) .+ 0.3 .* randn(StableRNG(13), p, n),
            R=Matrix(1.0I, p, p),
            d=zeros(p),
        ),
    )
    alone = start(k)                      # the signal's latents only
    wide = start(k + m)                   # as many free latents as the truth has
    with_block = NuisanceLDS(start(k), block; fit_scale=true)
    for model in (alone, wide, with_block)
        fit!(model, ys; max_iter=80, tol=0.0, progress=false)
    end

    # The signal's part of held-out observations, from each model's latents.
    function signal_error(estimate)
        num = sum(
            sum(abs2, estimate[i] .- signal_of(xs_test[i])) for i in eachindex(ys_test)
        )
        return num / sum(sum(abs2, signal_of(x)) for x in xs_test)
    end
    latent_part(lds) = [lds.obs_model.C * x for x in smooth(lds, ys_test)[1]]
    held = smooth(with_block, ys_test)
    errors = (
        alone=signal_error(latent_part(alone)),
        wide=signal_error(latent_part(wide)),
        block=signal_error([with_block.signal.obs_model.C * x for x in held.x]),
    )
    @test errors.block < 0.5
    @test errors.block < errors.alone / 4
    @test errors.block < errors.wide / 4
    # the interference is what the block takes
    taken = sum(
        sum(abs2, held.nuisance[i] .- interference.C * xs_test[i][(k + 1):end, :]) for
        i in eachindex(ys_test)
    )
    @test taken < 0.2 * sum(sum(abs2, interference.C * x[(k + 1):end, :]) for x in xs_test)

    # The signal's own spectrum and loading subspace, where the dimensions match.
    spectrum_error(A) = minimum(
        norm(sort(eigvals(A); by=imag) .- sort(eigvals(nb_state(k).A); by=imag)) for
        _ in 1:1
    )
    angle(Ca) = maximum(acos.(clamp.(svdvals(qr(Ca).Q[:, 1:k]' * qr(C).Q[:, 1:k]), -1, 1)))
    @test spectrum_error(with_block.signal.state_model.A) < 0.1
    @test spectrum_error(with_block.signal.state_model.A) <
        spectrum_error(alone.state_model.A) / 2
    @test angle(with_block.signal.obs_model.C) < 0.2
    @test angle(with_block.signal.obs_model.C) < angle(alone.obs_model.C) / 2
    # and the held-out data prefer it to the signal's latents alone
    @test loglikelihood(with_block, ys_test) > loglikelihood(alone, ys_test)
end

@testset "NuisanceBlock: construction and what it refuses" begin
    rng = StableRNG(107)
    p, k, m = 6, 2, 2
    block = nb_block(rng, p, m)
    @test block.P0 ≈ block.A * block.P0 * block.A' + block.Q
    @test block.scale == 1 && iszero(block.b) && iszero(block.x0)
    @test_throws ArgumentError NuisanceBlock(;
        C=randn(rng, p, m), A=[1.1 0; 0 0.5], Q=Matrix(1.0I, m, m)
    )
    unstable = NuisanceBlock(;
        C=randn(rng, p, m), A=[1.1 0; 0 0.5], Q=Matrix(1.0I, m, m), P0=Matrix(2.0I, m, m)
    )
    @test unstable.P0 == Matrix(2.0I, m, m)
    @test_throws DimensionMismatch NuisanceBlock(;
        C=randn(rng, p, m), A=zeros(3, 3), Q=Matrix(1.0I, m, m)
    )
    @test_throws ArgumentError NuisanceBlock(;
        C=randn(rng, p, m), A=zeros(m, m), Q=zeros(m, m)
    )
    @test_throws ArgumentError NuisanceBlock(;
        C=randn(rng, p, m), A=zeros(m, m), Q=Matrix(1.0I, m, m), scale=0
    )

    signal = nb_signal(rng, p, k)
    @test_throws DimensionMismatch NuisanceLDS(signal, nb_block(rng, p + 1, m))
    poisson = LinearDynamicalSystem(
        nb_state(k), PoissonObservationModel(; C=randn(rng, p, k), d=zeros(p))
    )
    @test_throws ArgumentError NuisanceLDS(poisson, block)
    grouped = nb_signal(rng, p, k)
    grouped.obs_model.depends_on = (R=[1, 2],)
    @test_throws ArgumentError NuisanceLDS(grouped, block)
    model = NuisanceLDS(signal, block)
    @test_throws ArgumentError elbo(model, randn(rng, p, 10); depends_on=(R=[1],))
    @test occursin("2 signal + 2 held", sprint(show, model))
    @test size(model.cross) == (k, m) && iszero(model.cross)

    # From a fitted model: its inputs must be absent, its initial state is the
    # stationary one unless asked for as fitted.
    source = LinearDynamicalSystem(
        GaussianStateModel(;
            A=[0.9 0.1; 0.0 0.5],
            Q=[0.4 0.1; 0.1 0.3],
            b=[0.1, 0.0],
            x0=[1.0, 2.0],
            P0=Matrix(3.0I, m, m),
        ),
        GaussianObservationModel(; C=randn(rng, p, m), R=Matrix(1.0I, p, p), d=ones(p)),
    )
    made = NuisanceBlock(source)
    @test made.C == source.obs_model.C && made.A == source.state_model.A
    @test made.x0 ≈ made.A * made.x0 + made.b
    @test made.P0 ≈ made.A * made.P0 * made.A' + made.Q
    as_fitted = NuisanceBlock(source; stationary=false)
    @test as_fitted.x0 == [1.0, 2.0] && as_fitted.P0 == Matrix(3.0I, m, m)
    driven = LinearDynamicalSystem(
        GaussianStateModel(;
            A=[0.9 0.1; 0.0 0.5],
            Q=[0.4 0.1; 0.1 0.3],
            b=zeros(m),
            x0=zeros(m),
            P0=Matrix(1.0I, m, m),
            B=ones(m, 1),
        ),
        GaussianObservationModel(; C=randn(rng, p, m), R=Matrix(1.0I, p, p), d=zeros(p)),
    )
    @test_throws ArgumentError NuisanceBlock(driven)
end

@testset "NuisanceBlock: the block's noise fitted under a prior" begin
    rng = StableRNG(41)
    p, k, m = 8, 2, 2
    truth_block = nb_block(rng, p, m)
    C = randn(rng, p, k)
    truth = nb_truth(nb_state(k), C, truth_block)
    _, y = rand(StableRNG(42), truth, fill(60, 40))

    # The prior is centred on a block with the wrong noise: twice the true
    # process noise and a shifted, inflated start.
    function wrong()
        return NuisanceBlock(;
            C=copy(truth_block.C),
            A=copy(truth_block.A),
            Q=2 .* truth_block.Q,
            x0=fill(0.5, m),
            P0=3 .* truth_block.P0,
        )
    end
    function fitted(count; iters=60)
        block = wrong()
        model = NuisanceLDS(
            nb_signal(StableRNG(43), p, k),
            block;
            noise_prior=NuisanceNoisePrior(block; count),
        )
        trace = fit!(model, y; max_iter=iters, tol=-Inf, progress=false)
        return model, trace
    end

    # The bound (with the prior's log density) never decreases, and the block's
    # loading and dynamics are untouched.
    model, trace = fitted(50.0)
    @test nb_nondecreasing(trace)
    @test model.block.C == truth_block.C && model.block.A == truth_block.A

    # A weak prior lets the data correct the noise; a strong one holds the block.
    weak, _ = fitted(1.0)
    held, _ = fitted(1e9)
    err(Q) = norm(Q .- truth_block.Q) / norm(truth_block.Q)
    @test err(weak.block.Q) < 0.35 < err(2 .* truth_block.Q)
    @test norm(weak.block.x0) < 0.45 < norm(fill(0.5, m))
    @test held.block.Q ≈ 2 .* truth_block.Q rtol = 1e-5
    @test held.block.x0 ≈ fill(0.5, m) rtol = 1e-5
    @test held.block.P0 ≈ 3 .* truth_block.P0 rtol = 1e-5
    # ... as a block without the prior does.
    plain = NuisanceLDS(nb_signal(StableRNG(43), p, k), wrong())
    fit!(plain, y; max_iter=60, tol=-Inf, progress=false)
    @test held.signal.obs_model.C ≈ plain.signal.obs_model.C rtol = 1e-4

    # Each update is the maximiser of the bound in its parameter: moving Q, x0
    # or P0 from the update lowers E log p(z) + the log prior at the same q(z).
    block = wrong()
    model = NuisanceLDS(
        nb_signal(StableRNG(43), p, k),
        block;
        noise_prior=NuisanceNoisePrior(block; count=20.0),
    )
    state = NBSSD._nuisance_fit_state(model, y)
    NBSSD._nuisance_estep!(state)
    NBSSD._update_nuisance_noise!(model, state.suf, state.mom)
    objective() =
        NBSSD._nuisance_term(model, state.suf, NBSSD._nuisance_moments(model, state.suf))
    best = objective()
    for (field, step) in
        ((:Q, 0.02 .* [1.0 0.3; 0.3 -0.5]), (:P0, 0.05 .* [0.4 0.2; 0.2 1.0]))
        for sign in (-1, 1)
            getfield(block, field) .+= sign .* step
            @test objective() < best
            getfield(block, field) .-= sign .* step
        end
    end
    for sign in (-1, 1)
        block.x0 .+= sign .* [0.05, -0.02]
        @test objective() < best
        block.x0 .-= sign .* [0.05, -0.02]
    end

    @test_throws ArgumentError NuisanceLDS(
        nb_signal(StableRNG(43), p, k),
        wrong();
        fit_scale=true,
        noise_prior=NuisanceNoisePrior(wrong(); count=1.0),
    )
    @test_throws ArgumentError NuisanceNoisePrior(wrong(); count=0.0)
end

@testset "NuisanceBlock: the block's dynamics fitted under a prior" begin
    rng = StableRNG(51)
    p, k, m = 8, 2, 2
    truth_block = nb_block(rng, p, m)
    C = randn(rng, p, k)
    truth = nb_truth(nb_state(k), C, truth_block)
    _, y = rand(StableRNG(52), truth, fill(60, 40))
    moment = Matrix(1.0I, m + 1, m + 1)

    # The prior is centred on a block with the wrong dynamics and noise.
    function wrong()
        return NuisanceBlock(;
            C=copy(truth_block.C),
            A=0.5 .* truth_block.A,
            b=fill(0.2, m),
            Q=2 .* truth_block.Q,
            x0=fill(0.5, m),
            P0=3 .* truth_block.P0,
        )
    end
    function fitted(count; iters=60)
        block = wrong()
        model = NuisanceLDS(
            nb_signal(StableRNG(53), p, k),
            block;
            noise_prior=NuisanceNoisePrior(block; count),
            dynamics_prior=NuisanceDynamicsPrior(block; moment, count),
        )
        trace = fit!(model, y; max_iter=iters, tol=-Inf, progress=false)
        return model, trace
    end

    model, trace = fitted(50.0)
    @test nb_nondecreasing(trace)
    @test model.block.C == truth_block.C
    @test model.block.A != 0.5 .* truth_block.A

    # A weak prior lets the data correct the dynamics; a strong one holds them.
    weak, _ = fitted(1.0)
    held, _ = fitted(1e9)
    err(A) = norm(A .- truth_block.A) / norm(truth_block.A)
    @test err(weak.block.A) < err(0.5 .* truth_block.A)
    @test norm(weak.block.b) < norm(fill(0.2, m))
    @test held.block.A ≈ 0.5 .* truth_block.A rtol = 1e-4
    @test held.block.b ≈ fill(0.2, m) rtol = 1e-4
    @test held.block.Q ≈ 2 .* truth_block.Q rtol = 1e-5

    # The update is the joint maximiser: moving A, b or Q from it lowers
    # E log p(z) + the log prior at the same q(z).
    block = wrong()
    model = NuisanceLDS(
        nb_signal(StableRNG(53), p, k),
        block;
        noise_prior=NuisanceNoisePrior(block; count=20.0),
        dynamics_prior=NuisanceDynamicsPrior(block; moment, count=20.0),
    )
    state = NBSSD._nuisance_fit_state(model, y)
    NBSSD._nuisance_estep!(state)
    NBSSD._update_nuisance_noise!(model, state.suf, state.mom)
    objective() =
        NBSSD._nuisance_term(model, state.suf, NBSSD._nuisance_moments(model, state.suf))
    best = objective()
    for (field, step) in
        ((:A, 0.02 .* [1.0 0.3; -0.4 0.5]), (:Q, 0.02 .* [1.0 0.3; 0.3 -0.5]))
        for sign in (-1, 1)
            getfield(block, field) .+= sign .* step
            @test objective() < best
            getfield(block, field) .-= sign .* step
        end
    end
    for sign in (-1, 1)
        block.b .+= sign .* [0.05, -0.02]
        @test objective() < best
        block.b .-= sign .* [0.05, -0.02]
    end

    @test_throws ArgumentError NuisanceLDS(
        nb_signal(StableRNG(53), p, k),
        wrong();
        dynamics_prior=NuisanceDynamicsPrior(wrong(); moment, count=1.0),
    )
    @test_throws ArgumentError NuisanceDynamicsPrior(
        wrong(); moment=zeros(m + 1, m + 1), count=1.0
    )
    @test_throws DimensionMismatch NuisanceDynamicsPrior(
        wrong(); moment=Matrix(1.0I, m, m), count=1.0
    )
end
