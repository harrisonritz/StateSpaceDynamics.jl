using Test, StateSpaceDynamics, LinearAlgebra, Random, Statistics
const KSSSD = StateSpaceDynamics

#=
A switching LDS whose regimes share one constrained or kernel-prior emission,
with kernel priors on each regime's dynamics (`shared_emission_slds`,
`regime_priors`, `fit_kernel_SLDS.jl`).
=#

function ks_state(k; a=0.8, q=0, rng=MersenneTwister(1), m0=0)
    return GaussianStateModel(;
        A=Matrix(a * I, k, k),
        Q=Matrix(0.1I, k, k),
        b=zeros(k),
        x0=zeros(k),
        P0=Matrix(1.0I, k, k),
        B=q == 0 ? zeros(k, 0) : 0.3 .* randn(rng, k, q),
        B0=m0 == 0 ? zeros(k, 0) : 0.2 .* randn(rng, k, m0),
    )
end

ks_basis(rng, p, r) = Matrix(qr(randn(rng, p, r)).Q)[:, 1:r]

function ks_prior(seed, r)
    rng = MersenneTwister(seed)
    return KernelPrior([
        Kernel(Matrix(1.0I, r, r); name="identity"),
        Kernel(randn(rng, r, 2); name="low", factor=true),
    ])
end

# Two networks over `r` coordinates, as in the dynamics-prior tests.
function ks_mean_basis(r)
    half = r ÷ 2
    net(i) = i <= half ? (1:half) : ((half + 1):r)
    others(i) = [Float64(j in net(i) && j != i) for j in 1:r]
    e(i) = Float64.(1:r .== i)
    left = hcat([e(i) for i in 1:r]..., [others(j) for j in 1:r]...)
    right = hcat([others(i) for i in 1:r]..., [e(j) for j in 1:r]...)
    return MNMeanBasis(
        left,
        right;
        names=vcat(["in$i" for i in 1:r], ["out$j" for j in 1:r]),
        group=vcat(fill(1, r), fill(2, r)),
        group_names=["in", "out"],
        sd=0.2,
        sd_prior=(0.1, 2.0),
    )
end

# Trials of a Gaussian LDS whose loading lies in the span of `Φ`.
function ks_data(rng, Φ, k; ntrials=5, tsteps=30, q=0, m0=0, uy=0)
    p, r = size(Φ)
    sm = ks_state(k; q, rng, m0)
    om = GaussianObservationModel(;
        C=Φ * randn(rng, r, k),
        R=Matrix(0.4I, p, p),
        d=0.1 .* randn(rng, p),
        D=uy == 0 ? zeros(p, 0) : 0.5 .* randn(rng, p, uy),
    )
    truth = LinearDynamicalSystem(sm, om)
    u = q == 0 ? nothing : [randn(rng, q, tsteps) for _ in 1:ntrials]
    v = uy == 0 ? nothing : [randn(rng, uy, tsteps) for _ in 1:ntrials]
    u0 = m0 == 0 ? nothing : randn(rng, m0, ntrials)
    y = rand(rng, truth, fill(tsteps, ntrials); ux=u, uy=v, ux0=u0)[2]
    return y, u, v, u0
end

# One emission (`:constrained`, `:kernel`, `:constrained_kernel`) and `K` regimes.
function ks_model(
    K,
    Φ,
    k;
    emission=:constrained_kernel,
    gauge=:moment,
    Q=false,
    A=false,
    B=false,
    mean_basis=false,
    R_prior=false,
    R_blocks=nothing,
    shared=true,
    q=0,
    m0=0,
    uy=0,
    seed=7,
)
    rng = MersenneTwister(seed)
    p, r = size(Φ)
    H = randn(rng, r, k)
    common = (;
        R=Matrix(1.0I, p, p),
        D=uy == 0 ? zeros(p, 0) : zeros(p, uy),
        R_blocks,
        R_prior=R_prior ? KernelIWPrior(ks_prior(seed + 5, p)) : nothing,
    )
    om = if emission === :constrained
        ConstrainedGaussianObservationModel(; basis=Φ, H, common...)
    elseif emission === :kernel
        KernelGaussianObservationModel(; prior=ks_prior(seed + 1, p), C=Φ * H, gauge, common...)
    else
        ConstrainedKernelGaussianObservationModel(;
            basis=Φ, prior=ks_prior(seed + 1, r), H, gauge, common...
        )
    end
    dim = emission === :kernel ? p : r
    sms = [
        ks_state(k; a=0.5 + 0.3 * j / K, q, rng=MersenneTwister(seed + j), m0) for j in 1:K
    ]
    if Q
        kqs = regime_priors(KernelIWPrior(ks_prior(seed + 2, dim)), K; shared)
        foreach(j -> (sms[j].Q_prior = kqs[j]), 1:K)
    end
    if A
        mb = mean_basis ? ks_mean_basis(dim) : nothing
        kas = regime_priors(
            KernelMNPrior(ks_prior(seed + 3, dim), ks_prior(seed + 4, dim); mean_basis=mb),
            K;
            shared,
        )
        foreach(j -> (sms[j].A_prior = kas[j]), 1:K)
    end
    if B
        kbs = regime_priors(
            KernelInputPrior([ks_prior(seed + 6, dim)], [collect(1:q)]), K; shared
        )
        foreach(j -> (sms[j].B_prior = kbs[j]), 1:K)
    end
    chain = K == 1 ? ones(1, 1) : fill(0.1 / (K - 1), K, K) + (0.9 - 0.1 / (K - 1)) * I
    return shared_emission_slds(om, sms; A=chain, πₖ=fill(1 / K, K))
end

# The kernel LDS of a one-regime model: copies of its state model and emission.
function ks_lds(slds)
    copies = deepcopy((slds.LDSs[1].state_model, slds.LDSs[1].obs_model))
    return LinearDynamicalSystem(copies...)
end

ks_rel(a, b) = maximum(abs, a - b) / max(maximum(abs, b), 1e-12)

@testset "K = 1 reproduces the kernel LDS fit" begin
    rng = MersenneTwister(101)
    p, r, k = 8, 4, 2
    Φ = ks_basis(rng, p, r)
    cases = [
        (;
            name="constrained kernel, Q and A priors, a mean basis",
            kw=(; Q=true, A=true, mean_basis=true),
        ),
        (;
            name="constrained, projected Q and A priors (the polish)",
            kw=(; emission=:constrained, Q=true, A=true),
        ),
        (;
            name="kernel emission, :bound gauge, a kernel prior on R",
            kw=(; emission=:kernel, gauge=:bound, R_prior=true),
        ),
        (; name="R_blocks, no dynamics prior", kw=(; R_blocks=[1:3, 4:8])),
        (; name="inputs: a B prior, ux0, uy", kw=(; Q=true, B=true, q=2, m0=1, uy=1)),
    ]
    for case in cases
        @testset "$(case.name)" begin
            q = get(case.kw, :q, 0)
            m0 = get(case.kw, :m0, 0)
            uy = get(case.kw, :uy, 0)
            y, u, v, u0 = ks_data(rng, Φ, k; q, m0, uy)
            slds = ks_model(1, Φ, k; case.kw...)
            lds = ks_lds(slds)
            trace_lds = fit!(
                lds, y; ux=u, uy=v, ux0=u0, max_iter=5, tol=-1.0, progress=false
            )
            trace = fit!(slds, y; ux=u, uy=v, ux0=u0, max_iter=5, progress=false)
            # the bounds agree up to the chain's `log(1 + 1e-12)` terms
            @test length(trace) == length(trace_lds) == 5
            @test maximum(abs, collect(trace) - collect(trace_lds)) <=
                1e-7 * abs(trace_lds[end])
            # a model built from the fitted LDS has its bound, before any fit of its own
            copied = shared_emission_slds(
                deepcopy(lds.obs_model), [deepcopy(lds.state_model)]; A=ones(1, 1), πₖ=[1.0]
            )
            @test elbo(copied, y; ux=u, uy=v, ux0=u0) ≈ elbo(lds, y; ux=u, uy=v, ux0=u0) rtol =
                1e-7
            sm, om = slds.LDSs[1].state_model, slds.LDSs[1].obs_model
            @test ks_rel(om.C, lds.obs_model.C) < 1e-8
            @test ks_rel(om.R, lds.obs_model.R) < 1e-8
            @test ks_rel(om.d, lds.obs_model.d) < 1e-8
            @test ks_rel(sm.A, lds.state_model.A) < 1e-8
            @test ks_rel(sm.Q, lds.state_model.Q) < 1e-8
            @test ks_rel(sm.x0, lds.state_model.x0) < 1e-8
            q > 0 && @test ks_rel(sm.B, lds.state_model.B) < 1e-8
            m0 > 0 && @test ks_rel(sm.B0, lds.state_model.B0) < 1e-8
            if om.posterior !== nothing
                @test ks_rel(om.posterior.mean, lds.obs_model.posterior.mean) < 1e-8
                @test ks_rel(om.prior.weights, lds.obs_model.prior.weights) < 1e-7
            end
            sm.Q_prior isa KernelIWPrior && @test ks_rel(
                sm.Q_prior.prior.weights, lds.state_model.Q_prior.prior.weights
            ) < 1e-7
            if sm.A_prior isa KernelMNPrior
                @test ks_rel(
                    sm.A_prior.rows.weights, lds.state_model.A_prior.rows.weights
                ) < 1e-7
                @test ks_rel(
                    sm.A_prior.cols.weights, lds.state_model.A_prior.cols.weights
                ) < 1e-7
                @test ks_rel(
                    dynamics_posterior(sm).var, dynamics_posterior(lds.state_model).var
                ) < 1e-7
                if sm.A_prior.mean_basis !== nothing
                    @test ks_rel(
                        mean_coefficients(sm.A_prior).mean,
                        mean_coefficients(lds.state_model.A_prior).mean,
                    ) < 1e-7
                end
            end
            if sm.B_prior isa KernelInputPrior
                @test ks_rel(
                    input_posterior(sm).cov, input_posterior(lds.state_model).cov
                ) < 1e-7
            end
        end
    end
end

# Two regimes that differ in their dynamics only, seen through one basis loading.
function ks_switching_data(rng; ntrials=6, tsteps=80)
    p, r, k = 10, 4, 2
    Φ = ks_basis(rng, p, r)
    C = Φ * randn(rng, r, k)
    om = GaussianObservationModel(; C, R=Matrix(0.05I, p, p), d=zeros(p))
    rot = 0.98 .* [cos(0.6) -sin(0.6); sin(0.6) cos(0.6)]
    function sm(A)
        return GaussianStateModel(;
            A, Q=Matrix(0.05I, k, k), b=zeros(k), x0=zeros(k), P0=Matrix(1.0I, k, k)
        )
    end
    truth = SLDS(;
        A=[0.97 0.03; 0.03 0.97],
        πₖ=[0.5, 0.5],
        LDSs=[
            LinearDynamicalSystem(sm(rot), om),
            LinearDynamicalSystem(sm(Matrix(0.3I, k, k)), om),
        ],
    )
    z, _, y = rand(rng, truth, fill(tsteps, ntrials))
    return Φ, C, z, y, truth
end

function ks_switching_model(Φ, C; shared=true, seed=3)
    rng = MersenneTwister(seed)
    p, r = size(Φ)
    k = size(C, 2)
    om = ConstrainedKernelGaussianObservationModel(;
        basis=Φ,
        prior=ks_prior(seed, r),
        H=Φ' * C .+ 0.3 .* randn(rng, r, k),
        R=Matrix(0.2I, p, p),
        gauge=:moment,
    )
    function sm(a)
        return GaussianStateModel(;
            A=Matrix(a * I, k, k),
            Q=Matrix(0.05I, k, k),
            b=zeros(k),
            x0=zeros(k),
            P0=Matrix(1.0I, k, k),
        )
    end
    sms = [sm(0.9), sm(0.2)]
    kas = regime_priors(
        KernelMNPrior(ks_prior(seed + 1, r), ks_prior(seed + 2, r)), 2; shared
    )
    kqs = regime_priors(KernelIWPrior(ks_prior(seed + 3, r)), 2; shared)
    for j in 1:2
        sms[j].A_prior = kas[j]
        sms[j].Q_prior = kqs[j]
    end
    return shared_emission_slds(om, sms; A=[0.9 0.1; 0.1 0.9], πₖ=[0.5, 0.5])
end

@testset "two regimes: segmentation and dynamics recovered" begin
    rng = MersenneTwister(11)
    Φ, C, z, y, truth = ks_switching_data(rng)
    slds = ks_switching_model(Φ, C)
    trace = fit!(
        slds, y; max_iter=20, smoothing_iters=3, progress=false, rng=MersenneTwister(5)
    )
    @test all(isfinite, collect(trace))
    # the bound rises, up to the Monte-Carlo noise of the discrete update
    @test mean(trace[(end - 4):end]) > trace[1] + 0.5 * abs(trace[1])
    @test mean(trace[(end - 4):end]) > mean(trace[2:4])
    res = smooth(slds, y)
    zhat = reduce(vcat, [[argmax(c) for c in eachcol(g)] for g in res.γ])
    zt = reduce(vcat, z)
    acc = mean(zhat .== zt)
    acc = max(acc, 1 - acc)
    @test acc > 0.85
    # each regime's dynamics: the spectrum is gauge free
    flip = mean(zhat .== zt) >= 0.5 ? (1, 2) : (2, 1)
    for (j, jt) in enumerate(flip)
        λ = sort(abs.(eigvals(slds.LDSs[j].state_model.A)))
        λt = sort(abs.(eigvals(truth.LDSs[jt].state_model.A)))
        @test maximum(abs, λ - λt) < 0.15
    end
    @test abs(maximum(abs, angle.(eigvals(slds.LDSs[flip[1]].state_model.A))) - 0.6) < 0.15
end

@testset "shared and per-regime hyperparameters" begin
    rng = MersenneTwister(12)
    Φ, C, _, y, _ = ks_switching_data(rng; ntrials=4, tsteps=50)
    shared = ks_switching_model(Φ, C; shared=true)
    apart = ks_switching_model(Φ, C; shared=false)
    s1, s2 = (lds.state_model for lds in shared.LDSs)
    @test s1.A_prior.rows === s2.A_prior.rows && s1.Q_prior.prior === s2.Q_prior.prior
    @test s1.A_prior !== s2.A_prior
    a1, a2 = (lds.state_model for lds in apart.LDSs)
    @test a1.A_prior.rows !== a2.A_prior.rows && a1.Q_prior.prior !== a2.Q_prior.prior
    for slds in (shared, apart)
        fit!(slds, y; max_iter=6, progress=false, rng=MersenneTwister(2))
    end
    w = kernel_weights(shared)
    @test w.regimes[1].Q == w.regimes[2].Q
    @test w.regimes[1].A.rows == w.regimes[2].A.rows
    @test w.regimes[1].A.m == w.regimes[2].A.m
    # each regime keeps its own posterior
    @test dynamics_posterior(shared)[1].mean != dynamics_posterior(shared)[2].mean
    wa = kernel_weights(apart)
    @test wa.regimes[1].Q != wa.regimes[2].Q
    @test wa.regimes[1].A.rows != wa.regimes[2].A.rows
    # one KernelPrior per role when shared; one per regime otherwise
    prior_names(slds) = sort([(p.name, p.regimes) for p in kernel_priors(slds)])
    @test prior_names(shared) ==
        sort([("H", [1, 2]), ("Q", [1, 2]), ("A_rows", [1, 2]), ("A_cols", [1, 2])])
    @test length(kernel_priors(apart)) == 7
    @test kernel_unit_steps(shared) == (; steps=0, capped=0, rejected=0)
    # by hand: the receivers shared, the senders and the means per regime
    mixed = ks_switching_model(Φ, C; shared=false)
    rows = ks_prior(30, size(Φ, 2))
    for (j, lds) in enumerate(mixed.LDSs)
        lds.state_model.A_prior = KernelMNPrior(rows, ks_prior(30 + j, size(Φ, 2)))
    end
    validate_SLDS(mixed)
    trace = fit!(mixed, y; max_iter=4, progress=false, rng=MersenneTwister(2))
    @test all(isfinite, collect(trace))
    wm = kernel_weights(mixed)
    @test wm.regimes[1].A.rows == wm.regimes[2].A.rows
    @test wm.regimes[1].A.cols != wm.regimes[2].A.cols
    @test wm.regimes[1].A.m != wm.regimes[2].A.m
    @test sort([p.name for p in kernel_priors(mixed) if p.name in ("A_rows", "A_cols")]) == ["A_cols", "A_cols", "A_rows"]
end

@testset "pooled targets: the sum of the regimes' objectives" begin
    rng = MersenneTwister(13)
    r, k = 5, 3
    prior = ks_prior(2, r)
    KSSSD._initialize_prior!(prior, Matrix(1.0I, r, r))
    F = cholesky(Symmetric(KSSSD.kernel_covariance(prior)))
    spd(n) = (X = randn(rng, n, n + 2); X * X' / n + 0.2I)
    H = randn(rng, r, k)
    # draws: two regimes' row moments, through one projection
    proj = KSSSD._Projection(:noise_weighted, H)
    S1, S2 = spd(k), spd(k)
    one_ = [KSSSD._Draws(S, Float64(k), proj) for S in (S1 .* k, S2 .* k) ./ k]
    pooled = KSSSD._pooled_draws([S1 .* k, S2 .* k], [Float64(k), Float64(k)], proj)
    @test pooled.n == 2k
    v1, g1 = KSSSD._target_terms(F, one_[1])
    v2, g2 = KSSSD._target_terms(F, one_[2])
    vp, gp = KSSSD._target_terms(F, pooled)
    @test vp ≈ v1 + v2
    @test gp ≈ g1 + g2
    # inverse-Wishart: two regimes' E[Q⁻¹] under one prior
    kq = KernelIWPrior(prior; dof=k + 3)
    KSSSD._set_loading!(kq, H)
    Q1, Q2 = spd(k), spd(k)
    t1 = KSSSD._iw_target(kq, KSSSD._symmetric_inverse(Q1))
    t2 = KSSSD._iw_target(kq, KSSSD._symmetric_inverse(Q2))
    tp = KSSSD._pooled_iw_target([kq, kq], [Q1, Q2])
    a1, b1 = KSSSD._target_terms(F, t1)
    a2, b2 = KSSSD._target_terms(F, t2)
    ap, bp = KSSSD._target_terms(F, tp)
    @test ap ≈ a1 + a2
    @test bp ≈ b1 + b2
    @test KSSSD._information_scale(tp) ≈
        KSSSD._information_scale(t1) + KSSSD._information_scale(t2)
end

@testset "pooled targets: regimes that count by their share" begin
    rng = MersenneTwister(23)
    r, k = 5, 3
    prior = ks_prior(2, r)
    KSSSD._initialize_prior!(prior, Matrix(1.0I, r, r))
    F = cholesky(Symmetric(KSSSD.kernel_covariance(prior)))
    spd(n) = (X = randn(rng, n, n + 2); X * X' / n + 0.2I)
    same(s, t) = all(isapprox.(KSSSD._target_terms(F, s), KSSSD._target_terms(F, t)))
    # shares are relative to the regimes that hold the prior, each as often as it does
    @test KSSSD._pooling_weights(nothing, [1, 3]) === nothing
    @test KSSSD._pooling_weights([0.2, 0.3, 0.5], [1, 3]) ≈ [0.2, 0.5] ./ 0.7
    @test KSSSD._pooling_weights([0.2, 0.3, 0.5], [1, 3, 3]) ≈ [0.2, 0.5, 0.5] ./ 0.7
    @test KSSSD._pooling_weights([1.0, 0.0, 0.0], [2, 3]) ≈ [0.5, 0.5]
    # alike regimes count as one, and so does one regime with everything
    H = randn(rng, r, k)
    proj = KSSSD._Projection(:noise_weighted, H)
    S1, S2, n = spd(k) .* k, spd(k) .* k, fill(Float64(k), 2)
    alone = KSSSD._pooled_draws([S1], n[1:1], proj)
    @test same(KSSSD._pooled_draws([S1, S1], n, proj, [0.3, 0.7]), alone)
    @test same(KSSSD._pooled_draws([S1, S2], n, proj, [1.0, 0.0]), alone)
    @test KSSSD._pooled_draws([S1, S2], n, proj, [0.3, 0.7]).n ≈ k
    kq = KernelIWPrior(prior; dof=k + 3)
    KSSSD._set_loading!(kq, H)
    Q1, Q2 = spd(k), spd(k)
    alone = KSSSD._iw_target(kq, KSSSD._symmetric_inverse(Q1))
    @test same(KSSSD._pooled_iw_target([kq, kq], [Q1, Q1], [0.3, 0.7]), alone)
    @test same(KSSSD._pooled_iw_target([kq, kq], [Q1, Q2], [1.0, 0.0]), alone)
    # the mean that the regimes share: a multiple of the identity, or with a basis too
    r = 4
    U, V = spd(r), spd(r)
    stats = map(1:2) do _
        Sxx = 20 .* spd(r)
        return (Matrix(1.0I, r, r), (randn(rng, r, r) + I) * Sxx, Sxx, Sxx)
    end
    for mean_basis in (nothing, ks_mean_basis(r))
        function updated(regimes, weights=nothing)
            rows, cols = ks_prior(3, r), ks_prior(4, r)
            foreach(p -> KSSSD._initialize_prior!(p, Matrix(1.0I, r, r)), (rows, cols))
            kps = regime_priors(KernelMNPrior(rows, cols; mean_basis), length(regimes))
            foreach((kp, j) -> KSSSD._mn_posterior!(kp, stats[j]...), kps, regimes)
            if length(kps) == 1
                KSSSD._mn_update_mean!(kps[1], U, V)
            else
                Us, Vs = fill(U, length(kps)), fill(V, length(kps))
                KSSSD._pooled_mn_update_mean!(kps, Us, Vs; weights)
            end
            return KSSSD._mn_mean(kps[end])
        end
        alone = updated([1])
        @test updated([1, 1], [0.3, 0.7]) ≈ alone rtol = 1e-8
        @test updated([1, 2], [1.0, 0.0]) ≈ alone rtol = 1e-8
        @test !isapprox(updated([1, 2], [0.3, 0.7]), alone; rtol=1e-2)
    end
end

@testset "the gauge moves every regime together and keeps the bound" begin
    rng = MersenneTwister(14)
    Φ, C, _, y, _ = ks_switching_data(rng; ntrials=3, tsteps=40)
    p, r = size(Φ)
    k = size(C, 2)
    # Without a prior on the loading the bound is gauge free (the dynamics
    # priors move with the latents).
    slds = ks_model(2, Φ, k; emission=:constrained, Q=true, A=true, seed=21)
    fit!(slds, y; max_iter=3, progress=false, rng=MersenneTwister(1))
    before = smooth(slds, y; tol=1e-10, smoothing_iters=200)
    As = [copy(lds.state_model.A) for lds in slds.LDSs]
    x0 = copy(slds.LDSs[1].state_model.x0)
    Tm = randn(rng, k, k) + 2I
    KSSSD._apply_shared_emission_gauge!(slds, Tm)
    after = smooth(slds, y; tol=1e-10, smoothing_iters=200)
    @test after.elbo ≈ before.elbo rtol = 1e-8
    for (j, lds) in enumerate(slds.LDSs)
        @test lds.state_model.A ≈ Tm * As[j] / Tm
        @test lds.state_model.x0 ≈ Tm * x0
        @test lds.state_model.gauge === slds.LDSs[1].state_model.gauge
        @test lds.state_model.A_prior.loading ≈ KSSSD._loading_coefficients(lds.obs_model)
    end
    @test all(isapprox.(after.γ, before.γ; atol=1e-6))
    # With a prior on the loading the likelihood (here its plug-in) is gauge
    # free, and the :bound step does not lower the bound.
    slds = ks_model(2, Φ, k; gauge=:bound, Q=true, A=true, seed=22)
    fit!(slds, y; max_iter=3, progress=false, rng=MersenneTwister(1))
    ll = loglikelihood(slds, y; tol=1e-10, smoothing_iters=200)
    KSSSD._apply_shared_emission_gauge!(slds, randn(rng, k, k) + 2I)
    @test loglikelihood(slds, y; tol=1e-10, smoothing_iters=200) ≈ ll rtol = 1e-8
    b0 = elbo(slds, y; tol=1e-10, smoothing_iters=200)
    om = slds.LDSs[1].obs_model
    KSSSD._apply_shared_emission_gauge!(
        slds, KSSSD._bound_gauge(om.posterior, kernel_covariance(om.prior))
    )
    @test elbo(slds, y; tol=1e-10, smoothing_iters=200) >= b0 - 1e-8 * abs(b0)
end

@testset "the callback and held-out scoring" begin
    rng = MersenneTwister(15)
    Φ, C, _, y, _ = ks_switching_data(rng; ntrials=4, tsteps=40)
    y_test = ks_switching_data(MersenneTwister(16); ntrials=2, tsteps=40)[4]
    slds = ks_switching_model(Φ, C)
    seen = Int[]
    scored = Ref{Any}(nothing)
    stop_at = 3
    callback = function (model, iter)
        @test model === slds
        push!(seen, iter)
        scored[] = deepcopy([lds.state_model.A for lds in model.LDSs])
        return iter == stop_at
    end
    trace = fit!(
        slds, y; max_iter=10, progress=false, rng=MersenneTwister(1), callback, y_test
    )
    @test seen == 1:stop_at
    @test trace isa FitTrace
    @test length(trace) == stop_at
    @test trace.test_iters == 1:stop_at
    # no M-step after the last score: the parameters are the scored ones
    @test all(lds.state_model.A == A for (lds, A) in zip(slds.LDSs, scored[]))
    @test trace.test[end] ≈ elbo(slds, y_test) rtol = 1e-10
    # the held-out bound on an unfitted model starts its priors and scores
    fresh = ks_switching_model(Φ, C; seed=4)
    res = smooth(fresh, y_test)
    @test isfinite(res.elbo) && size(res.γ[1]) == (2, 40)
    @test KSSSD._shared_emission_priors_started(fresh)
    # what loglikelihood is: the plug-in model's data-only bound
    plain = smooth(KSSSD._plugin_slds(slds), y_test)
    @test loglikelihood(slds, y_test) ≈ plain.elbo - plain.log_prior
    @test loglikelihood(slds, y_test) != elbo(slds, y_test)
    # early stopping restores the best parameters, the shared priors still shared
    slds = ks_switching_model(Φ, C)
    trace = fit!(
        slds,
        y;
        max_iter=12,
        progress=false,
        rng=MersenneTwister(1),
        y_test,
        early_stopping=true,
        patience=1,
        min_delta=1e6,
    )
    @test trace.stopped_early
    s1, s2 = (lds.state_model for lds in slds.LDSs)
    @test s1.A_prior.rows === s2.A_prior.rows
    @test s1.Q_prior.prior === s2.Q_prior.prior
    @test slds.LDSs[1].obs_model === slds.LDSs[2].obs_model
end

@testset "the chain's priors, the warm-up, several draws" begin
    rng = MersenneTwister(21)
    Φ, C, z, y, _ = ks_switching_data(rng; ntrials=4, tsteps=40)
    total = sum(size.(y, 2))
    # evidence that names the true regimes, for a clamped warm-up
    warm = zeros(2, total)
    for (t, zt) in enumerate(reduce(vcat, z))
        warm[zt, t] = 2.0
    end
    slds = ks_switching_model(Φ, C)
    chain = copy(slds.A)
    trace = fit!(
        slds,
        y;
        max_iter=3,
        progress=false,
        rng=MersenneTwister(3),
        rng_mode=:global,
        num_samples=2,
        discrete_warmup=3,
        warmup_logL=warm,
    )
    @test all(isfinite, collect(trace))
    @test slds.A == chain                    # the warm-up holds the chain
    slds = ks_switching_model(Φ, C)
    slds.A_prior = [5.0 1.0; 1.0 5.0]
    slds.πₖ_prior = [2.0, 2.0]
    trace = fit!(slds, y; max_iter=3, progress=false, rng=MersenneTwister(3))
    @test all(isfinite, collect(trace))
    @test slds.A != chain
    # the bound carries the chain's Dirichlet terms
    res = smooth(slds, y)
    @test res.log_prior ≈ KSSSD._slds_prior_logdensity(slds)
    @test KSSSD._slds_chain_prior_logdensity(slds) != 0
    @test_throws ArgumentError fit!(slds, y; progress=false, warmup_logL=warm)
end

@testset "the fit does not depend on npool" begin
    rng = MersenneTwister(17)
    Φ, C, _, y, _ = ks_switching_data(rng; ntrials=5, tsteps=40)
    fits = map((1, 3)) do npool
        slds = ks_switching_model(Φ, C)
        trace = fit!(slds, y; max_iter=4, progress=false, rng=MersenneTwister(9), npool)
        (collect(trace), slds)
    end
    @test fits[1][1] == fits[2][1]
    for j in 1:2
        @test fits[1][2].LDSs[j].state_model.A == fits[2][2].LDSs[j].state_model.A
        @test fits[1][2].LDSs[j].state_model.Q == fits[2][2].LDSs[j].state_model.Q
    end
    @test fits[1][2].LDSs[1].obs_model.C == fits[2][2].LDSs[1].obs_model.C
end

@testset "an uncertain A in the switching gradient" begin
    rng = MersenneTwister(18)
    Φ, C, _, y, _ = ks_switching_data(rng; ntrials=2, tsteps=12)
    slds = ks_switching_model(Φ, C)
    fit!(slds, y; max_iter=2, progress=false, rng=MersenneTwister(1))
    @test KSSSD._dynamics_excess(slds.LDSs[1].state_model) !== nothing
    k, tsteps = 2, 12
    ws = KSSSD.SLDSSmoothWorkspace(Float64, slds, tsteps)
    w = rand(rng, 2, tsteps)
    w ./= sum(w; dims=1)
    x = randn(rng, k, tsteps)
    f(x) = sum(KSSSD.joint_loglikelihood!(ws, slds, x, y[1], w))
    g = copy(KSSSD.gradient!(ws, slds, x, y[1], w))
    h = 1e-6
    fd = similar(x)
    for i in eachindex(x)
        xp, xm = copy(x), copy(x)
        xp[i] += h
        xm[i] -= h
        fd[i] = (f(xp) - f(xm)) / (2h)
    end
    @test g ≈ fd rtol = 1e-6
end

@testset "accessors per regime" begin
    rng = MersenneTwister(19)
    p, r, k = 8, 4, 2
    Φ = ks_basis(rng, p, r)
    y, u, _, _ = ks_data(rng, Φ, k; q=2)
    slds = ks_model(2, Φ, k; Q=true, A=true, B=true, mean_basis=true, q=2)
    fit!(slds, y; ux=u, max_iter=3, progress=false, rng=MersenneTwister(1))
    @test length(dynamics_posterior(slds)) == 2
    @test all(q -> q isa LoadingPosterior, dynamics_posterior(slds))
    @test length(input_posterior(slds)) == 2
    @test input_posterior(slds)[1].mean == slds.LDSs[1].state_model.B
    coefs = mean_coefficients(slds)
    @test coefs[1].mean == coefs[2].mean                 # one shared q(β)
    @test emission_posterior(slds) === emission_posterior(slds.LDSs[1].obs_model)
    w = kernel_weights(slds)
    @test w.emission == kernel_weights(slds.LDSs[1].obs_model)
    @test w.regimes[1].B == w.regimes[2].B
    @test any(p -> p.name == "B1" && p.regimes == [1, 2], kernel_priors(slds))
    # the shared hyperpriors are counted once in the bound
    total = KSSSD._slds_prior_logdensity(slds)
    naive =
        sum(
            KSSSD._state_prior_logdensity(lds, nothing; initial=(j == 1)) for
            (j, lds) in enumerate(slds.LDSs)
        ) + KSSSD._obs_prior_logdensity(slds.LDSs[1], nothing)
    sm = slds.LDSs[1].state_model
    once =
        KSSSD._kernel_logprior(sm.Q_prior.prior) +
        KSSSD._kernel_logprior(sm.A_prior.rows) +
        KSSSD._kernel_logprior(sm.A_prior.cols) +
        KSSSD._mean_bound(sm.A_prior.mean_basis) +
        KSSSD._kernel_logprior(sm.B_prior.priors[1])
    @test total ≈ naive - once
end

@testset "what a shared-emission SLDS refuses" begin
    rng = MersenneTwister(20)
    p, r, k = 6, 3, 2
    Φ = ks_basis(rng, p, r)
    y = ks_data(rng, Φ, k)[1]
    om() = ConstrainedGaussianObservationModel(;
        basis=Φ, H=randn(rng, r, k), R=Matrix(1.0I, p, p)
    )
    chain = [0.9 0.1; 0.1 0.9]
    # a switching (per-regime) structured emission
    ldss = [LinearDynamicalSystem(ks_state(k), om()) for _ in 1:2]
    @test_throws ArgumentError validate_SLDS(SLDS(; A=chain, πₖ=[0.5, 0.5], LDSs=ldss))
    @test_throws ArgumentError fit!(
        SLDS(; A=chain, πₖ=[0.5, 0.5], LDSs=ldss), y; progress=false
    )
    # one state model for two regimes
    sm = ks_state(k)
    @test_throws ArgumentError shared_emission_slds(om(), [sm, sm]; A=chain, πₖ=[0.5, 0.5])
    # one prior object for two regimes
    sms = [ks_state(k), ks_state(k)]
    kq = KernelIWPrior(ks_prior(1, r))
    foreach(s -> (s.Q_prior = kq), sms)
    @test_throws ArgumentError shared_emission_slds(om(), sms; A=chain, πₖ=[0.5, 0.5])
    # pooled priors that disagree on their options
    shared_prior = ks_prior(1, r)
    sms = [ks_state(k), ks_state(k)]
    sms[1].Q_prior = KernelIWPrior(shared_prior; weight_iters=10)
    sms[2].Q_prior = KernelIWPrior(shared_prior; weight_iters=20)
    @test_throws ArgumentError shared_emission_slds(om(), sms; A=chain, πₖ=[0.5, 0.5])
    # a shared rows/cols pair with separate mean bases (KernelMNPrior copies them)
    rows, cols = ks_prior(2, r), ks_prior(3, r)
    sms = [ks_state(k), ks_state(k)]
    foreach(s -> (s.A_prior = KernelMNPrior(rows, cols; mean_basis=ks_mean_basis(r))), sms)
    @test_throws ArgumentError shared_emission_slds(om(), sms; A=chain, πₖ=[0.5, 0.5])
    # one KernelPrior as the prior of two parameters
    sms = [ks_state(k), ks_state(k)]
    sms[1].Q_prior = KernelIWPrior(rows)
    sms[2].A_prior = KernelMNPrior(rows, cols)
    @test_throws ArgumentError shared_emission_slds(om(), sms; A=chain, πₖ=[0.5, 0.5])
    # fit_bool disagreeing on what the regimes share
    o = om()
    ldss = [
        LinearDynamicalSystem(ks_state(k), o),
        LinearDynamicalSystem(
            ks_state(k), o; fit_bool=[true, false, true, true, true, true]
        ),
    ]
    @test_throws ArgumentError validate_SLDS(SLDS(; A=chain, πₖ=[0.5, 0.5], LDSs=ldss))
    # depends_on on a regime
    sms = [ks_state(k), ks_state(k)]
    sms[1].depends_on = (A=[1, 1, 2, 2, 2],)
    @test_throws ArgumentError shared_emission_slds(om(), sms; A=chain, πₖ=[0.5, 0.5])
    # boundary factors
    slds = shared_emission_slds(om(), [ks_state(k), ks_state(k)]; A=chain, πₖ=[0.5, 0.5])
    slds.boundaries = KSSSD.SLDSBoundaries{Float64}([false, false], [nothing, nothing])
    @test_throws ArgumentError fit!(slds, y; progress=false)
    slds.boundaries = nothing
    # fit! keywords
    @test_throws ArgumentError fit!(slds, y; progress=false, tied_params=(:A,))
    @test_throws ArgumentError fit!(slds, y; progress=false, tied_params=:Q)
    @test_throws ArgumentError fit!(slds, y; progress=false, gauge_center=true)
    @test_throws ArgumentError fit!(
        slds, y; progress=false, depends_on=(C=[1, 1, 1, 2, 2],)
    )
    @test_throws ArgumentError smooth(slds, y; tied_params=(:A,))
    # the emission's names and the initial state may be named: they are shared
    @test length(fit!(slds, y; progress=false, max_iter=2, tied_params=(:C, :R, :x0))) == 2
    # kernel priors without a structured emission (a fixed basis, valid in an LDS)
    g = GaussianObservationModel(;
        C=randn(rng, p, k), R=Matrix(1.0I, p, p), d=zeros(p), C_fixed=true
    )
    sms = [ks_state(k), ks_state(k)]
    sms[1].A_prior = KernelMNPrior(ks_prior(4, k), ks_prior(5, k))
    ldss = [LinearDynamicalSystem(s, g) for s in sms]
    @test_throws ArgumentError validate_SLDS(SLDS(; A=chain, πₖ=[0.5, 0.5], LDSs=ldss))
end
