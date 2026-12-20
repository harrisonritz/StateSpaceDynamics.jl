#=============================================================================
The exact marginal likelihood of a fitted LDS and its score
(`information_cache`, `marginal_nll`, `marginal_score`), and
`transform_latents!` (docs/dev/group-priors/PLAN.md, S1).

The reference is a dense Kalman filter written for any element type, so that
ForwardDiff differentiates it: SSD's own `loglikelihood` cannot take dual
parameters. Included after `KernelEmissions.jl`, whose `ke_*` fixtures it uses
for the structured emissions.
=============================================================================#

# x_{t+1} = A x_t + b + B u_t + w, w ~ N(0, Q);  y_t = C x_t + d + D v_t + e,
# e ~ N(0, R);  x_1 ~ N(μ_1, P0), μ_1 = x0, or B0 u0_n with initial inputs.
function mi_reference_nll(p, ys, us, vs, u0)
    A, b, B, Q, x0, B0, P0 = p.A, p.b, p.B, p.Q, p.x0, p.B0, p.P0
    C, d, D, R = p.C, p.d, p.D, p.R
    Qs, Ps, Rs = (Q + Q') / 2, (P0 + P0') / 2, (R + R') / 2
    m = size(C, 1)
    nll = zero(
        promote_type(
            eltype(A),
            eltype(b),
            eltype(B),
            eltype(Q),
            eltype(P0),
            eltype(x0),
            eltype(B0),
            eltype(R),
        ),
    )
    for n in eachindex(ys)
        Y = ys[n]
        a = size(B0, 2) == 0 ? x0 : B0 * u0[:, n]
        P = Ps
        steps = size(Y, 2)
        for t in 1:steps
            e = Y[:, t] - C * a - d - D * vs[n][:, t]
            CP = C * P
            S = CP * C' + Rs
            F = cholesky(Symmetric((S + S') / 2))
            nll += (logdet(F) + dot(e, F \ e) + m * log(2π)) / 2
            K = (F \ CP)'
            af = a + K * e
            Pf = P - K * CP
            if t < steps
                a = A * af + b + B * us[n][:, t]
                P = A * Pf * A' + Qs
                P = (P + P') / 2
            end
        end
    end
    return nll
end

mi_spd(rng, k) = (X = randn(rng, k, k + 2); X * X' / (k + 2) + 0.3I)

# A model with every block: dynamics inputs, emission inputs, and either an
# initial mean or initial inputs.
function mi_model(rng; k=3, p=5, mx=2, my=1, q0=0)
    A = 0.6 .* Matrix(qr(randn(rng, k, k)).Q)
    sm = GaussianStateModel(;
        A,
        Q=mi_spd(rng, k),
        b=0.2 .* randn(rng, k),
        x0=randn(rng, k),
        P0=mi_spd(rng, k),
        B0=q0 == 0 ? zeros(k, 0) : randn(rng, k, q0),
        B=0.4 .* randn(rng, k, mx),
    )
    om = GaussianObservationModel(;
        C=randn(rng, p, k), R=mi_spd(rng, p), d=0.3 .* randn(rng, p), D=randn(rng, p, my)
    )
    return LinearDynamicalSystem(sm, om)
end

function mi_params(lds)
    sm, om = lds.state_model, lds.obs_model
    return (;
        A=sm.A,
        b=sm.b,
        B=sm.B,
        Q=sm.Q,
        x0=sm.x0,
        B0=sm.B0,
        P0=sm.P0,
        C=om.C,
        d=om.d,
        D=om.D,
        R=om.R,
    )
end

function mi_inputs(rng, lds, tsteps)
    us = [randn(rng, lds.ux_dim, t) for t in tsteps]
    vs = [randn(rng, lds.uy_dim, t) for t in tsteps]
    q0 = size(lds.state_model.B0, 2)
    u0 = q0 == 0 ? nothing : randn(rng, q0, length(tsteps))
    return us, vs, u0
end

# The ForwardDiff gradient of the reference log-likelihood in one block.
function mi_fd_gradient(params, block, ys, us, vs, u0)
    u0m = u0 === nothing ? zeros(0, length(ys)) : u0
    value = getproperty(params, block)
    function f(v)
        moved = merge(params, NamedTuple{(block,)}((reshape(v, size(value)),)))
        return -mi_reference_nll(moved, ys, us, vs, u0m)
    end
    return reshape(
        ForwardDiff.gradient(f, vec(Matrix(reshape(value, size(value, 1), :)))), size(value)
    )
end

@testset "marginal likelihood and score against a dense reference" begin
    rng = StableRNG(41)
    lds = mi_model(rng)
    tsteps = fill(25, 4)
    us, vs, u0 = mi_inputs(rng, lds, tsteps)
    ys = rand(rng, lds, tsteps; ux=us, uy=vs)[2]
    # evaluate away from the generating values, so that the score is not small
    lds.state_model.A .+= 0.1 .* randn(rng, 3, 3)
    lds.state_model.Q .*= 1.3
    params = mi_params(lds)
    cache = information_cache(lds, ys; ux=us, uy=vs)
    reference = mi_reference_nll(params, ys, us, vs, zeros(0, 4))
    @test marginal_nll(cache) ≈ reference rtol = 1e-10
    @test marginal_nll(cache) ≈ -loglikelihood(lds, ys; ux=us, uy=vs) rtol = 1e-12
    # the bound at the exact posterior is the log-likelihood
    entropy = sum(fs.entropy for fs in cache.tfs.FilterSmooths)
    @test SSD.elbo!(cache.lds, cache.suf, cache.sws_pool[1], entropy) ≈ -marginal_nll(cache) rtol =
        1e-10

    score = marginal_score(cache)
    @test keys(score) == (:A, :b, :B, :Q, :x0, :P0)
    for block in keys(score)
        @test score[block] ≈ mi_fd_gradient(params, block, ys, us, vs, nothing) rtol = 1e-7
    end
    @test issymmetric(score.Q) && issymmetric(score.P0)

    # per trial, summing to the total
    split = marginal_score(cache; per_trial=true)
    @test length(split.trials) == 4
    for block in keys(score)
        @test split.total[block] ≈ score[block]
        @test sum(t[block] for t in split.trials) ≈ score[block] rtol = 1e-10
    end
    one_trial = information_cache(lds, ys[2:2]; ux=us[2:2], uy=vs[2:2])
    @test marginal_score(one_trial).A ≈ split.trials[2].A rtol = 1e-10

    # a subset, in the canonical order
    @test keys(marginal_score(cache; blocks=(:Q, :A))) == (:A, :Q)
    @test_throws ArgumentError marginal_score(cache; blocks=(:B0,))
    @test_throws ArgumentError marginal_score(cache; blocks=(:C,))

    # the cache does not alias the model
    before = marginal_nll(cache)
    lds.state_model.A .*= 0.5
    @test marginal_score(cache).A ≈ score.A
    @test marginal_nll(cache) == before
end

@testset "initial inputs and trials of different lengths" begin
    rng = StableRNG(42)
    lds = mi_model(rng; mx=1, my=0, q0=2)
    tsteps = [12, 17, 9]
    us, vs, u0 = mi_inputs(rng, lds, tsteps)
    ys = rand(rng, lds, tsteps; ux0=u0, ux=us)[2]
    lds.state_model.B0 .+= 0.3 .* randn(rng, size(lds.state_model.B0))
    lds.state_model.P0 .*= 0.7
    params = mi_params(lds)
    cache = information_cache(lds, ys; ux0=u0, ux=us)
    @test marginal_nll(cache) ≈ mi_reference_nll(params, ys, us, vs, u0) rtol = 1e-10
    score = marginal_score(cache)
    @test keys(score) == (:A, :b, :B, :Q, :B0, :P0)
    for block in keys(score)
        @test score[block] ≈ mi_fd_gradient(params, block, ys, us, vs, u0) rtol = 1e-7
    end
    @test_throws ArgumentError marginal_score(cache; blocks=(:x0,))
    split = marginal_score(cache; per_trial=true)
    for block in keys(score)
        @test sum(t[block] for t in split.trials) ≈ score[block] rtol = 1e-10
    end
end

# A KernelMNPrior on A with q(A) set and a nonzero excess, as in
# KernelDynamicsPrior.jl.
function mi_kernel_a_prior(rng, A)
    k = size(A, 1)
    function kernels()
        return KernelPrior([
            Kernel(Matrix(1.0I, k, k); name="noise"),
            Kernel([exp(-(i - j)^2 / 4) for i in 1:k, j in 1:k]; name="smooth"),
        ])
    end
    kp = KernelMNPrior(kernels(), kernels())
    SSD._initialize_prior!(kp.rows, mi_spd(rng, k))
    SSD._initialize_prior!(kp.cols, mi_spd(rng, k))
    kp.posterior = SSD.LoadingPosterior(
        copy(A), Matrix(1.0I, k, k), Matrix(1.0I, k, k), 0.1 .* ones(k, k)
    )
    root = randn(rng, k, k)
    kp.excess = root * root'
    return kp
end

# The same model with its loading held at an orthonormal basis.
function mi_fixed_basis(rng, lds)
    om = lds.obs_model
    p, k = size(om.C)
    C = Matrix(qr(randn(rng, p, k)).Q)[:, 1:k]
    return LinearDynamicalSystem(
        lds.state_model,
        GaussianObservationModel(;
            C, R=copy(om.R), d=copy(om.d), D=copy(om.D), C_fixed=true
        ),
    )
end

@testset "the plug-in model: no priors and no variational excess" begin
    rng = StableRNG(43)

    # A kernel prior on A, whose excess the fit's smoother would add (it needs
    # the latents in a fixed basis).
    lds = mi_fixed_basis(rng, mi_model(rng; my=0))
    tsteps = fill(20, 3)
    us, vs, u0 = mi_inputs(rng, lds, tsteps)
    ys = rand(rng, lds, tsteps; ux=us)[2]
    sm = lds.state_model
    with_prior = LinearDynamicalSystem(
        GaussianStateModel(;
            A=copy(sm.A),
            Q=copy(sm.Q),
            b=copy(sm.b),
            x0=copy(sm.x0),
            P0=copy(sm.P0),
            B=copy(sm.B),
            A_prior=mi_kernel_a_prior(rng, sm.A),
            Q_prior=IWPrior(; Ψ=Matrix(1.0I, 3, 3), ν=6.0),
        ),
        lds.obs_model,
    )
    plain = information_cache(lds, ys; ux=us)
    prior = information_cache(with_prior, ys; ux=us)
    # the excess is live in the model's own smoother, so the cache has removed it
    own = SSD._estep_once(with_prior, SSD.Data(with_prior, ys; ux=us))[2]
    @test !(own[1].x_smooth ≈ prior.tfs[1].x_smooth)
    @test marginal_nll(prior) ≈ marginal_nll(plain) rtol = 1e-12
    for (block, value) in pairs(marginal_score(plain))
        @test marginal_score(prior)[block] ≈ value rtol = 1e-10
    end

    # A kernel prior on the loading, with a nonzero excess Δ_H.
    p, k, r = 6, 2, 4
    Φ = ke_basis(rng, p, r)
    structured = ke_model(rng, Φ, k; prior=ke_prior(rng, r))
    om = structured.obs_model
    root = randn(rng, k, k)
    om.excess .= root * root'
    om.d .= 0.1 .* randn(rng, p)
    y = ke_data(rng, Φ, k; ntrials=3, tsteps=30)
    at_c = LinearDynamicalSystem(
        ke_state(k), GaussianObservationModel(; C=copy(om.C), R=copy(om.R), d=copy(om.d))
    )
    a = information_cache(structured, y)
    b = information_cache(at_c, y)
    own = SSD._estep_once(structured, SSD.Data(structured, y))[2]
    @test !(own[1].x_smooth ≈ a.tfs[1].x_smooth)
    @test marginal_nll(a) ≈ marginal_nll(b) rtol = 1e-12
    @test marginal_nll(a) ≈ -loglikelihood(structured, y) rtol = 1e-12
    for (block, value) in pairs(marginal_score(b))
        @test marginal_score(a)[block] ≈ value rtol = 1e-10
    end

    # refused
    poisson = LinearDynamicalSystem(
        ke_state(k), PoissonObservationModel(; C=randn(rng, p, k), d=zeros(p))
    )
    @test_throws ArgumentError information_cache(poisson, [rand(rng, 0:3, p, 10) .* 1.0])
end

@testset "transform_latents!" begin
    rng = StableRNG(44)
    # a plain model with every matrix-normal and inverse-Wishart prior: on Q, P0,
    # [A b B], x0, [C d D] and R
    lds = mi_model(rng; my=0)
    k, p, mx = lds.latent_dim, lds.obs_dim, lds.ux_dim
    tsteps = fill(20, 3)
    us, vs, u0 = mi_inputs(rng, lds, tsteps)
    ys = rand(rng, lds, tsteps; ux=us)[2]
    sm, om = lds.state_model, lds.obs_model
    sm.Q_prior = IWPrior(; Ψ=Matrix(1.0I, k, k), ν=k + 3.0)
    sm.P0_prior = IWPrior(; Ψ=mi_spd(rng, k), ν=k + 2.0)
    sm.AB_prior = MNPrior(; M₀=randn(rng, k, k + 1 + mx), Λ=mi_spd(rng, k + 1 + mx))
    sm.x0_prior = MNPrior(; M₀=randn(rng, k, 1), Λ=fill(2.0, 1, 1))
    om.CD_prior = MNPrior(; M₀=randn(rng, p, k + 1), Λ=mi_spd(rng, k + 1))
    om.R_prior = IWPrior(; Ψ=Matrix(1.0I, p, p), ν=p + 3.0)
    before_ll = loglikelihood(lds, ys; ux=us)
    before_elbo = elbo(lds, ys; ux=us)
    before = marginal_score(information_cache(lds, ys; ux=us))
    T = randn(rng, k, k) + 2I
    @test transform_latents!(lds, T) === lds
    @test loglikelihood(lds, ys; ux=us) ≈ before_ll rtol = 1e-10
    @test elbo(lds, ys; ux=us) ≈ before_elbo rtol = 1e-10
    after = marginal_score(information_cache(lds, ys; ux=us))
    # ℓ(A) = ℓ'(T A T⁻¹): the score moves as T⁻ᵀ ∇ T'
    @test after.A ≈ inv(T)' * before.A * T' rtol = 1e-8
    @test after.Q ≈ inv(T)' * before.Q * inv(T) rtol = 1e-8
    @test after.b ≈ inv(T)' * before.b rtol = 1e-8

    # a kernel-prior emission: the plug-in likelihood does not change
    p, r = 6, 4
    Φ = ke_basis(rng, p, r)
    structured = ke_model(rng, Φ, 2; prior=ke_prior(rng, r))
    y = ke_data(rng, Φ, 2; ntrials=3, tsteps=30)
    ll = loglikelihood(structured, y)
    transform_latents!(structured, randn(rng, 2, 2) + 2I)
    @test loglikelihood(structured, y) ≈ ll rtol = 1e-10

    # refused
    @test_throws DimensionMismatch transform_latents!(lds, Matrix(1.0I, k + 1, k + 1))
    @test_throws ArgumentError transform_latents!(lds, zeros(k, k))
    sm = lds.state_model
    with_a = LinearDynamicalSystem(
        GaussianStateModel(;
            A=copy(sm.A),
            Q=copy(sm.Q),
            b=copy(sm.b),
            x0=copy(sm.x0),
            P0=copy(sm.P0),
            B=copy(sm.B),
            A_prior=mi_kernel_a_prior(rng, sm.A),
        ),
        mi_fixed_basis(rng, lds).obs_model,
    )
    @test_throws ArgumentError transform_latents!(with_a, T)

    # initial inputs, with a matrix-normal prior on B0
    lds0 = mi_model(rng; my=0, q0=2)
    us0, _, u00 = mi_inputs(rng, lds0, tsteps)
    ys0 = rand(rng, lds0, tsteps; ux=us0, ux0=u00)[2]
    lds0.state_model.x0_prior = MNPrior(; M₀=randn(rng, k, 2), Λ=mi_spd(rng, 2))
    lds0.state_model.P0_prior = IWPrior(; Ψ=mi_spd(rng, k), ν=k + 2.0)
    ll0 = loglikelihood(lds0, ys0; ux=us0, ux0=u00)
    elbo0 = elbo(lds0, ys0; ux=us0, ux0=u00)
    transform_latents!(lds0, randn(rng, k, k) + 2I)
    @test loglikelihood(lds0, ys0; ux=us0, ux0=u00) ≈ ll0 rtol = 1e-10
    @test elbo(lds0, ys0; ux=us0, ux0=u00) ≈ elbo0 rtol = 1e-10

    # a masked loading is refused
    km, pm = 3, 8
    mask = falses(2km, km)
    for j in 1:km
        mask[(2j - 1):(2j), j] .= true
    end
    Hm = zeros(2km, km)
    Hm[mask] .= randn(rng, count(mask))
    masked = LinearDynamicalSystem(
        ke_state(km),
        ConstrainedGaussianObservationModel(;
            basis=Matrix(qr(randn(rng, pm, 2km)).Q)[:, 1:(2km)],
            H=Hm,
            R=Matrix(1.0I, pm, pm),
            H_mask=mask,
        ),
    )
    @test_throws ArgumentError transform_latents!(masked, Matrix(qr(randn(rng, km, km)).Q))
end
