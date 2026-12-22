#=
A changepoint LDS whose regimes share one constrained or kernel-prior emission, with
kernel priors on each regime's dynamics (`changepoint_lds.jl` on the updates of
`fit_kernel_SLDS.jl`).
=#

using Test, StateSpaceDynamics, LinearAlgebra, Random, Statistics
using SpecialFunctions: digamma
const KCPSSD = StateSpaceDynamics

# Two kernels with flat weights: no tree, whose update the bound does not price.
function kcp_prior(seed, r)
    rng = MersenneTwister(seed)
    return KernelPrior([
        Kernel(Matrix(1.0I, r, r); name="identity"),
        Kernel(randn(rng, r, 2); name="low", factor=true),
    ])
end

kcp_basis(rng, p, r) = Matrix(qr(randn(rng, p, r)).Q)[:, 1:r]

function kcp_state(rng, k; angle=0.3, radius=0.9, q=0, m0=0)
    A = Matrix(radius * I, k, k)
    A[1:2, 1:2] .= radius .* [cos(angle) -sin(angle); sin(angle) cos(angle)]
    return GaussianStateModel(;
        A=A,
        Q=Matrix(0.1I, k, k),
        b=0.2 .* randn(rng, k),
        x0=m0 == 0 ? randn(rng, k) : zeros(k),
        P0=Matrix(0.5I, k, k),
        B=q == 0 ? zeros(k, 0) : 0.3 .* randn(rng, k, q),
        B0=m0 == 0 ? zeros(k, 0) : 0.4 .* randn(rng, k, m0),
    )
end

function kcp_model(
    rng,
    K,
    Φ,
    k;
    emission=:constrained_kernel,
    gauge=:bound,
    Q=false,
    A=false,
    B=false,
    R_prior=false,
    R_blocks=nothing,
    shared=true,
    jump=:none,
    diffusion=false,
    H=nothing,
    q=0,
    m0=0,
    uy=0,
    uz=0,
)
    p, r = size(Φ)
    H = H === nothing ? randn(rng, r, k) : H
    common = (;
        R=Matrix(0.3I, p, p),
        D=0.2 .* randn(rng, p, uy),
        R_blocks,
        R_prior=R_prior ? KernelIWPrior(kcp_prior(5, p)) : nothing,
    )
    om = if emission === :constrained
        ConstrainedGaussianObservationModel(; basis=Φ, H, common...)
    elseif emission === :kernel
        KernelGaussianObservationModel(; prior=kcp_prior(1, p), C=Φ * H, gauge, common...)
    else
        ConstrainedKernelGaussianObservationModel(;
            basis=Φ, prior=kcp_prior(1, r), H, gauge, common...
        )
    end
    dim = emission === :kernel ? p : r
    sms = [kcp_state(rng, k; angle=0.2 + 0.5j, radius=0.95 - 0.1j, q, m0) for j in 1:K]
    function attach!(name, prior)
        return foreach(
            (sm, x) -> setproperty!(sm, name, x), sms, regime_priors(prior, K; shared)
        )
    end
    Q && attach!(:Q_prior, KernelIWPrior(kcp_prior(2, dim)))
    A && attach!(:A_prior, KernelMNPrior(kcp_prior(3, dim), kcp_prior(4, dim)))
    B && attach!(:B_prior, KernelInputPrior([kcp_prior(6, dim)], [collect(1:q)]))
    hazard = if diffusion
        ChangepointDiffusion(K - 1, uz; mean=0.12, cv=0.6, dt=0.01)
    else
        ChangepointHazard(K - 1, uz; rate=0.05)
    end
    cp = changepoint_lds(om, sms; hazard, jump)
    jump === :none || (cp.jump.g .= 0.5 .* randn(rng, k, K - 1))
    return cp
end

function kcp_inputs(rng, lens; q=0, m0=0, uy=0, uz=0)
    each(m) = m == 0 ? nothing : [randn(rng, m, n) for n in lens]
    return (;
        ux0=m0 == 0 ? nothing : randn(rng, m0, length(lens)),
        ux=each(q),
        uy=each(uy),
        uz=uz == 0 ? nothing : [repeat(randn(rng, uz), 1, n) for n in lens],
    )
end

kcp_close(a, b; rtol) = isapprox(a, b; rtol, atol=1e-9)

#= Without a change the model is the kernel LDS of regime 1. With a prior on the loading
only, the two fits take the same steps. With priors on the dynamics they start apart (the
changepoint fit runs its first E-step again once those priors have posteriors), and end
in the same place. =#
function test_kernel_changepoint_without_a_change_is_the_kernel_lds()
    cases = [
        (; emission=:kernel),
        (; R_blocks=[1:3, 4:8], gauge=:moment),
        (; q=2, m0=1, uy=1),
        (; emission=:constrained),
        (; Q=true, A=true),
    ]
    for (i, case) in enumerate(cases)
        rng = MersenneTwister(40 + i)
        Φ = kcp_basis(rng, 8, 4)
        size_ = (; q=get(case, :q, 0), m0=get(case, :m0, 0), uy=get(case, :uy, 0))
        cp = kcp_model(rng, 2, Φ, 2; case..., shared=false)
        cp.hazard.h0 .= -800
        cp.hazard.h0_mean .= -800
        cp.hazard.fit = false
        inp = kcp_inputs(rng, fill(30, 6); size_...)
        _, _, y = rand(rng, cp, fill(30, 6); inp...)
        lds = LinearDynamicalSystem(
            deepcopy((cp.LDSs[1].state_model, cp.LDSs[1].obs_model))...
        )
        kw = (; inp.ux0, inp.ux, inp.uy)
        apart = haskey(case, :Q)
        max_iter = apart ? 400 : 5
        fit!(lds, y; kw..., max_iter, tol=-1.0, progress=false)
        fit!(cp, y; kw..., max_iter, tol=-1.0, progress=false)
        @test loglikelihood(cp, y; kw...) ≈ loglikelihood(lds, y; kw...) rtol = (
            apart ? 1e-5 : 1e-8
        )
        apart && continue
        sm, om = cp.LDSs[1].state_model, cp.LDSs[1].obs_model
        for name in (:A, :Q, :b, :B, :x0, :P0, :B0)
            @test kcp_close(
                getproperty(sm, name), getproperty(lds.state_model, name); rtol=1e-6
            )
        end
        for name in (:C, :R, :d, :D, :excess)
            @test kcp_close(
                getproperty(om, name), getproperty(lds.obs_model, name); rtol=1e-6
            )
        end
        om.prior === nothing ||
            @test om.prior.weights ≈ lds.obs_model.prior.weights rtol = 1e-5
    end
end

#= The trial's bound against its definition: the expected complete-data log density
under the parameters' posteriors, integrated over the latents (one dense Gaussian per
change) and summed over the changes. =#
function kcp_trial_bound(cp, y, inp, n)
    om, sm1 = cp.LDSs[1].obs_model, cp.LDSs[1].state_model
    k, p = cp.LDSs[1].latent_dim, cp.LDSs[1].obs_dim
    len, K = size(y, 2), length(cp.LDSs)
    # E[log N] for a covariance with an inverse-Wishart posterior loses this much more
    gap(prior, d) =
        if prior isa KernelIWPrior
            ν = prior.posterior_dof
            d * log(ν / 2) - sum(digamma((ν - i + 1) / 2) for i in 1:d)
        else
            0.0
        end
    Ri = inv(om.R)
    logp, none = KCPSSD._changepoint_logpriors(cp.hazard, inp.uz[n], len, 0, 1)
    at(t) = ((t - 1) * k + 1):(t * k)
    function value(change, j)
        J, h, c = zeros(len * k, len * k), zeros(len * k), 0.0
        mean1 = isempty(sm1.B0) ? sm1.x0 : sm1.B0 * inp.ux0[:, n]
        Pi = inv(sm1.P0)
        J[at(1), at(1)] .+= Pi
        h[at(1)] .+= Pi * mean1
        c -= (k * log(2π) + logdet(sm1.P0) + dot(mean1, Pi, mean1)) / 2
        for t in 1:len
            e = y[:, t] .- om.d .- om.D * inp.uy[n][:, t]
            J[at(t), at(t)] .+= om.C' * Ri * om.C .+ om.excess
            h[at(t)] .+= om.C' * Ri * e
            c -= (p * log(2π) + logdet(om.R) + dot(e, Ri, e) + gap(om.R_prior, p)) / 2
            t == 1 && continue
            if t == change && cp.jump !== nothing
                G = cp.jump.kind === :kick ? Matrix(1.0I, k, k) : zeros(k, k)
                o, S, Δ, extra = cp.jump.g[:, j], cp.jump.V[j], zeros(k, k), 0.0
            else
                sm = cp.LDSs[t < change ? 1 : j + 1].state_model
                u = inp.ux[n][:, t - 1]
                G, o, S = sm.A, sm.b .+ sm.B * u, sm.Q
                Δ = sm.A_prior === nothing ? zeros(k, k) : sm.A_prior.excess
                extra = gap(sm.Q_prior, k)
                if sm.B_prior !== nothing
                    L = kron(u', Matrix(1.0I, k, k))
                    extra += tr(inv(S) * L * sm.B_prior.cov * L')
                end
            end
            Si = inv(S)
            J[at(t), at(t)] .+= Si
            J[at(t), at(t - 1)] .-= Si * G
            J[at(t - 1), at(t)] .-= G' * Si
            J[at(t - 1), at(t - 1)] .+= G' * Si * G .+ Δ
            h[at(t)] .+= Si * o
            h[at(t - 1)] .-= G' * Si * o
            c -= (k * log(2π) + logdet(S) + dot(o, Si, o) + extra) / 2
        end
        S = Symmetric((J .+ J') ./ 2)
        return c + (len * k * log(2π) - logdet(S) + dot(h, S \ h)) / 2
    end
    terms = [none + value(len + 1, 1)]
    for j in 1:(K - 1), t in 2:len
        push!(terms, logp[t - 1, j] + value(t, j))
    end
    top = maximum(terms)
    return top + log(sum(exp, terms .- top))
end

function test_kernel_changepoint_bound_is_the_integral()
    for (i, jump) in enumerate((:none, :kick, :reset)), K in (2, 3)
        rng = MersenneTwister(60 + 10i + K)
        Φ = kcp_basis(rng, 8, 4)
        size_ = (; q=2, m0=2, uy=1, uz=1)
        cp = kcp_model(rng, K, Φ, 2; Q=true, A=true, B=true, R_prior=true, jump, size_...)
        lens = [fill(12, 25); 9; 7]
        inp = kcp_inputs(rng, lens; size_...)
        _, _, y = rand(rng, cp, lens; inp...)
        fit!(cp, y; inp..., max_iter=3, tol=0.0, progress=false)
        found = trial_elbos(cp, y; inp...)
        for n in (1, 2, length(lens) - 1, length(lens))
            @test found[n] ≈ kcp_trial_bound(cp, y[n], inp, n) rtol = 1e-8
        end
        # the plug-in score is the same without the parameters' uncertainty
        plain = KCPSSD._plugin_changepoint(cp)
        @test loglikelihood(cp, y; inp...) ≈ sum(trial_elbos(plain, y; inp...)) rtol = 1e-12
        @test loglikelihood(cp, y; inp...) > sum(found)
    end
end

function test_kernel_changepoint_em_never_falls()
    cases = [
        (; K=2, Q=true, A=true, B=true, R_prior=true, jump=:none),
        (; K=3, Q=true, A=true, B=true, R_prior=false, jump=:kick, diffusion=true),
        (; K=3, emission=:kernel, B=true, R_prior=true, jump=:reset, shared=false),
        (; K=2, emission=:constrained, B=true, jump=:kick),
        (; K=2, R_blocks=[1:3, 4:8], jump=:none, diffusion=true),
    ]
    for (i, case) in enumerate(cases)
        rng = MersenneTwister(80 + i)
        K = case.K
        Φ = kcp_basis(rng, 8, 4)
        size_ = (; q=2, m0=0, uy=1, uz=1)
        options = Base.structdiff(case, NamedTuple{(:K,)})
        truth = kcp_model(rng, K, Φ, 2; options..., size_...)
        lens = [fill(25, 40); 18; 31]
        inp = kcp_inputs(rng, lens; size_...)
        _, _, y = rand(rng, truth, lens; inp...)
        cp = kcp_model(
            rng,
            K,
            Φ,
            2;
            options...,
            size_...,
            H=Φ' * truth.LDSs[1].obs_model.C .+ 0.2 .* randn(rng, 4, 2),
        )
        trace = fit!(cp, y; inp..., max_iter=30, tol=0.0, progress=false)
        # each iteration's scale is the whole objective's
        @test all(diff(trace) .> -1e-6 * abs(trace[end]))
        @test trace[end] > trace[1] + 1
        @test elbo(cp, y; inp...) ≈ trace[end] rtol = 1e-9
    end
end

#= The gauge moves every regime, the jump and the priors together: the likelihood stays,
and the bound changes only by the prior on the loading. =#
function test_kernel_changepoint_gauge()
    for jump in (:none, :kick, :reset)
        rng = MersenneTwister(97)
        Φ = kcp_basis(rng, 8, 4)
        size_ = (; q=2, m0=0, uy=1, uz=1)
        cp = kcp_model(rng, 3, Φ, 2; Q=true, A=true, B=true, jump, size_...)
        inp = kcp_inputs(rng, fill(15, 30); size_...)
        _, _, y = rand(rng, cp, fill(15, 30); inp...)
        fit!(cp, y; inp..., max_iter=3, tol=0.0, progress=false)
        om = cp.LDSs[1].obs_model
        loading(om) = KCPSSD._loading_bound(om.posterior, kernel_covariance(om.prior))
        before = (loglikelihood(cp, y; inp...), elbo(cp, y; inp...) - loading(om))
        KCPSSD._apply_changepoint_gauge!(cp, [1.5 0.4; -0.3 0.7])
        @test loglikelihood(cp, y; inp...) ≈ before[1] rtol = 1e-9
        @test elbo(cp, y; inp...) - loading(om) ≈ before[2] rtol = 1e-9
        KCPSSD.validate_changepoint_lds(cp)
    end
end

function test_kernel_changepoint_recovers_the_change()
    rng = MersenneTwister(111)
    p, r, k = 12, 6, 2
    Φ = kcp_basis(rng, p, r)
    truth = kcp_model(rng, 3, Φ, k; q=0, uz=1)
    truth.hazard.W .= [1.5; -1.5;;]
    for (j, angle) in enumerate((0.05, 0.6, 1.4))
        sm = truth.LDSs[j].state_model
        sm.A .= 0.97 .* [cos(angle) -sin(angle); sin(angle) cos(angle)]
        sm.b .= 0
    end
    lens = fill(60, 120)
    inp = kcp_inputs(rng, lens; uz=1)
    z, _, y = rand(rng, truth, lens; inp...)
    cp = kcp_model(
        rng,
        3,
        Φ,
        k;
        Q=true,
        A=true,
        uz=1,
        gauge=:moment,
        H=Φ' * truth.LDSs[1].obs_model.C .+ 0.1 .* randn(rng, r, k),
    )
    for j in 1:3
        sm, true_ = cp.LDSs[j].state_model, truth.LDSs[j].state_model
        sm.A .= true_.A .+ 0.05 .* randn(rng, k, k)
        sm.b .= 0
    end
    calls = Int[]
    trace = fit!(
        cp,
        y[1:100];
        uz=inp.uz[1:100],
        y_test=y[101:120],
        uz_test=inp.uz[101:120],
        max_iter=40,
        tol=0.0,
        progress=false,
        callback=(model, iter) -> (push!(calls, iter); iter == 30),
    )
    @test calls == 1:30
    @test length(trace) == 30
    @test trace.test[end] > trace.test[1]
    post = smooth(cp, y; inp...)
    agree = mean(mean(argmax.(eachcol(post.γ[n])) .== z[n]) for n in eachindex(z))
    @test agree > 0.9
    # the loading's span and each regime's frequency, which no gauge changes
    span(C) = Matrix(qr(C).Q)[:, 1:k]
    C, C0 = cp.LDSs[1].obs_model.C, truth.LDSs[1].obs_model.C
    @test minimum(svdvals(span(C)' * span(C0))) > 0.98
    turn(A) = maximum(angle.(complex(eigvals(A))))
    for j in 1:3
        @test turn(cp.LDSs[j].state_model.A) ≈ turn(truth.LDSs[j].state_model.A) atol = 0.1
    end
    @test cp.hazard.W[1, 1] > 0.5 && cp.hazard.W[2, 1] < -0.5
    # one set of weights for the regimes, and the accessors
    names = [(q.name, q.regimes) for q in kernel_priors(cp)]
    @test sort(names) ==
        [("A_cols", [1, 2, 3]), ("A_rows", [1, 2, 3]), ("H", [1, 2, 3]), ("Q", [1, 2, 3])]
    w = kernel_weights(cp)
    @test w.regimes[1].Q == w.regimes[3].Q
    @test emission_posterior(cp).mean ≈ Φ' * C
    @test kernel_unit_steps(cp).steps >= 0
end

function test_kernel_changepoint_options()
    rng = MersenneTwister(131)
    Φ = kcp_basis(rng, 8, 4)
    cp = kcp_model(rng, 2, Φ, 2; Q=true, A=true)
    y = rand(rng, cp, fill(20, 20))[3]
    # a model that has not been fitted has a likelihood but no bound
    @test isfinite(loglikelihood(cp, y))
    @test_throws ArgumentError elbo(cp, y)
    # the best held-out model comes back whole, its shared priors still shared
    start = deepcopy(cp)
    trace = fit!(
        cp,
        y;
        y_test=y,
        max_iter=6,
        tol=0.0,
        progress=false,
        early_stopping=true,
        patience=5,
    )
    @test elbo(cp, y) ≈ maximum(trace.test) rtol = 1e-8
    priors = [lds.state_model.Q_prior.prior for lds in cp.LDSs]
    @test priors[1] === priors[2]
    # refusals
    plain = GaussianObservationModel(; C=randn(rng, 8, 2), R=Matrix(1.0I, 8, 8), d=zeros(8))
    sms = [kcp_state(rng, 2) for _ in 1:2]
    sms[1].A_prior = KernelMNPrior(kcp_prior(3, 2), kcp_prior(4, 2))
    @test_throws ArgumentError changepoint_lds(plain, sms)
    twice = kcp_state(rng, 2)
    om = start.LDSs[1].obs_model
    @test_throws ArgumentError changepoint_lds(om, [twice, twice])
end
