#=
A mixture LDS with constrained or kernel-prior emissions, one that all states share or one
for each, and with kernel priors on the states' dynamics (`mixture_lds.jl` on the updates of
`fit_kernel_SLDS.jl`). The models come from the changepoint tests' `kcp_model`.
=#

#= A mixture of `K` states with the regimes of `kcp_model`: one emission for all of them, or
with `own` one for each state, whose hyperparameters are then its own too. =#
function kmix_model(rng, K, Φ, k; own=false, tied=[:observation, :initial], uz=0, kw...)
    cps = [kcp_model(rng, K, Φ, k; shared=!own, kw...) for _ in 1:(own ? K : 1)]
    states = [lds.state_model for lds in cps[1].LDSs]
    emissions = [cp.LDSs[1].obs_model for cp in cps]
    # `kcp_model` gives all states the same covariances and initial mean
    foreach(((k, sm),) -> (sm.Q .*= k; sm.P0 ./= k), enumerate(states))
    if !(:initial in tied)
        foreach(sm -> sm.x0 .+= 0.5 .* randn(rng, k), states)
    end
    return mixture_lds(
        own ? emissions : emissions[1],
        states;
        weights=MixtureWeights(K, uz),
        tied_params=tied,
    )
end

#= A mixture whose states have constrained emissions of their own, but latents that mean the
same: each latent is the activity of its own two sources (`H_mask`). Kernel priors on the
dynamics are then priors on the latents themselves, and tied dynamics can have them. =#
function kmix_masked(rng, Φ; uz=0)
    k, mask = 2, Bool[1 0; 1 0; 0 1; 0 1]
    emissions = map(1:2) do _
        H = mask .* (1 .+ 0.5 .* randn(rng, 4, k))
        ConstrainedGaussianObservationModel(;
            basis=Φ, H, R=Matrix(0.3I, 8, 8), H_mask=BitMatrix(mask)
        )
    end
    states = [kcp_state(rng, k; q=2) for _ in 1:2]
    foreach(states) do sm
        sm.Q_prior = KernelIWPrior(kcp_prior(2, k))
        sm.A_prior = KernelMNPrior(kcp_prior(3, k), kcp_prior(4, k))
    end
    weights = MixtureWeights(2, uz)
    return mixture_lds(emissions, states; weights, tied_params=[:dynamics, :initial])
end

function kmix_inputs(rng, lens; uz=0, kw...)
    return (;
        kcp_inputs(rng, lens; kw...)..., uz=uz == 0 ? nothing : randn(rng, uz, length(lens))
    )
end

const _KMIX_ALL = (; Q=true, A=true, B=true, R_prior=true)

#= As for plain emissions: the changepoint model whose only possible change is at the first
transition is the same model, with the same fit. =#
function test_kernel_mixture_is_a_changepoint_at_the_first_transition()
    cases = [
        (; emission=:constrained, q=2, uy=1, uz=1),
        (; emission=:constrained, K=3, shrink=(; within=2.0, inputs=20.0), q=2),
        (; emission=:kernel, gauge=:bound),
        (; gauge=:none, uz=2),
        (; gauge=:moment, K=3, m0=2, uz=1),
        (; gauge=:bound, q=2, _KMIX_ALL...),
        (; gauge=:moment, q=2, uz=1, _KMIX_ALL..., shrink=(; within=0.0, inputs=0.0)),
        (; gauge=:none, K=3, q=2, _KMIX_ALL..., shrink=(; within=1.0, inputs=5.0)),
        (; emission=:constrained, q=2, B=true, Q=true, shrink=(; within=0.0, inputs=0.0)),
    ]
    for (i, case) in enumerate(cases)
        rng = MersenneTwister(700 + i)
        Φ = kcp_basis(rng, 8, 4)
        K, uz, shrink = get(case, :K, 2), get(case, :uz, 0), get(case, :shrink, nothing)
        dims = (; q=get(case, :q, 0), m0=get(case, :m0, 0), uy=get(case, :uy, 0))
        options = Base.structdiff(case, NamedTuple{(:K, :uz, :shrink)})
        mix = kmix_model(rng, K, Φ, 2; options..., uz)
        lens = [fill(15, 40); 6; 2; 21]
        inp = kmix_inputs(rng, lens; dims..., uz)
        _, _, y = rand(rng, mix, lens; inp...)
        changes = _mixture_as_changes(inp, lens)
        cp = _mixture_twin(mix)
        @test trial_elbos(mix, y; inp...) ≈ trial_elbos(cp, y; changes...) rtol = 1e-10
        kw = (; max_iter=20, tol=0.0, progress=false, shrink)
        trace = fit!(mix, y; inp..., kw...)
        want = fit!(cp, y; changes..., kw...)
        @test trace ≈ want rtol = 1e-8
        @test _mixture_distance(mix.LDSs, cp.LDSs) < 1e-6
        @test mix.weights.h0 ≈ cp.hazard.h0 atol = 1e-6
        @test mix.weights.W ≈ cp.hazard.W atol = 1e-6
        @test elbo(mix, y; inp...) ≈ trace[end] rtol = 1e-9
        @test loglikelihood(mix, y; inp...) ≈ loglikelihood(cp, y; changes...) rtol = 1e-8
        shrink === nothing || !haskey(case, :Q) || @test mix.charge !== nothing
    end
end

#= A trial's score under a state is what the LDS of that state's parameters gives it, their
posteriors' uncertainty included, whichever parts of the model the states share. That LDS's
bound has no function for one trial, so this takes the difference that the trial makes. =#
function test_kernel_mixture_states_are_kernel_ldss()
    for (own, tied) in (
        (false, [:observation, :initial]),
        (false, [:observation, :dynamics]),
        (true, Symbol[]),
        (true, [:initial]),
        (:masked, [:dynamics, :initial]),
    )
        rng = MersenneTwister(720)
        Φ = kcp_basis(rng, 8, 4)
        dims = (; q=2, uy=own === :masked ? 0 : 1, uz=1)
        mix = if own === :masked
            kmix_masked(rng, Φ; uz=1)
        else
            kmix_model(rng, 2, Φ, 2; own, tied, dims..., _KMIX_ALL...)
        end
        lens = [fill(15, 40); 6; 2; 21]
        inp = kmix_inputs(rng, lens; dims...)
        _, _, y = rand(rng, mix, lens; inp...)
        fit!(mix, y; inp..., max_iter=4, tol=0.0, progress=false)
        post = smooth(mix, y; inp...)
        plugin = smooth(KCPSSD._plugin_mixture(mix), y; inp...)
        pick(series, trials) = series === nothing ? nothing : series[trials]
        for (k, lds) in enumerate(mix.LDSs)
            function bound(trials)
                return elbo(lds, y[trials]; ux=inp.ux[trials], uy=pick(inp.uy, trials))
            end
            all_ = bound(1:43)
            for n in (1, 41, 42, 43)
                alone = all_ - bound(setdiff(1:43, n))
                @test post.state_loglik[k, n] ≈ alone atol = 1e-9 * abs(all_)
            end
            @test sum(plugin.state_loglik[k, :]) ≈ loglikelihood(lds, y; inp.ux, inp.uy) rtol =
                1e-9
        end
        @test loglikelihood(mix, y; inp...) ≈ plugin.loglik rtol = 1e-12
        @test loglikelihood(mix, y; inp...) > post.loglik
        # a trial of one bin has no transition
        first_(series) = series === nothing ? nothing : [s[:, 1:1] for s in series]
        one_ = smooth(mix, first_(y); ux=first_(inp.ux), uy=first_(inp.uy), inp.uz)
        @test all(isfinite, one_.state_loglik)
    end
end

# With everything tied this is one LDS with that emission.
function test_kernel_mixture_with_everything_tied_is_the_kernel_lds()
    cases = [
        (; emission=:constrained, uy=1, q=2),
        (; gauge=:bound, q=2),
        (; emission=:kernel, gauge=:moment, R_blocks=[1:3, 4:8]),
        (; q=2, Q=true, A=true, B=true),
    ]
    for (i, case) in enumerate(cases)
        rng = MersenneTwister(740 + i)
        Φ = kcp_basis(rng, 8, 4)
        dims = (; q=get(case, :q, 0), uy=get(case, :uy, 0))
        tied = [:observation, :initial, :dynamics]
        mix = kmix_model(rng, 2, Φ, 2; case..., tied)
        inp = kmix_inputs(rng, fill(30, 8); dims...)
        _, _, y = rand(rng, mix, fill(30, 8); inp...)
        lds = LinearDynamicalSystem(
            deepcopy((mix.LDSs[1].state_model, mix.LDSs[1].obs_model))...
        )
        kw = (; inp.ux, inp.uy)
        # with priors on the dynamics the two fits start apart and end in the same place
        apart = haskey(case, :Q)
        fit = (; max_iter=apart ? 400 : 8, tol=-1.0, progress=false)
        a, b = fit!(mix, y; kw..., fit...), fit!(lds, y; kw..., fit...)
        # the weights' prior is zero at their start, where they stay
        @test a[end] ≈ b[end] rtol = (apart ? 1e-5 : 1e-9)
        apart || @test a ≈ b rtol = 1e-9
        apart || @test _mixture_distance(mix.LDSs, fill(lds, 2)) < 1e-6
        @test mix.LDSs[1].state_model.A == mix.LDSs[2].state_model.A
    end
end

#= With every trial's state known, states with emissions of their own are fitted as separate
LDSs. =#
function test_kernel_mixture_with_own_emissions_is_separate_ldss()
    for (i, case) in enumerate((
        (; emission=:constrained, q=2, uy=1),
        (; emission=:kernel, gauge=:bound, q=0),
        (; gauge=:moment, q=2),
        (; gauge=:bound, q=2, Q=true, A=true),
    ))
        rng = MersenneTwister(760 + i)
        Φ = kcp_basis(rng, 8, 4)
        mix = kmix_model(rng, 2, Φ, 2; case..., own=true, tied=Symbol[])
        lens = fill(20, 30)
        inp = kmix_inputs(rng, lens; q=case.q, uy=get(case, :uy, 0))
        state = [isodd(n) ? 1 : 2 for n in eachindex(lens)]
        _, _, y = rand(rng, mix, lens; inp..., state)
        start = deepcopy(mix)
        apart = haskey(case, :Q)
        fit = (; max_iter=apart ? 300 : 10, tol=-1.0, progress=false)
        trace = fit!(mix, y; inp..., state, fit...)
        separate = map(1:2) do k
            lds = LinearDynamicalSystem(
                deepcopy((start.LDSs[k].state_model, start.LDSs[k].obs_model))...
            )
            mine = state .== k
            pick(series) = series === nothing ? nothing : series[mine]
            t = fit!(lds, y[mine]; ux=pick(inp.ux), uy=pick(inp.uy), fit...)
            (; lds, trace=t)
        end
        total = sum(s.trace for s in separate)
        @test trace[end] ≈ total[end] rtol = (apart ? 1e-5 : 1e-9)
        apart && continue
        @test trace ≈ total rtol = 1e-9
        @test _mixture_distance(mix.LDSs, [s.lds for s in separate]) < 1e-6
    end
end

# EM never falls with structured emissions, whatever is tied, and tied values stay equal.
function test_kernel_mixture_em_never_falls()
    observation = [:observation, :initial]
    cases = [
        (; own=false, tied=observation, emission=:constrained),
        (; own=false, tied=observation, _KMIX_ALL...),
        (; own=false, tied=[:observation], emission=:kernel, R_blocks=[1:3, 4:8], K=3),
        (; own=false, tied=[:observation, :dynamics], _KMIX_ALL...),
        (; own=false, tied=[:observation, :dynamics], Q=true, B=true, gauge=:none),
        (; own=false, tied=[observation; :B], emission=:constrained, K=3),
        (; own=false, tied=[observation; :B], R_prior=true),
        (; own=false, tied=[:observation, :A, :b, :B, :x0], emission=:constrained),
        (; own=false, tied=[:observation, :Q, :b]),
        (; own=true, tied=Symbol[], emission=:constrained),
        (; own=true, tied=Symbol[], _KMIX_ALL...),
        (; own=true, tied=[:initial], emission=:constrained, K=3),
        (; own=true, tied=[:dynamics], R_prior=true),
        (; own=:masked, tied=[:dynamics, :initial], uy=0),
        (; own=true, tied=[:initial, :B], R_prior=true),
        (; own=true, tied=[:Q]),
    ]
    for (i, case) in enumerate(cases)
        rng = MersenneTwister(780 + i)
        Φ = kcp_basis(rng, 8, 4)
        K = get(case, :K, 2)
        options = Base.structdiff(case, NamedTuple{(:K, :uy)})
        dims = (; q=2, uy=get(case, :uy, 1), uz=1)
        mix = if case.own === :masked
            kmix_masked(rng, Φ; uz=1)
        else
            kmix_model(rng, K, Φ, 2; options..., dims...)
        end
        lens = [fill(20, 40); 8; 1; 2]
        inp = kmix_inputs(rng, lens; dims...)
        _, _, y = rand(rng, mix, lens; inp...)
        # a start that is some way off
        for lds in mix.LDSs
            lds.state_model.A .*= 0.8
            lds.state_model.B .*= 0.5
        end
        fields = isempty(case.tied) ? Symbol[] : _mixture_tied_fields(case.tied)
        equal = Bool[]
        function check(model, iter)
            push!(
                equal,
                all(
                    _mixture_parameter(lds, f) == _mixture_parameter(model.LDSs[1], f) for
                    f in fields, lds in model.LDSs
                ),
            )
            return false
        end
        trace = fit!(mix, y; inp..., max_iter=30, tol=0.0, progress=false, callback=check)
        @test length(equal) == 30 && all(equal)
        @test all(diff(trace) .> -1e-6 * abs(trace[end]))
        @test trace[end] > trace[1] + 1
        @test elbo(mix, y; inp...) ≈ trace[end] rtol = 1e-9
        shared = mix.LDSs[1].obs_model === mix.LDSs[2].obs_model
        @test shared == (case.own === false)
    end
end

#= The gauge moves every state and the priors together: the likelihood stays, and the bound
changes only by the prior on the loading. An object that several states hold moves once. =#
function test_kernel_mixture_gauge()
    for tied in (
            [:observation, :initial],
            [:observation],
            [:observation, :x0],
            [:observation, :P0],
            [:observation, :dynamics],
        ),
        shrink in (nothing, (; within=0.0, inputs=0.0))

        shrink === nothing || !(:dynamics in tied) || continue
        rng = MersenneTwister(97)
        Φ = kcp_basis(rng, 8, 4)
        mix = kmix_model(rng, 3, Φ, 2; tied, q=2, uy=1, uz=1, Q=true, A=true, B=true)
        inp = kmix_inputs(rng, fill(15, 40); q=2, uy=1, uz=1)
        _, _, y = rand(rng, mix, fill(15, 40); inp...)
        fit!(mix, y; inp..., max_iter=3, tol=0.0, progress=false, shrink)
        om = mix.LDSs[1].obs_model
        loading(om) = KCPSSD._loading_bound(om.posterior, kernel_covariance(om.prior))
        before = (loglikelihood(mix, y; inp...), elbo(mix, y; inp...) - loading(om))
        KCPSSD._apply_mixture_gauge!(mix, [1.5 0.4; -0.3 0.7])
        @test loglikelihood(mix, y; inp...) ≈ before[1] rtol = 1e-9
        @test elbo(mix, y; inp...) - loading(om) ≈ before[2] rtol = 1e-9
        KCPSSD.validate_mixture_lds(mix)
    end
    # plain priors, of which partly tied regressions count a part once
    for tied in ([:observation, :B], [:observation, :A, :Q], [:observation, :b, :P0, :Q])
        rng = MersenneTwister(98)
        Φ = kcp_basis(rng, 8, 4)
        cp = kcp_model(rng, 2, Φ, 2; q=2)
        prior = MNPrior(; M₀=0.1 .* randn(rng, 2, 5), Λ=Matrix(0.5I, 5, 5))
        for lds in cp.LDSs
            lds.state_model.AB_prior = deepcopy(prior)
            lds.state_model.Q_prior = IWPrior(; Ψ=Matrix(0.1I, 2, 2), ν=5.0)
        end
        sms = [lds.state_model for lds in cp.LDSs]
        mix = mixture_lds(cp.LDSs[1].obs_model, sms; tied_params=tied)
        inp = kmix_inputs(rng, fill(15, 30); q=2)
        _, _, y = rand(rng, mix, fill(15, 30); inp...)
        fit!(mix, y; inp..., max_iter=3, tol=0.0, progress=false)
        om = mix.LDSs[1].obs_model
        loading(om) = KCPSSD._loading_bound(om.posterior, kernel_covariance(om.prior))
        before = (loglikelihood(mix, y; inp...), elbo(mix, y; inp...) - loading(om))
        KCPSSD._apply_mixture_gauge!(mix, [1.5 0.4; -0.3 0.7])
        @test loglikelihood(mix, y; inp...) ≈ before[1] rtol = 1e-9
        @test elbo(mix, y; inp...) - loading(om) ≈ before[2] rtol = 1e-9
    end
end

#= States copied from one fitted LDS hold records of its gauge, each its own. With a tied
observation they have one gauge, so the priors' offset under it counts once, as in the
changepoint model with that emission, and the first step of the gauge does not change the
objective. With emissions of their own the states' offsets add up. =#
function test_kernel_mixture_from_a_fitted_lds()
    # kernel priors on Q and R, whose terms the LDS's bound counts in another way
    kernels = (; none=(;), Q=(; Q=true), R=(; R_prior=true), all=_KMIX_ALL)
    cases = [(:none, :P0), (:none, :AB), (:Q, :P0), (:R, :P0), (:Q, :AB), (:all, :P0)]
    for (i, gauge) in enumerate((:bound, :moment)), (kernel, prior) in cases
        rng = MersenneTwister(790 + i)
        Φ = kcp_basis(rng, 8, 4)
        start = kcp_model(rng, 2, Φ, 2; gauge, q=2, kernels[kernel]...).LDSs[1]
        if prior === :P0
            start.state_model.P0_prior = IWPrior(; Ψ=Matrix(1.0I, 2, 2), ν=6.0)
        else
            start.state_model.AB_prior = MNPrior(zeros(2, 5), Matrix(1.0I, 5, 5))
        end
        lds = LinearDynamicalSystem(start.state_model, start.obs_model)
        lens = fill(20, 40)
        inp = kmix_inputs(rng, lens; q=2)
        y = rand(rng, lds, lens; ux=inp.ux)[2]
        fit!(lds, y; ux=inp.ux, max_iter=10, tol=0.0, progress=false)
        offset = lds.state_model.gauge.logprior_offset
        @test abs(offset) > 0.1
        states() = [deepcopy(lds.state_model) for _ in 1:2]

        mix = mixture_lds(
            deepcopy(lds.obs_model), states(); tied_params=[:observation, :initial]
        )
        twin = _mixture_twin(mix)
        changes = _mixture_as_changes(inp, lens)
        @test elbo(mix, y; inp...) ≈ elbo(twin, y; changes...) rtol = 1e-10
        # everything tied: the LDS itself, whose weights' prior is zero
        one_ = mixture_lds(
            deepcopy(lds.obs_model),
            states();
            tied_params=[:observation, :initial, :dynamics],
        )
        @test elbo(one_, y; inp...) ≈ elbo(lds, y; ux=inp.ux) rtol = 1e-10

        apart = mixture_lds([deepcopy(lds.obs_model) for _ in 1:2], states())
        state = [mod1(n, 2) for n in 1:40]
        halves = sum(1:2) do k
            mine = state .== k
            elbo(lds, y[mine]; ux=inp.ux[mine])
        end
        @test elbo(apart, y; inp..., state) ≈ halves rtol = 1e-10
    end
end

#= A state whose trials do not determine its parameters keeps those it has from the start of
the fit, where the parameters with kernel priors get their first posteriors, and those have a
spread that lets trials join the state. =#
function test_kernel_mixture_with_few_trials()
    priors = ((;), (; Q=true), (; A=true), (; B=true), (; R_prior=true), _KMIX_ALL)
    cases = [
        (; own, emission, prior) for prior in priors for (own, emission) in (
            (true, :kernel),
            (true, :constrained_kernel),
            (true, :constrained),
            (false, :constrained_kernel),
        )
    ]
    for (i, case) in enumerate(cases), few in (0, 1)
        rng = MersenneTwister(800 + i)
        Φ = kcp_basis(rng, 8, 4)
        tied = case.own ? Symbol[] : [:observation, :initial]
        # without a gauge step, which would rewrite a state's parameters for new coordinates
        gauge = :none
        mix = kmix_model(
            rng, 3, Φ, 2; case.own, tied, q=2, uy=1, case.emission, gauge, case.prior...
        )
        lens = [fill(20, 30); fill(2, few)]
        inp = kmix_inputs(rng, lens; q=2, uy=1)
        state = [mod1.(1:30, 2); fill(3, few)]
        y = rand(rng, mix, lens; inp..., state)[3]
        start = deepcopy(mix)
        trace = @test_logs (:warn, r"ended with few trials") match_mode = :any fit!(
            mix, y; inp..., state, max_iter=6, tol=0.0, progress=false
        )
        @test all(isfinite, trace) && trace[end] > trace[1]
        kept = case.own ? _MIXTURE_TEST_PARAMS : (; state=(:A, :b, :B, :Q))
        for names in kept, name in names
            @test _mixture_parameter(mix.LDSs[3], name) ≈
                _mixture_parameter(start.LDSs[3], name) rtol = 1e-10
        end
        @test _mixture_parameter(mix.LDSs[1], :A) != _mixture_parameter(start.LDSs[1], :A)
        # the posteriors are centred on those parameters, and are narrower than the prior
        sm, om = mix.LDSs[3].state_model, mix.LDSs[3].obs_model
        if case.own && om.prior !== nothing
            q = emission_posterior(om)
            loading = om.basis === nothing ? q.mean : om.basis * q.mean
            @test loading ≈ start.LDSs[3].obs_model.C rtol = 1e-8
            @test tr(KCPSSD._loading_moment(q) - q.mean * q.mean') <
                0.1 * size(q.mean, 2) * tr(kernel_covariance(om.prior))
        end
        if haskey(case.prior, :A)
            @test sm.A_prior.posterior.mean ≈ start.LDSs[3].state_model.A rtol = 1e-10
        end
        if haskey(case.prior, :B)
            @test sm.B_prior.mean ≈ start.LDSs[3].state_model.B rtol = 1e-10
        end
        @test elbo(mix, y; inp..., state) ≈ trace[end] rtol = 1e-9
    end

    # Trials of the kind that a state describes find it, although it starts without any.
    rng = MersenneTwister(830)
    Φ = kcp_basis(rng, 8, 4)
    for own in (true, false)
        tied = own ? Symbol[] : [:observation, :initial]
        truth = kmix_model(rng, 2, Φ, 2; own, tied, q=2, Q=true, A=true, B=true)
        lens = fill(30, 40)
        inp = kmix_inputs(rng, lens; q=2)
        z, _, y = rand(rng, truth, lens; inp..., state=[mod1(n, 2) for n in 1:40])
        mix = deepcopy(truth)
        responsibilities = [ones(1, 40); zeros(1, 40)]
        fit!(mix, y; inp..., responsibilities, max_iter=30, tol=0.0, progress=false)
        @test count(>(0.5), smooth(mix, y; inp...).γ[2, :]) >= 10
    end
end

#= States that differ in `A`, `b` and `Q` and share their input weights are found behind a
constrained emission, and so are the weights. =#
function test_kernel_mixture_recovers_the_states()
    rng = MersenneTwister(111)
    p, r, k, q = 12, 6, 3, 4
    Φ = kcp_basis(rng, p, r)
    for emission in (:constrained, :constrained_kernel)
        tied = [:observation, :initial, :B]
        truth = kmix_model(rng, 2, Φ, k; emission, tied, q, uz=1)
        truth.weights.W .= 1.2
        lens = fill(40, 160)
        inp = kmix_inputs(rng, lens; q, uz=1)
        z, _, y = rand(rng, truth, lens; inp...)
        # both states start as the first one, without its input weights
        lds = deepcopy(truth.LDSs[1])
        lds.state_model.B .= 0
        lds.state_model.A .= 0.5 .* I(k)
        mix = mixture_lds(
            lds.obs_model,
            [lds.state_model, lds.state_model];
            tied_params=tied,
            weights=MixtureWeights(2, 1),
        )
        some = 1:120
        pick(series) = (; ux=series.ux[some], uz=series.uz[:, some])
        fit!(
            mix,
            y[some];
            pick(inp)...,
            responsibilities=_mixture_hint(rng, z[some], 2),
            max_iter=60,
            tol=1e-3,
            progress=false,
        )
        post = smooth(mix, y; inp...)
        found = vec(mapslices(argmax, post.γ; dims=1))
        @test mean(found[121:end] .== z[121:end]) >= 0.95
        @test mix.weights.W[1] > 0.5
        # the effect of the inputs on the measurements, which no gauge changes
        effect(m) = m.LDSs[1].obs_model.C * m.LDSs[1].state_model.B
        @test effect(mix) ≈ effect(truth) rtol = 0.2
    end
end

function test_kernel_mixture_accessors_and_options()
    rng = MersenneTwister(131)
    Φ = kcp_basis(rng, 8, 4)
    mix = kmix_model(rng, 2, Φ, 2; Q=true, A=true)
    y = rand(rng, mix, fill(20, 30))[3]
    # a model that has not been fitted has a likelihood but no bound
    @test isfinite(loglikelihood(mix, y))
    @test_throws "have no posteriors yet" elbo(mix, y)
    # the best held-out model comes back whole, its shared priors still shared
    trace = fit!(
        mix,
        y;
        y_test=y,
        max_iter=6,
        tol=0.0,
        progress=false,
        early_stopping=true,
        patience=5,
    )
    @test elbo(mix, y) ≈ maximum(trace.test) rtol = 1e-8
    one_, two = (lds.state_model for lds in mix.LDSs)
    @test one_.Q_prior.prior === two.Q_prior.prior && one_.Q_prior !== two.Q_prior
    @test mix.LDSs[1].obs_model === mix.LDSs[2].obs_model
    names = [(q.name, q.regimes) for q in kernel_priors(mix)]
    @test sort(names) ==
        [("A_cols", [1, 2]), ("A_rows", [1, 2]), ("H", [1, 2]), ("Q", [1, 2])]
    @test kernel_weights(mix).regimes[1].Q == kernel_weights(mix).regimes[2].Q
    @test Φ * emission_posterior(mix).mean ≈ mix.LDSs[1].obs_model.C
    @test kernel_unit_steps(mix).steps >= 0

    # emissions of their own: one entry per state
    each = kmix_model(rng, 2, Φ, 2; own=true, tied=Symbol[], Q=true, A=true)
    fit!(each, y; max_iter=3, progress=false)
    for accessor in (kernel_weights, kernel_priors, kernel_unit_steps, emission_posterior)
        @test length(accessor(each)) == 2
    end
    @test Φ * emission_posterior(each)[2].mean ≈ each.LDSs[2].obs_model.C
    @test all(p -> p.regimes == [1], kernel_priors(each)[2])

    # tied dynamics hold one posterior
    together = kmix_model(
        rng, 2, Φ, 2; tied=[:observation, :dynamics], Q=true, A=true, uz=0
    )
    fit!(together, y; max_iter=3, progress=false)
    a, b = (lds.state_model for lds in together.LDSs)
    @test a.Q_prior === b.Q_prior && a.A_prior === b.A_prior && a.Q == b.Q && a.Q !== b.Q
end

#= An emission that is copied from another field by field shares its arrays, `excess` (what
the loading's uncertainty adds to the precision) included, which a fit writes too. =#
function test_kernel_mixture_copies_shared_arrays()
    rng = MersenneTwister(151)
    Φ = kcp_basis(rng, 8, 4)
    base = kmix_model(rng, 2, Φ, 2; own=true, tied=Symbol[], emission=:kernel)
    lens = fill(12, 40)
    y = rand(rng, base, lens)[3]
    γ = rand(rng, 2, 40)
    γ ./= sum(γ; dims=1)
    function model(copied)
        states = deepcopy([lds.state_model for lds in base.LDSs])
        om = deepcopy(base.LDSs[1].obs_model)
        fields = (name => getfield(om, name) for name in fieldnames(typeof(om)))
        other = typeof(om)(; fields..., prior=deepcopy(om.prior))
        return mixture_lds([om, copied ? deepcopy(om) : other], states)
    end
    shared, apart = model(false), model(true)
    one_, two = (lds.obs_model for lds in shared.LDSs)
    @test one_.excess !== two.excess
    fit = (; responsibilities=γ, max_iter=8, tol=0.0, progress=false)
    trace = fit!(shared, y; fit...)
    @test trace == fit!(apart, y; fit...)
    @test elbo(shared, y) ≈ trace[end] rtol = 1e-10
    two.excess = one_.excess
    @test_throws "an array of its own" SSD.validate_mixture_lds(shared)
end

# States that start alike are refused also when each has kernel priors of its own.
function test_kernel_mixture_refuses_a_symmetric_start()
    rng = MersenneTwister(161)
    Φ = kcp_basis(rng, 8, 4)
    base = kmix_model(rng, 2, Φ, 2; own=true, tied=Symbol[], q=2, _KMIX_ALL...)
    lens = fill(12, 30)
    inp = kmix_inputs(rng, lens; q=2)
    y = rand(rng, base, lens; inp...)[3]
    fit = (; inp..., max_iter=3, progress=false)
    lds = LinearDynamicalSystem(base.LDSs[1].state_model, base.LDSs[1].obs_model)
    function same()
        return mixture_lds(
            [deepcopy(lds.obs_model) for _ in 1:2], [deepcopy(lds.state_model) for _ in 1:2]
        )
    end
    @test_throws "EM cannot separate them" fit!(same(), y; fit...)
    stiff = same()
    stiff.LDSs[2].state_model.Q_prior = KernelIWPrior(kcp_prior(2, 4); dof=40)
    @test all(isfinite, fit!(stiff, y; fit...))
    fit!(lds, y; ux=inp.ux, max_iter=3, progress=false)
    @test_throws "EM cannot separate them" fit!(same(), y; fit...)
end

function test_kernel_mixture_refusals()
    rng = MersenneTwister(141)
    Φ = kcp_basis(rng, 8, 4)
    model(; kw...) = kmix_model(rng, 2, Φ, 2; q=2, uy=1, kw...)
    # a structured emission, and dynamics with kernel priors, are tied as a whole
    for name in (:C, :d, :D, :R)
        @test_throws "tied as a whole or not at all" model(; tied=[name])
    end
    for name in (:A, :b, :B, :Q)
        @test_throws "tied as a whole or not at all" model(;
            tied=[:observation, name], Q=true
        )
    end
    # states with emissions of their own have hyperparameters of their own
    cp = kcp_model(rng, 2, Φ, 2; Q=true)
    sms = [lds.state_model for lds in cp.LDSs]
    shared = [deepcopy(cp.LDSs[1].obs_model) for _ in 1:2]
    @test_throws "that another state holds too" mixture_lds(shared, sms)
    shared[2].prior = shared[1].prior
    plain = [kcp_state(rng, 2) for _ in 1:2]
    @test_throws "that another state holds too" mixture_lds(shared, plain)
    @test mixture_lds(shared, plain; tied_params=:observation) isa MixtureLDS
    # priors on the sources' scale are seen through each state's loading
    dynamics = kcp_model(rng, 2, Φ, 2; emission=:kernel, Q=true, shared=false)
    @test_throws "seen through the loading" mixture_lds(
        [deepcopy(dynamics.LDSs[1].obs_model) for _ in 1:2],
        [lds.state_model for lds in dynamics.LDSs];
        tied_params=:dynamics,
    )
    # options of the structured emissions, beside a plain one
    om = GaussianObservationModel(; C=randn(rng, 8, 2), R=Matrix(1.0I, 8, 8), d=zeros(8))
    @test_throws "a KernelIWPrior on Q needs" mixture_lds(om, sms)
    noisy = deepcopy(om)
    noisy.R_prior = KernelIWPrior(kcp_prior(5, 8))
    @test_throws "beside a constrained or kernel-prior emission" mixture_lds(noisy, plain)
    fixed = deepcopy(om)
    fixed.C_fixed = true
    @test_throws "C_fixed is not available" mixture_lds(fixed, plain)
    turned = deepcopy(plain)
    turned[1].gauge = KCPSSD.AffineGauge{Float64}(; map=Matrix(1.0I, 2, 2), offset=zeros(2))
    @test_throws "gauge" mixture_lds(om, turned)
    # a prior object that two states hold
    twice = deepcopy(sms)
    twice[2].Q_prior = twice[1].Q_prior
    @test_throws "objects of their own" mixture_lds(
        cp.LDSs[1].obs_model, twice; tied_params=:observation
    )
    # `shrink` needs a shared emission
    own = kmix_model(rng, 2, Φ, 2; own=true, tied=Symbol[])
    y = rand(rng, own, fill(10, 12))[3]
    shrink = (; within=0.0, inputs=0.0)
    @test_throws "shrink pulls" fit!(own, y; shrink, progress=false)
end
