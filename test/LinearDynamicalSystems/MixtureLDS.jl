# The mixture LDS as a model: its likelihood, EM, ties, weights, recovery and options.
# The changepoint tests' `_cplds_inputs` makes the inputs; `Optim` and `StableRNGs` are
# loaded by runtests.jl.

# A mixture whose states differ in every parameter that is not tied, with full noise
# covariances, and with a prior on every parameter if `priors`. The priors on regressions
# couple the regressors, unless `coupled=false`.
function _mixture(
    rng,
    K;
    D=2,
    p=4,
    ux=0,
    uy=0,
    ux0=0,
    uz=0,
    priors=false,
    coupled=true,
    tied=nothing,
    apart=1.0,
    weights=MixtureWeights(K, uz),
    fit_bool=nothing,
)
    function covariance(n, scale)
        root = randn(rng, n, n)
        return scale .* (root * root' ./ n + I)
    end
    function ridge(rows, cols)
        priors || return nothing
        Λ = covariance(cols, 0.5)
        return MNPrior(; M₀=0.2 .* randn(rng, rows, cols), Λ=coupled ? Λ : Λ .* I(cols))
    end
    function inverse_wishart(n)
        return priors ? IWPrior(; Ψ=covariance(n, 0.1), ν=Float64(n + 3)) : nothing
    end
    A0, b0, B0 = randn(rng, D, D), randn(rng, D), randn(rng, D, ux)
    C0, d0, D0 = randn(rng, p, D), randn(rng, p), 0.3 .* randn(rng, p, uy)
    states = map(1:K) do k
        A = A0 .+ apart .* randn(rng, D, D)
        GaussianStateModel(;
            A=(0.9 - 0.1k) .* A ./ opnorm(A),
            Q=covariance(D, 0.05k),
            b=0.3 .* (b0 .+ apart .* randn(rng, D)),
            B=0.4 .* (B0 .+ apart .* randn(rng, D, ux)),
            x0=ux0 == 0 ? randn(rng, D) : zeros(D),
            B0=randn(rng, D, ux0),
            P0=covariance(D, 0.2),
            AB_prior=ridge(D, D + 1 + ux),
            Q_prior=inverse_wishart(D),
            x0_prior=ridge(D, max(1, ux0)),
            P0_prior=inverse_wishart(D),
        )
    end
    emissions = map(1:K) do k
        GaussianObservationModel(;
            C=C0 .+ 0.5apart .* randn(rng, p, D),
            R=covariance(p, 0.1),
            d=d0 .+ 0.5apart .* randn(rng, p),
            D=D0 .+ 0.2apart .* randn(rng, p, uy),
            CD_prior=ridge(p, D + 1 + uy),
            R_prior=inverse_wishart(p),
        )
    end
    return mixture_lds(emissions, states; weights, tied_params=tied, fit_bool)
end

# The changepoint tests' inputs, with the covariates `uz` as one column per trial.
function _mixture_test_inputs(rng, lens; uz=0, kw...)
    return (;
        _cplds_inputs(rng, lens; kw...)...,
        uz=uz == 0 ? nothing : randn(rng, uz, length(lens)),
    )
end

# Move every state's parameters, the tied ones by the same amount.
function _mixture_perturb!(rng, mix, scale=0.1)
    for lds in mix.LDSs,
        (model, names) in ((lds.state_model, (:A, :b, :B)), (lds.obs_model, (:C, :d, :D)))

        for name in names
            array = getproperty(model, name)
            array .+= scale .* randn(rng, size(array))
        end
    end
    SSD._tie_states!(mix.LDSs, SSD._mixture_ties(mix))
    return mix
end

const _MIXTURE_TEST_PARAMS = (;
    state=(:x0, :B0, :P0, :A, :b, :B, :Q), observation=(:C, :d, :D, :R)
)
function _mixture_parameter(lds, name)
    model = name in _MIXTURE_TEST_PARAMS.state ? lds.state_model : lds.obs_model
    return getproperty(model, name)
end
function _mixture_parameters(lds)
    return [
        Array(_mixture_parameter(lds, n)) for names in _MIXTURE_TEST_PARAMS for n in names
    ]
end

# The largest difference between two models' parameters.
function _mixture_distance(as, bs)
    pairs_ = zip(
        reduce(vcat, _mixture_parameters.(as)), reduce(vcat, _mixture_parameters.(bs))
    )
    return maximum(maximum(abs, a .- b; init=0.0) for (a, b) in pairs_)
end

# The same trials in the changepoint model: a trial that can change at its first
# transition only has one regime for all its transitions.
function _mixture_twin(mix; kw...)
    (; h0, W, h0_mean, ridge, fit) = mix.weights
    hazard = ChangepointHazard(copy(h0), copy(W), copy(h0_mean), ridge, fit)
    # one copy of everything, in which priors that the states share stay shared
    emission, states = deepcopy((
        mix.LDSs[1].obs_model, [lds.state_model for lds in mix.LDSs]
    ))
    return changepoint_lds(emission, states; hazard, kw...)
end
function _mixture_as_changes(inp, lens)
    return (;
        inp...,
        uz=if inp.uz === nothing
            nothing
        else
            [repeat(inp.uz[:, n], 1, len) for (n, len) in enumerate(lens)]
        end,
        onset=1,
        until=1,
    )
end

#= One state's joint Gaussian of a trial's latents, stacked over the bins, and of its
observations, from the model's definition. =#
function _mixture_joint(lds, y, u0, u, v)
    sm, om = lds.state_model, lds.obs_model
    D, len = lds.latent_dim, size(y, 2)
    at(t) = ((t - 1) * D + 1):(t * D)
    # `x = F e` with independent `e_1 ~ N(x0, P0)` and `e_t ~ N(b + B u, Q)`
    F, mean_e, cov_e = Matrix(1.0I, D * len, D * len),
    zeros(D * len),
    zeros(D * len, D * len)
    mean_e[at(1)] = isempty(sm.B0) ? sm.x0 : sm.B0 * u0
    cov_e[at(1), at(1)] = sm.P0
    for t in 2:len
        F[at(t), :] = sm.A * F[at(t - 1), :]
        F[at(t), at(t)] = Matrix(1.0I, D, D)
        mean_e[at(t)] = sm.b .+ sm.B * u[:, t - 1]
        cov_e[at(t), at(t)] = sm.Q
    end
    mean_x, cov_x = F * mean_e, Symmetric(F * cov_e * F')
    C = kron(I(len), om.C)
    mean_y = C * mean_x .+ vec(om.d .+ om.D * v)
    cov_y = Symmetric(C * cov_x * C' .+ kron(I(len), Matrix(om.R)))
    residual = vec(y) .- mean_y
    gain = cov_x * C' / cov_y
    return (;
        loglik=logpdf(MvNormal(mean_y, cov_y), vec(y)),
        x=reshape(mean_x .+ gain * residual, D, len),
        cov=cov_x .- gain * C * cov_x,
    )
end

#= Every score and posterior of the model against the joint Gaussians of its trials. =#
function test_mixture_is_the_sum_over_its_states()
    lens = [6, 1, 2, 9, 6, 1, 13]
    known = [0, 2, 0, 1, 0, 3, 0]
    for K in (2, 3), tied in (nothing, [:C, :d, :D], [:observation, :initial], [:dynamics])
        rng = StableRNG(70 + K)
        dims = (; ux=2, uy=1, ux0=K == 2 ? 0 : 2, uz=2)
        mix = _mixture(rng, K; dims..., D=3, tied)
        mix.weights.h0 .= 0.7 .* randn(rng, K - 1)
        mix.weights.W .= randn(rng, K - 1, 2)
        inp = _mixture_test_inputs(rng, lens; dims...)
        _, _, y = rand(rng, mix, lens; inp...)
        N = length(lens)
        joint = [
            _mixture_joint(
                mix.LDSs[k],
                y[n],
                dims.ux0 == 0 ? zeros(0) : inp.ux0[:, n],
                inp.ux[n],
                inp.uy[n],
            ) for k in 1:K, n in 1:N
        ]
        state_loglik = [j.loglik for j in joint]
        for state in (nothing, min.(known, K))
            log_prior = reduce(
                hcat,
                map(1:N) do n
                    state === nothing || state[n] == 0 || return log.((1:K) .== state[n])
                    odds = [0; mix.weights.h0 .+ mix.weights.W * inp.uz[:, n]]
                    odds .- log(sum(exp, odds))
                end,
            )
            total = [logsumexp(state_loglik[:, n] .+ log_prior[:, n]) for n in 1:N]
            γ = exp.(state_loglik .+ log_prior .- total')
            can_average = tied !== nothing && tied != [:dynamics]
            post = smooth(mix, y; inp..., state, by_state=true, return_cov=can_average)
            @test post.state_loglik ≈ state_loglik rtol = 1e-10
            @test post.log_prior ≈ log_prior rtol = 1e-12
            @test post.γ ≈ γ rtol = 1e-9
            @test post.trial_loglik ≈ total rtol = 1e-10
            @test post.loglik ≈ sum(total) rtol = 1e-10
            @test trial_elbos(mix, y; inp..., state) ≈ total rtol = 1e-10
            @test loglikelihood(mix, y; inp..., state) ≈ sum(total) rtol = 1e-10
            @test all(
                isapprox(post.x_state[k][n], joint[k, n].x; rtol=1e-8) for k in 1:K,
                n in 1:N
            )
            @test (post.x === nothing) == !can_average
            can_average || continue
            for n in 1:N
                x = sum(γ[k, n] .* joint[k, n].x for k in 1:K)
                @test post.x[n] ≈ x rtol = 1e-8
                for t in 1:lens[n]
                    at = ((t - 1) * 3 + 1):(t * 3)
                    p = sum(1:K) do k
                        e = joint[k, n].x[:, t] .- x[:, t]
                        γ[k, n] .* (joint[k, n].cov[at, at] .+ e * e')
                    end
                    @test post.p[n][:, :, t] ≈ p rtol = 1e-7
                end
            end
        end
    end
end

#= With the observation and the initial state tied, the changepoint model whose only
possible change is at the first transition is the same model, and its EM the same EM. =#
function test_mixture_is_a_changepoint_at_the_first_transition()
    cases = [
        (; K=2),
        (; K=2, uz=2, ux=2, uy=1, priors=true),
        (; K=3, uz=1, ux=1, ux0=2),
        (; K=3, uz=2, shrink=(; within=0.0, inputs=0.0), priors=true),
        (; K=2, ux=2, uz=1, shrink=(; within=3.0, inputs=40.0)),
    ]
    for (i, case) in enumerate(cases)
        rng = StableRNG(200 + i)
        dims = (;
            ux=get(case, :ux, 0),
            uy=get(case, :uy, 0),
            ux0=get(case, :ux0, 0),
            uz=get(case, :uz, 0),
        )
        (; K) = case
        weights = MixtureWeights(
            K, dims.uz; ridge=0.05, h0_mean=collect(0.3 .* (1:(K - 1)))
        )
        mix = _mixture(
            rng,
            K;
            dims...,
            weights,
            priors=get(case, :priors, false),
            tied=[:observation, :initial],
        )
        mix.weights.W .= 0.8 .* randn(rng, size(mix.weights.W))
        lens = [fill(12, 25); 2; 5; 2; 19]
        inp = _mixture_test_inputs(rng, lens; dims...)
        _, _, y = rand(rng, mix, lens; inp...)
        _mixture_perturb!(rng, mix)
        changes = _mixture_as_changes(inp, lens)
        cp = _mixture_twin(mix)
        @test trial_elbos(mix, y; inp...) ≈ trial_elbos(cp, y; changes...) rtol = 1e-10
        kw = (; max_iter=20, tol=0.0, progress=false, shrink=get(case, :shrink, nothing))
        trace = fit!(mix, y; inp..., kw...)
        want = fit!(cp, y; changes..., kw...)
        @test trace ≈ want rtol = 1e-8
        @test _mixture_distance(mix.LDSs, cp.LDSs) < 1e-8
        @test mix.weights.h0 ≈ cp.hazard.h0 atol = 1e-8
        @test mix.weights.W ≈ cp.hazard.W atol = 1e-8
    end

    # Known states: a change that is certain, or that comes too late to matter.
    rng = StableRNG(230)
    K = 3
    mix = _mixture(rng, K; ux=1, tied=[:observation, :initial])
    lens = [fill(12, 24); 7; 3; 9]
    inp = _mixture_test_inputs(rng, lens; ux=1)
    state = [mod1(n, K) for n in eachindex(lens)]
    _, _, y = rand(rng, mix, lens; inp..., state)
    cp = _mixture_twin(mix)
    cp.hazard.h0 .= 800
    cp.hazard.h0_mean .= 800
    cp.hazard.fit = false
    last_ = [state[n] == 1 ? lens[n] : 1 for n in eachindex(lens)]
    changes = (; inp.ux, onset=last_, until=last_, branch=[k == 1 ? 0 : k for k in state])
    @test trial_elbos(mix, y; inp..., state) ≈ trial_elbos(cp, y; changes...) rtol = 1e-10
    kw = (; max_iter=20, tol=0.0, progress=false)
    @test fit!(mix, y; inp..., state, kw...) ≈ fit!(cp, y; changes..., kw...) rtol = 1e-8
    @test _mixture_distance(mix.LDSs, cp.LDSs) < 1e-8
    @test iszero(mix.weights.h0)          # nothing informs the states' probabilities
end

# With everything tied, the states' probabilities do not matter: this is one LDS.
function test_mixture_with_everything_tied_is_the_lds()
    for K in (2, 3), priors in (false, true)
        rng = StableRNG(300 + K)
        dims = (; ux=2, uy=1, ux0=priors ? 0 : 2)
        weights = MixtureWeights(K, 1; fit=false)
        tied = [:observation, :initial, :dynamics]
        mix = _mixture(rng, K; dims..., priors, tied, weights)
        lens = [fill(14, 12); 5; 2; 9]
        inp = _mixture_test_inputs(rng, lens; dims..., uz=1)
        _, _, y = rand(rng, mix, lens; inp...)
        _mixture_perturb!(rng, mix)
        lds = deepcopy(mix.LDSs[1])
        kw = (; inp.ux0, inp.ux, inp.uy)
        @test trial_elbos(mix, y; inp...) ≈ trial_elbos(lds, y; kw...) rtol = 1e-10
        fit = (; max_iter=20, tol=0.0, progress=false)
        # the states agree in everything, which only here is no mistake
        trace, want = fit!(mix, y; inp..., fit...), fit!(lds, y; kw..., fit...)
        @test trace ≈ want rtol = 1e-9
        @test _mixture_distance(mix.LDSs, fill(lds, K)) < 1e-7
    end
end

# The M-step of an LDS from trials with weights, by the functions of the plain LDS.
function _mixture_weighted_mstep!(lds, y, weights; kw...)
    lens = size.(y, 2)
    (; latent_dim, obs_dim, ux_dim, uy_dim) = lds
    function workspace()
        return SSD.SmoothWorkspace(
            Float64, latent_dim, obs_dim, maximum(lens); ux_dim, uy_dim
        )
    end
    data = SSD.Data(lds, y; kw...)
    tfs = SSD.initialize_FilterSmooth(lds, lens)
    SSD.smooth!(lds, tfs, data, [workspace() for _ in 1:Threads.maxthreadid()])
    suf = SSD._initialize_td_sufficient_statistics(Float64, lds, lens)
    SSD._aggregate_td_suff_stats_weighted!(
        suf, tfs, lds, data, [fill(w, n) for (w, n) in zip(weights, lens)], workspace()
    )
    SSD.mstep!(lds, suf, workspace())
    return lds
end

#= With nothing tied, the states' M-steps are those of separate weighted LDSs, and with
every trial's state known the whole fit is one LDS fit per state. =#
function test_mixture_with_nothing_tied_is_separate_ldss()
    for priors in (false, true)
        rng = StableRNG(400)
        K, dims = 3, (; ux=1, uy=1, ux0=priors ? 0 : 2)
        mix = _mixture(rng, K; dims..., priors)
        lens = [fill(14, 40); 5; 2; 9]
        inp = _mixture_test_inputs(rng, lens; dims...)
        state = [mod1(n, K) for n in eachindex(lens)]
        _, _, y = rand(rng, mix, lens; inp..., state)
        kw = (; inp.ux0, inp.ux, inp.uy)
        start = deepcopy(mix)

        responsibilities = rand(rng, K, length(lens)) .+ 0.05
        responsibilities ./= sum(responsibilities; dims=1)
        fit!(mix, y; inp..., responsibilities, max_iter=2, tol=0.0, progress=false)
        for k in 1:K
            lds = deepcopy(start.LDSs[k])
            _mixture_weighted_mstep!(lds, y, responsibilities[k, :]; kw...)
            @test _mixture_distance(mix.LDSs[k:k], [lds]) < 1e-8
        end

        mix = deepcopy(start)
        fit = (; max_iter=25, tol=0.0, progress=false)
        trace = fit!(mix, y; inp..., state, fit...)
        separate = map(1:K) do k
            lds, mine = deepcopy(start.LDSs[k]), findall(==(k), state)
            pick(series) = series === nothing ? nothing : series[mine]
            ux0 = inp.ux0 === nothing ? nothing : inp.ux0[:, mine]
            t = fit!(lds, y[mine]; ux0, ux=pick(inp.ux), uy=pick(inp.uy), fit...)
            (; lds, trace=t)
        end
        @test trace ≈ sum(s.trace for s in separate) rtol = 1e-9
        @test _mixture_distance(mix.LDSs, [s.lds for s in separate]) < 1e-7
        @test iszero(mix.weights.h0)
    end
end

# With every state known, tied parameters are those of an LDS whose other parameters depend
# on the trial's state.
function test_mixture_with_known_states_is_a_grouped_lds()
    varying = [
        ((:A, :b, :B, :Q), ()),
        ((:Q,), ()),
        ((:A, :b, :B), ()),
        ((:x0, :P0), (:R,)),
        ((:x0, :A, :b, :B, :Q), (:C, :d, :D)),
        ((:P0,), (:C, :d, :D, :R)),
    ]
    for (sm_free, om_free) in varying, priors in (false, true)
        rng = StableRNG(500)
        dims = (; ux=2, uy=1)
        truth = _mixture(rng, 2; dims..., priors)
        lens = fill(14, 40)
        inp = _mixture_test_inputs(rng, lens; dims...)
        state = [isodd(n) ? 1 : 2 for n in eachindex(lens)]
        _, _, y = rand(rng, truth, lens; inp..., state)
        _mixture_perturb!(rng, truth)
        # every state starts from the first one's parameters, as every group does
        free = (sm_free..., om_free...)
        tied = [n for n in (:x0, :P0, :A, :b, :B, :Q, :C, :d, :D, :R) if !(n in free)]
        sm, om = truth.LDSs[1].state_model, truth.LDSs[1].obs_model
        mix = mixture_lds(deepcopy(om), [deepcopy(sm), deepcopy(sm)]; tied_params=tied)
        sm, om = deepcopy((sm, om))
        isempty(sm_free) || (sm.depends_on = NamedTuple(n => state for n in sm_free))
        isempty(om_free) || (om.depends_on = NamedTuple(n => state for n in om_free))
        lds = LinearDynamicalSystem(sm, om)
        fit = (; max_iter=15, tol=0.0, progress=false)
        trace = fit!(mix, y; inp..., state, fit...)
        @test trace ≈ fit!(lds, y; inp.ux, inp.uy, fit...) rtol = 1e-9
        for (model, names) in ((sm, sm_free), (om, om_free)), name in names, k in 1:2
            @test _mixture_parameter(mix.LDSs[k], name) ≈ group_parameter(model, name, k) atol =
                1e-7
        end
        for name in tied
            shared = name in _MIXTURE_TEST_PARAMS.state ? sm : om
            @test _mixture_parameter(mix.LDSs[2], name) ≈ getproperty(shared, name) atol =
                1e-7
        end
    end
end

# The names that every alias and name ties, as fields of the models.
function _mixture_tied_fields(tied)
    aliases = Dict(
        :observation => (:C, :d, :D, :R),
        :initial => (:x0, :B0, :P0),
        :dynamics => (:A, :b, :B, :Q),
        :x0 => (:x0, :B0),
        :B0 => (:x0, :B0),
    )
    return unique(reduce(vcat, [collect(get(aliases, n, (n,))) for n in tied]))
end

#= EM never falls, whichever parameters are tied, and the states hold the same values of
those at every iteration, to the last bit. =#
function test_mixture_em_never_falls()
    names = [:x0, :P0, :A, :b, :B, :Q, :C, :d, :D, :R, :B0]
    ties = [
        [[n] for n in [:observation; :initial; :dynamics; names]]
        [[:A, :Q], [:B, :Q], [:C, :R], [:b, :d], [:A, :b, :B], [:C, :d, :D], [:Q, :R]]
        [[:B, :observation, :initial], [:A, :b, :observation], [:x0, :dynamics]]
    ]
    for (i, tied) in enumerate(ties)
        rng = StableRNG(600 + i)
        K, priors = isodd(i) ? 2 : 3, i % 4 < 2
        dims = (; ux=2, uy=1, ux0=(i % 3 == 0 || :B0 in tied) ? 2 : 0, uz=1)
        # a part of a regression can be tied beside its covariance if its prior splits
        coupled = !(:Q in tied || :R in tied)
        mix = _mixture(rng, K; dims..., priors, coupled, tied)
        mix.weights.W .= randn(rng, K - 1, 1)
        lens = [fill(10, 30); 15; 1; 2; 15]
        inp = _mixture_test_inputs(rng, lens; dims...)
        _, _, y = rand(rng, mix, lens; inp...)
        _mixture_perturb!(rng, mix, 0.3)
        fields = _mixture_tied_fields(tied)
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
        @test all(diff(trace) .> -1e-7 * abs(trace[end]))
        @test trace[end] > trace[1] + 1
        @test elbo(mix, y; inp...) ≈ trace[end] rtol = 1e-10
        for name in setdiff(names[1:10], fields)
            dims.ux0 > 0 && name === :x0 && continue        # `B0` is in its place
            array(k) = _mixture_parameter(mix.LDSs[k], name)
            @test array(1) != array(2)
        end
        @test mix.tied == [n for n in names[1:10] if n in fields]
    end
end

#= States that share the inputs' weights and nothing else of their dynamics: the update is
solved by blocks, and the fit ends where the objective is flat in the states' own `A`, `b`
and `Q` and in the common `B`. =#
function test_mixture_with_common_input_weights()
    for (K, priors) in ((2, false), (3, true))
        rng = StableRNG(80 + K)
        tied = [:observation, :initial, :B]
        mix = _mixture(rng, K; ux=3, p=5, priors, tied)
        foreach(lds -> lds.obs_model.R .*= 0.1, mix.LDSs)
        lens = fill(12, 60)
        inp = _mixture_test_inputs(rng, lens; ux=3)
        _, _, y = rand(rng, mix, lens; inp...)
        _mixture_perturb!(rng, mix)
        function slopes(names, states; h=1e-5)
            arrays = [getproperty(mix.LDSs[k].state_model, n) for n in names, k in states]
            return map(CartesianIndices(arrays[1])) do i
                # `Q` moves symmetrically, and a shared array in every state
                at = unique((i, CartesianIndex(reverse(Tuple(i)))))
                at = names == (:Q,) ? at : (i,)
                move!(by) = foreach(array -> foreach(j -> array[j] += by, at), arrays)
                move!(h)
                up = elbo(mix, y; inp...)
                move!(-2h)
                down = elbo(mix, y; inp...)
                move!(h)
                (up - down) / 2h
            end
        end
        function steepest()
            return maximum(
                maximum(abs, s) for s in (
                    slopes((:B,), 1:K),
                    (slopes((name,), k:k) for name in (:A, :b, :Q), k in 1:K)...,
                )
            )
        end
        before = steepest()
        trace = fit!(mix, y; inp..., max_iter=3000, tol=1e-9, progress=false)
        @test all(diff(trace) .> -1e-7 * abs(trace[end]))
        @test all(lds.state_model.B == mix.LDSs[1].state_model.B for lds in mix.LDSs)
        @test steepest() < 1e-3 * before
        @test mix.LDSs[1].state_model.A != mix.LDSs[2].state_model.A
    end
end

#= Fisher's identity: the gradient of the exact log-likelihood is the expected gradient of
the complete data's, which the E-step's statistics give in closed form. =#
function test_mixture_statistics_give_the_likelihoods_gradient()
    rng = StableRNG(5)
    K, dims = 3, (; ux=1, uy=1, ux0=2, uz=2)
    mix = _mixture(rng, K; dims...)
    mix.weights.W .= randn(rng, K - 1, 2)
    lens = [fill(12, 10); 1; 2; 7; 1]
    inp = (; _mixture_test_inputs(rng, lens; dims...)..., state=[2; 0; 1; fill(0, 11)])
    _, _, y = rand(rng, mix, lens; inp...)
    _mixture_perturb!(rng, mix)
    post = SSD._mixture_estep(mix, SSD._MixtureData(mix, y; inp...))
    st = post.stats
    function slopes(array, directions; h=1e-5)
        start = copy(array)
        return map(directions) do direction
            array .= start .+ h .* direction
            up = loglikelihood(mix, y; inp...)
            array .= start .- h .* direction
            down = loglikelihood(mix, y; inp...)
            array .= start
            (up - down) / 2h
        end
    end
    function entry(array, i, j=nothing)
        e = zeros(size(array))
        e[i] = 1
        j === nothing || (e[j] = 1)
        return e
    end
    function agree(array, gradient)
        directions = [entry(array, i) for i in eachindex(array)]
        return isapprox(slopes(array, directions), vec(gradient); rtol=1e-5, atol=1e-5)
    end
    # a covariance moves symmetrically
    function agree_covariance(S, scatter, n)
        gradient = (S \ scatter / S .- n .* inv(S)) ./ 2
        directions = [
            entry(S, CartesianIndex(i, j), CartesianIndex(j, i)) for j in axes(S, 2) for
            i in 1:j
        ]
        want = [sum(gradient .* e) for e in directions]
        return isapprox(slopes(S, directions), want; rtol=1e-5, atol=1e-5)
    end
    scatter(yy, xy, xx, M) = yy .- M * xy .- xy' * M' .+ M * xx * M'
    for k in 1:K
        sm, om = mix.LDSs[k].state_model, mix.LDSs[k].obs_model
        M = [sm.A sm.b sm.B]
        G = sm.Q \ (st.dyn_xy[k]' .- M * st.dyn_xx[k])
        @test agree(sm.A, G[:, 1:2]) && agree(sm.b, G[:, 3]) && agree(sm.B, G[:, 4:4])
        S = scatter(st.dyn_yy[k], st.dyn_xy[k], st.dyn_xx[k], M)
        @test agree_covariance(sm.Q, S, st.dyn_n[k])
        M = [om.C om.d om.D]
        G = om.R \ (st.obs_xy[k]' .- M * st.obs_xx[k])
        @test agree(om.C, G[:, 1:2]) && agree(om.d, G[:, 3]) && agree(om.D, G[:, 4:4])
        S = scatter(st.obs_yy[k], st.obs_xy[k], st.obs_xx[k], M)
        @test agree_covariance(om.R, S, st.obs_n[k])
        G = sm.P0 \ (st.init_u0x[k]' .- sm.B0 * st.init_u0u0[k])
        @test agree(sm.B0, G)
        S = scatter(st.init_xx[k], st.init_u0x[k], st.init_u0u0[k], sm.B0)
        @test agree_covariance(sm.P0, S, st.init_n[k])
    end
    open_ = inp.state .== 0
    excess = (post.γ .- exp.(post.log_prior))[2:end, open_]
    @test agree(mix.weights.h0, sum(excess; dims=2))
    @test agree(mix.weights.W, excess * inp.uz[:, open_]')
end

# The objective's priors, summed by hand from the densities: a tied parameter's once.
function test_mixture_logprior_counts_tied_parameters_once()
    # up to the constants of its own parameters, as every log prior of the package
    iw(S, prior) = -((prior.ν + size(S, 1) + 1) * logdet(S) + tr(prior.Ψ / S)) / 2
    function mn(M, S, prior)
        E = M .- prior.M₀
        return -(size(prior.Λ, 1) * logdet(S) + tr(prior.Λ * E' * (S \ E))) / 2
    end
    K = 3
    for tied in (Symbol[], [:observation], [:initial, :dynamics], [:A, :b, :B], [:R], [:x0])
        mix = _mixture(StableRNG(8), K; ux=1, uy=1, uz=2, priors=true, tied)
        mix.weights.h0 .= [0.4, -1.0]
        mix.weights.W .= [0.5 1.0; -0.3 0.1]
        mix.weights.h0_mean .= [0.1, 0.2]
        ties = SSD._mixture_ties(mix)
        versions(tied...) = all(tied) ? 1 : K
        want =
            -0.01 / 2 *
            (sum(abs2, mix.weights.h0 .- mix.weights.h0_mean) + sum(abs2, mix.weights.W))
        for (k, lds) in enumerate(mix.LDSs)
            sm, om = lds.state_model, lds.obs_model
            # a coefficient's prior is scaled by its covariance, so it is counted for
            # every version of the pair
            k <= versions(ties.P0) && (want += iw(sm.P0, sm.P0_prior))
            k <= versions(ties.x0, ties.P0) &&
                (want += mn(reshape(sm.x0, :, 1), sm.P0, sm.x0_prior))
            k <= versions(ties.Q) && (want += iw(sm.Q, sm.Q_prior))
            k <= versions(ties.all_dyn, ties.Q) &&
                (want += mn([sm.A sm.b sm.B], sm.Q, sm.AB_prior))
            k <= versions(ties.R) && (want += iw(om.R, om.R_prior))
            k <= versions(ties.all_obs, ties.R) &&
                (want += mn([om.C om.d om.D], om.R, om.CD_prior))
        end
        @test SSD._mixture_logprior(mix) ≈ want rtol = 1e-12
    end
end

# The update of the states' probabilities against a generic optimiser.
function test_mixture_weights_are_the_penalized_maximum()
    rng = StableRNG(9)
    K, q, N = 3, 2, 60
    mix = _mixture(rng, K; uz=q)
    w = mix.weights
    w.ridge = 0.3
    w.h0_mean .= [0.5, -0.5]
    uz = randn(rng, q, N)
    state = [fill(0, N - 5); 1; 2; 3; 1; 2]
    d = SSD._MixtureData(mix, [randn(rng, 4, 3) for _ in 1:N]; uz, state)
    γ = rand(rng, K, N) .^ 3
    γ ./= sum(γ; dims=1)
    SSD._mixture_weights_mstep!(w, d, γ)
    function loss(θ)
        h0, W = θ[1:2], reshape(θ[3:end], 2, 2)
        fit = sum(1:(N - 5)) do n
            odds = [0; h0 .+ W * uz[:, n]]
            sum(γ[:, n] .* (odds .- log(sum(exp, odds))))
        end
        return -fit + 0.15 * (sum(abs2, h0 .- w.h0_mean) + sum(abs2, W))
    end
    best = Optim.optimize(loss, zeros(6), Optim.LBFGS(), Optim.Options(; g_tol=1e-8))
    # the update stops where another step would gain less than about 1e-9
    @test [w.h0; vec(w.W)] ≈ Optim.minimizer(best) atol = 1e-4
    @test loss([w.h0; vec(w.W)]) ≈ Optim.minimum(best) atol = 1e-8

    # Weights that are not fitted stay, and so do those that no trial informs.
    before = deepcopy(w)
    w.fit = false
    SSD._mixture_weights_mstep!(w, d, γ[[2, 1, 3], :])
    @test w.h0 == before.h0 && w.W == before.W
    w.fit = true
    known = SSD._MixtureData(mix, [randn(rng, 4, 3) for _ in 1:3]; uz=uz[:, 1:3], state=1:3)
    SSD._mixture_weights_mstep!(w, known, γ[:, 1:3])
    @test w.h0 == before.h0 && w.W == before.W
end

#= The numbering of the states and the coordinates of the latents mean nothing. =#
function test_mixture_does_not_depend_on_its_coordinates()
    rng = StableRNG(12)
    dims = (; ux=1, uy=1, ux0=2, uz=2)
    lens = [fill(12, 20); 7; 1]
    inp = _mixture_test_inputs(rng, lens; dims...)
    for K in (2, 3)
        mix = _mixture(rng, K; dims...)
        mix.weights.h0 .= randn(rng, K - 1)
        mix.weights.h0_mean .= randn(rng, K - 1)
        mix.weights.W .= randn(rng, K - 1, 2)
        z, _, y = rand(rng, mix, lens; inp...)
        order = K == 2 ? [2, 1] : [3, 1, 2]
        other = deepcopy(mix)
        @test reorder_states!(other, order) === other
        a, b = smooth(mix, y; inp...), smooth(other, y; inp...)
        @test a.trial_loglik ≈ b.trial_loglik rtol = 1e-12
        @test b.γ ≈ a.γ[order, :] rtol = 1e-9
        @test b.log_prior ≈ a.log_prior[order, :] rtol = 1e-9
        known = [findfirst(==(k), order) for k in z]
        @test trial_elbos(other, y; inp..., state=known) ≈
            trial_elbos(mix, y; inp..., state=z) rtol = 1e-12
        # and back
        restored = reorder_states!(deepcopy(other), invperm(order))
        @test restored.weights.h0 ≈ mix.weights.h0 atol = 1e-12
        @test restored.weights.W ≈ mix.weights.W atol = 1e-12
        @test restored.LDSs[1].state_model.A == mix.LDSs[1].state_model.A
        # with two states the weights' prior does not depend on their order either
        fit = (; max_iter=10, tol=0.0, progress=false)
        K == 2 && @test elbo(other, y; inp...) ≈ elbo(mix, y; inp...) rtol = 1e-12
        K == 2 &&
            @test fit!(other, y; inp..., fit...) ≈ fit!(deepcopy(mix), y; inp..., fit...) rtol =
                1e-9
        @test_throws ArgumentError reorder_states!(mix, fill(1, K))
        @test_throws ArgumentError reorder_states!(mix, 1:(K + 1))

        turned = deepcopy(mix)
        for lds in turned.LDSs
            sm, om, T = lds.state_model, lds.obs_model, randn(rng, 2, 2) + 2I
            sm.A, sm.Q = T * sm.A / T, Matrix(Symmetric(T * sm.Q * T'))
            sm.b, sm.B, sm.B0 = T * sm.b, T * sm.B, T * sm.B0
            sm.P0 = Matrix(Symmetric(T * sm.P0 * T'))
            om.C = om.C / T
        end
        c = smooth(turned, y; inp...)
        @test c.trial_loglik ≈ a.trial_loglik rtol = 1e-9
        @test c.γ ≈ a.γ rtol = 1e-7
    end

    # The order of the states does not matter to a fit with a part of a regression tied
    # beside free covariances, whose priors are every state's.
    for tied in ([:B], [:A, :b, :B], [:d], [:C, :d, :D, :Q])
        mix = _mixture(StableRNG(13), 2; dims..., priors=true, tied)
        # every state has the same priors: the first state's, wholly
        for name in (:Q_prior, :P0_prior, :x0_prior, :AB_prior)
            prior = getproperty(mix.LDSs[1].state_model, name)
            setproperty!(mix.LDSs[2].state_model, name, deepcopy(prior))
        end
        for name in (:R_prior, :CD_prior)
            prior = getproperty(mix.LDSs[1].obs_model, name)
            setproperty!(mix.LDSs[2].obs_model, name, deepcopy(prior))
        end
        _, _, y = rand(StableRNG(14), mix, lens; inp...)
        other = reorder_states!(deepcopy(mix), [2, 1])
        fit = (; max_iter=10, tol=0.0, progress=false)
        @test fit!(other, y; inp..., fit...) ≈ fit!(mix, y; inp..., fit...) rtol = 1e-9
        @test _mixture_distance(other.LDSs, mix.LDSs[[2, 1]]) < 1e-7
    end
end

# States that hold too few trials to be fitted keep their parameters, and the fit goes on.
function test_mixture_with_empty_states()
    rng = StableRNG(15)
    dims = (; ux=1, uy=1, uz=1)
    lens = [fill(10, 30); 4]
    inp = _mixture_test_inputs(rng, lens; dims...)
    for tied in (nothing, [:observation, :initial], [:B], [:dynamics], [:A, :R])
        mix = _mixture(rng, 3; dims..., tied)
        _, _, y = rand(rng, mix, lens; inp..., state=fill(1, 31))
        # no trial at all in the state 3, and one short one in the state 2
        state = [fill(1, 30); 2]
        start = deepcopy(mix)
        trace = @test_logs (:warn, r"ended with few trials") match_mode = :any fit!(
            mix, y; inp..., state, max_iter=8, tol=0.0, progress=false
        )
        @test all(isfinite, trace) && all(diff(trace) .> -1e-7 * abs(trace[end]))
        fields = tied === nothing ? Symbol[] : _mixture_tied_fields(tied)
        for name in (:A, :Q, :x0, :P0, :C, :R)
            name in fields && continue
            @test _mixture_parameter(mix.LDSs[3], name) ==
                _mixture_parameter(start.LDSs[3], name)
        end
        @test _mixture_parameter(mix.LDSs[1], :A) != _mixture_parameter(start.LDSs[1], :A)

        # a state that dies out during a fit
        mix = deepcopy(start)
        mix.weights.h0[2] = -900
        mix.weights.h0_mean[2] = -900
        trace = fit!(mix, y; inp..., max_iter=8, tol=0.0, progress=false)
        @test all(isfinite, trace) && all(diff(trace) .> -1e-7 * abs(trace[end]))
        @test all(iszero, smooth(mix, y; inp...).γ[3, :])
    end

    # An initial covariance of a state's own, fitted to fewer trials than its dimensions.
    mix = _mixture(rng, 2; D=3)
    _, _, y = rand(rng, mix, fill(10, 20))
    state = [fill(1, 17); fill(2, 3)]
    @test_logs (:warn, r"initial covariance P0") match_mode = :any fit!(
        mix, y; state, max_iter=2, progress=false
    )
end

# States that start alike cannot separate, unless something tells them apart.
function test_mixture_refuses_a_symmetric_start()
    rng = StableRNG(16)
    truth = _mixture(rng, 2; uz=1)
    lens = fill(10, 24)
    uz = randn(rng, 1, 24)
    z, _, y = rand(rng, truth, lens; uz)
    function same()
        lds = deepcopy(truth.LDSs[1])
        return mixture_lds(
            lds.obs_model, [lds.state_model, lds.state_model]; weights=MixtureWeights(2, 1)
        )
    end
    fit = (; uz, max_iter=5, tol=0.0, progress=false)
    @test_throws "EM cannot separate them" fit!(same(), y; fit...)
    # the same proportion in every trial, equal or not
    for shares in ([0.5, 0.5], [0.3, 0.7])
        @test_throws "EM cannot separate them" fit!(
            same(), y; fit..., responsibilities=repeat(shares, 1, 24)
        )
    end
    # equal odds for every trial do not separate the states either
    shifted = same()
    shifted.weights.h0 .= 1
    @test_throws "EM cannot separate them" fit!(shifted, y; fit...)
    # nor do inputs that change the odds of every trial alike
    halves = [n <= 12 ? 0.8 : 0.2 for n in 1:24]
    equal = fill(0.5, 2, 24)
    tilted = same()
    tilted.weights.W .= 1
    for uz in (zeros(1, 24), ones(1, 24))
        @test_throws "EM cannot separate them" fit!(tilted, y; fit..., uz)
    end
    # the weights are first fitted to the responsibilities, which leaves the inputs no effect
    @test_throws "EM cannot separate them" fit!(tilted, y; fit..., responsibilities=equal)
    # or priors that no update uses
    unused = same()
    unused.LDSs[2].state_model.Q_prior = IWPrior(; Ψ=Matrix(1.0I, 2, 2), ν=20.0)
    foreach(lds -> lds.fit_bool[4] = false, unused.LDSs)
    @test_throws "EM cannot separate them" fit!(unused, y; fit...)
    # or priors that are alike, in objects of the states' own
    function with_priors(ν...)
        mix = same()
        for (lds, n) in zip(mix.LDSs, ν)
            lds.state_model.Q_prior = IWPrior(; Ψ=Matrix(1.0I, 2, 2), ν=n)
            lds.obs_model.CD_prior = MNPrior(zeros(4, 3), Matrix(1.0I, 3, 3))
        end
        return mix
    end
    @test_throws "EM cannot separate them" fit!(with_priors(20.0, 20.0), y; fit...)

    # what separates them
    known = [n <= 3 ? z[n] : 0 for n in 1:24]
    held = deepcopy(tilted)
    held.weights.fit = false
    one_prior, one_fitted = same(), same()
    one_prior.LDSs[2].state_model.Q_prior = IWPrior(; Ψ=Matrix(1.0I, 2, 2), ν=20.0)
    one_fitted.LDSs[2].fit_bool[4] = false
    slight = 0.5 .+ 1e-6 .* randn(rng, 1, 24)
    for mix in (one_prior, one_fitted, with_priors(20.0, 30.0))
        start = deepcopy(mix)
        fit!(mix, y; fit...)
        fit!(start, y; fit..., responsibilities=equal)
        @test _mixture_distance(mix.LDSs[1:1], mix.LDSs[2:2]) > 1e-3
        @test _mixture_distance(start.LDSs[1:1], start.LDSs[2:2]) > 1e-3
    end
    fit!(held, y; fit..., responsibilities=equal)
    @test _mixture_distance(held.LDSs[1:1], held.LDSs[2:2]) > 1e-3
    for trace in (
        fit!(same(), y; fit..., responsibilities=[slight; 1 .- slight]),
        fit!(same(), y; fit..., state=known),
        fit!(same(), y; fit..., responsibilities=[halves'; 1 .- halves']),
        fit!(same(), y; fit..., responsibilities=[ones(1, 24); zeros(1, 24)]),
        fit!(deepcopy(tilted), y; fit...),
    )
        @test all(diff(trace) .> 0)
    end
end

# The inputs to the states' probabilities in both shapes, and what is refused.
function test_mixture_inputs()
    rng = StableRNG(17)
    mix = _mixture(rng, 2; uz=2)
    mix.weights.W .= [1.0 -0.5]
    lens = [8, 5, 8, 3]
    uz = randn(rng, 2, 4)
    _, _, y = rand(rng, mix, lens; uz)
    bins = [repeat(uz[:, n], 1, len) for (n, len) in enumerate(lens)]
    @test trial_elbos(mix, y; uz) == trial_elbos(mix, y; uz=bins)
    fit = (; max_iter=5, tol=0.0, progress=false)
    @test fit!(deepcopy(mix), y; uz, fit...) == fit!(deepcopy(mix), y; uz=bins, fit...)
    bins[3][2, 4] += 1e-3
    @test_throws "input 2 of uz changes within trial 3" trial_elbos(mix, y; uz=bins)
    @test_throws DimensionMismatchError trial_elbos(mix, y)                  # missing
    @test_throws DimensionMismatchError trial_elbos(mix, y; uz=uz[1:1, :])
    @test_throws DimensionMismatchError trial_elbos(mix, y; uz=bins[1:3])
    @test_throws ArgumentError trial_elbos(mix, y; uz=uz .* [1; NaN])
    for wrong in (vec(uz), [uz[:, n] for n in 1:4], "uz")
        @test_throws "uz must be a matrix with a column per trial" trial_elbos(
            mix, y; uz=wrong
        )
    end
    for wrong in ([1, missing, 2, 0], [1, 1.5, 2, 0], [1, 3, 2, 0], ["1", "2", "1", "0"])
        @test_throws "state must be" trial_elbos(mix, y; uz, state=wrong)
    end
    @test_throws DimensionMismatchError trial_elbos(mix, y; uz, state=[1, 2])
    @test trial_elbos(mix, y; uz, state=[1.0, 0.0, 2.0, 0.0]) ==
        trial_elbos(mix, y; uz, state=[1, 0, 2, 0])
    @test_throws "y must be a matrix per trial" trial_elbos(mix, vec.(y); uz)
    plain = _mixture(rng, 2)
    @test_throws DimensionMismatchError trial_elbos(plain, y; uz)       # not in the model

    # the shapes of the observations
    Y = rand(rng, plain, fill(12, 3))[3]
    @test loglikelihood(plain, cat(Y...; dims=3)) ≈ loglikelihood(plain, Y)
    one_ = smooth(plain, Y[1]; by_state=true)
    @test size(one_.γ) == (2, 1) && size(one_.x_state[2][1]) == (2, 12)
    @test one_.trial_loglik ≈ smooth(plain, Y).trial_loglik[1:1]

    # numbers of another type than the model's are converted
    dims = (; ux=1, uy=1, ux0=1, uz=1)
    driven = _mixture(rng, 2; dims...)
    inp = _mixture_test_inputs(rng, lens; dims...)
    y = rand(rng, driven, lens; inp...)[3]
    single(x) = Float32.(x)
    single(x::AbstractVector) = [Float32.(u) for u in x]
    for name in keys(inp)
        other = merge(inp, (; name => single(inp[name])))
        @test trial_elbos(driven, y; other...) ≈ trial_elbos(driven, y; inp...) rtol = 1e-5
    end
    @test_throws "ux must be a matrix per trial" trial_elbos(
        driven, y; merge(inp, (; ux=vec.(inp.ux)))...
    )
    @test_throws "uy must be a matrix per trial" trial_elbos(
        driven, y; merge(inp, (; uy=vec.(inp.uy)))...
    )
end

#= The chunks depend on the trials alone, so the number of threads changes no bit, and
another grouping of the trials changes only the rounding. =#
function test_mixture_does_not_depend_on_the_chunks()
    rng = StableRNG(21)
    dims = (; ux=1, uy=1, ux0=1, uz=1)
    lens = [fill(20, 150); fill(13, 5); 1; 2]
    inp = _mixture_test_inputs(rng, lens; dims...)
    for tied in (nothing, [:observation])
        mix = _mixture(rng, 3; dims..., tied)
        _, _, y = rand(rng, mix, lens; inp...)
        d = SSD._MixtureData(mix, y; inp...)
        function numbers(e)
            return [
                [e.γ, e.state_loglik, e.loglik]
                [getfield(e.stats, name) for name in fieldnames(typeof(e.stats))]
            ]
        end
        a = numbers(SSD._mixture_estep(mix, d))
        for nbuf in (1, 4)
            @test a == numbers(SSD._mixture_estep(mix, d; nbuf))
        end
        for chunk in (1, 7, 1000)
            b = numbers(SSD._mixture_estep(mix, d; chunk))
            @test all(isapprox.(a, b; rtol=1e-9))
        end
    end
end

# Responsibilities that tell something of each trial's state: right for most of the trials.
function _mixture_hint(rng, z, K; right=0.75)
    γ = fill((1 - right) / (K - 1), K, length(z))
    for (n, k) in enumerate(z)
        guess = rand(rng) < right ? k : rand(rng, setdiff(1:K, k))
        γ[:, n] .= 0.1 / (K - 1)
        γ[guess, n] = 0.9
    end
    return γ
end

function _mixture_accuracy(mix, y, z; kw...)
    return mean(vec(mapslices(argmax, smooth(mix, y; kw...).γ; dims=1)) .== z)
end

# Planted states are found in held-out trials, and so is the input's effect on them.
function test_mixture_recovers_the_states()
    for K in (2, 3)
        rng = StableRNG(30 + K)
        tied = [:observation, :initial]
        truth = _mixture(rng, K; D=4, p=10, uz=1, tied)
        truth.weights.W .= K == 2 ? [1.0;;] : [1.2; -1.2;;]
        lens, uz, uz_test = fill(40, 200), randn(rng, 1, 200), randn(rng, 1, 200)
        z, _, y = rand(rng, truth, lens; uz)
        z_test, _, held = rand(rng, truth, lens; uz=uz_test)
        # one start for every state, and responsibilities that are right for most trials
        lds = deepcopy(truth.LDSs[1])
        lds.state_model.A .= 0.5 .* I(4)
        lds.state_model.b .= 0
        mix = mixture_lds(
            lds.obs_model,
            [lds.state_model for _ in 1:K];
            tied_params=tied,
            weights=MixtureWeights(K, 1),
        )
        responsibilities = _mixture_hint(rng, z, K)
        fit!(mix, y; uz, responsibilities, max_iter=200, tol=1e-3, progress=false)
        @test loglikelihood(mix, y; uz) > loglikelihood(truth, y; uz)
        @test _mixture_accuracy(mix, held, z_test; uz=uz_test) >= 0.95
        @test loglikelihood(mix, held; uz=uz_test) >
            loglikelihood(truth, held; uz=uz_test) - 200
        # the standard errors of the weights, given the states: of all log-odds together
        prior = exp.(SSD._mixture_log_prior(mix.weights, SSD._MixtureData(mix, y; uz)))
        information = 0.01 * I(2(K - 1)) .+ sum(1:200) do n
            q, u = prior[2:end, n], [1.0, uz[1, n]]
            kron(Diagonal(q) .- q * q', u * u')
        end
        errors = sqrt.(diag(inv(information)))[2:2:end]
        for j in 1:(K - 1)
            @test abs(mix.weights.W[j, 1] - truth.weights.W[j, 1]) < 3errors[j]
            @test sign(mix.weights.W[j, 1]) == sign(truth.weights.W[j, 1])
        end
    end
end

# A difference in one part of the model is enough to find the states.
function test_mixture_recovers_a_difference_in_one_part()
    parts = [:observation, :initial, :dynamics]
    for free in parts
        rng = StableRNG(41)
        truth = _mixture(rng, 2; D=3, p=8, tied=setdiff(parts, [free]))
        if free === :initial        # one bin has to tell the states apart
            truth.LDSs[1].state_model.x0 .= [3.0, 0.0, 0.0]
            truth.LDSs[2].state_model.x0 .= [0.0, 3.0, -3.0]
        end
        lens = fill(30, 120)
        z, _, y = rand(rng, truth, lens)
        z_test, _, held = rand(rng, truth, lens)
        mix = mixture_lds(
            truth.LDSs[1].obs_model,
            [deepcopy(truth.LDSs[1].state_model) for _ in 1:2];
            tied_params=setdiff(parts, [free]),
        )
        responsibilities = _mixture_hint(rng, z, 2)
        fit!(mix, y; responsibilities, max_iter=100, tol=1e-3, progress=false)
        @test _mixture_accuracy(mix, held, z_test) >= 0.95
    end
end

#= One LDS's trials: two states fit the training trials better, whatever they are, but do
not predict new ones better than one LDS. =#
function test_mixture_of_one_lds_predicts_no_better()
    rng = StableRNG(43)
    truth = _mixture(rng, 2; D=3, p=8).LDSs[1]
    lens = fill(30, 100)
    _, y = rand(rng, truth, lens)
    _, held = rand(rng, truth, lens)
    lds = deepcopy(truth)
    mix = mixture_lds(
        deepcopy(truth.obs_model),
        [deepcopy(truth.state_model) for _ in 1:2];
        tied_params=[:observation, :initial],
    )
    fit = (; max_iter=100, tol=1e-3, progress=false)
    fit!(lds, y; fit...)
    fit!(mix, y; responsibilities=_mixture_hint(rng, rand(rng, 1:2, 100), 2), fit...)
    @test loglikelihood(mix, y) > loglikelihood(lds, y)
    @test loglikelihood(mix, held) < loglikelihood(lds, held) + 0.5 * 100
end

function test_mixture_fit_options()
    rng = StableRNG(50)
    mix = _mixture(rng, 2; uz=1, tied=[:observation])
    lens = [fill(12, 30); 5; 1]
    uz, uz_test = randn(rng, 1, 32), randn(rng, 1, 32)
    _, _, y = rand(rng, mix, lens; uz)
    z, _, held = rand(rng, mix, lens; uz=uz_test)
    _mixture_perturb!(rng, mix, 0.3)
    start = deepcopy(mix)
    state_test = [n <= 5 ? z[n] : 0 for n in 1:32]

    # Held-out scoring and early stopping: the returned model is the best scored one.
    seen = Int[]
    trace = fit!(
        mix,
        y;
        uz,
        max_iter=60,
        progress=false,
        y_test=held,
        uz_test,
        state_test,
        early_stopping=true,
        patience=2,
        callback=(model, iter) -> (push!(seen, iter); false),
    )
    @test trace isa FitTrace
    @test seen == 1:length(trace.train)
    at = findfirst(==(trace.returned_iter), trace.test_iters)
    @test trace.test[at] == maximum(trace.test)
    @test elbo(mix, held; uz=uz_test, state=state_test) ≈ trace.test[at]
    @test elbo(mix, y; uz) ≈ trace.train[trace.returned_iter]

    # The callback stops the fit at the model it saw.
    mix = deepcopy(start)
    trace = fit!(mix, y; uz, progress=false, tol=0.0, callback=(_, iter) -> iter == 4)
    @test length(trace) == 4 && elbo(mix, y; uz) ≈ trace[end]
    # `tol` stops it too
    @test length(fit!(mix, y; uz, progress=false, tol=5.0)) < 30
    @test_throws ArgumentError fit!(mix, y; uz, max_iter=0)

    # The responsibilities move the first M-step alone, and known states win over them.
    γ = [fill(0.3, 1, 32); fill(0.7, 1, 32)]
    γ[1, 1:10] .= 0.9
    γ[2, 1:10] .= 0.1
    state = [fill(2, 10); fill(0, 22)]
    fit = (; uz, state, max_iter=2, tol=0.0, progress=false)
    won = copy(γ)
    won[:, 1:10] .= [0, 1]
    a, b, c = deepcopy(start), deepcopy(start), deepcopy(start)
    ta = fit!(a, y; fit..., responsibilities=γ)
    tb = fit!(b, y; fit..., responsibilities=won)
    tc = fit!(c, y; fit...)
    @test ta == tb && ta[1] == tc[1] && ta[2] != tc[2]
    for bad in (γ[:, 1:5], γ', γ .* 0.5, γ .- 0.5, "even")
        @test_throws Union{ArgumentError,DimensionMismatchError} fit!(
            deepcopy(start), y; fit..., responsibilities=bad
        )
    end
    for bad in (fill(3, 32), fill(-1, 32), [1, 2])
        @test_throws Union{ArgumentError,DimensionMismatchError} smooth(
            start, y; uz, state=bad
        )
    end
end

# Samples have the model's distribution, and known states and shapes are respected.
function test_mixture_samples()
    rng = StableRNG(51)
    mix = _mixture(rng, 3; uz=1, ux=1)
    mix.weights.h0 .= [0.5, -0.5]
    mix.weights.W .= [1.0; -1.0;;]
    N = 4000
    inp = (; uz=fill(0.4, 1, N), ux=fill(ones(1, 3), N))
    z, x, y = rand(rng, mix, fill(3, N); inp...)
    odds = [0.0, 0.9, -0.9]
    want = exp.(odds) ./ sum(exp, odds)
    got = [mean(==(k), z) for k in 1:3]
    @test all(abs.(got .- want) .< 4 .* sqrt.(want .* (1 .- want) ./ N))
    for k in 1:3        # each state's trials have its mean and covariance
        mine, sm, om = findall(==(k), z), mix.LDSs[k].state_model, mix.LDSs[k].obs_model
        last_ = reduce(hcat, [x[n][:, 2] for n in mine])
        centre = sm.A * sm.x0 .+ sm.b .+ vec(sm.B)
        spread = sm.A * sm.P0 * sm.A' .+ sm.Q
        @test maximum(abs, mean(last_; dims=2) .- centre) <
            5 * sqrt(maximum(diag(spread)) / length(mine))
        @test cov(last_') ≈ spread rtol = 0.25
        noise = reduce(hcat, [y[n] .- om.C * x[n] .- om.d for n in mine])
        @test cov(noise') ≈ om.R rtol = 0.2
    end
    state = rand(rng, 1:3, 10)
    few = (; uz=zeros(1, 10), ux=fill(ones(1, 4), 10))
    @test rand(rng, mix, fill(4, 10); few..., state)[1] == state
    plain = _mixture(rng, 2)
    z1, x1, y1 = rand(StableRNG(1), plain, 7)
    @test z1 in 1:2 && size(x1) == (2, 7) && size(y1) == (4, 7)
    @test rand(StableRNG(1), plain, [7]) == ([z1], [x1], [y1])
    @test length(rand(plain, [3, 4])[3]) == 2 && size(rand(plain, 3)[2]) == (2, 3)
end

function test_mixture_construction()
    rng = StableRNG(52)
    mix = _mixture(rng, 2; ux=1, uy=1, uz=1, priors=true)
    sms = [deepcopy(lds.state_model) for lds in mix.LDSs]
    oms = [deepcopy(lds.obs_model) for lds in mix.LDSs]
    text = sprint(show, mixture_lds(oms, sms; tied_params=[:initial, :R]))
    @test contains(text, "States: 2") && contains(text, "Tied: x0, P0, R")
    @test contains(sprint(show, mix), "Tied: nothing")

    # The tied parameters and priors are the first state's, in arrays of each state's own.
    tied = mixture_lds(deepcopy(oms), deepcopy(sms); tied_params=[:B, :R, :x0])
    one_, two = tied.LDSs
    @test two.state_model.B == one_.state_model.B == sms[1].B
    @test two.state_model.B !== one_.state_model.B
    @test two.state_model.A == sms[2].A
    @test two.state_model.AB_prior.M₀ == sms[1].AB_prior.M₀
    @test two.state_model.Q_prior.Ψ == sms[2].Q_prior.Ψ
    @test two.obs_model.R == oms[1].R && two.obs_model.C == oms[2].C
    @test two.state_model.x0 == sms[1].x0 && two.state_model.P0 == sms[2].P0
    @test tied.tied == [:x0, :B, :R]
    # The model holds the weights it is given, as it does the states and the emissions.
    given = MixtureWeights(2)
    @test mixture_lds(deepcopy(oms), deepcopy(sms); weights=given).weights === given
    # An object given twice is copied.
    twice = mixture_lds(oms[1], [sms[1], sms[1]])
    @test twice.LDSs[1].state_model !== twice.LDSs[2].state_model
    @test twice.LDSs[1].obs_model !== twice.LDSs[2].obs_model
    @test twice.LDSs[1].obs_model === oms[1]
    # Weights of another element type than the model's are converted.
    function state32(a)
        return GaussianStateModel(;
            A=Matrix(a * I, 2, 2),
            Q=Matrix(1.0f0I, 2, 2),
            b=zeros(Float32, 2),
            x0=zeros(Float32, 2),
            P0=Matrix(1.0f0I, 2, 2),
        )
    end
    emission32 = GaussianObservationModel(;
        C=randn(rng, Float32, 3, 2), R=Matrix(1.0f0I, 3, 3), d=zeros(Float32, 3)
    )
    weights = MixtureWeights(2, 1; h0_mean=[0.5], ridge=0.25)
    mix32 = mixture_lds(emission32, [state32(0.4f0), state32(0.8f0)]; weights)
    @test mix32.weights isa MixtureWeights{Float32}
    @test mix32.weights.h0 == [0.5f0] && mix32.weights.ridge == 0.25f0
    y32 = rand(rng, mix32, fill(6, 8); uz=zeros(Float32, 1, 8))[3]
    @test eltype(fit!(mix32, y32; uz=zeros(1, 8), max_iter=2, progress=false)) == Float32
    # `fit_bool` of all states or of each
    fixed = mixture_lds(oms, sms; fit_bool=[false, true, true, true, true, true])
    @test all(lds -> lds.fit_bool == [false, true, true, true, true, true], fixed.LDSs)
    each = [fill(true, 6), [true, true, false, true, true, true]]
    @test mixture_lds(oms, sms; fit_bool=each).LDSs[2].fit_bool == each[2]
    lens = fill(10, 20)
    inp = _mixture_test_inputs(rng, lens; ux=1, uy=1)
    _, _, y = rand(rng, mixture_lds(oms, sms), lens; inp...)
    held = mixture_lds(deepcopy(oms), deepcopy(sms); fit_bool=each)
    fit!(held, y; inp..., max_iter=3, progress=false)
    @test held.LDSs[2].state_model.A == sms[2].A
    @test held.LDSs[1].state_model.A != sms[1].A

    w = MixtureWeights(3, 2; h0_mean=[1, 2], ridge=0.5)
    @test w.h0 == w.h0_mean == [1.0, 2.0] && w.h0 !== w.h0_mean
    @test size(w.W) == (2, 2) && w.fit
    @test eltype(MixtureWeights(2; T=Float32).h0) == Float32
end

#= An array that is given for two states is copied, so that the states' updates do not write
over each other: the fit is that of states with equal arrays of their own. =#
function test_mixture_copies_shared_arrays()
    rng = StableRNG(54)
    dims = (; ux=2, uy=1, ux0=2)
    lens = fill(12, 40)
    inp = _mixture_test_inputs(rng, lens; dims...)
    base = _mixture(rng, 2; dims...)
    y = rand(rng, base, lens; inp...)[3]
    for name in (:A, :b, :B, :Q, :x0, :B0, :P0, :C, :d, :D, :R)
        function model(value)
            sms = deepcopy([lds.state_model for lds in base.LDSs])
            oms = deepcopy([lds.obs_model for lds in base.LDSs])
            of = name in _MIXTURE_TEST_PARAMS.state ? sms : oms
            setproperty!(of[2], name, value(getproperty(of[1], name)))
            return mixture_lds(oms, sms)
        end
        shared, apart = model(identity), model(copy)
        one_, two = (_mixture_parameter(lds, name) for lds in shared.LDSs)
        @test one_ == two && one_ !== two
        fit = (; inp..., max_iter=20, tol=0.0, progress=false)
        trace = fit!(shared, y; fit...)
        @test trace == fit!(apart, y; fit...)
        @test _mixture_distance(shared.LDSs, apart.LDSs) == 0
        @test all(diff(trace) .> -1e-7 * abs(trace[end]))
    end

    # One array for parameters of different kinds, of one state or of two. With as many
    # observations as latents every covariance can be one matrix.
    base = _mixture(rng, 2; p=2)
    y = rand(rng, base, lens)[3]
    S, v = [0.3 0.1; 0.1 0.4], [0.2, -0.1]
    uses = (
        (S, ((:Q, 1), (:R, 2))),
        (S, ((:R, 1), (:Q, 2))),
        (S, ((:Q, 1), (:R, 1))),
        (S, ((:Q, 1), (:P0, 1), (:R, 1), (:Q, 2), (:P0, 2), (:R, 2))),
        (v, ((:b, 1), (:d, 2))),
        (v, ((:b, 1), (:x0, 1), (:d, 1))),
        (S, ((:A, 1), (:C, 2))),
    )
    for (array, places) in uses, tied in (nothing, [:observation, :initial])
        function model(value)
            sms = deepcopy([lds.state_model for lds in base.LDSs])
            oms = deepcopy([lds.obs_model for lds in base.LDSs])
            for (name, k) in places
                of = name in _MIXTURE_TEST_PARAMS.state ? sms : oms
                setproperty!(of[k], name, value(array))
            end
            return mixture_lds(oms, sms; tied_params=tied)
        end
        given = copy(array)                              # the fit writes into it
        shared, apart = model(_ -> given), model(copy)
        fit = (; max_iter=8, tol=0.0, progress=false)
        @test fit!(shared, y; fit...) == fit!(apart, y; fit...)
        @test _mixture_distance(shared.LDSs, apart.LDSs) == 0
    end
    # A tied constrained emission is one object, which may hold a state's array too.
    function constrained(Q, R)
        states = [
            GaussianStateModel(; A, Q, b=zeros(2), x0=zeros(2), P0=Matrix(1.0I, 2, 2)) for
            A in ([0.8 0.1; 0.0 0.6], [0.2 -0.5; 0.4 0.1])
        ]
        om = ConstrainedGaussianObservationModel(;
            basis=Matrix(1.0I, 2, 2), H=[1.0 0.2; 0.1 1.0], R, d=zeros(2)
        )
        return mixture_lds(om, states; tied_params=[:observation, :initial])
    end
    fit = (; max_iter=8, tol=0.0, progress=false)
    given = copy(S)
    @test fit!(constrained(given, given), y; fit...) ==
        fit!(constrained(copy(S), copy(S)), y; fit...)

    # the example in the docstring of `mixture_lds`, whose states share every array
    A, Q, b = [0.8 0.1; 0.0 0.7], Matrix(0.2I, 2, 2), zeros(2)
    x0, P0 = zeros(2), Matrix(1.0I, 2, 2)
    emission = GaussianObservationModel(;
        C=randn(rng, 3, 2), R=Matrix(0.3I, 3, 3), d=zeros(3)
    )
    states = [GaussianStateModel(; A, Q, b, x0, P0) for _ in 1:2]
    mix = mixture_lds(emission, states; tied_params=[:observation, :initial])
    @test mix.LDSs[1].state_model.A == mix.LDSs[2].state_model.A
    @test mix.LDSs[1].state_model.A !== mix.LDSs[2].state_model.A

    # A gauge record that two states hold is copied too: with emissions of their own the
    # states change their latents' coordinates apart.
    sms = deepcopy([lds.state_model for lds in base.LDSs])
    sms[1].gauge = SSD.AffineGauge{Float64}(; map=Matrix(1.0I, 2, 2), offset=zeros(2))
    sms[2].gauge = sms[1].gauge
    own = SSD._own_objects(sms, SSD._MIXTURE_STATE_FIELDS)
    @test own[1] === sms[1] && own[1].gauge !== own[2].gauge
end

# Every model and option that a mixture does not support is refused, and says so.
function test_mixture_refusals()
    rng = StableRNG(53)
    mix = _mixture(rng, 2; ux=1, uz=1)
    sms = [lds.state_model for lds in mix.LDSs]
    om = mix.LDSs[1].obs_model
    build(om, sms; kw...) = mixture_lds(deepcopy(om), deepcopy(sms); kw...)

    poisson = PoissonObservationModel(; C=randn(rng, 4, 2), d=zeros(4))
    @test_throws "not supported" build(poisson, sms)
    composite = CompositeObservationModel((; a=om, b=deepcopy(om)))
    @test_throws "not supported" build(composite, sms)
    spline = SplineGaussianObservationModel(
        randn(rng, 4, 2),
        Matrix(0.1I, 4, 4),
        zeros(4);
        bounds=(fill(-8.0, 4), fill(8.0, 4)),
        n_bins=6,
    )
    @test_throws "not supported" build(spline, sms)
    lqr = LQRStateModel([0.9;;], [0.1;;], [[0.2;;]], Matrix(0.05I, 2, 2))
    @test_throws "GaussianStateModels" build(om, [lqr, lqr])
    @test_throws "at least two states" build(om, sms[1:1])
    @test_throws "at least two states" MixtureWeights(1)
    @test_throws DimensionMismatchError build([om], sms)
    @test_throws "must be positive" MixtureWeights(2; ridge=0)
    @test_throws DimensionMismatchError MixtureWeights(3; h0_mean=[1.0])
    @test_throws DimensionMismatchError build(om, sms; weights=MixtureWeights(3))
    @test_throws "tied_params" build(om, sms; tied_params=[:loading])
    ridge = [deepcopy(sm) for sm in sms]
    foreach(sm -> sm.AB_prior = MNPrior(zeros(2, 4), fill(0.1, 4, 4) + I), ridge)
    @test_throws "cannot be split" build(om, ridge; tied_params=[:B, :Q])
    @test build(om, ridge; tied_params=[:B]) isa MixtureLDS
    @test build(om, ridge; tied_params=:dynamics) isa MixtureLDS
    other = deepcopy(sms)
    function plain_state(D, m=0)
        return GaussianStateModel(;
            A=Matrix(0.5I, D, D),
            Q=Matrix(1.0I, D, D),
            b=zeros(D),
            B=zeros(D, m),
            x0=zeros(D),
            P0=Matrix(1.0I, D, D),
        )
    end
    function plain_emission(p, D)
        return GaussianObservationModel(;
            C=randn(rng, p, D), R=Matrix(1.0I, p, p), d=zeros(p)
        )
    end
    other[2] = plain_state(3, 1)
    @test_throws DimensionMismatchError build([om, plain_emission(4, 3)], other)

    grouped = deepcopy(sms)
    grouped[1].depends_on = (Q=[:a, :b],)
    @test_throws "depends_on is not available" build(om, grouped)
    _, _, y = rand(rng, mix, fill(8, 12); ux=fill(ones(1, 8), 12), uz=zeros(1, 12))
    inp = (; ux=fill(ones(1, 8), 12), uz=zeros(1, 12))
    @test_throws "depends_on is not available" elbo(mix, y; inp..., depends_on=(;))
    differ = [fill(true, 6), [true, true, false, true, true, true]]
    @test_throws "fit_bool" build(om, sms; tied_params=:dynamics, fit_bool=differ)
    @test_throws DimensionMismatchError build(om, sms; fit_bool=differ[[1, 1, 2]])

    # `shrink` needs a tied observation and dynamics that are free and fitted
    shrink = (; within=0.0, inputs=0.0)
    fit = (; inp..., shrink, progress=false, max_iter=2)
    @test_throws "shrink pulls" fit!(deepcopy(mix), y; fit...)
    for kw in (
        (; tied_params=[:observation, :B]),
        (; tied_params=[:observation, :Q]),
        (; tied_params=:observation, fit_bool=[true, true, true, false, true, true]),
    )
        model = build(om, sms; weights=MixtureWeights(2, 1), kw...)
        @test_throws "shrink pulls" fit!(model, y; fit...)
    end
    model = build(om, sms; weights=MixtureWeights(2, 1), tied_params=:observation)
    @test_throws "0 ≤ within ≤ inputs" fit!(
        model, y; fit..., shrink=(; within=2.0, inputs=1.0)
    )

    # Tied regressions that would need too large a system
    large = [plain_state(60, 350) for _ in 1:2]
    wide = plain_emission(200, 60)
    @test_throws "tie Q too, or free the regression" build(
        wide, large; tied_params=[:A, :b, :B]
    )
    @test_throws "a part of [A b B]" build(wide, large; tied_params=[:B, :Q])
    @test_throws "[C d D] without R" build(wide, large; tied_params=[:C, :d, :D])
    @test mixture_lds(wide, large; tied_params=[:B]) isa MixtureLDS

    # A model that was changed behind mixture_lds's back
    apart = build(om, sms; tied_params=:R)
    apart.LDSs[2].obs_model.R .*= 2
    @test_throws "differs from state 1's" SSD.validate_mixture_lds(apart)
    full = _mixture(rng, 2; ux=1, uy=1, ux0=1)
    for (part, names) in ((:state_model, (:A, :B, :B0)), (:obs_model, (:C, :D))),
        name in names

        shared = deepcopy(full)
        one_, two = (getproperty(lds, part) for lds in shared.LDSs)
        setproperty!(two, name, getproperty(one_, name))
        @test_throws "an array of its own" SSD.validate_mixture_lds(shared)
    end
    within = _mixture(rng, 2; p=2)
    within.LDSs[2].obs_model.R = within.LDSs[2].state_model.Q
    @test_throws "an array of its own" SSD.validate_mixture_lds(within)
    @test_throws "return_cov" smooth(mix, y; inp..., return_cov=true)
    @test_throws DimensionMismatchError smooth(mix, [randn(rng, 3, 8)]; inp...)
end
