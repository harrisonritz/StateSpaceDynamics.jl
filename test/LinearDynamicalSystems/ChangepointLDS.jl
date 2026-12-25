# The changepoint LDS as a model: its likelihood, EM, recovery and options.

function _cplds(
    rng,
    K;
    D=2,
    p=6,
    ux=0,
    uy=0,
    ux0=0,
    uz=0,
    jump=:none,
    priors=false,
    rate=0.05,
    diffusion=false,
)
    rotation(θ, r) = r .* [cos(θ) -sin(θ); sin(θ) cos(θ)]
    function dynamics(k)
        A = zeros(D, D)
        for b in 1:2:D
            r = rotation(0.15 + 0.35k, 0.97 - 0.12k)
            A[b:min(b + 1, D), b:min(b + 1, D)] .= view(
                r, 1:min(2, D - b + 1), 1:min(2, D - b + 1)
            )
        end
        q = D + 1 + ux
        return GaussianStateModel(;
            A=A,
            Q=Matrix(0.05k * I(D)) .+ 0.01,
            b=randn(rng, D) .* (k == 1 ? 0.0 : 0.4),
            x0=ux0 == 0 ? randn(rng, D) : zeros(D),
            P0=Matrix(0.3I(D)),
            B=0.5 .* randn(rng, D, ux),
            B0=randn(rng, D, ux0),
            AB_prior=priors ? MNPrior(; M₀=zeros(D, q), Λ=Matrix(1e-2I(q))) : nothing,
            Q_prior=priors ? IWPrior(; Ψ=Matrix(0.01I(D)), ν=D + 2.0) : nothing,
        )
    end
    om = GaussianObservationModel(;
        C=randn(rng, p, D),
        R=Matrix(0.1I(p)),
        d=randn(rng, p),
        D=0.3 .* randn(rng, p, uy),
        R_prior=priors ? IWPrior(; Ψ=Matrix(0.1I(p)), ν=p + 2.0) : nothing,
    )
    hazard = if diffusion
        ChangepointDiffusion(K - 1, uz; mean=0.12, cv=0.6, dt=0.01)
    else
        ChangepointHazard(K - 1, uz; rate=rate)
    end
    cp = changepoint_lds(om, [dynamics(k) for k in 1:K]; hazard=hazard, jump=jump)
    if jump !== :none
        cp.jump.g .= randn(rng, D, K - 1)
    end
    return cp
end

function _cplds_inputs(rng, lens; ux=0, uy=0, ux0=0, uz=0)
    each(m) = m == 0 ? nothing : [randn(rng, m, n) for n in lens]
    # the hazard's covariates are constant within a trial
    z = uz == 0 ? nothing : [repeat(randn(rng, uz), 1, n) for n in lens]
    return (;
        ux0=ux0 == 0 ? nothing : randn(rng, ux0, length(lens)),
        ux=each(ux),
        uy=each(uy),
        uz=z,
    )
end

function _cplds_perturb!(rng, cp, scale=0.1)
    for lds in cp.LDSs
        lds.state_model.A .+= scale .* randn(rng, size(lds.state_model.A))
        lds.state_model.b .+= scale .* randn(rng, size(lds.state_model.b))
    end
    cp.LDSs[1].obs_model.C .+= scale .* randn(rng, size(cp.LDSs[1].obs_model.C))
    return cp
end

function test_changepoint_lds_without_a_change_is_the_lds()
    rng = StableRNG(11)
    cp = _cplds(rng, 3; ux=2, uy=1, ux0=2)
    lens = [12, 20, 12, 7]
    inp = _cplds_inputs(rng, lens; ux=2, uy=1, ux0=2)
    cp.hazard.h0 .= -800
    _, _, y = rand(rng, cp, lens; inp...)
    lds = cp.LDSs[1]
    kw = (; inp.ux0, inp.ux, inp.uy)
    @test trial_elbos(cp, y; kw...) ≈ trial_elbos(lds, y; kw...) rtol = 1e-9
    post = smooth(cp, y; return_cov=true, kw...)
    x, p = smooth(lds, y; kw...)
    @test all(isapprox.(post.x, x; rtol=1e-8))
    @test all(isapprox.(post.p, p; rtol=1e-7))
    @test all(≈(1), post.no_change)
end

function test_changepoint_em_never_falls()
    for K in (2, 3), jump in (:none, :kick, :reset), diffusion in (false, true)
        priors = diffusion == (jump === :kick)
        rng = StableRNG(100K + 10priors + length(string(jump)))
        size = (; ux=2, uy=1, ux0=priors ? 0 : 2, uz=2)
        cp = _cplds(rng, K; size..., jump, priors, diffusion)
        cp.hazard.W .= 0.8 .* randn(rng, K - 1, 2)
        lens = [fill(25, 30); 18; 31; 18]
        inp = _cplds_inputs(rng, lens; size...)
        # with a jump, also limit when the trials can change
        jump === :none || (inp = (; inp..., onset=3, until=[fill(16, 30); 3; 40; 9]))
        _, _, y = rand(rng, cp, lens; inp...)
        _cplds_perturb!(rng, cp)
        trace = fit!(cp, y; inp..., max_iter=40, tol=0.0, progress=false)
        @test all(diff(trace) .> -1e-7 * abs(trace[end]))
        @test trace[end] > trace[1] + 1
        # the trace's last entry is the returned model's objective
        @test elbo(cp, y; inp...) ≈ trace[end] rtol = 1e-10
        @test loglikelihood(cp, y; inp...) ≈ sum(smooth(cp, y; inp...).trial_loglik)
    end
end

#= Fisher's identity: at any parameters the gradient of the exact log-likelihood is
the expected complete-data gradient, which the E-step's statistics give in closed
form. This compares the statistics with the likelihood itself. A trace that never falls
would not reveal every error in them. =#
function test_changepoint_statistics_give_the_likelihoods_gradient()
    for (jump, diffusion) in ((:none, false), (:kick, true), (:reset, false))
        rng = StableRNG(5)
        cp = _cplds(rng, 3; ux=1, uy=1, ux0=2, uz=1, jump, diffusion)
        lens = [fill(20, 15); 9; 14]
        onset = [fill(1, 10); fill(4, 7)]
        until = [fill(12, 5); fill(19, 5); fill(8, 6); 30]
        inp = (; _cplds_inputs(rng, lens; ux=1, uy=1, ux0=2, uz=1)..., onset, until)
        _, _, y = rand(rng, cp, lens; inp...)
        _cplds_perturb!(rng, cp)
        d = SSD._ChangepointData(cp, y; inp...)
        w, w0 = Vector{Matrix{Float64}}(undef, length(y)), zeros(length(y))
        st = SSD._changepoint_estep(cp, d, (n, post, i) -> (w[n] = post.w[:, :, i];
        w0[n] = post.w0[i]))
        function slopes(array; h=1e-5)
            return map(eachindex(array)) do i
                old = array[i]
                array[i] = old + h
                up = loglikelihood(cp, y; inp...)
                array[i] = old - h
                down = loglikelihood(cp, y; inp...)
                array[i] = old
                (up - down) / 2h
            end
        end
        agree(array, want) = isapprox(slopes(array), vec(want); rtol=1e-5, atol=1e-5)
        for k in 1:3
            sm = cp.LDSs[k].state_model
            G = sm.Q \ (st.dyn_xy[k]' - [sm.A sm.b sm.B] * st.dyn_xx[k])
            @test agree(sm.A, G[:, 1:2])
            @test agree(sm.b, G[:, 3])
            @test agree(sm.B, G[:, 4:4])
        end
        om = cp.LDSs[1].obs_model
        G = om.R \ (st.obs_xy' - [om.C om.d om.D] * st.obs_xx)
        @test agree(om.C, G[:, 1:2])
        @test agree(om.d, G[:, 3])
        @test agree(om.D, G[:, 4:4])
        hz = cp.hazard
        if diffusion
            θ = Matrix(vcat(log.(hz.a)', hz.v0', hz.W'))
            groups = SSD._diffusion_groups(d.uz, d.branch, d.onset, w, w0; d.until)
            _, grad = SSD._diffusion_objective(hz, θ, groups)
            grad .+=
                hz.ridge .*
                vcat((log.(hz.a) .- hz.loga_mean)', (hz.v0 .- hz.v0_mean)', hz.W')
            @test agree(hz.a, grad[1, :] ./ hz.a)
            @test agree(hz.v0, grad[2, :])
            @test agree(hz.W, grad[3, :])
        else
            θ = Matrix(vcat(hz.h0', hz.W'))
            _, grad, _ = SSD._hazard_objective(
                hz, θ, d.uz, d.branch, d.onset, w, w0; d.until, curvature=true
            )
            grad .+= hz.ridge .* vcat((hz.h0 .- hz.h0_mean)', hz.W')
            @test agree(hz.h0, grad[1, :])
            @test agree(hz.W, grad[2, :])
        end
        jump === :none && continue
        jp = cp.jump
        G = reduce(
            hcat,
            map(1:2) do j
                e =
                    st.jump_c[:, j] - (jump === :kick) .* st.jump_p[:, j] -
                    st.jump_n[j] .* jp.g[:, j]
                jp.V[j] \ e
            end,
        )
        @test agree(jp.g, G)
    end
end

#= Partial pooling of the regimes' dynamics (`shrink`). =#
function test_changepoint_shrinkage()
    rng = StableRNG(21)
    truth = _cplds(rng, 2; ux=3, uz=1)
    lens = [fill(25, 40); 18; 31]
    inp = _cplds_inputs(rng, lens; ux=3, uz=1)
    # the third input is on in the first three bins only, and trials change from bin 8:
    # regime 2 never sees it
    foreach(u -> (u[3, 4:end] .= 0), inp.ux)
    inp = (; inp..., onset=8)
    _, _, y = rand(rng, truth, lens; inp...)
    start = _cplds_perturb!(rng, deepcopy(truth))
    fitted(model; kw...) = begin
        cp = deepcopy(model)
        trace = fit!(cp, y; inp..., tol=0.0, progress=false, kw...)
        cp, trace
    end
    function same(a, b; kw...)
        return all(
            isapprox(
                getproperty(a.LDSs[k].state_model, f),
                getproperty(b.LDSs[k].state_model, f);
                kw...,
            ) for k in 1:2, f in (:A, :b, :B, :Q)
        )
    end

    # Strengths of zero are no pooling.
    plain, trace = fitted(start; max_iter=6)
    zero_, trace0 = fitted(start; max_iter=6, shrink=(; within=0.0, inputs=0.0))
    @test trace0 ≈ trace rtol = 1e-10
    @test same(zero_, plain; rtol=1e-6)

    # The added statistics are those of extra transitions: the regression written out.
    within, inputs = 0.5, 20.0
    d = SSD._ChangepointData(start, y; inp...)
    st = SSD._changepoint_estep(start, d, Returns(nothing))
    raw = deepcopy(st)
    SSD._shrink_dynamics!(st, start.LDSs, (; within, inputs))
    X, r = 1:2, 3:6
    S(name) = sum(getfield(raw, name))
    G = S(:dyn_xx)[r, r]
    # the weights that fit all transitions best, each with its regime's own `A`
    function common(cp)
        return sum(
            raw.dyn_xy[k][r, :]' .- cp.LDSs[k].state_model.A * raw.dyn_xx[k][X, r] for
            k in 1:2
        ) / G
    end
    W = common(start)
    root = cholesky(Symmetric(G)).U          # rows that stand for the pooled design
    rows = sqrt(inputs - within) .* [zeros(4, 2) root]
    extra = rows[:, r] * W'
    for k in 1:2
        sums(name) = getfield(raw, name)[k] .+ within .* S(name)
        @test (1 + within) * st.dyn_n[k] ≈ sums(:dyn_n)
        @test (1 + within) .* st.dyn_xx[k] ≈ sums(:dyn_xx) .+ rows' * rows
        @test (1 + within) .* st.dyn_xy[k] ≈ sums(:dyn_xy) .+ rows' * extra
        @test (1 + within) .* st.dyn_yy[k] ≈ sums(:dyn_yy) .+ extra' * extra
    end

    # The M-step solves for the common weights and the regimes' `A` together: the `A` that
    # the pull to `W` gives have `W` as their common weights.
    settled = deepcopy(start)
    st = deepcopy(raw)
    sufs = [SSD._initialize_td_sufficient_statistics(Float64, l, lens) for l in start.LDSs]
    sws = SSD.SmoothWorkspace(Float64, 2, start.LDSs[1].obs_dim, 2; ux_dim=3, uy_dim=0)
    SSD._settle_dynamics!(st, settled.LDSs, (; within, inputs), sufs, sws)
    pull = ((1 + within) .* st.dyn_xy[1] .- raw.dyn_xy[1] .- within .* S(:dyn_xy))[r, :]
    W = (G \ pull)' ./ (inputs - within)
    SSD._changepoint_regimes_mstep!(settled, st, sufs, sws)
    @test common(settled) ≈ W rtol = 1e-5
    @test !isapprox(common(start), W; rtol=1e-2)
    # It says so when it stops before they agree.
    function settle(; kw...)
        st = deepcopy(raw)
        pull = SSD._pool_transitions!(st, 2, (; within, inputs))
        return SSD._settle_inputs!(st, deepcopy(start.LDSs), pull, sufs, sws; kw...)
    end
    @test_logs (:warn, r"did not converge") settle(; sweeps=1)
    @test_logs settle()

    # An input that a regime never sees gets the pooled weight; without pooling, nothing
    # determines it. A strong pull makes all the regimes' input weights equal, but not
    # their A.
    @test raw.dyn_xx[2][6, 6] == 0 && raw.dyn_xx[1][6, 6] > 0
    pooled, _ = fitted(start; max_iter=30, shrink=(; within=0.0, inputs=1e6))
    B1, B2 = (lds.state_model.B for lds in pooled.LDSs)
    @test B1 ≈ B2 rtol = 1e-3
    @test norm(pooled.LDSs[1].state_model.A - pooled.LDSs[2].state_model.A) > 0.1
    loose, _ = fitted(start; max_iter=30, shrink=(; within=0.0, inputs=0.5))
    @test loose.LDSs[1].state_model.B[:, 3] ≈ loose.LDSs[2].state_model.B[:, 3] atol = 0.1

    # Regimes that are pulled together completely are one LDS, at every iteration.
    alike = deepcopy(start)
    for f in (:A, :b, :B, :Q)
        copyto!(
            getproperty(alike.LDSs[2].state_model, f),
            getproperty(alike.LDSs[1].state_model, f),
        )
    end
    # That must not depend on how much stronger the pull on the inputs' weights is: common
    # weights that followed the last iteration's `A` would hold the fit back.
    lds = deepcopy(alike.LDSs[1])
    fit!(lds, y; ux=inp.ux, max_iter=8, tol=0.0, progress=false)
    for strong in ((; within=1e9, inputs=1e9), (; within=1e6, inputs=1e8))
        one_, _ = fitted(alike; max_iter=8, shrink=strong)
        @test same(one_, (; LDSs=[lds, lds]); rtol=1e-4)
        @test one_.LDSs[1].obs_model.C ≈ lds.obs_model.C rtol = 1e-4
        @test loglikelihood(one_, y; inp...) ≈ loglikelihood(lds, y; ux=inp.ux) rtol = 1e-7
    end

    # The fit does not depend on the latents' coordinates.
    T = [1.5 0.4; -0.3 0.7]
    moved = deepcopy(start)
    for lds in moved.LDSs
        sm = lds.state_model
        sm.A .= T * sm.A / T
        sm.Q .= SSD._symmetrized(T * sm.Q * T')
        sm.b .= T * sm.b
        sm.B .= T * sm.B
        sm.x0 .= T * sm.x0
        sm.P0 .= SSD._symmetrized(T * sm.P0 * T')
    end
    moved.LDSs[1].obs_model.C .= moved.LDSs[1].obs_model.C / T
    shrink = (; within, inputs)
    a, b = fitted(start; max_iter=8, shrink), fitted(moved; max_iter=8, shrink)
    @test a[2] ≈ b[2] rtol = 1e-8
    @test a[1].LDSs[2].state_model.B ≈ T \ b[1].LDSs[2].state_model.B rtol = 1e-6

    # It runs with a jump, and strengths out of range are refused.
    for jump in (:kick, :reset)
        cp = _cplds(StableRNG(4), 3; ux=3, uz=1, jump, diffusion=jump === :kick)
        @test all(isfinite, fit!(cp, y; inp..., shrink, max_iter=5, progress=false))
    end
    for bad in ((-0.1, 1.0), (2.0, 1.0), (0.5, Inf), (NaN, 1.0))
        @test_throws ArgumentError fitted(start; shrink=(; within=bad[1], inputs=bad[2]))
    end
end

function test_changepoint_recovers_the_change()
    rng = StableRNG(3)
    cp = _cplds(rng, 3; uz=1, p=10, rate=0.03)
    cp.LDSs[2].state_model.b .= [0.8, 0.0]
    cp.LDSs[3].state_model.b .= [-0.8, 0.3]
    cp.hazard.W .= [1.0; -1.0;;]
    lens = fill(60, 200)
    inp = _cplds_inputs(rng, lens; uz=1)
    z, x, y = rand(rng, cp, lens; inp...)
    truth = deepcopy(cp)
    _cplds_perturb!(rng, cp, 0.05)
    cp.hazard.W .= 0
    fit!(cp, y; inp..., max_iter=200, tol=1e-4, progress=false)
    # The likelihood is at least the truth's, and the regimes are found.
    @test loglikelihood(cp, y; inp...) > loglikelihood(truth, y; inp...)
    post = smooth(cp, y; inp...)
    found = [argmax(view(g, :, t)) for g in post.γ for t in axes(g, 2)]
    @test mean(found .== reduce(vcat, z)) > 0.9
    @test cp.hazard.W[1, 1] > 0.5
    @test cp.hazard.W[2, 1] < -0.5
    for k in 1:3
        got = eigvals(cp.LDSs[k].state_model.A)
        want = eigvals(truth.LDSs[k].state_model.A)
        @test maximum(abs, sort(abs.(got)) .- sort(abs.(want))) < 0.08
    end
end

#= The drift-diffusion model behind the change is recovered from the data alone: the
bound, the drift and the input's effect on it. =#
function test_changepoint_recovers_a_diffusion()
    rng = StableRNG(4)
    cp = _cplds(rng, 2; uz=1, p=10, diffusion=true)
    cp.LDSs[2].state_model.b .= [0.9, -0.4]
    hz = cp.hazard
    hz.a .= 1.2
    hz.v0 .= 3.0
    hz.W .= 1.0
    lens = fill(80, 400)
    inp = (; _cplds_inputs(rng, lens; uz=1)..., onset=11)
    z, _, y = rand(rng, cp, lens; inp...)
    @test all(z_ -> all(==(1), z_[1:11]), z)        # none before the onset
    @test 0 < mean(z_ -> z_[end] == 1, z) < 0.3     # and some trials never change
    truth = deepcopy(cp)
    _cplds_perturb!(rng, cp, 0.05)
    cp.hazard = ChangepointDiffusion(1, 1; mean=0.35, dt=0.01)
    fit!(cp, y; inp..., max_iter=100, tol=1e-3, progress=false)
    @test loglikelihood(cp, y; inp...) > loglikelihood(truth, y; inp...)
    @test cp.hazard.a[1] ≈ 1.2 rtol = 0.15
    @test cp.hazard.v0[1] ≈ 3.0 rtol = 0.15
    @test cp.hazard.W[1] ≈ 1.0 atol = 0.3
    # On data from a diffusion, it predicts better than a constant hazard.
    logistic = deepcopy(cp)
    logistic.hazard = ChangepointHazard(1, 1; rate=0.03)
    fit!(logistic, y; inp..., max_iter=100, tol=1e-3, progress=false)
    _, _, held = rand(rng, truth, lens; inp...)
    @test loglikelihood(cp, held; inp...) > loglikelihood(logistic, held; inp...) + 10
end

function test_changepoint_options()
    rng = StableRNG(8)
    cp = _cplds(rng, 3; uz=1)
    lens = [15, 22, 15, 9]
    inp = _cplds_inputs(rng, lens; uz=1)
    z, _, y = rand(rng, cp, lens; inp..., branch=[2, 3, 0, 2])
    @test all(k -> k in (1, 2), z[1]) && all(k -> k in (1, 3), z[2])

    # A known branch gives the other no probability.
    post = smooth(cp, y; inp..., branch=[2, 3, 0, 2])
    @test all(iszero, post.change[1][:, 2]) && all(iszero, post.γ[2][2, :])
    @test any(>(0), post.change[3][:, 1]) && any(>(0), post.change[3][:, 2])
    @test all(n -> sum(post.change[n]) + post.no_change[n] ≈ 1, 1:4)
    @test_throws ArgumentError smooth(cp, y; inp..., branch=[1, 3, 0, 2])
    @test_throws DimensionMismatchError smooth(cp, y; inp..., branch=[2, 3])
    @test_throws ArgumentError smooth(cp, y)                  # uz is missing

    # No change before the onset, whichever the prior.
    onset = [4, 1, 15, 9]
    race = _cplds(rng, 3; uz=1, diffusion=true)
    for model in (cp, race)
        late = smooth(model, y; inp..., onset)
        @test all(n -> all(iszero, late.change[n][1:(onset[n] - 1), :]), 1:4)
        @test all(n -> sum(late.change[n]) + late.no_change[n] ≈ 1, 1:4)
        @test late.no_change[4] == 1                    # nine bins, from the ninth on
        @test sum(late.change[1][onset[1], :]) > 0
        @test_throws ArgumentError smooth(model, y; inp..., onset=0)
        @test_throws DimensionMismatchError smooth(model, y; inp..., onset=[1, 2])
    end
    @test contains(sprint(show, race), "first passage of a diffusion")

    # No change after the last bin from which a trial can change: one for all trials, or
    # one for each. The likelihood of every change stays, and only its prior is another.
    for model in (cp, race)
        free = smooth(model, y; inp...)
        for limits in ((; until=6), (; onset, until=[6, 8, 15, 9]), (; onset, until=onset))
            early = smooth(model, y; inp..., limits...)
            for n in 1:4
                from, to = SSD._onset_of(get(limits, :onset, nothing), n), limits.until
                to = min(to isa Int ? to : to[n], lens[n] - 1)
                closed = setdiff(1:(lens[n] - 1), from:to)
                @test all(iszero, early.change[n][closed, :])
                @test all(>(0), early.change[n][from:to, :])
                @test sum(early.change[n]) + early.no_change[n] ≈ 1
                function prior(; kw...)
                    return SSD._changepoint_logpriors(
                        model.hazard, inp.uz[n], lens[n], 0, 1; kw...
                    )
                end
                any_, any0 = prior()
                these, these0 = SSD._changepoint_logpriors(
                    model.hazard, inp.uz[n], lens[n], 0, from; until=to
                )
                # each change's evidence from the posterior without limits
                terms = free.change[n] ./ exp.(any_) .* exp.(these)
                evidence = sum(terms) + free.no_change[n] / exp(any0) * exp(these0)
                @test early.trial_loglik[n] ≈ free.trial_loglik[n] + log(evidence)
            end
        end
        @test trial_elbos(model, y; inp..., until=100) == trial_elbos(model, y; inp...)
        @test_throws ArgumentError smooth(model, y; inp..., until=0)
        @test_throws ArgumentError smooth(model, y; inp..., onset, until=8)
        @test_throws DimensionMismatchError smooth(model, y; inp..., until=[6, 8])
        many = fill(20, 400)
        z = first(rand(rng, model, many; uz=fill(ones(1, 20), 400), onset=3, until=5))
        starts = [findfirst(>(1), z_) for z_ in z if z_[end] > 1]
        @test minimum(starts) >= 4 && maximum(starts) == 6    # the bins it changes into
    end

    # A diffusion's drift is constant within a trial, from the onset on.
    step_ = [hcat(zeros(1, 3), ones(1, n - 3)) for n in lens]
    @test_throws ArgumentError trial_elbos(race, y; uz=step_)
    @test all(isfinite, trial_elbos(race, y; uz=step_, onset=4))
    @test all(isfinite, trial_elbos(race, y; uz=step_, until=3))
    @test_throws ArgumentError trial_elbos(race, y; uz=step_, until=4)
    @test all(isfinite, trial_elbos(cp, y; uz=step_))
    @test_throws ArgumentError ChangepointDiffusion(1; mean=-1.0)
    @test_throws ArgumentError ChangepointDiffusion(1; mean=1.0, cv=0.0)

    # The three shapes of the observations.
    plain = _cplds(rng, 2)
    _, _, Y = rand(rng, plain, fill(12, 3))
    stacked = cat(Y...; dims=3)
    @test loglikelihood(plain, stacked) ≈ loglikelihood(plain, Y)
    one_ = smooth(plain, Y[1]; return_cov=true)
    @test one_.x ≈ smooth(plain, Y).x[1]
    @test size(one_.p) == (2, 2, 12)

    # Trials of one bin have no transition, and are refused as for every model.
    @test_throws ArgumentError smooth(plain, [Y[1], Y[2][:, 1:1]])

    # Held-out scoring and early stopping.
    _, _, held = rand(rng, cp, lens; inp...)
    trace = fit!(
        cp,
        y;
        inp...,
        max_iter=30,
        progress=false,
        until=12,
        y_test=held,
        uz_test=inp.uz,
        onset_test=2,
        until_test=[9, 12, 5, 7],
        early_stopping=true,
        patience=2,
    )
    @test trace isa FitTrace
    @test elbo(cp, held; inp..., onset=2, until=[9, 12, 5, 7]) ≈
        trace.test[findfirst(==(trace.returned_iter), trace.test_iters)]

    # Models that cannot be fitted are refused.
    sms = [lds.state_model for lds in cp.LDSs]
    @test_throws ArgumentError changepoint_lds(cp.LDSs[1].obs_model, sms[1:1])
    @test_throws ArgumentError changepoint_lds(cp.LDSs[1].obs_model, sms; jump=:teleport)
    other = deepcopy(cp)
    other.LDSs[2] = deepcopy(other.LDSs[2])
    @test_throws ArgumentError fit!(other, y; inp..., progress=false)
end

#= The chunks depend on the trials alone, so the number of threads changes nothing, and
another grouping of the trials changes only the rounding. =#
function test_changepoint_does_not_depend_on_the_chunks()
    rng = StableRNG(21)
    cp = _cplds(rng, 3; ux=1, jump=:kick)
    lens = [fill(20, 70); fill(13, 5)]
    inp = _cplds_inputs(rng, lens; ux=1)
    _, _, y = rand(rng, cp, lens; inp...)
    d = SSD._ChangepointData(cp, y; inp...)
    keep = Returns(nothing)
    a = SSD._changepoint_estep(cp, d, keep)
    b = SSD._changepoint_estep(cp, d, keep; chunk=1)
    for name in (:dyn_xx, :dyn_xy, :dyn_yy, :jump_cc, :jump_cp)
        @test all(isapprox.(getfield(a, name), getfield(b, name); rtol=1e-9, atol=1e-9))
    end
    @test a.obs_xx ≈ b.obs_xx && a.obs_xy ≈ b.obs_xy && a.init_xx ≈ b.init_xx
    @test sort(reduce(vcat, SSD._changepoint_chunks(lens))) == 1:75
end
