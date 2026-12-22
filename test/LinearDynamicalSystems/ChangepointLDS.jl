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
        inp = (; _cplds_inputs(rng, lens; ux=1, uy=1, ux0=2, uz=1)..., onset)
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
            groups = SSD._diffusion_groups(d.uz, d.branch, d.onset, w, w0)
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
                hz, θ, d.uz, d.branch, d.onset, w, w0; curvature=true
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

    # A diffusion's drift is constant within a trial, from the onset on.
    step_ = [hcat(zeros(1, 3), ones(1, n - 3)) for n in lens]
    @test_throws ArgumentError trial_elbos(race, y; uz=step_)
    @test all(isfinite, trial_elbos(race, y; uz=step_, onset=4))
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
        y_test=held,
        uz_test=inp.uz,
        early_stopping=true,
        patience=2,
    )
    @test trace isa FitTrace
    @test elbo(cp, held; inp...) ≈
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
