# The exact changepoint E-step against a Kalman filter and smoother run once for
# every change (time and branch).

function _cp_model(rng, K; D=3, p=5, Tn=11, jump=false, tilt=false)
    function stable(scale)
        M = randn(rng, D, D)
        return scale .* M ./ maximum(abs, eigvals(M))
    end
    function spd(scale)
        M = randn(rng, D, D)
        return scale .* (M * M' ./ D + I)
    end
    A = [stable(0.95 - 0.15k) for k in 1:K]
    Q = [spd(0.2k) for k in 1:K]
    C = randn(rng, p, D)
    Rh = randn(rng, p, p)
    R = Matrix(Symmetric(Rh * Rh' ./ p + 0.5I))
    P1 = spd(1.0)
    entry = if jump
        # a kick, then a reset, then a general map
        G = [[Matrix(1.0I, D, D), zeros(D, D), stable(0.5)][mod1(j, 3)] for j in 1:(K - 1)]
        (; G, V=[spd(0.7) for _ in 1:(K - 1)], g=randn(rng, D, K - 1))
    else
        nothing
    end
    tilts = tilt ? [spd(0.1k) for k in 1:K] : nothing
    return (; A, Q, C, R, P1, entry, tilt=tilts, D, p, Tn, K)
end

# One trial's inputs: offsets per regime, first-bin mean, hazard logits.
function _cp_trial(rng, m; Tn=m.Tn)
    offsets = [0.3 .* randn(rng, m.D, Tn) for _ in 1:(m.K)]
    x1 = randn(rng, m.D)
    η = randn(rng, Tn - 1, m.K - 1) .- 1.5
    τ, j = rand(rng, 2:(Tn + 1)), rand(rng, 2:(m.K))
    L(S) = cholesky(Symmetric(S)).L
    x = x1 + L(m.P1) * randn(rng, m.D)
    y = zeros(m.p, Tn)
    for t in 1:Tn
        if t > 1
            if m.entry !== nothing && t == τ
                e = m.entry
                x = e.G[j - 1] * x + e.g[:, j - 1] + L(e.V[j - 1]) * randn(rng, m.D)
            else
                k = t < τ ? 1 : j
                x = m.A[k] * x + offsets[k][:, t] + L(m.Q[k]) * randn(rng, m.D)
            end
        end
        y[:, t] = m.C * x + L(m.R) * randn(rng, m.p)
    end
    return (; offsets, x1, η, y, Tn)
end

# One change: regime `j` from the transition into `τ` on (`τ = Tn + 1`: never).
function _cp_smooth_given(m, trial, τ, j)
    (; D) = m
    (; Tn, y) = trial
    function transition(t)
        if m.entry !== nothing && t == τ
            e = m.entry
            return e.G[j - 1], e.g[:, j - 1], e.V[j - 1], nothing
        end
        k = t < τ ? 1 : j
        return m.A[k],
        trial.offsets[k][:, t], m.Q[k],
        m.tilt === nothing ? nothing : m.tilt[k]
    end
    mp, Pp = zeros(D, Tn), zeros(D, D, Tn)
    mf, Pf = zeros(D, Tn), zeros(D, D, Tn)      # after the tilt of the next transition
    ll = 0.0
    for t in 1:Tn
        if t == 1
            mp[:, 1], Pp[:, :, 1] = trial.x1, m.P1
        else
            A, o, Q, _ = transition(t)
            mp[:, t] = A * mf[:, t - 1] + o
            Pp[:, :, t] = A * Pf[:, :, t - 1] * A' + Q
        end
        S = Symmetric(m.C * Pp[:, :, t] * m.C' + m.R)
        r = y[:, t] - m.C * mp[:, t]
        ll += -(m.p * log(2π) + logdet(S) + dot(r, S \ r)) / 2
        G = Pp[:, :, t] * m.C' / S
        mean, cov = mp[:, t] + G * r, Pp[:, :, t] - G * m.C * Pp[:, :, t]
        Δ = t < Tn ? transition(t + 1)[4] : nothing
        if Δ !== nothing
            # ∫ N(x; mean, cov) exp(−x'Δx/2) dx, as an observation of 0 through Δ
            S = Symmetric(inv(Δ) + cov)
            ll += -(logdet(S) + dot(mean, S \ mean)) / 2 - logdet(Symmetric(Δ)) / 2
            G = cov / S
            mean, cov = mean - G * mean, cov - G * cov
        end
        mf[:, t], Pf[:, :, t] = mean, cov
    end
    ms, Ps, lag = copy(mf), copy(Pf), zeros(D, D, Tn)   # lag[:, :, t] = Cov(x_t, x_{t-1})
    for t in Tn:-1:2
        A = transition(t)[1]
        G = Pf[:, :, t - 1] * A' / Symmetric(Pp[:, :, t])
        ms[:, t - 1] = mf[:, t - 1] + G * (ms[:, t] - mp[:, t])
        Ps[:, :, t - 1] = Pf[:, :, t - 1] + G * (Ps[:, :, t] - Pp[:, :, t]) * G'
        lag[:, :, t] = Ps[:, :, t] * G'
    end
    return ll, ms, Ps, lag
end

function _cp_brute(m, trial)
    (; D, K) = m
    Tn = trial.Tn
    B = K - 1
    logp, logp0 = SSD.changepoint_logprior(trial.η)
    changes = [(τ, j) for τ in 2:Tn for j in 2:K]
    push!(changes, (Tn + 1, 2))
    fits = [_cp_smooth_given(m, trial, τ, j) for (τ, j) in changes]
    logs = [
        (τ > Tn ? logp0 : logp[τ - 1, j - 1]) + fit[1] for
        ((τ, j), fit) in zip(changes, fits)
    ]
    loglik = logsumexp(logs)
    weights = exp.(logs .- loglik)

    γ, trans = zeros(K, Tn), zeros(K, Tn)
    x, xx = zeros(D, Tn), zeros(D, D, Tn)
    prev, curr = zeros(D, Tn, K), zeros(D, Tn, K)
    S_pp, S_cp, S_cc = zeros(D, D, K), zeros(D, D, K), zeros(D, D, K)
    entry_p, entry_c = zeros(D, B), zeros(D, B)
    entry_pp, entry_cp, entry_cc = zeros(D, D, B), zeros(D, D, B), zeros(D, D, B)
    for ((τ, j), (_, ms, Ps, lag), wt) in zip(changes, fits, weights)
        for t in 1:Tn
            x[:, t] += wt .* ms[:, t]
            cc = wt .* (Ps[:, :, t] + ms[:, t] * ms[:, t]')
            xx[:, :, t] += cc
            k = t < τ ? 1 : j
            γ[k, t] += wt
            t == 1 && continue
            pp = wt .* (Ps[:, :, t - 1] + ms[:, t - 1] * ms[:, t - 1]')
            cp = wt .* (lag[:, :, t] + ms[:, t] * ms[:, t - 1]')
            if m.entry !== nothing && t == τ
                entry_p[:, j - 1] += wt .* ms[:, t - 1]
                entry_c[:, j - 1] += wt .* ms[:, t]
                entry_pp[:, :, j - 1] += pp
                entry_cp[:, :, j - 1] += cp
                entry_cc[:, :, j - 1] += cc
                continue
            end
            trans[k, t] += wt
            prev[:, t, k] += wt .* ms[:, t - 1]
            curr[:, t, k] += wt .* ms[:, t]
            S_pp[:, :, k] += pp
            S_cp[:, :, k] += cp
            S_cc[:, :, k] += cc
        end
    end
    w = reshape(weights[1:(end - 1)], B, Tn - 1)'
    return (;
        loglik,
        w,
        w0=weights[end],
        γ,
        x,
        xx,
        trans,
        prev,
        curr,
        S_pp,
        S_cp,
        S_cc,
        entry_p,
        entry_c,
        entry_pp,
        entry_cp,
        entry_cc,
    )
end

function _cp_chunk(m, trials; Tmax=m.Tn, moments=true)
    RiC = Symmetric(m.R) \ m.C
    entry = m.entry === nothing ? nothing : (m.entry.G, m.entry.V)
    cov = SSD.changepoint_covariances(
        m.A, m.Q, m.C' * RiC, m.P1, Tmax; entry=entry, tilt=m.tilt
    )
    stackn(v) = permutedims(cat(v...; dims=3), (1, 3, 2))        # D × T × N → D × N × T
    offsets = [stackn([tr.offsets[k] for tr in trials]) for k in 1:(m.K)]
    hobs = stackn([RiC' * tr.y for tr in trials])
    const_ = -(m.p * log(2π) + logdet(Symmetric(m.R))) / 2
    cobs = reduce(
        vcat,
        [
            (const_ .- vec(sum(tr.y .* (Symmetric(m.R) \ tr.y); dims=1)) ./ 2)' for
            tr in trials
        ],
    )
    priors = [SSD.changepoint_logprior(tr.η) for tr in trials]
    return SSD.changepoint_chunk(
        cov,
        offsets,
        hobs,
        Matrix(cobs),
        reduce(hcat, [tr.x1 for tr in trials]),
        cat(first.(priors)...; dims=3),
        last.(priors);
        entry_g=m.entry === nothing ? nothing : m.entry.g,
        moments=moments,
    )
end

function test_changepoint_logprior()
    rng = StableRNG(1)
    η = randn(rng, 9, 2)
    logp, logp0 = SSD.changepoint_logprior(η)
    @test sum(exp, logp) + exp(logp0) ≈ 1
    # the first transition's hazard is the softmax of its logits against "no change"
    @test exp.(logp[1, :]) ≈ exp.(η[1, :]) ./ (1 + sum(exp, η[1, :]))
    # a hazard of zero leaves all the mass on "no change"; one branch ruled out
    # leaves the other's own hazard
    _, never = SSD.changepoint_logprior(fill(-Inf, 9, 1))
    @test never == 0
    masked, m0 = SSD.changepoint_logprior(hcat(η[:, 1], fill(-Inf, 9)))
    alone, a0 = SSD.changepoint_logprior(η[:, 1:1])
    @test masked[:, 1] ≈ alone[:, 1]
    @test m0 ≈ a0
    @test all(==(-Inf), masked[:, 2])
end

#= The first passage against the inverse Gaussian of Distributions, and a race
against the same integral on a fine grid. =#
function test_first_passage_logprior()
    F(a, v, t) = t == 0 ? 0.0 : cdf(InverseGaussian(a / v, a^2), t)
    for (a, v) in ((1.0, 0.2), (3.0, 0.1), (6.0, 0.3), (18.0, 0.35), (30.0, 1.1))
        logp, logp0 = SSD.first_passage_logprior([a], [v], 90)
        @test exp.(vec(logp)) ≈ [F(a, v, t) - F(a, v, t - 1) for t in 1:90] atol = 1e-7
        @test exp(logp0) ≈ 1 - F(a, v, 90) atol = 1e-9
    end
    # A drift of zero or less may never reach the bound; the prior stays proper.
    for v in (0.0, -0.1, -0.5)
        logp, logp0 = SSD.first_passage_logprior([2.0], [v], 5000)
        @test sum(exp, logp) + exp(logp0) ≈ 1 atol = 1e-7
        @test exp(logp0) > (v == 0 ? 0.02 : 0.99 * (1 - exp(2 * 2.0 * v)))
    end
    # Long after every plausible time the log probabilities are still finite.
    logp, logp0 = SSD.first_passage_logprior([3.0], [2.0], 2000)
    @test all(isfinite, logp) && isfinite(logp0) && logp0 < -3000

    a, v = [4.0, 6.0, 5.0], [0.2, 0.4, -0.05]
    logp, logp0 = SSD.first_passage_logprior(a, v, 40)
    @test sum(exp, logp) + exp(logp0) ≈ 1 atol = 1e-7
    f(j, t) = exp(SSD._log_first_passage(a[j], v[j], t))
    S(j, t) = exp(first(SSD._log_survival(a[j], v[j], t)))
    grid = (0.5:9999.5) ./ 10000
    for s in (1, 7, 25), j in 1:3
        others = setdiff(1:3, j)
        want = mean(f(j, s - 1 + h) * prod(S(l, s - 1 + h) for l in others) for h in grid)
        @test exp(logp[s, j]) ≈ want rtol = 1e-5
    end
    # A branch that does not race leaves the others' own race.
    pair, p0 = SSD.first_passage_logprior(a, v, 40; branches=2:3)
    alone, q0 = SSD.first_passage_logprior(a[2:3], v[2:3], 40)
    @test pair[:, 2:3] == alone && p0 == q0
    @test all(==(-Inf), pair[:, 1])
end

#= The M-step finds the drift-diffusion model of observed times, with trials that
end before their change. =#
function test_diffusion_mstep()
    rng = StableRNG(12)
    N, dt = 3000, 0.01
    truth = ChangepointDiffusion(2, 1; mean=0.4, dt=dt)
    truth.a .= [1.0, 1.4]
    truth.v0 .= [2.0, 2.5]
    truth.W .= [0.8; -0.6;;]
    lens = rand(rng, 40:90, N)
    uz = [fill(randn(rng), 1, n) for n in lens]
    onset = rand(rng, 1:5, N)
    branch = [n % 3 == 0 ? rand(rng, 2:3) : 0 for n in 1:N]
    w, w0 = Matrix{Float64}[], zeros(N)
    for n in 1:N
        logp, _ = SSD._changepoint_logpriors(truth, uz[n], lens[n], branch[n], onset[n])
        at = findfirst(>(rand(rng)), cumsum(vec(exp.(logp))))
        push!(w, zeros(size(logp)))
        at === nothing ? (w0[n] = 1) : (w[n][at] = 1)
    end
    hz = ChangepointDiffusion(2, 1; mean=0.3, dt=dt, ridge=1e-4)
    # The gradient is the objective's slope, for posteriors that are not certain too.
    soft = [0.7 .* wn .+ 0.3 / length(wn) for wn in w[1:40]]
    for n in 1:40, j in 1:2
        branch[n] > 0 && j != branch[n] - 1 && (soft[n][:, j] .= 0)
        soft[n][1:(onset[n] - 1), j] .= 0
    end
    groups = SSD._diffusion_groups(uz, branch, onset, soft, fill(0.2, 40))
    θ = [0.1 -0.2; 1.5 2.0; 0.3 -0.4]
    _, grad = SSD._diffusion_objective(hz, θ, groups)
    for i in eachindex(θ)
        up, down = copy(θ), copy(θ)
        up[i] += 1e-5
        down[i] -= 1e-5
        slope = first(SSD._diffusion_objective(hz, up, groups))
        slope -= first(SSD._diffusion_objective(hz, down, groups))
        @test grad[i] ≈ slope / 2e-5 rtol = 1e-6
    end

    SSD._changepoint_hazard_mstep!(hz, uz, branch, onset, w, w0)
    @test hz.a ≈ truth.a rtol = 0.06
    @test hz.v0 ≈ truth.v0 rtol = 0.08
    @test hz.W ≈ truth.W atol = 0.15
    groups = SSD._diffusion_groups(uz, branch, onset, w, w0)
    _, grad = SSD._diffusion_objective(hz, Matrix(vcat(log.(hz.a)', hz.v0', hz.W')), groups)
    @test maximum(abs, grad) < 1e-2                     # of 3000 trials' evidence
    # Branches change places with everything that belongs to them.
    other = SSD._reorder_branches!(deepcopy(hz), [2, 1])
    @test other.a == reverse(hz.a) && other.W == hz.W[[2, 1], :]
end

function test_changepoint_chunk_is_exact()
    for K in (2, 3, 4), jump in (false, true), tilt in (false, true)
        rng = StableRNG(100K + 10jump + tilt)
        m = _cp_model(rng, K; jump, tilt)
        trials = [_cp_trial(rng, m) for _ in 1:3]
        # covariances of longer trials serve shorter ones
        got = _cp_chunk(m, trials; Tmax=m.Tn + 4)
        refs = [_cp_brute(m, tr) for tr in trials]
        close(a, b) = isapprox(a, b; atol=1e-8, rtol=1e-8)
        for (n, ref) in enumerate(refs)
            @test got.loglik[n] ≈ ref.loglik rtol = 1e-10
            @test close(got.w0[n], ref.w0)
            @test close(got.w[:, :, n], ref.w)
            @test close(got.γ[:, :, n], ref.γ)
            @test close(got.x[:, n, :], ref.x)
            @test close(got.trans[:, :, n], ref.trans)
            @test all(k -> close(got.prev[k][:, n, :], ref.prev[:, :, k]), 1:K)
            @test all(k -> close(got.curr[k][:, n, :], ref.curr[:, :, k]), 1:K)
        end
        total(name) = sum(getproperty(ref, name) for ref in refs)
        for name in (:S_pp, :S_cp, :S_cc, :entry_pp, :entry_cp, :entry_cc)
            @test close(cat(getfield(got, name)...; dims=3), total(name))
        end
        @test close(got.entry_p, total(:entry_p))
        @test close(got.entry_c, total(:entry_c))
        @test close(got.xx, total(:xx))
        @test close(got.S_11, total(:xx)[:, :, 1])
        @test close(got.S_xx, dropdims(sum(total(:xx); dims=3); dims=3))
        @test _cp_chunk(m, trials; moments=false) ≈ got.loglik
    end
end
