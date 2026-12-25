#=============================================================================
Exact inference for a changepoint linear-Gaussian system.

Every trial starts in regime 1. At some transition it may change, once, to one
of the other regimes (`2, …, K`, the branches), and it stays there. The regimes
differ in their dynamics (`A`, the offset, `Q`); the emission and the initial
state are shared.

Given the change (its time `τ` and its branch `j`) the model is a time-varying
linear-Gaussian system, so the marginal likelihood is a sum of Kalman
likelihoods over `(τ, j)`. That sum costs no more than `K` passes:

  - one forward filter under regime 1, which every change shares until `τ − 1`;
  - one backward information filter under each branch, which every change to that
    branch shares from `τ` on;
  - one Gaussian integral where the two meet, per `(τ, j)`.

The posterior over the latents is a mixture with a component per `(τ, j)`. The
M-step's statistics are regime-weighted moments of that mixture, and they follow
linear recursions, because the components of one regime share their conditional
kernel: `p(x_{t-1} | x_t, y_{1:t-1})` under regime 1, for every change later than
`t`, and `p(x_t | x_{t-1}, y_{t:T})` under a branch, for every change to it
before `t`. One backward sweep (regime 1) and one forward sweep per branch give
them exactly.

The transition of the change itself is the branch's own dynamics (the state is
continuous) or a separate *entry* transition `x_τ ~ N(G x_{τ-1} + g, V)` (the
state may jump). The entry only replaces the factor where the two filters meet,
so it costs one more message per bin and branch.

Covariances, gains and determinants do not depend on the data. The forward ones
depend on the bins since the start and the backward ones on the bins to the end,
so one pass at the longest trial serves every trial of any length
(`ChangepointCovariances`). What is left per trial is means, handled for a chunk
of equal-length trials at a time as matrix products (`changepoint_chunk`).

These functions take and return plain arrays. They do not use the package's model
types, which `lds/changepoint_lds.jl` converts.
=============================================================================#

"""
    changepoint_logprior(η) -> (logp, logp0)

The log prior over the change of a trial of `T = size(η, 1) + 1` bins, from
the hazard's logits `η` (`(T − 1) × (K − 1)`). Row `i` is the transition into
bin `i + 1`: given no change before it, the trial changes to branch `j` there
with probability `exp(η[i, j]) / (1 + Σ_j exp(η[i, j]))`, the competing-risks
(multinomial logistic) hazard. `logp[i, j]` is the log probability that the
change to branch `j` is the transition into bin `i + 1`, and `logp0` that of no
change within the trial; together they sum to one. A logit of `-Inf` rules a
branch out.
"""
function changepoint_logprior(η::AbstractMatrix{T}) where {T<:Real}
    n, B = size(η)
    logp = Matrix{T}(undef, n, B)
    survive = zero(T)
    for i in 1:n
        lse = _log1p_sum_exp(view(η, i, :))
        for j in 1:B
            logp[i, j] = survive + η[i, j] - lse
        end
        survive -= lse
    end
    return logp, survive
end

# log(1 + Σ exp(v)), without overflow.
function _log1p_sum_exp(v::AbstractVector{T}) where {T<:Real}
    m = max(zero(T), maximum(v; init=T(-Inf)))
    s = exp(-m)
    for x in v
        s += exp(x - m)
    end
    return m + log(s)
end

#= The product of one transition `N(x; A x' + o, Q)` and the message about its end
point, `exp(c − x'J̃x/2 + h̃'x)`. This holds the parts that do not depend on the data:

    Λ = (Q⁻¹ + J̃)⁻¹,  E = I − Λ J̃,  F = E A    so that x | x' ~ N(F x' + E o + Λ h̃, Λ)
    Ψ = J̃ − J̃ Λ J̃,    logdet = log|I + Q J̃|    for the message about x'

They are computed without `Q⁻¹`, so a nearly singular `Q` causes no difficulty. =#
struct _ChangepointStep{T<:Real}
    Λ::Matrix{T}
    E::Matrix{T}
    F::Matrix{T}
    Ψ::Matrix{T}
    J::Matrix{T}          # the message about x', A'ΨA (plus the tilt)
    logdet::T
end

function _symmetrized(M::AbstractMatrix)
    return (M .+ transpose(M)) ./ 2
end

# (P⁻¹ + J)⁻¹ and log|I + P J| from the Cholesky factor `L` of `P`.
function _posterior_covariance(L::AbstractMatrix{T}, J::AbstractMatrix{T}) where {T<:Real}
    M = _symmetrized(L' * J * L)
    for i in axes(M, 1)
        M[i, i] += one(T)
    end
    F = cholesky!(Symmetric(M))
    half = F.L \ L'
    return _symmetrized(half' * half), logdet(F)
end

function _changepoint_step(
    A::AbstractMatrix{T}, LQ::AbstractMatrix{T}, J̃::AbstractMatrix{T}, tilt
) where {T<:Real}
    Λ, ld = _posterior_covariance(LQ, J̃)
    E = -(Λ * J̃)
    for i in axes(E, 1)
        E[i, i] += one(T)
    end
    Ψ = _symmetrized(J̃ * E)
    J = _symmetrized(A' * Ψ * A)
    tilt === nothing || (J .+= tilt)
    return _ChangepointStep{T}(Λ, E, E * A, Ψ, J, ld)
end

"""
    ChangepointCovariances

The part of a changepoint system's E-step that does not depend on the data
([`changepoint_covariances`](@ref)), for trials of up to `length(P_filt)` bins.
Forward quantities are indexed by the bin `t`; the branches' steps by the bins
that follow it, `s = T − t`, plus one, so that they serve trials of any length.
"""
struct ChangepointCovariances{T<:Real}
    Jo::Matrix{T}
    A::Vector{Matrix{T}}
    tilt::Union{Nothing,Vector{Matrix{T}}}
    # regime 1, forward (`L_filt`, for the branches' integrals: empty without branches)
    P_filt::Vector{Matrix{T}}
    L_filt::Vector{Matrix{T}}
    logdet_obs::Vector{T}
    P_tilt::Vector{Matrix{T}}        # with a tilt: after it, before the transition
    logdet_tilt::Vector{T}
    gain::Vector{Matrix{T}}          # x_{t-1} | x_t: the gain, and the covariance left
    resid::Vector{Matrix{T}}
    # branches, backward: steps[j][s + 1] is the transition into a bin s before the end
    steps::Vector{Vector{_ChangepointStep{T}}}
    entries::Union{Nothing,Vector{Vector{_ChangepointStep{T}}}}
    entry_G::Union{Nothing,Vector{Matrix{T}}}
end

"""
    changepoint_covariances(A, Q, Jo, P1, Tmax; entry=nothing, tilt=nothing)

The data-independent pass for a changepoint system with dynamics `A[k]`, `Q[k]`
(`k = 1` the starting regime), emission information `Jo` (`C'R⁻¹C` for a Gaussian
emission) and first-bin covariance `P1`, for trials of up to `Tmax` bins.

`entry = (G, V)`, one matrix each per branch, makes the transition of the change
`N(G[j] x + g_j, V[j])` instead of the branch's own dynamics. `tilt`, one
`D × D` positive semidefinite matrix per regime, multiplies regime `k`'s
transitions by `exp(−x_{t-1}' tilt[k] x_{t-1} / 2)`: what an uncertain `A_k`
adds to the expected log-density in a variational E-step.

With one regime there are no branches, and this is the covariance pass of the Kalman
filter of one linear-Gaussian system, whose means `_filter_first_regime` gives.
"""
function changepoint_covariances(
    A::AbstractVector{<:AbstractMatrix{T}},
    Q::AbstractVector{<:AbstractMatrix{T}},
    Jo::AbstractMatrix{T},
    P1::AbstractMatrix{T},
    Tmax::Int;
    entry=nothing,
    tilt=nothing,
) where {T<:Real}
    K = length(A)
    K >= 1 || throw(ArgumentError("the dynamics of at least one regime are needed"))
    length(Q) == K || throw(DimensionMismatch("$K dynamics matrices but $(length(Q)) Q"))
    D = size(P1, 1)
    Jo_ = _symmetrized(Matrix{T}(Jo))
    As = [Matrix{T}(a) for a in A]
    tilts = tilt === nothing ? nothing : [_symmetrized(Matrix{T}(Δ)) for Δ in tilt]
    chol_lower(M) = Matrix(cholesky(Symmetric(Matrix{T}(M))).L)
    LQ = [chol_lower(q) for q in Q]

    P_filt = Vector{Matrix{T}}(undef, Tmax)
    L_filt = Vector{Matrix{T}}(undef, K > 1 ? Tmax : 0)
    L = zeros(T, 0, 0)                               # the factor of the last `P_filt`
    logdet_obs = zeros(T, Tmax)
    P_tilt = Vector{Matrix{T}}(undef, tilts === nothing ? 0 : Tmax)
    logdet_tilt = zeros(T, tilts === nothing ? 0 : Tmax)
    gain = [zeros(T, 0, 0) for _ in 1:Tmax]
    resid = [zeros(T, 0, 0) for _ in 1:Tmax]
    P_pred = _symmetrized(Matrix{T}(P1))
    for t in 1:Tmax
        if t > 1
            Pa = tilts === nothing ? P_filt[t - 1] : P_tilt[t - 1]
            La = tilts === nothing ? L : chol_lower(Pa)
            AP = As[1] * Pa
            AL = As[1] * La
            P_pred = _symmetrized(AL * AL' .+ Q[1])
            G = Matrix((cholesky(Symmetric(P_pred)) \ AP)')
            # Joseph form: a sum of two positive semidefinite terms
            IGA = -(G * As[1])
            for i in 1:D
                IGA[i, i] += one(T)
            end
            left, noise = IGA * La, G * LQ[1]
            gain[t] = G
            resid[t] = _symmetrized(left * left' .+ noise * noise')
        end
        P_filt[t], logdet_obs[t] = _posterior_covariance(chol_lower(P_pred), Jo_)
        L = chol_lower(P_filt[t])
        K > 1 && (L_filt[t] = L)
        if tilts !== nothing
            P_tilt[t], logdet_tilt[t] = _posterior_covariance(L, tilts[1])
        end
    end

    steps = Vector{Vector{_ChangepointStep{T}}}(undef, K - 1)
    entries =
        entry === nothing ? nothing : Vector{Vector{_ChangepointStep{T}}}(undef, K - 1)
    entry_G = entry === nothing ? nothing : [Matrix{T}(G) for G in entry[1]]
    LV = entry === nothing ? nothing : [chol_lower(V) for V in entry[2]]
    for j in 1:(K - 1)
        steps[j] = Vector{_ChangepointStep{T}}(undef, Tmax - 1)
        entries === nothing || (entries[j] = Vector{_ChangepointStep{T}}(undef, Tmax - 1))
        J = zeros(T, D, D)
        for s in 1:(Tmax - 1)
            J̃ = J .+ Jo_
            steps[j][s] = _changepoint_step(
                As[j + 1], LQ[j + 1], J̃, tilts === nothing ? nothing : tilts[j + 1]
            )
            entries === nothing ||
                (entries[j][s] = _changepoint_step(entry_G[j], LV[j], J̃, nothing))
            J = steps[j][s].J
        end
    end
    return ChangepointCovariances{T}(
        Jo_,
        As,
        tilts,
        P_filt,
        L_filt,
        logdet_obs,
        P_tilt,
        logdet_tilt,
        gain,
        resid,
        steps,
        entries,
        entry_G,
    )
end

"""
    ChangepointMoments

The posterior of a chunk of `N` trials of `T` bins ([`changepoint_chunk`](@ref)),
with `D` latents, `K` regimes and `B = K − 1` branches. `1ₖ` is the event that
the transition into bin `t` is an ordinary transition of regime `k`; with a
separate entry transition the change itself is not one, and is in the `entry_*`
fields instead.

- `loglik` (`N`): each trial's exact `log p(y)`.
- `w` (`(T − 1) × B × N`), `w0` (`N`): the posterior of the change.
- `γ` (`K × T × N`): the probability of being in each regime at each bin.
- `x` (`D × N × T`): `E[x_t]`.
- `trans` (`K × T × N`): `E[1ₖ]`; `prev`, `curr` (each `K` arrays `D × N × T`):
  `E[1ₖ x_{t-1}]` and `E[1ₖ x_t]`.
- `S_pp`, `S_cp`, `S_cc` (each `K` matrices): `Σ E[1ₖ x_{t-1} x_{t-1}']`,
  `Σ E[1ₖ x_t x_{t-1}']`, `Σ E[1ₖ x_t x_t']` over transitions and trials.
- `S_xx`: `Σ E[x_t x_t']` over bins and trials; `S_11`: `Σ E[x_1 x_1']`.
- `entry_p`, `entry_c` (`D × B`), `entry_pp`, `entry_cp`, `entry_cc` (each `B`
  matrices): the same moments of the change's own transition, summed over trials.
- `xx` (`D × D × T`): `E[x_t x_t']` summed over the chunk's trials, per bin.
"""
struct ChangepointMoments{T<:Real}
    loglik::Vector{T}
    w::Array{T,3}
    w0::Vector{T}
    γ::Array{T,3}
    x::Array{T,3}
    trans::Array{T,3}
    prev::Vector{Array{T,3}}
    curr::Vector{Array{T,3}}
    S_pp::Vector{Matrix{T}}
    S_cp::Vector{Matrix{T}}
    S_cc::Vector{Matrix{T}}
    S_xx::Matrix{T}
    S_11::Matrix{T}
    entry_p::Matrix{T}
    entry_c::Matrix{T}
    entry_pp::Vector{Matrix{T}}
    entry_cp::Vector{Matrix{T}}
    entry_cc::Vector{Matrix{T}}
    xx::Array{T,3}
end

# out[n] = x[:, n]' * y[:, n]
function _column_dots(x::AbstractMatrix{T}, y::AbstractMatrix{T}) where {T<:Real}
    return [dot(view(x, :, n), view(y, :, n)) for n in axes(x, 2)]
end

#= Pass the message about `x` (`h̃`, `c̃`) back through one transition
`N(x; A x' + o, Q)`, for every trial at once. Returns the message about `x'` (`h`, `c`)
and the offset `f` of `x | x' ~ N(F x' + f, Λ)`. =#
function _changepoint_message(step::_ChangepointStep{T}, A, o, h̃, c̃) where {T<:Real}
    Λh = step.Λ * h̃
    φ = step.E' * h̃
    Ψo = step.Ψ * o
    f = step.E * o .+ Λh
    h = A' * (φ .- Ψo)
    c =
        c̃ .+ (_column_dots(h̃, Λh) .- _column_dots(o, Ψo)) ./ 2 .+ _column_dots(φ, o) .-
        step.logdet / 2
    return h, c, f
end

"""
    changepoint_chunk(cov, offsets, hobs, cobs, x1, logp, logp0; entry_g=nothing,
                      moments=true)

The posterior of `N` trials of the same length `T` given the data-independent
pass `cov`. `offsets[k]` (`D × N × T`): the offset of the transition into each
bin under regime `k` (bin 1 is not read). The emission is
`log p(y_t | x_t) = cobs[n, t] + hobs[:, n, t]'x_t − x_t'Jo x_t / 2`. `x1`
(`D × N`): the first bin's prior means. `logp` (`(T − 1) × B × N`), `logp0`
(`N`): the log prior of the change. `entry_g` (`D × B`): the entry transition's
offsets, when `cov` has one.

Returns a [`ChangepointMoments`](@ref), or only the trials' log-likelihoods with
`moments = false`, which skips the two moment sweeps.
"""
function changepoint_chunk(
    cov::ChangepointCovariances{T},
    offsets::AbstractVector{<:AbstractArray{T,3}},
    hobs::AbstractArray{T,3},
    cobs::AbstractMatrix{T},
    x1::AbstractMatrix{T},
    logp::AbstractArray{T,3},
    logp0::AbstractVector{T};
    entry_g::Union{Nothing,AbstractMatrix{T}}=nothing,
    moments::Bool=true,
) where {T<:Real}
    K = length(cov.A)
    B = K - 1
    D, N, Tn = size(hobs)
    Tn <= length(cov.P_filt) ||
        throw(ArgumentError("a trial of $Tn bins, but the covariances cover fewer"))
    size(logp) == (Tn - 1, B, N) ||
        throw(DimensionMismatch("logp must be $((Tn - 1, B, N)), got $(size(logp))"))
    jump = cov.entries !== nothing
    jump == (entry_g !== nothing) ||
        throw(ArgumentError("entry offsets go with an entry transition, and only with one"))

    filtered = _filter_first_regime(cov, offsets[1], hobs, cobs, x1)
    branches = _filter_branches(cov, offsets, hobs, cobs, filtered, entry_g)
    loglik, w, w0 = _change_posterior(
        logp, logp0, branches.evidence, view(filtered.ll, :, Tn)
    )
    moments || return loglik
    return _changepoint_moments(cov, filtered, branches, loglik, w, w0)
end

#= Regime 1, forward: the Kalman filter that every change shares. `m_filt[:, :, t]` is
the mean of `x_t` given the bins up to `t`, `ll[:, t]` the log-likelihood of those bins,
and `back[:, :, t]` the offset of `E[x_{t-1} | x_t] = gain x_t + back`. =#
function _filter_first_regime(
    cov::ChangepointCovariances{T}, offset::AbstractArray{T,3}, hobs, cobs, x1
) where {T<:Real}
    D, N, Tn = size(hobs)
    m_filt = Array{T}(undef, D, N, Tn)
    back = Array{T}(undef, D, N, Tn)
    ll = Matrix{T}(undef, N, Tn)
    acc = zeros(T, N)
    m = Matrix{T}(x1)
    tilt1 = cov.tilt === nothing ? nothing : cov.tilt[1]
    for t in 1:Tn
        if t > 1
            mt = m_filt[:, :, t - 1]
            if tilt1 !== nothing
                pull = tilt1 * mt
                step = cov.P_tilt[t - 1] * pull
                acc .+=
                    (_column_dots(pull, step) .- _column_dots(mt, pull)) ./ 2 .-
                    cov.logdet_tilt[t - 1] / 2
                mt = mt .- step
            end
            m = cov.A[1] * mt .+ view(offset, :, :, t)
            back[:, :, t] .= mt .- cov.gain[t] * m
        end
        # the emission, expanded about the predicted mean
        h = view(hobs, :, :, t)
        Jm = cov.Jo * m
        r = h .- Jm
        Pr = cov.P_filt[t] * r
        acc .+=
            view(cobs, :, t) .+ _column_dots(m, h .- Jm ./ 2) .+ _column_dots(r, Pr) ./ 2 .-
            cov.logdet_obs[t] / 2
        ll[:, t] .= acc
        m_filt[:, :, t] .= m .+ Pr
    end
    return (; m_filt, back, ll)
end

#= Each branch, backward: the message about `x_{t-1}` from the bins that follow, which
every change to that branch shares, and the Gaussian integral where it meets regime 1.

  - `evidence[t - 1, j, n]`: trial `n`'s log-likelihood given a change to branch `j` at the
    transition into bin `t`.
  - `μ[j][:, :, t]`, `Σ[j][t]`: the posterior of `x_t` given a change to `j` just after it.
  - `f[j]`: the offsets of `x_t | x_{t-1}` in branch `j`; `fe[j]`: those of the entry
    transition (`f` itself without one). =#
function _filter_branches(
    cov::ChangepointCovariances{T}, offsets, hobs, cobs, filtered, entry_g
) where {T<:Real}
    D, N, Tn = size(hobs)
    B = length(cov.steps)
    (; m_filt, ll) = filtered
    jump = entry_g !== nothing
    f = [Array{T}(undef, D, N, Tn) for _ in 1:B]
    fe = jump ? [Array{T}(undef, D, N, Tn) for _ in 1:B] : f
    evidence = Array{T}(undef, Tn - 1, B, N)
    μ = [Array{T}(undef, D, N, Tn) for _ in 1:B]
    Σ = [Vector{Matrix{T}}(undef, Tn - 1) for _ in 1:B]
    for j in 1:B
        h = zeros(T, D, N)
        c = zeros(T, N)
        for t in Tn:-1:2
            s = Tn - t + 1
            h̃ = h .+ view(hobs, :, :, t)
            c̃ = c .+ view(cobs, :, t)
            step = cov.steps[j][s]
            h, c, fj = _changepoint_message(
                step, cov.A[j + 1], view(offsets[j + 1], :, :, t), h̃, c̃
            )
            f[j][:, :, t] .= fj
            J, hx, cx = step.J, h, c
            if jump
                estep = cov.entries[j][s]
                o = repeat(view(entry_g, :, j), 1, N)
                hx, cx, fj = _changepoint_message(estep, cov.entry_G[j], o, h̃, c̃)
                fe[j][:, :, t] .= fj
                J = estep.J
            end
            # where the two filters meet: a Gaussian integral over x_{t-1}
            Σj, ld = _posterior_covariance(cov.L_filt[t - 1], J)
            mf = view(m_filt, :, :, t - 1)
            Jm = J * mf
            r = hx .- Jm
            Σr = Σj * r
            evidence[t - 1, j, :] .=
                view(ll, :, t - 1) .+ cx .+ _column_dots(mf, hx .- Jm ./ 2) .+
                _column_dots(r, Σr) ./ 2 .- ld / 2
            μ[j][:, :, t - 1] .= mf .+ Σr
            Σ[j][t - 1] = Σj
        end
    end
    return (; f, fe, evidence, μ, Σ)
end

#= Each trial's log-likelihood, summed over its changes, and the posterior of the change:
`w` of each change and `w0` of none. `never` is the trials' log-likelihood under regime 1
alone. =#
function _change_posterior(
    logp::AbstractArray{T,3}, logp0::AbstractVector{T}, evidence::AbstractArray{T,3}, never
) where {T<:Real}
    N = length(logp0)
    loglik = Vector{T}(undef, N)
    w = similar(evidence)
    w0 = Vector{T}(undef, N)
    for n in 1:N
        none = logp0[n] + never[n]
        joint = view(logp, :, :, n) .+ view(evidence, :, :, n)
        top = maximum(joint; init=none)      # a trial of one bin has no transition
        total = exp(none - top) + sum(v -> exp(v - top), joint)
        loglik[n] = top + log(total)
        w[:, :, n] .= exp.(joint .- loglik[n])
        w0[n] = exp(none - loglik[n])
    end
    return loglik, w, w0
end

#= The moments of the latents, averaged over the posterior of the change: one backward
sweep for regime 1 and one forward sweep for each branch. =#
function _changepoint_moments(
    cov::ChangepointCovariances{T}, filtered, branches, loglik, w, w0
) where {T<:Real}
    (; m_filt, back) = filtered
    (; f, fe, μ, Σ) = branches
    D, N, Tn = size(m_filt)
    K = length(cov.A)
    B = K - 1
    jump = cov.entries !== nothing
    zero_matrices(n) = [zeros(T, D, D) for _ in 1:n]
    γ = zeros(T, K, Tn, N)
    trans = zeros(T, K, Tn, N)
    x = zeros(T, D, N, Tn)
    prev = [zeros(T, D, N, Tn) for _ in 1:K]
    curr = [zeros(T, D, N, Tn) for _ in 1:K]
    S_pp, S_cp, S_cc = zero_matrices(K), zero_matrices(K), zero_matrices(K)
    entry_p, entry_c = zeros(T, D, B), zeros(T, D, B)
    entry_pp, entry_cp, entry_cc = zero_matrices(B), zero_matrices(B), zero_matrices(B)
    xx = zeros(T, D, D, Tn)

    # The change after bin t to branch j: its weight, mean and second moment of x_t.
    function change(j, t)
        wt = w[t, j, :]
        μt = view(μ[j], :, :, t)
        Mw = μt .* wt'
        return wt, Mw, sum(wt) .* Σ[j][t] .+ Mw * μt'
    end

    #= Regime 1, backward, accumulating the changes later than `t` (and no change).
    `W` and `M` are each trial's weight and first moment of `x_t`, and `V` is the second
    moment summed over trials. =#
    W = copy(w0)
    M = view(m_filt, :, :, Tn) .* W'
    V = sum(W) .* cov.P_filt[Tn] .+ M * view(m_filt, :, :, Tn)'
    for t in Tn:-1:1
        γ[1, t, :] .= W
        x[:, :, t] .+= M
        xx[:, :, t] .+= V
        t == 1 && break
        G = cov.gain[t]
        g = view(back, :, :, t)
        GM = G * M
        Mp = g .* W' .+ GM
        GV = G * V
        gGM = g * GM'
        Vp = sum(W) .* cov.resid[t] .+ (g .* W') * g' .+ gGM .+ gGM' .+ GV * G'
        trans[1, t, :] .= W
        prev[1][:, :, t] .= Mp
        curr[1][:, :, t] .= M
        S_pp[1] .+= Vp
        S_cp[1] .+= M * g' .+ GV'
        S_cc[1] .+= V
        M, V = Mp, Vp
        for j in 1:B
            wt, Mw, Vw = change(j, t - 1)
            W .+= wt
            M .+= Mw
            V .+= Vw
        end
    end
    S_11 = _symmetrized(xx[:, :, 1])

    # The moments of `x_t`, and its cross-moment with `x_{t-1}`, from the weight `U`
    # and the moments `M`, `V` of `x_{t-1}`, given `x_t | x_{t-1} ~ N(F x_{t-1} + f, Λ)`.
    function propagate(step, ft, U, M, V)
        F = step.F
        FM = F * M
        Mc = FM .+ ft .* U'
        FV = F * V
        fFM = ft * FM'
        Vc = sum(U) .* step.Λ .+ (ft .* U') * ft' .+ fFM .+ fFM' .+ FV * F'
        return Mc, FV .+ ft * M', Vc
    end

    # Each branch, forward over the changes to it so far.
    for j in 1:B
        k = j + 1
        U = zeros(T, N)
        M = zeros(T, D, N)
        V = zeros(T, D, D)
        for t in 2:Tn
            s = Tn - t + 1
            wt, Mw, Vw = change(j, t - 1)
            if !jump
                U .+= wt
                M .+= Mw
                V .+= Vw
            end
            Mc, cross, Vc = propagate(cov.steps[j][s], view(f[j], :, :, t), U, M, V)
            trans[k, t, :] .= U
            prev[k][:, :, t] .= M
            curr[k][:, :, t] .= Mc
            S_pp[k] .+= V
            S_cp[k] .+= cross
            S_cc[k] .+= Vc
            if jump
                Me, cross, Ve = propagate(
                    cov.entries[j][s], view(fe[j], :, :, t), wt, Mw, Vw
                )
                entry_p[:, j] .+= vec(sum(Mw; dims=2))
                entry_c[:, j] .+= vec(sum(Me; dims=2))
                entry_pp[j] .+= Vw
                entry_cp[j] .+= cross
                entry_cc[j] .+= Ve
                U .+= wt
                Mc .+= Me
                Vc .+= Ve
            end
            γ[k, t, :] .= U
            x[:, :, t] .+= Mc
            xx[:, :, t] .+= Vc
            M, V = Mc, Vc
        end
    end
    S_xx = _symmetrized(dropdims(sum(xx; dims=3); dims=3))
    for S in (S_pp, S_cc, entry_pp, entry_cc), k in eachindex(S)
        S[k] = _symmetrized(S[k])
    end
    return ChangepointMoments{T}(
        loglik,
        w,
        w0,
        γ,
        x,
        trans,
        prev,
        curr,
        S_pp,
        S_cp,
        S_cc,
        S_xx,
        S_11,
        entry_p,
        entry_c,
        entry_pp,
        entry_cp,
        entry_cc,
        xx,
    )
end
