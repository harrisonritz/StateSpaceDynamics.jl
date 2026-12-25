#=============================================================================
Exact inference for a mixture of linear-Gaussian systems.

Every trial belongs to one of `K` systems (its state) for its whole duration. Given the
state, the trial is one Kalman filter and smoother, so the likelihood is a sum of `K`
Kalman likelihoods, and the posterior is that of each system, weighted by the
probability of its state.

The filter is the changepoint model's (`changepoint.jl`): with one regime it is that of
one linear-Gaussian system. Its covariances, gains and determinants do not depend on the
data, and one pass at the longest trial serves every trial. This file adds the backward
pass. The smoothed covariances of a trial depend only on how many bins follow, and the
backward recursion for their sum over trials is linear in the sum. So one sweep over
the bins gives the covariances' part of the M-step's statistics for all trials of a
state, whatever their lengths and weights (`_covariance_moments`).

These functions take and return plain arrays. They do not use the package's model types,
which `lds/mixture_lds.jl` converts.
=============================================================================#

#= The posterior means of the latents, `D × N × T`, from the filter's output for a chunk
of trials (`_filter_first_regime`), in place of its `m_filt`:
`E[x_{t-1} | y] = gain_t E[x_t | y] + back_t`. =#
function _smooth_means!(
    m_filt::AbstractArray{T,3}, back::AbstractArray{T,3}, cov::ChangepointCovariances{T}
) where {T<:Real}
    for t in size(m_filt, 3):-1:2
        previous = view(m_filt, :, :, t - 1)
        copyto!(previous, view(back, :, :, t))
        mul!(previous, cov.gain[t], view(m_filt, :, :, t), one(T), one(T))
    end
    return m_filt
end

"""
    _covariance_moments(cov, w) -> (; S_xx, S_11, S_pp, S_cp, S_cc)

The part of the latents' second moments that comes from their posterior covariances,
summed over the trials of one system: `w[l]` is the summed weight of the trials of `l`
bins, and `cov` the system's [`ChangepointCovariances`](@ref).

- `S_xx`: `Σ Cov(x_t)` over the bins; `S_11`: over the first bins only.
- `S_pp`, `S_cp`, `S_cc`: `Σ Cov(x_{t-1})`, `Σ Cov(x_t, x_{t-1})` and `Σ Cov(x_t)` over the
  transitions.

A trial's smoothed covariance at its last bin is the filtered one, and the step back is
`Cov(x_{t-1}) = gain_t Cov(x_t) gain_t' + resid_t`. Both are linear, so the sweep carries
the sum over the trials that are at least `t` bins long, `V`, and their weight, `W`.
"""
function _covariance_moments(
    cov::ChangepointCovariances{T}, w::AbstractVector{T}
) where {T<:Real}
    D = size(cov.Jo, 1)
    S_xx, S_pp, S_cp, S_cc = (zeros(T, D, D) for _ in 1:4)
    V, W = zeros(T, D, D), zero(T)
    for t in length(w):-1:1
        if w[t] > 0
            W += w[t]
            V .+= w[t] .* cov.P_filt[t]
        end
        S_xx .+= V
        (t == 1 || iszero(W)) && continue
        GV = cov.gain[t] * V
        Vp = _symmetrized(GV * cov.gain[t]' .+ W .* cov.resid[t])
        S_pp .+= Vp
        S_cp .+= GV'
        S_cc .+= V
        V = Vp
    end
    return (; S_xx, S_11=V, S_pp, S_cp, S_cc)
end

# The posterior covariances of the latents of a trial of `len` bins, `D × D × len`.
function _smoothed_covariances(cov::ChangepointCovariances{T}, len::Int) where {T<:Real}
    D = size(cov.Jo, 1)
    P = Array{T}(undef, D, D, len)
    V = cov.P_filt[len]
    P[:, :, len] .= V
    for t in len:-1:2
        G = cov.gain[t]
        V = _symmetrized(G * V * G' .+ cov.resid[t])
        P[:, :, t - 1] .= V
    end
    return P
end

#= Each trial's log-likelihood, summed over the states, and the posterior of its state
`γ` (`K × N`, overwritten), from the log prior of the states and the trial's
log-likelihood under each (both `K × N`). A state that the prior rules out (`-Inf`) has a
posterior of exactly zero. =#
function _state_posterior!(
    γ::AbstractMatrix{T}, log_prior::AbstractMatrix{T}, state_loglik::AbstractMatrix{T}
) where {T<:Real}
    loglik = Vector{T}(undef, size(γ, 2))
    for n in axes(γ, 2)
        joint = view(log_prior, :, n) .+ view(state_loglik, :, n)
        top = maximum(joint)
        loglik[n] = top + log(sum(v -> exp(v - top), joint))
        γ[:, n] .= exp.(joint .- loglik[n])
    end
    return loglik
end
