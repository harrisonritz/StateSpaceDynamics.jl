#=============================================================================
First passage of a diffusion to a bound, in bins.

A unit-variance Brownian motion with drift `v` starts at zero and stops when it
first reaches the bound `a > 0`. The time it takes has the inverse Gaussian density

    f(t) = a / √(2π t³) exp(−(a − v t)² / 2t)      (mean a/v, shape a², for v > 0)

and it survives to `t` with probability

    S(t) = Φ((a − vt)/√t) − exp(2av) Φ(−(a + vt)/√t).

With `v ≤ 0` the bound may never be reached: `S` tends to `1 − exp(2av)`.

Several diffusions race, each to its own bound, and the first to arrive wins: the
probability that branch `j` arrives in step `s` is `∫ fⱼ(t) Π_{l≠j} S_l(t) dt` over
`(s − 1, s]`. We compute it by Gauss–Legendre quadrature of the log-densities. The
difference of two distribution functions would be simpler, but it loses its relative
accuracy where the probability is small, and so do its derivatives in `a` and `v`.

Every step has unit length: the caller scales `a` and `v` to match.
=============================================================================#

const _GAUSS_LEGENDRE_5 = (
    (0.5 - 0.4530899229693320, 0.11846344252809454),
    (0.5 - 0.26923465505284155, 0.23931433524968324),
    (0.5, 0.28444444444444444),
    (0.5 + 0.26923465505284155, 0.23931433524968324),
    (0.5 + 0.4530899229693320, 0.11846344252809454),
)

#= A quadrature rule over one step, as pairs `(time within the step, log weight)`. Just
after time zero the density is far from a polynomial, so the first step is split at
2⁻⁸, 2⁻⁷, …, 1/2 and the rule is applied to each piece. =#
function _step_rule(edges)
    return [
        (lo + (hi - lo) * x, log((hi - lo) * w)) for
        (lo, hi) in zip(edges[1:(end - 1)], edges[2:end]) for (x, w) in _GAUSS_LEGENDRE_5
    ]
end
const _FIRST_STEP_RULE = _step_rule([0.0; 2.0 .^ (-8:0)])
const _STEP_RULE = _step_rule([0.0, 1.0])

_mills(x::T) where {T<:Real} = sqrt(T(π) / 2) * erfcx(x / sqrt(T(2)))   # (1 − Φ(x))/φ(x)

function _log_first_passage(a::T, v::T, t::T) where {T<:Real}
    return log(a) - (log(2 * T(π)) + 3 * log(t) + abs2(a - v * t) / t) / 2
end

#= `log S(t)` and its derivatives in `a` and `v`. With `α = (a − vt)/√t`,
`β = −(a + vt)/√t` and `E = exp(2av) Φ(β) = φ(α) mills(−β)`, `∂S/∂a = 2φ(α)/√t − 2vE`
and `∂S/∂v = −2aE`. For times past the mean (`α ≤ 0`) `S` itself may underflow, so
its factor `φ(α)` is kept in logarithms and cancelled from the derivatives. =#
function _log_survival(a::T, v::T, t::T) where {T<:Real}
    r = sqrt(t)
    α, β = (a - v * t) / r, -(a + v * t) / r
    if α <= 0
        M = _mills(-β)
        left = max(_mills(-α) - M, zero(T))
        return (
            log(left) - (α^2 + log(2 * T(π))) / 2,
            2 * (1 / r - v * M) / left,
            -2 * a * M / left,
        )
    end
    φ = exp(-α^2 / 2) / sqrt(2 * T(π))
    E = β <= 0 ? φ * _mills(-β) : exp(2 * a * v) * erfc(-β / sqrt(T(2))) / 2
    S = max(1 - (erfc(α / sqrt(T(2))) / 2 + E), zero(T))
    return log(S), 2 * (φ / r - v * E) / S, -2 * a * E / S
end

# `da`, `dv`: the derivatives of a log probability in every branch's `a` and `v`.
# `sa`, `sv`: scratch, the same derivatives of each branch's log survival.
struct _FirstPassageWorkspace{T<:Real}
    da::Vector{T}
    dv::Vector{T}
    sa::Vector{T}
    sv::Vector{T}
end
function _FirstPassageWorkspace(T::Type{<:Real}, B::Int)
    return _FirstPassageWorkspace{T}((zeros(T, B) for _ in 1:4)...)
end

#= The log probability that branch `j` of the racing `branches` is the first to reach
its bound, in step `s`; its derivatives are left in `ws.da` and `ws.dv`. =#
function _first_passage_step!(
    ws::_FirstPassageWorkspace{T},
    a::AbstractVector{T},
    v::AbstractVector{T},
    branches,
    j::Int,
    s::Int,
) where {T<:Real}
    da, dv = fill!(ws.da, zero(T)), fill!(ws.dv, zero(T))
    top, total = T(-Inf), zero(T)
    for (h, logw) in (s == 1 ? _FIRST_STEP_RULE : _STEP_RULE)
        t = T(s - 1 + h)
        value = T(logw) + _log_first_passage(a[j], v[j], t)
        for l in branches
            l == j && continue
            survive, ws.sa[l], ws.sv[l] = _log_survival(a[l], v[l], t)
            value += survive
        end
        isfinite(value) || continue
        if value > top                       # keep the sums relative to the largest term
            scale = exp(top - value)
            total *= scale
            da .*= scale
            dv .*= scale
            top = value
        end
        g = exp(value - top)
        total += g
        da[j] += g * (1 / a[j] - a[j] / t + v[j])
        dv[j] += g * (a[j] - v[j] * t)
        for l in branches
            l == j && continue
            da[l] += g * ws.sa[l]
            dv[l] += g * ws.sv[l]
        end
    end
    total > 0 || return T(-Inf)
    da ./= total
    dv ./= total
    return top + log(total)
end

# The log probability that no branch arrives within `s` steps, and its derivatives.
function _no_passage!(
    ws::_FirstPassageWorkspace{T},
    a::AbstractVector{T},
    v::AbstractVector{T},
    branches,
    s::Int,
) where {T<:Real}
    fill!(ws.da, zero(T))
    fill!(ws.dv, zero(T))
    total = zero(T)
    for l in branches
        survive, ws.da[l], ws.dv[l] = _log_survival(a[l], v[l], T(s))
        total += survive
    end
    return total
end

"""
    first_passage_logprior(a, v, steps; branches=eachindex(a)) -> (logp, logp0)

The log prior over the change of a trial whose change is the first arrival of
racing diffusions. Branch `j` is a unit-variance Brownian motion with drift `v[j]`
(per step) from zero to the bound `a[j]`. `logp[s, j]` (`steps × length(a)`) is the
log probability that branch `j` arrives first, in step `s`, and `logp0` that none
does within `steps`; together they sum to one up to the quadrature (about 1e-8).
Only `branches` race; the others have probability zero.
"""
function first_passage_logprior(
    a::AbstractVector{T}, v::AbstractVector{T}, steps::Int; branches=eachindex(a)
) where {T<:Real}
    ws = _FirstPassageWorkspace(T, length(a))
    logp = fill(T(-Inf), max(steps, 0), length(a))
    for j in branches, s in 1:steps
        logp[s, j] = _first_passage_step!(ws, a, v, branches, j, s)
    end
    return logp, steps > 0 ? _no_passage!(ws, a, v, branches, steps) : zero(T)
end
