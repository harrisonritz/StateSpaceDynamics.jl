#=============================================================================
First passage of a diffusion to a bound, in bins.

A unit-variance Brownian motion with drift `v` starts at zero and stops when it
first reaches the bound `a > 0`. The time it takes has the inverse Gaussian density

    f(t) = a / √(2π t³) exp(−(a − v t)² / 2t)      (mean a/v, shape a², for v > 0)

and it survives to `t` with probability

    S(t) = Φ((a − vt)/√t) − exp(2av) Φ(−(a + vt)/√t).

With `v ≤ 0` the bound may never be reached: `S` tends to `1 − exp(2av)`.

The probability that a single diffusion arrives in step `s`, `(s − 1, s]`, is
`S(s − 1) − S(s)`. This difference of two numbers near one loses its relative accuracy
for a step that comes long before the diffusion's time, so there we take the difference
of the probabilities of having arrived, `F = 1 − S`, which are small. Both are computed
in logarithms, and stay accurate however improbable the step is.

Several diffusions race, each to its own bound, and the first to arrive wins: the
probability that branch `j` arrives in step `s` is `∫ fⱼ(t) Π_{l≠j} S_l(t) dt` over the
step. That is the probability that branch `j` alone would arrive in it, times the
others' survival averaged over the step with the weight `fⱼ`. The average needs a
quadrature, and the densities can be far narrower than a step: a bound `a` that is small
beside the diffusion's SD over one step is reached within about `a²` of a step, and a
bound that is reached at a high speed is reached at nearly one time. So the steps are cut
where any of the diffusions is likely to arrive (`_race_cuts`), and Gauss–Legendre
quadrature is applied between the cuts.

Every step has unit length: the caller scales `a` and `v` to match.
=============================================================================#

# The rule on (0, 1), as pairs `(node, log weight)`.
const _GAUSS_LEGENDRE_10 = Tuple(
    ((1 + side * x) / 2, log(w / 2)) for side in (-1, 1) for (x, w) in (
        (0.1488743389816312, 0.2955242247147529),
        (0.4333953941292472, 0.2692667193099964),
        (0.6794095682990244, 0.2190863625159820),
        (0.8650633666889845, 0.1494513491505806),
        (0.9739065285171717, 0.0666713443086881),
    )
)

_mills(x::T) where {T<:Real} = sqrt(T(π) / 2) * erfcx(x / sqrt(T(2)))   # (1 − Φ(x))/φ(x)

function _log_first_passage(a::T, v::T, t::T) where {T<:Real}
    return log(a) - (log(2 * T(π)) + 3 * log(t) + abs2(a - v * t) / t) / 2
end

#= `log S(t)` and its derivatives in `a` and `v`. With `α = (a − vt)/√t`,
`β = −(a + vt)/√t` and `E = exp(2av) Φ(β) = φ(α) mills(−β)`, `∂S/∂a = 2φ(α)/√t − 2vE`
and `∂S/∂v = −2aE`. For times past the mean (`α ≤ 0`) `S` itself may underflow, so
its factor `φ(α)` is kept in logarithms and cancelled from the derivatives. =#
function _log_survival(a::T, v::T, t::T) where {T<:Real}
    t > 0 || return zero(T), zero(T), zero(T)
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

#= `log F(t) = log(1 − S(t))` and its derivatives in `a` and `v`, for `v ≥ 0` and times
at which a diffusion has more likely than not still to arrive (`F ≤ 1/2`, so `α ≥ 0`):
`F = Φ(−α) + E = φ(α) (mills(α) + mills(−β))` in the terms of `_log_survival`. =#
function _log_arrival(a::T, v::T, t::T) where {T<:Real}
    t > 0 || return T(-Inf), zero(T), zero(T)
    r = sqrt(t)
    α = (a - v * t) / r
    M = _mills((a + v * t) / r)
    arrived = _mills(α) + M
    return (
        log(arrived) - (α^2 + log(2 * T(π))) / 2,
        2 * (v * M - 1 / r) / arrived,
        2 * a * M / arrived,
    )
end

# `log(exp(p) − exp(q))` for `p ≥ q`, from tuples of a value and its derivatives; `-Inf`
# where rounding leaves no difference, as between two cuts of a race that almost coincide.
function _log_difference(p::NTuple{3,T}, q::NTuple{3,T}) where {T<:Real}
    ratio, left = exp(q[1] - p[1]), -expm1(q[1] - p[1])
    left > 0 || return T(-Inf), zero(T), zero(T)
    return p[1] + log(left), (p[2] - ratio * q[2]) / left, (p[3] - ratio * q[3]) / left
end

#= The log probability that a diffusion on its own arrives in `(t0, t1]`, and its
derivatives in `a` and `v`. Where the drift points away from the bound, the density is
`exp(2av)` times that of the opposite drift. So both cases use the positive drift, whose
`F` and `S` between them are never both close to a constant other than zero. =#
function _log_arrival_between(a::T, v::T, t0::T, t1::T) where {T<:Real}
    speed = abs(v)
    late = _log_survival(a, speed, t1)
    value, da, dv = if late[1] < -log(T(2))
        _log_difference(_log_survival(a, speed, t0), late)
    else
        _log_difference(_log_arrival(a, speed, t1), _log_arrival(a, speed, t0))
    end
    v < 0 || return value, da, dv
    return value + 2 * a * v, da + 2 * v, 2 * a - dv
end

#= The time at which `(vt − a)/√t` is `z`, for `v ≥ 0`. About `Φ(z)` of the arrivals come
before it, however wide or narrow their distribution is. =#
function _passage_quantile(a::T, v::T, z::Real) where {T<:Real}
    root = sqrt(T(z)^2 + 4 * a * v)
    return z <= 0 ? abs2(2 * a / (root - z)) : abs2((root + z) / (2 * v))
end

#= Where to cut the steps for the quadrature of a race, in order: at quantiles of every
diffusion's arrival, which resolve the narrow distributions, and in the first step also at
1/2, 1/4, … down to a time before which nothing arrives, because close to time zero a
density is a smooth function of `log t` and not of `t`. Between two cuts, or two steps,
the rule's error is near the rounding error. =#
function _race_cuts(a::AbstractVector{T}, v::AbstractVector{T}, branches) where {T<:Real}
    cuts = [_passage_quantile(a[l], abs(v[l]), z) for l in branches for z in -8:2:8]
    earliest, t = minimum(cuts), T(0.5)
    while t > earliest
        push!(cuts, t)
        t /= 2
    end
    return sort!(filter!(isfinite, cuts))
end

#= The racing `branches` of a trial's diffusions, with bounds `a` and drifts `v` per
step. `da`, `dv` receive the derivatives of a log probability in every branch's `a` and
`v`; the other arrays are scratch. =#
struct _Race{T<:Real,B<:AbstractVector{Int}}
    a::Vector{T}
    v::Vector{T}
    branches::B
    cuts::Vector{T}
    da::Vector{T}
    dv::Vector{T}
    # one panel: the derivatives, the nodes' weights under the density of the arriving
    # branch without and with the others' survival, and the derivatives of the latter
    panel_da::Vector{T}
    panel_dv::Vector{T}
    alone::Vector{T}
    raced::Vector{T}
    sa::Matrix{T}
    sv::Matrix{T}
end

function _Race(a::AbstractVector{T}, v::AbstractVector{T}, branches) where {T<:Real}
    B, nodes = length(a), length(_GAUSS_LEGENDRE_10)
    cuts = length(branches) > 1 ? _race_cuts(a, v, branches) : T[]
    return _Race(
        Vector{T}(a),
        Vector{T}(v),
        branches,
        cuts,
        (zeros(T, B) for _ in 1:4)...,
        (zeros(T, nodes) for _ in 1:2)...,
        (zeros(T, B, nodes) for _ in 1:2)...,
    )
end

# Turn log weights into weights that sum to one, and return the log of their sum.
function _normalize_logs!(x::AbstractVector{T}) where {T<:Real}
    top = maximum(x)
    isfinite(top) || return T(-Inf)
    x .= exp.(x .- top)
    total = sum(x)
    x ./= total
    return top + log(total)
end

#= The log probability that branch `j` is the first to arrive, in `(t0, t1]`, which has no
cut inside; its derivatives are left in `race.panel_da` and `race.panel_dv`. =#
function _race_panel!(race::_Race{T}, j::Int, t0::T, t1::T) where {T<:Real}
    (; a, v, alone, raced, sa, sv) = race
    da, dv = fill!(race.panel_da, zero(T)), fill!(race.panel_dv, zero(T))
    time(x) = t0 + (t1 - t0) * T(x)
    for (i, (x, logw)) in enumerate(_GAUSS_LEGENDRE_10)
        alone[i] = raced[i] = T(logw) + _log_first_passage(a[j], v[j], time(x))
        for l in race.branches
            l == j && continue
            survive, sa[l, i], sv[l, i] = _log_survival(a[l], v[l], time(x))
            raced[i] += survive
        end
    end
    value, da[j], dv[j] = _log_arrival_between(a[j], v[j], t0, t1)
    value += _normalize_logs!(raced) - _normalize_logs!(alone)
    isfinite(value) || return T(-Inf)
    for (i, (x, _)) in enumerate(_GAUSS_LEGENDRE_10)
        t = time(x)
        da[j] += (raced[i] - alone[i]) * (1 / a[j] - a[j] / t + v[j])
        dv[j] += (raced[i] - alone[i]) * (a[j] - v[j] * t)
        raced[i] > 0 || continue
        for l in race.branches
            l == j && continue
            da[l] += raced[i] * sa[l, i]
            dv[l] += raced[i] * sv[l, i]
        end
    end
    return value
end

#= The log probability that branch `j` of the race is the first to reach its bound, in
step `s`; its derivatives are left in `race.da` and `race.dv`. =#
function _first_passage_step!(race::_Race{T}, j::Int, s::Int) where {T<:Real}
    (; a, v, cuts) = race
    da, dv = fill!(race.da, zero(T)), fill!(race.dv, zero(T))
    if length(race.branches) == 1
        value, da[j], dv[j] = _log_arrival_between(a[j], v[j], T(s - 1), T(s))
        return value
    end
    top, total, t0 = T(-Inf), zero(T), T(s - 1)
    inside = (searchsortedlast(cuts, t0) + 1):(searchsortedfirst(cuts, T(s)) - 1)
    for i in (inside.start):(inside.stop + 1)
        t1 = i > inside.stop ? T(s) : cuts[i]
        t1 > t0 || continue                  # two diffusions may share a cut
        value = _race_panel!(race, j, t0, t1)
        t0 = t1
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
        da .+= g .* race.panel_da
        dv .+= g .* race.panel_dv
    end
    total > 0 || return T(-Inf)
    da ./= total
    dv ./= total
    return top + log(total)
end

# The log probability that no branch arrives within `s` steps, and its derivatives.
function _no_passage!(race::_Race{T}, s::Int) where {T<:Real}
    fill!(race.da, zero(T))
    fill!(race.dv, zero(T))
    total = zero(T)
    for l in race.branches
        survive, race.da[l], race.dv[l] = _log_survival(race.a[l], race.v[l], T(s))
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
does within `steps`. Together they sum to one: exactly for one branch, and up to the
error of a quadrature (well below 1e-8, for any bounds and drifts) for several.
Only `branches` race; the others have probability zero.
"""
function first_passage_logprior(
    a::AbstractVector{T}, v::AbstractVector{T}, steps::Int; branches=eachindex(a)
) where {T<:Real}
    race = _Race(a, v, branches)
    logp = fill(T(-Inf), max(steps, 0), length(a))
    for j in branches, s in 1:steps
        logp[s, j] = _first_passage_step!(race, j, s)
    end
    return logp, steps > 0 ? _no_passage!(race, steps) : zero(T)
end
