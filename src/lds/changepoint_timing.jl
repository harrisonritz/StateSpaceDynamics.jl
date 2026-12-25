#=============================================================================
The prior over the change of a ChangepointLDS: when a trial changes, and to which
branch. Branch `j` is regime `j + 1`.

The E-step needs only each trial's log prior over the change. A new kind of prior is
therefore a subtype of `AbstractChangepointHazard` with a field `W`
(`branches × inputs`) and these methods:

    _changepoint_logpriors(hz, uz, tsteps, branch, onset; until) -> (logp, logp0)
                                     one trial's log prior, over the changes and of none
    _changepoint_hazard_mstep!(hz, uz, branch, onset, w, w0; until)
                                     update its parameters from the changes' posterior
    _hazard_logprior(hz)             the log density of its parameters' own priors
    _validate_hazard(hz, branches)   check its sizes and values
    _validate_hazard_inputs(hz, uz, tsteps, onset, until)
                                     check the inputs (by default, accept any)
    _reorder_branches!(hz, order)    renumber its branches

A trial can change only at the transitions out of the bins from its `onset` to its
`until` (`_change_window`). Both are per trial, or `nothing` where the trials' own first
and last bins are the only limits.

`ChangepointHazard` is a logistic hazard per bin; `ChangepointDiffusion` is the
first passage of a diffusion to a bound (an inverse Gaussian time).
=============================================================================#

"""
    AbstractChangepointHazard{T}

The prior over when a [`ChangepointLDS`](@ref) changes, and to which regime:
[`ChangepointHazard`](@ref) or [`ChangepointDiffusion`](@ref).
"""
abstract type AbstractChangepointHazard{T<:Real} end

_branch_of(branch::Nothing, n::Int) = 0
_branch_of(branch::AbstractVector{Int}, n::Int) = branch[n]
_onset_of(onset::Nothing, n::Int) = 1
_onset_of(onset::AbstractVector{Int}, n::Int) = onset[n]
_until_of(until::Nothing, n::Int) = nothing
_until_of(until::AbstractVector{Int}, n::Int) = until[n]

# The bins out of which a trial with `steps` transitions can change.
_change_window(onset::Int, ::Nothing, steps::Int) = onset:steps
_change_window(onset::Int, until::Int, steps::Int) = onset:min(until, steps)

# The branches to which a trial can change: all of them, or the one that is known. A
# known `branch` is given as its regime, `2` to `K`, and an unknown one as `0`.
_open_branches(branch::Int, B::Int) = branch > 0 ? ((branch - 1):(branch - 1)) : (1:B)

function _validate_hazard_sizes(hz::AbstractChangepointHazard, B::Int, vectors)
    for name in vectors
        n = length(getfield(hz, name))
        n == B || throw(DimensionMismatchError("hazard $name", B, n))
    end
    size(hz.W, 1) == B || throw(DimensionMismatchError("hazard W rows", B, size(hz.W, 1)))
    hz.ridge > 0 || throw(ArgumentError("the hazard's ridge must be positive"))
    return nothing
end

_validate_hazard_inputs(::AbstractChangepointHazard, uz, tsteps, onset, until) = nothing

# ----------------------------------------------------------------------------
# A logistic hazard
# ----------------------------------------------------------------------------

"""
    ChangepointHazard(branches, inputs=0; rate=0.01, ridge=1e-2, fit=true, T=Float64)

When a [`ChangepointLDS`](@ref) changes, and to which branch: a multinomial
logistic (competing-risks) hazard in discrete time. Given no change before it, a
trial changes to branch `j` at the transition `t − 1 → t` with probability
`exp(η[j]) / (1 + Σ exp(η))`, where `η = h0 + W * uz[:, t − 1]`. A trial does not
have to change: the probability that remains at the end of the trial is that of no
change. For a change whose time is the first passage of a diffusion, see
[`ChangepointDiffusion`](@ref).

# Fields
- `h0` (`branches`): the log-odds of each branch against no change, per bin.
- `W` (`branches × inputs`): the effects of the inputs `uz`.
- `h0_mean`: the mean of `h0`'s Gaussian prior, by default `log(rate / branches)`.
- `ridge`: the precision of the Gaussian priors on `h0` (about `h0_mean`) and `W`
  (about zero). It must be positive: with none, a branch that no trial takes, or an
  input that separates the trials, has no finite estimate.
- `fit`: whether `fit!` updates `h0` and `W`.
"""
mutable struct ChangepointHazard{T<:Real} <: AbstractChangepointHazard{T}
    h0::Vector{T}
    W::Matrix{T}
    h0_mean::Vector{T}
    ridge::T
    fit::Bool
end

function ChangepointHazard(
    branches::Integer,
    inputs::Integer=0;
    rate::Real=0.01,
    ridge::Real=1e-2,
    fit::Bool=true,
    T::Type{<:Real}=Float64,
)
    0 < rate < 1 || throw(ArgumentError("rate must be between 0 and 1, got $rate"))
    h0 = fill(T(log(rate / branches)), branches)
    return ChangepointHazard{T}(h0, zeros(T, branches, inputs), copy(h0), T(ridge), fit)
end

function _validate_hazard(hz::ChangepointHazard, B::Int)
    return _validate_hazard_sizes(hz, B, (:h0, :h0_mean))
end

function _hazard_logprior(hz::ChangepointHazard)
    return -hz.ridge * (sum(abs2, hz.h0 .- hz.h0_mean) + sum(abs2, hz.W)) / 2
end

function _reorder_branches!(hz::ChangepointHazard, order::AbstractVector{Int})
    hz.h0, hz.h0_mean, hz.W = hz.h0[order], hz.h0_mean[order], hz.W[order, :]
    return hz
end

#= One trial's log prior over the change, `(T − 1) × B`, and the log prior of no
change. A known branch excludes the other branches, and the hazard is zero before the
trial's onset and after its last possible change. =#
function _changepoint_logpriors(
    hz::ChangepointHazard{T},
    uz::AbstractMatrix{T},
    tsteps::Int,
    branch::Int,
    onset::Int;
    until::Union{Nothing,Int}=nothing,
) where {T<:Real}
    steps, B = tsteps - 1, length(hz.h0)
    η = fill(T(-Inf), steps, B)
    from = _change_window(onset, until, steps)
    for j in _open_branches(branch, B)
        η[from, j] .= hz.h0[j]
        size(hz.W, 2) > 0 && (η[from, j] .+= view(uz, :, from)' * view(hz.W, j, :))
    end
    return changepoint_logprior(η)
end

#= The hazard's objective and, with `curvature = true`, its gradient and negative
Hessian. The objective is `Σ_n Σ_t [Σ_j w[t, j] η_j − r_t log(1 + Σ exp η)]` minus the
ridge penalty, where `r_t` is the posterior probability of no change before `t`. Its
bins `t` are those at which the trial can change. Each column of `θ` is one branch's
`[h0; W]`. =#
function _hazard_objective(
    hz::ChangepointHazard{T},
    θ::AbstractMatrix{T},
    uz::AbstractVector{<:AbstractMatrix{T}},
    branch,
    onset,
    w,
    w0;
    until=nothing,
    curvature::Bool=false,
) where {T<:Real}
    q, B = size(θ)
    dev = copy(θ)
    dev[1, :] .-= hz.h0_mean
    value = -hz.ridge * sum(abs2, dev) / 2
    grad = curvature ? -hz.ridge .* dev : zeros(T, 0, 0)
    H = curvature ? Matrix{T}(I, q * B, q * B) .* hz.ridge : zeros(T, 0, 0)
    block(j) = ((j - 1) * q + 1):(j * q)
    for n in eachindex(w)
        from = _change_window(_onset_of(onset, n), _until_of(until, n), size(w[n], 1))
        isempty(from) && continue
        wn, steps = view(w[n], from, :), length(from)
        branches = _open_branches(_branch_of(branch, n), B)
        Z = vcat(ones(T, 1, steps), view(uz[n], :, from))
        η = Z' * θ
        r = Vector{T}(undef, steps)
        left = w0[n]
        for t in steps:-1:1
            left += sum(view(wn, t, :))
            r[t] = left
        end
        P = zeros(T, steps, B)
        for t in 1:steps
            lse = _log1p_sum_exp(view(η, t, branches))
            value -= r[t] * lse
            for j in branches
                value += wn[t, j] * η[t, j]
                P[t, j] = exp(η[t, j] - lse)
            end
        end
        curvature || continue
        for j in branches
            grad[:, j] .+= Z * (view(wn, :, j) .- r .* view(P, :, j))
            for i in branches
                i <= j || continue
                c = r .* view(P, :, j) .* ((i == j) .- view(P, :, i))
                Hij = (Z .* c') * Z'
                H[block(i), block(j)] .+= Hij
                i == j || (H[block(j), block(i)] .+= Hij')
            end
        end
    end
    return value, grad, H
end

"""
    _changepoint_hazard_mstep!(hazard, uz, branch, onset, w, w0; until=nothing)

The M-step of the prior over the change, from the posterior of each trial's change
(`w[n]`, `(T − 1) × B`, and the probability `w0[n]` of no change), with each trial's
known `branch`, `onset` and `until` (or `nothing`). It never lowers the objective.

For a [`ChangepointHazard`](@ref) it is a ridge-penalized multinomial logistic
regression of the change on `[1; uz]`, a strictly concave problem that is solved by
Newton's method with a line search. For a [`ChangepointDiffusion`](@ref) it is a
regression of inverse Gaussian times, censored by the ends of the trials, which is
solved by BFGS.
"""
function _changepoint_hazard_mstep!(
    hz::ChangepointHazard{T},
    uz::AbstractVector{<:AbstractMatrix{T}},
    branch,
    onset,
    w,
    w0;
    until=nothing,
    max_iter::Int=25,
) where {T<:Real}
    hz.fit || return hz
    objective(θ; kw...) = _hazard_objective(hz, θ, uz, branch, onset, w, w0; until, kw...)
    θ = Matrix{T}(vcat(hz.h0', hz.W'))
    for _ in 1:max_iter
        value, grad, H = objective(θ; curvature=true)
        step = reshape(cholesky(Symmetric(H)) \ vec(grad), size(θ))
        gain = dot(grad, step)
        gain > 1e-10 * (1 + abs(value)) || break
        scale, moved = one(T), false
        for _ in 1:30
            proposal = θ .+ scale .* step
            if first(objective(proposal)) >= value + scale * gain / 10^4
                θ, moved = proposal, true
                break
            end
            scale /= 2
        end
        moved || break
    end
    hz.h0 .= θ[1, :]
    hz.W .= θ[2:end, :]'
    return hz
end

# ----------------------------------------------------------------------------
# The first passage of a diffusion
# ----------------------------------------------------------------------------

"""
    ChangepointDiffusion(branches, inputs=0; mean, cv=0.5, dt=1, ridge=1e-2, fit=true,
                         T=Float64)

When a [`ChangepointLDS`](@ref) changes, as the time at which a noisy accumulator
reaches a bound. From the trial's onset, a Brownian motion with drift
`v = v0 + W * uz` and unit variance per unit of time starts at zero, and the trial
changes when it first reaches the bound `a`. With a positive drift the time of the
change is inverse Gaussian, with mean `a / v` and shape `a²`; with a drift of zero or
less the bound may never be reached. Either way, a trial that ends before its
accumulator reaches the bound does not change, and with an `until` neither does one
whose accumulator arrives after it.

With several branches, each has its own accumulator, bound and drift. They race, and
the trial changes to the branch whose accumulator arrives first. With a known
`branch` only that accumulator runs.

The inputs set the drift, so each must be **constant within a trial** (while it can
change): with a drift that changes over time, the time to the bound has no closed form.

# Keywords
- `mean`, `cv`: the mean and the coefficient of variation of the time to the bound at
  which the fit starts, for every branch and with the inputs at zero, in units of
  time. They set `a = √mean / cv` and `v0 = a / mean`.
- `dt`: the length of a bin in units of time. In seconds, `a` and `v0` are the bound
  and the drift of a drift-diffusion model whose noise has SD 1.

# Fields
- `a` (`branches`): the bounds, positive.
- `v0` (`branches`) and `W` (`branches × inputs`): the drifts.
- `loga_mean`, `v0_mean`: the means of the Gaussian priors on `log(a)` and `v0`, by
  default their starts.
- `ridge`: the precision of those priors and of `W`'s (about zero). It must be
  positive: trials that all change at the same time have no finite estimate.
- `dt`, and `fit`: whether `fit!` updates `a`, `v0` and `W`.
"""
mutable struct ChangepointDiffusion{T<:Real} <: AbstractChangepointHazard{T}
    a::Vector{T}
    v0::Vector{T}
    W::Matrix{T}
    loga_mean::Vector{T}
    v0_mean::Vector{T}
    ridge::T
    dt::T
    fit::Bool
end

function ChangepointDiffusion(
    branches::Integer,
    inputs::Integer=0;
    mean::Real,
    cv::Real=0.5,
    dt::Real=1,
    ridge::Real=1e-2,
    fit::Bool=true,
    T::Type{<:Real}=Float64,
)
    for (name, value) in (("mean", mean), ("cv", cv), ("dt", dt))
        (isfinite(value) && value > 0) ||
            throw(ArgumentError("$name must be positive, got $value"))
    end
    a = fill(T(sqrt(mean) / cv), branches)
    v0 = a ./ T(mean)
    return ChangepointDiffusion{T}(
        a, v0, zeros(T, branches, inputs), log.(a), copy(v0), T(ridge), T(dt), fit
    )
end

function _validate_hazard(hz::ChangepointDiffusion, B::Int)
    _validate_hazard_sizes(hz, B, (:a, :v0, :loga_mean, :v0_mean))
    all(>(0), hz.a) || throw(ArgumentError("the diffusion's bounds a must be positive"))
    hz.dt > 0 || throw(ArgumentError("the diffusion's dt must be positive"))
    return nothing
end

function _validate_hazard_inputs(hz::ChangepointDiffusion, uz, tsteps, onset, until)
    size(hz.W, 2) > 0 || return nothing
    for n in eachindex(uz)
        from = _change_window(_onset_of(onset, n), _until_of(until, n), tsteps[n] - 1)
        isempty(from) && continue
        used = view(uz[n], :, from)
        all(isapprox.(used, view(used, :, 1:1); atol=sqrt(eps(eltype(used))))) || throw(
            ArgumentError(
                "uz changes within trial $n. The inputs of a ChangepointDiffusion set " *
                "its drift, which must be constant within a trial; use a " *
                "ChangepointHazard for inputs that vary over time",
            ),
        )
    end
    return nothing
end

function _hazard_logprior(hz::ChangepointDiffusion)
    dev = sum(abs2, log.(hz.a) .- hz.loga_mean) + sum(abs2, hz.v0 .- hz.v0_mean)
    return -hz.ridge * (dev + sum(abs2, hz.W)) / 2
end

function _reorder_branches!(hz::ChangepointDiffusion, order::AbstractVector{Int})
    hz.a, hz.v0, hz.W = hz.a[order], hz.v0[order], hz.W[order, :]
    hz.loga_mean, hz.v0_mean = hz.loga_mean[order], hz.v0_mean[order]
    return hz
end

function _changepoint_logpriors(
    hz::ChangepointDiffusion{T},
    uz::AbstractMatrix{T},
    tsteps::Int,
    branch::Int,
    onset::Int;
    until::Union{Nothing,Int}=nothing,
) where {T<:Real}
    B = length(hz.a)
    logp = fill(T(-Inf), tsteps - 1, B)
    from = _change_window(onset, until, tsteps - 1)
    isempty(from) && return logp, zero(T)
    v = hz.v0 .+ hz.W * view(uz, :, onset)
    since, logp0 = first_passage_logprior(
        hz.a ./ sqrt(hz.dt),
        v .* sqrt(hz.dt),
        length(from);
        branches=_open_branches(branch, B),
    )
    logp[from, :] .= since
    return logp, logp0
end

#= Trials with the same drift inputs `u` and the same possible branches have the same
prior, so the M-step needs only the sums of their posteriors: `change[s, j]` for a
change to branch `j` in step `s` after the onset, and `none[s]` for no change in the
trials that can change for `s` steps after the onset. =#
struct _DiffusionGroup{T<:Real}
    u::Vector{T}
    branches::UnitRange{Int}
    change::Matrix{T}
    none::Vector{T}
end

function _diffusion_groups(
    uz::AbstractVector{<:AbstractMatrix{T}}, branch, onset, w, w0; until=nothing
) where {T<:Real}
    groups, found = _DiffusionGroup{T}[], Dict{Tuple{Vector{T},Int},Int}()
    window(n) = _change_window(_onset_of(onset, n), _until_of(until, n), size(w[n], 1))
    longest = maximum(length ∘ window, eachindex(w))
    for n in eachindex(w)
        from = window(n)
        steps = length(from)
        steps > 0 || continue
        B, known = size(w[n], 2), _branch_of(branch, n)
        key = (uz[n][:, first(from)], known)
        g = get!(found, key) do
            new = _DiffusionGroup{T}(
                key[1],
                _open_branches(known, B),
                zeros(T, longest, B),
                zeros(T, longest),
            )
            push!(groups, new)
            length(groups)
        end
        groups[g].change[1:steps, :] .+= view(w[n], from, :)
        groups[g].none[steps] += w0[n]
    end
    return groups
end

# The M-step skips the prior's evaluation for a change with less posterior mass than this.
const _NEGLIGIBLE_MASS = 1e-12

#= The objective and its gradient in `θ`. Each column of `θ` is one branch's
`[log a; v0; W]`. The groups are computed in parallel but summed in order, so the
result does not depend on the number of threads. =#
function _diffusion_objective(
    hz::ChangepointDiffusion{T},
    θ::AbstractMatrix{T},
    groups::AbstractVector{_DiffusionGroup{T}},
) where {T<:Real}
    B, root = size(θ, 2), sqrt(hz.dt)
    a = exp.(view(θ, 1, :)) ./ root
    values = zeros(T, length(groups))
    slopes = zeros(T, 2, B, length(groups))          # in log a and in the drift
    tforeach(eachindex(groups); scheduler=:dynamic) do g
        group = groups[g]
        v = (view(θ, 2, :) .+ view(θ, 3:size(θ, 1), :)' * group.u) .* root
        race = _Race(a, v, group.branches)
        function add!(weight, logp)
            values[g] += weight * logp
            for l in group.branches
                slopes[1, l, g] += weight * race.da[l] * a[l]
                slopes[2, l, g] += weight * race.dv[l] * root
            end
            return nothing
        end
        for s in eachindex(group.none)
            for j in group.branches
                weight = group.change[s, j]
                weight > _NEGLIGIBLE_MASS || continue
                add!(weight, _first_passage_step!(race, j, s))
            end
            weight = group.none[s]
            weight > _NEGLIGIBLE_MASS || continue
            add!(weight, _no_passage!(race, s))
        end
        return nothing
    end
    dev = copy(θ)
    dev[1, :] .-= hz.loga_mean
    dev[2, :] .-= hz.v0_mean
    value = sum(values) - hz.ridge * sum(abs2, dev) / 2
    grad = -hz.ridge .* dev
    for (g, group) in enumerate(groups), l in 1:B
        grad[1, l] += slopes[1, l, g]
        grad[2, l] += slopes[2, l, g]
        grad[3:end, l] .+= slopes[2, l, g] .* group.u
    end
    return value, grad
end

#= An approximate curvature of the objective, which scales the first step of BFGS. It
treats every change as if its time were observed, and a trial without a change as if it
arrived at its end. The density of the first passage is log-concave in `(a, v)`, so
this matrix is positive definite. =#
function _diffusion_curvature(
    hz::ChangepointDiffusion{T}, groups::AbstractVector{_DiffusionGroup{T}}
) where {T<:Real}
    B, q = length(hz.a), 2 + size(hz.W, 2)
    H = Matrix{T}(I, q * B, q * B) .* hz.ridge
    for group in groups, l in group.branches
        block = ((l - 1) * q + 1):(l * q)
        ũ = [one(T); group.u]
        for s in eachindex(group.none),
            (weight, at, arrived) in (
                (group.change[s, l], (s - T(0.5)) * hz.dt, true),
                (group.none[s], s * hz.dt, false),
            )

            weight > _NEGLIGIBLE_MASS || continue
            r = [hz.a[l] / sqrt(at); -sqrt(at) .* ũ]
            view(H, block, block) .+= weight .* r .* r'
            arrived && (H[block[1], block[1]] += weight)
        end
    end
    return H
end

function _changepoint_hazard_mstep!(
    hz::ChangepointDiffusion{T},
    uz::AbstractVector{<:AbstractMatrix{T}},
    branch,
    onset,
    w,
    w0;
    until=nothing,
    max_iter::Int=50,
) where {T<:Real}
    hz.fit || return hz
    groups = _diffusion_groups(uz, branch, onset, w, w0; until)
    isempty(groups) && return hz
    shape = (2 + size(hz.W, 2), length(hz.a))
    θ = Matrix{T}(vcat(log.(hz.a)', hz.v0', hz.W'))
    start = first(_diffusion_objective(hz, θ, groups))
    function fg!(G, x)
        value, grad = _diffusion_objective(hz, reshape(x, shape), groups)
        G .= .-vec(grad)
        return isfinite(value) ? -value : T(Inf)
    end
    scratch = similar(vec(θ))
    f(x) = fg!(scratch, x)
    g!(G, x) = (fg!(G, x); G)
    scale = inv(cholesky(Symmetric(_diffusion_curvature(hz, groups))))
    found = optimize(
        Optim.OnceDifferentiable(f, g!, fg!, vec(θ)),
        vec(θ),
        BFGS(;
            alphaguess=InitialStatic(), linesearch=BackTracking(), initial_invH=_ -> scale
        ),
        Optim.Options(;
            iterations=max_iter,
            g_abstol=T(1e-7) * (1 + length(w)),
            f_reltol=T(1e-12),
            show_warnings=false,
        ),
    )
    value, best = -Optim.minimum(found), reshape(Optim.minimizer(found), shape)
    (isfinite(value) && value >= start) || return hz
    hz.a .= exp.(best[1, :])
    hz.v0 .= best[2, :]
    hz.W .= best[3:end, :]'
    return hz
end
