# The group solver: partial pooling of coefficients across separately fitted
# models from their Gaussian summaries (docs/dev/group-priors/PLAN.md, §4).
#
#   θ_s | λ_s ~ N(X_s γ, Ω/λ_s),  λ_s ~ Gamma(ν/2, ν/2),  Ω = blockdiag_g τ_g² K_g
#
# Subject `s` enters through its natural parameters: its likelihood in `θ_s` is
# `exp(r_s'θ − ½ θ'I_sθ)`. With `Ω/λ_s = L_s L_s'` and `θ_s = X_s γ + L_s z`,
# `z ~ N(0, I)`, everything a subject contributes follows from
#
#   G_s = I + L_s' I_s L_s          (positive definite for `I_s` ⪰ 0)
#   S_s = L_s G_s⁻¹ L_s'            = Cov(θ_s | γ)
#   W_s = I_s − I_s S_s I_s         its weight on γ, (Ω/λ_s + I_s⁻¹)⁻¹
#   u_s = r_s − I_s S_s r_s
#
# with no inverse of `I_s` or of `Ω`, so a singular information and a
# variance at zero are both allowed.

const _GROUP_TAU_FLOOR = 1e-10

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

_summary_terms(s::MeanSummary) = (s.names, s.natural, s.information)
function _summary_terms(s::WeightSummary)
    return (_label_text.(s.labels[s.pooled]), s.natural, s.information)
end
_summary_terms(s::NamedTuple) = (collect(String, s.names), s.natural, s.information)

_summary_converged(s::MeanSummary) = s.diagnostics.converged
_summary_converged(s) = true

# Every subject's `(r, I)` in the first subject's order of coefficients, with
# `I` symmetric and positive semi-definite.
function _group_inputs(::Type{T}, summaries, allow_unconverged::Bool) where {T<:Real}
    isempty(summaries) && throw(ArgumentError("fit_group needs at least one summary"))
    names = collect(String, _summary_terms(first(summaries))[1])
    allunique(names) || throw(ArgumentError("the coefficient names repeat"))
    d = length(names)
    S = length(summaries)
    r = Matrix{T}(undef, d, S)
    I_s = Array{T,3}(undef, d, d, S)
    projected = zeros(Int, S)
    for (s, summary) in enumerate(summaries)
        if !allow_unconverged && !_summary_converged(summary)
            throw(
                ArgumentError(
                    "summary $s did not converge; drop it, or pass " *
                    "allow_unconverged=true",
                ),
            )
        end
        names_s, r_s, info = _summary_terms(summary)
        if length(names_s) != d || Set(names_s) != Set(names)
            throw(ArgumentError("summary $s has other coefficients than the first one"))
        end
        size(info) == (d, d) && length(r_s) == d ||
            throw(DimensionMismatch("summary $s: sizes do not match its names"))
        order = [findfirst(==(name), names_s) for name in names]
        sym = Symmetric(Matrix{T}((info[order, order] .+ info[order, order]') ./ 2))
        r[:, s] .= r_s[order]
        all(isfinite, sym) && all(isfinite, view(r, :, s)) ||
            throw(ArgumentError("summary $s holds values that are not finite"))
        E = eigen(sym)
        bad = E.values .< 0
        if any(bad)
            # As `mean_summary` does: drop the negative directions from both
            # natural parameters.
            projected[s] = count(bad)
            V = E.vectors[:, .!bad]
            sym = Symmetric(V * Diagonal(E.values[.!bad]) * V')
            r[:, s] .= V * (V' * r[:, s])
        end
        # A direction the information does not see must not carry a natural
        # parameter: the likelihood would have no maximum along it.
        E = eigen(sym)
        null = E.vectors[:, E.values .<= 1e-12 * max(maximum(E.values), zero(T))]
        if norm(null' * r[:, s]) > 1e-8 * max(norm(r[:, s]), one(T))
            throw(
                ArgumentError(
                    "summary $s: its natural parameter has a part where its " *
                    "information is zero",
                ),
            )
        end
        I_s[:, :, s] .= sym
    end
    return names, r, I_s, projected
end

function _group_components(::Type{T}, components, kernels, names) where {T<:Real}
    d = length(names)
    if components === nothing
        components = ["all" => collect(1:d)]
    end
    if kernels !== nothing
        known = [String(first(c)) for c in components]
        for name in keys(kernels)
            String(name) in known ||
                throw(ArgumentError("kernels names $name, which is not a component"))
        end
    end
    out = GroupComponent{T}[]
    seen = falses(d)
    for (name, members) in components
        idx = Int[]
        for member in members
            i = member isa Integer ? Int(member) : findfirst(==(String(member)), names)
            i === nothing && throw(ArgumentError("component $name: no coefficient $member"))
            1 <= i <= d || throw(ArgumentError("component $name: index $i out of range"))
            seen[i] && throw(ArgumentError("coefficient $(names[i]) is in two components"))
            seen[i] = true
            push!(idx, i)
        end
        isempty(idx) && throw(ArgumentError("component $name is empty"))
        K = if kernels !== nothing && haskey(kernels, name)
            Matrix{T}(kernels[name])
        else
            Matrix{T}(I, length(idx), length(idx))
        end
        size(K) == (length(idx), length(idx)) ||
            throw(DimensionMismatch("component $name: its kernel has the wrong size"))
        isposdef(Symmetric(K)) ||
            throw(ArgumentError("component $name: its kernel is not positive definite"))
        push!(out, GroupComponent{T}(String(name), idx, K))
    end
    all(seen) || throw(
        ArgumentError(
            "no component holds $(names[findfirst(!, seen)]); the components " *
            "must cover every coefficient",
        ),
    )
    return out
end

# Design blocks `X_s` (`d × p`) and the names of `γ`.
function _group_design(::Type{T}, X, names, S, covariates) where {T<:Real}
    d = length(names)
    if X === nothing
        X = ones(T, S, 1)
        covariates === nothing && (covariates = ["mean"])
    end
    if X isa AbstractMatrix
        size(X, 1) == S || throw(DimensionMismatch("X needs one row per summary"))
        q = size(X, 2)
        covariates === nothing && (covariates = ["x$j" for j in 1:q])
        length(covariates) == q ||
            throw(DimensionMismatch("covariates needs one name per column of X"))
        blocks = [kron(Matrix{T}(X[s:s, :]), Matrix{T}(I, d, d)) for s in 1:S]
        gamma_names = if q == 1 && covariates[1] == "mean"
            copy(names)
        else
            vec([string(n, ":", c) for n in names, c in covariates])
        end
        return blocks, gamma_names
    end
    length(X) == S || throw(DimensionMismatch("X needs one block per summary"))
    blocks = [Matrix{T}(x) for x in X]
    p = size(first(blocks), 2)
    all(size(x) == (d, p) for x in blocks) ||
        throw(DimensionMismatch("every block of X must be d × p"))
    gamma_names =
        covariates === nothing ? ["gamma$j" for j in 1:p] : collect(String, covariates)
    length(gamma_names) == p ||
        throw(DimensionMismatch("covariates needs one name per group coefficient"))
    return blocks, gamma_names
end

function _info_scale(::Type{T}, info_scale, components, d) where {T<:Real}
    info_scale === nothing && return ones(T, d)
    kappa = if info_scale isa Real
        fill(T(info_scale), d)
    elseif length(info_scale) == d
        Vector{T}(info_scale)
    elseif length(info_scale) == length(components)
        out = zeros(T, d)
        for (g, c) in enumerate(components)
            out[c.indices] .= info_scale[g]
        end
        out
    else
        throw(
            DimensionMismatch(
                "info_scale: a number, one per component or one per coefficient"
            ),
        )
    end
    all(k -> isfinite(k) && k > 0, kappa) ||
        throw(ArgumentError("info_scale must be positive and finite"))
    return kappa
end

# ----------------------------------------------------------------------------
# One pass over the subjects at given variances and scales
# ----------------------------------------------------------------------------

struct _GroupProblem{T<:Real}
    r::Matrix{T}
    info::Array{T,3}
    X::Vector{Matrix{T}}
    components::Vector{GroupComponent{T}}
    chols::Vector{Matrix{T}}          # lower Cholesky factors of the kernels
    df::T
    sd_prior::Union{Nothing,Tuple{T,T}}
    reml::Bool
end

# `L` with `Ω = L L'`.
function _group_factor(prob::_GroupProblem{T}, tau2) where {T<:Real}
    d = size(prob.r, 1)
    L = zeros(T, d, d)
    for (g, c) in enumerate(prob.components)
        L[c.indices, c.indices] .= sqrt(tau2[g]) .* prob.chols[g]
    end
    return L
end

function _subject_terms(prob::_GroupProblem{T}, L, lambda, s) where {T<:Real}
    info = view(prob.info, :, :, s)
    r = view(prob.r, :, s)
    Ls = L ./ sqrt(lambda)
    G = Symmetric(I + Ls' * info * Ls)
    F = cholesky(G)
    half = F.L \ Ls'                 # S = half' half
    Smat = half' * half
    IS = info * Smat
    W = Symmetric(info - IS * info)
    u = r - IS * r
    return (; Ls, F, Smat, IS, W, u, quad=dot(r, Smat, r), logdet=logdet(F))
end

# The Gaussian part at `(tau2, lambda)`: γ's posterior, the objective, and the
# expected squared whitened deviations `E[z_g'z_g]` per component and subject.
function _group_pass(prob::_GroupProblem{T}, tau2, lambda) where {T<:Real}
    d, S = size(prob.r)
    p = size(first(prob.X), 2)
    L = _group_factor(prob, tau2)
    terms = [_subject_terms(prob, L, lambda[s], s) for s in 1:S]
    A = zeros(T, p, p)
    c = zeros(T, p)
    value = zero(T)
    for s in 1:S
        X = prob.X[s]
        A .+= X' * terms[s].W * X
        c .+= X' * terms[s].u
        value += (terms[s].quad - terms[s].logdet) / 2
    end
    FA = cholesky(Symmetric(A); check=false)
    issuccess(FA) || throw(
        ArgumentError(
            "the summaries do not identify the group coefficients: their " *
            "information about γ is singular",
        ),
    )
    Cg = Symmetric(inv(FA))
    mu = Cg * c
    value += dot(c, mu) / 2
    prob.reml && (value += (p * log(2 * T(pi)) - logdet(FA)) / 2)
    zz = zeros(T, length(prob.components), S)
    for s in 1:S
        X = prob.X[s]
        t = terms[s]
        info = view(prob.info, :, :, s)
        zbar = t.F \ (t.Ls' * (view(prob.r, :, s) - info * (X * mu)))
        covz = inv(t.F)
        if prob.reml
            J = t.F \ (t.Ls' * (info * X))
            covz = covz + J * Cg * J'
        end
        for (g, comp) in enumerate(prob.components)
            idx = comp.indices
            zz[g, s] = sum(abs2, view(zbar, idx)) + tr(view(covz, idx, idx))
        end
    end
    return (; L, terms, A, c, Cg, mu, value, zz)
end

# What the scales and the prior of the standard deviations add to the
# objective at `q(λ_s) = Gamma(a, a/λ̄_s)`.
function _group_extras(prob::_GroupProblem{T}, tau2, lambda) where {T<:Real}
    total = zero(T)
    if isfinite(prob.df)
        ν, d = prob.df, size(prob.r, 1)
        a = (ν + d) / 2
        for Eλ in lambda
            rate = a / Eλ
            Elog = digamma(a) - log(rate)
            total += ν / 2 * log(ν / 2) - loggamma(ν / 2) + (ν / 2 - 1) * Elog - ν / 2 * Eλ
            total -= a * log(rate) - loggamma(a) + (a - 1) * Elog - rate * Eλ
            total += d / 2 * (Elog - log(Eλ))
        end
    end
    if prob.sd_prior !== nothing
        s0, nu0 = prob.sd_prior
        for t2 in tau2
            total -= nu0 / 2 * log(t2) + nu0 * s0^2 / (2 * t2)
        end
    end
    return total
end

# One EM step from `(tau2, lambda)`; also the objective at the starting point.
function _group_step(prob::_GroupProblem{T}, tau2, lambda, free, floor2) where {T<:Real}
    pass = _group_pass(prob, tau2, lambda)
    value = pass.value + _group_extras(prob, tau2, lambda)
    S = size(prob.r, 2)
    # The scales first, then the variances at the new scales: updated
    # together from one pass, the two can overshoot and lower the objective.
    new_lambda = copy(lambda)
    if isfinite(prob.df)
        ν, d = prob.df, size(prob.r, 1)
        for s in 1:S
            dist = sum(view(pass.zz, :, s)) / lambda[s]
            new_lambda[s] = (ν + d) / (ν + max(dist, zero(T)))
        end
    end
    new_tau2 = copy(tau2)
    for (g, comp) in enumerate(prob.components)
        free[g] || continue
        total = tau2[g] * sum(pass.zz[g, s] * new_lambda[s] / lambda[s] for s in 1:S)
        n = S * length(comp.indices)
        new_tau2[g] = max(_level_variance(total, n, prob.sd_prior), floor2)
    end
    return new_tau2, new_lambda, value, pass
end

function _group_value(prob::_GroupProblem{T}, tau2, lambda) where {T<:Real}
    return _group_pass(prob, tau2, lambda).value + _group_extras(prob, tau2, lambda)
end

# EM with SQUAREM on `(log τ², log λ̄)`. Returns the fitted state and the trace
# of the objective.
function _group_solve(
    prob::_GroupProblem{T}, tau2, lambda, free, floor2; max_iter, tol
) where {T<:Real}
    # EM moves a small variance by steps in proportion to the variance itself,
    # so near zero it neither leaves nor arrives, and its stopping rule cannot
    # tell. Between runs of EM each free variance is therefore searched along
    # its own axis, down to the floor.
    t2, lam = copy(tau2), copy(lambda)
    trace = T[]
    converged = false
    iterations = 0
    while iterations < max_iter
        t2, lam, more, converged, used = _group_solve_once(
            prob, t2, lam, free, floor2; max_iter=min(50, max_iter - iterations), tol
        )
        iterations += used
        append!(trace, more)
        moved = false
        for g in eachindex(t2)
            free[g] || continue
            moved |= _search_variance!(prob, t2, lam, g, floor2, tol)
        end
        moved && push!(trace, _group_value(prob, t2, lam))
        # Also converged: a run of EM that gained nothing, after which no
        # search moved (a small variance still creeping, at no gain).
        flat = abs(last(more) - first(more)) <= tol * (1 + abs(last(more)))
        converged = !moved && (converged || (used > 1 && flat))
        converged && break
    end
    return t2, lam, trace, converged, iterations
end

# The best value of one variance along its axis, the rest held: whether it
# moved.
function _search_variance!(
    prob::_GroupProblem{T}, tau2, lambda, g, floor2, tol
) where {T<:Real}
    value(logt) = begin
        t2 = copy(tau2)
        t2[g] = exp(logt)
        -_group_value(prob, t2, lambda)
    end
    lo = log(floor2)
    hi = max(log(tau2[g]), lo + log(T(1e10))) + log(T(1e4))
    now = value(log(tau2[g]))
    best, at = now, log(tau2[g])
    # Brent's search finds one local optimum: from the whole range, and from
    # below and above the current value.
    for (a, b) in ((lo, hi), (lo, log(tau2[g])), (log(tau2[g]), hi))
        b > a || continue
        res = optimize(value, a, b, Optim.Brent(); abs_tol=1e-10)
        Optim.minimum(res) < best &&
            ((best, at) = (Optim.minimum(res), Optim.minimizer(res)))
    end
    value(lo) <= best && at < lo + 1 && ((best, at) = (value(lo), lo))
    best < now - tol * (1 + abs(now)) || return false
    tau2[g] = exp(at)
    return true
end

function _group_solve_once(
    prob::_GroupProblem{T}, tau2, lambda, free, floor2; max_iter, tol
) where {T<:Real}
    G = length(tau2)
    pack(t2, lam) = vcat(log.(t2), log.(lam))
    unpack(v) = (exp.(v[1:G]), exp.(v[(G + 1):end]))
    function step(v)
        new_tau2, new_lambda, value, _ = _group_step(prob, unpack(v)..., free, floor2)
        return (pack(new_tau2, new_lambda), value)
    end
    v0 = pack(tau2, lambda)
    trace = T[]
    converged = false
    iterations = 0
    moving = any(free) || isfinite(prob.df)
    while iterations < max_iter
        iterations += 1
        v1, f0 = step(v0)
        push!(trace, f0)
        if !moving
            converged = true
            break
        end
        v2, f1 = step(v1)
        r1 = v1 - v0
        w = v2 - v1 - r1
        change = maximum(abs, r1)
        if change < tol && abs(f1 - f0) <= tol * (1 + abs(f1))
            v0 = v1
            push!(trace, f1)
            converged = true
            break
        end
        nw = norm(w)
        next = v2
        if nw > 0
            alpha = min(-norm(r1) / nw, -one(T))
            vp = v0 - 2 * alpha * r1 + alpha^2 * w
            # An extrapolation below the floor is not taken: a variance
            # reaches the floor only through the search along its axis.
            if all(vp[1:G] .>= log(floor2))
                vq, fp = try
                    step(vp)
                catch err
                    err isa Union{PosDefException,ArgumentError,DomainError} || rethrow()
                    (v2, T(-Inf))
                end
                # Kept only if it is no worse than one plain step.
                isfinite(fp) && fp >= f1 && (next = vq)
            end
        end
        v0 = next
    end
    t2, lam = unpack(v0)
    return t2, lam, trace, converged, iterations
end

# Profile-likelihood bounds of each standard deviation: where twice the fall
# of the objective, maximised over the other variances and the scales, reaches
# the χ²₁ quantile.
function _tau_intervals(
    prob::_GroupProblem{T}, tau2, lambda, best, floor2, level; max_iter, tol
) where {T<:Real}
    G = length(tau2)
    out = fill(T(NaN), G, 2)
    drop = quantile(Chisq(1), level) / 2
    for g in 1:G
        free = trues(G)
        free[g] = false
        function profile(logt2)
            t2 = copy(tau2)
            t2[g] = exp(logt2)
            ft2, flam, _, _, _ = _group_solve(prob, t2, lambda, free, floor2; max_iter, tol)
            return best - _group_value(prob, ft2, flam) - drop
        end
        centre = log(tau2[g])
        for (side, sign) in ((1, -1), (2, 1))
            inner, outer, found = centre, centre, false
            for k in 1:40
                outer = centre + sign * T(0.5) * 2.0^(k - 1)
                (sign < 0 && outer < log(floor2)) && break
                if profile(outer) > 0
                    found = true
                    break
                end
                inner = outer
            end
            if !found
                out[g, side] = sign < 0 ? zero(T) : T(Inf)
                continue
            end
            for _ in 1:40
                mid = (inner + outer) / 2
                profile(mid) > 0 ? (outer = mid) : (inner = mid)
                abs(outer - inner) < 1e-4 && break
            end
            out[g, side] = exp((inner + outer) / 2)
        end
    end
    return out
end

# ----------------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------------

"""
    fit_group(summaries, X=nothing; components=nothing, kernels=nothing,
              df=4, sd_prior=nothing, reml=true, info_scale=nothing,
              tau=nothing, fit_tau=true, intervals=true, level=0.95,
              subjects=nothing, covariates=nothing, allow_unconverged=false,
              max_iter=500, tol=1e-8) -> GroupPosterior

Pool the coefficients of separately fitted models. Each summary gives one
subject's likelihood in its coefficients `θ_s` as the natural parameters of a
Gaussian, `exp(r_s'θ − ½ θ'I_sθ)`: a [`MeanSummary`](@ref StateSpaceDynamics.MeanSummary)
from [`mean_summary`](@ref), a [`WeightSummary`](@ref StateSpaceDynamics.WeightSummary)
from [`weight_summary`](@ref), or a named tuple `(; names, natural, information)`.
Subjects are matched by coefficient name. The model is

```
θ_s | λ_s ~ N(X_s γ, Ω/λ_s),   λ_s ~ Gamma(df/2, df/2),   Ω = blockdiag_g τ_g² K_g
```

a Student-t over subjects (`df = Inf`: Gaussian) about a group regression,
with a flat prior on `γ`. The information matrices are never inverted, so a
subject whose data do not inform some direction is allowed; negative
eigenvalues of an information are set to zero.

  - `X`: the group design. `nothing` is a mean per coefficient. An `S × q`
    matrix gives every coefficient the same covariates (`X_s = x_s' ⊗ I`, `γ`
    ordered by covariate, then coefficient). A vector of `d × p` matrices
    gives each subject's block directly.
  - `components`: `name => members` pairs (coefficient names or indices) that
    partition the coefficients into variance components; one component of
    all by default. `kernels` maps a component's name to its `K_g` (identity
    otherwise).
  - `sd_prior = (s0, nu0)`: `nu0` pseudo-observations of `s0²` on each `τ_g²`,
    `p(τ) ∝ τ^(−nu0) exp(−nu0 s0² / 2τ²)`, as on the kernel priors' trees.
  - `reml`: integrate `γ` out when fitting the variances (restricted
    likelihood); `false` maximises over it, which biases the variances low.
  - `info_scale`: the calibration `κ` of [`calibrate_summaries`](@ref): a
    number, one per component or one per coefficient. The information is
    scaled, `I_s → D I_s D` with `D = diag(κ^(−½))`, and `r_s` with it so that
    each subject's own estimate `I_s⁺ r_s` stays where it was.
  - `tau`, `fit_tau`: starting standard deviations, held with
    `fit_tau=false` (0 is allowed then, for `df = Inf`).
  - `intervals`, `level`: profile-likelihood bounds of each `τ_g`.
  - `allow_unconverged`: take mean summaries whose `diagnostics.converged` is
    false (an error otherwise).

The variances and the subjects' scales are fitted by EM, accelerated by
SQUAREM, on the objective recorded in the result's `trace`. See
[`GroupPosterior`](@ref StateSpaceDynamics.GroupPosterior) for what is returned.
"""
function fit_group(
    summaries,
    X=nothing;
    components=nothing,
    kernels=nothing,
    df::Real=4,
    sd_prior=nothing,
    reml::Bool=true,
    info_scale=nothing,
    tau=nothing,
    fit_tau::Bool=true,
    intervals::Bool=true,
    level::Real=0.95,
    subjects=nothing,
    covariates=nothing,
    allow_unconverged::Bool=false,
    max_iter::Int=500,
    tol::Real=1e-8,
)
    T = Float64
    df > 0 || throw(ArgumentError("df must be positive"))
    names, r, info, projected = _group_inputs(T, summaries, allow_unconverged)
    d, S = size(r)
    comps = _group_components(T, components, kernels, names)
    G = length(comps)
    blocks, gamma_names = _group_design(T, X, names, S, covariates)
    kappa = _info_scale(T, info_scale, comps, d)
    scale = inv.(sqrt.(kappa))
    if any(!=(1), kappa)
        for s in 1:S
            # `I → D I D` with the subject's own estimate `I⁺ r` kept.
            own = pinv(Symmetric(info[:, :, s]); rtol=1e-12) * r[:, s]
            info[:, :, s] .= scale .* view(info, :, :, s) .* scale'
            r[:, s] .= view(info, :, :, s) * own
        end
    end
    prior = sd_prior === nothing ? nothing : (T(sd_prior[1]), T(sd_prior[2]))
    chols = [Matrix(cholesky(Symmetric(c.kernel)).L) for c in comps]
    prob = _GroupProblem{T}(r, info, blocks, comps, chols, T(df), prior, reml)

    # A scale for the variances: the subjects' own sampling variances.
    diags = [info[j, j, s] for j in 1:d, s in 1:S]
    typical = any(>(0), diags) ? inv(mean(filter(>(0), diags))) : one(T)
    floor2 = T(_GROUP_TAU_FLOOR) * typical
    tau2 = tau === nothing ? fill(typical, G) : T.(tau) .^ 2 .* ones(T, G)
    if fit_tau
        tau2 .= max.(tau2, floor2)
    elseif any(iszero, tau2) && isfinite(df)
        throw(ArgumentError("a standard deviation held at 0 needs df = Inf"))
    end
    lambda = ones(T, S)
    free = fill(fit_tau, G)

    tau2, lambda, trace, converged, iterations = _group_solve(
        prob, tau2, lambda, free, floor2; max_iter, tol
    )
    converged || @warn("fit_group did not converge in $max_iter iterations")
    pass = _group_pass(prob, tau2, lambda)
    objective = pass.value + _group_extras(prob, tau2, lambda)

    tau_ml = sqrt.(tau2)
    if reml && fit_tau
        ml = _GroupProblem{T}(r, info, blocks, comps, chols, T(df), prior, false)
        ml2, _, _, ml_ok, _ = _group_solve(ml, tau2, lambda, free, floor2; max_iter, tol)
        ml_ok || @warn("fit_group: the maximum-likelihood variances did not converge")
        tau_ml = sqrt.(ml2)
    end
    interval = fill(T(NaN), G, 2)
    if intervals && fit_tau
        interval .=
            sqrt.(
                _tau_intervals(prob, tau2, lambda, objective, floor2, level; max_iter, tol)
            )
    end

    # γ: integrated (restricted) or estimated, with the inverse of its
    # information either way.
    Omega = pass.L * pass.L'
    subject_mean = Matrix{T}(undef, d, S)
    subject_cov = Array{T,3}(undef, d, d, S)
    refit_mean = fill(T(NaN), d, S)
    refit_cov = fill(T(NaN), d, d, S)
    loo_z = fill(T(NaN), d, S)
    share = Matrix{T}(undef, G, S)
    for s in 1:S
        Xs, t = blocks[s], pass.terms[s]
        B = I - t.Smat * view(info, :, :, s)
        subject_mean[:, s] .= t.Smat * view(r, :, s) + B * (Xs * pass.mu)
        cov = t.Smat + B * Xs * pass.Cg * Xs' * B'
        subject_cov[:, :, s] .= (cov .+ cov') ./ 2
        for (g, comp) in enumerate(comps)
            share[g, s] = mean(B[i, i] for i in comp.indices)
        end
        # γ without subject `s`.
        A_rest = Symmetric(pass.A - Xs' * t.W * Xs)
        # Identified by the others: judged on the scale of the full fit, so
        # that the units of a covariate do not matter.
        unit = inv.(sqrt.(diag(pass.A)))
        minimum(eigvals(Symmetric(unit .* A_rest .* unit'))) > sqrt(eps(T)) || continue
        C_rest = inv(cholesky(A_rest))
        centre = Xs * (C_rest * (pass.c - Xs' * t.u))
        spread = Xs * C_rest * Xs'
        refit_mean[:, s] .= centre
        refit_cov[:, :, s] .= Omega ./ lambda[s] .+ (spread .+ spread') ./ 2
        values = eigvals(Symmetric(info[:, :, s]))
        if minimum(values) > 1e-10 * maximum(values)
            F_s = cholesky(Symmetric(info[:, :, s]))
            own = F_s \ r[:, s]
            own_var = diag(inv(F_s))
            loo_z[:, s] .= (own .- centre) ./ sqrt.(diag(Omega) .+ diag(spread) .+ own_var)
        end
    end
    labels = subjects === nothing ? ["subject$s" for s in 1:S] : collect(String, subjects)
    length(labels) == S || throw(DimensionMismatch("subjects needs one label per summary"))
    settings = (; reml, sd_prior=prior, info_scale=kappa, level=T(level))
    return GroupPosterior{T}(
        names,
        labels,
        gamma_names,
        pass.mu,
        Matrix(pass.Cg),
        comps,
        sqrt.(tau2),
        tau_ml,
        interval,
        T(df),
        lambda,
        blocks,
        subject_mean,
        subject_cov,
        refit_mean,
        refit_cov,
        loo_z,
        share,
        objective,
        trace,
        converged,
        iterations,
        projected,
        settings,
    )
end

"""
    group_contrast(gp::GroupPosterior, C) -> (; estimate, covariance, se, z)

The contrasts `C γ` of a group fit (`C` a vector or a matrix with one row per
contrast, over `gp.gamma_names`), with their covariance, standard errors and
z-scores. The covariance is conditional on the fitted variances and scales.
"""
function group_contrast(gp::GroupPosterior{T}, C::AbstractVecOrMat) where {T<:Real}
    Cm = C isa AbstractVector ? reshape(collect(T, C), 1, :) : Matrix{T}(C)
    size(Cm, 2) == length(gp.gamma) ||
        throw(DimensionMismatch("a contrast needs one entry per group coefficient"))
    estimate = Cm * gp.gamma
    covariance = Cm * gp.gamma_cov * Cm'
    se = sqrt.(max.(diag(covariance), zero(T)))
    return (; estimate, covariance, se, z=estimate ./ se)
end
