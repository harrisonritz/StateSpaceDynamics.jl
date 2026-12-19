#=============================================================================
Group priors across fits (docs/dev/group-priors/PLAN.md §10): summaries of a
fitted kernel prior's weights for a group model, and given priors on them
(`set_given_prior!`, in `kernel_prior.jl`).

A loading `H` (`r × k`) with the prior `vec H ~ N(0, I_k ⊗ Σ(w))` and, given
the latents' moments, the Gaussian likelihood

    tr(H' rhs) − ½ tr(H' A1 H Sxx_c)        A1 = Φ'R⁻¹Φ,  rhs = Φ'R⁻¹ Syx_c

(the emission's intercept and inputs profiled out, `_loading_statistics`).
In the eigenbasis of `Sxx_c = Q diag(μ) Q'` the columns of `H Q` are
independent: column `j` has the natural parameter `η_j = (rhs Q)_j` and the
precision `μ_j A1`. Integrating `H` out gives the type-II log-likelihood of
the weights,

    ℓ(w) = Σ_j [ −½ log|I + μ_j L'A1 L| + ½ η_j'(μ_j A1 + Σ⁻¹)⁻¹ η_j ]

with `Σ(w) = L L'`. With `L'A1 L = P diag(λ) P'` and `G = L⁻ᵀ P` (so that
`G'Σ G = I` and `A1 = G diag(λ) G'`), `g_lj = μ_j λ_l / (1 + μ_j λ_l)` and
`D_i = G' ∂_iΣ G`:

    score_i = ½ [ tr(U' ∂_iΣ U) − Σ_l (Σ_j g_lj) D_i[l, l] ],   U = Σ⁻¹ Ĥ
    I_im    = ½ Σ_{l,l'} (g g')_{l l'} D_i[l, l'] D_m[l, l']

`Ĥ` the posterior mean of the rotated columns. `I` is the expected (Fisher)
information of the marginal. As every `μ_j → ∞` it tends to `k` times the
per-draw information `_kernel_information`, the curvature the weights' own fit
uses, which treats `H` as observed.
=============================================================================#

"""
    WeightSummary{T}

A summary of what one fit's data say about some weights of its
[`KernelPrior`](@ref), for a group model: the score and the expected
information of the type-II log-likelihood of the weights (the loading
integrated out given the latents' moments), at the weights the prior holds,
with the prior's other weights profiled out. Built by
[`weight_summary`](@ref).

# Fields
- `prior`: the prior summarised (a reference, not a copy).
- `pooled`: the positions, in the prior's weight vector, of the summarised
  weights.
- `profiled`: the positions of the others, profiled out under the prior's own
  Gaussian on them.
- `labels`: the summarised weights' [`WeightLabel`](@ref)s.
- `theta`: the summarised weights, on their unconstrained scale (after any
  [`offset_summary`](@ref)).
- `score`, `information`: the slope and the expected information at `theta`.
- `natural`: `information * theta + score`, the linear coefficient of the
  quadratic `natural' θ − ½ θ' information θ` that stands in for the
  log-likelihood. It holds no prior on the summarised weights, so it can be
  pooled with other subjects' without counting any prior twice.
- `weights`: every weight of the prior at the summary, in the prior's own
  coordinates (no offset); [`weight_loglik`](@ref) and
  [`weight_profile`](@ref) work in these.
- `A1`, `eta`, `mu`: the data the log-likelihood is evaluated from (see the
  file header): `Φ'R⁻¹Φ`, the natural parameters of the rotated columns, and
  their precision multipliers (the eigenvalues of `Sxx_c` kept).
"""
struct WeightSummary{T<:Real,P<:KernelPrior{T}}
    prior::P
    pooled::Vector{Int}
    profiled::Vector{Int}
    labels::Vector{WeightLabel}
    theta::Vector{T}
    score::Vector{T}
    information::Matrix{T}
    natural::Vector{T}
    weights::Vector{T}
    A1::Matrix{T}
    eta::Matrix{T}
    mu::Vector{T}
end

function Base.show(io::IO, ws::WeightSummary)
    return print(
        io,
        "WeightSummary(",
        length(ws.pooled),
        " weights, ",
        length(ws.profiled),
        " profiled, ",
        length(ws.mu),
        " columns)",
    )
end

# ----------------------------------------------------------------------------
# The type-II log-likelihood and its derivatives
# ----------------------------------------------------------------------------

#= The simultaneous diagonalisation of `Σ(w)` and `A1`: the factor `L` of `Σ`,
`λ` and `P` of `L'A1L`, `G = L⁻ᵀP`, and `E = P'L'η` (the columns' natural
parameters in that basis). `nothing` where `Σ` is not positive definite. =#
function _weight_basis(
    prior::KernelPrior{T}, w::AbstractVector{T}, A1::Matrix{T}, eta::Matrix{T}
) where {T<:Real}
    F = _kernel_cholesky(prior, Vector{T}(w))
    F === nothing && return nothing
    L = F.L
    M = Matrix(L' * A1 * L)
    λ, P = eigen(Symmetric((M .+ M') ./ 2))
    λ .= max.(λ, zero(T))
    G = Matrix(UpperTriangular(L') \ P)
    E = P' * (L' * eta)
    return (; F, λ, P, G, E)
end

# ℓ from the basis: Σ_j Σ_l [−½ log(1 + μ_j λ_l) + ½ E_lj² / (1 + μ_j λ_l)].
function _weight_loglik_value(λ::Vector{T}, E::Matrix{T}, mu::Vector{T}) where {T<:Real}
    total = zero(T)
    for (j, m) in enumerate(mu), (l, v) in enumerate(λ)
        s = m * v
        total += (-log1p(s) + E[l, j]^2 / (1 + s)) / 2
    end
    return total
end

#= The value, score and expected information of ℓ at `w`, over every weight
of the prior. The information forms every derivative in the basis, so it takes
`n_weights × r²` memory, as `_kernel_information` does. =#
function _weight_terms(
    prior::KernelPrior{T}, w::Vector{T}, A1::Matrix{T}, eta::Matrix{T}, mu::Vector{T}
) where {T<:Real}
    basis = _weight_basis(prior, w, A1, eta)
    basis === nothing &&
        throw(ArgumentError("the kernels' covariance is not positive definite"))
    (; λ, G, E) = basis
    r, nw = prior.dim, length(w)
    value = _weight_loglik_value(λ, E, mu)
    g = (mu' .* λ) ./ (one(T) .+ mu' .* λ)               # g_lj, r × k
    U = G * (E ./ (one(T) .+ λ .* mu'))                   # Σ⁻¹ Ĥ, r × k
    UU = U * U'
    wbar = vec(sum(g; dims=2))
    D = _kernel_derivatives(prior, w)                     # ∂_iΣ, r × r × nw
    score = zeros(T, nw)
    for i in 1:nw
        score[i] = dot(view(D, :, :, i), UU) / 2
    end
    # G' ∂_iΣ G for every weight at once, as `_projected_information` forms its blocks
    Y = G' * reshape(D, r, r * nw)
    Yt = permutedims(reshape(Y, r, r, nw), (2, 1, 3))
    X = reshape(G' * reshape(Yt, r, r * nw), r, r, nw)
    for i in 1:nw
        score[i] -= dot(wbar, diag(view(X, :, :, i))) / 2
    end
    weight = vec(sqrt.(g * g'))
    information = _gram(reshape(X, r * r, nw) .* weight) ./ 2
    return value, score, information
end

# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------

# The positions `pooled` names: every weight, given positions, or types.
_pooled_rows(prior::KernelPrior, ::Nothing) = collect(1:length(prior.labels))
function _pooled_rows(prior::KernelPrior, pooled::AbstractVector{<:Integer})
    nw = length(prior.labels)
    rows = sort!(unique(Int.(pooled)))
    isempty(rows) && throw(ArgumentError("pooled names no weight"))
    all(i -> 1 <= i <= nw, rows) ||
        throw(ArgumentError("pooled positions must be in 1:$nw"))
    return rows
end
function _pooled_rows(prior::KernelPrior, pooled)
    types = Set{Symbol}(Symbol(t) for t in pooled)
    present = Set(l.type for l in prior.labels)
    for type in types
        type in present ||
            throw(ArgumentError("the prior has no weight of the type :$type"))
    end
    rows = findall(l -> l.type in types, prior.labels)
    isempty(rows) && throw(ArgumentError("pooled names no weight"))
    return rows
end

"""
    weight_summary(prior, A1, rhs, Sxx_c; pooled=nothing) -> WeightSummary
    weight_summary(lds, y; ux0=nothing, ux=nothing, uy=nothing, pooled=nothing)

Summarise what one fit's data say about some weights of a loading's
[`KernelPrior`](@ref), for a group model (docs/dev/group-priors/PLAN.md §10).

The summary is the score and the expected information of the type-II
log-likelihood of the weights: the loading `H` (`vec H ~ N(0, I ⊗ Σ(w))`)
integrated out exactly given the latents' moments, with the likelihood
`tr(H' rhs) − ½ tr(H' A1 H Sxx_c)` (`A1 = Φ'R⁻¹Φ`, `rhs = Φ'R⁻¹ Syx_c`, the
emission's intercept and inputs profiled out). It is taken at the weights the
prior holds, which must have been fitted. Columns of `Sxx_c`'s eigenbasis with
an eigenvalue below round-off carry no likelihood and are left out.

This differs from the curvature the weights' own fit uses (`k` draws from
`N(0, Σ)`, the loading treated as observed) where `Σ(w)` is of the order of
the loading's posterior variance. It leaves out what the latents' own
uncertainty costs (the observed tier of the plan).

`pooled` chooses the summarised weights: `nothing` (all of them), their
positions in the prior's weight vector, or a collection of weight types
(`Symbol`s, `prior.labels[i].type`). The others are profiled out under the
prior's own Gaussian on them (their trees', or a given prior): with `Λ` that
Gaussian's precision and `g_o` the slope of the log-likelihood plus log prior
in the others,

    information = I_pp − I_po (I_oo + Λ_oo)⁻¹ I_op
    score       = a_p − I_po (I_oo + Λ_oo)⁻¹ g_o

The second method runs one E-step of a fitted LDS whose emission is a
[`ConstrainedKernelGaussianObservationModel`](@ref) or
[`KernelGaussianObservationModel`](@ref), on the model as fitted (the moments
the weights' M-step sees, the loading's uncertainty included), and summarises
its prior from those moments. A masked loading (`H_mask`) is not supported.

See [`WeightSummary`](@ref), [`weight_loglik`](@ref),
[`weight_profile`](@ref) and [`offset_summary`](@ref).
"""
function weight_summary(
    prior::KernelPrior{T},
    A1::AbstractMatrix{<:Real},
    rhs::AbstractMatrix{<:Real},
    Sxx_c::AbstractMatrix{<:Real};
    pooled=nothing,
) where {T<:Real}
    r = prior.dim
    size(A1) == (r, r) || throw(DimensionMismatch("A1 must be $r × $r; got $(size(A1))"))
    size(rhs, 1) == r ||
        throw(DimensionMismatch("rhs must have $r rows; got $(size(rhs, 1))"))
    k = size(rhs, 2)
    size(Sxx_c) == (k, k) ||
        throw(DimensionMismatch("Sxx_c must be $k × $k; got $(size(Sxx_c))"))
    all(isfinite, A1) && all(isfinite, rhs) && all(isfinite, Sxx_c) ||
        throw(ArgumentError("the statistics must be finite"))
    (prior.initialized && all(isfinite, prior.weights)) ||
        throw(ArgumentError("the prior's weights have not been fitted"))
    rows = _pooled_rows(prior, pooled)
    others = setdiff(1:length(prior.labels), rows)

    A1s = Matrix{T}(Symmetric((A1 .+ A1') ./ 2))
    μall, Q = eigen(Symmetric(Matrix{T}((Sxx_c .+ Sxx_c') ./ 2)))
    keep = μall .> k * eps(T) * max(maximum(μall; init=zero(T)), floatmin(T))
    mu = μall[keep]
    eta = Matrix{T}(rhs * Q[:, keep])
    w = copy(prior.weights)

    _, a, I = _weight_terms(prior, w, A1s, eta, mu)
    score, information = if isempty(others)
        a[rows], I[rows, rows]
    else
        μw, Λw = _weight_prior(prior)
        g_o = a[others] .- (Λw * (w .- μw))[others]
        F = cholesky(Symmetric(I[others, others] .+ Λw[others, others]))
        cross = I[rows, others]
        a[rows] .- cross * (F \ g_o), I[rows, rows] .- cross * (F \ cross')
    end
    information = Matrix(Symmetric((information .+ information') ./ 2))
    theta = w[rows]
    return WeightSummary{T,typeof(prior)}(
        prior,
        rows,
        collect(others),
        prior.labels[rows],
        theta,
        score,
        information,
        information * theta .+ score,
        w,
        A1s,
        eta,
        mu,
    )
end

function weight_summary(
    lds::LinearDynamicalSystem{T,S,O},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    pooled=nothing,
) where {T<:Real,S<:GaussianStateModel{T},O<:StructuredGaussianObservationModel{T}}
    om = lds.obs_model
    om.prior === nothing &&
        throw(ArgumentError("the emission has no kernel prior on its loading"))
    om.H_mask === nothing ||
        throw(ArgumentError("a masked loading (H_mask) is not supported"))
    data = Data(lds, y; ux0=ux0, ux=ux, uy=uy)
    suf, _, _ = _estep_once(lds, data)
    _, Sxx_c, Sxy_c = _loading_statistics(lds, suf)
    A1, weighted = _basis_precision(om)
    return weight_summary(om.prior, A1, weighted * Sxy_c', Sxx_c; pooled)
end

"""
    weight_loglik(ws::WeightSummary, w) -> Real

The type-II log-likelihood of the weights at `w` (every weight of the
summary's prior, unconstrained, in the prior's own coordinates), from the
statistics the summary was taken from, up to a constant that does not depend
on `w`. `-Inf` where `Σ(w)` is not positive definite.
"""
function weight_loglik(ws::WeightSummary{T}, w::AbstractVector{<:Real}) where {T<:Real}
    length(w) == length(ws.weights) ||
        throw(DimensionMismatch("need $(length(ws.weights)) weights; got $(length(w))"))
    all(isfinite, w) || return T(-Inf)
    basis = _weight_basis(ws.prior, Vector{T}(w), ws.A1, ws.eta)
    basis === nothing && return T(-Inf)
    return _weight_loglik_value(basis.λ, basis.E, ws.mu)
end

"""
    weight_profile(ws::WeightSummary, i, grid) -> Vector

[`weight_loglik`](@ref) along the weight at position `i` of the prior's
weight vector, over the values in `grid` (unconstrained, in the prior's own
coordinates), the other weights held where the summary was taken. For the
weights a quadratic describes badly, such as those of parcels the data barely
see, whose likelihood levels off as the weight falls.
"""
function weight_profile(
    ws::WeightSummary{T}, i::Integer, grid::AbstractVector{<:Real}
) where {T<:Real}
    1 <= i <= length(ws.weights) ||
        throw(ArgumentError("the weight position must be in 1:$(length(ws.weights))"))
    w = copy(ws.weights)
    return map(grid) do value
        w[i] = value
        return weight_loglik(ws, w)
    end
end

"""
    offset_summary(ws::WeightSummary, offset) -> WeightSummary

The summary for the shifted weights `θ + offset` (one entry per summarised
weight): `theta + offset`, the same score and information, and
`natural + information * offset`, so the quadratic it stands for is the same
function of the shifted coordinates. For example the log of each parcel's
depth profile, which turns a subject's parcel scales into physical
log-variances that mean the same thing across subjects.
[`weight_loglik`](@ref) and [`weight_profile`](@ref) stay in the prior's own
coordinates.
"""
function offset_summary(
    ws::WeightSummary{T,P}, offset::AbstractVector{<:Real}
) where {T<:Real,P}
    length(offset) == length(ws.theta) ||
        throw(DimensionMismatch("need $(length(ws.theta)) offsets; got $(length(offset))"))
    all(isfinite, offset) || throw(ArgumentError("the offsets must be finite"))
    o = Vector{T}(offset)
    return WeightSummary{T,P}(
        ws.prior,
        ws.pooled,
        ws.profiled,
        ws.labels,
        ws.theta .+ o,
        copy(ws.score),
        copy(ws.information),
        ws.natural .+ ws.information * o,
        ws.weights,
        ws.A1,
        ws.eta,
        ws.mu,
    )
end
