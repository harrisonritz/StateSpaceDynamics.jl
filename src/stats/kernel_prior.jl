#=============================================================================
Kernel priors: a covariance built from weighted kernels, the hyperprior on the
weights, and their fit by variational Laplace.

    Σ(w) = Σ_g exp(w_g) Z_g  +  structure(w)                  (r × r)
    w ~ N(μ(η), Λ(η)⁻¹)                                       (kernel_hierarchy.jl)

Given the second moment `S` of `n` draws from `N(0, Σ)`, the weights are the
MAP of `−n/2 [log|Σ| + tr(Σ⁻¹S)] − ½ (w − μ)'Λ(w − μ)`, their Laplace
covariance is `(n I(w) + Λ)⁻¹` with `I` the Fisher information per draw, and
the trees `η` are updated from that posterior.

The LDS emission classes that use it are in `lds/kernel_observations.jl`;
nothing here knows about a state-space model.
=============================================================================#

"""
    AbstractKernelStructure{T}

A part of a [`KernelPrior`](@ref)'s covariance that is not linear in its
weights (see [`ScaleCorrelation`](@ref)). **Internal** interface, for a
structure `s` with weights `w` (a view of the prior's weight vector):

- `_structure_dim(s)`: the size `r` of the covariance;
- `_structure_labels(s)`: one [`WeightLabel`](@ref) per weight;
- `_structure_traces(s)`: per weight, the trace of the kernel it scales (`NaN`
  for a correlation weight);
- `_structure_start(s, logscale)`: starting weights, the variance weights at
  `logscale`;
- `_structure_values(s, w)`: the weights on their natural scale;
- `_add_covariance!(Σ, s, w)`: add the structure's covariance to `Σ`;
- `_add_gradient!(g, s, w, G)`: add `tr(G ∂Σ/∂w_i)` to `g[i]`, `G` symmetric;
- `_derivatives!(D, s, w)`: write `∂Σ/∂w_i` into `D[:, :, i]`.
"""
abstract type AbstractKernelStructure{T<:Real} end

function _structure_dim end
function _structure_labels end
function _structure_traces end
function _structure_start end
function _structure_values end
function _add_covariance! end
function _add_gradient! end
function _derivatives! end

# Eigenvalues below this fraction of the largest are round-off.
_kernel_rank_tol(::Type{T}, r::Int) where {T<:Real} = r * eps(T)

"""
    Kernel(K; name, type=:kernel, group=nothing, unit=name, factor=false,
           prior_mean=nothing, prior_sd=nothing)

One kernel of a [`KernelPrior`](@ref): a symmetric positive semidefinite
`r × r` matrix `K`, or with `factor=true` an `r × m` factor `F` of `K = F F'`
(a low-rank kernel by its columns). Either way the kernel is stored as a factor
of its numerical rank.

The labels say how its weight is pooled:

- `name`: unique within its `type`;
- `type`: kernels of one type share a hyperprior (see [`KernelPrior`](@ref));
- `group`: the node the weight hangs from when its type is `:nested`;
- `unit`: matches this kernel with those of other types when the types are
  declared correlated (default: its name).

`prior_mean` and `prior_sd` set this kernel's own Gaussian prior on its log
weight, for a `:flat` type; they override the prior's defaults.
"""
struct Kernel{T<:Real}
    name::String
    type::Symbol
    group::Union{Nothing,String}
    unit::String
    factor::Matrix{T}
    prior_mean::Union{Nothing,T}
    prior_sd::Union{Nothing,T}
end

function Kernel(
    K::AbstractMatrix{<:Real};
    name,
    type::Symbol=:kernel,
    group=nothing,
    unit=name,
    factor::Bool=false,
    prior_mean::Union{Nothing,Real}=nothing,
    prior_sd::Union{Nothing,Real}=nothing,
)
    T = float(eltype(K))
    label = string(type, ":", name)
    all(isfinite, K) || throw(ArgumentError("the kernel $label has non-finite entries"))
    F = factor ? _compress_factor(Matrix{T}(K), label) : _psd_factor(Matrix{T}(K), label)
    sum(abs2, F) > 0 || throw(ArgumentError("the kernel $label is zero"))
    if prior_sd !== nothing && !(isfinite(prior_sd) && prior_sd > 0)
        throw(ArgumentError("prior_sd of the kernel $label must be positive and finite"))
    end
    if prior_mean !== nothing && !isfinite(prior_mean)
        throw(ArgumentError("prior_mean of the kernel $label must be finite"))
    end
    return Kernel{T}(
        string(name),
        type,
        group === nothing ? nothing : string(group),
        string(unit),
        F,
        prior_mean === nothing ? nothing : T(prior_mean),
        prior_sd === nothing ? nothing : T(prior_sd),
    )
end

# A factor of a symmetric PSD matrix, with as many columns as its numerical rank.
function _psd_factor(K::Matrix{T}, label::AbstractString) where {T<:Real}
    size(K, 1) == size(K, 2) || throw(
        ArgumentError(
            "the kernel $label must be square (or a factor, with factor=true); got " *
            "$(size(K))",
        ),
    )
    scale = max(maximum(abs, K), floatmin(T))
    norm(K - K') <= sqrt(eps(T)) * scale * size(K, 1) ||
        throw(ArgumentError("the kernel $label is not symmetric"))
    values, vectors = eigen(Symmetric((K + K') / 2))
    top = max(values[end], zero(T))
    values[1] >= -sqrt(eps(T)) * max(top, floatmin(T)) ||
        throw(ArgumentError("the kernel $label is not positive semidefinite"))
    keep = values .> _kernel_rank_tol(T, size(K, 1)) * top
    return vectors[:, keep] .* sqrt.(values[keep])'
end

# A factor with more columns than rows is replaced by one of its kernel's rank.
function _compress_factor(F::Matrix{T}, label::AbstractString) where {T<:Real}
    size(F, 2) >= 1 ||
        throw(ArgumentError("the factor of the kernel $label has no columns"))
    size(F, 2) <= size(F, 1) && return F
    return _psd_factor(F * F', label)
end

"""
    KernelPrior(kernels; structure=nothing, levels=:flat, correlated=(),
                prior_sd=1.0, prior_mean=nothing, sd_prior=(0.5, 4.0),
                root_sd=3.0, lkj_eta=2.0, unit_structure=nothing, weights=nothing,
                type_sd_prior=Dict(), type_root_sd=Dict(), df=Inf)

A zero-mean Gaussian prior whose `r × r` covariance is a weighted sum of
[`Kernel`](@ref)s, `Σ = Σ_g θ_g Z_g`, plus an optional `structure` (a
[`ScaleCorrelation`](@ref)), with a hyperprior on the weights. The weights are
held on an unconstrained scale, `w = log θ` for a variance weight.

# The hyperprior

Every weight belongs to a `type`. `levels` gives each type's model (one symbol
for all types, or a `NamedTuple` / `Dict` by type; a type left out is `:flat`):

- `:flat`: `w_g ~ N(m_g, s_g²)`, fixed. `prior_mean` gives `m` (a number, or by
  type; `nothing`, the default, is the empirical centre `log(tr S / tr Z_g)`,
  the weight at which the kernel alone carries the power of the first second
  moment the prior is fitted to) and `prior_sd` gives `s`; a kernel's own
  `prior_mean` / `prior_sd` override both.
- `:hierarchical`: `w_g ~ N(μ, τ²)` with `μ` and `τ` fitted,
  `μ ~ N(m₀, root_sd²)`.
- `:nested`: `w_g ~ N(μ_group, τ²)`, `μ_group ~ N(m, s²)`,
  `m ~ N(m₀, root_sd²)`, all fitted; needs each kernel's `group`.

`m₀` is `prior_mean` for the type, or by default the weight at which the type's
kernels together carry the power. Each fitted variance has a
scaled-inverse-χ² hyperprior `sd_prior = (s₀, ν₀)`, entering as `ν₀`
pseudo-observations of `s₀²`; `nothing` for either `sd_prior` or `root_sd`
removes that hyperprior (plain empirical Bayes, which lets a level with few
members collapse).

`correlated` is a collection of tuples of types, e.g. `[(:scale, :coherence)]`.
The weights of one `unit` across those types then share a multivariate normal
about their node, with a fitted covariance whose correlation has an
`LKJ(lkj_eta)` prior. The types of a set need the same `levels`
(`:hierarchical` or `:nested`); kernels of a unit that is missing from one of
them keep their type's marginal prior.

# Unit kernels and covariates

`unit_structure` adds group-level structure across the units of fitted
(`:hierarchical` / `:nested`) types. With `η` the `U × d` weights of a tree's
units (`d` its correlated types),

    η = Z μ + X B + E,   Cov(E) = K_w ⊗ Ω,   K_w = w₀ I + Σ_k w_k K_k,

`Z` each unit's node, `(w₀, w₁, …) = softmax(0, z₁, …)` with
`z_k ~ N(0, kernel_sd²)`, and `X` covariates centred and scaled to unit SD over
the tree's units, with ML slopes `B`. It is a `NamedTuple` with any of

- `kernels`: unit kernel name → `(unit_names, K)`, `K` a `(n_widths, U₀, U₀)`
  grid of widths (or one `U₀ × U₀`), symmetric PSD with unit diagonal. A
  kernel starts at its middle width (`n_widths ÷ 2 + 1`) and `z = 0`; each
  tree update picks the width with the best fit at the current weights;
- `kernel_types`: kernel name → the types it applies to;
- `covariates`: covariate name → `(unit_names, values)`, raw;
- `covariate_types`: covariate name → the types whose mean it enters (the
  slopes of the other types of a correlated set stay zero);
- `kernel_sd` (default 2).

Names are a `Dict` (sorted by name) or an ordered collection of pairs. Units
match by name; a unit a kernel does not name gets an identity row, a unit
without a covariate value raises, except `"none"`, which gets zero after the
covariate is centred and scaled over the units with a value. The types of a correlated set need the same kernels. Leftover weights
of a correlated set keep their marginal prior.

`df` (one number, or one per type) makes the trees of `:hierarchical` and
`:nested` types Student t at the leaves: a unit's weights `η_u ~ t_ν(μ, Ω)`,
`ν = df` (`Inf`, the default: Gaussian), so a few units may stand far from the
rest without widening the prior of all of them (with unit kernels, on the
nugget alone; see the file header of `kernel_hierarchy.jl`).

`type_sd_prior` and `type_root_sd` (`Dict`s by type) override `sd_prior` and
`root_sd` for the trees of those types (an informative spread for a
`SpectralCorrelationFamily`'s per-unit range, say). A weight with the
link `:identity` (a spectral parameter) needs its `prior_mean` by type, and its
`prior_sd` when its type is `:flat`.

`weights` (unconstrained, one per weight, kernels first) sets the starting
weights; by default every variance weight starts where the kernels together
carry the power.

The fitted state is on the prior: `weights`, `weights_cov` (the Laplace
covariance) and the trees. See [`fit_kernel_weights!`](@ref),
[`kernel_weights`](@ref), [`kernel_covariance`](@ref).

[`set_given_prior!`](@ref) replaces the tree prior of a type's weights by a
fixed Gaussian, for example a group's prior for one subject's fit.
"""
mutable struct KernelPrior{T<:Real,S<:Union{Nothing,AbstractKernelStructure{T}}}
    const dim::Int
    const kernels::Vector{Kernel{T}}
    const structure::S
    const labels::Vector{WeightLabel}
    const U::Matrix{T}              # the kernels' factors, side by side
    const owner::Vector{Int}        # the kernel of each column of U
    const cols::Vector{UnitRange{Int}}
    const traces::Vector{T}         # tr Z of each variance weight, NaN otherwise
    const trees::Vector{WeightTree{T}}
    weights::Vector{T}
    weights_cov::Matrix{T}
    initialized::Bool
    # given Gaussian priors on the weights of some types, in place of their
    # trees' (`set_given_prior!`): type => (centre, precision)
    const given::Dict{Symbol,Tuple{Vector{T},Matrix{T}}}
end

_by_type(value, ::Symbol, default) = value === nothing ? default : value
function _by_type(value::Union{NamedTuple,AbstractDict}, type::Symbol, default)
    return haskey(value, type) ? value[type] : default
end

function KernelPrior(
    kernels::AbstractVector{<:Kernel};
    structure::Union{Nothing,AbstractKernelStructure}=nothing,
    levels::Union{Symbol,NamedTuple,AbstractDict}=:flat,
    correlated=(),
    prior_sd::Union{Real,NamedTuple,AbstractDict}=1.0,
    prior_mean::Union{Nothing,Real,NamedTuple,AbstractDict}=nothing,
    sd_prior::Union{Nothing,Tuple{Real,Real}}=(0.5, 4.0),
    root_sd::Union{Nothing,Real}=3.0,
    lkj_eta::Real=2.0,
    unit_structure=nothing,
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
    type_sd_prior::AbstractDict=Dict{Symbol,Any}(),
    type_root_sd::AbstractDict=Dict{Symbol,Any}(),
    df::Union{Real,NamedTuple,AbstractDict}=Inf,
)
    T, r = if !isempty(kernels)
        eltype(first(kernels).factor), size(first(kernels).factor, 1)
    elseif structure !== nothing
        _prior_eltype(kernels, structure), _structure_dim(structure)
    else
        throw(ArgumentError("a KernelPrior needs at least one kernel or a structure"))
    end
    kernels = convert(Vector{Kernel{T}}, collect(kernels))
    for kernel in kernels
        size(kernel.factor, 1) == r || throw(
            DimensionMismatch(
                "the kernel $(kernel.type):$(kernel.name) has $(size(kernel.factor, 1)) " *
                "rows; the others have $r",
            ),
        )
    end
    if structure !== nothing && _structure_dim(structure) != r
        throw(
            DimensionMismatch(
                "the structure has $(_structure_dim(structure)) rows; the kernels have $r"
            ),
        )
    end
    if sd_prior !== nothing && !(all(isfinite, sd_prior) && all(>(0), sd_prior))
        throw(
            ArgumentError(
                "sd_prior must be a pair (s₀, ν₀) of positive numbers, or nothing"
            ),
        )
    end
    if root_sd !== nothing && !(isfinite(root_sd) && root_sd > 0)
        throw(ArgumentError("root_sd must be positive and finite, or nothing"))
    end
    lkj_eta > 0 || throw(ArgumentError("lkj_eta must be positive"))

    labels = [WeightLabel(k.name, k.type, k.group, k.unit, :log) for k in kernels]
    traces = T[sum(abs2, k.factor) for k in kernels]
    if structure !== nothing
        append!(labels, _structure_labels(structure))
        append!(traces, _structure_traces(structure))
    end
    types = unique(label.type for label in labels)
    depth = if levels isa Symbol
        Dict(type => _level_count(levels) for type in types)
    else
        Dict{Symbol,Int}(Symbol(k) => _level_count(v) for (k, v) in pairs(levels))
    end
    trees = _build_trees(
        T,
        labels,
        depth,
        correlated;
        sd_prior=sd_prior === nothing ? nothing : (T(sd_prior[1]), T(sd_prior[2])),
        root_sd=root_sd === nothing ? nothing : T(root_sd),
        lkj_eta=T(lkj_eta),
        type_sd_prior=Dict{Symbol,Union{Nothing,Tuple{T,T}}}(
            Symbol(k) => (v === nothing ? nothing : (T(v[1]), T(v[2]))) for
            (k, v) in pairs(type_sd_prior)
        ),
        type_root_sd=Dict{Symbol,Union{Nothing,T}}(
            Symbol(k) => (v === nothing ? nothing : T(v)) for (k, v) in pairs(type_root_sd)
        ),
        type_df=if df isa Real
            Dict{Symbol,T}(type => T(df) for type in types if get(depth, type, 0) > 0)
        else
            Dict{Symbol,T}(Symbol(k) => T(v) for (k, v) in pairs(df))
        end,
    )
    _attach_unit_structure!(trees, labels, unit_structure)
    for spec in (prior_sd, prior_mean)
        spec isa Union{NamedTuple,AbstractDict} || continue
        for type in keys(spec)
            Symbol(type) in types || throw(
                ArgumentError("a prior is given for the type :$type, which no kernel has"),
            )
        end
    end
    _set_tree_priors!(trees, labels, kernels, prior_mean, prior_sd)

    widths = [size(k.factor, 2) for k in kernels]
    stops = cumsum(widths)
    cols = [(stop - width + 1):stop for (stop, width) in zip(stops, widths)]
    U = isempty(kernels) ? zeros(T, r, 0) : reduce(hcat, [k.factor for k in kernels])
    owner = reduce(vcat, (fill(g, w) for (g, w) in enumerate(widths)); init=Int[])
    nw = length(labels)
    w = fill(T(NaN), nw)
    initialized = false
    if weights !== nothing
        length(weights) == nw ||
            throw(DimensionMismatch("weights needs $nw values; got $(length(weights))"))
        all(isfinite, weights) || throw(ArgumentError("weights must be finite"))
        w .= weights
    end
    return KernelPrior{T,typeof(structure)}(
        r,
        kernels,
        structure,
        labels,
        U,
        owner,
        cols,
        traces,
        trees,
        w,
        fill(T(NaN), nw, nw),
        initialized,
        Dict{Symbol,Tuple{Vector{T},Matrix{T}}}(),
    )
end

_prior_eltype(kernels, ::Nothing) = eltype(first(kernels).factor)
_prior_eltype(kernels, ::AbstractKernelStructure{T}) where {T} = T

# Logits start, and are centred by default, where a correlation weight is this.
const _START_RHO = 0.1
# The default SD of a flat prior on a logit.
const _LOGIT_SD = 2.0

# Write the given centres and SDs into the trees; NaN marks an empirical centre,
# resolved against the first second moment (`_initialize_prior!`).
function _set_tree_priors!(
    trees::Vector{WeightTree{T}},
    labels::Vector{WeightLabel},
    kernels::Vector{Kernel{T}},
    prior_mean,
    prior_sd,
) where {T<:Real}
    for tree in trees
        if tree.levels == 0
            type = tree.types[1]
            for (u, i) in enumerate(view(tree.idx, :, 1))
                default_sd = labels[i].link === :log ? one(T) : T(_LOGIT_SD)
                sd = prior_sd isa Real && labels[i].link === :log ? prior_sd : default_sd
                sd = _by_type(prior_sd isa Real ? nothing : prior_sd, type, sd)
                mean = prior_mean isa Real && labels[i].link === :log ? prior_mean : NaN
                mean = _by_type(prior_mean isa Real ? nothing : prior_mean, type, mean)
                if i <= length(kernels)
                    kernels[i].prior_sd === nothing || (sd = kernels[i].prior_sd)
                    kernels[i].prior_mean === nothing || (mean = kernels[i].prior_mean)
                end
                isfinite(sd) && sd > 0 ||
                    throw(ArgumentError("prior_sd must be positive and finite"))
                tree.sd[u] = sd
                tree.centre[u] = mean
            end
        else
            for (j, type) in enumerate(tree.types)
                rows = findall(l -> l.type === type, labels)
                for i in rows
                    i <= length(kernels) || continue
                    (
                        kernels[i].prior_sd === nothing && kernels[i].prior_mean === nothing
                    ) || throw(
                        ArgumentError(
                            "the kernel $(_label_text(labels[i])) has a prior of its " *
                            "own, but its type is not :flat",
                        ),
                    )
                end
                link = labels[first(rows)].link
                mean = prior_mean isa Real && link === :log ? prior_mean : NaN
                mean = _by_type(prior_mean isa Real ? nothing : prior_mean, type, mean)
                tree.root_centre[j] = mean
            end
        end
    end
    return trees
end

_logit(p::Real) = log(p) - log1p(-p)

"""
    _initialize_prior!(prior, S)

Resolve what the prior takes from the first second moment `S` it is fitted to:
the empirical centres left open, the trees' starting state, and the starting
weights unless given. Done once; later fits keep them, so that the fitted
objective is that of one fixed model.
"""
function _initialize_prior!(prior::KernelPrior{T}, S::AbstractMatrix{T}) where {T<:Real}
    power = tr(S)
    power > 0 || throw(ArgumentError("the second moment has no power"))
    labels, traces = prior.labels, prior.traces
    is_log = [label.link === :log for label in labels]
    total = sum(traces[is_log]; init=zero(T))
    start = total > 0 ? log(power / total) : zero(T)
    for tree in prior.trees
        if tree.levels == 0
            for (u, i) in enumerate(view(tree.idx, :, 1))
                isnan(tree.centre[u]) || continue
                labels[i].link === :identity && throw(
                    ArgumentError(
                        "the weight $(_label_text(labels[i])) (link :identity) needs " *
                        "its prior_mean by type",
                    ),
                )
                tree.centre[u] = is_log[i] ? log(power / traces[i]) : T(_logit(_START_RHO))
            end
        else
            for (j, type) in enumerate(tree.types)
                if isnan(tree.root_centre[j])
                    rows = findall(l -> l.type === type, labels)
                    labels[first(rows)].link === :identity && throw(
                        ArgumentError(
                            "the type :$type (link :identity) needs its prior_mean"
                        ),
                    )
                    tree.root_centre[j] = if is_log[first(rows)]
                        log(power / sum(traces[rows]))
                    else
                        T(_logit(_START_RHO))
                    end
                end
                tree.root[j] = tree.root_centre[j]
                tree.node_mean[:, j] .= tree.root_centre[j]
            end
        end
    end
    if any(isnan, prior.weights)
        ng = length(prior.kernels)
        prior.weights[1:ng] .= start
        s = prior.structure
        s === nothing || (prior.weights[(ng + 1):end] .= _structure_start(s, start))
    end
    prior.initialized = true
    _kernel_cholesky(prior, prior.weights) === nothing && throw(
        ArgumentError(
            "the kernels' covariance is not positive definite at the starting weights: " *
            "together the kernels must span all $(prior.dim) dimensions (add a " *
            "full-rank kernel, such as the identity, or reduce the basis)",
        ),
    )
    return prior
end

# ----------------------------------------------------------------------------
# Covariance, gradient and information
# ----------------------------------------------------------------------------

function _structure_weights(prior::KernelPrior, w::AbstractVector)
    return view(w, (length(prior.kernels) + 1):length(w))
end

"""
    kernel_covariance(prior[, weights]) -> Matrix

The prior's covariance `Σ` at its current weights (or at `weights`,
unconstrained).
"""
function kernel_covariance(
    prior::KernelPrior{T}, w::AbstractVector{<:Real}=prior.weights
) where {T<:Real}
    length(w) == length(prior.labels) ||
        throw(DimensionMismatch("need $(length(prior.labels)) weights; got $(length(w))"))
    any(isnan, w) &&
        throw(ArgumentError("the prior has no weights yet: fit it, or give weights"))
    Σ = zeros(T, prior.dim, prior.dim)
    if !isempty(prior.kernels)
        scaled = prior.U .* exp.(view(w, prior.owner) ./ 2)'
        mul!(Σ, scaled, scaled')
    end
    s = prior.structure
    s === nothing || _add_covariance!(Σ, s, _structure_weights(prior, w))
    return Matrix(Symmetric((Σ .+ Σ') ./ 2))
end

# The Cholesky factor of Σ(w), or `nothing` where it is not positive definite.
function _kernel_cholesky(prior::KernelPrior{T}, w::AbstractVector{T}) where {T<:Real}
    Σ = kernel_covariance(prior, w)
    all(isfinite, Σ) || return nothing
    F = cholesky(Symmetric(Σ); check=false)
    return issuccess(F) ? F : nothing
end

#= How a target sees the kernels' covariance `Z(w)` (`r × r`): as it is, or as
a `k × k` matrix through a loading `H` (`r × k`):

- `:identity`: `Z` itself;
- `:noise_weighted`: `(H'Z⁻¹H)⁻¹`, the covariance of the least-squares (GLS)
  latent image of noise with covariance `Z`;
- `:euclidean`: `H⁺ Z H⁺'`, `H⁺ = (H'H)⁻¹H'`, its orthogonal projection;
- `:sandwich`: `H'ZH`, how a matrix acting on the latents' images transforms
  (the column covariance of a transition matrix).

Each has `dK̃ = W dZ W'` (`W = K̃H'Z⁻¹`, `H⁺`, `H'`). Under `x → T x`,
`H → H T⁻¹`, the first two take `K̃` to `T K̃ T'` and the sandwich to
`T⁻ᵀ K̃ T⁻¹`, as the matrices they are priors for transform. =#
struct _Projection{T<:Real}
    kind::Symbol
    H::Matrix{T}
    pinv::Matrix{T}         # regularized H⁺ for :euclidean and :sandwich, else empty
    ridge::Union{Nothing,Matrix{T}}
end

const _LOADING_PROJECTIONS = (:noise_weighted, :euclidean, :sandwich)

function _identity_projection(::Type{T}) where {T<:Real}
    return _Projection{T}(:identity, zeros(T, 0, 0), zeros(T, 0, 0), nothing)
end

_projection_gram(H, ridge) = Symmetric(ridge === nothing ? H' * H : H' * H + ridge)

function _Projection(
    kind::Symbol, H::AbstractMatrix{T}, ridge::Union{Nothing,Matrix{T}}=nothing
) where {T<:Real}
    kind in _LOADING_PROJECTIONS || throw(
        ArgumentError(
            "a projection is :noise_weighted, :euclidean or :sandwich; got :$kind"
        ),
    )
    Hm = Matrix{T}(H)
    pinv = if kind === :noise_weighted
        zeros(T, 0, 0)
    else
        Matrix(_projection_gram(Hm, ridge) \ Hm')
    end
    return _Projection{T}(kind, Hm, pinv, ridge)
end

_is_identity(p::_Projection) = p.kind === :identity

# `K̃` and `W` from the factor `F` of `Z` (`W` is `nothing` for the identity).
function _project(F::Cholesky{T}, p::_Projection{T}) where {T<:Real}
    sym(X) = Matrix(Symmetric((X .+ X') ./ 2))
    if p.kind === :identity
        return sym(Matrix(F)), nothing
    elseif p.kind === :euclidean
        return sym(p.pinv * Matrix(F) * p.pinv'), p.pinv
    elseif p.kind === :sandwich
        K̃ = sym(p.H' * Matrix(F) * p.H)
        p.ridge === nothing || (K̃ .+= p.ridge)
        return K̃, Matrix(p.H')
    end
    X = F.L \ p.H
    K̃ = Matrix(Symmetric(inv(cholesky(_projection_gram(X, p.ridge)))))
    return K̃, K̃ * (F \ p.H)'
end

# A matrix in `Z`'s coordinates whose projection is `M`, for the empirical
# centres (its power is what matters).
function _unproject(M::AbstractMatrix{T}, p::_Projection{T}) where {T<:Real}
    _is_identity(p) && return Matrix{T}(M)
    X = p.kind === :sandwich ? p.pinv' * M * p.pinv : p.H * M * p.H'
    return Matrix(Symmetric((X .+ X') ./ 2))
end

#= `∂/∂H ⟨G̃, K̃(H)⟩` at fixed `Z` (`G̃` symmetric, `Fz` the factor of `Z`): how
a scalar with `∂g/∂K̃ = G̃` changes with the loading. =#
function _projection_gradient(
    p::_Projection{T}, Fz::Cholesky{T}, K̃::AbstractMatrix{T}, G̃::AbstractMatrix{T}
) where {T<:Real}
    H = p.H
    if p.kind === :euclidean
        # K̃ = A Z A', A = (H'H)⁻¹H': dA = (H'H)⁻¹dH'(I − HA) − A dH A
        A = p.pinv
        outside = I - H * A
        return 2 .* (outside * Matrix(Fz) * A' * G̃ / Symmetric(H' * H) .- A' * G̃ * K̃)
    elseif p.kind === :sandwich
        return 2 .* (Matrix(Fz) * H * G̃)
    elseif p.kind === :noise_weighted
        # K̃ = (H'Z⁻¹H + ridge)⁻¹: dK̃ = −K̃ (dH'Z⁻¹H + H'Z⁻¹dH) K̃
        return -2 .* ((Fz \ H) * K̃ * G̃ * K̃)
    end
    throw(ArgumentError("the identity projection has no loading"))
end

#= What the weights are fitted to, each through a projection of `Z(w)`
(`K̃ = Z` for the identity):

- `_Draws(S, n[, proj])`: the second moment `S` of `n` draws from `N(0, K̃)`
  (the loading of a kernel-prior emission; the rows or columns of a transition
  matrix);
- `_IWMean(P, ν[, proj])`: a covariance with the prior `IW(ν, (ν − d − 1) K̃)`,
  whose mean is `K̃`, seen through `P = E[Σ⁻¹]` under its variational posterior
  (a `KernelIWPrior` on `Q` or `R`).

`_target_terms` gives, for `F` the Cholesky factor of `Z(w)`, the part of the
objective (minus the log density) that involves `w` and the symmetric `G` with
`∂value/∂w_i = tr(G ∂_iZ)`. `_information_scale` is the multiple of the
per-draw Fisher information of `K̃` the target carries (`n`; `ν` for the
Wishart, whose expected curvature is that of `ν` draws). `_target_moment` is
the matrix whose power resolves the prior's empirical centres. =#
struct _Draws{T<:Real}
    S::Matrix{T}
    n::T
    proj::_Projection{T}
end
_Draws(S::Matrix{T}, n::T) where {T<:Real} = _Draws{T}(S, n, _identity_projection(T))

struct _IWMean{T<:Real}
    P::Matrix{T}
    ν::T
    proj::_Projection{T}
end
_IWMean(P::Matrix{T}, ν::T) where {T<:Real} = _IWMean{T}(P, ν, _identity_projection(T))

const _KernelTarget{T} = Union{_Draws{T},_IWMean{T}}

# value and ∂value/∂K̃ of each target, from K̃'s factor
function _value_and_slope(Fk::Cholesky{T}, K̃, target::_Draws{T}) where {T<:Real}
    Ki = inv(Fk)
    KiS = Ki * target.S
    G̃ = Ki .- KiS * Ki
    return target.n / 2 * (logdet(Fk) + tr(KiS)), (target.n / 4) .* (G̃ .+ G̃')
end

function _value_and_slope(Fk::Cholesky{T}, K̃, target::_IWMean{T}) where {T<:Real}
    ν, c = target.ν, target.ν - size(Fk, 1) - 1
    G̃ = (c / 2) .* target.P .- (ν / 2) .* inv(Fk)
    return -ν / 2 * logdet(Fk) + c / 2 * dot(K̃, target.P), (G̃ .+ G̃') ./ 2
end

function _target_terms(F::Cholesky{T}, target::_KernelTarget{T}) where {T<:Real}
    if _is_identity(target.proj)
        # the draws' terms need no `Z` itself; the Wishart's need it once
        return _value_and_slope(F, target isa _IWMean ? Matrix(F) : nothing, target)
    end
    K̃, W = _project(F, target.proj)
    Fk = cholesky(Symmetric(K̃); check=false)
    issuccess(Fk) || return T(Inf), zeros(T, size(F))
    value, G̃ = _value_and_slope(Fk, K̃, target)
    G = W' * Symmetric(G̃) * W
    return value, Matrix(Symmetric((G .+ G') ./ 2))
end

_information_scale(target::_Draws) = target.n
_information_scale(target::_IWMean) = target.ν
_target_moment(target::_Draws) = _unproject(target.S, target.proj)
function _target_moment(target::_IWMean)
    return _unproject(Matrix(Symmetric(inv(cholesky(Symmetric(target.P))))), target.proj)
end

"""
    _kernel_objective!(grad, prior, w, target, μ, Λ) -> T
    _kernel_objective!(grad, prior, w, S, n, μ, Λ) -> T

Minus the log posterior of the weights up to a constant: the target's term
(for `n` draws with second moment `S`, `n/2 [log|Σ(w)| + tr(Σ(w)⁻¹S)]`) plus
`½ (w − μ)'Λ(w − μ)`, and its gradient (skipped when `grad` is `nothing`).
`Inf` where `Σ` is not positive definite, so that a line search backs off.
"""
function _kernel_objective!(
    grad::Union{Nothing,AbstractVector{T}},
    prior::KernelPrior{T},
    w::AbstractVector{T},
    target::_KernelTarget{T},
    μ::Vector{T},
    Λ::Matrix{T},
) where {T<:Real}
    F = all(isfinite, w) ? _kernel_cholesky(prior, w) : nothing
    if F === nothing
        grad === nothing || fill!(grad, zero(T))
        return T(Inf)
    end
    resid = w .- μ
    Λr = Λ * resid
    term, G = _target_terms(F, target)
    value = term + dot(resid, Λr) / 2
    grad === nothing && return value
    fill!(grad, zero(T))
    if !isempty(prior.kernels)
        GU = G * prior.U
        for (g, cols) in enumerate(prior.cols)
            grad[g] = exp(w[g]) * dot(view(prior.U, :, cols), view(GU, :, cols))
        end
    end
    s = prior.structure
    if s !== nothing
        ng = length(prior.kernels)
        _add_gradient!(view(grad, (ng + 1):length(w)), s, _structure_weights(prior, w), G)
    end
    grad .+= Λr
    return value
end

function _kernel_objective!(
    grad::Union{Nothing,AbstractVector{T}},
    prior::KernelPrior{T},
    w::AbstractVector{T},
    S::AbstractMatrix{T},
    n::T,
    μ::Vector{T},
    Λ::Matrix{T},
) where {T<:Real}
    return _kernel_objective!(grad, prior, w, _Draws(Matrix{T}(S), n), μ, Λ)
end

"""
    _kernel_information(prior, w) -> Matrix

The Fisher information of the weights per draw,
`I_ij = ½ tr(Σ⁻¹ ∂_iΣ Σ⁻¹ ∂_jΣ)`. Forms every whitened derivative, so it takes
`n_weights × r²` memory.
"""
function _kernel_information(prior::KernelPrior{T}, w::AbstractVector{T}) where {T<:Real}
    F = _kernel_cholesky(prior, w)
    F === nothing &&
        throw(ArgumentError("the kernels' covariance is not positive definite"))
    r, nw = prior.dim, length(w)
    D = _kernel_derivatives(prior, w)
    # L⁻¹ ∂Σ L⁻ᵀ for every weight at once: two triangular solves on the
    # derivatives side by side, with a transpose of each block between them
    # (the derivatives are symmetric).
    L = LowerTriangular(F.L)
    _split_ldiv!(L, reshape(D, r, r * nw))
    X = permutedims(D, (2, 1, 3))
    _split_ldiv!(L, reshape(X, r, r * nw))
    return _gram(reshape(X, r * r, nw)) ./ 2
end

# `∂Σ/∂w_i` of every weight, `r × r × n_weights`.
function _kernel_derivatives(prior::KernelPrior{T}, w::AbstractVector{T}) where {T<:Real}
    r, nw, ng = prior.dim, length(w), length(prior.kernels)
    D = zeros(T, r, r, nw)
    for (g, cols) in enumerate(prior.cols)
        half = view(prior.U, :, cols)
        mul!(view(D, :, :, g), half, half', exp(w[g]), zero(T))
    end
    s = prior.structure
    s === nothing ||
        _derivatives!(view(D, :, :, (ng + 1):nw), s, _structure_weights(prior, w))
    return D
end

#= The Fisher information per draw of the weights of a projected `K̃`,
`½ tr(K̃⁻¹ ∂_iK̃ K̃⁻¹ ∂_jK̃)` with `∂_iK̃ = W ∂_iZ W'`: each derivative is whitened
by `B = L̃⁻¹W` (`k × r`), `L̃` the factor of `K̃`. =#
function _projected_information(
    prior::KernelPrior{T}, w::AbstractVector{T}, proj::_Projection{T}
) where {T<:Real}
    F = _kernel_cholesky(prior, w)
    F === nothing &&
        throw(ArgumentError("the kernels' covariance is not positive definite"))
    K̃, W = _project(F, proj)
    B = cholesky(Symmetric(K̃)).L \ W
    r, nw, k = prior.dim, length(w), size(B, 1)
    D = _kernel_derivatives(prior, w)
    Y = B * reshape(D, r, r * nw)                      # blocks B ∂Z
    Yt = permutedims(reshape(Y, k, r, nw), (2, 1, 3))  # blocks ∂Z B'
    X = B * reshape(Yt, r, k * nw)                     # blocks B ∂Z B'
    return _gram(reshape(X, k * k, nw)) ./ 2
end

function _target_information(prior, w, target::_KernelTarget)
    scale = _information_scale(target)
    _is_identity(target.proj) && return scale .* _kernel_information(prior, w)
    return scale .* _projected_information(prior, w, target.proj)
end

# `(L L')⁻¹ = L⁻ᵀ L⁻¹` from a Cholesky factorization, as a triangular solve and a
# Gram product, which `_split_ldiv!` and `_gram` spread over Julia's threads
# when BLAS runs on one (LAPACK's `potri` would run on one core).
function _cholesky_inverse(F::Cholesky{T}) where {T<:Real}
    _split_blas() || return Matrix(Symmetric(inv(F)))
    Linv = _split_ldiv!(LowerTriangular(F.L), Matrix{T}(I, size(F)...))
    return _gram(Linv)
end

# `L \ B` in place, by blocks of columns of `B` when split (see `_split_blas`).
function _split_ldiv!(L::LowerTriangular, B::AbstractMatrix)
    _split_blas() || return ldiv!(L, B)
    tforeach(part -> ldiv!(L, view(B, :, part)), _chunks(size(B, 2)))
    return B
end

#= `X'X`. With BLAS on one thread and Julia on several, the blocks of the
product are spread over Julia's threads (each a single-threaded BLAS call);
otherwise it is one `syrk`, threaded by BLAS itself if at all. =#
function _gram(X::AbstractMatrix{T}) where {T<:Real}
    n = size(X, 2)
    tasks = Threads.nthreads()
    if !_split_blas() || n < min(64, _SPLIT_LEAST[])
        return Matrix(Symmetric(BLAS.syrk('U', 'T', one(T), X), :U))
    end
    q = ceil(Int, sqrt(4 * tasks))
    edges = round.(Int, range(0, n; length=q + 1))
    blocks = [(edges[i] + 1):edges[i + 1] for i in 1:q]
    pairs = [(i, j) for j in 1:q for i in 1:j]
    G = zeros(T, n, n)
    tforeach(pairs) do (i, j)
        bi, bj = blocks[i], blocks[j]
        if i == j
            G[bi, bi] .= BLAS.syrk('U', 'T', one(T), view(X, :, bi))
        else
            mul!(view(G, bi, bj), view(X, :, bi)', view(X, :, bj))
        end
    end
    return Matrix(Symmetric(G, :U))
end

# The prior's Gaussian on the weights, from its trees and any given priors.
function _weight_prior(prior::KernelPrior{T}) where {T<:Real}
    nw = length(prior.labels)
    μ, Λ = _weight_prior!(zeros(T, nw), zeros(T, nw, nw), prior.trees)
    return _apply_given!(μ, Λ, prior)
end

# ----------------------------------------------------------------------------
# Given priors on the weights of a type
# ----------------------------------------------------------------------------

# The positions of a type's weights, in label order.
_type_rows(prior::KernelPrior, type::Symbol) = findall(l -> l.type === type, prior.labels)

#= Replace the trees' prior of each given type by its given Gaussian. A given
type has a tree of its own (`set_given_prior!`), so its rows of `Λ` have no
entries outside the type to clear. =#
function _apply_given!(μ::Vector{T}, Λ::Matrix{T}, prior::KernelPrior{T}) where {T<:Real}
    for (type, (centre, precision)) in prior.given
        rows = _type_rows(prior, type)
        Λ[rows, :] .= zero(T)
        Λ[:, rows] .= zero(T)
        Λ[rows, rows] .= precision
        μ[rows] .= centre
    end
    return μ, Λ
end

# Whether a tree's weights all have given priors: the fit then leaves it alone.
function _tree_is_given(prior::KernelPrior, tree::WeightTree)
    return !isempty(prior.given) && all(type -> haskey(prior.given, type), tree.types)
end

"""
    set_given_prior!(prior, type, centre, precision) -> prior

Give the weights of `type` (every weight of a [`KernelPrior`](@ref) with that
label type, in the prior's label order) the fixed Gaussian prior
`N(centre, precision⁻¹)` on their unconstrained scale, in place of the prior
their tree puts on them. This is how a group's estimate reaches one subject's
fit: a later [`fit_kernel_weights!`](@ref), and the EM fits of the models that
wrap the prior, find the weights' MAP under the given Gaussian, and leave that
type's tree as it is. The bound and [`kernel_evidence`](@ref) use the given
Gaussian too.

`precision` must be symmetric positive definite. A type that shares its tree
with other types (a `correlated` set) cannot be given a prior alone, since its
tree couples it to them. Giving a type again replaces its prior;
[`clear_given_prior!`](@ref) restores the tree's.
"""
function set_given_prior!(
    prior::KernelPrior{T},
    type::Symbol,
    centre::AbstractVector{<:Real},
    precision::AbstractMatrix{<:Real},
) where {T<:Real}
    rows = _type_rows(prior, type)
    isempty(rows) && throw(ArgumentError("the prior has no weight of the type :$type"))
    n = length(rows)
    length(centre) == n || throw(
        DimensionMismatch("the type :$type has $n weights; centre has $(length(centre))"),
    )
    size(precision) == (n, n) || throw(
        DimensionMismatch(
            "the type :$type has $n weights; precision is $(join(size(precision), " × "))",
        ),
    )
    all(isfinite, centre) && all(isfinite, precision) ||
        throw(ArgumentError("the given prior must be finite"))
    P = Matrix{T}(precision)
    P ≈ P' || throw(ArgumentError("the given precision must be symmetric"))
    P = Matrix(Symmetric((P .+ P') ./ 2))
    isposdef(Symmetric(P)) ||
        throw(ArgumentError("the given precision must be positive definite"))
    for tree in prior.trees
        type in tree.types || continue
        length(tree.types) == 1 || throw(
            ArgumentError(
                "the type :$type is in a correlated set with " *
                join(string.(":", filter(!=(type), tree.types)), ", ") *
                "; its weights cannot take a given prior alone",
            ),
        )
    end
    prior.given[type] = (Vector{T}(centre), P)
    return prior
end

"""
    clear_given_prior!(prior[, type]) -> prior

Remove the given prior of `type` (of every type, without `type`), so that its
weights take their tree's prior again. The tree resumes from the state it had
when the prior was given.
"""
function clear_given_prior!(prior::KernelPrior)
    empty!(prior.given)
    return prior
end

function clear_given_prior!(prior::KernelPrior, type::Symbol)
    delete!(prior.given, type)
    return prior
end

# ----------------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------------

function _check_moment(prior::KernelPrior{T}, S::AbstractMatrix, n::Real) where {T<:Real}
    size(S) == (prior.dim, prior.dim) || throw(
        DimensionMismatch(
            "the second moment must be $(prior.dim) × $(prior.dim); got $(size(S))"
        ),
    )
    all(isfinite, S) || throw(ArgumentError("the second moment has non-finite entries"))
    isfinite(n) && n > 0 || throw(ArgumentError("the number of draws must be positive"))
    return Matrix{T}((S .+ S') ./ 2)
end

"""
    _kernel_map!(prior, target, μ, Λ; max_iter, g_tol, f_reltol) -> (value, converged)

Move `prior.weights` to the MAP given the Gaussian prior `(μ, Λ)`, by L-BFGS
from the current weights. It stops at a gradient below `g_tol`, or once a step
lowers the objective by less than `f_reltol` of its value (scipy's `ftol`, as
dynameg's fit uses). The weights are left alone if the search does not improve
on them.
"""
function _kernel_map!(
    prior::KernelPrior{T},
    target::_KernelTarget{T},
    μ::Vector{T},
    Λ::Matrix{T};
    max_iter::Int,
    g_tol::Real,
    f_reltol::Real,
) where {T<:Real}
    w0 = copy(prior.weights)
    start = _kernel_objective!(nothing, prior, w0, target, μ, Λ)
    isfinite(start) || throw(
        ArgumentError(
            "the kernels' covariance is not positive definite at the current weights"
        ),
    )
    # The value and gradient share Σ, its factor and inverse: `fg!` computes
    # them together, so that a line search does not form them twice per point.
    f = w -> _kernel_objective!(nothing, prior, w, target, μ, Λ)
    g! = (G, w) -> (_kernel_objective!(G, prior, w, target, μ, Λ); G)
    fg! = (G, w) -> _kernel_objective!(G, prior, w, target, μ, Λ)
    objective = Optim.OnceDifferentiable(f, g!, fg!, w0)
    options = Optim.Options(; iterations=max_iter, g_tol=g_tol, f_reltol=f_reltol)
    result = try
        optimize(objective, w0, LBFGS(; linesearch=HagerZhang()), options)
    catch err
        err isa LineSearchException || rethrow()
        nothing
    end
    result === nothing && return start, false
    w = Optim.minimizer(result)
    value = Optim.minimum(result)
    (all(isfinite, w) && isfinite(value) && value <= start) || return start, false
    prior.weights .= w
    return value, Optim.converged(result)
end

function _kernel_map!(
    prior::KernelPrior{T}, S::Matrix{T}, n::T, μ::Vector{T}, Λ::Matrix{T}; kwargs...
) where {T<:Real}
    return _kernel_map!(prior, _Draws(S, n), μ, Λ; kwargs...)
end

# The Laplace covariance of the weights, (n I + Λ)⁻¹ for `n` draws' information `n I`.
function _kernel_laplace!(
    prior::KernelPrior{T}, target::_KernelTarget{T}, Λ::Matrix{T}
) where {T<:Real}
    curvature = _target_information(prior, prior.weights, target) .+ Λ
    F = cholesky(Symmetric(curvature); check=false)
    prior.weights_cov = issuccess(F) ? _cholesky_inverse(F) : pinv(curvature)
    return prior.weights_cov
end

_has_fitted_trees(prior::KernelPrior) = any(tree -> tree.levels > 0, prior.trees)

"""
    fit_kernel_weights!(prior, S, n; max_iter=200, rounds=1, update_trees=true,
                        laplace=true, g_tol=1e-6, f_reltol=1e-8, tree_tol=1e-4)

Fit a [`KernelPrior`](@ref)'s weights to the second moment `S` (`r × r`) of
`n` draws from `N(0, Σ)`, by variational Laplace: the weights are moved to
their MAP given the hyperprior (at most `max_iter` L-BFGS steps from the
current ones, stopping at a gradient below `g_tol` or a relative decrease below
`f_reltol`), their Laplace covariance is computed, and the trees of the
`:hierarchical` and `:nested` types are updated from it. That is one round;
`rounds` is the most to run, stopping once the trees move by less than
`tree_tol`.

`update_trees=false` holds the trees; `laplace=false` also skips the covariance
(the costly part with many weights) when the trees are held.

The first call resolves the prior's empirical centres against `S` and keeps
them. Returns `(; converged, objective, rounds)`: `objective` is
`n/2 [log|Σ| + tr(Σ⁻¹S)] + ½ (w − μ)'Λ(w − μ)` at the weights, under the trees
they were fitted with. Warns when a tree's unit-kernel weight step reached its
iteration cap or was not taken during the call ([`kernel_unit_steps`](@ref)).
"""
function fit_kernel_weights!(
    prior::KernelPrior{T}, S::AbstractMatrix{<:Real}, n::Real; kwargs...
) where {T<:Real}
    S = _check_moment(prior, S, n)
    return _fit_kernel_weights!(prior, _Draws(S, T(n)); kwargs...)
end

# The rounds of `fit_kernel_weights!` for any target.
function _fit_kernel_weights!(
    prior::KernelPrior{T},
    target::_KernelTarget{T};
    max_iter::Int=200,
    rounds::Int=1,
    update_trees::Bool=true,
    laplace::Bool=true,
    g_tol::Real=1e-6,
    f_reltol::Real=1e-8,
    tree_tol::Real=1e-4,
) where {T<:Real}
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1"))
    prior.initialized || _initialize_prior!(prior, _target_moment(target))
    update_trees = update_trees && _has_fitted_trees(prior)
    nw = length(prior.labels)
    μ, Λ = zeros(T, nw), zeros(T, nw, nw)
    value, converged, done = T(NaN), false, 0
    steps = _unit_step_counts(prior.trees)
    for round in 1:max(rounds, 1)
        done = round
        _weight_prior!(μ, Λ, prior.trees)
        _apply_given!(μ, Λ, prior)
        value, found = _kernel_map!(prior, target, μ, Λ; max_iter, g_tol, f_reltol)
        (laplace || update_trees) && _kernel_laplace!(prior, target, Λ)
        if !update_trees
            converged = found
            break
        end
        before = reduce(vcat, (_tree_state(tree) for tree in prior.trees))
        for tree in prior.trees
            _tree_is_given(prior, tree) && continue
            _update_tree!(tree, prior.weights, prior.weights_cov)
        end
        after = reduce(vcat, (_tree_state(tree) for tree in prior.trees))
        if found && maximum(abs, after .- before) < tree_tol
            converged = true
            break
        end
    end
    _warn_unit_steps(steps, _unit_step_counts(prior.trees))
    return (; converged, objective=value, rounds=done)
end

# One warning for the unit-kernel w-steps of a call that hit their cap or were
# not taken: their logits stalled (`kernel_unit_steps`).
function _warn_unit_steps(before, after)
    capped = after.capped - before.capped
    rejected = after.rejected - before.rejected
    (capped > 0 || rejected > 0) || return nothing
    @warn(
        "Unit-kernel weight steps reached their iteration cap " *
            "or were not taken, so the kernels' logits may have stalled " *
            "(see `kernel_unit_steps`)",
        steps = after.steps - before.steps,
        capped,
        rejected,
        maxlog = 3,
    )
    return nothing
end

"""
    kernel_unit_steps(prior) -> (; steps, capped, rejected)

How the unit-kernel weight steps of a [`KernelPrior`](@ref)'s trees have gone
since it was built, summed over the trees with a `unit_structure` (zeros
without one): `steps` L-BFGS runs over the kernels' logits, `capped` of them
reached their iteration cap without converging, and `rejected` were not taken
(worse than their start by more than round-off, not finite, or a failed line
search; the logits are then left where they were). Both stay at zero when the
steps work; [`fit_kernel_weights!`](@ref), and the M-steps that fit a wrapped
prior's weights, warn when a call adds to either.

For a [`KernelIWPrior`](@ref) the counts are its kernel prior's; for a
[`KernelMNPrior`](@ref) the sum over its receiver (`rows`) and sender (`cols`)
priors (once when they are one object); for a [`KernelInputPrior`](@ref) the
sum over its groups' priors.
"""
kernel_unit_steps(prior::KernelPrior) = _unit_step_counts(prior.trees)

# The sum of two sets of w-step counts.
function _add_unit_steps(a, b)
    return (;
        steps=a.steps + b.steps,
        capped=a.capped + b.capped,
        rejected=a.rejected + b.rejected,
    )
end

"""
    kernel_evidence(prior, S, n) -> Real

The Laplace approximation of the log evidence of the kernels for `n` draws
with second moment `S`, at the prior's current weights and trees:

    −n/2 [log|Σ| + tr(Σ⁻¹S) + r log 2π] − ½ (w − μ)'Λ(w − μ) + ½ log det(Σ_w Λ)

with `Σ_w = (n I + Λ)⁻¹`. It leaves out the uncertainty of the trees, so it
compares sets of kernels fitted to one `S` under one hyperprior.
"""
function kernel_evidence(
    prior::KernelPrior{T}, S::AbstractMatrix{<:Real}, n::Real
) where {T<:Real}
    S = _check_moment(prior, S, n)
    prior.initialized || throw(ArgumentError("the prior has not been fitted"))
    μ, Λ = _weight_prior(prior)
    w = prior.weights
    value = _kernel_objective!(nothing, prior, w, S, T(n), μ, Λ)
    curvature = T(n) .* _kernel_information(prior, w) .+ Λ
    return -value - T(n) * prior.dim * log(T(2π)) / 2 -
           (logdet(cholesky(Symmetric(curvature))) - logdet(cholesky(Symmetric(Λ)))) / 2
end

"""
    _kernel_logprior(prior) -> T

`log p(w | trees) + log p(trees)` at the current weights, up to constants that
do not change during a fit. A type with a given prior (`set_given_prior!`)
enters through that Gaussian, and its tree, which the fit holds, is left out.
"""
function _kernel_logprior(prior::KernelPrior{T}) where {T<:Real}
    μ, Λ = _weight_prior(prior)
    resid = prior.weights .- μ
    total = -dot(resid, Λ * resid) / 2 + logdet(cholesky(Symmetric(Λ))) / 2
    for tree in prior.trees
        _tree_is_given(prior, tree) && continue
        total += _tree_logdensity(tree)
    end
    return total
end

"""
    kernel_weights(prior) -> Vector{NamedTuple}

One row per weight of a fitted [`KernelPrior`](@ref): its `name`, `type`,
`group`, `link`, the unconstrained `weight`, its natural `value` (the variance
weight `θ`, or the correlation weight `ρ`) and the Laplace `sd` of `weight`
(`NaN` before a fit computes it).
"""
function kernel_weights(prior::KernelPrior{T}) where {T<:Real}
    w = prior.weights
    ng = length(prior.kernels)
    values = exp.(w)
    s = prior.structure
    s === nothing ||
        (values[(ng + 1):end] .= _structure_values(s, _structure_weights(prior, w)))
    return map(enumerate(prior.labels)) do (i, label)
        variance = prior.weights_cov[i, i]
        return (;
            name=label.name,
            type=label.type,
            group=label.group,
            link=label.link,
            weight=w[i],
            value=values[i],
            sd=variance >= 0 ? sqrt(variance) : T(NaN),
        )
    end
end
