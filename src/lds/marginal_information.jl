#=============================================================================
Group priors across fits (docs/dev/group-priors/PLAN.md): the exact marginal
likelihood of a fitted Gaussian-state LDS, its score, and the tools a caller
needs to summarise one fit for a group model.

    One E-step:   _estep_once (shared with stats/weight_information.jl)
=============================================================================#

"""
    _estep_once(lds, data) -> (suf, tfs, sws_pool)

One E-step of `lds` on `data` with the workspaces the fits set up: the
smoother's posterior of every trial (`tfs`), the aggregated sufficient
statistics (`suf`) and the workspaces that hold them (`sws_pool`; the shared
covariance of equal-length trials lives in `sws_pool[1]`, so keep the pool
alive as long as `tfs` is read). The model is not changed. With equal trial
lengths and no initial-state inputs the batched mean pass runs on one
workspace, as in the kernel-emission fit, since each workspace holds several
`k² T` blocks.
"""
function _estep_once(
    lds::LinearDynamicalSystem{T,S,O}, data::Data{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tsteps = data.tsteps
    ntrials = length(tsteps)
    cov_alias = ntrials > 1 && all(t -> t == tsteps[1], tsteps)
    tfs = initialize_FilterSmooth(lds, tsteps; cov_alias=cov_alias)::TrialFilterSmooth{T}
    batched = _batched_ntrials(lds, ntrials) > 1 && cov_alias && isempty(lds.state_model.B0)
    pool_size = batched ? 1 : Threads.maxthreadid()
    T_max = maximum(tsteps)
    sws_pool = [
        SmoothWorkspace(
            T,
            lds.latent_dim,
            _ws_obs_dim(lds),
            T_max;
            ux_dim=lds.ux_dim,
            uy_dim=_ws_uy_dim(lds),
            ntrials=i == 1 ? _batched_ntrials(lds, ntrials) : 1,
        ) for i in 1:pool_size
    ]
    suf = _initialize_td_sufficient_statistics(T, lds, tsteps)::SufficientStatistics{T}
    _td_init_const_blocks!(sws_pool[1], lds, data)
    estep!(lds, suf, tfs, data, sws_pool)
    return suf, tfs, sws_pool
end

# ----------------------------------------------------------------------------
# The exact marginal likelihood of a fitted model
# ----------------------------------------------------------------------------

"""
    MarginalCache

What [`information_cache`](@ref) keeps of one fitted model and its trials: the
plug-in Gaussian LDS (`lds`), the trials (`data`), the exact posterior of every
trial's latent path (`tfs`, with the workspaces `sws_pool` that hold the
covariance shared by trials of one length), the sufficient statistics (`suf`)
and the marginal negative log-likelihood (`nll`). Read it through
[`marginal_nll`](@ref) and [`marginal_score`](@ref).
"""
struct MarginalCache{T<:Real,L<:LinearDynamicalSystem{T},D<:Data{T}}
    lds::L
    data::D
    tfs::TrialFilterSmooth{T}
    sws_pool::Vector{SmoothWorkspace{T}}
    suf::SufficientStatistics{T}
    nll::T
end

const _InformationEmission{T} = Union{
    GaussianObservationModel{T},StructuredGaussianObservationModel{T}
}

"""
    information_cache(lds, y; ux0=nothing, ux=nothing, uy=nothing) -> MarginalCache

The exact marginal likelihood `p(y | θ)` of a fitted Gaussian LDS at its
parameters `θ`, with the latent paths integrated out, and the exact posterior
of those paths, for [`marginal_nll`](@ref) and [`marginal_score`](@ref).

The model is the plug-in one: a [`GaussianObservationModel`](@ref) at the
emission's `C`, `R`, `d` and `D` (with its `R_blocks` or `R_diagonal`), and a
copy of the state model with every prior removed. For a
[`ConstrainedKernelGaussianObservationModel`](@ref) `C` is the mean loading
`Φ Ĥ`, and for a state model with a [`KernelMNPrior`](@ref) `A` is the mean of
`q(A)`. The E-step is then the exact posterior of the latents given those
values: the extra emission and transition precisions that the uncertainty of
`H` and `A` add to a variational fit's smoother (`Δ`) are left out, and so is
every prior. That makes the likelihood and its score those of the data alone,
conditional on the values of the parameters that are not differentiated.

The arrays are copied, so later changes to `lds` do not reach the cache. The
cache holds one exact E-step (one covariance per trial length, a mean per
trial). Refused: parameter groups (`depends_on`), composite, Poisson and spline
emissions, and LQR or switching models.
"""
function information_cache(
    lds::LinearDynamicalSystem{T,S,O}, y; ux0=nothing, ux=nothing, uy=nothing
) where {T<:Real,S<:GaussianStateModel{T},O<:_InformationEmission{T}}
    plugin = _information_model(lds)
    return _information_cache(plugin, Data(plugin, y; ux0=ux0, ux=ux, uy=uy))
end

#= The cache of a plug-in model (a plain Gaussian LDS without priors, as
`_information_model` makes) on `data`. The NLL is minus the bound at the exact
posterior, which is the marginal log-likelihood when no prior enters (to
rounding; the Kalman filter's `loglikelihood` is the same number). =#
function _information_cache(
    plugin::LinearDynamicalSystem{T,<:GaussianStateModel{T},<:GaussianObservationModel{T}},
    data::Data{T},
) where {T<:Real}
    suf, tfs, sws_pool = _estep_once(plugin, data)
    entropy = sum(fs.entropy for fs in tfs.FilterSmooths; init=zero(T))
    nll = -elbo!(plugin, suf, sws_pool[1], entropy)
    return MarginalCache(plugin, data, tfs, sws_pool, suf, T(nll))
end

function information_cache(lds, y; kwargs...)
    parts = if lds isa LinearDynamicalSystem
        "$(typeof(lds.state_model).name.name) and $(typeof(lds.obs_model).name.name)"
    else
        "$(typeof(lds).name.name)"
    end
    return throw(
        ArgumentError(
            "information_cache needs a LinearDynamicalSystem with a GaussianStateModel " *
            "and a GaussianObservationModel or a constrained or kernel-prior Gaussian " *
            "emission; got $parts",
        ),
    )
end

"""
    marginal_nll(cache) -> Real

The marginal negative log-likelihood `−log p(y | θ)` of the trials of a
[`MarginalCache`](@ref), from the Kalman filter, every normalising constant
included.
"""
marginal_nll(cache::MarginalCache) = cache.nll

# The plug-in model: a plain Gaussian emission at the current values and a copy
# of the state model without priors.
function _information_model(
    lds::LinearDynamicalSystem{T,S,O}
) where {T<:Real,S<:GaussianStateModel{T},O<:_InformationEmission{T}}
    sm, om = lds.state_model, lds.obs_model
    _has_parameter_dependence(sm) && throw(
        ArgumentError(
            "information_cache does not support parameter groups (`depends_on`) on the " *
            "state model",
        ),
    )
    _has_parameter_dependence(om) && throw(
        ArgumentError(
            "information_cache does not support parameter groups (`depends_on`) on the " *
            "emission",
        ),
    )
    state = GaussianStateModel(;
        A=Matrix{T}(sm.A),
        Q=Matrix{T}(sm.Q),
        b=Vector{T}(sm.b),
        x0=Vector{T}(sm.x0),
        P0=Matrix{T}(sm.P0),
        B0=Matrix{T}(sm.B0),
        B=Matrix{T}(sm.B),
    )
    emission = GaussianObservationModel(;
        C=Matrix{T}(om.C),
        R=Matrix{T}(om.R),
        d=Vector{T}(om.d),
        D=Matrix{T}(om.D),
        R_diagonal=om.R_diagonal,
        R_blocks=om.R_blocks === nothing ? nothing : [copy(b) for b in om.R_blocks],
    )
    return LinearDynamicalSystem(state, emission)
end

# ----------------------------------------------------------------------------
# The score, by Fisher's identity
# ----------------------------------------------------------------------------

const _SCORE_BLOCKS = (:A, :b, :B, :Q, :x0, :B0, :P0)

#= The expected sufficient sums the score is linear in, for one trial or a sum
of trials. With `z_t = [x_t; 1; u_t]`, over the transitions `t → t + 1`:
`Szz = Σ E[z_t z_t']`, `Sxz = Σ E[x_{t+1} z_t']`, `Sxx = Σ E[x_{t+1} x_{t+1}']`,
`N` the count; over the first states: `r1 = Σ (x̄_1 − μ_1)`,
`r1u = Σ (x̄_1 − μ_1) u0'`, `S0 = Σ E[(x_1 − μ_1)(x_1 − μ_1)']`, `n` the count. =#
struct _ScoreMoments{T<:Real}
    Szz::Matrix{T}
    Sxz::Matrix{T}
    Sxx::Matrix{T}
    N::T
    r1::Vector{T}
    r1u::Matrix{T}
    S0::Matrix{T}
    n::T
end

function _add_moments(a::_ScoreMoments{T}, b::_ScoreMoments{T}) where {T<:Real}
    return _ScoreMoments{T}(
        a.Szz .+ b.Szz,
        a.Sxz .+ b.Sxz,
        a.Sxx .+ b.Sxx,
        a.N + b.N,
        a.r1 .+ b.r1,
        a.r1u .+ b.r1u,
        a.S0 .+ b.S0,
        a.n + b.n,
    )
end

# The sums of one trial's smoothed covariances the moments need: over the
# transitions' sources and targets, the lag-one covariances Cov(x_{t+1}, x_t),
# and the first state's.
function _trial_covariance_sums(fs::FilterSmooth{T}) where {T<:Real}
    P = fs.p_smooth::Array{T,3}
    Pl = fs.p_smooth_tt1::Array{T,3}
    k, n = size(fs.x_smooth)
    before, after, lag = zeros(T, k, k), zeros(T, k, k), zeros(T, k, k)
    @views for t in 1:n
        t < n && (before .+= P[:, :, t])
        if t > 1
            after .+= P[:, :, t]
            lag .+= Pl[:, :, t]
        end
    end
    return before, after, lag, Matrix{T}(view(P, :, :, 1))
end

function _trial_moments(
    cache::MarginalCache{T}, n::Int, sums::IdDict{Any,Any}
) where {T<:Real}
    sm = cache.lds.state_model
    fs = cache.tfs[n]
    (is_compact(fs) || isempty(fs.p_smooth)) &&
        throw(ArgumentError("the cache's posterior has no smoothed covariances to read"))
    #= Trials of one length share their covariance arrays (`_estep_once`):
    their sums are formed once. =#
    key = (fs.p_smooth, fs.p_smooth_tt1)
    before, after, lag, first = get!(() -> _trial_covariance_sums(fs), sums, key)
    x = fs.x_smooth
    k, steps = size(x)
    u = cache.data.ux[n]
    m = size(sm.B, 2)
    width = k + 1 + m
    Z = zeros(T, width, steps - 1)
    if steps > 1
        Z[1:k, :] .= view(x, :, 1:(steps - 1))
        Z[k + 1, :] .= one(T)
        m > 0 && (Z[(k + 2):width, :] .= view(u, :, 1:(steps - 1)))
    end
    next = view(x, :, 2:steps)
    Szz = Z * Z'
    Szz[1:k, 1:k] .+= before
    Sxz = next * Z'
    Sxz[:, 1:k] .+= lag
    Sxx = next * next' .+ after
    u0 = view(cache.data.ux0, :, n)
    μ1 = isempty(sm.B0) ? sm.x0 : sm.B0 * u0
    r1 = x[:, 1] .- μ1
    S0 = first .+ r1 * r1'
    return _ScoreMoments{T}(Szz, Sxz, Sxx, T(steps - 1), r1, r1 * u0', S0, one(T))
end

_sym_part(X::AbstractMatrix) = Matrix(Symmetric((X .+ X') ./ 2))

# The score of the blocks asked for, from the sufficient sums.
function _score_from_moments(
    sm::GaussianStateModel{T}, s::_ScoreMoments{T}, blocks
) where {T<:Real}
    k, m = size(sm.A, 1), size(sm.B, 2)
    Qi = inv(cholesky(Symmetric(Matrix(sm.Q))))
    P0i = inv(cholesky(Symmetric(Matrix(sm.P0))))
    W = hcat(sm.A, sm.b, sm.B)
    gW = Qi * (s.Sxz .- W * s.Szz)
    pairs = Pair{Symbol,Any}[]
    for block in blocks
        value = if block === :A
            gW[:, 1:k]
        elseif block === :b
            gW[:, k + 1]
        elseif block === :B
            gW[:, (k + 2):(k + 1 + m)]
        elseif block === :Q
            S = s.Sxx .- W * s.Sxz' .- s.Sxz * W' .+ W * s.Szz * W'
            _sym_part((Qi * S * Qi .- s.N .* Qi) ./ 2)
        elseif block === :x0
            P0i * s.r1
        elseif block === :B0
            P0i * s.r1u
        else # :P0
            _sym_part((P0i * s.S0 * P0i .- s.n .* P0i) ./ 2)
        end
        push!(pairs, block => value)
    end
    return NamedTuple(pairs)
end

# The blocks a model has, in their canonical order.
function _model_blocks(sm::GaussianStateModel)
    present = (
        A=true,
        b=true,
        B=size(sm.B, 2) > 0,
        Q=true,
        x0=isempty(sm.B0),
        B0=!isempty(sm.B0),
        P0=true,
    )
    return Tuple(b for b in _SCORE_BLOCKS if present[b])
end

function _score_blocks(sm::GaussianStateModel, blocks)
    present = _model_blocks(sm)
    blocks === nothing && return present
    requested = Tuple(Symbol(b) for b in blocks)
    for b in requested
        b in _SCORE_BLOCKS || throw(
            ArgumentError("unknown block :$b; the blocks are $(join(_SCORE_BLOCKS, ", "))"),
        )
        b in present && continue
        reason = Dict(
            :B => "it has no dynamics inputs",
            :x0 => "its initial mean is B0 ux0",
            :B0 => "B0 has no columns",
        )[b]
        throw(ArgumentError("the model has no block :$b: $reason"))
    end
    return Tuple(b for b in _SCORE_BLOCKS if b in requested)
end

"""
    marginal_score(cache; blocks=nothing, per_trial=false) -> NamedTuple

The gradient of the marginal log-likelihood `log p(y | θ)` of a
[`MarginalCache`](@ref) with respect to the state model's parameters, by
Fisher's identity: the gradient of the expected complete-data log-likelihood
under the exact posterior of the latents. No prior enters. Each block is the
gradient with respect to that array as stored, in its own shape:

- `A`, `b`, `B`: for the transition `x_{t+1} = A x_t + b + B u_t + w`, with
  `u_t = ux[:, t]` the input that drives the step `t → t + 1`, the parts of
  `Q⁻¹ (Σ E[x_{t+1} z_t'] − W Σ E[z_t z_t'])`, `W = [A b B]`, `z = [x; 1; u]`;
- `Q`: `½ (Q⁻¹ S Q⁻¹ − N Q⁻¹)`, `S` the expected scatter of the transition
  residuals and `N` the number of transitions;
- `x0` (when `B0` has no columns) or `B0`: `P0⁻¹ Σ_n (x̄_1 − μ_1)` and
  `P0⁻¹ Σ_n (x̄_1 − μ_1) ux0_n'`, with `μ_1 = x0` or `B0 ux0_n`;
- `P0`: `½ (P0⁻¹ S0 P0⁻¹ − n P0⁻¹)`, `S0` the expected scatter of the first
  states about `μ_1` and `n` the number of trials.

The `Q` and `P0` blocks are symmetric matrices `G` with `dℓ = tr(G dQ)` for
every symmetric change `dQ`: entry `(i, j)` and `(j, i)` together give the
derivative along a change of both, so for the free entries of a symmetric
parameterisation an off-diagonal derivative is `2 G_ij`.

`blocks` selects and orders nothing: the result keeps the order above and
holds the blocks named (default: every block the model has; asking for one it
lacks is an error). With `per_trial=true` the result is `(; total, trials)`,
`trials` one such `NamedTuple` per trial, which sum to `total`.
"""
function marginal_score(
    cache::MarginalCache{T}; blocks=nothing, per_trial::Bool=false
) where {T<:Real}
    sm = cache.lds.state_model
    names = _score_blocks(sm, blocks)
    sums = IdDict{Any,Any}()
    ntrials = length(cache.data.tsteps)
    if !per_trial
        # One running sum: a trial's moments are `(k + 1 + m)²` each, too many
        # to hold for hundreds of trials at a large `k`.
        total = _trial_moments(cache, 1, sums)
        for n in 2:ntrials
            total = _add_moments(total, _trial_moments(cache, n, sums))
        end
        return _score_from_moments(sm, total, names)
    end
    moments = [_trial_moments(cache, n, sums) for n in 1:ntrials]
    total = reduce(_add_moments, moments)
    score = _score_from_moments(sm, total, names)
    trials = [_score_from_moments(sm, mom, names) for mom in moments]
    return (; total=score, trials)
end

# ----------------------------------------------------------------------------
# A change of the latents' coordinates
# ----------------------------------------------------------------------------

"""
    transform_latents!(lds, T) -> lds

Rewrite `lds` for the latents `x → T x` (`T` invertible, `latent_dim × latent_dim`):
`A → T A T⁻¹`; `b`, `B`, `x0`, `B0` → `T ·`; `Q`, `P0` → `T · T'`; `C → C T⁻¹`.
The marginal likelihood of any data does not change.

For a [`GaussianObservationModel`](@ref) the matrix-normal and inverse-Wishart
priors on the state and on `[C D]` are carried along, so the fitted bound does
not change either; a [`KernelIWPrior`](@ref) on `Q`, a kernel prior on `A` or `B`
(`A_prior`, `B_prior`) or parameter groups (`depends_on`) are refused.

For a constrained or kernel-prior emission it is the fit's own gauge step
(`q(H)`, the emission's precision excess and the kernel priors seen through the
loading move with the latents). The prior on the loading, `N(0, I ⊗ Σ)`, is
deliberately not pushed forward: it is the same in every gauge, which is what
makes the gauge matter. So the plug-in likelihood does not change, but the
fit's bound does, unless `T` is orthogonal. A masked loading (`H_mask`) is
refused: `C T⁻¹` leaves the mask, and the kernel priors on the state are then
in the latents' own coordinates, which the gauge step does not move.
"""
function transform_latents!(
    lds::LinearDynamicalSystem{R,S,O}, T::AbstractMatrix
) where {R<:Real,S<:GaussianStateModel{R},O<:StructuredGaussianObservationModel{R}}
    Tm = _latent_transform(lds, T)
    _has_parameter_dependence(lds.state_model) && throw(
        ArgumentError(
            "transform_latents! does not support parameter groups (`depends_on`)"
        ),
    )
    _latent_coordinates(lds.obs_model) && throw(
        ArgumentError(
            "transform_latents! does not support a masked loading (H_mask): C T⁻¹ " *
            "leaves the mask, and the state's kernel priors are in the latents' " *
            "coordinates",
        ),
    )
    _apply_latent_gauge!(lds, Tm)
    return lds
end

function transform_latents!(
    lds::LinearDynamicalSystem{R,S,O}, T::AbstractMatrix
) where {R<:Real,S<:GaussianStateModel{R},O<:GaussianObservationModel{R}}
    Tm = _latent_transform(lds, T)
    sm, om = lds.state_model, lds.obs_model
    (_has_parameter_dependence(sm) || _has_parameter_dependence(om)) && throw(
        ArgumentError(
            "transform_latents! does not support parameter groups (`depends_on`)"
        ),
    )
    sm.Q_prior isa KernelIWPrior &&
        throw(ArgumentError("transform_latents! does not carry a KernelIWPrior on Q"))
    (sm.A_prior === nothing && sm.B_prior === nothing) || throw(
        ArgumentError(
            "transform_latents! does not carry a kernel prior on A or B (`A_prior`, " *
            "`B_prior`) without a structured emission",
        ),
    )
    k = lds.latent_dim
    Ti = inv(Tm)
    plan = _gauge_prior_plan([lds], Tm, zeros(R, k))
    shift = _gauge_prior_shift([lds], nothing, logabsdet(Tm)[1])
    gauge = if sm.gauge === nothing
        AffineGauge{R}(; map=Matrix{R}(I, k, k), offset=zeros(R, k))
    else
        sm.gauge
    end
    A, b, B = (Tm * sm.A) * Ti, Tm * sm.b, Tm * sm.B
    Q, P0 = Matrix(Symmetric(Tm * sm.Q * Tm')), Matrix(Symmetric(Tm * sm.P0 * Tm'))
    x0, B0 = Tm * sm.x0, Tm * sm.B0
    copyto!(sm.A, A)
    copyto!(sm.b, b)
    copyto!(sm.B, B)
    copyto!(sm.Q, Q)
    copyto!(sm.P0, P0)
    copyto!(sm.x0, x0)
    copyto!(sm.B0, B0)
    copyto!(om.C, om.C * Ti)
    for (member, field, value) in plan
        setproperty!(member, field, value)
    end
    sm.gauge = gauge
    gauge.logprior_offset += shift
    gauge.map = Tm * gauge.map
    gauge.offset = Tm * gauge.offset
    return lds
end

function transform_latents!(lds, T)
    return throw(
        ArgumentError(
            "transform_latents! needs a LinearDynamicalSystem with a GaussianStateModel " *
            "and a GaussianObservationModel or a constrained or kernel-prior Gaussian " *
            "emission",
        ),
    )
end

function _latent_transform(lds::LinearDynamicalSystem{R}, T::AbstractMatrix) where {R<:Real}
    k = lds.latent_dim
    size(T) == (k, k) ||
        throw(DimensionMismatch("T must be $k × $k (the latent dimension); got $(size(T))"))
    Tm = Matrix{R}(T)
    all(isfinite, Tm) || throw(ArgumentError("T has non-finite entries"))
    F = lu(Tm; check=false)
    (issuccess(F) && cond(Tm) < 1 / (k * eps(R))) ||
        throw(ArgumentError("T must be invertible"))
    return Tm
end

# ----------------------------------------------------------------------------
# Directions in the parameters (shared by the information operators of S2 and
# the summaries of S3; docs/dev/group-priors/PLAN.md §2–3)
# ----------------------------------------------------------------------------

#= A direction, a gradient or a value of the state model's parameters is a
`NamedTuple` with one entry per block the model has (`_model_blocks`, in that
order: `A`, `b`, `B`, `Q`, `x0` or `B0`, `P0`), each shaped as the array it
stands for; `Q` and `P0` entries are symmetric. The flat form stacks `vec` of
each block in that order, `Q` and `P0` as full matrices, so that the dot
product of two flat vectors is the sum of the blocks' Frobenius products, the
pairing `dℓ = Σ_b ⟨G_b, δ_b⟩` of `marginal_score`. =#

# The model's current values of its blocks.
function _parameter_values(sm::GaussianStateModel{T}) where {T<:Real}
    values = (
        A=Matrix{T}(sm.A),
        b=Vector{T}(sm.b),
        B=Matrix{T}(sm.B),
        Q=Matrix{T}(sm.Q),
        x0=Vector{T}(sm.x0),
        B0=Matrix{T}(sm.B0),
        P0=Matrix{T}(sm.P0),
    )
    return NamedTuple{_model_blocks(sm)}(Tuple(values[b] for b in _model_blocks(sm)))
end
_parameter_values(cache::MarginalCache) = _parameter_values(cache.lds.state_model)

# A direction of zeros, shaped as the model's blocks.
_zero_direction(cache::MarginalCache) = map(zero, _parameter_values(cache))

_flatten_direction(v::NamedTuple) = reduce(vcat, (vec(x) for x in values(v)))

function _unflatten_direction(template::NamedTuple, x::AbstractVector{T}) where {T<:Real}
    sizes = Tuple(length(v) for v in values(template))
    length(x) == sum(sizes) ||
        throw(DimensionMismatch("need $(sum(sizes)) entries; got $(length(x))"))
    stops = cumsum(collect(sizes))
    parts = map(enumerate(values(template))) do (i, v)
        chunk = x[(stops[i] - length(v) + 1):stops[i]]
        return if v isa AbstractVector
            Vector{T}(chunk)
        else
            Matrix{T}(reshape(chunk, size(v)))
        end
    end
    return NamedTuple{keys(template)}(Tuple(parts))
end
function _unflatten_direction(cache::MarginalCache, x::AbstractVector)
    return _unflatten_direction(_parameter_values(cache), x)
end

# `θ + α v`, blockwise (`Q` and `P0` kept symmetric).
function _step_parameters(θ::NamedTuple, v::NamedTuple, α::Real)
    keys(θ) == keys(v) ||
        throw(ArgumentError("the direction's blocks are $(keys(v)); need $(keys(θ))"))
    return NamedTuple{keys(θ)}(
        Tuple(
            b in (:Q, :P0) ? _sym_part(θ[b] .+ α .* v[b]) : θ[b] .+ α .* v[b] for
            b in keys(θ)
        ),
    )
end

# The plug-in model with the state model's blocks set to `θ` (the emission and
# the blocks not in `θ` as they are).
function _with_parameters(
    lds::LinearDynamicalSystem{T,<:GaussianStateModel{T},<:GaussianObservationModel{T}},
    θ::NamedTuple,
) where {T<:Real}
    sm, om = lds.state_model, lds.obs_model
    get_(name, current) = haskey(θ, name) ? θ[name] : current
    state = GaussianStateModel(;
        A=Matrix{T}(get_(:A, sm.A)),
        Q=Matrix{T}(get_(:Q, sm.Q)),
        b=Vector{T}(get_(:b, sm.b)),
        x0=Vector{T}(get_(:x0, sm.x0)),
        P0=Matrix{T}(get_(:P0, sm.P0)),
        B0=Matrix{T}(get_(:B0, sm.B0)),
        B=Matrix{T}(get_(:B, sm.B)),
    )
    emission = GaussianObservationModel(;
        C=copy(om.C),
        R=copy(om.R),
        d=copy(om.d),
        D=copy(om.D),
        R_diagonal=om.R_diagonal,
        R_blocks=om.R_blocks === nothing ? nothing : [copy(b) for b in om.R_blocks],
    )
    return LinearDynamicalSystem(state, emission)
end

# The cache at the parameters `θ`, on the same trials.
function _recache(cache::MarginalCache, θ::NamedTuple)
    return _information_cache(_with_parameters(cache.lds, θ), cache.data)
end

#= A reference for the observed information along `v`: central differences of
the score, `−(∇ℓ(θ + h v) − ∇ℓ(θ − h v)) / 2h`, two E-steps. For tests, and
for developing what uses the information before the exact operator exists. =#
function _fd_information_mul(cache::MarginalCache, v::NamedTuple; h::Real=1e-5)
    θ = _parameter_values(cache)
    plus = marginal_score(_recache(cache, _step_parameters(θ, v, h)))
    minus = marginal_score(_recache(cache, _step_parameters(θ, v, -h)))
    return NamedTuple{keys(θ)}(Tuple(-(plus[b] .- minus[b]) ./ (2h) for b in keys(θ)))
end

"""
    observed_information_mul(cache, v) -> NamedTuple

The observed information of the marginal log-likelihood along a direction,
`−∇²ℓ(θ) v`, for `v` a `NamedTuple` with one entry per block the model has
(the blocks of [`marginal_score`](@ref), in its order and shapes; `Q` and `P0`
entries symmetric). The result has the same layout, and pairs with `v` by the
sum of Frobenius products. A placeholder by central differences of the score
until the tangent smoother replaces it (docs/dev/group-priors/PLAN.md, S2).
"""
function observed_information_mul(cache::MarginalCache, v::NamedTuple)
    return _fd_information_mul(cache, v)
end
