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
[`marginal_nll`](@ref), [`marginal_score`](@ref) and
[`observed_information_mul`](@ref); the last builds the tangent smoother's
factorizations (one per trial length) on its first call and keeps them here.
"""
struct MarginalCache{T<:Real,L<:LinearDynamicalSystem{T},D<:Data{T}}
    lds::L
    data::D
    tfs::TrialFilterSmooth{T}
    sws_pool::Vector{SmoothWorkspace{T}}
    suf::SufficientStatistics{T}
    nll::T
    # whether the emission's noise covariance `R` is among the parameters
    noise::Bool
    # the tangent smoother's factorizations, built on first use (`_tangent_state`)
    tangent::Base.RefValue{Any}
    lock::ReentrantLock
end

function MarginalCache(lds, data, tfs, sws_pool, suf, nll; noise::Bool=false)
    return MarginalCache(
        lds, data, tfs, sws_pool, suf, nll, noise, Ref{Any}(nothing), ReentrantLock()
    )
end

# The same cache with `R` among its parameters, or not.
function _with_noise(cache::MarginalCache, noise::Bool)
    cache.noise == noise && return cache
    return MarginalCache(
        cache.lds, cache.data, cache.tfs, cache.sws_pool, cache.suf, cache.nll; noise
    )
end

const _InformationEmission{T} = Union{
    GaussianObservationModel{T},StructuredGaussianObservationModel{T}
}

"""
    information_cache(lds, y; ux0=nothing, ux=nothing, uy=nothing, noise=false)
        -> MarginalCache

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

With `noise=true` the emission's noise covariance `R` joins the state model's
blocks as a parameter: [`marginal_score`](@ref) and
[`observed_information_mul`](@ref) then have an `R` block, last. The rest of
the emission (`C`, `d`, `D`) is held either way.

The arrays are copied, so later changes to `lds` do not reach the cache. The
cache holds one exact E-step (one covariance per trial length, a mean per
trial). Refused: parameter groups (`depends_on`), composite, Poisson and spline
emissions, and LQR or switching models.
"""
function information_cache(
    lds::LinearDynamicalSystem{T,S,O},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    noise::Bool=false,
) where {T<:Real,S<:GaussianStateModel{T},O<:_InformationEmission{T}}
    plugin = _information_model(lds)
    return _information_cache(plugin, Data(plugin, y; ux0=ux0, ux=ux, uy=uy); noise)
end

#= The cache of a plug-in model (a plain Gaussian LDS without priors, as
`_information_model` makes) on `data`. The NLL is minus the bound at the exact
posterior, which is the marginal log-likelihood when no prior enters (to
rounding; the Kalman filter's `loglikelihood` is the same number). =#
function _information_cache(
    plugin::LinearDynamicalSystem{T,<:GaussianStateModel{T},<:GaussianObservationModel{T}},
    data::Data{T};
    noise::Bool=false,
) where {T<:Real}
    suf, tfs, sws_pool = _estep_once(plugin, data)
    entropy = sum(fs.entropy for fs in tfs.FilterSmooths; init=zero(T))
    nll = -elbo!(plugin, suf, sws_pool[1], entropy)
    return MarginalCache(plugin, data, tfs, sws_pool, suf, T(nll); noise)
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

const _SCORE_BLOCKS = (:A, :b, :B, :Q, :x0, :B0, :P0, :R)
# The blocks that are symmetric matrices.
const _SYMMETRIC_BLOCKS = (:Q, :P0, :R)

#= The expected sufficient sums the score is linear in, for one trial or a sum
of trials. With `z_t = [x_t; 1; u_t]`, over the transitions `t → t + 1`:
`Szz = Σ E[z_t z_t']`, `Sxz = Σ E[x_{t+1} z_t']`, `Sxx = Σ E[x_{t+1} x_{t+1}']`,
`N` the count; over the first states: `r1 = Σ (x̄_1 − μ_1)`,
`r1u = Σ (x̄_1 − μ_1) u0'`, `S0 = Σ E[(x_1 − μ_1)(x_1 − μ_1)']`, `n` the count;
and for the noise covariance, over every observation: `See = Σ E[e_t e_t']`,
`e_t = y_t − d − D v_t − C x_t`, `Nobs` the count (`See` empty and `Nobs` zero
when it is not asked for). =#
struct _ScoreMoments{T<:Real}
    Szz::Matrix{T}
    Sxz::Matrix{T}
    Sxx::Matrix{T}
    N::T
    r1::Vector{T}
    r1u::Matrix{T}
    S0::Matrix{T}
    n::T
    See::Matrix{T}
    Nobs::T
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
        a.See .+ b.See,
        a.Nobs + b.Nobs,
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

# A trial's observations less the emission's offset and inputs, `y − d − D v`.
function _trial_observations(cache::MarginalCache{T}, n::Int) where {T<:Real}
    om = cache.lds.obs_model
    Y = Matrix{T}(cache.data.y[n]) .- om.d
    size(om.D, 2) > 0 && (Y .-= om.D * cache.data.uy[n])
    all(isfinite, Y) ||
        throw(ArgumentError("the noise covariance's block needs observations without gaps"))
    return Y
end

function _trial_moments(
    cache::MarginalCache{T}, n::Int, sums::IdDict{Any,Any}; noise::Bool=cache.noise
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
    See, Nobs = zeros(T, 0, 0), zero(T)
    if noise
        C = cache.lds.obs_model.C
        E = _trial_observations(cache, n) .- C * x
        See = E * E' .+ C * (after .+ first) * C'
        Nobs = T(steps)
    end
    return _ScoreMoments{T}(
        Szz, Sxz, Sxx, T(steps - 1), r1, r1 * u0', S0, one(T), See, Nobs
    )
end

_sym_part(X::AbstractMatrix) = Matrix(Symmetric((X .+ X') ./ 2))

# A symmetric matrix restricted to the entries the emission lets `R` have: all
# of them, its diagonal (`R_diagonal`) or its blocks (`R_blocks`).
function _noise_project(om::GaussianObservationModel, X::AbstractMatrix{T}) where {T<:Real}
    S = _sym_part(X)
    om.R_diagonal && return Matrix(Diagonal(diag(S)))
    blocks = om.R_blocks
    blocks === nothing && return S
    out = zeros(T, size(S))
    for block in blocks
        out[block, block] .= view(S, block, block)
    end
    return out
end

# Whether entry `(i, j)` of `R` is free.
function _noise_free(om::GaussianObservationModel, i::Int, j::Int)
    om.R_diagonal && return i == j
    blocks = om.R_blocks
    blocks === nothing && return true
    return any(block -> i in block && j in block, blocks)
end

# The score of the blocks asked for, from the sufficient sums.
function _score_from_moments(
    sm::GaussianStateModel{T}, s::_ScoreMoments{T}, blocks, om=nothing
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
        elseif block === :P0
            _sym_part((P0i * s.S0 * P0i .- s.n .* P0i) ./ 2)
        else # :R
            F = inv(cholesky(Symmetric(Matrix(om.R))))
            _noise_project(om, (F * s.See * F .- s.Nobs .* F) ./ 2)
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
    return Tuple(b for b in _SCORE_BLOCKS if b !== :R && present[b])
end
# The cache's blocks: the state model's, and `R` when it is a parameter.
function _model_blocks(cache::MarginalCache)
    blocks = _model_blocks(cache.lds.state_model)
    return cache.noise ? (blocks..., :R) : blocks
end

# `allow_noise`: whether `R` may be named for a cache without it.
function _score_blocks(cache::MarginalCache, blocks; allow_noise::Bool=false)
    present = _model_blocks(cache)
    blocks === nothing && return present
    requested = Tuple(Symbol(b) for b in blocks)
    for b in requested
        b in _SCORE_BLOCKS || throw(
            ArgumentError("unknown block :$b; the blocks are $(join(_SCORE_BLOCKS, ", "))"),
        )
        b in present && continue
        b === :R && allow_noise && continue
        reason = Dict(
            :B => "it has no dynamics inputs",
            :x0 => "its initial mean is B0 ux0",
            :B0 => "B0 has no columns",
            :R => "the cache was built without it (information_cache(...; noise=true))",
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
  states about `μ_1` and `n` the number of trials;
- `R` (for a cache built with `noise=true`, or when named):
  `½ (R⁻¹ S_e R⁻¹ − N R⁻¹)`, `S_e` the expected scatter of the observations'
  residuals and `N` their number, on the entries `R` may have (its diagonal
  with `R_diagonal`, its blocks with `R_blocks`).

The `Q`, `P0` and `R` blocks are symmetric matrices `G` with `dℓ = tr(G dQ)` for
every symmetric change `dQ`: entry `(i, j)` and `(j, i)` together give the
derivative along a change of both, so for the free entries of a symmetric
parameterisation an off-diagonal derivative is `2 G_ij`. They are differences
of large terms where `Q` (`P0`) is small: their relative error grows with the
condition number of `Q` (`P0`), to about 1e-5 at 1e6.

`blocks` selects and orders nothing: the result keeps the order above and
holds the blocks named (default: every block the model has; asking for one it
lacks is an error). With `per_trial=true` the result is `(; total, trials)`,
`trials` one such `NamedTuple` per trial, which sum to `total`.
"""
function marginal_score(
    cache::MarginalCache{T}; blocks=nothing, per_trial::Bool=false
) where {T<:Real}
    sm, om = cache.lds.state_model, cache.lds.obs_model
    names = _score_blocks(cache, blocks; allow_noise=true)
    noise = :R in names
    sums = IdDict{Any,Any}()
    ntrials = length(cache.data.tsteps)
    if !per_trial
        # One running sum: a trial's moments are `(k + 1 + m)²` each, too many
        # to hold for hundreds of trials at a large `k`.
        total = _trial_moments(cache, 1, sums; noise)
        for n in 2:ntrials
            total = _add_moments(total, _trial_moments(cache, n, sums; noise))
        end
        return _score_from_moments(sm, total, names, om)
    end
    moments = [_trial_moments(cache, n, sums; noise) for n in 1:ntrials]
    total = reduce(_add_moments, moments)
    score = _score_from_moments(sm, total, names, om)
    trials = [_score_from_moments(sm, mom, names, om) for mom in moments]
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
function _parameter_values(cache::MarginalCache{T}) where {T<:Real}
    θ = _parameter_values(cache.lds.state_model)
    return cache.noise ? merge(θ, (R=Matrix{T}(cache.lds.obs_model.R),)) : θ
end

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
            b in _SYMMETRIC_BLOCKS ? _sym_part(θ[b] .+ α .* v[b]) : θ[b] .+ α .* v[b] for
            b in keys(θ)
        ),
    )
end

# The plug-in model with the blocks set to `θ` (the rest of the emission and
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
        R=Matrix{T}(get_(:R, om.R)),
        d=copy(om.d),
        D=copy(om.D),
        R_diagonal=om.R_diagonal,
        R_blocks=om.R_blocks === nothing ? nothing : [copy(b) for b in om.R_blocks],
    )
    return LinearDynamicalSystem(state, emission)
end

# The cache at the parameters `θ`, on the same trials.
function _recache(cache::MarginalCache, θ::NamedTuple)
    return _information_cache(_with_parameters(cache.lds, θ), cache.data; noise=cache.noise)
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

# ----------------------------------------------------------------------------
# The observed information, by the tangent smoother (PLAN.md §2, S2)
# ----------------------------------------------------------------------------

#= The posterior of a trial's latent path is `N(J⁻¹h, J⁻¹)` with `J` block
tridiagonal (resource §2): with `Ω = Q⁻¹`, `F = R⁻¹`, `c_t = b + B u_t` and
`μ_1 = x0` or `B0 u0`,

    J_11 += P0⁻¹,                   h_1 += P0⁻¹ μ_1
    J_tt += C'F C,                  h_t += C'F (y_t − d − D v_t)
    J_tt += A'Ω A  (t < L),         h_t += −A'Ω c_t        (t < L)
    J_tt += Ω      (t > 1),         h_t += Ω c_{t−1}       (t > 1)
    J_{t+1,t} = −Ω A = E.

`J` does not depend on the data or the inputs, so the trials of one length `L`
share it: one factorization per length (a bucket), `D_1 = J_11`,
`L_t = E D_t⁻¹`, `D_{t+1} = J_{t+1,t+1} − L_t E'`, and its selected inverse
`V_LL = D_L⁻¹`, `V_{t+1,t} = −V_{t+1,t+1} L_t`,
`V_tt = D_t⁻¹ + L_t' V_{t+1,t+1} L_t`.

Along a direction `v` of the state model's parameters the score's moments move
through the posterior: the mean by `ẋ = J⁻¹(ḣ − J̇ x̄)` (one solve per trial,
all the trials of a bucket at once) and the covariances by the tangent of the
factorization and of the selected inverse (once per bucket). The observed
information along `v` is minus the derivative of the score, the product rule
on `_score_from_moments`: its explicit dependence on the parameters plus its
dependence on the moments. The emission (`C`, `R`, `d`, `D`) is held, so the
data enter only through `x̄`. =#

struct _TangentBucket{T<:Real}
    trials::Vector{Int}
    Dinv::Array{T,3}    # D_t⁻¹, k × k × L
    Lf::Array{T,3}      # L_t = E D_t⁻¹, k × k × (L − 1)
    V::Array{T,3}       # V_tt, k × k × L
end

struct _TangentState{T<:Real}
    Ω::Matrix{T}            # Q⁻¹
    P0i::Matrix{T}          # P0⁻¹
    E::Matrix{T}            # J_{t+1,t} = −Ω A
    buckets::Vector{_TangentBucket{T}}
    moments::_ScoreMoments{T}   # the score's moments, summed over the trials
    mu1::Matrix{T}          # each trial's initial mean, k × ntrials
    F::Matrix{T}            # R⁻¹ when `R` is a parameter, else empty
end

# The factorization and selected inverse of the `J` of trials of length `L`.
function _tangent_bucket(
    trials::Vector{Int},
    L::Int,
    CFC::Matrix{T},
    AΩA::Matrix{T},
    Ω::Matrix{T},
    P0i::Matrix{T},
    E::Matrix{T},
) where {T<:Real}
    k = size(Ω, 1)
    Dinv = zeros(T, k, k, L)
    Lf = zeros(T, k, k, max(L - 1, 0))
    V = zeros(T, k, k, L)
    function block(t)
        return CFC .+ (t < L ? AΩA : zero(T)) .+ (t > 1 ? Ω : zero(T)) .+
               (t == 1 ? P0i : zero(T))
    end
    D = block(1)
    for t in 1:L
        Dinv[:, :, t] .= _sym_part(inv(cholesky(Symmetric(_sym_part(D)))))
        t == L && break
        Lt = E * view(Dinv, :, :, t)
        Lf[:, :, t] .= Lt
        D = block(t + 1) .- Lt * E'
    end
    V[:, :, L] .= view(Dinv, :, :, L)
    for t in (L - 1):-1:1
        Lt = view(Lf, :, :, t)
        V[:, :, t] .= _sym_part(view(Dinv, :, :, t) .+ Lt' * view(V, :, :, t + 1) * Lt)
    end
    return _TangentBucket{T}(trials, Dinv, Lf, V)
end

#= The tangent smoother's state of `cache`, built once. Every call takes the
cache's lock, also to read it: a read outside the lock would race with the
first build when two tasks start on one cache, and the lock costs nothing next
to a product. =#
function _tangent_state(cache::MarginalCache{T}) where {T<:Real}
    return lock(cache.lock) do
        cache.tangent[] === nothing && (cache.tangent[] = _build_tangent_state(cache))
        return cache.tangent[]::_TangentState{T}
    end
end

#= The condition numbers of `Q` and `P0`. The score's and the information's
`Q` and `P0` blocks multiply expected scatters by up to three factors of `Q⁻¹`
(`P0⁻¹`), and along a direction where `Q` is small the result is a small
difference of large terms: their relative error grows like `eps · cond³`, about
1e-6 at a condition number of 1e4 and of order one at 1e6 (`P0` likewise). =#
const _CONDITION_LIMIT = 1e4

function _block_conditioning(sm::GaussianStateModel)
    return map((Q=sm.Q, P0=sm.P0)) do X
        λ = eigvals(Symmetric(Matrix(X)))
        first(λ) > 0 ? last(λ) / first(λ) : oftype(float(last(λ)), Inf)
    end
end
function _block_conditioning(cache::MarginalCache)
    out = _block_conditioning(cache.lds.state_model)
    cache.noise || return out
    λ = eigvals(Symmetric(Matrix(cache.lds.obs_model.R)))
    return merge(out, (R=first(λ) > 0 ? last(λ) / first(λ) : oftype(float(last(λ)), Inf),))
end

# A warning for each of the blocks named whose condition number is above the limit.
function _warn_conditioning(conditioning::NamedTuple, blocks; context::AbstractString)
    for b in keys(conditioning)
        (b in blocks && conditioning[b] > _CONDITION_LIMIT) || continue
        @warn(
            "$context: $b has condition number $(round(conditioning[b]; sigdigits=3)) " *
                "(above $(_CONDITION_LIMIT)); its blocks of the information and the " *
                "score lose accuracy (a relative error of about eps · cond³)"
        )
    end
    return nothing
end

function _build_tangent_state(cache::MarginalCache{T}) where {T<:Real}
    sm, om = cache.lds.state_model, cache.lds.obs_model
    A = Matrix{T}(sm.A)
    Ω = _sym_part(inv(cholesky(Symmetric(Matrix{T}(sm.Q)))))
    P0i = _sym_part(inv(cholesky(Symmetric(Matrix{T}(sm.P0)))))
    C = Matrix{T}(om.C)
    CFC = _sym_part(C' * (cholesky(Symmetric(Matrix{T}(om.R))) \ C))
    AΩA = _sym_part(A' * Ω * A)
    E = -Ω * A
    tsteps = cache.data.tsteps
    lengths = sort!(unique(tsteps))
    buckets = [
        _tangent_bucket(findall(==(L), tsteps), L, CFC, AΩA, Ω, P0i, E) for L in lengths
    ]
    sums = IdDict{Any,Any}()
    moments = _trial_moments(cache, 1, sums)
    for n in 2:length(tsteps)
        moments = _add_moments(moments, _trial_moments(cache, n, sums))
    end
    ntrials = length(tsteps)
    mu1 = if isempty(sm.B0)
        repeat(Vector{T}(sm.x0), 1, ntrials)
    else
        Matrix{T}(sm.B0) * cache.data.ux0
    end
    F = if cache.noise
        _sym_part(inv(cholesky(Symmetric(Matrix{T}(om.R)))))
    else
        zeros(T, 0, 0)
    end
    return _TangentState{T}(Ω, P0i, E, buckets, moments, mu1, F)
end

# What a direction does to the canonical form: the blocks of `J̇` and `Ė`, and
# the pieces of `ḣ`.
struct _DirectionTerms{T<:Real}
    Ω̇::Matrix{T}            # d(Q⁻¹) = −Ω δQ Ω
    P0i̇::Matrix{T}          # d(P0⁻¹)
    trans::Matrix{T}        # d(A'ΩA), added to J̇_tt for t < L
    Ė::Matrix{T}            # d(−ΩA)
    δA::Matrix{T}
    δb::Vector{T}
    δB::Matrix{T}
    δμ::Union{Vector{T},Matrix{T}}   # δx0, or δB0
    # with `R` a parameter: d(R⁻¹) = −F δR F, C'Ḟ and C'ḞC (added to every J̇_tt)
    Ḟ::Matrix{T}
    CḞ::Matrix{T}
    obs::Matrix{T}
end

function _direction_terms(
    sm::GaussianStateModel{T}, st::_TangentState{T}, v::NamedTuple, om=nothing
) where {T<:Real}
    k, m = size(sm.A, 1), size(sm.B, 2)
    A, Ω, P0i = Matrix{T}(sm.A), st.Ω, st.P0i
    δA = Matrix{T}(v.A)
    δb = Vector{T}(v.b)
    δB = m > 0 ? Matrix{T}(v.B) : zeros(T, k, 0)
    Ω̇ = -Ω * _sym_part(Matrix{T}(v.Q)) * Ω
    P0i̇ = -P0i * _sym_part(Matrix{T}(v.P0)) * P0i
    ΩδA = Ω * δA
    trans = _sym_part(δA' * Ω * A .+ A' * ΩδA .+ A' * Ω̇ * A)
    Ė = -Ω̇ * A .- ΩδA
    δμ = isempty(sm.B0) ? Vector{T}(v.x0) : Matrix{T}(v.B0)
    Ḟ, CḞ, obs = zeros(T, 0, 0), zeros(T, k, 0), zeros(T, 0, 0)
    if haskey(v, :R)
        C = Matrix{T}(om.C)
        Ḟ = -st.F * _noise_project(om, Matrix{T}(v.R)) * st.F
        CḞ = C' * Ḟ
        obs = _sym_part(CḞ * C)
    end
    return _DirectionTerms{T}(Ω̇, P0i̇, trans, Ė, δA, δb, δB, δμ, Ḟ, CḞ, obs)
end

# J̇_tt of a trial of length L.
function _jdot!(out::Matrix{T}, d::_DirectionTerms{T}, t::Int, L::Int) where {T<:Real}
    fill!(out, zero(T))
    isempty(d.obs) || (out .+= d.obs)
    t < L && (out .+= d.trans)
    t > 1 && (out .+= d.Ω̇)
    t == 1 && (out .+= d.P0i̇)
    return out
end

#= The tangents of the covariance sums of one bucket: `Σ_{t<L} V̇_tt`,
`Σ_{t>1} V̇_tt`, `Σ_t V̇_{t+1,t}` and `V̇_11`, by the tangent of the block
factorization and of the selected inverse:

    Ḋ_1 = J̇_11,   L̇_t = (Ė − L_t Ḋ_t) D_t⁻¹,   Ḋ_{t+1} = J̇_{t+1,t+1} − L̇_t E' − L_t Ė'
    V̇_LL = −D_L⁻¹ Ḋ_L D_L⁻¹,   V̇_{t+1,t} = −V̇_{t+1,t+1} L_t − V_{t+1,t+1} L̇_t
    V̇_tt = −D_t⁻¹ Ḋ_t D_t⁻¹ + L̇_t' V_{t+1,t+1} L_t + L_t' V̇_{t+1,t+1} L_t + L_t' V_{t+1,t+1} L̇_t
=#
function _covariance_tangent(
    bk::_TangentBucket{T}, st::_TangentState{T}, d::_DirectionTerms{T}
) where {T<:Real}
    k, _, L = size(bk.V)
    E = st.E
    Ḋ = zeros(T, k, k, L)
    J̇ = zeros(T, k, k)
    _jdot!(J̇, d, 1, L)
    Ḋ[:, :, 1] .= J̇
    L̇ = zeros(T, k, k)
    for t in 1:(L - 1)
        Lt, Dinv = view(bk.Lf, :, :, t), view(bk.Dinv, :, :, t)
        L̇ .= (d.Ė .- Lt * view(Ḋ, :, :, t)) * Dinv
        _jdot!(J̇, d, t + 1, L)
        Ḋ[:, :, t + 1] .= _sym_part(J̇ .- L̇ * E' .- Lt * d.Ė')
    end
    before, after, lag = zeros(T, k, k), zeros(T, k, k), zeros(T, k, k)
    DinvL = view(bk.Dinv, :, :, L)
    V̇next = _sym_part(-DinvL * view(Ḋ, :, :, L) * DinvL)
    L > 1 && (after .+= V̇next)
    for t in (L - 1):-1:1
        Lt, Dinv = view(bk.Lf, :, :, t), view(bk.Dinv, :, :, t)
        Vnext = view(bk.V, :, :, t + 1)
        L̇ .= (d.Ė .- Lt * view(Ḋ, :, :, t)) * Dinv
        VL̇ = Vnext * L̇
        lag .-= V̇next * Lt .+ VL̇
        X = Lt' * VL̇
        V̇t = -Dinv * view(Ḋ, :, :, t) * Dinv .+ X .+ X' .+ Lt' * V̇next * Lt
        V̇t = _sym_part(V̇t)
        before .+= V̇t
        t > 1 && (after .+= V̇t)
        V̇next = V̇t
    end
    return before, after, lag, V̇next
end

#= The mean tangents `ẋ = J⁻¹(ḣ − J̇ x̄)` of the trials `ns` of a bucket, as a
`k × N × L` array, with their means `X` and inputs `U` (`m × N × L`) beside.
The forward and back substitution of the block factorization take every trial
of the chunk as one matrix right-hand side. =#
function _mean_tangent(
    cache::MarginalCache{T},
    bk::_TangentBucket{T},
    st::_TangentState{T},
    d::_DirectionTerms{T},
    ns::AbstractVector{Int},
) where {T<:Real}
    sm = cache.lds.state_model
    k, _, L = size(bk.V)
    m = size(sm.B, 2)
    N = length(ns)
    A, b, B = Matrix{T}(sm.A), Vector{T}(sm.b), Matrix{T}(sm.B)
    Ω = st.Ω
    X = zeros(T, k, N, L)
    U = zeros(T, m, N, L)
    for (j, n) in enumerate(ns)
        X[:, j, :] .= cache.tfs[n].x_smooth
        m > 0 && (U[:, j, :] .= view(cache.data.ux[n], :, 1:L))
    end
    μ1 = st.mu1[:, ns]
    δμ1 = if d.δμ isa Vector
        repeat(d.δμ, 1, N)
    else
        d.δμ * view(cache.data.ux0, :, ns)
    end
    # ḣ's pieces: dc_t = −(δA'Ω + A'Ω̇) c_t − A'Ω ċ_t and its successor's Ω̇ c_t + Ω ċ_t
    out_scale = d.δA' * Ω .+ A' * d.Ω̇
    AΩ = A' * Ω
    R = zeros(T, k, N, L)
    J̇ = zeros(T, k, k)
    for t in 1:L
        Rt = view(R, :, :, t)
        if t < L
            Ct = b .+ B * view(U, :, :, t)
            Ċt = d.δb .+ d.δB * view(U, :, :, t)
            Rt .-= out_scale * Ct .+ AΩ * Ċt
            view(R, :, :, t + 1) .+= d.Ω̇ * Ct .+ Ω * Ċt
        end
        if t == 1
            Rt .+= d.P0i̇ * μ1 .+ st.P0i * δμ1
        end
        _jdot!(J̇, d, t, L)
        Rt .-= J̇ * view(X, :, :, t)
        t > 1 && (Rt .-= d.Ė * view(X, :, :, t - 1))
        t < L && (Rt .-= d.Ė' * view(X, :, :, t + 1))
    end
    # with `R` a parameter, the observations' residuals `e_t = y_t − d − D v_t −
    # C x̄_t` of the chunk (p × N × L): `ḣ_t − J̇ᵒᵇˢ x̄_t = C'Ḟ e_t`
    Ē = zeros(T, 0, 0, 0)
    if cache.noise
        C = cache.lds.obs_model.C
        Ē = zeros(T, size(C, 1), N, L)
        for (j, n) in enumerate(ns)
            Ē[:, j, :] .= _trial_observations(cache, n) .- C * view(X, :, j, :)
        end
        if !isempty(d.Ḟ)
            for t in 1:L
                # `J̇ᵒᵇˢ x̄_t` was taken off with the rest of `J̇_tt` above
                view(R, :, :, t) .+= d.CḞ * (view(Ē, :, :, t) .+ C * view(X, :, :, t))
            end
        end
    end
    # forward substitution, then back substitution, in place
    for t in 1:(L - 1)
        view(R, :, :, t + 1) .-= view(bk.Lf, :, :, t) * view(R, :, :, t)
    end
    R[:, :, L] .= view(bk.Dinv, :, :, L) * view(R, :, :, L)
    for t in (L - 1):-1:1
        R[:, :, t] .=
            view(bk.Dinv, :, :, t) * view(R, :, :, t) .-
            view(bk.Lf, :, :, t)' * view(R, :, :, t + 1)
    end
    return R, X, U, μ1, δμ1, Ē
end

# The trials of a bucket are taken this many at a time, so that the mean
# tangents' `k × N × L` arrays stay small.
const _TANGENT_CHUNK = 64

#= The tangents of the score's moments along `d`, summed over the trials. =#
function _moment_tangent(
    cache::MarginalCache{T}, st::_TangentState{T}, d::_DirectionTerms{T}
) where {T<:Real}
    sm = cache.lds.state_model
    k, m = size(sm.A, 1), size(sm.B, 2)
    q0 = size(cache.data.ux0, 1)
    w = k + 1 + m
    x, one_, u = 1:k, k + 1, (k + 2):w
    Szz, Sxz, Sxx = zeros(T, w, w), zeros(T, k, w), zeros(T, k, k)
    r1, r1u, S0 = zeros(T, k), zeros(T, k, isempty(sm.B0) ? 0 : q0), zeros(T, k, k)
    C = cache.lds.obs_model.C
    # with `R` a parameter: Σ_t V̇_tt and Σ_t ẋ_t e_t', which make `Ṡee`
    V̇all, Ẋe = zeros(T, k, k), zeros(T, k, cache.noise ? size(C, 1) : 0)
    for bk in st.buckets
        L = size(bk.V, 3)
        nb = T(length(bk.trials))
        before, after, lag, first = _covariance_tangent(bk, st, d)
        view(Szz, x, x) .+= nb .* before
        Sxx .+= nb .* after
        view(Sxz, :, x) .+= nb .* lag
        S0 .+= nb .* first
        cache.noise && (V̇all .+= nb .* (after .+ first))
        for start in 1:_TANGENT_CHUNK:length(bk.trials)
            ns = bk.trials[start:min(start + _TANGENT_CHUNK - 1, end)]
            Ẋ, X, U, μ1, δμ1, Ē = _mean_tangent(cache, bk, st, d, ns)
            cache.noise && (Ẋe .+= reshape(Ẋ, k, :) * reshape(Ē, size(Ē, 1), :)')
            if L > 1
                Xp = reshape(view(X, :, :, 1:(L - 1)), k, :)
                Ẋp = reshape(view(Ẋ, :, :, 1:(L - 1)), k, :)
                Xn = reshape(view(X, :, :, 2:L), k, :)
                Ẋn = reshape(view(Ẋ, :, :, 2:L), k, :)
                Ẋp_sum = vec(sum(Ẋp; dims=2))
                block = Ẋp * Xp'
                view(Szz, x, x) .+= block .+ block'
                view(Szz, x, one_) .+= Ẋp_sum
                view(Szz, one_, x) .+= Ẋp_sum
                view(Sxz, :, x) .+= Ẋn * Xp' .+ Xn * Ẋp'
                view(Sxz, :, one_) .+= vec(sum(Ẋn; dims=2))
                block = Ẋn * Xn'
                Sxx .+= block .+ block'
                if m > 0
                    Up = reshape(view(U, :, :, 1:(L - 1)), m, :)
                    cross = Ẋp * Up'
                    view(Szz, x, u) .+= cross
                    view(Szz, u, x) .+= cross'
                    view(Sxz, :, u) .+= Ẋn * Up'
                end
            end
            ṙ = view(Ẋ, :, :, 1) .- δμ1
            r = view(X, :, :, 1) .- μ1
            r1 .+= vec(sum(ṙ; dims=2))
            isempty(sm.B0) || (r1u .+= ṙ * view(cache.data.ux0, :, ns)')
            block = ṙ * r'
            S0 .+= block .+ block'
        end
    end
    See = zeros(T, 0, 0)
    if cache.noise
        CK = C * Ẋe
        See = _sym_part(C * V̇all * C' .- CK .- CK')
    end
    return _ScoreMoments{T}(Szz, Sxz, Sxx, zero(T), r1, r1u, S0, zero(T), See, zero(T))
end

#= Minus the derivative of the score along the direction: the product rule on
`_score_from_moments`, with `s` the moments and `ṡ` their tangents. =#
function _information_from_tangents(
    sm::GaussianStateModel{T},
    st::_TangentState{T},
    s::_ScoreMoments{T},
    ṡ::_ScoreMoments{T},
    d::_DirectionTerms{T},
    blocks,
    om=nothing,
) where {T<:Real}
    k, m = size(sm.A, 1), size(sm.B, 2)
    Ω, P0i = st.Ω, st.P0i
    W = hcat(Matrix{T}(sm.A), Vector{T}(sm.b), Matrix{T}(sm.B))
    Ẇ = hcat(d.δA, d.δb, d.δB)
    gW = d.Ω̇ * (s.Sxz .- W * s.Szz) .+ Ω * (ṡ.Sxz .- Ẇ * s.Szz .- W * ṡ.Szz)
    pairs = Pair{Symbol,Any}[]
    for block in blocks
        value = if block === :A
            -gW[:, 1:k]
        elseif block === :b
            -gW[:, k + 1]
        elseif block === :B
            -gW[:, (k + 2):(k + 1 + m)]
        elseif block === :Q
            S = s.Sxx .- W * s.Sxz' .- s.Sxz * W' .+ W * s.Szz * W'
            Ṡ =
                ṡ.Sxx .- Ẇ * s.Sxz' .- W * ṡ.Sxz' .- ṡ.Sxz * W' .- s.Sxz * Ẇ' .+
                Ẇ * s.Szz * W' .+ W * ṡ.Szz * W' .+ W * s.Szz * Ẇ'
            -_sym_part((d.Ω̇ * S * Ω .+ Ω * Ṡ * Ω .+ Ω * S * d.Ω̇ .- s.N .* d.Ω̇) ./ 2)
        elseif block === :x0
            -(d.P0i̇ * s.r1 .+ P0i * ṡ.r1)
        elseif block === :B0
            -(d.P0i̇ * s.r1u .+ P0i * ṡ.r1u)
        elseif block === :P0
            -_sym_part(
                (
                    d.P0i̇ * s.S0 * P0i .+ P0i * ṡ.S0 * P0i .+ P0i * s.S0 * d.P0i̇ .-
                    s.n .* d.P0i̇
                ) ./ 2,
            )
        else # :R
            F = st.F
            X = F * ṡ.See * F
            if !isempty(d.Ḟ)
                Y = d.Ḟ * s.See * F
                X = X .+ Y .+ Y' .- s.Nobs .* d.Ḟ
            end
            -_noise_project(om, X ./ 2)
        end
        push!(pairs, block => value)
    end
    return NamedTuple(pairs)
end

function _check_direction(cache::MarginalCache, v::NamedTuple)
    template = _parameter_values(cache)
    keys(v) == keys(template) || throw(
        ArgumentError(
            "the direction's blocks are $(keys(v)); the model's are $(keys(template))"
        ),
    )
    for b in keys(template)
        size(v[b]) == size(template[b]) || throw(
            DimensionMismatch(
                "the direction's block :$b is $(size(v[b])); the model's is " *
                "$(size(template[b]))",
            ),
        )
    end
    return nothing
end

function _information_mul(cache::MarginalCache{T}, v::NamedTuple) where {T<:Real}
    _check_direction(cache, v)
    st = _tangent_state(cache)
    sm, om = cache.lds.state_model, cache.lds.obs_model
    d = _direction_terms(sm, st, v, om)
    ṡ = _moment_tangent(cache, st, d)
    return _information_from_tangents(sm, st, st.moments, ṡ, d, _model_blocks(cache), om)
end

"""
    observed_information_mul(cache, v) -> NamedTuple
    observed_information_mul(cache, vs::AbstractVector) -> Vector

The observed information of the marginal log-likelihood along a direction,
`−∇²ℓ(θ) v`, exactly, by the tangent of the exact smoother
(docs/dev/group-priors/PLAN.md §2): along `v` the posterior mean of
every trial moves by one block-tridiagonal solve and the posterior covariance
by the tangent of its factorization and selected inverse (once per trial
length), and the score's sufficient sums with them; the result is minus the
derivative of [`marginal_score`](@ref)'s formulas, their own dependence on the
parameters included. The cost is about that of one E-step: one covariance
tangent per trial length (`O(k³ L)`) and one solve per trial (`O(k² L)`, all
the trials of a length as one matrix right-hand side).

`v` is a `NamedTuple` with one entry per block the model has: the blocks of
[`marginal_score`](@ref), in its order and shapes (`A`, `b`, `B`, `Q`, `x0` or
`B0`, `P0`), `Q` and `P0` entries symmetric. The result has the same layout
and pairs with `v` by the sum of the blocks' Frobenius products, so
`Σ_b ⟨v_b, out_b⟩` is the second derivative of `−ℓ` along `v`. The emission is
held (its values are those of the plug-in model).

With a vector of directions the products are spread over Julia's threads (one
direction per task); set BLAS to one thread for that. The factorizations are
built on the first call and kept in the cache; several tasks may share a cache.

The `Q` and `P0` parts multiply expected scatters by up to three factors of
`Q⁻¹` (`P0⁻¹`), so their accuracy falls with the conditioning of `Q` (`P0`):
a relative error of about `eps · cond³`, near 1e-6 at a condition number of 1e4
and of order one at 1e6. [`observed_information`](@ref) and
[`mean_summary`](@ref) warn above 1e4. [`marginal_score`](@ref)'s `Q` and
`P0` blocks lose accuracy in the same way, more slowly.
"""
function observed_information_mul(cache::MarginalCache, v::NamedTuple)
    return _information_mul(cache, v)
end

function observed_information_mul(cache::MarginalCache, vs::AbstractVector{<:NamedTuple})
    foreach(v -> _check_direction(cache, v), vs)
    _tangent_state(cache)
    out = Vector{Any}(undef, length(vs))
    tforeach(eachindex(vs)) do i
        out[i] = _information_mul(cache, vs[i])
    end
    return [o for o in out]
end

"""
    observed_information_mul!(out, cache, v) -> out

[`observed_information_mul`](@ref) into `out`, a `NamedTuple` of arrays laid
out as `v`.
"""
function observed_information_mul!(out::NamedTuple, cache::MarginalCache, v::NamedTuple)
    keys(out) == keys(v) ||
        throw(ArgumentError("out's blocks are $(keys(out)); v's are $(keys(v))"))
    result = _information_mul(cache, v)
    for b in keys(result)
        size(out[b]) == size(result[b]) ||
            throw(DimensionMismatch("out's block :$b is $(size(out[b]))"))
        copyto!(out[b], result[b])
    end
    return out
end

# The coordinates of the dense information: entrywise blocks column-major,
# `Q`, `P0` and `R` by their lower triangles (`R`'s free entries).
function _information_coordinates(template::NamedTuple, blocks, om=nothing)
    names = Tuple{Symbol,Vararg{Int}}[]
    for b in blocks
        value = template[b]
        if b in _SYMMETRIC_BLOCKS
            n = size(value, 1)
            for j in 1:n, i in j:n
                (b === :R && !_noise_free(om, i, j)) && continue
                push!(names, (b, i, j))
            end
        elseif value isa AbstractVector
            for i in eachindex(value)
                push!(names, (b, i))
            end
        else
            for j in axes(value, 2), i in axes(value, 1)
                push!(names, (b, i, j))
            end
        end
    end
    return names
end

# The direction of one coordinate (`E_ij + E_ji` for an off-diagonal entry of
# `Q` or `P0`).
function _coordinate_direction(template::NamedTuple, name)
    T = eltype(first(values(template)))
    v = map(zero, template)
    b = name[1]
    if length(name) == 2
        v[b][name[2]] = one(T)
    else
        i, j = name[2], name[3]
        v[b][i, j] = one(T)
        b in _SYMMETRIC_BLOCKS && (v[b][j, i] = one(T))
    end
    return v
end

# The pairing of a coordinate's direction with a result.
function _coordinate_value(out::NamedTuple, name)
    b = name[1]
    length(name) == 2 && return out[b][name[2]]
    i, j = name[2], name[3]
    (b in _SYMMETRIC_BLOCKS && i != j) && return out[b][i, j] + out[b][j, i]
    return out[b][i, j]
end

"""
    observed_information(cache; blocks=nothing) -> (; matrix, names, asymmetry, conditioning)

The dense observed information `−∇²ℓ(θ)` of the marginal log-likelihood over
the blocks named (default: every block the model has), one column per
coordinate by [`observed_information_mul`](@ref) (spread over Julia's
threads). For small models and for checks: it takes one product per
coordinate.

The coordinates are the entries of `A`, `b`, `B`, `x0` and `B0` (column-major),
and the lower triangles of `Q` and `P0`: the coordinate `(:Q, i, j)`, `i ≥ j`,
stands for the symmetric direction `E_ij + E_ji` (`E_ii` on the diagonal), so
that `c' matrix c` is the second derivative of `−ℓ` along the direction the
coefficients `c` make. `names` labels each coordinate, `(:A, i, j)`, `(:b, i)`,
`(:Q, i, j)`.

`matrix` is symmetrized. `asymmetry` is `‖M − M'‖ / ‖M‖` of the products as
computed, before that: round-off (about 1e-15) for a well-conditioned model,
and larger when `Q` or `P0` is ill-conditioned, where their blocks lose accuracy
(see [`observed_information_mul`](@ref)). `conditioning` holds the condition
numbers of `Q` and `P0`. A warning is given when a block named has a condition
number above 1e4, or when `asymmetry` is above 1e-8.
"""
function observed_information(cache::MarginalCache{T}; blocks=nothing) where {T<:Real}
    chosen = _score_blocks(cache, blocks)
    template = _parameter_values(cache)
    names = _information_coordinates(template, chosen, cache.lds.obs_model)
    n = length(names)
    _tangent_state(cache)
    M = zeros(T, n, n)
    tforeach(1:n) do c
        out = _information_mul(cache, _coordinate_direction(template, names[c]))
        for r in 1:n
            M[r, c] = _coordinate_value(out, names[r])
        end
    end
    scale = norm(M)
    asymmetry = scale > 0 ? norm(M .- M') / scale : zero(T)
    conditioning = _block_conditioning(cache)
    _warn_conditioning(conditioning, chosen; context="observed_information")
    asymmetry > 1e-8 && @warn(
        "observed_information: the products' relative asymmetry is " *
            "$(round(asymmetry; sigdigits=3)); the matrix is not accurate to more than that"
    )
    return (; matrix=_sym_part(M), names, asymmetry, conditioning)
end
