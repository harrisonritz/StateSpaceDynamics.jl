#=============================================================================
A switching LDS whose regimes share one constrained or kernel-prior emission.

    z_t | z_{t-1} ~ Categorical(A_{z_{t-1}, :})
    x_t | x_{t-1}, z_t ~ N(A_k x_{t-1} + b_k + B_k u_{t-1}, Q_k)
    y_t | x_t ~ N(Φ H x_t + d + D v_t, R),   vec H ~ N(0, I ⊗ Σ(w))

Only the dynamics switch. Every regime's `LinearDynamicalSystem` holds the same
`StructuredGaussianObservationModel` object (`shared_emission_slds`), so there
is one loading, one `q(H)`, one `R`, one set of emission weights. Each regime's
dynamics may carry the kernel priors of the LDS (`KernelIWPrior` on `Q_k`,
`KernelMNPrior` on `A_k`, `KernelInputPrior` on `B_k`), with a posterior of its
own; regimes whose priors hold the same `KernelPrior` object pool that prior's
weights and trees (`regime_priors`).

    Helpers:     shared_emission_slds, regime_priors
    E-step:      the SLDS's vLEM (`_vem_alternate!`), plus the per-timestep
                 terms of the parameters' posteriors (`_slds_parameter_offsets!`)
    M-step:      the chain, each regime's dynamics (`hyper=false`), the pooled
                 hyperparameter updates, the shared emission, one gauge step
    Bound:       the SLDS's trial terms + `_slds_prior_logdensity`
    Fit:         fit!(slds, y; ...), with the kernel LDS's `start_rounds` and
                 `callback`
    Accessors:   kernel_weights, kernel_unit_steps, kernel_priors,
                 dynamics_posterior, input_posterior, mean_coefficients
=============================================================================#

# A switching model whose regimes share a constrained or kernel-prior emission.
# (Without the diagonal `T`, which makes such a signature lose to `SLDS`'s own.)
const _StructuredSLDS = SLDS{
    <:Real,<:GaussianStateModel,<:StructuredGaussianObservationModel
}

# ----------------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------------

"""
    shared_emission_slds(obs_model, state_models; A, πₖ, A_prior=nothing,
                         πₖ_prior=nothing, fit_bool=nothing) -> SLDS

A switching LDS of `K = length(state_models)` regimes that share one constrained
or kernel-prior emission (`obs_model`, a [`ConstrainedGaussianObservationModel`](@ref),
[`KernelGaussianObservationModel`](@ref) or
[`ConstrainedKernelGaussianObservationModel`](@ref)): every regime's
`LinearDynamicalSystem` holds that same object, so the loading, its posterior
`q(H)`, the kernel weights, `R` (with `R_blocks`, `R_diagonal`, an `R_prior`),
`d` and `D` are one for the whole model, and only the dynamics switch. Each
`GaussianStateModel` gives one regime's `A_k`, `b_k`, `B_k`, `Q_k` (its own
object; `x0`, `P0`, `B0` are shared across regimes, as in every `SLDS`, and
fitted from all of them). `A` and `πₖ` are the discrete chain, `A_prior` and
`πₖ_prior` its optional Dirichlet concentrations (see [`SLDS`](@ref)).

`fit_bool` (a vector or the keyword form, as for `LinearDynamicalSystem`) is
used for every regime; `x0`, `P0` and the emission's slots must agree across
regimes in any case, while `A` and `Q` may be held in some regimes only (build
the regimes yourself for that, sharing the emission object).

Each regime's dynamics may carry the kernel priors of the LDS: a
[`KernelIWPrior`](@ref) on `Q_k`, a [`KernelMNPrior`](@ref) on `A_k`, a
[`KernelInputPrior`](@ref) on `B_k`. Each prior object belongs to one regime (it
holds that regime's posterior); whether the regimes share the priors'
hyperparameters (kernel weights and trees) is set by which `KernelPrior` objects
they hold, most easily through [`regime_priors`](@ref). Fit with
[`fit!`](@ref); a per-regime (switching) structured emission is not supported.
"""
function shared_emission_slds(
    obs_model::StructuredGaussianObservationModel{T},
    state_models::AbstractVector{<:GaussianStateModel{T}};
    A::AbstractMatrix,
    πₖ::AbstractVector,
    A_prior::Union{Nothing,AbstractMatrix}=nothing,
    πₖ_prior::Union{Nothing,AbstractVector}=nothing,
    fit_bool::Union{Nothing,Vector{Bool},NamedTuple}=nothing,
) where {T<:Real}
    K = length(state_models)
    K >= 1 || throw(ArgumentError("an SLDS needs at least one regime"))
    allunique(objectid.(state_models)) || throw(
        ArgumentError(
            "every regime needs its own GaussianStateModel object; the same object is " *
            "given for more than one regime",
        ),
    )
    ldss = [
        LinearDynamicalSystem(
            sm, obs_model; fit_bool=fit_bool === nothing ? nothing : copy(fit_bool)
        ) for sm in state_models
    ]
    slds = SLDS(;
        A=Matrix{T}(A),
        πₖ=Vector{T}(πₖ),
        LDSs=ldss,
        A_prior=A_prior === nothing ? nothing : Matrix{T}(A_prior),
        πₖ_prior=πₖ_prior === nothing ? nothing : Vector{T}(πₖ_prior),
    )
    validate_SLDS(slds)
    return slds
end

"""
    regime_priors(prior, K; shared=true) -> Vector

`K` copies of a kernel prior on one dynamics parameter, one per regime of a
switching model ([`shared_emission_slds`](@ref)): of a [`KernelIWPrior`](@ref)
(`Q`), a [`KernelMNPrior`](@ref) (`A`) or a [`KernelInputPrior`](@ref) (`B`).
Each copy has its own posterior state (`q(Q_k)`, `q(A_k)`, `q(B_k)`, the loading
it is seen through); `shared` decides the hyperparameters:

- `shared=true`: every copy holds the same [`KernelPrior`](@ref) objects (`Q`'s
  `prior`; `A`'s `rows` and `cols`; each input group's prior of `B`), and for
  `A` the same [`MNMeanBasis`](@ref) and mean scale `m`. The regimes' parameters
  are then `K` draws of one prior: each M-step fits the shared weights and trees
  once, to the regimes' posterior moments pooled (with their pooled counts), so a
  rarely visited regime stays regularized by the others. The mean's
  coefficients `q(β)`, `q(λ)` and group scales are pooled the same way (one
  `q(β)` shared by the regimes, its precision the sum of theirs).
- `shared=false`: deep copies; each regime fits its own weights, trees and mean
  from its own posterior.

The rule behind it, for priors built by hand: regimes whose priors hold the
same `KernelPrior` object pool its weights and trees, and distinct objects are
independent. For `A`, regimes that share both `rows` and `cols` share the prior's
mean (`m` and the `MNMeanBasis`, which must then be one object; `KernelMNPrior`'s
constructor copies the basis, so build such regimes with this function).
Pooled priors must agree on their options (`dof`, `projection`,
`latent_scale`, `mean`, `weight_iters`, `tree_every`, `start_rounds`, `sweeps`)
and on whether their parameter is fitted (`fit_bool`), and every regime's
`KernelIWPrior` on `Q` on `loading_iters` (the shared loading has one polish).
If any prior of a set of regimes linked by shared hyperparameters is not yet
fitted, the start alternates over the whole set (pre-fitted weights are kept
only when every prior of the set is fitted).
"""
function regime_priors(prior::KernelIWPrior{T,P}, K::Int; shared::Bool=true) where {T,P}
    K >= 1 || throw(ArgumentError("K must be at least 1"))
    shared || return [deepcopy(prior) for _ in 1:K]
    return [
        KernelIWPrior{T,P}(
            prior.prior,
            prior.dof,
            prior.projection,
            prior.weight_iters,
            prior.tree_every,
            prior.start_rounds,
            prior.loading_iters,
            copy(prior.loading),
            prior.posterior_dof,
            prior.count,
            prior.iteration,
        ) for _ in 1:K
    ]
end

function regime_priors(
    prior::KernelMNPrior{T,PU,PV}, K::Int; shared::Bool=true
) where {T,PU,PV}
    K >= 1 || throw(ArgumentError("K must be at least 1"))
    # a given prior (`set_given_prior!`) is for one LDS: the regimes' coupled
    # update of a shared mean does not take it
    prior.given === nothing || throw(
        ArgumentError(
            "a prior with a given prior on its mean (set_given_prior!) cannot be " *
            "copied to the regimes of a switching model; clear it first",
        ),
    )
    shared || return [deepcopy(prior) for _ in 1:K]
    return [
        KernelMNPrior{T,PU,PV}(
            prior.rows,
            prior.cols,
            prior.mean,
            prior.m,
            prior.projection,
            prior.latent_scale,
            prior.weight_iters,
            prior.tree_every,
            prior.start_rounds,
            prior.mean_basis,
            copy(prior.loading),
            prior.latent_ridge === nothing ? nothing : copy(prior.latent_ridge),
            prior.posterior,
            copy(prior.excess),
            prior.iteration,
            nothing,
            prior.m_var,
            copy(prior.m_cov),
        ) for _ in 1:K
    ]
end

function regime_priors(prior::KernelInputPrior{T}, K::Int; shared::Bool=true) where {T}
    K >= 1 || throw(ArgumentError("K must be at least 1"))
    shared || return [deepcopy(prior) for _ in 1:K]
    return [
        KernelInputPrior{T}(
            KernelPrior{T}[p for p in prior.priors],
            [copy(g) for g in prior.groups],
            Union{Nothing,Vector{Int}}[
                r === nothing ? nothing : copy(r) for r in prior.rows
            ],
            prior.projection,
            prior.weight_iters,
            prior.tree_every,
            prior.start_rounds,
            prior.sweeps,
            copy(prior.loading),
            copy(prior.mean),
            copy(prior.cov),
            prior.iteration,
        ) for _ in 1:K
    ]
end

# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------

# Distinct objects among `xs` (by identity), in order of first appearance, each
# with the positions it appears at.
function _identity_groups(xs)
    order = Any[]
    where_ = IdDict{Any,Vector{Int}}()
    for (i, x) in enumerate(xs)
        if haskey(where_, x)
            push!(where_[x], i)
        else
            where_[x] = [i]
            push!(order, x)
        end
    end
    return [x => where_[x] for x in order]
end

# A state model's kernel prior on Q, A or B, or nothing.
function _q_kernel(sm)
    return hasproperty(sm, :Q_prior) && sm.Q_prior isa KernelIWPrior ? sm.Q_prior : nothing
end
function _a_kernel(sm)
    return hasproperty(sm, :A_prior) && sm.A_prior isa KernelMNPrior ? sm.A_prior : nothing
end
function _b_kernel(sm)
    return if hasproperty(sm, :B_prior) && sm.B_prior isa KernelInputPrior
        sm.B_prior
    else
        nothing
    end
end

function _require_equal(values, what::String, members)
    allequal(values) || throw(
        ArgumentError(
            "regimes $(members) share the hyperparameters of their kernel priors on " *
            "$what, so those priors must agree on their options; they differ " *
            "($(values)). Build them with regime_priors(prior, K; shared=true)",
        ),
    )
    return nothing
end

"""
    _validate_shared_emission_slds(slds)

The rules of a switching model whose regimes share a constrained or
kernel-prior emission (see [`shared_emission_slds`](@ref)): those of its regimes
([`_validate_shared_emission_regimes`](@ref)), and no boundary factors.
"""
function _validate_shared_emission_slds(slds::SLDS)
    slds.boundaries === nothing || throw(
        ArgumentError(
            "boundary factors (set_boundaries!) are not supported for a switching LDS " *
            "with a constrained or kernel-prior emission",
        ),
    )
    return _validate_shared_emission_regimes(slds.LDSs)
end

"""
    _validate_shared_emission_regimes(ldss)

The rules of the regimes `ldss` of a model that share a constrained or
kernel-prior emission ([`SLDS`](@ref), [`ChangepointLDS`](@ref)): one emission
object, `GaussianStateModel`s of their own, no `depends_on`, `fit_bool`
agreeing on what the regimes share, kernel-prior objects of their own, and pooled
hyperparameters used consistently (each `KernelPrior` in one role, pooled
priors agreeing on their options, a shared `A` mean being one object).
"""
function _validate_shared_emission_regimes(ldss::AbstractVector)
    om = ldss[1].obs_model
    for (k, lds) in enumerate(ldss)
        lds.obs_model === om || throw(
            ArgumentError(
                "a constrained or kernel-prior emission in an SLDS is shared by every " *
                "regime: LDSs[$k].obs_model is not the object LDSs[1] holds. Build the " *
                "model with shared_emission_slds; a switching (per-regime) structured " *
                "emission is not supported",
            ),
        )
        lds.state_model isa GaussianStateModel || throw(
            ArgumentError(
                "a switching LDS with a constrained or kernel-prior emission needs " *
                "GaussianStateModel regimes; LDSs[$k] holds a " *
                "$(nameof(typeof(lds.state_model)))",
            ),
        )
        lds.state_model.depends_on === nothing || throw(
            ArgumentError(
                "`depends_on` is not supported for a switching LDS with a constrained " *
                "or kernel-prior emission (LDSs[$k] declares it)",
            ),
        )
    end
    sms = [lds.state_model for lds in ldss]
    allunique(objectid.(sms)) ||
        throw(ArgumentError("every regime needs its own GaussianStateModel object"))
    for name in (:A, :b, :B, :Q)
        arrays = [getfield(sm, name) for sm in sms]
        allunique(objectid.(arrays)) || throw(
            ArgumentError(
                "the regimes' `$name` must be arrays of their own; two regimes hold the " *
                "same array",
            ),
        )
    end
    shared_slots = [1; 2; 5:length(ldss[1].fit_bool)]
    for (k, lds) in enumerate(ldss)
        lds.fit_bool[shared_slots] == ldss[1].fit_bool[shared_slots] || throw(
            ArgumentError(
                "fit_bool: the regimes share x0, P0 and the emission, so their slots " *
                "$(shared_slots) must agree; LDSs[$k] differs from LDSs[1]",
            ),
        )
    end
    # Each prior object holds one regime's posterior.
    for (name, getter) in (("Q", _q_kernel), ("A", _a_kernel), ("B", _b_kernel))
        objs = [getter(sm) for sm in sms]
        present = [o for o in objs if o !== nothing]
        allunique(objectid.(present)) || throw(
            ArgumentError(
                "the regimes' kernel priors on $name must be objects of their own (each " *
                "holds its regime's posterior); share hyperparameters through the " *
                "KernelPrior objects they hold instead, with regime_priors",
            ),
        )
    end
    _validate_pooled_priors(ldss)
    return nothing
end

function _validate_pooled_priors(ldss)
    sms = [lds.state_model for lds in ldss]
    om = ldss[1].obs_model
    # Every KernelPrior object in one role.
    roles = IdDict{Any,Set{Symbol}}()
    note(p, role) = push!(get!(roles, p, Set{Symbol}()), role)
    om.prior === nothing || note(om.prior, :emission)
    om.R_prior isa KernelIWPrior && note(om.R_prior.prior, :R)
    for sm in sms
        kq, ka, kb = _q_kernel(sm), _a_kernel(sm), _b_kernel(sm)
        kq === nothing || note(kq.prior, :Q)
        if ka !== nothing
            note(ka.rows, :A)
            note(ka.cols, :A)
        end
        if kb !== nothing
            foreach(p -> note(p, :B), kb.priors)
        end
    end
    for (_, set) in roles
        length(set) == 1 || throw(
            ArgumentError(
                "a KernelPrior object is used as the prior of more than one parameter " *
                "($(sort!(collect(set)))): each object's weights and trees are fitted " *
                "for one parameter, shared across regimes only",
            ),
        )
    end
    # Q: pooled priors agree on their options, and the polish has one budget.
    qs = [(k, _q_kernel(sm)) for (k, sm) in enumerate(sms) if _q_kernel(sm) !== nothing]
    for (prior, idx) in _identity_groups([kq.prior for (_, kq) in qs])
        length(idx) > 1 || continue
        members = [qs[i][1] for i in idx]
        group = [qs[i][2] for i in idx]
        _require_equal([kq.dof for kq in group], "Q (dof)", members)
        for f in (:projection, :weight_iters, :tree_every, :start_rounds)
            _require_equal([getfield(kq, f) for kq in group], "Q ($f)", members)
        end
        _require_equal([ldss[k].fit_bool[4] for k in members], "Q (fit_bool)", members)
    end
    _require_equal(
        [kq.loading_iters for (_, kq) in qs],
        "Q (loading_iters, one loading polish)",
        first.(qs),
    )
    # A: rows and cols pooled consistently; a shared mean is one object.
    as = [(k, _a_kernel(sm)) for (k, sm) in enumerate(sms) if _a_kernel(sm) !== nothing]
    for getter in (ka -> ka.rows, ka -> ka.cols)
        for (_, idx) in _identity_groups([getter(ka) for (_, ka) in as])
            length(idx) > 1 || continue
            members = [as[i][1] for i in idx]
            group = [as[i][2] for i in idx]
            for f in (:projection, :latent_scale, :weight_iters, :tree_every, :start_rounds)
                _require_equal([getfield(ka, f) for ka in group], "A ($f)", members)
            end
            _require_equal([ldss[k].fit_bool[3] for k in members], "A (fit_bool)", members)
        end
    end
    mean_groups = _identity_groups([(ka.rows, ka.cols) for (_, ka) in as])
    for (_, idx) in mean_groups
        length(idx) > 1 || continue
        members = [as[i][1] for i in idx]
        group = [as[i][2] for i in idx]
        _require_equal([ka.mean for ka in group], "A (mean)", members)
        bases = [ka.mean_basis for ka in group]
        (all(isnothing, bases) || all(b -> b === bases[1], bases)) || throw(
            ArgumentError(
                "regimes $(members) share the receiver and sender kernel priors of A, so " *
                "they share its mean: their MNMeanBasis must be one object (or none). " *
                "KernelMNPrior copies the basis it is given; build the regimes' priors " *
                "with regime_priors(prior, K; shared=true)",
            ),
        )
    end
    basis_owner = IdDict{Any,Int}()
    for (g, (_, idx)) in enumerate(mean_groups), i in idx
        mb = as[i][2].mean_basis
        mb === nothing && continue
        owner = get!(basis_owner, mb, g)
        owner == g || throw(
            ArgumentError(
                "an MNMeanBasis object is shared by regimes whose priors on A do not " *
                "share both their receiver and sender kernel priors; a basis holds one " *
                "posterior q(β), so share it only with the whole prior (regime_priors)",
            ),
        )
    end
    # B: pooled input groups agree on their options.
    bs = [(k, _b_kernel(sm)) for (k, sm) in enumerate(sms) if _b_kernel(sm) !== nothing]
    pairs = [(k, kb, g) for (k, kb) in bs for g in eachindex(kb.priors)]
    for (_, idx) in _identity_groups([kb.priors[g] for (_, kb, g) in pairs])
        length(idx) > 1 || continue
        members = unique([pairs[i][1] for i in idx])
        group = [pairs[i][2] for i in idx]
        for f in (:projection, :weight_iters, :tree_every, :start_rounds, :sweeps)
            _require_equal([getfield(kb, f) for kb in group], "B ($f)", members)
        end
        _require_equal([pairs[i][2].rows[pairs[i][3]] for i in idx], "B (rows)", members)
        _require_equal([ldss[k].fit_bool[3] for k in members], "B (fit_bool)", members)
    end
    return nothing
end

# The ties a shared-emission SLDS can take: the emission is shared already, the
# initial state always; the dynamics are what switch.
function _check_shared_emission_ties(tied::AbstractVector{Symbol})
    dynamics = filter(in((:A, :b, :B, :Q)), tied)
    isempty(dynamics) || throw(
        ArgumentError(
            "tied_params: a switching LDS with a constrained or kernel-prior emission " *
            "switches its dynamics only, so $(dynamics) cannot be tied across regimes " *
            "(the emission's parameters are shared already); fit a " *
            "LinearDynamicalSystem for one set of dynamics",
        ),
    )
    return nothing
end

# ----------------------------------------------------------------------------
# The E-step: the parameters' posteriors in each regime's log-density
# ----------------------------------------------------------------------------

#= `E[log|Σ|] − log|Σ̃|` under `q(Σ) = IW(ν_q, ν_q Σ̃)` (`d × d`): what the
expected log-density of a Gaussian term with covariance `Σ` loses beyond the
plug-in at `Σ̃ = E[Σ⁻¹]⁻¹`, which already prices the quadratic exactly. =#
function _iw_logdet_gap(νq::T, d::Int) where {T<:Real}
    return d * log(νq / 2) - sum(digamma((νq - i + 1) / 2) for i in 1:d)
end

#= `W[c, e] = tr(Q⁻¹ Cov(B[:, c], B[:, e]))` (`m × m`), from the covariance of `vec B`
under `q(B)`: the expected transition log-density at an input `u` loses `½ u'W u` to
`B`'s uncertainty. =#
function _input_precision_spread(cov::AbstractMatrix{T}, Q::AbstractMatrix) where {T<:Real}
    k = size(Q, 1)
    m = size(cov, 1) ÷ k
    Qinv = _symmetric_inverse(Matrix{T}(Q))
    W = zeros(T, m, m)
    for e in 1:m, c in 1:m
        W[c, e] = dot(Qinv, view(cov, ((c - 1) * k + 1):(c * k), ((e - 1) * k + 1):(e * k)))
    end
    return Matrix(Symmetric((W .+ W') ./ 2))
end

"""
    _slds_parameter_offsets!(ll, lds, ux) -> ll

Add to a regime's per-timestep log-densities (`ll[t]`: the emission at `t` and
the transition into `t`) what the posteriors of its parameters add to their
expectation beyond the plug-in values the smoother's kernels give:

- a [`KernelIWPrior`](@ref) on `Q` (once started): `−½ (E[log|Q|] − log|Q̃|)` on
  every transition (`t ≥ 2`), the plug-in pricing `log|Q̃|`;
- a [`KernelInputPrior`](@ref) on `B`: `−½ u_{t−1}'W u_{t−1}` on every
  transition, `W` from `q(B)` ([`_input_precision_spread`](@ref));
- a `KernelIWPrior` on `R`: `−½ (E[log|R|] − log|R̃|)` at every `t`.

(`q(A)` and `q(H)` need nothing here: their terms depend on the latents, and the
kernels already carry them, `−½ x'Δx` beside the precision excesses.) These are
constant in the latents but not across regimes, so the discrete update needs
them, and the bound takes them per timestep, weighted by the responsibilities;
the priors' own bound terms then price only the prior side
(`_shared_emission_prior_counts!`). A no-op for a model without such priors (every
switching model but the shared-emission one).
"""
function _slds_parameter_offsets!(
    ll::AbstractVector{T}, lds::LinearDynamicalSystem, ux::Union{Nothing,AbstractMatrix}
) where {T<:Real}
    _emission_offsets!(ll, lds)
    lds.state_model isa GaussianStateModel || return ll
    return _transition_offsets!(ll, _transition_uncertainty(lds)..., ux)
end

# What the posteriors of `Q` and `B` take from a regime's transitions: the gap `E[log|Q|] −
# log|Q̃|` (zero without one) and the matrix `W` of `u'W u` (empty without one).
function _transition_uncertainty(lds::LinearDynamicalSystem{T}) where {T<:Real}
    sm = lds.state_model
    kq, kb = sm.Q_prior, sm.B_prior
    gap = if kq isa KernelIWPrior && isfinite(kq.posterior_dof)
        _iw_logdet_gap(T(kq.posterior_dof), lds.latent_dim)
    else
        zero(T)
    end
    W = if kb isa KernelInputPrior && !isempty(kb.cov)
        _input_precision_spread(kb.cov, sm.Q)
    else
        zeros(T, 0, 0)
    end
    return gap, W
end

# The part of `_slds_parameter_offsets!` that `q(R)` adds, at every timestep.
function _emission_offsets!(
    ll::AbstractVector{T}, lds::LinearDynamicalSystem
) where {T<:Real}
    om = lds.obs_model
    rp = hasproperty(om, :R_prior) ? om.R_prior : nothing
    if rp isa KernelIWPrior && isfinite(rp.posterior_dof)
        ll .-= _iw_logdet_gap(T(rp.posterior_dof), lds.obs_dim) / 2
    end
    return ll
end

# The part on every transition: `gap` from `q(Q)` (zero without one) and `W` from `q(B)`
# (empty without one).
function _transition_offsets!(
    ll::AbstractVector{T}, gap::T, W::AbstractMatrix{T}, ux::Union{Nothing,AbstractMatrix}
) where {T<:Real}
    n = length(ll)
    n >= 2 || return ll
    view(ll, 2:n) .-= gap / 2
    (isempty(W) || ux === nothing) && return ll
    for t in 2:n
        u = view(ux, :, t - 1)
        ll[t] -= dot(u, W, u) / 2
    end
    return ll
end

# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

#= The statistics of one E-step: each regime's responsibility-weighted ones (its
dynamics) and the unweighted ones over every regime (the shared emission, the
initial state and the moment gauge), whose emission blocks are the weighted
ones summed over the regimes. The weighted aggregations run in parallel over the
regimes, each on its own workspace; the unweighted one chunks its trials by the
trial count, so neither depends on the thread count. =#
function _shared_emission_statistics!(
    sufs::AbstractVector,
    suf_all::SufficientStatistics{T},
    slds::SLDS{T},
    tfs::TrialFilterSmooth{T},
    data::Data{T},
    weights_of,
    sws_pool::Vector{SmoothWorkspace{T}},
    sws_all::SmoothWorkspace{T},
) where {T<:Real}
    K = length(slds.LDSs)
    n = max(1, min(K, length(sws_pool)))
    chunk = cld(K, n)
    tforeach(1:n) do i
        local lo, hi
        lo = (i - 1) * chunk + 1
        hi = min(i * chunk, K)
        lo > hi && return nothing
        for k in lo:hi
            _aggregate_td_suff_stats_weighted!(
                sufs[k], tfs, slds.LDSs[k], data, weights_of(k), sws_pool[i]
            )
        end
        return nothing
    end
    _aggregate_td_suff_stats!(suf_all, tfs, slds.LDSs[1], data, sws_all)
    return nothing
end

function _shared_emission_weights_of(fb_storage, seq_ends::AbstractVector{Int})
    ntrials = length(seq_ends)
    return k -> [
        begin
            t1, t2 = HMMs.seq_limits(seq_ends, trial)
            view(fb_storage.γ, k, t1:t2)
        end for trial in 1:ntrials
    ]
end

# ----------------------------------------------------------------------------
# Pooled hyperparameter updates
# ----------------------------------------------------------------------------

#= What each regime counts for in the update of hyperparameters that several regimes
share. By default (`share = nothing`) the regimes' parameters are separate draws from one
prior, and each counts as one.

That is wrong where the regimes' posteriors rest on the same data, as they do in a
changepoint fit with `shrink`: the draws are then nearly one draw, and a regime with few
transitions of its own has a posterior that only repeats the others' with less evidence.
There each regime counts by its `share` of the transitions, relative to the regimes that
hold the hyperparameters with it (`regimes`, the holder of each term; a regime may hold
them more than once). Together they then count as one LDS does. =#
_pooling_weights(::Nothing, regimes) = nothing
function _pooling_weights(share::AbstractVector{T}, regimes) where {T<:Real}
    holders = unique(regimes)
    total = sum(share[holders])
    total > 0 || return fill(inv(T(length(holders))), length(regimes))
    return share[regimes] ./ total
end

# The entries of `share` for some of the regimes.
_shares_of(::Nothing, regimes) = nothing
_shares_of(share::AbstractVector, regimes) = share[regimes]

# The sum of `xs`, weighted, and the sum of the weights.
_weighted_sum(xs, ::Nothing) = sum(xs), length(xs)
_weighted_sum(xs, weights::AbstractVector) = sum(weights .* xs), sum(weights)

#= Targets of several regimes' posteriors for one shared `KernelPrior`, seen
through one projection (the loading is shared and pooled priors agree on their
options, so the projections agree): `n` draws each of second moments `S_j` are
`Σ n_j` draws of their weighted mean; inverse-Wishart terms with `E[Σ_j⁻¹] = P_j`
and one `ν` sum to the term of `nν` and `P = c Σ P_j / (nν − d − 1)`,
`c = ν − d − 1`, which has the same value, slope and curvature. With `weights`
(`_pooling_weights`) each regime's term is multiplied by its weight, and `n` is the
sum of the weights. =#
function _pooled_draws(
    moments::AbstractVector, counts::AbstractVector, proj, weights=nothing
)
    total = first(_weighted_sum(counts, weights))
    S = first(_weighted_sum(moments, weights)) ./ total
    return _Draws(Matrix(Symmetric((S .+ S') ./ 2)), total, proj)
end

function _pooled_iw_target(kqs::AbstractVector, Qs::AbstractVector, weights=nothing)
    kq = kqs[1]
    T = eltype(Qs[1])
    d = _iw_dim(kq)
    ν = kq.dof
    c = ν - d - 1
    precisions, n = _weighted_sum([_symmetric_inverse(Matrix{T}(Q)) for Q in Qs], weights)
    P = c .* precisions ./ (n * ν - d - 1)
    P = Matrix(Symmetric((P .+ P') ./ 2))
    _is_projected(kq) || return _IWMean(P, n * ν)
    return _IWMean(P, n * ν, _Projection(kq.projection, kq.loading))
end

"""
    _slds_q_weights!(ldss; share=nothing)

Move the weights of every regime's [`KernelIWPrior`](@ref) on `Q` (fitted
regimes only), given the posteriors just set: a prior one regime holds alone as
the LDS does ([`_kernel_iw_update_weights!`](@ref)), a shared one once, to the
pooled target of the regimes that hold it (each counted by its `share` of the
transitions, if given; `_pooling_weights`).
"""
function _slds_q_weights!(ldss; share=nothing)
    qs = [(k, lds, _q_kernel(lds.state_model)) for (k, lds) in enumerate(ldss)]
    qs = [(k, lds, kq) for (k, lds, kq) in qs if kq !== nothing && lds.fit_bool[4]]
    for (_, idx) in _identity_groups([kq.prior for (_, _, kq) in qs])
        _, lds1, kq1 = qs[idx[1]]
        if length(idx) == 1
            _kernel_iw_update_weights!(kq1, lds1.state_model.Q)
        else
            target = _pooled_iw_target(
                [qs[i][3] for i in idx],
                [qs[i][2].state_model.Q for i in idx],
                _pooling_weights(share, [qs[i][1] for i in idx]),
            )
            _kernel_iw_update_weights!(kq1, lds1.state_model.Q, target)
            for i in idx[2:end]
                qs[i][3].iteration += 1
            end
        end
    end
    return nothing
end

"""
    _pooled_mn_update_mean!(kps, Us, Vs; weights=nothing, sweeps=20)

[`_mn_update_mean!`](@ref) for regimes that share the prior's mean (`m` and the
mean basis): `m` and the one `q(β)` from every regime's `q(A_k)`, the
generalized least squares summed over the regimes (with their `weights`, if
given), then `q(λ)`, `μ` and `τ`.
"""
function _pooled_mn_update_mean!(
    kps::AbstractVector,
    Us::AbstractVector,
    Vs::AbstractVector;
    weights=nothing,
    sweeps::Int=20,
)
    kp1 = kps[1]
    T = typeof(kp1.m)
    Uis = [_symmetric_inverse(U) for U in Us]
    Vis = [_symmetric_inverse(V) for V in Vs]
    Âs = [kp.posterior.mean for kp in kps]
    mb = kp1.mean_basis
    identity = kp1.mean === :identity
    if mb === nothing
        if identity
            h = [tr(Ui * Â * Vi) for (Ui, Â, Vi) in zip(Uis, Âs, Vis)]
            g = [tr(Ui * Vi) for (Ui, Vi) in zip(Uis, Vis)]
            m = first(_weighted_sum(h, weights)) / first(_weighted_sum(g, weights))
            isfinite(m) && foreach(kp -> (kp.m = m), kps)
        end
        return kps
    end
    S = _mean_onehot(mb)
    P = _mean_count(mb)
    Gβ, hβ, g0β = zeros(T, P, P), zeros(T, P), zeros(T, P)
    g0, h0 = zero(T), zero(T)
    for (j, (kp, Ui, Vi, Â)) in enumerate(zip(kps, Uis, Vis, Âs))
        a, b = _mean_columns(kp)
        w = weights === nothing ? one(T) : weights[j]
        Gβ .+= w .* (S' * ((a' * Ui * a) .* (b' * Vi * b)) * S)
        hβ .+= w .* (S' * vec(sum((Ui * Â * Vi * b) .* a; dims=1)))
        g0β .+= w .* (S' * vec(sum((Ui * Vi * b) .* a; dims=1)))
        g0 += w * tr(Ui * Vi)
        h0 += w * tr(Ui * Â * Vi)
    end
    sym(X) = Matrix(Symmetric((X .+ X') ./ 2))
    for _ in 1:sweeps
        centre, precision = _mean_prior(mb)
        Λ = sym(Gβ + Diagonal(precision))
        rhs = hβ .+ precision .* centre
        if identity
            F = cholesky(Symmetric(Λ))
            m = (h0 - dot(g0β, F \ rhs)) / (g0 - dot(g0β, F \ g0β))
            isfinite(m) && foreach(kp -> (kp.m = m), kps)
            rhs = rhs .- kp1.m .* g0β
            mb.cov = sym(inv(F))
        else
            mb.cov = sym(inv(cholesky(Symmetric(Λ))))
        end
        mb.mean = mb.cov * rhs
        _mean_lambda!(mb)
        _mean_groups!(mb)
    end
    mb.started = true
    return kps
end

"""
    _slds_mn_update_hyper!(kps; update_trees=nothing, max_iter=nothing, share=nothing)

[`_mn_update_hyper!`](@ref) over the regimes' [`KernelMNPrior`](@ref)s `kps`,
with the hyperparameters they share pooled: the mean of each set of regimes that
share `rows` and `cols` ([`_pooled_mn_update_mean!`](@ref)), then every
receiver prior given the column covariances (each shared one to the pooled row
moments of the regimes holding it), then every sender prior given the new row
covariances. One prior alone is exactly the LDS's update. `update_trees` and
`max_iter` (`nothing`: each prior's own counter and `weight_iters`) are as there.
With `share` (of the transitions, one per regime of `kps`) each regime counts by it
in what it shares (`_pooling_weights`), rather than as one.
"""
function _slds_mn_update_hyper!(
    kps::AbstractVector;
    update_trees::Union{Nothing,Bool}=nothing,
    max_iter=nothing,
    share=nothing,
)
    trees(kp) = update_trees === nothing ? kp.iteration % kp.tree_every == 0 : update_trees
    iters(kp) = max_iter === nothing ? kp.weight_iters : max_iter
    if length(kps) == 1
        kp = kps[1]
        return _mn_update_hyper!(kp; update_trees=trees(kp), max_iter=iters(kp))
    end
    T = typeof(kps[1].m)
    covs = [_mn_covariances(kp) for kp in kps]
    for (_, idx) in _identity_groups([(kp.rows, kp.cols) for kp in kps])
        if length(idx) == 1
            kp = kps[idx[1]]
            _mn_update_mean!(kp, covs[idx[1]]...)
        else
            _pooled_mn_update_mean!(
                kps[idx],
                [covs[i][1] for i in idx],
                [covs[i][2] for i in idx];
                weights=_pooling_weights(share, idx),
            )
        end
    end
    for (rows, idx) in _identity_groups([kp.rows for kp in kps])
        kp1 = kps[idx[1]]
        k = _mn_dim(kp1)
        pu, _ = _mn_projections(kp1)
        options = (;
            max_iter=iters(kp1), rounds=1, update_trees=trees(kp1), laplace=trees(kp1)
        )
        target = if length(idx) == 1
            _Draws(_mn_row_moment(kp1, covs[idx[1]][2]) ./ k, T(k), pu)
        else
            _pooled_draws(
                [_mn_row_moment(kps[i], covs[i][2]) for i in idx],
                fill(T(k), length(idx)),
                pu,
                _pooling_weights(share, idx),
            )
        end
        _fit_kernel_weights!(rows, target; options...)
    end
    Us = [first(_mn_covariances(kp)) for kp in kps]
    for (cols, idx) in _identity_groups([kp.cols for kp in kps])
        kp1 = kps[idx[1]]
        k = _mn_dim(kp1)
        _, pv = _mn_projections(kp1)
        options = (;
            max_iter=iters(kp1), rounds=1, update_trees=trees(kp1), laplace=trees(kp1)
        )
        target = if length(idx) == 1
            _Draws(_mn_col_moment(kp1, Us[idx[1]]) ./ k, T(k), pv)
        else
            _pooled_draws(
                [_mn_col_moment(kps[i], Us[i]) for i in idx],
                fill(T(k), length(idx)),
                pv,
                _pooling_weights(share, idx),
            )
        end
        _fit_kernel_weights!(cols, target; options...)
    end
    return kps
end

"""
    _slds_input_update_hyper!(kbs; update_trees=nothing, max_iter=nothing, share=nothing)

[`_input_update_hyper!`](@ref) over the regimes' [`KernelInputPrior`](@ref)s:
each input group's prior from its columns as draws, a prior that several
regimes' groups hold from all their columns pooled (each regime counted by its
`share` of the transitions, if given; `_pooling_weights`). One prior alone is
exactly the LDS's update.
"""
function _slds_input_update_hyper!(
    kbs::AbstractVector;
    update_trees::Union{Nothing,Bool}=nothing,
    max_iter=nothing,
    share=nothing,
)
    trees(kb) = update_trees === nothing ? kb.iteration % kb.tree_every == 0 : update_trees
    iters(kb) = max_iter === nothing ? kb.weight_iters : max_iter
    if length(kbs) == 1
        kb = kbs[1]
        return _input_update_hyper!(kb; update_trees=trees(kb), max_iter=iters(kb))
    end
    pairs = [(kb, g) for kb in kbs for g in eachindex(kb.priors)]
    holder = [j for (j, kb) in enumerate(kbs) for _ in eachindex(kb.priors)]
    for (prior, idx) in _identity_groups([kb.priors[g] for (kb, g) in pairs])
        kb1, g1 = pairs[idx[1]]
        T = eltype(kb1.mean)
        proj = _input_projection(kb1)
        options = (;
            max_iter=iters(kb1), rounds=1, update_trees=trees(kb1), laplace=trees(kb1)
        )
        target = if length(idx) == 1
            n = T(length(kb1.groups[g1]))
            _Draws(_input_moment(kb1, g1) ./ n, n, proj)
        else
            _pooled_draws(
                [_input_moment(pairs[i][1], pairs[i][2]) for i in idx],
                [T(length(pairs[i][1].groups[pairs[i][2]])) for i in idx],
                proj,
                _pooling_weights(share, holder[idx]),
            )
        end
        _fit_kernel_weights!(prior, target; options...)
    end
    return kbs
end

# ----------------------------------------------------------------------------
# Starting the dynamics priors
# ----------------------------------------------------------------------------

#= Regimes linked by the hyperparameters their priors share (by `link`, the
KernelPrior objects of one regime's prior), as sets of positions into `items`:
the start of a linked set alternates over all of it. =#
function _linked_sets(items, link)
    n = length(items)
    parent = collect(1:n)
    find(i) = parent[i] == i ? i : (parent[i] = find(parent[i]))
    owner = IdDict{Any,Int}()
    for (i, item) in enumerate(items), obj in link(item)
        j = get!(owner, obj, i)
        ri, rj = find(i), find(j)
        ri == rj || (parent[max(ri, rj)] = min(ri, rj))
    end
    roots = unique(find(i) for i in 1:n)
    return [[i for i in 1:n if find(i) == r] for r in roots]
end

_a_links(ka::KernelMNPrior) = (ka.rows, ka.cols)
_b_links(kb::KernelInputPrior) = kb.priors

"""
    _start_shared_emission_priors!(ldss, sufs, suf_all; share=nothing)

`_start_covariance_priors!` (with `fit=true`) for the regimes `ldss` of a model that
share their emission, after an E-step, from each regime's weighted statistics `sufs`
and the unweighted `suf_all`: the `KernelIWPrior`s on the regimes' `Q` and on `R` get
their counts and first posteriors, with weights fitted to the starting `Q_k`
(pooled over the regimes that share them) unless fitted before; then every
regime's `KernelInputPrior` on `B` and `KernelMNPrior` on `A`, each set of regimes
linked by shared hyperparameters alternating `start_rounds` times between their
posteriors and the pooled weights (unless every prior of the set is fitted),
then the first posteriors. A regime alone is the LDS's start. Projected priors
follow the current loading first. `share` weights the regimes in what they share, as in
the M-step ([`_shared_emission_mstep!`](@ref)).
"""
function _start_shared_emission_priors!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    suf_all::SufficientStatistics{T};
    share=nothing,
) where {T<:Real}
    om = ldss[1].obs_model
    projected = !_latent_coordinates(om)
    H = Matrix{T}(_loading_coefficients(om))
    # Q: counts and posteriors per regime, the weights per shared prior.
    qs = [(k, _q_kernel(lds.state_model)) for (k, lds) in enumerate(ldss)]
    qs = [(k, kq) for (k, kq) in qs if kq !== nothing]
    for (_, kq) in qs
        projected && _set_loading!(kq, H)
    end
    for (prior, idx) in _identity_groups([kq.prior for (_, kq) in qs])
        if length(idx) == 1
            k, kq = qs[idx[1]]
            _kernel_iw_start!(kq, ldss[k].state_model.Q, _q_count(ldss[k], sufs[k]))
            continue
        end
        for i in idx
            k, kq = qs[i]
            isfinite(kq.dof) || (kq.dof = T(_iw_dim(kq) + 2))
            N = T(_q_count(ldss[k], sufs[k]))
            kq.count = N
            kq.posterior_dof = kq.dof + N
        end
        if !prior.initialized
            group = [qs[i][2] for i in idx]
            regimes = [qs[i][1] for i in idx]
            target = _pooled_iw_target(
                group,
                [ldss[k].state_model.Q for k in regimes],
                _pooling_weights(share, regimes),
            )
            _fit_kernel_weights!(prior, target; max_iter=5000, rounds=group[1].start_rounds)
        end
    end
    om.R_prior isa KernelIWPrior && _kernel_iw_start!(om.R_prior, om.R, suf_all.obs_n)
    # B, then A (both use E[Q⁻¹]; A's statistics use q(B)).
    bs = [(k, _b_kernel(lds.state_model)) for (k, lds) in enumerate(ldss)]
    bs = [(k, kb) for (k, kb) in bs if kb !== nothing]
    for (_, kb) in bs
        projected && (kb.loading = copy(H))
    end
    for set in _linked_sets([kb for (_, kb) in bs], _b_links)
        members = bs[set]
        if length(members) == 1
            k, kb = members[1]
            _input_start!(kb, ldss[k], sufs[k])
        else
            _pooled_input_start!(members, ldss, sufs; share)
        end
        for (k, kb) in members
            copyto!(ldss[k].state_model.B, kb.mean)
        end
    end
    as = [(k, _a_kernel(lds.state_model)) for (k, lds) in enumerate(ldss)]
    as = [(k, ka) for (k, ka) in as if ka !== nothing]
    for (_, ka) in as
        projected && (ka.loading = copy(H))
    end
    for set in _linked_sets([ka for (_, ka) in as], _a_links)
        members = as[set]
        stats = [_dynamics_start_statistics(ldss[k], sufs[k]) for (k, _) in members]
        if length(members) == 1
            k, ka = members[1]
            sm = ldss[k].state_model
            _mn_start!(ka, sm.A, _symmetric_inverse(sm.Q), stats[1]...)
        else
            _pooled_mn_start!(members, ldss, stats; share)
        end
        for (k, ka) in members
            copyto!(ldss[k].state_model.A, ka.posterior.mean)
        end
    end
    for (k, ka) in as
        _mn_refresh_excess!(ka, ldss[k].state_model.Q)
    end
    _shared_emission_prior_counts!(ldss)
    return nothing
end

# A's transition statistics, given q(B) where there is one.
function _dynamics_start_statistics(lds, suf)
    kb = _b_kernel(lds.state_model)
    kb === nothing && return _transition_statistics(lds, suf)
    return _transition_statistics(lds, suf, kb.mean)
end

# `_input_start!` over regimes linked by shared input-group priors.
function _pooled_input_start!(members, ldss, sufs; share=nothing)
    kbs = [kb for (_, kb) in members]
    share = _shares_of(share, first.(members))
    Qinvs = [_symmetric_inverse(ldss[k].state_model.Q) for (k, _) in members]
    stats = [
        _input_statistics(ldss[k], sufs[k], Matrix(ldss[k].state_model.A)) for
        (k, _) in members
    ]
    if !all(kb -> all(p -> p.initialized, kb.priors), kbs)
        # each prior centred on the least-squares B of every group that holds it
        starts = [Matrix(Sru_c / Symmetric(Suu_c)) for (Suu_c, Sru_c) in stats]
        pairs = [(j, g) for j in eachindex(kbs) for g in eachindex(kbs[j].priors)]
        for (prior, idx) in _identity_groups([kbs[j].priors[g] for (j, g) in pairs])
            prior.initialized && continue
            moments = map(idx) do i
                j, g = pairs[i]
                B, kb = starts[j], kbs[j]
                k = size(B, 1)
                Bg = B[_input_rows(kb, g, k), kb.groups[g]]
                floor =
                    max(sum(abs2, B) / max(length(B), 1), eps(eltype(B))) * eltype(B)(1e-2)
                Matrix(Symmetric(Bg * Bg' ./ length(kb.groups[g]))) + floor * I
            end
            holders = [pairs[i][1] for i in idx]
            total, count = _weighted_sum(moments, _pooling_weights(share, holders))
            _initialize_prior!(
                prior, _unproject(total ./ count, _input_projection(kbs[holders[1]]))
            )
        end
        for _ in 1:(kbs[1].start_rounds)
            for (j, kb) in enumerate(kbs)
                _input_posterior!(kb, Qinvs[j], stats[j]...)
            end
            _slds_input_update_hyper!(kbs; update_trees=true, max_iter=500, share)
        end
    end
    for (j, kb) in enumerate(kbs)
        _input_posterior!(kb, Qinvs[j], stats[j]...)
    end
    return nothing
end

# `_mn_start!` over regimes linked by shared receiver or sender priors.
function _pooled_mn_start!(members, ldss, stats; share=nothing)
    kps = [ka for (_, ka) in members]
    share = _shares_of(share, first.(members))
    As = [Matrix(ldss[k].state_model.A) for (k, _) in members]
    Qinvs = [_symmetric_inverse(ldss[k].state_model.Q) for (k, _) in members]
    if !all(kp -> kp.rows.initialized && kp.cols.initialized, kps)
        k = size(As[1], 1)
        for (_, idx) in _identity_groups([(kp.rows, kp.cols) for kp in kps])
            kps[idx[1]].mean === :identity || continue
            traces, count = _weighted_sum(tr.(As[idx]), _pooling_weights(share, idx))
            m = traces / (k * count)
            foreach(i -> (kps[i].m = m), idx)
        end
        for (cols, idx) in _identity_groups([kp.cols for kp in kps])
            _, pv = _mn_projections(kps[idx[1]])
            _initialize_prior!(cols, _unproject(Matrix{eltype(As[1])}(I, k, k), pv))
        end
        for (rows, idx) in _identity_groups([kp.rows for kp in kps])
            pu, _ = _mn_projections(kps[idx[1]])
            moments = map(idx) do i
                A = As[i]
                Ac = A - kps[i].m * I
                floor = max(sum(abs2, A) / k, eps(eltype(A))) * eltype(A)(1e-2) / k
                Matrix(Symmetric(Ac * Ac' ./ k)) + floor * I
            end
            total, count = _weighted_sum(moments, _pooling_weights(share, idx))
            _initialize_prior!(rows, _unproject(total ./ count, pu))
        end
        for _ in 1:(kps[1].start_rounds)
            for (j, kp) in enumerate(kps)
                _mn_posterior!(kp, Qinvs[j], stats[j]...)
            end
            _slds_mn_update_hyper!(kps; update_trees=true, max_iter=500, share)
        end
    end
    for (j, kp) in enumerate(kps)
        _mn_posterior!(kp, Qinvs[j], stats[j]...)
    end
    return nothing
end

"""
    _shared_emission_prior_counts!(ldss)

The counts the [`KernelIWPrior`](@ref)s' bound terms price at the posterior's
`E[log|Σ|]`: in a model whose regimes `ldss` share their emission the transitions'
and the bins' terms are taken per timestep by the trial terms
([`_slds_parameter_offsets!`](@ref)), weighted by the responsibilities, so the
prior's own term keeps only the prior side: the width of an `AB_prior` for `Q`,
nothing for `R`. Set after every update that writes the training counts, and before a
bound is scored: the priors may come from the fit of an LDS, whose bound prices the
transitions and the bins with these counts.
"""
function _shared_emission_prior_counts!(ldss::AbstractVector)
    for lds in ldss
        kq = _q_kernel(lds.state_model)
        kq === nothing || (kq.count = _ab_prior_width(lds))
    end
    om = ldss[1].obs_model
    om.R_prior isa KernelIWPrior && (om.R_prior.count = 0)
    return nothing
end

# Whether every kernel prior of the model has its posterior (a fit has started
# them): what the bound of a held-out set needs.
_shared_emission_priors_started(slds::SLDS) = _shared_emission_priors_started(slds.LDSs)
function _shared_emission_priors_started(ldss::AbstractVector)
    om = ldss[1].obs_model
    om.R_prior isa KernelIWPrior && !isfinite(om.R_prior.posterior_dof) && return false
    for lds in ldss
        sm = lds.state_model
        kq, ka, kb = _q_kernel(sm), _a_kernel(sm), _b_kernel(sm)
        kq === nothing || isfinite(kq.posterior_dof) || return false
        ka === nothing || ka.posterior !== nothing || return false
        kb === nothing || !isempty(kb.mean) || return false
    end
    return true
end

# ----------------------------------------------------------------------------
# The gauge
# ----------------------------------------------------------------------------

#= Which regimes hold one version of each group of the state's parameters: a slot vector
over the `K` regimes for `x0` (with `B0`), `P0`, `[A b B]` and `Q`, in the order of
`fit_bool`. This is the default of the functions below, whose regimes share the initial
state and nothing else. =#
function _shared_initial_slots(K::Int)
    return [ones(Int, K), ones(Int, K), collect(1:K), collect(1:K)]
end

#= `_gauge_prior_shift` for every regime: the priors of each version of the regimes'
parameters once. `slots` says which regimes hold the same version of a group
(`_shared_initial_slots`); `ab_cols` which columns of its `[A b B]` a regime's prior
prices (`_tied_prior_cols`; `nothing`: all). =#
function _slds_gauge_prior_shift(
    ldss, logdetT; slots=_shared_initial_slots(length(ldss)), ab_cols=nothing
)
    R = eltype(ldss[1].state_model.A)
    k = ldss[1].latent_dim
    weight = zero(R)
    for u in _slot_representatives(slots[_G_Q])
        p = ldss[u].state_model.Q_prior
        p isa IWPrior && (weight += p.ν + k + 1)
    end
    for u in _slot_representatives(slots[_G_P0])
        p = ldss[u].state_model.P0_prior
        p === nothing || (weight += p.ν + k + 1)
    end
    for u in _pair_slot_representatives(slots[_G_AB], slots[_G_Q])
        p = ldss[u].state_model.AB_prior
        p === nothing && continue
        cols = _unit_prior_cols(ab_cols, u)
        weight += cols === nothing ? size(p.M₀, 2) : length(cols)
    end
    for u in _pair_slot_representatives(slots[_G_X0], slots[_G_P0])
        p = ldss[u].state_model.x0_prior
        p === nothing || (weight += size(p.M₀, 2))
    end
    return weight * logdetT
end

"""
    _apply_shared_emission_gauge!(ldss, T; slots, ab_cols=nothing)

[`_apply_latent_gauge!`](@ref) for every regime of a model at once: the latents `T x` in
every regime's dynamics, their priors and posteriors and the shared initial
state, and the shared emission once. The regimes then hold one
[`AffineGauge`](@ref) record, whose prior offset is counted once.

`slots` and `ab_cols` say which regimes hold the same version of a parameter
(`_slds_gauge_prior_shift`; by default they share only the initial state). Regimes with
one version of the dynamics hold the same kernel prior objects, each of which is
transformed once.
"""
function _apply_shared_emission_gauge!(slds::SLDS, T::AbstractMatrix)
    return _apply_shared_emission_gauge!(slds.LDSs, T)
end

function _apply_shared_emission_gauge!(
    ldss::AbstractVector,
    T::AbstractMatrix{R};
    slots=_shared_initial_slots(length(ldss)),
    ab_cols=nothing,
) where {R<:Real}
    om = ldss[1].obs_model
    sms = [lds.state_model for lds in ldss]
    k = ldss[1].latent_dim
    Ti = inv(T)
    shells = [_gauge_shell(lds, lds.state_model) for lds in ldss]
    plan = _gauge_prior_plan(shells, T, zeros(R, k))
    shift = _slds_gauge_prior_shift(ldss, logabsdet(T)[1]; slots, ab_cols)
    gauge = if sms[1].gauge === nothing
        AffineGauge{R}(; map=Matrix{R}(I, k, k), offset=zeros(R, k))
    else
        sms[1].gauge
    end
    for sm in sms
        _gauge_state_arrays!(sm, T, Ti)
    end
    for (member, field, value) in plan
        any(sm -> sm === member, sms) && setproperty!(member, field, value)
    end
    for sm in sms
        sm.gauge = gauge
    end
    gauge.logprior_offset += shift
    gauge.map = T * gauge.map
    gauge.offset = T * gauge.offset
    _gauge_emission!(om, Ti)
    for u in _slot_representatives(slots[_G_AB])
        _gauge_projected_priors!(sms[u], om, T, Ti)
    end
    return nothing
end

#= Carry the E-step's draws and smoothed means to the new latents: a draw from
the posterior under the old coordinates, mapped by `T`, is a draw under the new
ones (the model is Gaussian in the latents). The covariances are invalidated, as
the affine gauge does; the next E-step replaces them before reading them. =#
function _gauge_posteriors!(
    tfs::TrialFilterSmooth{R}, x_samples, T::AbstractMatrix{R}
) where {R<:Real}
    for fs in tfs.FilterSmooths
        fs.x_smooth .= T * fs.x_smooth
        fill!(fs.p_smooth, R(NaN))
        fill!(fs.p_smooth_tt1, R(NaN))
        fs.entropy = R(NaN)
    end
    if x_samples !== nothing
        for xs in x_samples, s in axes(xs, 3)
            @views xs[:, :, s] .= T * xs[:, :, s]
        end
    end
    return nothing
end

# The transform of the emission's gauge step (`_kernel_gauge_step!`) for every
# regime at once, or `nothing` when it is skipped.
function _shared_emission_gauge(
    ldss::AbstractVector, suf_all::SufficientStatistics{T}
) where {T}
    om = ldss[1].obs_model
    prior, q = om.prior, om.posterior
    (prior === nothing || q === nothing || om.gauge === :none) && return nothing
    for lds in ldss
        _gauge_is_free(lds) || return nothing
    end
    om.gauge === :bound && return _bound_gauge(q, kernel_covariance(prior))
    return _moment_gauge(ldss[1], suf_all)
end

# The gauge step itself; `nothing` when skipped, else the transform applied.
function _shared_emission_gauge_step!(
    slds::SLDS{T}, suf_all::SufficientStatistics{T}
) where {T}
    Tm = _shared_emission_gauge(slds.LDSs, suf_all)
    Tm === nothing || _apply_shared_emission_gauge!(slds.LDSs, Tm)
    return Tm
end

# ----------------------------------------------------------------------------
# The M-step
# ----------------------------------------------------------------------------

"""
    _shared_emission_mstep!(ldss, sufs, suf_all, sws; held=falses(length(ldss)),
                            share=nothing)

The parameters of the regimes `ldss`, which share their emission, given the
E-step's statistics (the caller updates the prior over the regimes' path). A
regime that `held` marks keeps its dynamics. In the update of hyperparameters that
regimes share, each regime counts as one, or by its `share` of the transitions
(`_pooling_weights`):

1. the shared initial state from the unweighted statistics, copied into every
   regime;
2. each regime's dynamics from its weighted statistics, the LDS's updates with
   `hyper=false` (`q(A_k)`, `q(B_k)`, `b_k`, then `Q_k` or `q(Q_k)`), and between
   them the pooled hyperparameter updates of `B`'s and `A`'s priors, after them
   `Q`'s ([`_slds_input_update_hyper!`](@ref), [`_slds_mn_update_hyper!`](@ref),
   [`_slds_q_weights!`](@ref));
3. the shared emission from the unweighted statistics (the weighted emission
   blocks summed over the regimes): the loading (`q(H)`, or the maximiser with
   every regime's projected priors in its polish), `R`, the precision excess and
   the emission's weights, as the kernel LDS's M-step.
"""
function _shared_emission_mstep!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    suf_all::SufficientStatistics{T},
    sws::SmoothWorkspace{T};
    held::AbstractVector{Bool}=falses(length(ldss)),
    share::Union{Nothing,AbstractVector{T}}=nothing,
) where {T<:Real}
    _shared_initial_mstep!(ldss, suf_all, sws)
    _regime_dynamics_mstep!(ldss, sufs, sws; held, share)
    _structured_emission_mstep!(ldss[1], suf_all, [lds.state_model for lds in ldss], sws)
    _shared_emission_prior_counts!(ldss)
    return nothing
end

# Step 1 of `_shared_emission_mstep!`: the initial state that the regimes `ldss` share.
function _shared_initial_mstep!(
    ldss::AbstractVector, suf_all::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real}
    lds1 = ldss[1]
    update_initial_state_mean!(lds1, suf_all)
    update_initial_state_covariance!(lds1, suf_all, sws)
    for k in 2:length(ldss)
        sm, sm1 = ldss[k].state_model, lds1.state_model
        lds1.fit_bool[1] && copyto!(sm.x0, sm1.x0)
        lds1.fit_bool[1] && copyto!(sm.B0, sm1.B0)
        lds1.fit_bool[2] && copyto!(sm.P0, sm1.P0)
    end
    return nothing
end

# Step 2: the dynamics of each regime, with the hyperparameters that regimes share pooled.
function _regime_dynamics_mstep!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    sws::SmoothWorkspace{T};
    held::AbstractVector{Bool}=falses(length(ldss)),
    share::Union{Nothing,AbstractVector{T}}=nothing,
) where {T<:Real}
    K = length(ldss)
    for k in 1:K
        held[k] || update_A_b!(ldss[k], sufs[k], sws; hyper=false)
    end
    # the regimes whose `[A b B]` is fitted, and their priors of one kind
    function fitted(kernel)
        return [
            (k, kernel(ldss[k].state_model)) for
            k in 1:K if ldss[k].fit_bool[3] && kernel(ldss[k].state_model) !== nothing
        ]
    end
    with_b = fitted(_b_kernel)
    if !isempty(with_b)
        foreach(((_, kb),) -> (kb.iteration += 1), with_b)
        _slds_input_update_hyper!(last.(with_b); share=_shares_of(share, first.(with_b)))
    end
    with_a = fitted(_a_kernel)
    if !isempty(with_a)
        foreach(((_, ka),) -> (ka.iteration += 1), with_a)
        _slds_mn_update_hyper!(last.(with_a); share=_shares_of(share, first.(with_a)))
    end
    for (k, ka) in with_a
        _mn_refresh_excess!(ka, ldss[k].state_model.Q)
    end
    for k in 1:K
        held[k] || update_Q!(ldss[k], sufs[k], sws; hyper=false)
    end
    _slds_q_weights!(ldss; share)
    return nothing
end

# Step 3: the constrained or kernel-prior emission of `lds`. `sms` are the state models
# whose kernel priors are seen through its loading.
function _structured_emission_mstep!(
    lds::LinearDynamicalSystem,
    suf::SufficientStatistics{T},
    sms::AbstractVector,
    sws::SmoothWorkspace{T},
) where {T<:Real}
    om = lds.obs_model
    lds.fit_bool[5] && _update_loading!(lds, suf, sms)
    update_R!(lds, suf, sws)
    _refresh_excess!(om)
    if _has_kernel_prior(om) && lds.fit_bool[7]
        om.iteration += 1
        _update_kernel_weights!(om; update_trees=om.iteration % om.tree_every == 0)
    end
    return nothing
end

# ----------------------------------------------------------------------------
# The start
# ----------------------------------------------------------------------------

"""
    _start_shared_emission_fit!(slds, ctx; start_rounds=30)

[`_start_kernel_fit!`](@ref) for a shared-emission switching model, after the
warm start has smoothed every trial (`ctx.tfs`) and drawn the first samples:
unless the emission has no kernel prior or already has its `q(H)`, move every
regime to the unit-moment gauge of the starting latents (carrying the draws
along and smoothing again, without a draw), fit the prior's weights and trees to
the starting loading, and compute the first `q(H)`.
"""
function _start_shared_emission_fit!(
    slds::SLDS{T}, ctx; start_rounds::Int=30
) where {T<:Real}
    lds1 = slds.LDSs[1]
    om = lds1.obs_model
    prior = om.prior
    (prior === nothing || om.posterior !== nothing) && return nothing
    k = lds1.latent_dim
    _aggregate_td_suff_stats!(ctx.suf_all, ctx.tfs, lds1, ctx.data, ctx.sws_all)
    if om.gauge !== :none && all(_gauge_is_free, slds.LDSs)
        Tm = _moment_gauge(lds1, ctx.suf_all)
        if Tm !== nothing
            _apply_shared_emission_gauge!(slds.LDSs, Tm)
            _gauge_posteriors!(ctx.tfs, ctx.x_samples, Tm)
            refresh_slds_pool!(ctx.pool, slds)
            ctx.resmooth()
            _aggregate_td_suff_stats!(ctx.suf_all, ctx.tfs, lds1, ctx.data, ctx.sws_all)
        end
    end
    _start_shared_loading!(slds.LDSs, ctx.suf_all; start_rounds)
    refresh_slds_pool!(ctx.pool, slds)
    return nothing
end

# The prior's weights and trees fitted to the starting loading, and the first
# `q(H)` from the statistics of every regime.
function _start_shared_loading!(
    ldss::AbstractVector, suf_all::SufficientStatistics; start_rounds::Int=30
)
    lds1 = ldss[1]
    om = lds1.obs_model
    prior, k = om.prior, lds1.latent_dim
    H = _loading_coefficients(om)
    S = H * H' ./ k
    if lds1.fit_bool[7]
        prior.initialized ||
            fit_kernel_weights!(prior, S, k; max_iter=5000, rounds=start_rounds)
    else
        prior.initialized || _initialize_prior!(prior, Matrix(Symmetric(S)))
    end
    if lds1.fit_bool[5]
        _update_loading!(lds1, suf_all, [lds.state_model for lds in ldss])
        _refresh_excess!(om)
    end
    return nothing
end

# ----------------------------------------------------------------------------
# fit!
# ----------------------------------------------------------------------------

function _refuse_affine_gauge_options(gauge_center, gauge_whiten, gauge_max_condition)
    (
        gauge_center === nothing &&
        gauge_whiten === nothing &&
        gauge_max_condition === nothing
    ) || throw(
        ArgumentError(
            "the affine gauge_* options are not available for a constrained or " *
            "kernel-prior emission; its `gauge` field sets the latents' gauge",
        ),
    )
    return nothing
end

"""
    fit!(slds, y; max_iter=50, smoothing_iters=1, num_samples=1, start_rounds=30,
         callback=nothing, progress=true, rng, rng_mode=:trial, npool, ux0, ux, uy,
         y_test, ux0_test, ux_test, uy_test, test_every=1, early_stopping=false,
         patience=1, min_delta=0.0, restore_best=true, test_kwargs, test_diagnostics=true,
         test_callback, newton_max_iter=20, newton_tol=1e-6, discrete_warmup=0,
         warmup_logL=nothing, tied_params=nothing)

Fit a switching LDS whose regimes share a constrained or kernel-prior emission
([`shared_emission_slds`](@ref)) by variational Laplace EM. Each iteration:

- **E-step**: the SLDS's (`smoothing_iters` alternations of forward-backward over
  the chain, scored at `num_samples` draws from `q(x)`, and the Laplace smoother).
  Each regime's log-density is its expectation under the parameters' posteriors:
  the emission under `q(H)` (common to the regimes), the transitions under
  `q(A_k)`, `q(B_k)`, `q(Q_k)`.
- **Bound**, then the held-out score and `callback`.
- **M-step**: the chain (MAP under `A_prior`, `πₖ_prior`; held during the
  discrete warm-up), the shared initial state, each regime's dynamics from its
  responsibility-weighted statistics with the pooled updates of shared
  hyperparameters, the shared emission from the statistics of every regime (as
  the kernel LDS's M-step: `q(H)`, `R`, the weights), then one gauge step for all
  regimes (the emission's `gauge`: `:moment` from the latents' pooled centred
  second moment, `:bound` from `q(H)`, `:none`; only when every regime's dynamics
  and the loading are fitted).

Before the first iteration: the warm start (each trial smoothed under uniform
responsibilities, or the warm-up's), then as the kernel LDS's fit a first gauge,
the emission's weights fitted to the starting loading (`start_rounds` rounds) and
the first `q(H)`; after the first E-step the dynamics priors start
(`_start_covariance_priors!` per regime, pooled where shared).

`callback(slds, iter)` is called at every scored iterate: after the E-step and
the bound of iteration `iter`, before its M-step. Returning `true` stops the fit
there; no M-step follows the last score, so the returned parameters are the
scored ones. It may read the model (to score other data, say) but must not change
it.

The trace is the SLDS's bound (`elbo!`): the trial terms (each regime's expected
log-density weighted by `q(z)`, the chain, the entropies of `q(x)` and `q(z)`)
plus the parameters' terms: the loading's `E[log p(H | w)] + H[q(H)]`, every
regime's dynamics priors and posteriors, the shared hyperparameters' log-priors
counted once, the chain's Dirichlet terms. Monte-Carlo noise of the discrete
update makes it noisy, so the fit runs `max_iter` iterations (no `tol`). With
`y_test` it returns a [`FitTrace`](@ref) whose held-out score is the
deterministic [`elbo`](@ref) of the held-out trials at the same parameters.

Keywords are the SLDS `fit!`'s, minus `depends_on` and `spline_iters`:
`tied_params` may name only the emission's parameters (already shared) and the
initial state; tying the dynamics, `depends_on` and the affine `gauge_*` options
throw. The fit does not depend on the thread count, or on `npool` (each
per-trial result is written by one trial, the bound and the statistics are summed
in a fixed order).
"""
function fit!(
    slds::SLDS{T,S,O},
    y::Union{AbstractMatrix{T},AbstractArray{T,3},AbstractVector{<:AbstractMatrix{T}}};
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    max_iter::Int=50,
    smoothing_iters::Int=1,
    num_samples::Int=1,
    start_rounds::Int=30,
    callback=nothing,
    progress::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
    rng_mode::Symbol=:trial,
    npool::Int=Threads.maxthreadid(),
    depends_on::Union{Nothing,NamedTuple}=nothing,
    tied_params=nothing,
    y_test=nothing,
    ux0_test=nothing,
    ux_test=nothing,
    uy_test=nothing,
    depends_on_test::Union{Nothing,NamedTuple}=nothing,
    test_every::Int=1,
    early_stopping::Bool=false,
    patience::Int=1,
    min_delta::Real=0.0,
    restore_best::Bool=true,
    test_kwargs::NamedTuple=NamedTuple(),
    test_diagnostics::Bool=true,
    test_callback=nothing,
    newton_max_iter::Int=20,
    newton_tol::Real=1e-6,
    discrete_warmup::Int=0,
    warmup_logL::Union{Nothing,AbstractMatrix}=nothing,
    gauge_center=nothing,
    gauge_whiten=nothing,
    gauge_max_condition=nothing,
) where {T<:Real,S<:GaussianStateModel{T},O<:StructuredGaussianObservationModel{T}}
    rng_mode in (:trial, :global) ||
        throw(ArgumentError("rng_mode must be :trial or :global, got $(repr(rng_mode))"))
    _refuse_affine_gauge_options(gauge_center, gauge_whiten, gauge_max_condition)
    _reject_structured_grouping(depends_on, depends_on_test)
    max_iter >= 1 || throw(ArgumentError("max_iter must be ≥ 1, got $max_iter"))
    num_samples >= 1 || throw(ArgumentError("num_samples must be ≥ 1, got $num_samples"))
    smoothing_iters >= 1 ||
        throw(ArgumentError("smoothing_iters must be ≥ 1, got $smoothing_iters"))
    tied = _resolve_tied_params(
        slds.LDSs[1].state_model, slds.LDSs[1].obs_model, tied_params
    )
    _check_shared_emission_ties(tied)
    monitor = _holdout_monitor(
        T,
        y_test;
        ux0_test=ux0_test,
        ux_test=ux_test,
        uy_test=uy_test,
        test_every=test_every,
        early_stopping=early_stopping,
        patience=patience,
        min_delta=min_delta,
        restore_best=restore_best,
        test_diagnostics=test_diagnostics,
        test_callback=test_callback,
        test_kwargs=merge(
            (;
                tied_params=tied_params,
                newton_max_iter=newton_max_iter,
                newton_tol=newton_tol,
            ),
            test_kwargs,
        ),
    )
    data = Data(slds.LDSs[1], y; ux0=ux0, ux=ux, uy=uy)
    _prepare_slds!(slds, data.tsteps)
    lds1 = slds.LDSs[1]
    K = length(slds.LDSs)
    k = lds1.latent_dim
    tsteps = data.tsteps
    ntrials = length(tsteps)
    seq_ends = cumsum(tsteps)
    total_T = last(seq_ends)
    T_max = maximum(tsteps)
    warm_logL = _slds_warmup_logL(warmup_logL, discrete_warmup, K, total_T, T)

    tfs = initialize_FilterSmooth(lds1, tsteps)::TrialFilterSmooth{T}
    dl = _slds_discrete_layer(slds, total_T)
    fb_storage = _make_slds_fb_storage(dl, seq_ends)
    obs_seq = collect(1:total_T)
    control_seq = collect(1:total_T)
    pool = _slds_workspace_pool(slds, nothing, T_max, ntrials; npool=npool)
    plan = _slds_trial_plan(nothing, ntrials, length(pool.slots))
    sws = SmoothWorkspace(T, k, lds1.obs_dim, T_max; ux_dim=lds1.ux_dim, uy_dim=lds1.uy_dim)
    sws_pool = _slds_mstep_pool(slds, T_max, max(1, min(npool, K)))
    sws_pool[1] = sws
    sws_all = SmoothWorkspace(
        T, k, lds1.obs_dim, T_max; ux_dim=lds1.ux_dim, uy_dim=lds1.uy_dim
    )
    _td_init_const_blocks!(sws_all, lds1, data)
    sufs = [_initialize_td_sufficient_statistics(T, slds.LDSs[j], tsteps) for j in 1:K]
    suf_all = _initialize_td_sufficient_statistics(T, lds1, tsteps)
    x_samples = [Array{T,3}(undef, k, Ti, num_samples) for Ti in tsteps]
    noise_bufs = rng_mode === :global ? _slds_noise_buffers(x_samples) : nothing
    weights_of = _shared_emission_weights_of(fb_storage, seq_ends)

    # The warm start: every trial smoothed under uniform (or the warm-up's)
    # responsibilities, drawing the first samples.
    γ_init = if warm_logL === nothing
        nothing
    else
        copyto!(dl.logL, warm_logL)
        HMMs.forward_backward!(
            fb_storage,
            dl,
            obs_seq,
            control_seq;
            seq_ends=seq_ends,
            transition_marginals=true,
        )
        copy(fb_storage.γ)
    end
    function warmstart(x_draws)
        return _slds_warmstart!(
            slds,
            nothing,
            nothing,
            tfs,
            data.y,
            x_draws,
            pool,
            plan,
            tsteps,
            K;
            rng=rng,
            rng_mode=rng_mode,
            noise_bufs=noise_bufs,
            ux0=data.ux0,
            ux=data.ux,
            uy=data.uy,
            newton_max_iter=newton_max_iter,
            newton_tol=newton_tol,
            γ_init=γ_init,
        )
    end
    warmstart(x_samples)
    ctx = (;
        tfs, x_samples, data, suf_all, sws_all, pool, resmooth=() -> warmstart(nothing)
    )
    _start_shared_emission_fit!(slds, ctx; start_rounds)

    prog = if progress
        Progress(max_iter; desc="Fitting kernel SLDS via EM...", barlen=50, showspeed=true)
    else
        nothing
    end
    elbos = Vector{T}(undef, max_iter)
    newton_unconverged = 0
    for iter in 1:max_iter
        warming = iter <= discrete_warmup
        newton_unconverged = estep!(
            slds,
            tfs,
            fb_storage,
            dl,
            data.y,
            x_samples,
            pool,
            plan;
            rng=rng,
            rng_mode=rng_mode,
            noise_bufs=noise_bufs,
            obs_seq=obs_seq,
            control_seq=control_seq,
            seq_ends=seq_ends,
            ux0=data.ux0,
            ux=data.ux,
            uy=data.uy,
            smoothing_iters=smoothing_iters,
            newton_max_iter=newton_max_iter,
            newton_tol=newton_tol,
            clamp_logL=warming ? warm_logL : nothing,
        )
        _shared_emission_statistics!(
            sufs, suf_all, slds, tfs, data, weights_of, sws_pool, sws_all
        )
        if iter == 1
            _start_shared_emission_priors!(slds.LDSs, sufs, suf_all)
            refresh_slds_pool!(pool, slds)
        end
        elbos[iter] = elbo!(
            slds,
            tfs,
            fb_storage,
            data.y,
            pool,
            plan;
            seq_ends=seq_ends,
            ux0=data.ux0,
            ux=data.ux,
            uy=data.uy,
            tied=tied,
        )
        _holdout_due(monitor, iter) &&
            _holdout_record!(monitor, slds, iter; train_elbo=elbos[iter])
        if _holdout_stop(monitor)
            prog !== nothing && finish!(prog)
            resize!(elbos, iter)
            return _fit_result(monitor, elbos, slds)
        end
        stop = callback !== nothing && callback(slds, iter) === true
        #= Return a scored iterate: the trace's last entry is the score of the
        parameters handed back, so no M-step runs after it. =#
        if stop || iter == max_iter
            prog !== nothing && finish!(prog)
            resize!(elbos, iter)
            break
        end
        warming || StatsAPI.fit!(
            dl,
            fb_storage,
            obs_seq;
            seq_ends=seq_ends,
            A_prior=slds.A_prior,
            πₖ_prior=slds.πₖ_prior,
        )
        _shared_emission_mstep!(slds.LDSs, sufs, suf_all, sws)
        Tm = _shared_emission_gauge_step!(slds, suf_all)
        Tm === nothing || _gauge_posteriors!(tfs, x_samples, Tm)
        refresh_slds_pool!(pool, slds)
        prog !== nothing && next!(prog)
    end
    newton_unconverged > 0 && @warn(
        "SLDS fit: the final E-step left trials short of their Newton MAP; the " *
            "last ELBO is scored at unconverged means. Raise `newton_max_iter` or " *
            "`smoothing_iters`.",
        newton_unconverged,
        newton_max_iter,
        maxlog = 1,
    )
    return _fit_result(monitor, elbos, slds)
end

# ----------------------------------------------------------------------------
# The bound's parameter terms
# ----------------------------------------------------------------------------

"""
    _slds_prior_logdensity(slds::SLDS with a shared structured emission, tied=Symbol[])

The parameters' terms of the bound of a shared-emission switching model: every
regime's dynamics priors and posteriors (`_state_prior_logdensity`: `q(Q_k)`'s
prior side, `q(A_k)`, `q(B_k)`, the `IWPrior`/`MNPrior` terms), the shared
initial state's priors and the gauge offset once, the emission's
(`_obs_prior_logdensity`: `R`'s prior, `E[log p(H | w)] + H[q(H)]`, the weights'
log-prior), the chain's Dirichlet terms. A `KernelPrior` shared by several
regimes, and a shared mean basis of `A`, are one set of hyperparameters: their
log-prior (and `q(β)`'s terms) is counted once per role, not once per regime.
"""
function _slds_prior_logdensity(
    slds::SLDS{T,<:GaussianStateModel,<:StructuredGaussianObservationModel},
    tied::AbstractVector{Symbol}=Symbol[],
) where {T<:Real}
    _check_shared_emission_ties(tied)
    return _shared_emission_logprior(slds.LDSs) + _slds_chain_prior_logdensity(slds)
end

#= Those terms without the chain's, for the regimes `ldss` of any model that share
their emission. By default the regimes share the initial state too, and every regime has
dynamics of its own. `slots` (`_shared_initial_slots`) says otherwise: each version of a
parameter that regimes share is counted once, and `ab_cols` are the columns of its
`[A b B]` that a regime's prior prices (`_tied_prior_cols`). `emissions` are the regimes
whose emissions are counted. =#
function _shared_emission_logprior(
    ldss::AbstractVector; slots=nothing, ab_cols=nothing, emissions=ldss[1:1]
)
    total = if slots === nothing
        sum(
            _state_prior_logdensity(lds, nothing; initial=(k == 1)) for
            (k, lds) in enumerate(ldss)
        )
    else
        _regimes_state_logprior(ldss, slots, ab_cols)
    end
    total += sum(_obs_prior_logdensity(lds, nothing) for lds in emissions)
    # Shared hyperparameters: each (object, role) once.
    counted = IdDict{Any,Int}()
    dynamics = slots === nothing ? ldss : ldss[_slot_representatives(slots[_G_AB])]
    for lds in dynamics
        sm = lds.state_model
        kq, ka, kb = _q_kernel(sm), _a_kernel(sm), _b_kernel(sm)
        if kq !== nothing
            counted[(kq.prior, :Q)] = get(counted, (kq.prior, :Q), 0) + 1
        end
        if ka !== nothing
            counted[(ka.rows, :rows)] = get(counted, (ka.rows, :rows), 0) + 1
            counted[(ka.cols, :cols)] = get(counted, (ka.cols, :cols), 0) + 1
            if ka.mean_basis !== nothing
                key = (ka.mean_basis, :mean)
                counted[key] = get(counted, key, 0) + 1
            end
        end
        if kb !== nothing
            for p in kb.priors
                counted[(p, :B)] = get(counted, (p, :B), 0) + 1
            end
        end
    end
    for ((obj, role), n) in counted
        n > 1 || continue
        term = role === :mean ? _mean_bound(obj) : _kernel_logprior(obj)
        total -= (n - 1) * term
    end
    return total
end

# The priors of the regimes' state models, each version of a parameter once, and with
# kernel priors on the dynamics their terms of the bound.
function _regimes_state_logprior(ldss::AbstractVector, slots, ab_cols)
    T = eltype(ldss[1].state_model.A)
    total = _grouped_state_prior_logdensity(ldss, slots, T; ab_cols)
    for u in _slot_representatives(slots[_G_AB])
        sm = ldss[u].state_model
        sm.A_prior === nothing || (total += _mn_bound(sm.A_prior))
        sm.B_prior === nothing || (total += _input_bound(sm.B_prior))
    end
    return total
end

# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------

"""
    _slds_score_start!(slds, tfs, fb_storage, data, seq_ends, pool)

Before a bound is scored on data a fit has not seen (`smooth`, `elbo`): a
shared-emission switching model whose dynamics priors have no posteriors yet
(a model not fitted) starts them from this data's posteriors, as the LDS's
`elbo` does (`_start_covariance_priors!(…; fit=false)`). Priors that are started already
get the counts of this model's bound (`_shared_emission_prior_counts!`): the regimes may
be copies of a fitted LDS, whose bound has others. A no-op for every other model.
"""
_slds_score_start!(::SLDS, args...) = nothing

function _slds_score_start!(
    slds::SLDS{T,<:GaussianStateModel,<:StructuredGaussianObservationModel},
    tfs,
    fb_storage,
    data,
    seq_ends,
    pool,
) where {T<:Real}
    _shared_emission_priors_started(slds) &&
        return _shared_emission_prior_counts!(slds.LDSs)
    K = length(slds.LDSs)
    tsteps = data.tsteps
    T_max = maximum(tsteps)
    lds1 = slds.LDSs[1]
    sws = SmoothWorkspace(
        T, lds1.latent_dim, lds1.obs_dim, T_max; ux_dim=lds1.ux_dim, uy_dim=lds1.uy_dim
    )
    sws_all = SmoothWorkspace(
        T, lds1.latent_dim, lds1.obs_dim, T_max; ux_dim=lds1.ux_dim, uy_dim=lds1.uy_dim
    )
    _td_init_const_blocks!(sws_all, lds1, data)
    sufs = [_initialize_td_sufficient_statistics(T, slds.LDSs[j], tsteps) for j in 1:K]
    suf_all = _initialize_td_sufficient_statistics(T, lds1, tsteps)
    _shared_emission_statistics!(
        sufs,
        suf_all,
        slds,
        tfs,
        data,
        _shared_emission_weights_of(fb_storage, seq_ends),
        [sws],
        sws_all,
    )
    _start_shared_emission_priors!(slds.LDSs, sufs, suf_all)
    refresh_slds_pool!(pool, slds)
    return nothing
end

# The Gaussian SLDS at the posterior means (the loading `Ĉ`, each regime's `Â_k`,
# `B̂_k`, `Q̃_k`), sharing every array, with no priors.
function _plugin_slds(
    slds::SLDS{T,<:GaussianStateModel,<:StructuredGaussianObservationModel}
) where {T<:Real}
    lds1 = slds.LDSs[1]
    om = lds1.obs_model
    plain = GaussianObservationModel(;
        C=om.C, R=om.R, d=om.d, D=om.D, R_diagonal=om.R_diagonal, R_blocks=om.R_blocks
    )
    ldss = map(slds.LDSs) do lds
        sm = lds.state_model
        plain_sm = GaussianStateModel(;
            A=sm.A, Q=sm.Q, b=sm.b, x0=sm.x0, P0=sm.P0, B0=sm.B0, B=sm.B
        )
        LinearDynamicalSystem{T,typeof(plain_sm),typeof(plain)}(
            plain_sm,
            plain,
            lds.latent_dim,
            lds.obs_dim,
            lds.ux_dim,
            lds.uy_dim,
            lds.fit_bool[1:6],
        )
    end
    return SLDS(; A=slds.A, πₖ=slds.πₖ, LDSs=ldss)
end

"""
    loglikelihood(slds, y; kwargs...)   # a shared constrained or kernel-prior emission

The plug-in score of a switching model whose regimes share a constrained or
kernel-prior emission: the variational bound of the Gaussian SLDS at the
posterior means (the loading `obs_model.C`, each regime's `A_k`, `B_k`, `Q_k` as
stored), on `y`, with no parameter priors: `smooth(plain, y).elbo − log_prior`
for that plain model, a lower bound on its `log p(y | θ̂)`. As the LDS's
`loglikelihood` for these emissions it leaves out the parameters' uncertainty
and the priors' terms, which [`elbo`](@ref) includes, and it is comparable with
a `GaussianObservationModel` SLDS's data-only bound. A switching model has no
exact likelihood (the sum over `K^T` regime paths), hence a bound rather than
the LDS's Kalman likelihood. Keywords are [`smooth`](@ref)'s.
"""
function StatsAPI.loglikelihood(slds::_StructuredSLDS, y; kwargs...)
    result = smooth(_plugin_slds(slds), y; kwargs...)
    return result.elbo - result.log_prior
end

# A held-out snapshot copies the regimes' state models and the shared emission in
# one `deepcopy`, so priors shared by the regimes stay shared once restored.
function _param_snapshot(slds::_StructuredSLDS)
    states = [lds.state_model for lds in slds.LDSs]
    return (copy(slds.A), copy(slds.πₖ), deepcopy((states, slds.LDSs[1].obs_model)))
end

function _restore_params!(slds::_StructuredSLDS, snap::Tuple)
    copyto!(slds.A, snap[1])
    copyto!(slds.πₖ, snap[2])
    states, om = snap[3]
    for (lds, sm) in zip(slds.LDSs, states)
        _copy_model!(lds.state_model, sm)
    end
    _copy_model!(slds.LDSs[1].obs_model, om)
    return slds
end

# ----------------------------------------------------------------------------
# Accessors
# ----------------------------------------------------------------------------

"""
    kernel_weights(slds) -> NamedTuple

The fitted kernel weights of a switching model ([`SLDS`](@ref) or
[`ChangepointLDS`](@ref)) whose regimes share a constrained or kernel-prior
emission: `emission` (the loading's prior, or `nothing`), `R` (a `KernelIWPrior` on `R`, or `nothing`) and `regimes`, one
`(; Q, A, B)` per regime ([`kernel_weights`](@ref) of each prior, `nothing`
without one). Regimes that share a prior's weights report the same values.
"""
kernel_weights(slds::_StructuredSLDS) = _shared_emission_weights(slds.LDSs)

function _shared_emission_weights(ldss::AbstractVector)
    om = ldss[1].obs_model
    regimes = map(ldss) do lds
        sm = lds.state_model
        kq, ka, kb = _q_kernel(sm), _a_kernel(sm), _b_kernel(sm)
        (;
            Q=kq === nothing ? nothing : kernel_weights(kq),
            A=ka === nothing ? nothing : kernel_weights(ka),
            B=kb === nothing ? nothing : kernel_weights(kb),
        )
    end
    return (;
        emission=om.prior === nothing ? nothing : kernel_weights(om.prior),
        R=om.R_prior isa KernelIWPrior ? kernel_weights(om.R_prior) : nothing,
        regimes,
    )
end

"""
    kernel_priors(slds) -> Vector{NamedTuple}

Every distinct [`KernelPrior`](@ref) of a switching model ([`SLDS`](@ref) or
[`ChangepointLDS`](@ref)) whose regimes share a constrained or kernel-prior emission,
once each, as `(; name, prior, regimes)`:
`name` the role (`"H"`, `"R"`, `"Q"`, `"A_rows"`, `"A_cols"`, `"B<g>"` for input
group `g`, 1-based), `prior` the object (its `weights`, `weights_cov`, `trees`)
and `regimes` the regimes that hold it (every regime for the emission's). A
prior shared by several regimes appears once with all of them; a per-regime one
once per regime. A prior that is both the receiver and the sender prior of `A`
appears as `"A_rows"` only.
"""
kernel_priors(slds::_StructuredSLDS) = _shared_emission_kernel_priors(slds.LDSs)

function _shared_emission_kernel_priors(ldss::AbstractVector)
    om = ldss[1].obs_model
    K = length(ldss)
    found = Any[]
    om.prior === nothing || push!(found, ("H", om.prior, collect(1:K)))
    om.R_prior isa KernelIWPrior && push!(found, ("R", om.R_prior.prior, collect(1:K)))
    entries = Tuple{String,Any,Int}[]
    for (k, lds) in enumerate(ldss)
        sm = lds.state_model
        kq, ka, kb = _q_kernel(sm), _a_kernel(sm), _b_kernel(sm)
        kq === nothing || push!(entries, ("Q", kq.prior, k))
        if ka !== nothing
            push!(entries, ("A_rows", ka.rows, k))
            ka.cols === ka.rows || push!(entries, ("A_cols", ka.cols, k))
        end
        if kb !== nothing
            for (g, p) in enumerate(kb.priors)
                push!(entries, ("B$g", p, k))
            end
        end
    end
    for (prior, idx) in _identity_groups([e[2] for e in entries])
        push!(
            found, (entries[idx[1]][1], prior, sort!(unique([entries[i][3] for i in idx])))
        )
    end
    return [(; name, prior, regimes) for (name, prior, regimes) in found]
end

"""
    kernel_unit_steps(slds) -> (; steps, capped, rejected)

[`kernel_unit_steps`](@ref) summed over every distinct kernel prior of a
shared-emission switching model ([`kernel_priors`](@ref)), each counted once.
"""
kernel_unit_steps(slds::_StructuredSLDS) = _shared_emission_unit_steps(slds.LDSs)

function _shared_emission_unit_steps(ldss::AbstractVector)
    priors = _shared_emission_kernel_priors(ldss)
    isempty(priors) && return (; steps=0, capped=0, rejected=0)
    return reduce(_add_unit_steps, (kernel_unit_steps(p.prior) for p in priors))
end

"""
    dynamics_posterior(slds) -> Vector

`q(A_k)` of each regime ([`dynamics_posterior`](@ref) of its state model;
`nothing` for a regime without a [`KernelMNPrior`](@ref)).
"""
dynamics_posterior(slds::SLDS) = [dynamics_posterior(lds.state_model) for lds in slds.LDSs]

"""
    input_posterior(slds) -> Vector

`q(B_k)` of each regime ([`input_posterior`](@ref) of its state model; `nothing`
for a regime without a [`KernelInputPrior`](@ref)).
"""
input_posterior(slds::SLDS) = [input_posterior(lds.state_model) for lds in slds.LDSs]

"""
    mean_coefficients(slds) -> Vector

The structured mean of each regime's [`KernelMNPrior`](@ref)
([`mean_coefficients`](@ref); `nothing` without a prior on `A` or a mean basis).
Regimes that share the mean report the same coefficients.
"""
function mean_coefficients(slds::SLDS)
    return map(slds.LDSs) do lds
        ka = _a_kernel(lds.state_model)
        ka === nothing ? nothing : mean_coefficients(ka)
    end
end

"""
    emission_posterior(slds) -> LoadingPosterior or nothing

`q(H)` of the emission a switching model's regimes share
([`emission_posterior`](@ref) of `slds.LDSs[1].obs_model`).
"""
emission_posterior(slds::_StructuredSLDS) = emission_posterior(slds.LDSs[1].obs_model)
