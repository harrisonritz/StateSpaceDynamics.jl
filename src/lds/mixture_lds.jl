#=============================================================================
Mixture LDS

    z ~ Categorical(π),   π = softmax([0; h0 + W uz])        one state for the whole trial
    x_1 ~ N(x0_z, P0_z)                                      (N(B0_z u0, P0_z) with ux0)
    x_t = A_z x_{t-1} + b_z + B_z u_{t-1} + N(0, Q_z)
    y_t = C_z x_t + d_z + D_z v_t + N(0, R_z)

Every trial belongs to one of `K` states, each a linear dynamical system. Which one is
hidden, and the inputs `uz`, one vector per trial, can change the odds. The states can
share any subset of the parameters ("tied").

The likelihood is a sum of `K` Kalman likelihoods (`numerics/mixture.jl`), so `fit!` is EM
without sampling or a variational bound. With a constrained or kernel-prior emission, or
kernel priors on the dynamics, the parameters have posteriors, and the fit is variational
in the parameters only, as the changepoint model's is.

Most of the M-step is shared with other models: the tied updates are the SLDS's
(`grouped_em.jl`, `fit_SLDS.jl`), those of a constrained or kernel-prior emission the
shared-emission SLDS's (`fit_kernel_SLDS.jl`), and the partial pooling of the dynamics
(`shrink`) and the update of the states' probabilities the changepoint model's
(`changepoint_lds.jl`, `changepoint_timing.jl`).

    Model:           MixtureLDS, mixture_lds, MixtureWeights, reorder_states!
    Fit:             fit!(mix, y; ux0, ux, uy, uz, state, responsibilities, ...)
    Posterior:       smooth(mix, y; ...)  # (; γ, state_loglik, log_prior, x, ...)
    Log-likelihood:  loglikelihood(mix, y; ...), trial_elbos(mix, y; ...)
    Objective:       elbo(mix, y; ...)    # log-likelihood + log-prior
    Sample:          rand(rng, mix, tsteps; ...)
=============================================================================#

"""
    MixtureWeights(K, inputs=0; ridge=1e-2, h0_mean=zeros(K - 1), fit=true, T=Float64)

The probabilities of the `K` states of a [`MixtureLDS`](@ref):

    P(state k of trial n) = π[k],   π = softmax([0; h0 + W * uz[:, n]])

`h0` and `W` are the log-odds of the states `2, …, K` against state 1 and the inputs'
effects on them. The fit starts from `h0 = h0_mean` and `W = 0`.

# Fields
- `h0` (`K − 1`), `W` (`(K − 1) × inputs`).
- `h0_mean` (`K − 1`): the mean of `h0`'s Gaussian prior; zero is equal probabilities.
- `ridge`: the precision of the Gaussian priors on `h0` (about `h0_mean`) and `W` (about
  zero). It must be positive: a state that no trial belongs to, or an input that
  separates the trials, has no finite estimate without it. The priors are on log-odds
  against state 1. With two states they do not depend on which state that is. With more
  they do, weakly.
- `fit`: whether `fit!` updates `h0` and `W`.
"""
mutable struct MixtureWeights{T<:Real}
    h0::Vector{T}
    W::Matrix{T}
    h0_mean::Vector{T}
    ridge::T
    fit::Bool
end

function MixtureWeights(
    K::Int,
    inputs::Int=0;
    ridge::Real=1e-2,
    h0_mean::Union{Nothing,AbstractVector{<:Real}}=nothing,
    fit::Bool=true,
    T::Type{<:Real}=Float64,
)
    centre = h0_mean === nothing ? zeros(T, max(K - 1, 0)) : Vector{T}(h0_mean)
    w = MixtureWeights{T}(copy(centre), zeros(T, K - 1, inputs), centre, T(ridge), fit)
    _validate_mixture_weights(w, K)
    return w
end

# The same weights with elements of type `T`.
function MixtureWeights{T}(w::MixtureWeights) where {T<:Real}
    return MixtureWeights{T}(w.h0, w.W, w.h0_mean, w.ridge, w.fit)
end

function _validate_mixture_weights(w::MixtureWeights, K::Int)
    K >= 2 || throw(ArgumentError("a mixture LDS needs at least two states, got $K"))
    for (name, value) in (("h0", w.h0), ("h0_mean", w.h0_mean))
        length(value) == K - 1 || throw(
            DimensionMismatchError("weights.$name (states − 1)", K - 1, length(value))
        )
    end
    size(w.W, 1) == K - 1 ||
        throw(DimensionMismatchError("weights.W rows (states − 1)", K - 1, size(w.W, 1)))
    w.ridge > 0 ||
        throw(ArgumentError("the ridge of MixtureWeights must be positive, got $(w.ridge)"))
    return nothing
end

#= The same weights as a changepoint hazard, on the same arrays. A trial with a single
possible change, at its first transition, takes branch `j` with the probability of state
`j + 1` and none with that of state 1. So the hazard's prior and M-step are the ones of
these weights. =#
function _as_hazard(w::MixtureWeights{T}) where {T<:Real}
    return ChangepointHazard{T}(w.h0, w.W, w.h0_mean, w.ridge, w.fit)
end

"""
    MixtureLDS{T,S,O}

A mixture of linear dynamical systems: every trial belongs to one of `K` states for its
whole duration, and each state has its own parameters, except those that are tied. Build
one with [`mixture_lds`](@ref).

Where a [`ChangepointLDS`](@ref) lets a trial change its dynamics once and an
[`SLDS`](@ref) at every bin, here a trial never changes. The likelihood is exact, at the
cost of `K` Kalman passes: see [`fit!`](@ref fit!(::MixtureLDS, ::Any)).

# Fields
- `LDSs`: one `LinearDynamicalSystem` per state. The emission is a
  [`GaussianObservationModel`](@ref), or a constrained or kernel-prior one
  ([`ConstrainedGaussianObservationModel`](@ref),
  [`KernelGaussianObservationModel`](@ref),
  [`ConstrainedKernelGaussianObservationModel`](@ref)); when one of these is tied, every
  state holds the same emission object.
- `weights`: the states' probabilities, [`MixtureWeights`](@ref).
- `tied`: the names of the parameters that are the same in every state.
- `charge`: set by a fit with `shrink` whose dynamics have kernel priors: what the
  uncertainty of the dynamics' parameters costs a transition, the same in every state, as
  in a [`ChangepointLDS`](@ref). `nothing` otherwise.
"""
mutable struct MixtureLDS{T<:Real,S<:GaussianStateModel{T},O<:_GaussianNoiseEmission{T}}
    LDSs::Vector{LinearDynamicalSystem{T,S,O}}
    weights::MixtureWeights{T}
    tied::Vector{Symbol}
    charge::Union{Nothing,_TransitionCharge{T}}
end

function MixtureLDS(
    LDSs::Vector{LinearDynamicalSystem{T,S,O}}, weights, tied
) where {T<:Real,S<:GaussianStateModel{T},O<:_GaussianNoiseEmission{T}}
    return MixtureLDS{T,S,O}(LDSs, weights, tied, nothing)
end

# A mixture with constrained or kernel-prior emissions.
const _StructuredMixtureLDS{T<:Real,S<:GaussianStateModel{T},O<:StructuredGaussianObservationModel{T}} = MixtureLDS{
    T,S,O
}

# ----------------------------------------------------------------------------
# Tied parameters
# ----------------------------------------------------------------------------

# Every name that can be tied, in the order of `MixtureLDS.tied`.
const _MIXTURE_PARAMS = (:x0, :P0, :A, :b, :B, :Q, :C, :d, :D, :R)

#= Which parameters the states share, in the units that the M-step fits: the columns
`dyn` of `[A b B]` and `obs` of `[C d D]`, and each of the others. `all_dyn` and `all_obs`:
whether those are all the columns the model has (a `B` or `D` without inputs has none).
`dynamics` and `observation`: whether the states share the whole of that part of the
model, its covariance included. =#
function _mixture_ties(tied::AbstractVector{Symbol}, lds::LinearDynamicalSystem)
    D = lds.latent_dim
    dyn, obs = _tied_dyn_cols(tied, D, lds.ux_dim), _tied_obs_cols(tied, D, lds.uy_dim)
    all_dyn = length(dyn) == D + 1 + lds.ux_dim
    all_obs = length(obs) == D + 1 + lds.uy_dim
    Q, R = :Q in tied, :R in tied
    return (;
        x0=:x0 in tied,
        P0=:P0 in tied,
        dyn,
        all_dyn,
        Q,
        obs,
        all_obs,
        R,
        dynamics=all_dyn && Q,
        observation=all_obs && R,
    )
end
_mixture_ties(mix::MixtureLDS) = _mixture_ties(mix.tied, mix.LDSs[1])

# Whether the states differ in nothing, so that the model is one LDS.
_ties_everything(ties) = ties.x0 && ties.P0 && ties.dynamics && ties.observation

_has_dynamics_kernel(sm) = any(!isnothing, (_q_kernel(sm), _a_kernel(sm), _b_kernel(sm)))

# A state's own copy of state 1's `value`. A kernel prior holds the posterior of the
# parameter, which is one for tied states, so those hold the same object.
_tied_copy(value) = deepcopy(value)
_tied_copy(prior::Union{KernelIWPrior,KernelMNPrior,KernelInputPrior}) = prior

#= Give the states the first state's tied parameters, with their priors. A prior on
`[A b B]` or `[C d D]` is one object for the regression, so it is tied with any part of it. =#
function _tie_states!(ldss::AbstractVector, ties)
    structured = ldss[1].obs_model isa StructuredGaussianObservationModel
    names(cols, D, all) = all[[any(<=(D), cols), D + 1 in cols, any(>(D + 1), cols)]]
    D = ldss[1].latent_dim
    state, observation = Symbol[], Symbol[]
    ties.x0 && append!(state, (:x0, :B0, :x0_prior))
    ties.P0 && append!(state, (:P0, :P0_prior))
    append!(state, names(ties.dyn, D, [:A, :b, :B]))
    isempty(ties.dyn) || append!(state, (:AB_prior, :A_prior, :B_prior))
    ties.Q && append!(state, (:Q, :Q_prior))
    if !structured              # the states share a structured emission as an object
        append!(observation, names(ties.obs, D, [:C, :d, :D]))
        isempty(ties.obs) || append!(observation, (:CD_prior, :d_fixed_zero))
        ties.R && append!(observation, (:R, :R_prior, :R_diagonal, :R_blocks))
    end
    for lds in ldss[2:end]
        for name in state
            value = _tied_copy(getproperty(ldss[1].state_model, name))
            setproperty!(lds.state_model, name, value)
        end
        for name in observation
            value = _tied_copy(getproperty(ldss[1].obs_model, name))
            setproperty!(lds.obs_model, name, value)
        end
    end
    return ldss
end

# ----------------------------------------------------------------------------
# Construction and validation
# ----------------------------------------------------------------------------

# The entries of `fit_bool` for each of the `K` states: one for all, or a vector of them.
function _mixture_fit_bools(fit_bool, K::Int)
    one_for_all = !(fit_bool isa AbstractVector) || fit_bool isa AbstractVector{Bool}
    entries = one_for_all ? fill(fit_bool, K) : fit_bool
    length(entries) == K ||
        throw(DimensionMismatchError("fit_bool (one per state)", K, length(entries)))
    return [e isa AbstractVector ? Vector{Bool}(e) : e for e in entries]
end

# What an M-step writes in place in a state model and in an emission.
const _MIXTURE_STATE_FIELDS = (:A, :b, :B, :Q, :x0, :B0, :P0, :gauge)
const _MIXTURE_OBS_FIELDS = (:C, :d, :D, :R, :excess)

# The names of `fields` that the model has: only a constrained or kernel-prior emission has
# an `excess`.
_present_fields(model, fields) = filter(name -> hasproperty(model, name), fields)

#= `models`, with a copy in the place of every object that is in `seen` already: a whole
model, or the value of one of its `fields`. It adds all of them to `seen`. Without it, two
parameters that are one array, of two states or of one, would be written over each other. =#
function _own_objects(models::AbstractVector, fields, seen=Base.IdSet{Any}())
    function own(object)
        mine = object in seen ? deepcopy(object) : object
        push!(seen, mine)
        return mine
    end
    return map(models) do given
        model = own(given)
        for name in _present_fields(model, fields)
            value = getproperty(model, name)
            mine = own(value)
            mine === value || setproperty!(model, name, mine)
        end
        model
    end
end

"""
    mixture_lds(obs_model, state_models; weights=nothing, tied_params=nothing,
                fit_bool=nothing)

A [`MixtureLDS`](@ref) of `K` states from their emissions and state models.

- `obs_model`: one emission, with which every state starts, or a vector of `K`.
- `state_models`: `K ≥ 2` `GaussianStateModel`s.
- `weights`: the states' probabilities, [`MixtureWeights`](@ref), converted to the state
  models' element type if they have another; by default without inputs.
- `tied_params`: the parameters that are the same in every state: a name or a vector of
  names from `:x0`, `:P0`, `:A`, `:b`, `:B`, `:Q`, `:C`, `:d`, `:D`, `:R`, and the aliases
  `:observation` (`C`, `d`, `D`, `R`), `:initial` (`x0`, `P0`) and `:dynamics` (`A`, `b`, `B`,
  `Q`). With initial-state inputs `:x0` is their regression `B0`, which `:B0` names too. By
  default nothing is tied.
- `fit_bool`: as for `LinearDynamicalSystem`, one for all states or a vector of `K`. The
  entries of a tied parameter must agree.

A tied parameter and its priors are the first state's, copied to the others. The model
holds the given state models, emissions and `weights` (unless those had to be converted),
and [`fit!`](@ref fit!(::MixtureLDS, ::Any)) changes them: give copies (`deepcopy`) when you
build several models from them, or a second fit starts where the first ended. A model or an
array (`A`, `b`, `B`, `Q`, `x0`, `B0`, `P0`, `C`, `d`, `D`, `R`) that is given more than once, for
several states or for several parameters, is copied, so that each parameter of each state
has its own.

With a constrained or kernel-prior emission (`C = basis * H`, a [`KernelPrior`](@ref) on
`H`) the observation is tied as a whole, and is then one object that every state holds, or
not at all. Each state's dynamics may have a [`KernelIWPrior`](@ref) on `Q`, a
[`KernelMNPrior`](@ref) on `A` and a [`KernelInputPrior`](@ref) on `B`, with
hyperparameters of their own or, where the observation is tied, shared by the states
([`regime_priors`](@ref)). Dynamics with such priors are tied as a whole or not at all.

```julia
states = [GaussianStateModel(; A, Q, b, x0, P0) for _ in 1:2]
mix = mixture_lds(emission, states; tied_params=[:observation, :initial])
```
"""
function mixture_lds(
    obs_model,
    state_models::AbstractVector;
    weights::Union{Nothing,MixtureWeights}=nothing,
    tied_params=nothing,
    fit_bool=nothing,
)
    K = length(state_models)
    K >= 2 || throw(ArgumentError("a mixture LDS needs at least two states, got $K"))
    each = obs_model isa AbstractVector ? collect(obs_model) : fill(obs_model, K)
    length(each) == K ||
        throw(DimensionMismatchError("obs_model (one per state)", K, length(each)))
    for (k, om) in enumerate(each)
        om isa _GaussianNoiseEmission || throw(
            ArgumentError(
                "state $k has a $(nameof(typeof(om))): a mixture LDS needs a " *
                "GaussianObservationModel or a constrained or kernel-prior emission; " *
                "Poisson, composite and spline emissions are not supported",
            ),
        )
        state_models[k] isa GaussianStateModel || throw(
            ArgumentError(
                "state $k has a $(nameof(typeof(state_models[k]))): a mixture LDS needs " *
                "GaussianStateModels",
            ),
        )
    end
    held = Base.IdSet{Any}()             # of the state models and the emissions together
    sms = _own_objects(state_models, _MIXTURE_STATE_FIELDS, held)
    names = _resolve_tied_params(sms[1], each[1], tied_params; always=())
    tied = Symbol[name for name in _MIXTURE_PARAMS if name in names]
    structured = each[1] isa StructuredGaussianObservationModel
    fit = _mixture_fit_bools(fit_bool, K)
    model1 = LinearDynamicalSystem(sms[1], each[1]; fit_bool=fit[1])
    ties = _mixture_ties(tied, model1)
    one_emission = structured && ties.observation
    oms = _own_objects(one_emission ? each[1:1] : each, _MIXTURE_OBS_FIELDS, held)
    one_emission && (oms = fill(oms[1], K))
    ldss = [
        k == 1 ? model1 : LinearDynamicalSystem(sms[k], oms[k]; fit_bool=fit[k]) for
        k in 1:K
    ]
    ldss = [ldss...]
    ldss isa Vector{<:LinearDynamicalSystem{T,S,O}} where {T,S,O} || throw(
        ArgumentError(
            "every state of a mixture LDS needs state and observation models of the same " *
            "types (the same kind of emission and prior, and the same array types)",
        ),
    )
    _tie_states!(ldss, ties)
    T = eltype(sms[1].A)
    w = weights === nothing ? MixtureWeights(K; T=T) : weights
    mix = MixtureLDS(ldss, w isa MixtureWeights{T} ? w : MixtureWeights{T}(w), tied)
    validate_mixture_lds(mix)
    return mix
end

# The most unknowns of a tied regression whose covariance is free, and of a regression of
# which the dynamics tie a part. Their solution needs the square of that many numbers.
const _MIXTURE_GLS_UNKNOWNS = 10_000
const _MIXTURE_PARTIAL_UNKNOWNS = 20_000

function _check_tied_size(what::String, unknowns::Int, most::Int, instead::String)
    unknowns <= most || throw(
        ArgumentError(
            "tied_params: $what is a regression with $unknowns unknowns that have to be " *
            "solved for together, more than the $most that a mixture LDS allows; $instead",
        ),
    )
    return nothing
end

function _check_tied_sizes(ties, lds::LinearDynamicalSystem)
    (; latent_dim, obs_dim, ux_dim, uy_dim, state_model) = lds
    D = latent_dim
    ties.x0 &&
        !ties.P0 &&
        _check_tied_size(
            "x0 (or B0) without P0",
            D * max(1, _state_ux0_dim(state_model)),
            _MIXTURE_GLS_UNKNOWNS,
            "tie P0 too, or free x0",
        )
    if !isempty(ties.obs) && !ties.observation
        _check_tied_size(
            ties.all_obs ? "[C d D] without R" : "a part of [C d D]",
            obs_dim * length(ties.obs),
            _MIXTURE_GLS_UNKNOWNS,
            "tie the whole :observation, or free it",
        )
    end
    if ties.all_dyn && !ties.Q
        _check_tied_size(
            "[A b B] without Q",
            D * (D + 1 + ux_dim),
            _MIXTURE_GLS_UNKNOWNS,
            "tie Q too, or free the regression",
        )
    elseif !isempty(ties.dyn) &&
        !ties.all_dyn &&
        (ties.Q || !_ties_inputs_alone(_DynBlock(), lds, ties.dyn))
        _check_tied_size(
            "a part of [A b B]",
            D * length(ties.dyn),
            _MIXTURE_PARTIAL_UNKNOWNS,
            "tie :dynamics as a whole, tie :B alone with Q free, or free the regression",
        )
    end
    return nothing
end

# A prior on a regression that is tied in part, beside a tied covariance, must be a prior
# on the tied columns and one on the others (`_split_mn_prior`).
function _check_tied_priors(ties, lds::LinearDynamicalSystem)
    parts = [
        (_DynBlock(), ties.dyn, ties.all_dyn, ties.Q),
        (_ObsBlock(), ties.obs, ties.all_obs, ties.R),
    ]
    for (block, cols, all_cols, noise) in parts
        (noise && !isempty(cols) && !all_cols) || continue
        others = setdiff(1:_block_width(block, lds), cols)
        _split_mn_prior(_block_prior(block, lds), cols, others, "tied_params")
    end
    return nothing
end

# What the tied parameters need: equal values, and `fit_bool` entries that agree.
function _check_tied_values(ldss::AbstractVector, ties)
    D = ldss[1].latent_dim
    fitted = [
        (ties.x0, _G_X0, "x0"),
        (ties.P0, _G_P0, "P0"),
        (!isempty(ties.dyn), _G_AB, "[A b B]"),
        (ties.Q, _G_Q, "Q"),
        (!isempty(ties.obs), _G_CD, "[C d D]"),
        (ties.R, _G_R, "R"),
    ]
    lds1 = ldss[1]
    sm1, om1 = lds1.state_model, lds1.obs_model
    for (k, lds) in enumerate(ldss)
        sm, om = lds.state_model, lds.obs_model
        for (tied, slot, name) in fitted
            !tied ||
                lds.fit_bool[slot] == lds1.fit_bool[slot] ||
                throw(
                    ArgumentError(
                        "fit_bool: $name is tied, wholly or in part, so its entry must be " *
                        "the same in every state; state $k's differs from state 1's",
                    ),
                )
        end
        same =
            (!ties.x0 || (sm.x0 == sm1.x0 && sm.B0 == sm1.B0)) &&
            (!ties.P0 || sm.P0 == sm1.P0) &&
            (!ties.Q || sm.Q == sm1.Q) &&
            (!ties.R || om.R == om1.R)
        for (block, cols) in ((_DynBlock(), ties.dyn), (_ObsBlock(), ties.obs))
            isempty(cols) && continue
            weights = _block_weights(block, lds)
            same &= view(weights, :, cols) == view(_block_weights(block, lds1), :, cols)
        end
        same || throw(
            ArgumentError(
                "a tied parameter of state $k differs from state 1's; build the model " *
                "with mixture_lds, which copies state 1's, and change it in every state",
            ),
        )
    end
    return nothing
end

# The objects that hold the hyperparameters of an emission's, or of a state model's,
# kernel priors.
function _kernel_objects(om::_GaussianNoiseEmission)
    objects = Any[]
    om isa StructuredGaussianObservationModel &&
        om.prior !== nothing &&
        push!(objects, om.prior)
    om.R_prior isa KernelIWPrior && push!(objects, om.R_prior.prior)
    return objects
end
function _kernel_objects(sm::GaussianStateModel)
    kq, ka, kb = _q_kernel(sm), _a_kernel(sm), _b_kernel(sm)
    objects = Any[]
    kq === nothing || push!(objects, kq.prior)
    ka === nothing || append!(objects, unique(objectid, [ka.rows, ka.cols]))
    ka === nothing || ka.mean_basis === nothing || push!(objects, ka.mean_basis)
    kb === nothing || append!(objects, unique(objectid, kb.priors))
    return objects
end

# The rules for constrained and kernel-prior emissions and for kernel priors.
function _validate_mixture_kernels(ldss::Vector, ties)
    lds1 = ldss[1]
    sms = [lds.state_model for lds in ldss]
    if !(lds1.obs_model isa StructuredGaussianObservationModel)
        any(_uses_kernel_noise_or_fixed_loading, ldss) && throw(
            ArgumentError(
                "kernel priors on Q, R, A or B are available in a mixture LDS only beside " *
                "a constrained or kernel-prior emission; C_fixed is not available in one",
            ),
        )
        all(sm -> sm.gauge === nothing, sms) ||
            throw(ArgumentError("an affine gauge is not available in a mixture LDS"))
        return nothing
    end
    ties.observation ||
        (isempty(ties.obs) && !ties.R) ||
        throw(
            ArgumentError(
                "tied_params: a constrained or kernel-prior emission is tied as a whole or " *
                "not at all; tie :observation, or none of C, d, D and R",
            ),
        )
    kernels = any(_has_dynamics_kernel, sms)
    !kernels ||
        ties.dynamics ||
        (isempty(ties.dyn) && !ties.Q) ||
        throw(
            ArgumentError(
                "tied_params: dynamics with a kernel prior on Q, A or B are tied as a " *
                "whole or not at all, as the posterior of a part has no closed form; tie " *
                ":dynamics, or none of A, b, B and Q",
            ),
        )
    if kernels && !ties.dynamics
        for (name, getter) in (("Q", _q_kernel), ("A", _a_kernel), ("B", _b_kernel))
            present = [p for p in getter.(sms) if p !== nothing]
            allunique(objectid.(present)) || throw(
                ArgumentError(
                    "the states' kernel priors on $name must be objects of their own (each " *
                    "holds its state's posterior); states share hyperparameters through " *
                    "the KernelPrior objects they hold (regime_priors)",
                ),
            )
        end
    end
    if ties.observation
        all(lds -> lds.obs_model === lds1.obs_model, ldss) || throw(
            ArgumentError(
                "the observation is tied, so every state must hold the same emission " *
                "object; build the model with mixture_lds",
            ),
        )
        all(lds -> lds.fit_bool[5:end] == lds1.fit_bool[5:end], ldss) || throw(
            ArgumentError(
                "fit_bool: the observation is tied, so its entries must be the same in " *
                "every state",
            ),
        )
        _validate_pooled_priors(ties.dynamics ? ldss[1:1] : ldss)
        return nothing
    end
    ties.dynamics &&
        kernels &&
        !_latent_coordinates(lds1.obs_model) &&
        throw(
            ArgumentError(
                "tied_params: the kernel priors on the dynamics are seen through the " *
                "loading, and every state has a loading of its own, so the dynamics " *
                "cannot be tied; tie :observation too, or free the dynamics",
            ),
        )
    held = Base.IdSet{Any}()
    for (k, lds) in enumerate(ldss)
        _validate_pooled_priors([lds])
        objects = _kernel_objects(lds.obs_model)
        k > 1 && ties.dynamics || append!(objects, _kernel_objects(lds.state_model))
        any(in(held), objects) && throw(
            ArgumentError(
                "state $k holds a kernel prior's hyperparameters (a KernelPrior or an " *
                "MNMeanBasis) that another state holds too. The states' emissions are " *
                "their own, so their hyperparameters must be too: give each state its own " *
                "copies (regime_priors(prior, K; shared=false)), or tie :observation",
            ),
        )
        foreach(object -> push!(held, object), objects)
    end
    return nothing
end

"""
    validate_mixture_lds(mix)

Check that a [`MixtureLDS`](@ref) can be fitted and scored. Every state must be valid and
of the same size, with an array of its own for every parameter; tied parameters must have
the same values and `fit_bool` entries in every state; and the sizes of the weights must
match the states. A mixture LDS does not support `depends_on`. It supports a gauge and
kernel priors only with constrained or kernel-prior emissions.
"""
function validate_mixture_lds(mix::MixtureLDS)
    ldss = mix.LDSs
    K = length(ldss)
    _validate_mixture_weights(mix.weights, K)
    all(in(_MIXTURE_PARAMS), mix.tied) || throw(
        ArgumentError(
            "the names of tied parameters are $(_join_names(_MIXTURE_PARAMS)); got " *
            "$(mix.tied)",
        ),
    )
    lds1 = ldss[1]
    ties = _mixture_ties(mix)
    shared = lds1.obs_model isa StructuredGaussianObservationModel && ties.observation
    arrays = Base.IdSet{Any}()
    for (k, lds) in enumerate(ldss)
        validate_LDS(lds)
        for name in (:latent_dim, :obs_dim, :ux_dim, :uy_dim)
            getfield(lds, name) == getfield(lds1, name) || throw(
                DimensionMismatchError(
                    "state $k's $name", getfield(lds1, name), getfield(lds, name)
                ),
            )
        end
        sm, om = lds.state_model, lds.obs_model
        _state_ux0_dim(sm) == _state_ux0_dim(lds1.state_model) || throw(
            DimensionMismatchError(
                "state $k's B0 columns",
                _state_ux0_dim(lds1.state_model),
                _state_ux0_dim(sm),
            ),
        )
        (sm.depends_on === nothing && om.depends_on === nothing) ||
            throw(ArgumentError("depends_on is not available in a mixture LDS"))
        own = Any[sm.A, sm.b, sm.B, sm.Q, sm.x0, sm.B0, sm.P0]
        if k == 1 || !shared               # an emission that all states hold counts once
            names = _present_fields(om, _MIXTURE_OBS_FIELDS)
            append!(own, (getproperty(om, name) for name in names))
        end
        for array in own
            isempty(array) && continue
            array in arrays && throw(
                ArgumentError(
                    "state $k holds an array that another state, or another parameter of " *
                    "its own, holds too; every parameter needs an array of its own, " *
                    "because the fit writes into it. mixture_lds copies shared arrays " *
                    "when it builds a model; copy an array before you give it to a second " *
                    "parameter of a model that is built",
                ),
            )
            push!(arrays, array)
        end
    end
    _validate_mixture_kernels(ldss, ties)
    _check_tied_values(ldss, ties)
    _check_tied_sizes(ties, lds1)
    _check_tied_priors(ties, lds1)
    return nothing
end

function Base.show(io::IO, mix::MixtureLDS; gap="")
    lds = mix.LDSs[1]
    println(io, gap, "Mixture of Linear Dynamical Systems:")
    println(io, gap, "------------------------------------")
    println(io, gap, " States: $(length(mix.LDSs)), one for each trial")
    println(io, gap, " Latent dimension: $(lds.latent_dim)")
    println(io, gap, " Observation dimension: $(lds.obs_dim)")
    println(io, gap, " Inputs to the states' probabilities: $(size(mix.weights.W, 2))")
    print(io, gap, " Tied: ", isempty(mix.tied) ? "nothing" : join(mix.tied, ", "))
    return nothing
end

"""
    reorder_states!(mix::MixtureLDS, order) -> mix

Renumber the states of a [`MixtureLDS`](@ref): the new state `i` is the old state
`order[i]`. The weights `h0` and `W` and the prior mean `h0_mean` are log-odds against state
1, and are rewritten for the new one. The likelihood does not change. The weights' prior is
the same function of them as before, which with more than two states and a new first state
gives a slightly different value ([`MixtureWeights`](@ref)).
"""
function reorder_states!(mix::MixtureLDS, order::AbstractVector{<:Integer})
    K = length(mix.LDSs)
    isperm(order) && length(order) == K ||
        throw(ArgumentError("order must be a permutation of the states 1 to $K"))
    w = mix.weights
    # every state's log-odds against the old state 1, then against the new one
    function against_first(odds::AbstractMatrix{T}) where {T}
        all_states = vcat(zeros(T, 1, size(odds, 2)), odds)[order, :]
        return all_states[2:end, :] .- all_states[1:1, :]
    end
    w.h0 = vec(against_first(reshape(w.h0, :, 1)))
    w.h0_mean = vec(against_first(reshape(w.h0_mean, :, 1)))
    w.W = against_first(w.W)
    mix.LDSs = mix.LDSs[order]
    return mix
end

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

# The trials, with what only a mixture reads: the inputs `uz` to the states'
# probabilities, one column per trial, and each trial's state where it is known (0 where
# it is not; `nothing` when no trial's is given).
struct _MixtureData{T<:Real,DT<:Data{T}}
    data::DT
    uz::Matrix{T}
    state::Union{Nothing,Vector{Int}}
end

_state_of(state::Nothing, n::Int) = 0
_state_of(state::AbstractVector{Int}, n::Int) = state[n]

#= The matrices of all trials, from `y` or inputs in any form that `_changepoint_trials`
takes: what the argument `name` has to be is `shape`. =#
function _trial_matrices(x, name::String, shape::String)
    trials = _changepoint_trials(x)
    matrices = trials isa AbstractVector && all(t -> t isa AbstractMatrix{<:Real}, trials)
    matrices::Bool ||
        throw(ArgumentError("$name must be $shape, of real numbers; got a $(typeof(x))"))
    return trials
end

# Those of `ux` or `uy`, with the model's element type: `y` may have another, and so may they.
function _trial_inputs(u, name::String, ::Type{T}) where {T<:Real}
    u === nothing && return nothing
    trials = _trial_matrices(u, name, "a matrix per trial (inputs × bins)")
    return trials isa AbstractVector{<:AbstractMatrix{T}} ? trials : Matrix{T}.(trials)
end

#= One column of inputs per trial, from a `q × N` matrix or from inputs in the shape of
`ux`, one column per bin, which must then be constant within every trial. =#
function _mixture_inputs(uz, q::Int, tsteps::Vector{Int}, ::Type{T}) where {T<:Real}
    N = length(tsteps)
    if uz === nothing
        q == 0 || throw(
            DimensionMismatchError(
                "uz rows (the model's weights have $q inputs, and no uz was given)",
                q,
                0,
            ),
        )
        return zeros(T, 0, N)
    end
    if uz isa AbstractMatrix{<:Real} && size(uz, 2) == N
        size(uz, 1) == q || throw(DimensionMismatchError("uz rows", q, size(uz, 1)))
        values = Matrix{T}(uz)
    else
        shape =
            "a matrix with a column per trial (inputs × trials), or in the shape of ux, a " *
            "matrix per trial (inputs × bins)"
        bins = [Matrix{T}(u) for u in _trial_matrices(uz, "uz", shape)]
        bins = _normalize_multitrial_ux(bins, q, tsteps, T, "uz")
        values = Matrix{T}(undef, q, N)
        for (n, u) in enumerate(bins)
            values[:, n] .= view(u, :, 1)
            for i in 1:q
                all(v -> abs(v - u[i, 1]) <= 1e-8, view(u, i, :)) || throw(
                    ArgumentError(
                        "input $i of uz changes within trial $n. A trial has one state for " *
                        "its whole duration, so the inputs to its probability must be " *
                        "constant within the trial",
                    ),
                )
            end
        end
    end
    all(isfinite, values) || throw(ArgumentError("uz contains non-finite values"))
    return values
end

_checked_states(::Nothing, K::Int, N::Int) = nothing
function _checked_states(state, K::Int, N::Int)
    entries = state isa Union{AbstractArray,Tuple} ? vec(collect(state)) : [state]
    all(k -> k isa Real && k in 0:K, entries) || throw(
        ArgumentError(
            "state must be, for every trial, the state it is known to belong to (1 to $K), " *
            "or 0 when that is not known",
        ),
    )
    length(entries) == N ||
        throw(DimensionMismatchError("state (one per trial)", N, length(entries)))
    return Vector{Int}(entries)
end

#= The given responsibilities, with those of the trials whose state is known replaced by
that knowledge. =#
_checked_responsibilities(::Nothing, K::Int, d::_MixtureData) = nothing
function _checked_responsibilities(given, K::Int, d::_MixtureData{T}) where {T<:Real}
    N = length(d.data.tsteps)
    given isa AbstractMatrix{<:Real} ||
        throw(ArgumentError("responsibilities must be a matrix, states × trials"))
    size(given) == (K, N) || throw(
        DimensionMismatchError("responsibilities (states × trials)", (K, N), size(given)),
    )
    totals = vec(sum(given; dims=1))
    (all(>=(0), given) && all(s -> isapprox(s, 1; atol=1e-6), totals)) || throw(
        ArgumentError(
            "every column of responsibilities must be the probabilities of a trial's " *
            "states: not negative, with a sum of 1",
        ),
    )
    γ = Matrix{T}(given ./ totals')
    for n in 1:N
        k = _state_of(d.state, n)
        k == 0 || (γ[:, n] .= T.((1:K) .== k))
    end
    return γ
end

function _MixtureData(
    mix::MixtureLDS{T}, y; ux0=nothing, ux=nothing, uy=nothing, uz=nothing, state=nothing
) where {T<:Real}
    lds = mix.LDSs[1]
    trials = _trial_matrices(y, "y", "a matrix per trial (observations × bins)")
    isempty(trials) && throw(ArgumentError("y must contain at least one trial"))
    for (n, yn) in enumerate(trials)
        size(yn, 1) == lds.obs_dim ||
            throw(DimensionMismatchError("y[$n] rows", lds.obs_dim, size(yn, 1)))
        size(yn, 2) >= 1 || throw(ArgumentError("trial $n has no bins"))
    end
    tsteps, N = Int[size(yn, 2) for yn in trials], length(trials)
    #= Not the checks of `Data(lds, y)`, which refuses trials of one bin: they have no
    transition, but the filters here do not need one, and such a trial still informs the
    emission, the initial state and the states' probabilities. =#
    data = Data(
        trials,
        _normalize_multitrial_ux(_trial_inputs(ux, "ux", T), lds.ux_dim, tsteps, T, "ux"),
        _normalize_multitrial_uy(
            _trial_inputs(uy, "uy", T), lds.uy_dim, tsteps, T, lds.obs_model
        ),
        tsteps,
        _normalize_ux0(ux0, lds.state_model, N),
    )
    inputs = _mixture_inputs(uz, size(mix.weights.W, 2), tsteps, T)
    known = _checked_states(state, length(mix.LDSs), N)
    return _MixtureData{T,typeof(data)}(data, inputs, known)
end

# The log prior of every trial's state, `K × N`. For a trial whose state is known, zero at
# that state: such a trial is scored given its state.
function _mixture_log_prior(w::MixtureWeights{T}, d::_MixtureData{T}) where {T<:Real}
    K, N = length(w.h0) + 1, size(d.uz, 2)
    logp = Matrix{T}(undef, K, N)
    odds = w.h0 .+ w.W * d.uz
    for n in 1:N
        k = _state_of(d.state, n)
        if k == 0
            logp[1, n] = zero(T)
            logp[2:K, n] .= view(odds, :, n)
            logp[:, n] .-= _log1p_sum_exp(view(odds, :, n))
        else
            logp[:, n] .= T(-Inf)
            logp[k, n] = zero(T)
        end
    end
    return logp
end

# ----------------------------------------------------------------------------
# E-step
# ----------------------------------------------------------------------------

# What the filter needs of an emission: with `e = whiten⁻¹ (y − d − D v)`, the emission's
# log density at `x` is `base − |e|²/2 + (loading' e)'x − x'J x / 2`.
struct _EmissionTerms{T<:Real}
    whiten::LowerTriangular{T,Matrix{T}}
    loading::Matrix{T}
    base::T
    J::Matrix{T}
    d::Vector{T}
    D::Matrix{T}
end

function _EmissionTerms(om::_GaussianNoiseEmission{T}) where {T<:Real}
    L = LowerTriangular(Matrix{T}(cholesky(Symmetric(Matrix(om.R))).L))
    loading = L \ Matrix{T}(om.C)
    logdet_R = 2 * sum(log, diag(L))
    base = -(size(om.C, 1) * log(2 * T(π)) + logdet_R) / 2
    J = _expected_precision(om, loading' * loading)
    return _EmissionTerms{T}(L, loading, base, J, Vector{T}(om.d), Matrix{T}(om.D))
end

#= What the uncertainty of the parameters costs a trial of a state, beyond the tilt of its
transitions: `bin` at every bin (`q(R)`), and at every transition `transition` (`q(Q)`) and
`u'inputs u / 2` (`q(B)`). These are the constants of `_slds_parameter_offsets!`, summed
over a trial by `_uncertainty_costs`. =#
struct _UncertaintyCosts{T<:Real}
    bin::T
    transition::T
    inputs::Matrix{T}
end

function _UncertaintyCosts(
    lds::LinearDynamicalSystem{T}, charge::Union{Nothing,_TransitionCharge{T}}
) where {T<:Real}
    noise, inputs = if charge === nothing
        _transition_uncertainty(lds)
    else
        charge.noise, charge.inputs
    end
    return _UncertaintyCosts{T}(only(_emission_offsets!(zeros(T, 1), lds)), noise, inputs)
end

# A state's `tilt` for `changepoint_covariances`: what an uncertain `A` adds.
function _state_tilt(mix::MixtureLDS, k::Int)
    tilt = if mix.charge !== nothing
        mix.charge.tilt
    else
        ka = _a_kernel(mix.LDSs[k].state_model)
        ka === nothing || isempty(ka.excess) ? nothing : ka.excess
    end
    return tilt === nothing || iszero(tilt) ? nothing : [tilt]
end

# The part of an E-step that does not depend on the data, for trials of up to `tmax` bins.
struct _MixturePass{T<:Real}
    covs::Vector{ChangepointCovariances{T}}
    emissions::Vector{_EmissionTerms{T}}       # of every state, or one that all share
    costs::Vector{_UncertaintyCosts{T}}
end

function _MixturePass(mix::MixtureLDS{T}, tmax::Int) where {T<:Real}
    ldss = mix.LDSs
    K = length(ldss)
    held = _mixture_ties(mix).observation ? ldss[1:1] : ldss
    emissions = [_EmissionTerms(lds.obs_model) for lds in held]
    covs = Vector{ChangepointCovariances{T}}(undef, K)
    tforeach(1:K; scheduler=:greedy) do k
        sm = ldss[k].state_model
        J = emissions[min(k, end)].J
        covs[k] = changepoint_covariances(
            [sm.A], [sm.Q], J, sm.P0, tmax; tilt=_state_tilt(mix, k)
        )
        return nothing
    end
    costs = [_UncertaintyCosts(lds, mix.charge) for lds in ldss]
    return _MixturePass{T}(covs, emissions, costs)
end

#= A chunk of `N` trials of `T` bins, with the bins in columns, the trials of the first bin
first: column `(t − 1)N + n` is bin `t` of the chunk's trial `n`. The inputs `u` of the
transition into bin `t` are in the columns of bin `t − 1`. =#
struct _MixtureChunk{T<:Real}
    N::Int
    T::Int
    y::Matrix{T}
    v::Matrix{T}
    u::Matrix{T}
    u0::Matrix{T}
end

function _MixtureChunk(d::_MixtureData{T}, trials::AbstractVector{Int}) where {T<:Real}
    data = d.data
    N, len = length(trials), data.tsteps[trials[1]]
    function stack(series, bins)
        out = Matrix{T}(undef, size(series[trials[1]], 1), N * bins)
        for (i, n) in enumerate(trials)
            out[:, i:N:end] .= view(series[n], :, 1:bins)
        end
        return out
    end
    return _MixtureChunk{T}(
        N,
        len,
        stack(data.y, len),
        stack(data.uy, len),
        stack(data.ux, len - 1),
        data.ux0[:, trials],
    )
end

# The emission's terms at every bin of a chunk: `hobs` (`D × N × T`) and `cobs` (`N × T`) of
# `_filter_first_regime`.
function _emission_messages(em::_EmissionTerms{T}, chunk::_MixtureChunk{T}) where {T<:Real}
    e = chunk.y .- em.d
    isempty(em.D) || mul!(e, em.D, chunk.v, -one(T), one(T))
    ldiv!(em.whiten, e)
    hobs = reshape(em.loading' * e, :, chunk.N, chunk.T)
    cobs = reshape(em.base .- vec(sum(abs2, e; dims=1)) ./ 2, chunk.N, chunk.T)
    return hobs, cobs
end

# State `k`'s filter over a chunk, and each trial's log-likelihood under that state.
function _filter_state(
    mix::MixtureLDS{T}, pass::_MixturePass{T}, chunk::_MixtureChunk{T}, k::Int, messages
) where {T<:Real}
    sm, D = mix.LDSs[k].state_model, mix.LDSs[k].latent_dim
    (; N, u) = chunk
    offset = repeat(Vector{T}(sm.b), 1, N * chunk.T)
    isempty(u) || mul!(view(offset, :, (N + 1):(N * chunk.T)), sm.B, u, one(T), one(T))
    x1 = isempty(sm.B0) ? repeat(Vector{T}(sm.x0), 1, N) : sm.B0 * chunk.u0
    filtered = _filter_first_regime(
        pass.covs[k], reshape(offset, D, N, chunk.T), messages..., x1
    )
    return filtered, filtered.ll[:, end] .+ _uncertainty_costs(pass.costs[k], chunk)
end

function _uncertainty_costs(costs::_UncertaintyCosts{T}, chunk::_MixtureChunk{T}) where {T}
    (; N, u) = chunk
    total = fill(chunk.T * costs.bin - (chunk.T - 1) * costs.transition / 2, N)
    (isempty(costs.inputs) || isempty(u)) && return total
    per_bin = reshape(_column_dots(u, costs.inputs * u), N, :)
    return total .- vec(sum(per_bin; dims=2)) ./ 2
end

#= The statistics of an E-step, one entry per state, each trial weighted by the posterior
probability of the state: counts (`_n`), and moments of the regressors (`_xx`), of the
regressors with the outcomes (`_xy`) and of the outcomes (`_yy`).

  - `dyn_`: the transitions, with regressors `[x_{t-1}; 1; u_{t-1}]`.
  - `obs_`: the emission, with regressors `[x_t; 1; v_t]`.
  - `init_`: the first bin, with regressors `u0`. =#
struct _MixtureStats{T<:Real} <: _RegimeStats{T}
    dyn_n::Vector{T}
    dyn_xx::Vector{Matrix{T}}
    dyn_xy::Vector{Matrix{T}}
    dyn_yy::Vector{Matrix{T}}
    obs_n::Vector{T}
    obs_xx::Vector{Matrix{T}}
    obs_xy::Vector{Matrix{T}}
    obs_yy::Vector{Matrix{T}}
    init_n::Vector{T}
    init_x::Vector{Vector{T}}
    init_xx::Vector{Matrix{T}}
    init_u0x::Vector{Matrix{T}}
    init_u0u0::Vector{Matrix{T}}
end

function _MixtureStats(mix::MixtureLDS{T}) where {T<:Real}
    lds = mix.LDSs[1]
    K, D, p = length(mix.LDSs), lds.latent_dim, lds.obs_dim
    q, o, m0 = D + 1 + lds.ux_dim, D + 1 + lds.uy_dim, _state_ux0_dim(lds.state_model)
    each(dims...) = [zeros(T, dims...) for _ in 1:K]
    return _MixtureStats{T}(
        zeros(T, K),
        each(q, q),
        each(q, D),
        each(D, D),
        zeros(T, K),
        each(o, o),
        each(o, p),
        each(p, p),
        zeros(T, K),
        each(D),
        each(D, D),
        each(m0, D),
        each(m0, m0),
    )
end

#= Add to state `k`'s statistics what the posterior means of a chunk's trials contribute,
each trial weighted by its entry of `weights`. The covariances' part is added once for all
trials (`_add_covariances!`). The weight enters as its root on both factors, so that the
Gram matrices are symmetric products; a trial of weight zero is left out. =#
function _add_means!(
    st::_MixtureStats{T},
    k::Int,
    chunk::_MixtureChunk{T},
    x::AbstractArray{T,3},
    trials::AbstractVector{Int},
    weights::AbstractVector{T},
) where {T<:Real}
    D, N, len = size(x)
    # the chunk's columns that belong to `trials`, for the first `bins` bins
    function columns(series, bins)
        N == chunk.N && return view(series, :, 1:(N * bins))
        return series[:, vec(trials .+ (0:(bins - 1))' .* chunk.N)]
    end
    root = sqrt.(weights)
    every = repeat(root, len)
    Z = reshape(x, D, N * len) .* every'
    X, one_ = 1:D, D + 1
    first_, last_ = 1:N, (N * (len - 1) + 1):(N * len)
    gram!(S, Z) = mul!(S, Z, Z', one(T), one(T))
    cross!(S, Y, Z) = mul!(S, Y, Z', one(T), one(T))
    total = sum(weights)

    st.init_n[k] += total
    st.init_x[k] .+= view(Z, :, first_) * root
    gram!(st.init_xx[k], view(Z, :, first_))
    if !isempty(chunk.u0)
        u0 = chunk.u0[:, trials] .* root'
        cross!(st.init_u0x[k], u0, view(Z, :, first_))
        gram!(st.init_u0u0[k], u0)
    end

    V = columns(chunk.v, len) .* every'
    Y = columns(chunk.y, len) .* every'
    xx, xy = st.obs_xx[k], st.obs_xy[k]
    v = (D + 2):size(xx, 1)
    st.obs_n[k] += len * total
    gram!(view(xx, X, X), Z)
    xx[X, one_] .+= Z * every
    xx[one_, one_] += len * total
    cross!(view(xy, X, :), Z, Y)
    xy[one_, :] .+= Y * every
    gram!(st.obs_yy[k], Y)
    if !isempty(v)
        cross!(view(xx, X, v), Z, V)
        xx[one_, v] .+= V * every
        gram!(view(xx, v, v), V)
        cross!(view(xy, v, :), V, Y)
    end

    len == 1 && return st
    past, next = view(Z, :, 1:(N * (len - 1))), view(Z, :, (N + 1):(N * len))
    steps = view(every, 1:(N * (len - 1)))
    xx, xy, yy = st.dyn_xx[k], st.dyn_xy[k], st.dyn_yy[k]
    st.dyn_n[k] += (len - 1) * total
    # the previous and the current states' Gram matrices have all but one bin in common
    inner = zeros(T, D, D)
    gram!(inner, view(Z, :, (N + 1):(N * (len - 1))))
    view(xx, X, X) .+= inner
    gram!(view(xx, X, X), view(Z, :, first_))
    yy .+= inner
    gram!(yy, view(Z, :, last_))
    cross!(view(xy, X, :), past, next)
    xx[X, one_] .+= past * steps
    xx[one_, one_] += (len - 1) * total
    xy[one_, :] .+= next * steps
    isempty(chunk.u) && return st
    u = (D + 2):size(xx, 1)
    U = columns(chunk.u, len - 1) .* steps'
    cross!(view(xx, X, u), past, U)
    xx[one_, u] .+= U * steps
    gram!(view(xx, u, u), U)
    cross!(view(xy, u, :), U, next)
    return st
end

# Add what the posterior covariances of state `k`'s trials contribute, `w[l]` the summed
# weight of the trials of `l` bins, and fill the Gram matrices' lower triangles.
function _add_covariances!(
    st::_MixtureStats{T}, k::Int, cov::ChangepointCovariances{T}, w::AbstractVector{T}
) where {T<:Real}
    X = axes(st.dyn_yy[k], 1)
    (; S_xx, S_11, S_pp, S_cp, S_cc) = _covariance_moments(cov, w)
    st.dyn_xx[k][X, X] .+= S_pp
    st.dyn_xy[k][X, :] .+= S_cp'
    st.dyn_yy[k] .+= S_cc
    st.obs_xx[k][X, X] .+= S_xx
    st.init_xx[k] .+= S_11
    LinearAlgebra.copytri!(st.dyn_xx[k], 'U')
    LinearAlgebra.copytri!(st.obs_xx[k], 'U')
    return st
end

#= The E-step over every trial: the posterior `γ` (`K × N`) of the trials' states, their
log-likelihoods under each state and summed over the states, and the statistics (`nothing`
with `stats = false`), weighted by `γ` or by the responsibilities `given` in its place.
`visit(trials, x)`, if given, is called for every chunk with the posterior means `x[k]`
(`D × N × T`) of its trials' latents under every state.

The chunks depend only on the trials' lengths, and their statistics are added in the order
of the chunks, so the result does not depend on the number of threads (`nbuf` chunks at a
time). =#
function _mixture_estep(
    mix::MixtureLDS{T},
    d::_MixtureData{T};
    given::Union{Nothing,AbstractMatrix{T}}=nothing,
    stats::Bool=true,
    visit=nothing,
    chunk::Int=_CHANGEPOINT_CHUNK,
    nbuf::Int=Threads.nthreads(),
) where {T<:Real}
    K, tsteps = length(mix.LDSs), d.data.tsteps
    N = length(tsteps)
    pass = _MixturePass(mix, maximum(tsteps))
    log_prior = _mixture_log_prior(mix.weights, d)
    γ, state_loglik, loglik = zeros(T, K, N), zeros(T, K, N), zeros(T, N)
    weights = given === nothing ? γ : given
    chunks = _changepoint_chunks(tsteps; size=chunk)
    nbuf = clamp(nbuf, 1, length(chunks))
    partials = Vector{Union{Nothing,_MixtureStats{T}}}(nothing, nbuf)
    total = stats ? _MixtureStats(mix) : nothing
    function accumulate!(slot, trials)
        part = _MixtureChunk(d, trials)
        shared = length(pass.emissions) == 1
        messages = shared ? _emission_messages(pass.emissions[1], part) : nothing
        filters = map(1:K) do k
            own = shared ? messages : _emission_messages(pass.emissions[k], part)
            filtered, ll = _filter_state(mix, pass, part, k, own)
            state_loglik[k, trials] = ll
            filtered
        end
        posterior = zeros(T, K, length(trials))
        loglik[trials] = _state_posterior!(
            posterior, view(log_prior, :, trials), view(state_loglik, :, trials)
        )
        γ[:, trials] = posterior
        if visit !== nothing
            xs = map(1:K) do k
                _smooth_means!(filters[k].m_filt, filters[k].back, pass.covs[k])
            end
            visit(trials, xs)
        end
        stats || return nothing
        st = _MixtureStats(mix)
        for k in 1:K
            w = weights[k, trials]
            used = findall(>(0), w)
            isempty(used) && continue
            (; m_filt, back) = filters[k]
            if length(used) < length(trials)
                m_filt, back, w = m_filt[:, used, :], back[:, used, :], w[used]
            end
            x = _smooth_means!(m_filt, back, pass.covs[k])
            _add_means!(st, k, part, x, used, w)
        end
        partials[slot] = st
        return nothing
    end
    function reduce!(slot)
        st = partials[slot]
        st === nothing || _add_stats!(total, st)
        partials[slot] = nothing
        return nothing
    end
    _foreach_chunk_wave(accumulate!, reduce!, chunks, nbuf)
    if stats
        tforeach(1:K; scheduler=:greedy) do k
            by_length = zeros(T, maximum(tsteps))
            for n in 1:N
                by_length[tsteps[n]] += weights[k, n]
            end
            _add_covariances!(total, k, pass.covs[k], by_length)
            return nothing
        end
    end
    return (; γ, state_loglik, loglik, log_prior, stats=total, pass)
end

_mixture_trial_logliks(mix, d) = _mixture_estep(mix, d; stats=false).loglik

# ----------------------------------------------------------------------------
# M-step
# ----------------------------------------------------------------------------

# The M-step's scratch: every state's statistics, those of all states together, and the
# updates' own. None depends on the trials' lengths.
struct _MixtureWorkspace{T<:Real,SF,B}
    sufs::Vector{SF}
    pooled::SF
    bufs::B
    sws::SmoothWorkspace{T}
end

function _MixtureWorkspace(mix::MixtureLDS{T}, tsteps::Vector{Int}) where {T<:Real}
    lds = mix.LDSs[1]
    new_suf() = _initialize_td_sufficient_statistics(T, lds, tsteps)
    return _MixtureWorkspace(
        [new_suf() for _ in mix.LDSs],
        new_suf(),
        GroupedSufBuffers(T, lds, tsteps),
        SmoothWorkspace(
            T, lds.latent_dim, lds.obs_dim, 2; ux_dim=lds.ux_dim, uy_dim=lds.uy_dim
        ),
    )
end

#= Which states keep the parameters they have in an M-step, because the trials that they
hold do not determine new ones: `dynamics` with fewer transitions than latents plus one,
`emission` with fewer bins than regressors plus the dimensions of its noise, and `initial`
with no more trials than regressors, or with trials whose initial-state inputs leave one of
them undetermined. This is about parameters of the state's own; tied ones are estimated
from every state's trials. =#
function _mixture_starved(mix::MixtureLDS, st::_MixtureStats)
    lds = mix.LDSs[1]
    D, m0 = lds.latent_dim, _state_ux0_dim(lds.state_model)
    function undetermined(k)
        st.init_n[k] < max(1, m0) + 1 && return true
        (m0 == 0 || mix.LDSs[k].state_model.x0_prior !== nothing) && return false
        return !issuccess(cholesky(Symmetric(st.init_u0u0[k]); check=false))
    end
    return (;
        initial=undetermined.(eachindex(st.init_n)),
        dynamics=_changepoint_starved(mix.LDSs, st),
        emission=[
            st.obs_n[k] < D + 1 + lds.uy_dim + _noise_dims(mix.LDSs[k]) for
            k in eachindex(st.obs_n)
        ],
    )
end

#= How many more bins than regressors a state's own `R` needs, not to be singular: with
fewer, the emission fits every bin exactly in some direction of the measurements. The
latents' uncertainty does not prevent that, as it does for `Q`, because there are fewer
latents than measurements. =#
function _noise_dims(lds::LinearDynamicalSystem)
    om = lds.obs_model
    (lds.fit_bool[_G_R] && om.R_prior === nothing) || return 0
    om.R_diagonal && return 1
    return om.R_blocks === nothing ? lds.obs_dim : maximum(length, om.R_blocks)
end

# Write some bins' statistics for the emission, `whose` they are, into `suf`.
function _emission_sufficient!(
    suf::SufficientStatistics, n, xx, xy, yy; whose::String, warn_on_ridge::Bool=true
)
    suf.obs_n = n
    copyto!(suf.obs_xy, xy)
    suf.obs_xx[] = pd_gram(copy(xx); name="$whose emission Gram [x d uy]", warn_on_ridge)
    suf.obs_yy[] = pd_gram(copy(yy); name="$whose emission scatter", warn_on_ridge)
    return suf
end

#= Write the statistics that the M-step reads: every state's own, and in `pooled` those of
all states for the parts of the model that are tied as a whole. No warning about the rank
of a state's statistics where it keeps its parameters. =#
function _mixture_sufficients!(
    work::_MixtureWorkspace, mix::MixtureLDS, st::_MixtureStats, starved
)
    ties = _mixture_ties(mix)
    (; sufs, pooled) = work
    all_states = "all states'"
    for (k, suf) in enumerate(sufs)
        whose = "state $k's"
        suf.init_n = st.init_n[k]
        suf.init_xy[1, :] .= st.init_x[k]
        copyto!(suf.init_u0y, st.init_u0x[k])
        copyto!(suf.init_u0u0, st.init_u0u0[k])
        suf.init_yy[] = copy(st.init_xx[k])
        ties.dynamics ||
            _dynamics_sufficient!(suf, st, k; whose, warn_on_ridge=!starved.dynamics[k])
        ties.observation || _emission_sufficient!(
            suf,
            st.obs_n[k],
            st.obs_xx[k],
            st.obs_xy[k],
            st.obs_yy[k];
            whose,
            warn_on_ridge=!starved.emission[k],
        )
    end
    ties.dynamics && _transitions_sufficient!(
        pooled,
        sum(st.dyn_n),
        sum(st.dyn_xx),
        sum(st.dyn_xy),
        sum(st.dyn_yy);
        whose=all_states,
    )
    ties.observation && _emission_sufficient!(
        pooled,
        sum(st.obs_n),
        sum(st.obs_xx),
        sum(st.obs_xy),
        sum(st.obs_yy);
        whose=all_states,
    )
    return work
end

"""
    _mixture_mstep!(mix, st, d, γ, work; shrink=nothing) -> mix

The M-step of a [`MixtureLDS`](@ref) from the statistics `st` of an E-step, which `shrink`
changes, and the posterior `γ` of the trials' states: the initial state, the dynamics, the
emission, the states' probabilities, and for a kernel-prior emission a step of the latents'
gauge. Tied parameters are fitted to the statistics of every state and copied, so that the
states' values stay equal to the last bit.
"""
function _mixture_mstep!(
    mix::MixtureLDS{T},
    st::_MixtureStats{T},
    d::_MixtureData{T},
    γ::AbstractMatrix{T},
    work::_MixtureWorkspace{T};
    shrink=nothing,
) where {T<:Real}
    ldss = mix.LDSs
    total = shrink === nothing ? nothing : _all_transitions(st)
    posteriors = _charge_posteriors(ldss, total, work.pooled)
    _settle_dynamics!(st, ldss, shrink, work.sufs, work.sws)
    starved = _mixture_starved(mix, st)
    _mixture_sufficients!(work, mix, st, starved)
    _mixture_initial_mstep!(mix, st, work, starved.initial)
    _mixture_dynamics_mstep!(mix, st, work, starved.dynamics; share=_share_of(total))
    _mixture_emission_mstep!(mix, st, work, starved.emission)
    mix.charge = _transition_charge(ldss, posteriors)
    _mixture_weights_mstep!(mix.weights, d, γ)
    _mixture_gauge_step!(mix, work, starved.emission)
    return mix
end

# Copy the first state's parameters `names` into the other states.
function _copy_tied!(ldss::AbstractVector, model::Symbol, names)
    source = getfield(ldss[1], model)
    for lds in ldss[2:end], name in names
        copyto!(getproperty(getfield(lds, model), name), getproperty(source, name))
    end
    return ldss
end

function _mixture_initial_mstep!(mix::MixtureLDS, st, work::_MixtureWorkspace, held)
    ties, ldss = _mixture_ties(mix), mix.LDSs
    (; sufs, bufs, sws) = work
    K = length(ldss)
    x0_slots, P0_slots = _tie_slots(ties.x0, K), _tie_slots(ties.P0, K)
    if ties.x0
        _grouped_update_x0!(ldss, sufs, x0_slots, P0_slots, bufs)
        _copy_tied!(ldss, :state_model, (:x0, :B0))
    else
        for k in 1:K
            held[k] || update_initial_state_mean!(ldss[k], sufs[k])
        end
    end
    if ties.P0
        _grouped_update_P0!(ldss, sufs, P0_slots, x0_slots, sws)
        _copy_tied!(ldss, :state_model, (:P0,))
    else
        for k in 1:K
            held[k] || update_initial_state_covariance!(ldss[k], sufs[k], sws)
        end
    end
    return mix
end

function _mixture_dynamics_mstep!(
    mix::MixtureLDS, st, work::_MixtureWorkspace, held; share=nothing
)
    ties, ldss = _mixture_ties(mix), mix.LDSs
    (; sufs, pooled, sws) = work
    # no parameter, tied or not, is determined by fewer transitions than this
    sum(st.dyn_n) < ldss[1].latent_dim + 1 && return mix
    if ties.dynamics
        _regime_dynamics_mstep!(ldss[1:1], [pooled], sws)
        _copy_tied!(ldss, :state_model, (:A, :b, :B, :Q))
    elseif isempty(ties.dyn) && !ties.Q
        _regime_dynamics_mstep!(ldss, sufs, sws; held, share)
    else
        _tied_regression_mstep!(_DynBlock(), ldss, work, ties.dyn, ties.Q, held)
    end
    return mix
end

function _mixture_emission_mstep!(mix::MixtureLDS, st, work::_MixtureWorkspace, held)
    ties, ldss = _mixture_ties(mix), mix.LDSs
    (; sufs, pooled, sws) = work
    sum(st.obs_n) < size(sufs[1].obs_xy, 1) && return mix
    if ties.observation
        update_C_d!(ldss[1], pooled, sws)
        update_R!(ldss[1], pooled, sws)
        _copy_tied!(ldss, :obs_model, (:C, :d, :D, :R))
    elseif isempty(ties.obs) && !ties.R
        for k in eachindex(ldss)
            held[k] && continue
            update_C_d!(ldss[k], sufs[k], sws)
            update_R!(ldss[k], sufs[k], sws)
        end
    else
        _tied_regression_mstep!(_ObsBlock(), ldss, work, ties.obs, ties.R, held)
    end
    return mix
end

_update_regression!(::_DynBlock, lds, suf, sws) = update_A_b!(lds, suf, sws)
_update_regression!(::_ObsBlock, lds, suf, sws) = update_C_d!(lds, suf, sws)
_update_noise!(::_DynBlock, lds, suf, sws) = update_Q!(lds, suf, sws)
_update_noise!(::_ObsBlock, lds, suf, sws) = update_R!(lds, suf, sws)
function _update_tied_noise!(::_DynBlock, ldss, sufs, slots, regression, sws; prior_cols)
    _grouped_update_Q!(ldss, sufs, slots, regression, sws; prior_cols)
    return _copy_tied!(ldss, :state_model, (:Q,))
end
function _update_tied_noise!(::_ObsBlock, ldss, sufs, slots, regression, sws; prior_cols)
    _grouped_update_R!(ldss, sufs, slots, regression, sws; prior_cols)
    return _copy_tied!(ldss, :obs_model, (:R,))
end

#= `[A b B]` and `Q`, or `[C d D]` and `R`, when the states share some of the regression's
columns `cols`, the covariance (`tied_noise`), or both, but not everything: the SLDS's
updates, which count a prior on the regression as `_tied_prior_cols` says. =#
function _tied_regression_mstep!(
    block, ldss::AbstractVector, work::_MixtureWorkspace, cols, tied_noise::Bool, held
)
    (; sufs, bufs, sws) = work
    K = length(ldss)
    noise = _tie_slots(tied_noise, K)
    regression = if isempty(cols)
        for k in 1:K
            held[k] || _update_regression!(block, ldss[k], sufs[k], sws)
        end
        _tie_slots(false, K)
    else
        _slds_update_regression!(block, ldss, sufs, cols, noise, sws, bufs, K; held)
    end
    if tied_noise
        prior_cols = _tied_prior_cols(cols, _block_width(block, ldss[1]), true, K, K)
        _update_tied_noise!(block, ldss, sufs, noise, regression, sws; prior_cols)
    else
        for k in 1:K
            held[k] || _update_noise!(block, ldss[k], sufs[k], sws)
        end
    end
    return ldss
end

#= The states' probabilities, from the posterior of the trials whose state is not known.
The others say nothing about them, and without any other trial the weights stay as they
are. =#
function _mixture_weights_mstep!(
    w::MixtureWeights{T}, d::_MixtureData{T}, γ::AbstractMatrix{T}
) where {T<:Real}
    open_ = [n for n in axes(γ, 2) if _state_of(d.state, n) == 0]
    (w.fit && !isempty(open_)) || return w
    _changepoint_hazard_mstep!(
        _as_hazard(w),
        [d.uz[:, n:n] for n in open_],
        nothing,
        nothing,
        [Matrix(γ[2:end, n]') for n in open_],
        γ[1, open_];
        until=ones(Int, length(open_)),
    )
    return w
end

# Only a kernel-prior emission has a gauge step.
_mixture_gauge_step!(::MixtureLDS, work, held) = nothing

# ----------------------------------------------------------------------------
# Constrained and kernel-prior emissions, and kernel priors on the dynamics
# ----------------------------------------------------------------------------

# The states whose dynamics have priors of their own: the first stands for tied ones.
function _own_dynamics(mix::MixtureLDS)
    return _mixture_ties(mix).dynamics ? mix.LDSs[1:1] : mix.LDSs
end

function _mixture_emission_mstep!(
    mix::_StructuredMixtureLDS, st, work::_MixtureWorkspace, held
)
    ldss = mix.LDSs
    (; sufs, pooled, sws) = work
    if _mixture_ties(mix).observation
        sms = [lds.state_model for lds in _own_dynamics(mix)]
        sum(st.obs_n) < size(pooled.obs_xy, 1) ||
            _structured_emission_mstep!(ldss[1], pooled, sms, sws)
        _shared_emission_prior_counts!(ldss)
        return mix
    end
    for (k, lds) in enumerate(ldss)
        held[k] || _structured_emission_mstep!(lds, sufs[k], [lds.state_model], sws)
        _shared_emission_prior_counts!([lds])
    end
    return mix
end

# Which columns of its regression's prior each state prices, `nothing` for all of them, and
# which states hold one version of a parameter, for the gauge and the log prior.
function _mixture_slots(mix::MixtureLDS)
    lds1, K, ties = mix.LDSs[1], length(mix.LDSs), _mixture_ties(mix)
    cells = [[1] for _ in 1:last(last(_obs_slot_ordinals(lds1.obs_model)))]
    slots = _slds_unit_slots(lds1, cells, K, mix.tied; tied_initial=(ties.x0, ties.P0))
    width = lds1.latent_dim + 1 + lds1.ux_dim
    ab_cols = _tied_prior_cols(ties.dyn, width, ties.Q, K, K)
    return slots, ab_cols
end

# Rewrite a mixture whose states share their emission for the latents `T x`, in all states
# at once. The likelihood and the objective's terms do not change.
function _apply_mixture_gauge!(mix::_StructuredMixtureLDS, T::AbstractMatrix)
    slots, ab_cols = _mixture_slots(mix)
    _apply_shared_emission_gauge!(mix.LDSs, T; slots, ab_cols)
    mix.charge = _gauge_charge(mix.charge, T)
    return mix
end

# Whether every state can change its latents' coordinates without the others: each has an
# emission of its own, and nothing in the latents' coordinates is tied.
function _gauges_are_own(ties)
    initial, dynamics = ties.x0 || ties.P0, !isempty(ties.dyn) || ties.Q
    return !(ties.observation || initial || dynamics)
end

function _mixture_gauge_step!(mix::_StructuredMixtureLDS, work::_MixtureWorkspace, held)
    ties = _mixture_ties(mix)
    if ties.observation
        map = _shared_emission_gauge(mix.LDSs, work.pooled)
        map === nothing || _apply_mixture_gauge!(mix, map)
    elseif _gauges_are_own(ties)
        for (k, lds) in enumerate(mix.LDSs)
            held[k] || _kernel_gauge_step!(lds, work.sufs[k])
        end
    end
    return nothing
end

#= A state that keeps its parameters, because its trials do not determine them
(`_mixture_starved`), still needs posteriors for those with kernel priors. Their means are
the parameters it has. Their covariances are those that all trials together would give:
from its own few trials the posterior would be the prior, whose mean is not the state's
parameter, and whose spread would charge every trial so much that none could join.

Replace the statistics `fields` of the states `held` by those of all trials. =#
function _borrow_statistics!(
    st::_MixtureStats{T}, mix::MixtureLDS{T}, d::_MixtureData{T}, held, fields
) where {T<:Real}
    any(held) || return st
    everything = ones(T, length(mix.LDSs), length(d.data.tsteps))
    all_trials = _mixture_estep(mix, d; given=everything).stats
    for name in fields, k in findall(held)
        getfield(st, name)[k] = getfield(all_trials, name)[k]
    end
    return st
end
const _DYNAMICS_STATISTICS = (:dyn_n, :dyn_xx, :dyn_xy, :dyn_yy)
const _EMISSION_STATISTICS = (:obs_n, :obs_xx, :obs_xy, :obs_yy)

# The same posterior with another mean.
function _recentred(q::LoadingPosterior{T}, mean::AbstractMatrix) where {T<:Real}
    return LoadingPosterior{T}(Matrix{T}(mean), q.left, q.right, q.var)
end

# The first `q(H)` of a state that keeps its emission, from the statistics of all trials.
function _start_held_loading!(lds, suf; start_rounds::Int=30)
    om = lds.obs_model
    H = _loading_coefficients(om)
    own = map(copy, (om.C, om.d, om.D))
    _start_shared_loading!([lds], suf; start_rounds)
    om.posterior === nothing && return nothing         # a loading that is not fitted
    om.posterior = _recentred(om.posterior, H)
    foreach(copyto!, (om.C, om.d, om.D), own)
    return nothing
end

# Put the first posteriors of a state's `A` and `B` back on the parameters it had.
function _restore_dynamics!(sm::GaussianStateModel{T}, A, B) where {T<:Real}
    ka, kb = _a_kernel(sm), _b_kernel(sm)
    if ka !== nothing
        ka.posterior = _recentred(ka.posterior, A)
        copyto!(sm.A, A)
    end
    if kb !== nothing
        free = _input_free(kb, size(B)...)             # the others are zero in the model
        kb.mean = zeros(T, size(B))
        kb.mean[free] = B[free]
        copyto!(sm.B, kb.mean)
    end
    return nothing
end

#= Prepare a model whose kernel-prior emissions have no `q(H)` yet, as `_start_kernel_fit!`
does for an LDS: put the starting model in the unit-moment gauge, fit each prior's weights
to its starting loading, and compute the first `q(H)`. `given` are responsibilities that
replace the posterior of the trials' states. =#
_start_mixture_fit!(::MixtureLDS, d, work; start_rounds::Int=30, given=nothing) = nothing
function _start_mixture_fit!(
    mix::_StructuredMixtureLDS{T}, d, work; start_rounds::Int=30, given=nothing
) where {T<:Real}
    ldss, ties = mix.LDSs, _mixture_ties(mix)
    waiting(lds) = lds.obs_model.prior !== nothing && lds.obs_model.posterior === nothing
    any(waiting, ldss) || return nothing
    function estep()
        st = _mixture_estep(mix, d; given).stats
        starved = _mixture_starved(mix, st)
        _mixture_sufficients!(work, mix, st, starved)
        return st, starved.emission
    end
    st, held = estep()
    moved = false
    if ties.observation
        if ldss[1].obs_model.gauge !== :none && all(_gauge_is_free, ldss)
            map = _moment_gauge(ldss[1], work.pooled)
            moved = map !== nothing
            moved && _apply_mixture_gauge!(mix, map)
        end
    elseif _gauges_are_own(ties)
        for (k, lds) in enumerate(ldss)
            waiting(lds) && !held[k] || continue
            lds.obs_model.gauge !== :none && _gauge_is_free(lds) || continue
            map = _moment_gauge(lds, work.sufs[k])
            map === nothing && continue
            _apply_latent_gauge!(lds, map)
            moved = true
        end
    end
    moved && ((st, held) = estep())
    if ties.observation
        _start_shared_loading!(ldss, work.pooled; start_rounds)
        return nothing
    end
    borrowing = held .& waiting.(ldss)
    if any(borrowing)
        _borrow_statistics!(st, mix, d, borrowing, _EMISSION_STATISTICS)
        _mixture_sufficients!(work, mix, st, _mixture_starved(mix, st))
    end
    for (k, lds) in enumerate(ldss)
        waiting(lds) || continue
        if held[k]
            _start_held_loading!(lds, work.sufs[k]; start_rounds)
        else
            _start_shared_loading!([lds], work.sufs[k]; start_rounds)
        end
    end
    return nothing
end

#= Give the kernel priors on the dynamics and on `R` their first posteriors, from the
statistics of an E-step (`_start_shared_emission_priors!`). A state that keeps its
parameters keeps them here too (`_borrow_statistics!`). Returns whether the model has any
such prior; if so, the E-step must run again, because its scores were computed without
those posteriors. =#
_start_mixture_priors!(::MixtureLDS, d, st, work, shrink=nothing) = false
function _start_mixture_priors!(mix::_StructuredMixtureLDS, d, st, work, shrink=nothing)
    ldss, ties = mix.LDSs, _mixture_ties(mix)
    any(_uses_kernel_noise_or_fixed_loading, ldss) || return false
    (; sufs, pooled) = work
    total = shrink === nothing ? nothing : _all_transitions(st)
    _shrink_dynamics!(st, ldss, shrink)
    starved = _mixture_starved(mix, st)
    held = ties.dynamics ? Int[] : findall(starved.dynamics)
    kept = [map(copy, (ldss[k].state_model.A, ldss[k].state_model.B)) for k in held]
    ties.dynamics || _borrow_statistics!(st, mix, d, starved.dynamics, _DYNAMICS_STATISTICS)
    ties.observation ||
        _borrow_statistics!(st, mix, d, starved.emission, _EMISSION_STATISTICS)
    _mixture_sufficients!(work, mix, st, _mixture_starved(mix, st))
    if ties.observation
        dynamics = ties.dynamics ? [pooled] : sufs
        _start_shared_emission_priors!(
            _own_dynamics(mix), dynamics, pooled; share=_share_of(total)
        )
    else
        for (k, lds) in enumerate(ldss)
            if ties.dynamics && k > 1            # only `R` has a prior of its own
                rp = lds.obs_model.R_prior
                rp isa KernelIWPrior &&
                    _kernel_iw_start!(rp, lds.obs_model.R, sufs[k].obs_n)
                _shared_emission_prior_counts!([lds])
            else
                dynamics = ties.dynamics ? pooled : sufs[k]
                _start_shared_emission_priors!([lds], [dynamics], sufs[k])
            end
        end
    end
    ties.dynamics && _copy_tied!(ldss, :state_model, (:A, :B))
    for (k, (A, B)) in zip(held, kept)
        _restore_dynamics!(ldss[k].state_model, A, B)
    end
    posteriors = _charge_posteriors(ldss, total, pooled)
    mix.charge = _transition_charge(ldss, posteriors)
    return true
end

"""
    _mixture_logprior(mix) -> T

The log density of the parameters' priors, each up to a constant, with a tied parameter's
counted once, and that of the weights of the states' probabilities. A parameter with a
kernel prior has a posterior `q`, and contributes the bound's term `E[log p] + H[q]`.
"""
function _mixture_logprior(mix::MixtureLDS)
    return _mixture_states_logprior(mix) + _hazard_logprior(_as_hazard(mix.weights))
end

function _mixture_states_logprior(mix::MixtureLDS{T}) where {T<:Real}
    lds1, ties = mix.LDSs[1], _mixture_ties(mix)
    cells = [[1] for _ in 1:last(last(_obs_slot_ordinals(lds1.obs_model)))]
    return _slds_units_prior_logdensity(
        mix.LDSs, cells, length(mix.LDSs), mix.tied, T; tied_initial=(ties.x0, ties.P0)
    )
end

function _mixture_states_logprior(mix::_StructuredMixtureLDS{T}) where {T<:Real}
    ldss = mix.LDSs
    slots, ab_cols = _mixture_slots(mix)
    shared = _mixture_ties(mix).observation
    emissions = shared ? ldss[1:1] : ldss
    #= This has the offset of the first state's gauge. States that share their emission
    have one gauge, and one offset, even when each still holds a record of its own (states
    copied from a fitted model, before the first step of the gauge). States with emissions of
    their own have gauges and offsets of their own. =#
    total = _shared_emission_logprior(ldss; slots, ab_cols, emissions)
    shared && return total
    for lds in ldss[2:end]
        gauge = lds.state_model.gauge
        gauge === nothing || (total += gauge.logprior_offset)
    end
    return total
end

# ----------------------------------------------------------------------------
# Fit
# ----------------------------------------------------------------------------

function _param_snapshot(mix::MixtureLDS)
    # one deepcopy of everything, so that the objects that the states share stay shared
    models = [(lds.state_model, lds.obs_model) for lds in mix.LDSs]
    return deepcopy((models, mix.weights, mix.charge))
end

function _restore_params!(mix::MixtureLDS, snap::Tuple)
    models, weights, mix.charge = snap
    for (lds, (sm, om)) in zip(mix.LDSs, models)
        _copy_model!(lds.state_model, sm)
        _copy_model!(lds.obs_model, om)
    end
    _copy_model!(mix.weights, weights)
    return mix
end

_diagnostic_ldss(mix::MixtureLDS) = mix.LDSs

function _check_mixture_shrink(mix::MixtureLDS, shrink::NamedTuple)
    0 <= shrink.within <= shrink.inputs < Inf ||
        throw(ArgumentError("shrink needs 0 ≤ within ≤ inputs < Inf, got $shrink"))
    ties = _mixture_ties(mix)
    fitted = all(lds -> lds.fit_bool[_G_AB] && lds.fit_bool[_G_Q], mix.LDSs)
    ties.observation && isempty(ties.dyn) && !ties.Q && fitted || throw(
        ArgumentError(
            "shrink pulls the states' dynamics towards each other, so it needs latents " *
            "that mean the same in every state and dynamics that differ: tie :observation, " *
            "tie none of A, b, B and Q, and fit them all",
        ),
    )
    return nothing
end
_check_mixture_shrink(::MixtureLDS, ::Nothing) = nothing

# Whether every trial divides itself between two states in the same proportion, given the
# states' rows of the responsibilities. Only rounding may differ: EM enlarges anything else.
function _in_proportion(a::AbstractVector{T}, b::AbstractVector{T}) where {T<:Real}
    totals = sum(a), sum(b)
    any(iszero, totals) && return all(iszero, totals)
    return isapprox(a ./ totals[1], b ./ totals[2]; rtol=100 * eps(T))
end

# Whether two values are the same number for number: priors are objects, which `==`
# compares by identity, and hold other objects.
function _same_contents(a, b)
    isequal(a, b) && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        (eltype(a) <: Number || size(a) != size(b)) && return false
        return all(splat(_same_contents), zip(a, b))
    end
    names = fieldnames(typeof(a))
    return !isempty(names) &&
           all(name -> _same_contents(getfield(a, name), getfield(b, name)), names)
end

#= What decides how a state's parameters change in an M-step, beside its trials: which of
them are fitted, and the priors that enter their updates. A prior on a regression enters
that of its covariance too. =#
function _update_rules(lds::LinearDynamicalSystem)
    fitted = lds.fit_bool
    uses = (
        (lds.state_model, (:x0_prior,), (_G_X0, _G_P0)),
        (lds.state_model, (:P0_prior,), (_G_P0,)),
        (lds.state_model, (:AB_prior, :A_prior, :B_prior), (_G_AB, _G_Q)),
        (lds.state_model, (:Q_prior,), (_G_Q,)),
        (lds.obs_model, (:CD_prior, :prior), (_G_CD, _G_R)),
        (lds.obs_model, (:R_prior,), (_G_R,)),
    )
    priors = Any[]
    for (model, names, groups) in uses
        any(group -> fitted[group], groups) || continue
        append!(
            priors, (getproperty(model, name) for name in _present_fields(model, names))
        )
    end
    return (fitted, priors)
end

#= Two states that start alike stay alike: every trial then divides itself between them in
the same proportion, whatever its data, so they are fitted to the same statistics, up to
their weight. That holds when they agree in every parameter and in what the M-step does with
it, unless the given responsibilities, the known states or the trials' inputs tell them
apart. The inputs do when they change the odds of one state against the other from trial to
trial. After given responsibilities they do so only if the weights are not fitted: those are
first fitted to the responsibilities, where the inputs then have no effect. =#
function _check_states_differ(mix::MixtureLDS{T}, d::_MixtureData{T}, given) where {T<:Real}
    ldss, w = mix.LDSs, mix.weights
    K = length(ldss)
    _ties_everything(_mixture_ties(mix)) && return nothing
    function parameters(lds)
        sm, om = lds.state_model, lds.obs_model
        return (
            (getproperty(sm, n) for n in (:x0, :B0, :P0, :A, :b, :B, :Q))...,
            (getproperty(om, n) for n in _present_fields(om, _MIXTURE_OBS_FIELDS))...,
        )
    end
    known(k) = d.state === nothing ? 0 : count(==(k), d.state)
    open_ = [n for n in axes(d.uz, 2) if _state_of(d.state, n) == 0]
    log_odds = vcat(zeros(T, 1, length(open_)), w.W * d.uz[:, open_])
    rounding = 100 * eps(T) * maximum(abs, log_odds; init=zero(T))
    function odds_vary(i, j)
        odds = log_odds[i, :] .- log_odds[j, :]
        return any(value -> abs(value - odds[1]) > rounding, odds)
    end
    for j in 2:K, i in 1:(j - 1)
        apart = if given === nothing
            known(i) > 0 || known(j) > 0 || odds_vary(i, j)
        else
            !_in_proportion(given[i, :], given[j, :]) || (!w.fit && odds_vary(i, j))
        end
        apart && continue
        all(splat(==), zip(parameters(ldss[i]), parameters(ldss[j]))) || continue
        _same_contents(_update_rules(ldss[i]), _update_rules(ldss[j])) && throw(
            ArgumentError(
                "states $i and $j of the mixture start with the same parameters, and EM " *
                "cannot separate them. Start them apart: give responsibilities that divide " *
                "different trials differently between them (a state per trial from a " *
                "clustering of the data, say), the known state of some trials, or states " *
                "with different parameters or priors",
            ),
        )
    end
    return nothing
end

"""
    fit!(mix::MixtureLDS, y; ux0, ux, uy, uz, state, responsibilities, max_iter=100,
         tol=1e-6, rtol=0.0, progress=true, shrink=nothing, y_test=nothing, ...)

Fit a [`MixtureLDS`](@ref) by exact EM and return the trace of the objective, one entry
per iteration: the exact log-likelihood of the trials, summed over their states, plus the
log-prior of the parameters. The trace never falls (up to rounding) except where noted
below, and its last entry is the objective at the returned parameters.

`y`, `ux0`, `ux` and `uy` are as for a `LinearDynamicalSystem`, except that a trial may have
a single bin. In addition:

- `uz`: the inputs to the states' probabilities, a matrix with a column per trial. The
  shape of `ux`, with a column per bin, is accepted when every input is constant within
  every trial.
- `state`: per trial, the state it is known to belong to (`1` to `K`), or `0` when that is
  not known. Such a trial is scored given its state, and says nothing about the states'
  probabilities: when every trial's state is known, `h0` and `W` stay where they are.
- `responsibilities`: a `K × trials` matrix of probabilities, from which the fit starts.
  They take the place of the posterior of the trials' states in the first M-step (and in
  the start of the kernel priors' hyperparameters), except where `state` is known. The
  scores in the trace never use them. As that step is not one of EM, the trace's second
  entry can be below its first.

**EM finds the maximum nearest to its start**, and with many latents it hardly moves trials
from the states that they start in. Start from `responsibilities` that divide the trials,
fit from several such starts, and compare the scores of held-out trials. States that start
alike cannot separate, and are refused: those with the same parameters, `fit_bool` and
priors, between which every trial divides itself in the same proportion.

With a constrained or kernel-prior emission the fit is variational EM, as it is for an LDS
with that emission: the loading, and `A`, `B`, `Q` and `R` where they have kernel priors,
have posteriors, and the objective is the bound over those posteriors. The states and the
latents are exact given them. `start_rounds` is the maximum number of rounds in which an
emission's kernel weights are fitted to the starting loading. With the emission's
`gauge = :bound` the bound never falls while the priors' trees are held; `gauge = :moment`
can lower it. A kernel prior on the loading together with kernel priors on `A`, `B` or `Q`
is an exception, as it is for an LDS: the priors on the dynamics are seen through the
posterior mean of the loading, and the loading's update does not take them into account.
The bound can then fall, by little when every state has many trials, and by some nats when
one has few. It does so more often when no step of the gauge is taken: with `gauge = :none`,
or with emissions of the states' own beside a tied initial state or tied dynamics.

`shrink = (; within, inputs)`, `0 ≤ within ≤ inputs`, pulls the states' dynamics towards
each other in every M-step, exactly as it does the regimes' of a changepoint model
([`fit!`](@ref fit!(::ChangepointLDS, ::Any))). It needs a tied observation and dynamics that
are all free. The objective in the trace does not contain the pull, and can then fall. With
kernel priors on the dynamics, use it, with `(; within=0.0, inputs=0.0)` at least: every
state's transitions are then charged for the uncertainty of the dynamics' parameters as
those of one LDS are. Without it a state with few trials is charged more for its uncertain
parameters, loses trials for that, and dies out.

A state whose trials do not determine its own dynamics, emission or initial state keeps
those it has. (Of parameters with kernel priors it keeps the means, and their first
posteriors have the covariances that all trials together would give.) A state with a few
trials more is fitted to them, and without priors on its own `Q` and `R` those can shrink
towards zero, where the likelihood has no bound: the objective jumps, or the fit stops with
an error. Give such states a `Q_prior` and an `R_prior`, or tie `Q` and `R`. The fit warns
when a state ends with fewer than ten trials or 5 % of them.

`callback(mix, iter)` is called at every scored iterate, before its M-step; returning
`true` stops the fit there. It may read the model but must not change it.

`tol` (nats) and `rtol` stop the fit as they do for a `LinearDynamicalSystem`. With `y_test`
(and `ux0_test`, `ux_test`, `uy_test`, `uz_test`, `state_test`) the held-out trials are
scored every `test_every` iterations and a [`FitTrace`](@ref) is returned;
`early_stopping`, `patience`, `min_delta` and `restore_best` are as for a
`LinearDynamicalSystem`. The result does not depend on the number of threads.
"""
function fit!(
    mix::MixtureLDS{T},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    state=nothing,
    responsibilities=nothing,
    max_iter::Int=100,
    tol::Real=1e-6,
    rtol::Real=0.0,
    progress::Bool=true,
    start_rounds::Int=30,
    shrink::Union{Nothing,NamedTuple{(:within, :inputs)}}=nothing,
    callback=nothing,
    y_test=nothing,
    ux0_test=nothing,
    ux_test=nothing,
    uy_test=nothing,
    uz_test=nothing,
    state_test=nothing,
    test_every::Int=1,
    early_stopping::Bool=false,
    patience::Int=1,
    min_delta::Real=0.0,
    restore_best::Bool=true,
    test_kwargs::NamedTuple=NamedTuple(),
    test_diagnostics::Bool=true,
    test_callback=nothing,
) where {T<:Real}
    max_iter >= 1 || throw(ArgumentError("max_iter must be ≥ 1, got $max_iter"))
    validate_mixture_lds(mix)
    _check_mixture_shrink(mix, shrink)
    d = _MixtureData(mix, y; ux0, ux, uy, uz, state)
    given = _checked_responsibilities(responsibilities, length(mix.LDSs), d)
    _check_states_differ(mix, d, given)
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
        test_kwargs=merge((; uz=uz_test, state=state_test), test_kwargs),
        test_diagnostics=test_diagnostics,
        test_callback=test_callback,
    )
    work = _MixtureWorkspace(mix, d.data.tsteps)
    prog = if progress
        Progress(max_iter; desc="Fitting mixture LDS via EM...", barlen=50, showspeed=true)
    else
        nothing
    end
    trace = T[]
    shrink === nothing && (mix.charge = nothing)    # from an earlier fit with `shrink`
    _start_mixture_fit!(mix, d, work; start_rounds, given)
    warned = false
    γ = zeros(T, length(mix.LDSs), 0)
    for iter in 1:max_iter
        start = iter == 1 ? given : nothing
        post = _mixture_estep(mix, d; given=start)
        iter == 1 &&
            _start_mixture_priors!(mix, d, post.stats, work, shrink) &&
            (post = _mixture_estep(mix, d; given=start))
        γ = post.γ
        push!(trace, sum(post.loglik) + _mixture_logprior(mix))
        _holdout_due(monitor, iter) &&
            _holdout_record!(monitor, mix, iter; train_elbo=trace[iter])
        stop = callback !== nothing && callback(mix, iter) === true
        # The returned parameters are always the last scored ones.
        # The step from given responsibilities is not one of EM, and does not converge.
        converged =
            !(iter == 2 && given !== nothing) && _em_converged(trace, iter, tol, rtol)
        if stop || _holdout_stop(monitor) || iter == max_iter || converged
            break
        end
        warned = warned || _warn_loose_initial_state(mix, post.stats)
        _mixture_mstep!(mix, post.stats, d, start === nothing ? γ : start, work; shrink)
        prog === nothing || next!(prog)
    end
    prog === nothing || finish!(prog)
    _warn_small_states(mix, γ)
    return _fit_result(monitor, trace, mix)
end

# Warn about an initial covariance that nothing but a few trials' first bins determines.
# Returns whether it did.
function _warn_loose_initial_state(mix::MixtureLDS, st::_MixtureStats)
    _mixture_ties(mix).P0 && return false
    D = mix.LDSs[1].latent_dim
    for (k, lds) in enumerate(mix.LDSs)
        (lds.fit_bool[_G_P0] && lds.state_model.P0_prior === nothing) || continue
        st.init_n[k] < D + 1 || continue
        @warn(
            "a state's own initial covariance P0 is fitted to fewer trials than it has " *
                "dimensions, without a prior, and can overfit them; tie :initial, or give " *
                "the states a P0_prior. Shown once per fit.",
            state = k,
            trials = st.init_n[k],
            latents = D,
        )
        return true
    end
    return false
end

# Warn about states that hold few trials, if the states have parameters of their own.
function _warn_small_states(mix::MixtureLDS, γ::AbstractMatrix)
    _ties_everything(_mixture_ties(mix)) && return nothing
    trials = vec(sum(γ; dims=2))
    least = max(10, 0.05 * sum(trials))
    small = findall(<(least), trials)
    isempty(small) || @warn(
        "some states of the mixture ended with few trials, so their own parameters mean " *
            "little: start from other responsibilities, tie more parameters, or fit " *
            "fewer states",
        states = small,
        trials = round.(trials[small]; digits=1),
    )
    return nothing
end

# ----------------------------------------------------------------------------
# Scores and the posterior
# ----------------------------------------------------------------------------

"""
    trial_elbos(mix::MixtureLDS, y; ux0, ux, uy, uz, state) -> Vector

Each trial's exact log-likelihood `log p(y)`, summed over the states it can belong to. With
a known `state` it is the likelihood given that state.

With a constrained or kernel-prior emission each entry is instead the trial's part of the
bound, which [`elbo`](@ref) sums: `log ∫ exp E_q[log p(y, x, z | θ)]`, with the expectation
over the parameters' posteriors.
"""
function trial_elbos(
    mix::MixtureLDS, y; ux0=nothing, ux=nothing, uy=nothing, uz=nothing, state=nothing
)
    validate_mixture_lds(mix)
    return _mixture_trial_logliks(mix, _MixtureData(mix, y; ux0, ux, uy, uz, state))
end

"""
    loglikelihood(mix::MixtureLDS, y; ux0, ux, uy, uz, state)

The exact log-likelihood of the trials, without the parameters' priors. With a constrained
or kernel-prior emission it is the likelihood at the posterior means (each state's loading
`obs_model.C`, and its `A`, `B` and `Q` as stored). Like an LDS's with that emission, this
score ignores the uncertainty of the parameters.
"""
function StatsAPI.loglikelihood(mix::MixtureLDS, y; kwargs...)
    return sum(trial_elbos(_plugin_mixture(mix), y; kwargs...))
end

# The mixture with plain Gaussian emissions at the posterior means, without priors.
_plugin_mixture(mix::MixtureLDS) = mix
function _plugin_mixture(mix::_StructuredMixtureLDS{T}) where {T<:Real}
    ldss = map(mix.LDSs) do lds
        sm, om = lds.state_model, lds.obs_model
        LinearDynamicalSystem(
            GaussianStateModel(;
                A=sm.A, Q=sm.Q, b=sm.b, x0=sm.x0, P0=sm.P0, B0=sm.B0, B=sm.B
            ),
            GaussianObservationModel(;
                C=copy(om.C),
                R=copy(om.R),
                d=copy(om.d),
                D=copy(om.D),
                R_diagonal=om.R_diagonal,
                R_blocks=om.R_blocks,
            );
            fit_bool=lds.fit_bool[1:6],
        )
    end
    return MixtureLDS(ldss, mix.weights, mix.tied)
end

"""
    elbo(mix::MixtureLDS, y; ux0, ux, uy, uz, state)

The objective that [`fit!`](@ref fit!(::MixtureLDS, ::Any)) maximizes: the exact
log-likelihood plus the log-prior of the parameters. With a constrained or kernel-prior
emission it is a lower bound instead, whose only gap comes from the parameters' posteriors:
it is tight in the latents and in the states.
"""
function elbo(mix::MixtureLDS, y; depends_on=nothing, kwargs...)
    depends_on === nothing ||
        throw(ArgumentError("depends_on is not available in a mixture LDS"))
    _prepare_kernel_bound!(mix)
    return sum(trial_elbos(mix, y; kwargs...)) + _mixture_logprior(mix)
end

_prepare_kernel_bound!(::MixtureLDS) = nothing
function _prepare_kernel_bound!(mix::_StructuredMixtureLDS)
    all(lds -> _shared_emission_priors_started([lds]), mix.LDSs) || throw(
        ArgumentError(
            "the kernel priors on this model's dynamics (or R) have no posteriors yet, " *
            "which its bound needs; fit it first (fit!), or score it with loglikelihood",
        ),
    )
    foreach(lds -> _shared_emission_prior_counts!([lds]), mix.LDSs)
    return nothing
end

"""
    smooth(mix::MixtureLDS, y; ux0, ux, uy, uz, state, by_state=false, return_cov=false)

The exact posterior of a [`MixtureLDS`](@ref) at its current parameters, for `N` trials
(one, if `y` is a matrix). A `NamedTuple` of

- `γ` (`K × N`): the posterior probability of every trial's states.
- `state_loglik` (`K × N`): the log-likelihood of every trial under each state.
- `log_prior` (`K × N`): the log prior of its states. For a trial whose `state` is known,
  zero at that state and `-Inf` elsewhere.
- `x`: a vector with each trial's posterior means of the latents (`D × T`), averaged over
  the states. Only when `C`, `d` and `D` are tied, and otherwise `nothing`: latents that the
  states read out differently do not have an average.
- `x_state`: with `by_state`, `x_state[k][n]` are trial `n`'s posterior means given state
  `k`; otherwise `nothing`.
- `trial_loglik`: every trial's exact log-likelihood; `loglik` is their sum.
- `p`: with `return_cov`, a vector with each trial's posterior covariances of the latents
  (`D × D × T`), which include the spread between the states; otherwise `nothing`. This needs
  tied `C`, `d` and `D`, as `x` does.

With a constrained or kernel-prior emission this is the variational posterior, given the
parameters' posteriors, and `trial_loglik` holds the values of [`trial_elbos`](@ref).
"""
function smooth(
    mix::MixtureLDS{T},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    state=nothing,
    by_state::Bool=false,
    return_cov::Bool=false,
) where {T<:Real}
    validate_mixture_lds(mix)
    d = _MixtureData(mix, y; ux0, ux, uy, uz, state)
    average = _mixture_ties(mix).all_obs
    !return_cov ||
        average ||
        throw(
            ArgumentError(
                "return_cov gives the covariances of the latents averaged over the states, " *
                "which needs tied C, d and D: the states of this model read their latents " *
                "out differently",
            ),
        )
    K, tsteps = length(mix.LDSs), d.data.tsteps
    N = length(tsteps)
    x_state = [Vector{Matrix{T}}(undef, N) for _ in 1:K]
    function visit(trials, xs)
        for k in 1:K, (i, n) in enumerate(trials)
            x_state[k][n] = xs[k][:, i, :]
        end
        return nothing
    end
    means = average || by_state
    post = _mixture_estep(mix, d; stats=false, visit=means ? visit : nothing)
    (; γ, state_loglik, log_prior, loglik) = post
    x = average ? [sum(γ[k, n] .* x_state[k][n] for k in 1:K) for n in 1:N] : nothing
    p = return_cov ? _mixture_covariances(post.pass, γ, x, x_state, tsteps) : nothing
    return (;
        γ,
        state_loglik,
        log_prior,
        x,
        x_state=by_state ? x_state : nothing,
        trial_loglik=loglik,
        loglik=sum(loglik),
        p,
    )
end

# Every trial's posterior covariances: the states' averaged, and the spread of their means.
function _mixture_covariances(
    pass::_MixturePass{T}, γ::AbstractMatrix{T}, x, x_state, tsteps::Vector{Int}
) where {T<:Real}
    K = size(γ, 1)
    p = [zeros(T, size(xn, 1), size(xn, 1), size(xn, 2)) for xn in x]
    for len in unique(tsteps)
        within = [_smoothed_covariances(pass.covs[k], len) for k in 1:K]
        for n in findall(==(len), tsteps), k in 1:K
            iszero(γ[k, n]) && continue
            p[n] .+= γ[k, n] .* within[k]
            apart = x_state[k][n] .- x[n]
            for t in 1:len
                view(p[n], :, :, t) .+= γ[k, n] .* view(apart, :, t) .* view(apart, :, t)'
            end
        end
    end
    return p
end

# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------

"""
    rand([rng,] mix::MixtureLDS, tsteps; ux0, ux, uy, uz, state) -> (z, x, y)

Sample trials. `tsteps` is a vector of the trials' lengths, or one trial's length. Returns
each trial's state `z`, an integer, its latents and its observations, each a vector over
trials when `tsteps` is. A trial whose `state` is known is sampled from that state.
"""
function Random.rand(
    rng::AbstractRNG,
    mix::MixtureLDS{T},
    tsteps::AbstractVector{<:Integer};
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    state=nothing,
) where {T<:Real}
    validate_mixture_lds(mix)
    blank = [zeros(T, mix.LDSs[1].obs_dim, Int(n)) for n in tsteps]
    d = _MixtureData(mix, blank; ux0, ux, uy, uz, state)
    log_prior = _mixture_log_prior(mix.weights, d)
    K = length(mix.LDSs)
    zs, xs, ys = Int[], Matrix{T}[], Matrix{T}[]
    draw(S) = cholesky(Symmetric(Matrix(S))).L * randn(rng, T, size(S, 1))
    for (n, len) in enumerate(d.data.tsteps)
        below = cumsum(exp.(view(log_prior, :, n)))
        z = min(searchsortedfirst(below, rand(rng, T) * below[end]), K)
        sm, om = mix.LDSs[z].state_model, mix.LDSs[z].obs_model
        x = Matrix{T}(undef, mix.LDSs[z].latent_dim, len)
        x[:, 1] = (isempty(sm.B0) ? sm.x0 : sm.B0 * d.data.ux0[:, n]) .+ draw(sm.P0)
        for t in 2:len
            x[:, t] =
                sm.A * x[:, t - 1] .+ sm.b .+ sm.B * d.data.ux[n][:, t - 1] .+ draw(sm.Q)
        end
        noise = cholesky(Symmetric(Matrix(om.R))).L * randn(rng, T, size(om.C, 1), len)
        push!(zs, z)
        push!(xs, x)
        push!(ys, om.C * x .+ om.d .+ om.D * d.data.uy[n] .+ noise)
    end
    return zs, xs, ys
end

function Random.rand(rng::AbstractRNG, mix::MixtureLDS, tsteps::Integer; kwargs...)
    z, x, y = rand(rng, mix, [tsteps]; kwargs...)
    return z[1], x[1], y[1]
end

function Random.rand(mix::MixtureLDS, tsteps::Integer; kwargs...)
    return rand(Random.default_rng(), mix, tsteps; kwargs...)
end

function Random.rand(mix::MixtureLDS, tsteps::AbstractVector{<:Integer}; kwargs...)
    return rand(Random.default_rng(), mix, tsteps; kwargs...)
end

# ----------------------------------------------------------------------------
# Accessors of constrained or kernel-prior emissions, as the shared-emission SLDS's
# ----------------------------------------------------------------------------

#= `accessor` of a model whose states share their emission is that of the changepoint
model. With emissions of their own, a vector over the states: the accessor of each. =#
function _per_emission(accessor, mix::_StructuredMixtureLDS)
    _mixture_ties(mix).observation && return accessor(mix.LDSs)
    return [accessor([lds]) for lds in mix.LDSs]
end

"""
    kernel_weights(mix::MixtureLDS)
    kernel_priors(mix::MixtureLDS)
    kernel_unit_steps(mix::MixtureLDS)
    emission_posterior(mix::MixtureLDS)

Of a mixture with constrained or kernel-prior emissions: what they are of a switching model
([`SLDS`](@ref)) when the observation is tied, and otherwise a vector over the states, each
with its own emission.
"""
kernel_weights(mix::_StructuredMixtureLDS) = _per_emission(_shared_emission_weights, mix)
function kernel_priors(mix::_StructuredMixtureLDS)
    return _per_emission(_shared_emission_kernel_priors, mix)
end
function kernel_unit_steps(mix::_StructuredMixtureLDS)
    return _per_emission(_shared_emission_unit_steps, mix)
end
function emission_posterior(mix::_StructuredMixtureLDS)
    return _per_emission(ldss -> emission_posterior(ldss[1].obs_model), mix)
end
