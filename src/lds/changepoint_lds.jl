#=============================================================================
Changepoint LDS

    x_1 ~ N(x0, P0)                               (N(B0 u0, P0) with ux0)
    x_t = A₁ x_{t-1} + b₁ + B₁ u_{t-1} + N(0, Q₁)            before the change
    x_t = Aⱼ x_{t-1} + bⱼ + Bⱼ u_{t-1} + N(0, Qⱼ)            from the change on
    y_t = C x_t + d + D v_t + N(0, R)

A trial starts in regime 1 and changes at most once, to one of the regimes
`2, …, K` (the branches), where it stays. The prior over the change may depend on
inputs `uz` that differ from trial to trial (`changepoint_timing.jl`). It is a
discrete-time competing-risks hazard,

    P(change to j at the transition into t | none before)
        = exp(ηⱼ) / (1 + Σᵢ exp(ηᵢ)),   ηⱼ = h0ⱼ + Wⱼ uz_{t-1},

or the first passage of a diffusion with drift `v0ⱼ + Wⱼ uz` to a bound `aⱼ`, whose
time is inverse Gaussian.

The likelihood is exact (`numerics/changepoint.jl`), so `fit!` is EM without
sampling or a variational bound.

The emission may instead be a constrained or kernel-prior one (`C = Φ H`,
`vec H ~ N(0, I ⊗ Σ(w))`, `kernel_types.jl`). The regimes' dynamics may then have the
kernel priors of a shared-emission SLDS, and the M-step is that model's
(`fit_kernel_SLDS.jl`). A parameter with a kernel prior has a posterior rather than a
point estimate, so this fit is variational. The approximation is only that the
parameters are independent of the latents: given the parameters' posteriors, the
E-step is still exact.

    Model:           ChangepointLDS, changepoint_lds, ChangepointHazard,
                     ChangepointDiffusion, ChangepointJump
    Fit:             fit!(cp, y; ux0, ux, uy, uz, branch, onset, until, ...)
    Posterior:       smooth(cp, y; ...)  # (; x, γ, change, no_change, ...)
    Log-likelihood:  loglikelihood(cp, y; ...), trial_elbos(cp, y; ...)
    Objective:       elbo(cp, y; ...)    # log-likelihood + log-prior
    Sample:          rand(rng, cp, tsteps; ...)
=============================================================================#

"""
    ChangepointJump(kind, state_models; V=nothing, dof=nothing, fit=true)

Lets the state of a [`ChangepointLDS`](@ref) jump at the change. The transition
of the change itself is then

    x_τ ~ N(x_{τ-1} + gⱼ, Vⱼ)      kind = :kick   (a displacement)
    x_τ ~ N(gⱼ, Vⱼ)                kind = :reset  (a new state, whatever the old)

in place of branch `j`'s own dynamics, which apply from the next bin on. Without a
jump the state is continuous, and the transition of the change follows the branch's
dynamics.

`state_models` are the model's regimes, in order. The fit starts from `g = 0` and from
each branch's own `Q` as its `V`, or from the keyword `V` for every branch. Each trial
has at most one such transition, so the data say little about `V`: it has an
inverse-Wishart prior whose mode is the starting value, with `dof` degrees of freedom
(`D + 2` by default).

# Fields
- `kind`, `g` (`D × branches`), `V` (one matrix per branch), `V_prior` (one
  [`IWPrior`](@ref) per branch), `fit`: whether `fit!` updates `g` and `V`.
"""
mutable struct ChangepointJump{T<:Real}
    kind::Symbol
    g::Matrix{T}
    V::Vector{Matrix{T}}
    V_prior::Vector{IWPrior{T,Matrix{T}}}
    fit::Bool
end

const CHANGEPOINT_JUMPS = (:kick, :reset)

function ChangepointJump(
    kind::Symbol,
    state_models::AbstractVector{<:GaussianStateModel{T}};
    V::Union{Nothing,AbstractMatrix}=nothing,
    dof::Union{Nothing,Real}=nothing,
    fit::Bool=true,
) where {T<:Real}
    kind in CHANGEPOINT_JUMPS || throw(
        ArgumentError(
            "unknown jump $(repr(kind)); use one of $(join(repr.(CHANGEPOINT_JUMPS), ", "))",
        ),
    )
    branches = state_models[2:end]
    D = size(state_models[1].A, 1)
    ν = dof === nothing ? T(D + 2) : T(dof)
    Vs = [Matrix{T}(V === nothing ? sm.Q : V) for sm in branches]
    priors = [IWPrior(; Ψ=v .* (ν + D + 1), ν=ν) for v in Vs]
    return ChangepointJump{T}(kind, zeros(T, D, length(branches)), Vs, priors, fit)
end

# The statistics of an E-step of any model whose regimes differ in their dynamics:
# `dyn_n`, `dyn_xx`, `dyn_xy` and `dyn_yy`, one entry per regime, as in `_ChangepointStats`.
abstract type _RegimeStats{T<:Real} end

#= What the uncertainty of the dynamics' parameters costs a transition, the same in every
regime (`_transition_charge`): that of one LDS fitted to all transitions. For the
posterior means `Â` and `B̂` and `Q̃ = E[Q⁻¹]⁻¹`,

  - `tilt` is `E[A'Q⁻¹A] − Â'Q̃⁻¹Â`,
  - `noise` is `E[log|Q|] − log|Q̃|`,
  - `inputs` is `tr(Q̃⁻¹ Cov(B[:, c], B[:, e]))`, for the inputs `c` and `e`.

Each is zero for a parameter that has no kernel prior, and so no posterior. =#
struct _TransitionCharge{T<:Real}
    tilt::Matrix{T}
    noise::T
    inputs::Matrix{T}
end

"""
    ChangepointLDS{T,S,O}

An LDS whose dynamics change at most once in each trial. A trial starts in regime
1 and may change to one of the regimes `2, …, K`, where it stays; the regimes
`2, …, K` never change into one another. Every regime has its own `A`, `b`, `B` and
`Q`; the emission and the initial state are shared. Build one with
[`changepoint_lds`](@ref).

Unlike an [`SLDS`](@ref)'s, its likelihood is exact, at the cost of about `K`
Kalman passes: see [`fit!`](@ref fit!(::ChangepointLDS, ::Any)).

# Fields
- `LDSs`: one `LinearDynamicalSystem` per regime, all holding the same emission
  object: a [`GaussianObservationModel`](@ref), or a constrained or kernel-prior one
  ([`ConstrainedGaussianObservationModel`](@ref),
  [`KernelGaussianObservationModel`](@ref),
  [`ConstrainedKernelGaussianObservationModel`](@ref)).
- `hazard`: when the change happens, and to which regime: a
  [`ChangepointHazard`](@ref) or a [`ChangepointDiffusion`](@ref).
- `jump`: `nothing` for a continuous state, or a [`ChangepointJump`](@ref).
- `charge`: set by a fit with `shrink` whose dynamics have kernel priors: what the
  uncertainty of the dynamics' parameters costs a transition, the same in every regime.
  `nothing` otherwise: each regime's transitions are then charged for the uncertainty of
  its own parameters.
"""
mutable struct ChangepointLDS{T<:Real,S<:GaussianStateModel{T},O<:_GaussianNoiseEmission{T}}
    LDSs::Vector{LinearDynamicalSystem{T,S,O}}
    hazard::AbstractChangepointHazard{T}
    jump::Union{Nothing,ChangepointJump{T}}
    charge::Union{Nothing,_TransitionCharge{T}}
end

function ChangepointLDS(
    LDSs::Vector{LinearDynamicalSystem{T,S,O}}, hazard, jump
) where {T<:Real,S<:GaussianStateModel{T},O<:_GaussianNoiseEmission{T}}
    return ChangepointLDS{T,S,O}(LDSs, hazard, jump, nothing)
end

# A changepoint model with a constrained or kernel-prior emission.
const _StructuredChangepointLDS{T<:Real,S<:GaussianStateModel{T},O<:StructuredGaussianObservationModel{T}} = ChangepointLDS{
    T,S,O
}

"""
    changepoint_lds(obs_model, state_models; hazard=nothing, jump=:none, fit_bool=nothing)

A [`ChangepointLDS`](@ref) from its shared emission and one `GaussianStateModel`
per regime, the starting regime first. The initial state (`x0`, `P0`, `B0` and
their priors) is the first regime's, copied to the others. `hazard` is a
[`ChangepointHazard`](@ref) (by default one without inputs) or a
[`ChangepointDiffusion`](@ref), and `jump` is `:none`
(the state is continuous across the change), `:kick`, `:reset`, or a
[`ChangepointJump`](@ref). `fit_bool` is as for `LinearDynamicalSystem`, used for
every regime.

With a constrained or kernel-prior emission (`C = basis * H`, a
[`KernelPrior`](@ref) on `H`) each regime's dynamics may have a
[`KernelIWPrior`](@ref) on `Q`, a [`KernelMNPrior`](@ref) on `A` and a
[`KernelInputPrior`](@ref) on `B`, with hyperparameters of their own or shared by
the regimes ([`regime_priors`](@ref)), as in [`shared_emission_slds`](@ref).
"""
function changepoint_lds(
    obs_model::_GaussianNoiseEmission{T},
    state_models::AbstractVector{<:GaussianStateModel{T}};
    hazard::Union{Nothing,AbstractChangepointHazard{T}}=nothing,
    jump::Union{Symbol,ChangepointJump{T}}=:none,
    fit_bool=nothing,
) where {T<:Real}
    K = length(state_models)
    K >= 2 || throw(ArgumentError("a changepoint LDS needs at least two regimes, got $K"))
    for sm in state_models[2:end], field in (:x0, :P0, :B0, :x0_prior, :P0_prior)
        setproperty!(sm, field, deepcopy(getproperty(state_models[1], field)))
    end
    ldss = [
        LinearDynamicalSystem(
            sm, obs_model; fit_bool=fit_bool isa AbstractVector ? copy(fit_bool) : fit_bool
        ) for sm in state_models
    ]
    hz = hazard === nothing ? ChangepointHazard(K - 1; T=T) : hazard
    jp = if jump === :none
        nothing
    elseif jump isa Symbol
        ChangepointJump(jump, state_models)
    else
        jump
    end
    cp = ChangepointLDS([ldss...], hz, jp)
    validate_changepoint_lds(cp)
    return cp
end

"""
    validate_changepoint_lds(cp)

Check that a [`ChangepointLDS`](@ref) can be fitted and scored. Every regime must be
valid and of the same size, the regimes must share one emission object and one initial
state, and the sizes of the hazard and the jump must match the regimes. A changepoint
model does not support `depends_on`. It supports a gauge, `C_fixed` and kernel priors
only with a constrained or kernel-prior emission.
"""
function validate_changepoint_lds(cp::ChangepointLDS{T}) where {T<:Real}
    K = length(cp.LDSs)
    K >= 2 || throw(ArgumentError("a changepoint LDS needs at least two regimes, got $K"))
    lds1 = cp.LDSs[1]
    D, B = lds1.latent_dim, K - 1
    structured = lds1.obs_model isa StructuredGaussianObservationModel
    structured && _validate_shared_emission_regimes(cp.LDSs)
    shared = (1, 2, 5, 6)                     # x0, P0, [C d D], R
    for (k, lds) in enumerate(cp.LDSs)
        validate_LDS(lds)
        lds.obs_model === lds1.obs_model || throw(
            ArgumentError(
                "every regime of a changepoint LDS must hold the same emission object " *
                "(regime $k has its own); build the model with changepoint_lds",
            ),
        )
        lds.latent_dim == D ||
            throw(DimensionMismatchError("regime $k's latent_dim", D, lds.latent_dim))
        lds.ux_dim == lds1.ux_dim ||
            throw(DimensionMismatchError("regime $k's ux_dim", lds1.ux_dim, lds.ux_dim))
        sm, sm1 = lds.state_model, lds1.state_model
        (sm.x0 == sm1.x0 && sm.P0 == sm1.P0 && sm.B0 == sm1.B0) || throw(
            ArgumentError(
                "regime $k's initial state differs from regime 1's; it is shared"
            ),
        )
        all(i -> lds.fit_bool[i] == lds1.fit_bool[i], shared) || throw(
            ArgumentError(
                "regime $k fits x0, P0, [C d D] or R where regime 1 holds it, or the " *
                "reverse; they are shared, so their fit_bool entries must agree",
            ),
        )
        structured ||
            !_uses_kernel_noise_or_fixed_loading(lds) ||
            throw(
                ArgumentError(
                    "kernel priors on Q, R, A or B are available in a changepoint LDS " *
                    "only beside a constrained or kernel-prior emission; C_fixed is not " *
                    "available in one",
                ),
            )
        structured ||
            sm.gauge === nothing ||
            throw(ArgumentError("an affine gauge is not available in a changepoint LDS"))
        for model in (sm, lds.obs_model)
            hasproperty(model, :depends_on) &&
                model.depends_on !== nothing &&
                throw(ArgumentError("depends_on is not available in a changepoint LDS"))
        end
    end
    _validate_hazard(cp.hazard, B)
    jp = cp.jump
    if jp !== nothing
        jp.kind in CHANGEPOINT_JUMPS || throw(ArgumentError("unknown jump $(jp.kind)"))
        size(jp.g) == (D, B) || throw(DimensionMismatchError("jump g", (D, B), size(jp.g)))
        length(jp.V) == length(jp.V_prior) == B ||
            throw(DimensionMismatchError("jump V", B, length(jp.V)))
        foreach(
            V -> size(V) == (D, D) || throw(DimensionMismatchError("V", (D, D), size(V))),
            jp.V,
        )
    end
    return nothing
end

function Base.show(io::IO, cp::ChangepointLDS; gap="")
    K = length(cp.LDSs)
    lds = cp.LDSs[1]
    println(io, gap, "Changepoint Linear Dynamical System:")
    println(io, gap, "------------------------------------")
    println(io, gap, " Regimes: 1, then at most one change to one of 2:$K")
    println(io, gap, " Latent dimension: $(lds.latent_dim)")
    println(io, gap, " Observation dimension: $(lds.obs_dim)")
    timing = cp.hazard isa ChangepointDiffusion ? "first passage of a diffusion" : "hazard"
    println(io, gap, " Time of the change: $timing, $(size(cp.hazard.W, 2)) inputs")
    print(
        io, gap, " State at the change: ", cp.jump === nothing ? "continuous" : cp.jump.kind
    )
    return nothing
end

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

# The trials, with what only a changepoint model reads: the inputs `uz` to the change,
# each trial's known branch, and the first and the last bin out of which it can change
# (`nothing` when none is given).
struct _ChangepointData{T<:Real}
    data::Data{T}
    uz::Vector{Matrix{T}}
    branch::Union{Nothing,Vector{Int}}
    onset::Union{Nothing,Vector{Int}}
    until::Union{Nothing,Vector{Int}}
end

_changepoint_trials(x::AbstractArray{<:Real,3}) = [Matrix(s) for s in eachslice(x; dims=3)]
_changepoint_trials(x::AbstractMatrix) = [x]
_changepoint_trials(x) = x

# The known branch of every trial, checked: a regime from 2 to `K`, or 0.
_checked_branches(::Nothing, K::Int, ntrials::Int) = nothing
function _checked_branches(branch, K::Int, ntrials::Int)
    known = branch isa Integer ? [Int(branch)] : collect(Int, branch)
    length(known) == ntrials ||
        throw(DimensionMismatchError("branch (one per trial)", ntrials, length(known)))
    all(k -> k == 0 || 2 <= k <= K, known) || throw(
        ArgumentError(
            "branch must be the regime a trial can change to (2 to $K), or 0 when it " *
            "is not known",
        ),
    )
    return known
end

# One bin for every trial, `onset` or `until` (its `name`), checked. One number is every
# trial's.
_checked_bins(::Nothing, ntrials::Int, name::String) = nothing
function _checked_bins(given, ntrials::Int, name::String)
    bins = given isa Integer ? fill(Int(given), ntrials) : collect(Int, given)
    length(bins) == ntrials ||
        throw(DimensionMismatchError("$name (one per trial)", ntrials, length(bins)))
    all(>=(1), bins) || throw(ArgumentError("$name must be a bin, 1 or later"))
    return bins
end

# The first and the last bin out of which every trial can change, checked together.
function _checked_window(onset, until, ntrials::Int)
    onsets = _checked_bins(onset, ntrials, "onset")
    untils = _checked_bins(until, ntrials, "until")
    untils === nothing && return onsets, untils
    for n in 1:ntrials
        first_, last_ = _onset_of(onsets, n), untils[n]
        first_ <= last_ || throw(
            ArgumentError(
                "trial $n can change until bin $last_, which is before its onset, bin " *
                "$first_; until must not be earlier than onset",
            ),
        )
    end
    return onsets, untils
end

function _ChangepointData(
    cp::ChangepointLDS{T},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    branch=nothing,
    onset=nothing,
    until=nothing,
) where {T<:Real}
    data = Data(cp.LDSs[1], y; ux0=ux0, ux=ux, uy=uy)
    inputs = _normalize_multitrial_ux(
        _changepoint_trials(uz), size(cp.hazard.W, 2), data.tsteps, T, "uz"
    )
    ntrials = length(data.tsteps)
    branches = _checked_branches(branch, length(cp.LDSs), ntrials)
    onsets, untils = _checked_window(onset, until, ntrials)
    _validate_hazard_inputs(cp.hazard, inputs, data.tsteps, onsets, untils)
    return _ChangepointData{T}(data, inputs, branches, onsets, untils)
end

# Trial `n`'s log prior over its change, and of none.
function _trial_logpriors(cp::ChangepointLDS, d::_ChangepointData, n::Int)
    return _changepoint_logpriors(
        cp.hazard,
        d.uz[n],
        d.data.tsteps[n],
        _branch_of(d.branch, n),
        _onset_of(d.onset, n);
        until=_until_of(d.until, n),
    )
end

#= The trials in chunks, each of trials of one length. The chunks depend only on the
trials' lengths, so a fit does not depend on the number of threads. Each chunk repeats
some `O(D³)` work, so small chunks would be slower. =#
const _CHANGEPOINT_CHUNK = 64

function _changepoint_chunks(tsteps::AbstractVector{Int}; size::Int=_CHANGEPOINT_CHUNK)
    chunks = Vector{Int}[]
    for len in sort!(unique(tsteps))
        trials = findall(==(len), tsteps)
        n = max(size, cld(length(trials), _REDUCTION_CHUNKS))
        size == 1 && (n = 1)
        append!(chunks, collect.(partition(trials, n)))
    end
    return chunks
end

# ----------------------------------------------------------------------------
# E-step
# ----------------------------------------------------------------------------

# The matrix `G` of the change's own transition, `x_τ ~ N(G x_{τ-1} + g, V)`.
function _entry_map(jp::ChangepointJump{T}) where {T}
    return jp.kind === :kick ? Matrix{T}(I, size(jp.V[1])) : zeros(T, size(jp.V[1]))
end

function _changepoint_covariances(cp::ChangepointLDS{T}, tmax::Int) where {T<:Real}
    lds1 = cp.LDSs[1]
    om = lds1.obs_model
    RiC = cholesky(Symmetric(Matrix(om.R))) \ om.C
    entry = if cp.jump === nothing
        nothing
    else
        G = _entry_map(cp.jump)
        ([G for _ in cp.jump.V], cp.jump.V)
    end
    return changepoint_covariances(
        [lds.state_model.A for lds in cp.LDSs],
        [lds.state_model.Q for lds in cp.LDSs],
        _expected_precision(om, om.C' * RiC),
        lds1.state_model.P0,
        tmax;
        entry=entry,
        tilt=_changepoint_tilt(cp),
    )
end

# The emission's information about the latents under `q(H)`: `E[C'R⁻¹C]`.
_expected_precision(::GaussianObservationModel, J) = J
_expected_precision(om::StructuredGaussianObservationModel, J) = J .+ om.excess

#= The parameters' posteriors add two kinds of terms to a regime's expected log
density, beyond its value at the posterior means:

  - An uncertain `A_k` adds `−x_{t-1}'Δ_k x_{t-1} / 2` to each transition of regime `k`.
    This is the `tilt` of `changepoint_covariances`.
  - The other terms do not depend on the latents. They are the constants of
    `_slds_parameter_offsets!`, one per transition of each regime and one per bin for
    `R`. The change determines the regime of every bin, so these constants sum to one
    number per change, which `_changepoint_offsets!` adds to the change's log prior.

Both charge a transition more the fewer transitions its regime's parameters were
estimated from. After a fit with `shrink` they are therefore those of one LDS, the same in
every regime (`cp.charge`, `_transition_charge`). =#
_changepoint_tilt(::ChangepointLDS) = nothing
function _changepoint_tilt(cp::_StructuredChangepointLDS{T}) where {T<:Real}
    if cp.charge !== nothing
        tilt = cp.charge.tilt
        return iszero(tilt) ? nothing : fill(tilt, length(cp.LDSs))
    end
    D = cp.LDSs[1].latent_dim
    excess = map(cp.LDSs) do lds
        ka = _a_kernel(lds.state_model)
        ka === nothing || isempty(ka.excess) ? zeros(T, D, D) : ka.excess
    end
    return all(iszero, excess) ? nothing : excess
end

_changepoint_offsets!(logp, logp0, ::ChangepointLDS, ux) = logp0
function _changepoint_offsets!(
    logp::AbstractMatrix{T}, logp0::T, cp::_StructuredChangepointLDS{T}, ux
) where {T<:Real}
    n, B = size(logp)
    charge = cp.charge
    each = map(cp.LDSs) do lds
        ll = zeros(T, n + 1)
        charge === nothing && return _slds_parameter_offsets!(ll, lds, ux)
        _emission_offsets!(ll, lds)
        return _transition_offsets!(ll, charge.noise, charge.inputs, ux)
    end
    all(c -> all(iszero, c), each) && return logp0
    before = cumsum(each[1])
    for j in 1:B
        after = zero(T)
        for i in n:-1:1
            own = each[j + 1][i + 1]
            # the transition of a jump is not the branch's: only R's constant is left
            change = cp.jump === nothing ? own : each[j + 1][1]
            logp[i, j] += before[i] + change + after
            after += own
        end
    end
    return logp0 + before[end]
end

# The posterior of `trials`, which all have the same length.
function _changepoint_posterior(
    cp::ChangepointLDS{T},
    d::_ChangepointData{T},
    cov::ChangepointCovariances{T},
    trials::AbstractVector{Int};
    moments::Bool=true,
) where {T<:Real}
    lds1 = cp.LDSs[1]
    om, sm1 = lds1.obs_model, lds1.state_model
    K, D, p = length(cp.LDSs), lds1.latent_dim, lds1.obs_dim
    N, Tn = length(trials), d.data.tsteps[trials[1]]
    Rc = cholesky(Symmetric(Matrix(om.R)))
    LiC = Rc.L \ om.C
    base = -(p * log(2 * T(π)) + logdet(Rc)) / 2
    hobs = Array{T}(undef, D, N, Tn)
    cobs = Matrix{T}(undef, N, Tn)
    offsets = [Array{T}(undef, D, N, Tn) for _ in 1:K]
    x1 = Matrix{T}(undef, D, N)
    logp = Array{T}(undef, Tn - 1, K - 1, N)
    logp0 = Vector{T}(undef, N)
    for (i, n) in enumerate(trials)
        r = d.data.y[n] .- om.d
        size(om.D, 2) > 0 && (r .-= om.D * d.data.uy[n])
        e = Rc.L \ r
        hobs[:, i, :] .= LiC' * e
        for t in 1:Tn
            cobs[i, t] = base - sum(abs2, view(e, :, t)) / 2
        end
        for (k, lds) in enumerate(cp.LDSs)
            sm = lds.state_model
            offsets[k][:, i, :] .= sm.b
            size(sm.B, 2) > 0 &&
                (offsets[k][:, i, 2:Tn] .+= sm.B * view(d.data.ux[n], :, 1:(Tn - 1)))
        end
        x1[:, i] .= isempty(sm1.B0) ? sm1.x0 : sm1.B0 * view(d.data.ux0, :, n)
        logp[:, :, i], none = _trial_logpriors(cp, d, n)
        logp0[i] = _changepoint_offsets!(
            view(logp, :, :, i), none, cp, size(sm1.B, 2) > 0 ? d.data.ux[n] : nothing
        )
    end
    return changepoint_chunk(
        cov,
        offsets,
        hobs,
        cobs,
        x1,
        logp,
        logp0;
        entry_g=cp.jump === nothing ? nothing : cp.jump.g,
        moments=moments,
    )
end

#= The statistics of an E-step, summed over trials: counts (`_n`), and moments of the
regressors (`_xx`), of the regressors with the outcomes (`_xy`) and of the outcomes
(`_yy`).

  - `dyn_`, one entry per regime: its transitions, with regressors `[x_{t-1}; 1; u_{t-1}]`.
  - `obs_`: the emission, with regressors `[x_t; 1; v_t]`.
  - `init_`: the first bin, with regressors `u0`.
  - `jump_`, one entry per branch: the change's own transition, from the previous state
    (`p`) to the current one (`c`), when the model has a jump. =#
struct _ChangepointStats{T<:Real} <: _RegimeStats{T}
    dyn_n::Vector{T}
    dyn_xx::Vector{Matrix{T}}
    dyn_xy::Vector{Matrix{T}}
    dyn_yy::Vector{Matrix{T}}
    obs_n::Base.RefValue{T}
    obs_xx::Matrix{T}
    obs_xy::Matrix{T}
    obs_yy::Matrix{T}
    init_n::Base.RefValue{T}
    init_x::Vector{T}
    init_xx::Matrix{T}
    init_u0x::Matrix{T}
    init_u0u0::Matrix{T}
    jump_n::Vector{T}
    jump_p::Matrix{T}
    jump_c::Matrix{T}
    jump_pp::Vector{Matrix{T}}
    jump_cp::Vector{Matrix{T}}
    jump_cc::Vector{Matrix{T}}
end

function _ChangepointStats(cp::ChangepointLDS{T}) where {T<:Real}
    lds = cp.LDSs[1]
    K, D, p = length(cp.LDSs), lds.latent_dim, lds.obs_dim
    q, o, m0 = D + 1 + lds.ux_dim, D + 1 + lds.uy_dim, _state_ux0_dim(lds.state_model)
    each(n, dims...) = [zeros(T, dims...) for _ in 1:n]
    return _ChangepointStats{T}(
        zeros(T, K),
        each(K, q, q),
        each(K, q, D),
        each(K, D, D),
        Ref(zero(T)),
        zeros(T, o, o),
        zeros(T, o, p),
        zeros(T, p, p),
        Ref(zero(T)),
        zeros(T, D),
        zeros(T, D, D),
        zeros(T, m0, D),
        zeros(T, m0, m0),
        zeros(T, K - 1),
        zeros(T, D, K - 1),
        zeros(T, D, K - 1),
        each(K - 1, D, D),
        each(K - 1, D, D),
        each(K - 1, D, D),
    )
end

_add_stat!(a::AbstractArray{<:Real}, b) = (a .+= b)
_add_stat!(a::Base.RefValue, b) = (a[] += b[])
_add_stat!(a::AbstractVector{<:AbstractArray}, b) = foreach(_add_stat!, a, b)

function _add_stats!(a::S, b::S) where {S<:_RegimeStats}
    foreach(name -> _add_stat!(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
    return a
end

function _changepoint_stats(
    cp::ChangepointLDS{T},
    d::_ChangepointData{T},
    post::ChangepointMoments{T},
    trials::AbstractVector{Int},
) where {T<:Real}
    st = _ChangepointStats(cp)
    lds = cp.LDSs[1]
    K, D = length(cp.LDSs), lds.latent_dim
    m, mv, Tn = lds.ux_dim, lds.uy_dim, size(post.x, 3)
    X, one_, U = 1:D, D + 1, (D + 2):(D + 1 + m)
    V = (D + 2):(D + 1 + mv)
    into, from = 2:Tn, 1:(Tn - 1)
    for k in 1:K
        xx, xy = st.dyn_xx[k], st.dyn_xy[k]
        xx[X, X] .= post.S_pp[k]
        xy[X, :] .= post.S_cp[k]'
        st.dyn_yy[k] .= post.S_cc[k]
        st.dyn_n[k] = sum(view(post.trans, k, :, :))
        xx[X, one_] .= vec(sum(post.prev[k]; dims=(2, 3)))
        xx[one_, one_] = st.dyn_n[k]
        xy[one_, :] .= vec(sum(post.curr[k]; dims=(2, 3)))
        m == 0 && continue
        for (i, n) in enumerate(trials)
            u = view(d.data.ux[n], :, from)
            g = view(post.trans, k, into, i)
            sum(g) > 0 || continue
            ug = u .* g'
            xx[one_, U] .+= vec(sum(ug; dims=2))
            mul!(view(xx, U, U), ug, u', one(T), one(T))
            mul!(view(xx, X, U), view(post.prev[k], :, i, into), u', one(T), one(T))
            mul!(view(xy, U, :), u, view(post.curr[k], :, i, into)', one(T), one(T))
        end
    end
    for xx in st.dyn_xx
        LinearAlgebra.copytri!(xx, 'U')
    end

    st.obs_n[] = T(length(trials) * Tn)
    xx, xy = st.obs_xx, st.obs_xy
    xx[X, X] .= post.S_xx
    xx[X, one_] .= vec(sum(post.x; dims=(2, 3)))
    xx[one_, one_] = st.obs_n[]
    for (i, n) in enumerate(trials)
        y, x = d.data.y[n], view(post.x, :, i, :)
        mul!(view(xy, X, :), x, y', one(T), one(T))
        xy[one_, :] .+= vec(sum(y; dims=2))
        mul!(st.obs_yy, y, y', one(T), one(T))
        mv == 0 && continue
        v = d.data.uy[n]
        mul!(view(xx, X, V), x, v', one(T), one(T))
        xx[one_, V] .+= vec(sum(v; dims=2))
        mul!(view(xx, V, V), v, v', one(T), one(T))
        mul!(view(xy, V, :), v, y', one(T), one(T))
    end
    LinearAlgebra.copytri!(xx, 'U')

    st.init_n[] = T(length(trials))
    first_bin = view(post.x, :, :, 1)
    st.init_x .= vec(sum(first_bin; dims=2))
    st.init_xx .= post.S_11
    if !isempty(st.init_u0x)
        u0 = d.data.ux0[:, trials]
        mul!(st.init_u0x, u0, first_bin')
        mul!(st.init_u0u0, u0, u0')
    end
    if cp.jump !== nothing
        st.jump_n .= vec(sum(post.w; dims=(1, 3)))
        st.jump_p .= post.entry_p
        st.jump_c .= post.entry_c
        foreach(copyto!, st.jump_pp, post.entry_pp)
        foreach(copyto!, st.jump_cp, post.entry_cp)
        foreach(copyto!, st.jump_cc, post.entry_cc)
    end
    return st
end

#= The E-step over every trial. Returns the statistics (left at zero with
`stats = false`). `keep(n, post, i)` is called for every trial `n`, whose posterior is
the `i`-th of the chunk's `post`, to copy what the caller needs. =#
function _changepoint_estep(
    cp::ChangepointLDS{T},
    d::_ChangepointData{T},
    keep;
    stats::Bool=true,
    chunk::Int=_CHANGEPOINT_CHUNK,
) where {T<:Real}
    cov = _changepoint_covariances(cp, maximum(d.data.tsteps))
    chunks = _changepoint_chunks(d.data.tsteps; size=chunk)
    total = _ChangepointStats(cp)
    nbuf = max(1, min(Threads.nthreads(), length(chunks)))
    partials = Vector{Union{Nothing,_ChangepointStats{T}}}(nothing, nbuf)
    function accumulate!(slot, trials)
        post = _changepoint_posterior(cp, d, cov, trials)::ChangepointMoments{T}
        for (i, n) in enumerate(trials)
            keep(n, post, i)
        end
        stats && (partials[slot] = _changepoint_stats(cp, d, post, trials))
        return nothing
    end
    function reduce!(slot)
        part = partials[slot]
        part === nothing || _add_stats!(total, part)
        partials[slot] = nothing
        return nothing
    end
    _foreach_chunk_wave(accumulate!, reduce!, chunks, nbuf)
    return total
end

function _changepoint_trial_logliks(
    cp::ChangepointLDS{T}, d::_ChangepointData{T}
) where {T<:Real}
    cov = _changepoint_covariances(cp, maximum(d.data.tsteps))
    out = zeros(T, length(d.data.tsteps))
    tforeach(_changepoint_chunks(d.data.tsteps); scheduler=:greedy) do trials
        out[trials] = _changepoint_posterior(cp, d, cov, trials; moments=false)
        return nothing
    end
    return out
end

# ----------------------------------------------------------------------------
# M-step
# ----------------------------------------------------------------------------

function _changepoint_jump_mstep!(
    jp::ChangepointJump{T}, st::_ChangepointStats{T}
) where {T<:Real}
    jp.fit || return jp
    D = size(jp.g, 1)
    for j in eachindex(jp.V)
        n = st.jump_n[j]
        n > sqrt(eps(T)) || continue
        # the residual e = x_τ − G x_{τ-1}, G the identity (a kick) or zero (a reset)
        e, S = st.jump_c[:, j], copy(st.jump_cc[j])
        if jp.kind === :kick
            e .-= st.jump_p[:, j]
            S .+= st.jump_pp[j] .- st.jump_cp[j] .- st.jump_cp[j]'
        end
        g = e ./ n
        S .-= n .* g .* g'
        prior = jp.V_prior[j]
        jp.g[:, j] .= g
        jp.V[j] .= _symmetrized(iw_map(prior.Ψ, prior.ν, S, n, D))
    end
    return jp
end

#= Partial pooling of the regimes' dynamics (`shrink` of `fit!`): add to every regime's
transition statistics `within` times their sum over the regimes, and, for the inputs'
weights alone, `inputs − within` times the statistics that transitions with the design of
all regimes' would have if their latents followed common weights `W`:

    xx[r, r] += c G,   xy[r, :] += c G W',   yy += c W G W',   c = inputs − within,

and divide all of it by `1 + within`. Where the regimes are one, because `within` is large
or because one of them has every transition, that leaves the statistics of one LDS: the
transitions count once against the priors, not `1 + within` times. Here `r` are the
regressors `[1; u]` and `G` is the sum of the regimes' `xx[r, r]`. `W` are the weights that
fit every regime's transitions best, each with the regime's own `A`:

    W G = Σₖ (xyₖ[r, :]' − Aₖ xxₖ[x, r]).

`W` is fitted without a prior, and the term with `c` counts as data. So where `[b B]` has a
prior and `inputs > within`, the statistics are not quite those of one LDS: the prior then
weighs less, by the factor `(1 + within) / (1 + inputs)`.

The second part of the sum adds nothing to the count, and nothing to the scatter of a
regime whose weights are `W`. Weights that a regime's own transitions do not determine,
such as those of an input that is zero whenever the regime is on, become the common ones.
The M-step then runs as without pooling, with the same priors. A regime without
transitions of its own takes the pooled dynamics, rather than keep the old ones
(`_changepoint_starved`), as the count includes the shared part. (With kernel priors on the
dynamics, two more things depend on how many transitions a regime has of its own, and are
made to be those of one LDS: `_transition_charge` and `_pooling_weights`.)

The functions below take the regimes' LDSs and their transition statistics, and so serve
every model whose regimes share the emission.

`W` depends on the `Aₖ` and they on `W`. One step of each per iteration would let the two
move in turns only, and EM would crawl wherever the inputs and the past state explain the
same thing. So the M-step solves for them together (`_settle_inputs!`), from the same
statistics. =#

# The transitions of all regimes together, and each regime's share of them.
struct _AllTransitions{T<:Real}
    n::T
    xx::Matrix{T}
    xy::Matrix{T}
    yy::Matrix{T}
    share::Vector{T}
end

# `nothing` without any transition: when every trial jumps in its only one.
function _all_transitions(st::_RegimeStats)
    n = sum(st.dyn_n)
    n > 0 || return nothing
    return _AllTransitions(n, sum(st.dyn_xx), sum(st.dyn_xy), sum(st.dyn_yy), st.dyn_n ./ n)
end

struct _CommonInputs{T<:Real}
    extra::T
    gram::PDMat{T,Matrix{T}}      # G
    xx::Vector{Matrix{T}}         # each regime's own xx[r, x]
    xy::Vector{Matrix{T}}         # each regime's own xy[r, :]
end

# `W'` given the regimes' `A`, and `G W'`.
function _common_weights(common::_CommonInputs, ldss)
    GWt = sum(
        common.xy[k] .- common.xx[k] * ldss[k].state_model.A' for k in eachindex(ldss)
    )
    return common.gram \ GWt
end

# Add the pull that does not depend on `W` to `st`; `nothing` when there is no more to add.
function _pool_transitions!(st::_RegimeStats{T}, D::Int, shrink::NamedTuple) where {T}
    within, scale = T(shrink.within), inv(one(T) + T(shrink.within))
    extra = scale * T(shrink.inputs - shrink.within)
    total = _all_transitions(st)
    total === nothing && return nothing
    (; n, xx, xy, yy) = total
    r = (D + 1):size(xx, 1)
    common = _CommonInputs{T}(
        extra,
        pd_gram(xx[r, r]; name="pooled Gram of the inputs [1 ux]"),
        [m[r, 1:D] for m in st.dyn_xx],
        [m[r, :] for m in st.dyn_xy],
    )
    for k in eachindex(st.dyn_n)
        st.dyn_n[k] = scale * (st.dyn_n[k] + within * n)
        st.dyn_xx[k] .= scale .* (st.dyn_xx[k] .+ within .* xx)
        st.dyn_xy[k] .= scale .* (st.dyn_xy[k] .+ within .* xy)
        st.dyn_yy[k] .= scale .* (st.dyn_yy[k] .+ within .* yy)
        st.dyn_xx[k][r, r] .+= extra .* common.gram.mat
    end
    return extra > 0 ? common : nothing
end

# Add the part of the pull that depends on the common weights, `Wt = W'`.
function _pull_inputs!(st::_RegimeStats, common::_CommonInputs, Wt::AbstractMatrix)
    GWt = common.gram.mat * Wt
    WGW = _symmetrized(Wt' * GWt)
    for k in eachindex(st.dyn_n)
        r = (size(st.dyn_xx[k], 1) - size(Wt, 1) + 1):size(st.dyn_xx[k], 1)
        st.dyn_xy[k][r, :] .+= common.extra .* GWt
        st.dyn_yy[k] .+= common.extra .* WGW
    end
    return st
end

# Pool the statistics, with the common weights at the regimes' present `A`.
_shrink_dynamics!(st::_RegimeStats, ldss::AbstractVector, ::Nothing) = st
function _shrink_dynamics!(st::_RegimeStats, ldss::AbstractVector, shrink::NamedTuple)
    common = _pool_transitions!(st, ldss[1].latent_dim, shrink)
    common === nothing && return st
    return _pull_inputs!(st, common, _common_weights(common, ldss))
end

# The same with the common weights and the regimes' dynamics solved for together. It
# moves the regimes' `A`, `b` and `B`, which the M-step then sets from the statistics.
_settle_dynamics!(st::_RegimeStats, ldss::AbstractVector, ::Nothing, sufs, sws) = st
function _settle_dynamics!(
    st::_RegimeStats, ldss::AbstractVector, shrink::NamedTuple, sufs, sws
)
    common = _pool_transitions!(st, ldss[1].latent_dim, shrink)
    common === nothing && return st
    return _pull_inputs!(st, common, _settle_inputs!(st, ldss, common, sufs, sws))
end

const _CHANGEPOINT_SETTLE_SWEEPS = 40
const _CHANGEPOINT_SETTLE_TOL = 1e-8          # squared step, in the units given below

#= The common weights `W'` that the regimes' `A` return when they are fitted to the
statistics pulled to them: the fixed point of `W → (Aₖ given W) → W`. The map is affine
in `W`, so Anderson's mixing over all earlier sweeps solves it as GMRES would, in far
fewer sweeps than alternating. A step's size is the change that it makes to the predicted
latents over all transitions, in units of the innovations, squared: it does not depend on
the latents' coordinates. After `sweeps` sweeps the last weights are used as they are, with
a warning: the M-step is then not exactly the one that `shrink` asks for. =#
function _settle_inputs!(
    st::_RegimeStats{T},
    ldss::AbstractVector,
    common::_CommonInputs{T},
    sufs,
    sws;
    sweeps::Int=_CHANGEPOINT_SETTLE_SWEEPS,
) where {T<:Real}
    starved = _changepoint_starved(ldss, st)
    for k in eachindex(ldss)
        _dynamics_sufficient!(sufs[k], st, k; warn_on_ridge=false)
    end
    own = [copy(xy) for xy in st.dyn_xy]
    r = (size(own[1], 1) - size(common.xy[1], 1) + 1):size(own[1], 1)
    Q = sum(st.dyn_n[k] .* ldss[k].state_model.Q for k in eachindex(ldss)) ./ sum(st.dyn_n)
    U, L = common.gram.chol.U, cholesky(Symmetric(Q)).L
    whitened(M) = vec(transpose(L \ transpose(U * M)))
    function sweep(Wt)
        pull = common.extra .* (common.gram.mat * Wt)
        for k in eachindex(ldss)
            starved[k] && continue
            copyto!(sufs[k].dyn_xy, own[k])
            view(sufs[k].dyn_xy, r, :) .+= pull
            update_A_b!(ldss[k], sufs[k], sws; hyper=false)
        end
        return _common_weights(common, ldss)
    end
    Wt = _common_weights(common, ldss)
    G_last, f_last = Wt, T[]
    ΔG, ΔF = Matrix{T}[], Vector{T}[]
    for i in 1:sweeps
        G = sweep(Wt)
        f = whitened(G .- Wt)
        sum(abs2, f) <= _CHANGEPOINT_SETTLE_TOL && return G
        if i > 1
            push!(ΔG, G .- G_last)
            push!(ΔF, f .- f_last)
        end
        G_last, f_last = G, f
        Wt = copy(G)
        isempty(ΔF) && continue
        γ = qr(reduce(hcat, ΔF), ColumnNorm()) \ f
        for (g, Δ) in zip(γ, ΔG)
            Wt .-= g .* Δ
        end
    end
    @warn(
        "the common input weights of a fit with `shrink` did not converge in an M-step; " *
            "the last ones are used. Shown once.",
        sweeps,
        last_step = sqrt(sum(abs2, f_last)),
        tolerance = sqrt(_CHANGEPOINT_SETTLE_TOL),
        maxlog = 1,
    )
    return Wt
end

# Write the statistics of some transitions, `whose` they are, into `suf`.
function _transitions_sufficient!(
    suf::SufficientStatistics, n, xx, xy, yy; whose::String, warn_on_ridge::Bool=true
)
    suf.dyn_n = n
    copyto!(suf.dyn_xy, xy)
    suf.dyn_xx[] = pd_gram(copy(xx); name="$whose dynamics Gram [x b ux]", warn_on_ridge)
    suf.dyn_yy[] = pd_gram(copy(yy); name="$whose dynamics scatter", warn_on_ridge)
    return suf
end

# Write the statistics of regime `k`'s transitions into `suf`.
function _dynamics_sufficient!(
    suf::SufficientStatistics,
    st::_RegimeStats,
    k::Int;
    whose::String="regime $k's",
    warn_on_ridge::Bool=true,
)
    return _transitions_sufficient!(
        suf, st.dyn_n[k], st.dyn_xx[k], st.dyn_xy[k], st.dyn_yy[k]; whose, warn_on_ridge
    )
end

# The same for a changepoint model; for `k = 1`, also those of the emission and the
# initial state, which the regimes share.
function _changepoint_sufficient!(
    suf::SufficientStatistics{T}, st::_ChangepointStats{T}, k::Int; warn_on_ridge::Bool=true
) where {T<:Real}
    _dynamics_sufficient!(suf, st, k; warn_on_ridge)
    k == 1 || return suf
    suf.init_n = st.init_n[]
    suf.init_xy[1, :] .= st.init_x
    copyto!(suf.init_u0y, st.init_u0x)
    copyto!(suf.init_u0u0, st.init_u0u0)
    suf.init_yy[] = copy(st.init_xx)
    suf.obs_n = st.obs_n[]
    copyto!(suf.obs_xy, st.obs_xy)
    suf.obs_xx[] = pd_gram(copy(st.obs_xx); name="emission Gram [x d uy]")
    suf.obs_yy[] = pd_gram(copy(st.obs_yy); name="emission scatter")
    return suf
end

#= What the uncertainty of the dynamics' parameters costs a transition in a fit with
`shrink` (`_TransitionCharge`; the E-step's `tilt` and offsets).

Each regime's own `q(A)`, `q(B)` and `q(Q)` would charge its transitions for what its
parameters are uncertain, and that is more the fewer transitions they were fitted to: with
`D` states and `n` transitions, about `D²/2n` nats for each. The E-step would then prefer
the regime with more transitions to the other whatever the data say, move trials to it, and
prefer it the more. The smaller regime would die out. Where the regimes are nearly tied
their uncertainty is shared too, and it does not tell them apart. So we charge every regime
what one LDS would be charged: the posteriors are those of the parameters fitted to all
regimes' transitions together, once and without the pooling, at the regimes' average `Q`.
Regimes with priors of their own give one such posterior each. The averages weight the
regimes by their own transitions. Where one regime has every transition, or the regimes are
tied, this is the charge of that LDS.

As in the LDS's M-step, the posteriors come from the `Q` and the hyperparameters before the
update, and are priced at the `Q` after it, so there are two steps. =#
function _average_noise(ldss::AbstractVector, share::AbstractVector)
    return Matrix(Symmetric(sum(w .* lds.state_model.Q for (w, lds) in zip(share, ldss))))
end

# The first step: for every regime, `q(A)` and the covariance of `vec B` under its priors
# (`nothing` without them), with the transitions they are from. `nothing` when no regime's
# dynamics have a kernel prior. `suf` is scratch.
_charge_posteriors(::Vector, ::Nothing, suf) = nothing
function _charge_posteriors(
    ldss::Vector, total::_AllTransitions{T}, suf::SufficientStatistics{T}
) where {T<:Real}
    kernels(sm) = (_q_kernel(sm), _a_kernel(sm), _b_kernel(sm))
    all(lds -> all(isnothing, kernels(lds.state_model)), ldss) && return nothing
    (; n, xx, xy, yy) = total
    _transitions_sufficient!(suf, n, xx, xy, yy; whose="all regimes'", warn_on_ridge=false)
    Qinv = _symmetric_inverse(_average_noise(ldss, total.share))
    regimes = map(ldss) do lds
        sm = lds.state_model
        _, ka, kb = kernels(sm)
        fitted = lds.fit_bool[3]             # parameters that are held keep their posterior
        A = if ka === nothing
            nothing
        elseif fitted
            _mn_posterior(ka, Qinv, _dynamics_start_statistics(lds, suf)...)
        else
            ka.posterior
        end
        B = if kb === nothing
            nothing
        elseif fitted
            last(_input_posterior(kb, Qinv, _input_statistics(lds, suf, sm.A)...))
        else
            isempty(kb.cov) ? nothing : kb.cov
        end
        return (; A, B)
    end
    return (; total.n, total.share, regimes)
end

# The second step.
_transition_charge(::AbstractVector, ::Nothing) = nothing
function _transition_charge(ldss::AbstractVector, posteriors::NamedTuple)
    (; n, share, regimes) = posteriors
    D, m = ldss[1].latent_dim, ldss[1].ux_dim
    T = eltype(share)
    Q = _average_noise(ldss, share)
    Qinv = _symmetric_inverse(Q)
    tilt, noise, inputs = zeros(T, D, D), zero(T), zeros(T, m, m)
    for (w, lds, q) in zip(share, ldss, regimes)
        kq = _q_kernel(lds.state_model)
        q.A === nothing || (tilt .+= w .* _loading_excess(q.A, Qinv))
        q.B === nothing || (inputs .+= w .* _input_precision_spread(q.B, Q))
        kq === nothing ||
            (noise += w * _iw_logdet_gap(T(kq.dof + n + _ab_prior_width(lds)), D))
    end
    return _TransitionCharge{T}(tilt, noise, inputs)
end

#= The M-step, after the pooling of the regimes' dynamics (`shrink`; it changes `st`).
The LDS's own updates give each regime's `[A b B]` and `Q`, and the
shared emission and initial state, from the statistics. The jump and the prior over the
change follow. A regime whose transitions have a total weight below `D + 1` is starved:
its statistics do not determine its dynamics, so it keeps those it has. =#
function _changepoint_mstep!(
    cp::ChangepointLDS{T},
    st::_ChangepointStats{T},
    d::_ChangepointData{T},
    w,
    w0,
    sufs::AbstractVector,
    sws::SmoothWorkspace{T};
    shrink=nothing,
) where {T<:Real}
    total = shrink === nothing ? nothing : _all_transitions(st)
    posteriors = _charge_posteriors(cp.LDSs, total, sufs[1])
    _settle_dynamics!(st, cp.LDSs, shrink, sufs, sws)
    _changepoint_regimes_mstep!(cp, st, sufs, sws; share=_share_of(total))
    cp.charge = _transition_charge(cp.LDSs, posteriors)
    cp.jump === nothing || _changepoint_jump_mstep!(cp.jump, st)
    _changepoint_hazard_mstep!(cp.hazard, d.uz, d.branch, d.onset, w, w0; until=d.until)
    _changepoint_gauge_step!(cp, sufs[1])
    return cp
end

_share_of(::Nothing) = nothing
_share_of(total::_AllTransitions) = total.share

_changepoint_starved(ldss, st) = [n < ldss[1].latent_dim + 1 for n in st.dyn_n]

# `share` is for the hyperparameters of kernel priors, which a model with a plain emission
# does not have.
function _changepoint_regimes_mstep!(
    cp::ChangepointLDS{T},
    st::_ChangepointStats{T},
    sufs::AbstractVector,
    sws::SmoothWorkspace{T};
    share=nothing,
) where {T<:Real}
    lds1, suf = cp.LDSs[1], sufs[1]
    for (k, starved) in enumerate(_changepoint_starved(cp.LDSs, st))
        starved && k > 1 && continue
        _changepoint_sufficient!(suf, st, k)
        if !starved
            update_A_b!(cp.LDSs[k], suf, sws)
            update_Q!(cp.LDSs[k], suf, sws)
        end
        if k == 1                       # what the regimes share
            update_initial_state_mean!(lds1, suf)
            update_initial_state_covariance!(lds1, suf, sws)
            update_C_d!(lds1, suf, sws)
            update_R!(lds1, suf, sws)
        end
    end
    for lds in cp.LDSs[2:end], field in (:x0, :P0, :B0)
        copyto!(getproperty(lds.state_model, field), getproperty(lds1.state_model, field))
    end
    return cp
end

# Only a model with a constrained or kernel-prior emission has a gauge step.
_changepoint_gauge_step!(::ChangepointLDS, suf) = nothing

# ----------------------------------------------------------------------------
# A constrained or kernel-prior emission: the shared-emission SLDS's updates
# ----------------------------------------------------------------------------

# Every regime's statistics; the first regime's also hold those of the emission and the
# initial state. A starved regime's statistics are written without a warning about their
# rank, because nothing is fitted to them.
function _changepoint_sufficients!(cp, sufs::AbstractVector, st::_ChangepointStats)
    for (k, starved) in enumerate(_changepoint_starved(cp.LDSs, st))
        _changepoint_sufficient!(sufs[k], st, k; warn_on_ridge=!starved)
    end
    return sufs
end

function _changepoint_regimes_mstep!(
    cp::_StructuredChangepointLDS{T},
    st::_ChangepointStats{T},
    sufs::AbstractVector,
    sws::SmoothWorkspace{T};
    share=nothing,
) where {T<:Real}
    held = _changepoint_starved(cp.LDSs, st)
    _changepoint_sufficients!(cp, sufs, st)
    _shared_emission_mstep!(cp.LDSs, sufs, sufs[1], sws; held, share)
    return cp
end

function _changepoint_gauge_step!(cp::_StructuredChangepointLDS, suf::SufficientStatistics)
    map = _shared_emission_gauge(cp.LDSs, suf)
    map === nothing || _apply_changepoint_gauge!(cp, map)
    return nothing
end

"""
    _apply_changepoint_gauge!(cp, T)

Rewrite a changepoint model with a constrained or kernel-prior emission for the
latents `T x` ([`_apply_shared_emission_gauge!`](@ref)), including the jump `(gⱼ, Vⱼ)`,
the priors on its covariances and the regimes' common `charge`. The likelihood does not
change, and neither do the objective's terms for the dynamics. The prior over the change
does not involve the latents.
"""
function _apply_changepoint_gauge!(
    cp::_StructuredChangepointLDS, T::AbstractMatrix{R}
) where {R<:Real}
    _apply_shared_emission_gauge!(cp.LDSs, T)
    cp.charge = _gauge_charge(cp.charge, T)
    jp = cp.jump
    jp === nothing && return nothing
    D = size(T, 1)
    congruent(M) = Matrix(Symmetric(T * M * T'))
    jp.g .= T * jp.g
    for j in eachindex(jp.V)
        prior = jp.V_prior[j]
        jp.V[j] .= congruent(jp.V[j])
        jp.V_prior[j] = IWPrior(; Ψ=congruent(prior.Ψ), ν=prior.ν)
        cp.LDSs[1].state_model.gauge.logprior_offset += (prior.ν + D + 1) * logabsdet(T)[1]
    end
    return nothing
end

# The regimes' common charge for the latents `T x`.
_gauge_charge(::Nothing, T::AbstractMatrix) = nothing
function _gauge_charge(charge::_TransitionCharge{R}, T::AbstractMatrix{R}) where {R<:Real}
    (; tilt, noise, inputs) = charge
    Ti = inv(T)
    return _TransitionCharge{R}(Matrix(Symmetric(Ti' * tilt * Ti)), noise, inputs)
end

#= Prepare a model with a kernel-prior emission that has no `q(H)` yet, as
`_start_kernel_fit!` does for an LDS: put the starting model in the unit-moment gauge,
fit the prior's weights to the starting loading, and compute the first `q(H)`. =#
_start_changepoint_fit!(::ChangepointLDS, d, sufs; start_rounds::Int=30) = nothing
function _start_changepoint_fit!(
    cp::_StructuredChangepointLDS, d, sufs; start_rounds::Int=30
)
    om = cp.LDSs[1].obs_model
    (om.prior === nothing || om.posterior !== nothing) && return nothing
    function estep()
        return _changepoint_sufficients!(
            cp, sufs, _changepoint_estep(cp, d, Returns(nothing))
        )
    end
    estep()
    if om.gauge !== :none && all(_gauge_is_free, cp.LDSs)
        map = _moment_gauge(cp.LDSs[1], sufs[1])
        if map !== nothing
            _apply_changepoint_gauge!(cp, map)
            estep()
        end
    end
    _start_shared_loading!(cp.LDSs, sufs[1]; start_rounds)
    return nothing
end

#= Give the kernel priors on the regimes' dynamics and on `R` their first posteriors,
from the statistics of an E-step (`_start_shared_emission_priors!`). Returns whether the
model has any; if so, the E-step must run again, because its scores were computed
without those posteriors. =#
_start_changepoint_priors!(::ChangepointLDS, st, sufs, shrink=nothing) = false
function _start_changepoint_priors!(cp::_StructuredChangepointLDS, st, sufs, shrink=nothing)
    any(_uses_kernel_noise_or_fixed_loading, cp.LDSs) || return false
    total = shrink === nothing ? nothing : _all_transitions(st)
    _shrink_dynamics!(st, cp.LDSs, shrink)
    _changepoint_sufficients!(cp, sufs, st)
    _start_shared_emission_priors!(cp.LDSs, sufs, sufs[1]; share=_share_of(total))
    posteriors = _charge_posteriors(cp.LDSs, total, sufs[1])
    cp.charge = _transition_charge(cp.LDSs, posteriors)
    return true
end

"""
    _changepoint_logprior(cp) -> T

The log density of the parameters' priors, each up to a constant: those on every
regime's dynamics, on the shared emission and initial state (counted once), on the
parameters of the hazard and on the jump's covariances. A parameter with a kernel prior
has a posterior `q`, and contributes the bound's term `E[log p] + H[q]` instead.
"""
function _changepoint_logprior(cp::ChangepointLDS)
    total = _changepoint_regimes_logprior(cp)
    total += _hazard_logprior(cp.hazard)
    if cp.jump !== nothing
        total += sum(iw_logprior_term(V, p) for (V, p) in zip(cp.jump.V, cp.jump.V_prior))
    end
    return total
end

function _changepoint_regimes_logprior(cp::ChangepointLDS{T}) where {T<:Real}
    lds1 = cp.LDSs[1]
    tied = _resolve_tied_params(lds1.state_model, lds1.obs_model, (:C, :d, :D, :R))
    cell_slot = [[1] for _ in 1:last(last(_obs_slot_ordinals(lds1.obs_model)))]
    return _slds_units_prior_logdensity(cp.LDSs, cell_slot, length(cp.LDSs), tied, T)
end
function _changepoint_regimes_logprior(cp::_StructuredChangepointLDS)
    return _shared_emission_logprior(cp.LDSs)
end

# ----------------------------------------------------------------------------
# Fit
# ----------------------------------------------------------------------------

function _param_snapshot(cp::ChangepointLDS)
    # one deepcopy of everything, so that the objects that the regimes share stay shared
    states = [lds.state_model for lds in cp.LDSs]
    return deepcopy((states, cp.LDSs[1].obs_model, cp.hazard, cp.jump, cp.charge))
end

function _restore_params!(cp::ChangepointLDS, snap::Tuple)
    states, om, hazard, jump, cp.charge = snap
    foreach((lds, sm) -> _copy_model!(lds.state_model, sm), cp.LDSs, states)
    _copy_model!(cp.LDSs[1].obs_model, om)
    _copy_model!(cp.hazard, hazard)
    cp.jump === nothing || _copy_model!(cp.jump, jump)
    return cp
end

_diagnostic_ldss(cp::ChangepointLDS) = cp.LDSs

"""
    fit!(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset, until, max_iter=100,
         tol=1e-6, rtol=0.0, progress=true, y_test=nothing, ...)

Fit a [`ChangepointLDS`](@ref) by exact EM and return the trace of the objective,
one entry per iteration: the exact log-likelihood of the trials plus the log-prior
of the parameters. The E-step sums over every time and branch of the change, so
nothing is sampled or bounded, and the trace never falls (up to rounding). Its
last entry is the objective at the returned parameters.

`y`, `ux0`, `ux` and `uy` are as for a `LinearDynamicalSystem`. In addition:

- `uz`: the inputs to the time of the change, in the shape of `ux`: column `t` acts
  on the transition `t → t + 1`. A covariate of the trial is constant over its
  columns, and a [`ChangepointDiffusion`](@ref) takes no others.
- `branch`: per trial, the regime (`2` to `K`) to which it changes if it changes, or
  `0` when that is not known. With `nothing` (the default) no trial's branch is known.
- `onset`: per trial (or one for all), the bin from which the trial can change: the
  earliest change is the transition `onset → onset + 1`, and a diffusion starts at
  `onset`. The first bin by default.
- `until`: per trial (or one for all), the last bin from which the trial can change: the
  latest change is the transition `until → until + 1`. A trial that has not changed by then
  never does. It must not be earlier than `onset`. With `onset` it restricts the change to a
  window; where the two are equal, a trial changes at that one transition or never. By
  default (`nothing`) a trial can change until it ends.

With a constrained or kernel-prior emission the fit is variational EM, as it is for an
LDS with that emission. The loading, and `A`, `B`, `Q` and `R` where they have kernel
priors, have posteriors, and the objective is the bound over those posteriors. The
E-step is still exact given them. `start_rounds` is the maximum number of rounds in
which the emission's kernel weights are fitted to the starting loading. With the
emission's `gauge = :bound` the bound never falls while the priors' trees are held;
`gauge = :moment` can lower it. A kernel prior on the loading together with kernel priors on
`A`, `B` or `Q` is an exception, as it is for an LDS: the priors on the dynamics are seen
through the posterior mean of the loading, and the loading's update does not take them into
account. The bound can then fall, by little when every regime has many transitions.

`shrink = (; within, inputs)` pulls the regimes' dynamics towards each other in every
M-step, for data that do not determine each regime's own. Both are multiples of the
training transitions, with `0 ≤ within ≤ inputs`. Every regime's dynamics are fitted to
its own transitions and to `within` times those of all regimes together, divided by
`1 + within`, so that the pull does not weaken the priors: a regime with every transition
is fitted as one LDS is. Its input weights `[b B]` are also pulled, with a total strength
of `inputs`, towards common ones: those that fit all transitions best, each with the `A`
of its regime. (These are fitted without the priors. A prior on `[b B]` therefore weighs
less when `inputs > within`, by the factor `(1 + within) / (1 + inputs)`; with
`inputs = within` it keeps its weight.) Without this pull, an input that is zero whenever
a regime is on leaves that regime's weight undetermined, and the model then cannot be
scored on a trial whose change comes at another time. As `within` grows, the regimes
become one LDS. What the regimes are pulled to follows the fit, so this is not a fixed
prior: the objective in the trace does not contain it, and can fall.

With kernel priors on the dynamics, `shrink` changes two more things, so that the regimes
cost what one LDS would. The E-step charges every transition for the uncertainty of the
dynamics' parameters as one LDS fitted to all transitions would be. (Each regime's own
uncertainty would charge the regime with few transitions more, whatever the data say, and
the larger regime would take its trials.) And in the update of the hyperparameters that
the regimes share, each regime counts by its share of the transitions, not as one LDS
each.

`callback(cp, iter)` is called at every scored iterate, before its M-step; returning
`true` stops the fit there. It may read the model but must not change it.

`tol` (nats) and `rtol` stop the fit as they do for a `LinearDynamicalSystem`.
With `y_test` (and `ux0_test`, `ux_test`, `uy_test`, `uz_test`, `branch_test`,
`onset_test`, `until_test`) the held-out trials are scored every `test_every` iterations
and a [`FitTrace`](@ref) is returned; `early_stopping`, `patience`, `min_delta` and
`restore_best` are as for a `LinearDynamicalSystem`. The result does not depend on the
number of threads.
"""
function fit!(
    cp::ChangepointLDS{T},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    branch=nothing,
    onset=nothing,
    until=nothing,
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
    branch_test=nothing,
    onset_test=nothing,
    until_test=nothing,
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
    shrink === nothing ||
        0 <= shrink.within <= shrink.inputs < Inf ||
        throw(ArgumentError("shrink needs 0 ≤ within ≤ inputs < Inf, got $shrink"))
    validate_changepoint_lds(cp)
    d = _ChangepointData(cp, y; ux0, ux, uy, uz, branch, onset, until)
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
        test_kwargs=merge(
            (; uz=uz_test, branch=branch_test, onset=onset_test, until=until_test),
            test_kwargs,
        ),
        test_diagnostics=test_diagnostics,
        test_callback=test_callback,
    )
    lds1 = cp.LDSs[1]
    ntrials = length(d.data.tsteps)
    # The updates' scratch does not depend on the trials' length.
    sws = SmoothWorkspace(
        T, lds1.latent_dim, lds1.obs_dim, 2; ux_dim=lds1.ux_dim, uy_dim=lds1.uy_dim
    )
    sufs = [_initialize_td_sufficient_statistics(T, l, d.data.tsteps) for l in cp.LDSs]
    loglik, w0 = zeros(T, ntrials), zeros(T, ntrials)
    w = Vector{Matrix{T}}(undef, ntrials)
    function keep(n, post, i)
        loglik[n] = post.loglik[i]
        w0[n] = post.w0[i]
        w[n] = post.w[:, :, i]
        return nothing
    end
    prog = if progress
        Progress(max_iter; desc="Fitting changepoint LDS via EM...", barlen=50, showspeed=true)
    else
        nothing
    end
    trace = T[]
    shrink === nothing && (cp.charge = nothing)    # from an earlier fit with `shrink`
    estep() = _changepoint_estep(cp, d, keep)
    _start_changepoint_fit!(cp, d, sufs; start_rounds)
    for iter in 1:max_iter
        st = estep()
        iter == 1 && _start_changepoint_priors!(cp, st, sufs, shrink) && (st = estep())
        push!(trace, sum(loglik) + _changepoint_logprior(cp))
        _holdout_due(monitor, iter) &&
            _holdout_record!(monitor, cp, iter; train_elbo=trace[iter])
        stop = callback !== nothing && callback(cp, iter) === true
        # The returned parameters are always the last scored ones.
        if stop ||
            _holdout_stop(monitor) ||
            iter == max_iter ||
            _em_converged(trace, iter, tol, rtol)
            break
        end
        _changepoint_mstep!(cp, st, d, w, w0, sufs, sws; shrink)
        prog === nothing || next!(prog)
    end
    prog === nothing || finish!(prog)
    return _fit_result(monitor, trace, cp)
end

# ----------------------------------------------------------------------------
# Scores and the posterior
# ----------------------------------------------------------------------------

"""
    trial_elbos(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset, until) -> Vector

Each trial's exact log-likelihood `log p(y)`, summed over every time and branch of
its change. With a known `branch` it is the likelihood given that branch. `onset` and
`until` limit the change as in [`fit!`](@ref fit!(::ChangepointLDS, ::Any)).

With a constrained or kernel-prior emission each entry is instead the trial's part of
the bound, which [`elbo`](@ref) sums: `log ∫ exp E_q[log p(y, x, change | θ)]`, with the
expectation over the parameters' posteriors.
"""
function trial_elbos(
    cp::ChangepointLDS,
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    branch=nothing,
    onset=nothing,
    until=nothing,
)
    validate_changepoint_lds(cp)
    d = _ChangepointData(cp, y; ux0, ux, uy, uz, branch, onset, until)
    return _changepoint_trial_logliks(cp, d)
end

"""
    loglikelihood(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset, until)

The exact log-likelihood of the trials, without the parameters' priors. With a
constrained or kernel-prior emission it is the likelihood at the posterior means (the
loading `obs_model.C`, and each regime's `A`, `B` and `Q` as stored). Like an LDS's with
that emission, this score ignores the uncertainty of the parameters.
"""
function StatsAPI.loglikelihood(cp::ChangepointLDS, y; kwargs...)
    return sum(trial_elbos(_plugin_changepoint(cp), y; kwargs...))
end

# The changepoint model with a plain Gaussian emission at the posterior means,
# without priors on the regimes, sharing every array, the change's prior and the jump.
_plugin_changepoint(cp::ChangepointLDS) = cp
function _plugin_changepoint(cp::_StructuredChangepointLDS{T}) where {T<:Real}
    om = cp.LDSs[1].obs_model
    plain = GaussianObservationModel(;
        C=om.C, R=om.R, d=om.d, D=om.D, R_diagonal=om.R_diagonal, R_blocks=om.R_blocks
    )
    ldss = map(cp.LDSs) do lds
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
    return ChangepointLDS(ldss, cp.hazard, cp.jump)
end

"""
    elbo(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset, until)

The objective that [`fit!`](@ref fit!(::ChangepointLDS, ::Any)) maximizes: the exact
log-likelihood plus the log-prior of the parameters. With a constrained or kernel-prior
emission it is a lower bound instead, whose only gap comes from the parameters'
posteriors: it is tight in the latents and in the change.
"""
function elbo(cp::ChangepointLDS, y; depends_on=nothing, kwargs...)
    depends_on === nothing ||
        throw(ArgumentError("depends_on is not available in a changepoint LDS"))
    _prepare_kernel_bound!(cp)
    return sum(trial_elbos(cp, y; kwargs...)) + _changepoint_logprior(cp)
end

# What the bound needs of kernel priors on the dynamics or `R`: posteriors, and the counts
# that this model's bound prices, where the regimes may come from the fit of an LDS.
_prepare_kernel_bound!(::ChangepointLDS) = nothing
function _prepare_kernel_bound!(cp::_StructuredChangepointLDS)
    _shared_emission_priors_started(cp.LDSs) || throw(
        ArgumentError(
            "the kernel priors on this model's dynamics (or R) have no posteriors yet, " *
            "which its bound needs; fit it first (fit!), or score it with loglikelihood",
        ),
    )
    return _shared_emission_prior_counts!(cp.LDSs)
end

"""
    smooth(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset, until, return_cov=false)

The exact posterior of a [`ChangepointLDS`](@ref) at its current parameters. A
`NamedTuple` with one entry per trial in each of:

- `x` (`D × T`): the posterior means of the latents, averaged over the change.
- `γ` (`K × T`): the probability of being in each regime at each bin.
- `change` (`(T − 1) × (K − 1)`): the posterior of the change; entry `(i, j)` is
  the probability that the trial changes to regime `j + 1` at the transition into
  bin `i + 1`.
- `no_change`: the probability that the trial does not change.
- `trial_loglik`: its exact log-likelihood; `loglik` is their sum.
- `p` (`D × D × T`): the posterior covariances of the latents, which include the
  uncertainty about the change; `nothing` unless `return_cov`.

For a single trial given as a matrix, `x`, `γ`, `change`, `no_change` and `p` are
that trial's own.

With a constrained or kernel-prior emission this is the variational posterior, given
the parameters' posteriors, and `trial_loglik` holds the values of
[`trial_elbos`](@ref).
"""
function smooth(
    cp::ChangepointLDS{T},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    branch=nothing,
    onset=nothing,
    until=nothing,
    return_cov::Bool=false,
) where {T<:Real}
    validate_changepoint_lds(cp)
    d = _ChangepointData(cp, y; ux0, ux, uy, uz, branch, onset, until)
    ntrials = length(d.data.tsteps)
    x, γ, change = (Vector{Matrix{T}}(undef, ntrials) for _ in 1:3)
    no_change, loglik = zeros(T, ntrials), zeros(T, ntrials)
    p = return_cov ? Vector{Array{T,3}}(undef, ntrials) : nothing
    function keep(n, post, i)
        x[n] = post.x[:, i, :]
        γ[n] = post.γ[:, :, i]
        change[n] = post.w[:, :, i]
        no_change[n] = post.w0[i]
        loglik[n] = post.loglik[i]
        if return_cov
            cov = copy(post.xx)          # with `return_cov` each chunk is one trial
            for t in axes(cov, 3)
                xt = view(x[n], :, t)
                cov[:, :, t] .= _symmetrized(view(cov, :, :, t) .- xt .* xt')
            end
            p[n] = cov
        end
        return nothing
    end
    _changepoint_estep(cp, d, keep; stats=false, chunk=return_cov ? 1 : _CHANGEPOINT_CHUNK)
    total = sum(loglik)
    y isa AbstractMatrix && return (;
        x=x[1],
        γ=γ[1],
        change=change[1],
        no_change=no_change[1],
        trial_loglik=loglik,
        loglik=total,
        p=p === nothing ? nothing : p[1],
    )
    return (; x, γ, change, no_change, trial_loglik=loglik, loglik=total, p)
end

# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------

"""
    rand([rng,] cp::ChangepointLDS, tsteps; ux0, ux, uy, uz, branch, onset, until)

Sample trials. `tsteps` is one trial's length, or a vector of lengths. Returns
`(z, x, y)` as for an [`SLDS`](@ref): the regime of every bin, the latents and the
observations, each a vector over trials when `tsteps` is.
"""
function Random.rand(
    rng::AbstractRNG,
    cp::ChangepointLDS{T},
    tsteps::AbstractVector{<:Integer};
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    branch=nothing,
    onset=nothing,
    until=nothing,
) where {T<:Real}
    validate_changepoint_lds(cp)
    lds1 = cp.LDSs[1]
    om, sm1 = lds1.obs_model, lds1.state_model
    D, K = lds1.latent_dim, length(cp.LDSs)
    blank = [zeros(T, lds1.obs_dim, Int(n)) for n in tsteps]
    d = _ChangepointData(cp, blank; ux0, ux, uy, uz, branch, onset, until)
    draw(S) = cholesky(Symmetric(Matrix(S))).L * randn(rng, T, size(S, 1))
    zs, xs, ys = Vector{Int}[], Matrix{T}[], Matrix{T}[]
    for (n, len) in enumerate(Int.(tsteps))
        logp, _ = _trial_logpriors(cp, d, n)
        z = ones(Int, len)
        left = rand(rng, T)
        for t in 2:len, j in 1:(K - 1)
            left -= exp(logp[t - 1, j])
            if left < 0
                z[t:end] .= j + 1
                break                        # leaves both loops
            end
        end
        x = Matrix{T}(undef, D, len)
        mean1 = isempty(sm1.B0) ? sm1.x0 : sm1.B0 * d.data.ux0[:, n]
        x[:, 1] = mean1 .+ draw(sm1.P0)
        for t in 2:len
            if cp.jump !== nothing && z[t] != z[t - 1]
                j = z[t] - 1
                x[:, t] =
                    _entry_map(cp.jump) * x[:, t - 1] .+ cp.jump.g[:, j] .+
                    draw(cp.jump.V[j])
            else
                sm = cp.LDSs[z[t]].state_model
                x[:, t] =
                    sm.A * x[:, t - 1] .+ sm.b .+ sm.B * d.data.ux[n][:, t - 1] .+
                    draw(sm.Q)
            end
        end
        noise = cholesky(Symmetric(Matrix(om.R))).L * randn(rng, T, lds1.obs_dim, len)
        push!(zs, z)
        push!(xs, x)
        push!(ys, om.C * x .+ om.d .+ om.D * d.data.uy[n] .+ noise)
    end
    return zs, xs, ys
end

function Random.rand(rng::AbstractRNG, cp::ChangepointLDS, tsteps::Integer; kwargs...)
    z, x, y = rand(rng, cp, [tsteps]; kwargs...)
    return z[1], x[1], y[1]
end

function Random.rand(cp::ChangepointLDS, tsteps::Integer; kwargs...)
    return rand(Random.default_rng(), cp, tsteps; kwargs...)
end

function Random.rand(cp::ChangepointLDS, tsteps::AbstractVector{<:Integer}; kwargs...)
    return rand(Random.default_rng(), cp, tsteps; kwargs...)
end

# ----------------------------------------------------------------------------
# Accessors of a constrained or kernel-prior emission, as the shared-emission SLDS's
# ----------------------------------------------------------------------------

kernel_weights(cp::_StructuredChangepointLDS) = _shared_emission_weights(cp.LDSs)
kernel_priors(cp::_StructuredChangepointLDS) = _shared_emission_kernel_priors(cp.LDSs)
kernel_unit_steps(cp::_StructuredChangepointLDS) = _shared_emission_unit_steps(cp.LDSs)
function emission_posterior(cp::_StructuredChangepointLDS)
    return emission_posterior(cp.LDSs[1].obs_model)
end
