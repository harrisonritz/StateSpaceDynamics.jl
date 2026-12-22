#=============================================================================
A held nuisance block beside a Gaussian LDS.

    y_t     = C x_t + C_n z_t + d + D u^y_t + v_t,          v_t ~ N(0, R)
    x_{t+1} = A x_t + b + B u_t + L ν_t + w_t,              w_t ~ N(0, Q)
    z_{t+1} = A_n z_t + b_n + ν_t,                          ν_t ~ N(0, s Q_n)

`x` (k) is the model being fitted, `z` (m) a process fitted beforehand (an
empty-room recording, say) whose loading `C_n`, dynamics `A_n`, `b_n` and
process noise `Q_n` are held. The dynamics are block diagonal and inputs drive
`x` only. `s` (one scale on `Q_n` and `P0_n`) and `L` (the regression of the
signal's process noise on the nuisance's: a cross block `L s Q_n` of the joint
process-noise covariance) are held at 1 and 0 unless asked for.

The E-step is the smoother of the joint model of `[x; z]`. The M-step is the
signal model's own, unchanged, on *reduced* sufficient statistics: with the
nuisance block held, the expected complete-data log-likelihood splits as

    E log p(y | x, z) + E log p(x | z) + E log p(z),

and the first two are the signal model's emission and state terms with `y`
replaced by `y − C_n z` and `x_{t+1}` by `x_{t+1} − L ν_t`, whose moments are
linear in the joint ones (`_signal_statistics!`). Everything the signal model
has (a basis, a kernel prior and `q(H)`, priors on `Q`, `A`, `B`, held
parameters, the gauge step) therefore runs as it does alone, and the bound is
the signal model's on the reduced statistics plus `E log p(z)`.
=============================================================================#

"""
    NuisanceBlock(; C, A, Q, b=0, x0=0, P0=stationary, scale=1)
    NuisanceBlock(lds::LinearDynamicalSystem; stationary=true)

The held part of a [`NuisanceLDS`](@ref): `m` latents `z` with the loading `C`
(`obs_dim × m`), the dynamics `z_{t+1} = A z_t + b + ν_t`, `ν_t ~ N(0, scale·Q)`
and the initial state `z_1 ~ N(x0, scale·P0)`. Nothing in it is fitted except,
on request, `scale`.

`P0` defaults to the stationary covariance of `(A, Q)` (an unstable `A` needs
it given). From a fitted Gaussian LDS (the fit to the recording without the
signal) the block takes `C`, `A`, `b`, `Q`, and with `stationary` the
stationary mean and covariance for `x0` and `P0` (the fitted ones otherwise);
its `d` and `R` are left to the model the block is added to.
"""
mutable struct NuisanceBlock{T<:Real}
    const C::Matrix{T}
    const A::Matrix{T}
    const Q::Matrix{T}
    const b::Vector{T}
    const x0::Vector{T}
    const P0::Matrix{T}
    scale::T
end

# The stationary covariance of `z' = A z + ν`, `ν ~ N(0, Q)`.
function _stationary_covariance(A::AbstractMatrix{T}, Q::AbstractMatrix{T}) where {T<:Real}
    m = size(A, 1)
    m == 0 && return zeros(T, 0, 0)
    maximum(abs, eigvals(Matrix(A))) < 1 || throw(
        ArgumentError(
            "the nuisance dynamics are not stable, so they have no stationary " *
            "covariance: give P0",
        ),
    )
    P = reshape((I - kron(Matrix(A), Matrix(A))) \ vec(Matrix(Q)), m, m)
    return Matrix(Symmetric((P .+ P') ./ 2))
end

function NuisanceBlock(;
    C::AbstractMatrix{T},
    A::AbstractMatrix,
    Q::AbstractMatrix,
    b::Union{Nothing,AbstractVector}=nothing,
    x0::Union{Nothing,AbstractVector}=nothing,
    P0::Union{Nothing,AbstractMatrix}=nothing,
    scale::Real=1,
) where {T<:Real}
    m = size(C, 2)
    size(A) == (m, m) || throw(DimensionMismatch("nuisance A must be $m × $m"))
    size(Q) == (m, m) || throw(DimensionMismatch("nuisance Q must be $m × $m"))
    Qm = Matrix{T}(Symmetric(Matrix{T}(Q)))
    isposdef(Symmetric(Qm)) || throw(ArgumentError("nuisance Q must be positive definite"))
    bv = b === nothing ? zeros(T, m) : Vector{T}(b)
    xv = x0 === nothing ? zeros(T, m) : Vector{T}(x0)
    (length(bv) == m && length(xv) == m) ||
        throw(DimensionMismatch("nuisance b and x0 must have length $m"))
    Pm = if P0 === nothing
        _stationary_covariance(Matrix{T}(A), Qm)
    else
        Matrix{T}(Symmetric(Matrix{T}(P0)))
    end
    size(Pm) == (m, m) || throw(DimensionMismatch("nuisance P0 must be $m × $m"))
    isposdef(Symmetric(Pm)) || throw(ArgumentError("nuisance P0 must be positive definite"))
    (isfinite(scale) && scale > 0) ||
        throw(ArgumentError("the nuisance scale must be positive"))
    all(isfinite, C) && all(isfinite, A) ||
        throw(ArgumentError("the nuisance block has non-finite entries"))
    return NuisanceBlock{T}(Matrix{T}(C), Matrix{T}(A), Qm, bv, xv, Pm, T(scale))
end

function NuisanceBlock(
    lds::LinearDynamicalSystem{T,S,O}; stationary::Bool=true
) where {T<:Real,S<:GaussianStateModel{T},O<:QuadraticEmission{T}}
    sm = lds.state_model
    (isempty(sm.B) || iszero(sm.B)) ||
        throw(ArgumentError("a nuisance block takes no inputs; the model's B is not zero"))
    isempty(sm.B0) ||
        throw(ArgumentError("a nuisance block takes no initial-state inputs (B0)"))
    A, Q, b = Matrix{T}(sm.A), Matrix{T}(sm.Q), Vector{T}(sm.b)
    C = Matrix{T}(lds.obs_model.C)
    stationary ||
        return NuisanceBlock(; C, A, Q, b, x0=Vector{T}(sm.x0), P0=Matrix{T}(sm.P0))
    return NuisanceBlock(; C, A, Q, b, x0=(I - A) \ b)
end

"""
    NuisanceNoisePrior(block; count, start_count=count)
    NuisanceNoisePrior(; Q, x0, P0, count, start_count)

Priors under which a [`NuisanceLDS`](@ref) fits its block's process noise `Q`,
initial mean `x0` and initial covariance `P0` to the data it is fitted to
(`NuisanceLDS(...; noise_prior)`), the loading, the dynamics and the offset
still held. The priors are centred on the values given (a block's own: the
estimates from the recording without the signal) and carry that recording's
weight: `Q ~ IW` with mode `Q` and `count` pseudo-transitions, and `(x0, P0)`
normal-inverse-Wishart with mode `(x0, P0)` and `start_count` pseudo-trials.
The updates are the posterior modes given `q(z)`,

    Q  ← (count · Q₀ + Σ E[ν ν']) / (count + n_transitions)
    x0 ← (start_count · x0₀ + Σ E[z₁]) / (start_count + n_trials)
    P0 ← (start_count · P0₀ + Σ E[(z₁ − x0)(z₁ − x0)'] + start_count (x0 − x0₀)(x0 − x0₀)')
         / (start_count + n_trials)

(the prior's degrees of freedom are set so that the counts add as samples do),
and the bound gains the priors' log densities, so it does not decrease. Large
counts hold the block; counts near zero leave it to the data, which with at
least as many signal latents as observations does not identify it.
"""
struct NuisanceNoisePrior{T<:Real}
    Q::Matrix{T}
    x0::Vector{T}
    P0::Matrix{T}
    count::T
    start_count::T
end

function NuisanceNoisePrior(;
    Q::AbstractMatrix{T},
    x0::AbstractVector,
    P0::AbstractMatrix,
    count::Real,
    start_count::Real=count,
) where {T<:Real}
    (count > 0 && start_count > 0) ||
        throw(ArgumentError("the nuisance prior's counts must be positive"))
    (isposdef(Symmetric(Matrix(Q))) && isposdef(Symmetric(Matrix(P0)))) ||
        throw(ArgumentError("the nuisance prior's Q and P0 must be positive definite"))
    return NuisanceNoisePrior{T}(
        Matrix{T}(Q), Vector{T}(x0), Matrix{T}(P0), T(count), T(start_count)
    )
end

function NuisanceNoisePrior(block::NuisanceBlock; count::Real, start_count::Real=count)
    return NuisanceNoisePrior(;
        Q=block.scale .* block.Q,
        x0=block.x0,
        P0=block.scale .* block.P0,
        count,
        start_count,
    )
end

function Base.convert(::Type{NuisanceNoisePrior{T}}, p::NuisanceNoisePrior) where {T<:Real}
    return NuisanceNoisePrior{T}(p.Q, p.x0, p.P0, p.count, p.start_count)
end

"""
    NuisanceDynamicsPrior(block; moment, count)
    NuisanceDynamicsPrior(; A, b, moment, count)

A prior under which a [`NuisanceLDS`](@ref) also fits its block's dynamics `A`
and offset `b` (`NuisanceLDS(...; noise_prior, dynamics_prior)`), the loading
still held. With `W = [A b]`, centred on the values given (a block's own: the
estimates from the recording without the signal),

    W | Q ~ MN(W₀, Q, (count · moment)⁻¹),

the matrix normal that goes with the inverse-Wishart of `noise_prior` on `Q`:
`moment` is that recording's second moment of the regressor `[z_t; 1]` per
transition (`(m + 1) × (m + 1)`, positive definite), so the prior is that
recording's transitions, `count` of them, as pseudo-data. The updates are the
joint posterior mode given `q(z)`: with `S_ρρ = Σ E[ρ_t ρ_t']`,
`S_ρz = Σ E[ρ_t z_{t+1}']` for `ρ_t = [z_t; 1]`, and `Λ = count · moment`,

    W ← (W₀ Λ + S_ρz')(Λ + S_ρρ)⁻¹
    Q ← (count_Q · Q₀ + (W − W₀) Λ (W − W₀)' + Σ E[ν ν']) / (count_Q + n_transitions)

(`ν` the transition residual at the new `W`, `count_Q` the noise prior's), and
the bound gains the prior's log density. A direction the recording hardly
visited has a small `moment` and is left to the data: add a ridge to `moment`
to hold it. Nothing keeps the fitted dynamics stable.
"""
struct NuisanceDynamicsPrior{T<:Real}
    A::Matrix{T}
    b::Vector{T}
    moment::Matrix{T}
    count::T
end

function NuisanceDynamicsPrior(;
    A::AbstractMatrix{T}, b::AbstractVector, moment::AbstractMatrix, count::Real
) where {T<:Real}
    m = size(A, 1)
    (size(A) == (m, m) && length(b) == m && size(moment) == (m + 1, m + 1)) || throw(
        DimensionMismatch(
            "the dynamics prior needs A m × m, b of length m and a moment (m + 1) × (m + 1)",
        ),
    )
    count > 0 || throw(ArgumentError("the dynamics prior's count must be positive"))
    M = Matrix{T}(Symmetric(Matrix{T}(moment)))
    isposdef(Symmetric(M)) ||
        throw(ArgumentError("the dynamics prior's moment must be positive definite"))
    return NuisanceDynamicsPrior{T}(Matrix{T}(A), Vector{T}(b), M, T(count))
end

function NuisanceDynamicsPrior(block::NuisanceBlock; moment::AbstractMatrix, count::Real)
    return NuisanceDynamicsPrior(; A=block.A, b=block.b, moment, count)
end

function Base.convert(
    ::Type{NuisanceDynamicsPrior{T}}, p::NuisanceDynamicsPrior
) where {T<:Real}
    return NuisanceDynamicsPrior{T}(p.A, p.b, p.moment, p.count)
end

const _NuisanceSignal{T} = LinearDynamicalSystem{
    T,
    <:GaussianStateModel{T},
    <:Union{GaussianObservationModel{T},StructuredGaussianObservationModel{T}},
}

"""
    NuisanceLDS(signal, block; fit_scale=false, fit_cross=false)

A Gaussian LDS `signal` (latents `x`) with a held [`NuisanceBlock`](@ref)
(latents `z`) beside it:

    y_t     = C x_t + C_n z_t + d + D u^y_t + v_t
    x_{t+1} = A x_t + b + B u_t + L ν_t + w_t
    z_{t+1} = A_n z_t + b_n + ν_t,        ν_t ~ N(0, s Q_n)

`signal` is an ordinary `LinearDynamicalSystem` with a `GaussianStateModel` and
a `GaussianObservationModel` or one of the constrained and kernel-prior
emissions; it is fitted in place, and afterwards holds the fit with the
nuisance process taken out of its latents, so everything read from it (the
loading, `q(H)`, the dynamics) is the signal's. `fit!` runs the smoother of the
joint model and the signal model's own M-step on the statistics of
`y − C_n z` (and `x_{t+1} − L ν_t`): its `fit_bool`, priors and gauge apply as
they do without the block, and the block's `C`, `A`, `b`, `Q`, `x0` and `P0`
are never written.

- `fit_scale`: fit `s`, one scale on the nuisance's process noise and initial
  covariance (the block's amplitude in the data against its amplitude in the
  recording it was fitted to). Its closed-form update is exact, but the
  likelihood identifies `s` only as far as the signal model cannot describe the
  nuisance itself: a signal model with as many latents as observations can, and
  EM then lets `s` shrink while the signal's latents keep the nuisance. Hold
  the scale (the default) with such a model, or fit it with a small one first.
- `noise_prior`: a [`NuisanceNoisePrior`](@ref): fit the block's `Q`, `x0` and
  `P0` to the data under priors centred on the recording without the signal
  (the block is then written: those three, in place). Not with `fit_scale`.
- `dynamics_prior`: a [`NuisanceDynamicsPrior`](@ref), with `noise_prior`: fit
  the block's `A` and `b` too, under a prior centred on that recording's.
- `fit_cross`: fit `L` (`cross`, `k × m`), a regression of the signal's process
  noise on the nuisance's, which makes the joint process-noise covariance
  `[Q + s L Q_n L'  s L Q_n; s Q_n L'  s Q_n]`. `signal.state_model.Q` is then the
  *conditional* covariance. Off by default: the two processes are modelled as
  independent, and [`nuisance_cross`](@ref) reports what the data say about that.

`loglikelihood`, `elbo`, `smooth` and `fit!` take the model as they take an
LDS. `smooth` returns the signal's and the nuisance's latents apart, and the
nuisance's part of the observations `C_n z`. See [`joint_model`](@ref).

Not with `depends_on`, a composite or non-Gaussian emission, an
`LQRStateModel` or an `SLDS`. A signal model with initial-state inputs (`B0`)
needs a block with `x0 = 0`.
"""
mutable struct NuisanceLDS{T<:Real,L<:LinearDynamicalSystem{T}}
    const signal::L
    const block::NuisanceBlock{T}
    cross::Matrix{T}
    const fit_scale::Bool
    const fit_cross::Bool
    const noise_prior::Union{Nothing,NuisanceNoisePrior{T}}
    const dynamics_prior::Union{Nothing,NuisanceDynamicsPrior{T}}
end

function NuisanceLDS(
    signal::LinearDynamicalSystem{T},
    block::NuisanceBlock{T};
    fit_scale::Bool=false,
    fit_cross::Bool=false,
    noise_prior::Union{Nothing,NuisanceNoisePrior}=nothing,
    dynamics_prior::Union{Nothing,NuisanceDynamicsPrior}=nothing,
) where {T<:Real}
    if dynamics_prior !== nothing
        noise_prior === nothing && throw(
            ArgumentError(
                "a dynamics prior goes with a noise prior (the block's Q is fitted with its A)",
            ),
        )
        size(dynamics_prior.A) == size(block.A) ||
            throw(DimensionMismatch("the dynamics prior is not the block's size"))
        fit_cross && throw(
            ArgumentError(
                "fitted nuisance dynamics are not supported with a fitted cross block"
            ),
        )
    end
    if noise_prior !== nothing
        fit_scale && throw(
            ArgumentError(
                "fit either the block's scale or its noise (noise_prior), not both"
            ),
        )
        size(noise_prior.Q) == size(block.Q) ||
            throw(DimensionMismatch("the noise prior is not the block's size"))
        isempty(signal.state_model.B0) || throw(
            ArgumentError(
                "a fitted nuisance start is not supported with initial-state inputs (B0)",
            ),
        )
    end
    signal isa _NuisanceSignal{T} || throw(
        ArgumentError(
            "a nuisance block needs a GaussianStateModel and a Gaussian, constrained " *
            "or kernel-prior emission; got $(nameof(typeof(signal.state_model))) and " *
            "$(nameof(typeof(signal.obs_model)))",
        ),
    )
    (
        _has_parameter_dependence(signal.state_model) ||
        signal.obs_model.depends_on !== nothing
    ) && throw(ArgumentError("`depends_on` is not supported with a nuisance block"))
    size(block.C, 1) == signal.obs_dim || throw(
        DimensionMismatch(
            "the nuisance loading has $(size(block.C, 1)) rows; the model has " *
            "$(signal.obs_dim) observations",
        ),
    )
    (isempty(signal.state_model.B0) || iszero(block.x0)) || throw(
        ArgumentError(
            "a signal model with initial-state inputs (B0) needs a block with x0 = 0"
        ),
    )
    cross = zeros(T, signal.latent_dim, size(block.C, 2))
    prior = noise_prior === nothing ? nothing : convert(NuisanceNoisePrior{T}, noise_prior)
    dynamics = if dynamics_prior === nothing
        nothing
    else
        convert(NuisanceDynamicsPrior{T}, dynamics_prior)
    end
    return NuisanceLDS{T,typeof(signal)}(
        signal, block, cross, fit_scale, fit_cross, prior, dynamics
    )
end

_nuisance_dim(model::NuisanceLDS) = size(model.block.C, 2)

function Base.show(io::IO, model::NuisanceLDS)
    return print(
        io,
        "NuisanceLDS: $(model.signal.latent_dim) signal + $(_nuisance_dim(model)) held ",
        "nuisance latents, $(model.signal.obs_dim) observations",
    )
end

# ----------------------------------------------------------------------------
# The joint model of [x; z]
# ----------------------------------------------------------------------------

# Δ_A of a kernel prior on the signal's A, padded to the joint state: a shallow
# copy of the prior whose only field the smoother reads (`excess`) is padded.
function _joint_dynamics_prior(ka::KernelMNPrior{T}, k::Int, m::Int) where {T<:Real}
    (ka.posterior === nothing || isempty(ka.excess)) && return nothing
    shell = typeof(ka)(ntuple(i -> getfield(ka, i), fieldcount(typeof(ka)))...)
    padded = zeros(T, k + m, k + m)
    padded[1:k, 1:k] .= ka.excess
    shell.excess = padded
    return shell
end
_joint_dynamics_prior(::Any, ::Int, ::Int) = nothing

function _joint_state(model::NuisanceLDS{T}) where {T<:Real}
    sm, nb = model.signal.state_model, model.block
    k, m = model.signal.latent_dim, _nuisance_dim(model)
    s, n = 1:k, (k + 1):(k + m)
    A = zeros(T, k + m, k + m)
    A[s, s] .= sm.A
    A[n, n] .= nb.A
    Qn = nb.scale .* nb.Q
    LQ = model.cross * Qn
    Q = zeros(T, k + m, k + m)
    Q[s, s] .= sm.Q .+ LQ * model.cross'
    Q[s, n] .= LQ
    Q[n, s] .= LQ'
    Q[n, n] .= Qn
    Q .= (Q .+ Q') ./ 2
    P0 = zeros(T, k + m, k + m)
    P0[s, s] .= sm.P0
    P0[n, n] .= nb.scale .* nb.P0
    B = zeros(T, k + m, size(sm.B, 2))
    B[s, :] .= sm.B
    B0 = zeros(T, k + m, size(sm.B0, 2))
    B0[s, :] .= sm.B0
    return GaussianStateModel(;
        A,
        Q,
        b=vcat(sm.b, nb.b),
        x0=vcat(sm.x0, nb.x0),
        P0,
        B0,
        B,
        A_prior=_joint_dynamics_prior(sm.A_prior, k, m),
    )
end

function _joint_emission(model::NuisanceLDS{T}) where {T<:Real}
    om = model.signal.obs_model
    k, m = model.signal.latent_dim, _nuisance_dim(model)
    C = hcat(Matrix{T}(om.C), model.block.C)
    R, d, D = Matrix{T}(om.R), Vector{T}(om.d), Matrix{T}(om.D)
    if om isa StructuredGaussianObservationModel
        excess = zeros(T, k + m, k + m)
        excess[1:k, 1:k] .= om.excess
        # only C, R, d, D and the excess are read by the smoother
        return StructuredGaussianObservationModel{T,Matrix{T},Vector{T},Nothing,Nothing}(;
            C, R, d, D, excess
        )
    end
    return GaussianObservationModel(; C, R, d, D)
end

function _joint_lds(model::NuisanceLDS{T}) where {T<:Real}
    sm, om = _joint_state(model), _joint_emission(model)
    signal = model.signal
    return LinearDynamicalSystem{T,typeof(sm),typeof(om)}(
        sm,
        om,
        signal.latent_dim + _nuisance_dim(model),
        signal.obs_dim,
        signal.ux_dim,
        signal.uy_dim,
        fill(false, 6),
    )
end

"""
    joint_model(model::NuisanceLDS) -> LinearDynamicalSystem

The Gaussian LDS of the stacked latents `[x; z]` at the signal model's current
parameters (its mean loading, with a kernel prior): block-diagonal dynamics, the
loading `[C C_n]`, and the joint process-noise covariance. A copy: fitting it
does not move the model. For what `smooth`, `loglikelihood` and `rand` of an
LDS give.
"""
function joint_model(model::NuisanceLDS{T}) where {T<:Real}
    sm = _joint_state(model)
    sm.A_prior = nothing
    om0 = model.signal.obs_model
    om = GaussianObservationModel(;
        C=hcat(Matrix{T}(om0.C), model.block.C),
        R=Matrix{T}(om0.R),
        d=Vector{T}(om0.d),
        D=Matrix{T}(om0.D),
    )
    return LinearDynamicalSystem(sm, om; fit_bool=fill(false, 6))
end

# ----------------------------------------------------------------------------
# The reduced statistics
# ----------------------------------------------------------------------------

#= The nuisance's transition moments from the joint ones. With the joint
regressor `ρ_t = [x_t; z_t; 1; u_t]` and `ν_t = z_{t+1} − W_n ρ_t`:

    ρν = Σ E[ρ_t ν_t'],   νν = Σ E[ν_t ν_t'],   xν = Σ E[x_{t+1} ν_t'],

and the initial scatter `Σ E[(z_1 − x0_n)(z_1 − x0_n)']`. =#
function _nuisance_moments(model::NuisanceLDS{T}, suf::SufficientStatistics{T}) where {T}
    nb = model.block
    k, m = model.signal.latent_dim, _nuisance_dim(model)
    s, n = 1:k, (k + 1):(k + m)
    XX, XY, YY = suf.dyn_xx[].mat, suf.dyn_xy, suf.dyn_yy[].mat
    Wn = zeros(T, m, size(XX, 1))
    Wn[:, n] .= nb.A
    Wn[:, k + m + 1] .= nb.b
    XYn = XY[:, n]
    ρν = XYn .- XX * Wn'
    WXY = Wn * XYn
    νν = YY[n, n] .- WXY .- WXY' .+ Wn * XX * Wn'
    νν = (νν .+ νν') ./ 2
    xν = YY[s, n] .- XY[:, s]' * Wn'
    z1 = vec(suf.init_xy[1, n])
    init =
        suf.init_yy[][n, n] .- nb.x0 * z1' .- z1 * nb.x0' .+ suf.init_n .* (nb.x0 * nb.x0')
    return (; ρν, νν, xν, init=(init .+ init') ./ 2)
end

"""
    _signal_statistics!(suf_s, model, suf, mom)

The signal model's sufficient statistics from the joint ones: the `x` blocks,
with the emission's `y` replaced by `y − C_n z` and the transition's target by
`x_{t+1} − L ν_t`.
"""
function _signal_statistics!(
    suf_s::SufficientStatistics{T}, model::NuisanceLDS{T}, suf::SufficientStatistics{T}, mom
) where {T<:Real}
    k, m = model.signal.latent_dim, _nuisance_dim(model)
    s, n = 1:k, (k + 1):(k + m)
    Cn, L = model.block.C, model.cross

    suf_s.init_n, suf_s.dyn_n, suf_s.obs_n = suf.init_n, suf.dyn_n, suf.obs_n
    suf_s.init_xy .= view(suf.init_xy, :, s)
    suf_s.init_u0y .= view(suf.init_u0y, :, s)
    suf_s.init_u0u0 .= suf.init_u0u0
    suf_s.init_yy[] = suf.init_yy[][s, s]

    XX, XY, YY = suf.dyn_xx[].mat, suf.dyn_xy, suf.dyn_yy[].mat
    idx = vcat(s, (k + m + 1):size(XX, 1))
    suf_s.dyn_xx[] = pd_gram(XX[idx, idx]; name="signal dynamics Gram", warn_on_ridge=false)
    suf_s.dyn_xy .= view(XY, idx, s)
    target = YY[s, s]
    if any(!iszero, L)
        suf_s.dyn_xy .-= mom.ρν[idx, :] * L'
        xνL = mom.xν * L'
        target .+= L * mom.νν * L' .- xνL .- xνL'
    end
    suf_s.dyn_yy[] = pd_gram((target .+ target') ./ 2; name="signal dynamics scatter")

    OX, OY, OO = suf.obs_xx[].mat, suf.obs_xy, suf.obs_yy[].mat
    idxo = vcat(s, (k + m + 1):size(OX, 1))
    suf_s.obs_xx[] = pd_gram(OX[idxo, idxo]; name="signal emission Gram")
    suf_s.obs_xy .= view(OY, idxo, :) .- OX[idxo, n] * Cn'
    CnZy = Cn * OY[n, :]
    resid = OO .- CnZy .- CnZy' .+ Cn * OX[n, n] * Cn'
    suf_s.obs_yy[] = pd_gram((resid .+ resid') ./ 2; name="signal emission scatter")
    return suf_s
end

# E_q[log p(z)]: the held block's initial and transition terms.
function _nuisance_term(model::NuisanceLDS{T}, suf::SufficientStatistics{T}, mom) where {T}
    nb = model.block
    m = _nuisance_dim(model)
    FQ = cholesky(Symmetric(nb.scale .* nb.Q))
    FP = cholesky(Symmetric(nb.scale .* nb.P0))
    log2π = log(T(2π))
    init = suf.init_n * (m * log2π + logdet(FP)) + tr(FP \ mom.init)
    trans = suf.dyn_n * (m * log2π + logdet(FQ)) + tr(FQ \ mom.νν)
    return -(init + trans) / 2 + _nuisance_log_prior(model, FQ, FP)
end

# The log density of the block's noise prior at its current values, up to
# constants: the terms the updates of `_update_nuisance_noise!` maximize with
# E log p(z).
function _nuisance_log_prior(model::NuisanceLDS{T}, FQ, FP) where {T}
    prior = model.noise_prior
    prior === nothing && return zero(T)
    nb = model.block
    δ = nb.x0 .- prior.x0
    q = prior.count * (logdet(FQ) + tr(FQ \ prior.Q))
    start = prior.start_count * (logdet(FP) + tr(FP \ prior.P0) + dot(δ, FP \ δ))
    dynamics = model.dynamics_prior
    if dynamics !== nothing
        Δ = hcat(nb.A, nb.b) .- hcat(dynamics.A, dynamics.b)
        q += dynamics.count * tr(FQ \ (Δ * dynamics.moment * Δ'))
    end
    return -(q + start) / 2
end

# ----------------------------------------------------------------------------
# The block's own updates
# ----------------------------------------------------------------------------

# `s`: the block's scale, given `q(z)`.
function _update_nuisance_scale!(
    model::NuisanceLDS{T}, suf::SufficientStatistics{T}, mom
) where {T}
    model.fit_scale || return nothing
    nb = model.block
    m = _nuisance_dim(model)
    total =
        tr(cholesky(Symmetric(nb.Q)) \ mom.νν) + tr(cholesky(Symmetric(nb.P0)) \ mom.init)
    scale = total / (m * (suf.dyn_n + suf.init_n))
    (isfinite(scale) && scale > 0) && (nb.scale = scale)
    return nothing
end

# The block's `Q`, `x0` and `P0` under `noise_prior`, given `q(z)`: the modes of
# E log p(z) plus the log prior (each closed form; `x0` first, `P0` about it).
function _update_nuisance_noise!(
    model::NuisanceLDS{T}, suf::SufficientStatistics{T}, mom
) where {T}
    prior = model.noise_prior
    prior === nothing && return nothing
    nb = model.block
    k, m = model.signal.latent_dim, _nuisance_dim(model)
    n = (k + 1):(k + m)
    dynamics = model.dynamics_prior
    W, extra, νν = hcat(nb.A, nb.b), zeros(T, m, m), mom.νν
    if dynamics !== nothing
        # the regression of z_{t+1} on [z_t; 1], pooled with the prior's pseudo-data
        ρ = vcat(n, k + m + 1)
        XX, XY, YY = suf.dyn_xx[].mat, suf.dyn_xy, suf.dyn_yy[].mat
        Sρρ, Sρz, Szz = XX[ρ, ρ], XY[ρ, n], YY[n, n]
        W0 = hcat(dynamics.A, dynamics.b)
        Λ = dynamics.count .* dynamics.moment
        W = (W0 * Λ .+ Sρz') / cholesky(Symmetric(Λ .+ Sρρ))
        all(isfinite, W) || return nothing
        WS = W * Sρz
        νν = Szz .- WS .- WS' .+ W * Sρρ * W'
        Δ = W .- W0
        extra = Δ * Λ * Δ'
    end
    Q = (prior.count .* prior.Q .+ extra .+ νν) ./ (prior.count + suf.dyn_n)
    z1 = vec(suf.init_xy[1, n])
    x0 = (prior.start_count .* prior.x0 .+ z1) ./ (prior.start_count + suf.init_n)
    scatter = suf.init_yy[][n, n] .- x0 * z1' .- z1 * x0' .+ suf.init_n .* (x0 * x0')
    δ = x0 .- prior.x0
    P0 =
        (prior.start_count .* (prior.P0 .+ δ * δ') .+ scatter) ./
        (prior.start_count + suf.init_n)
    Q, P0 = (Q .+ Q') ./ 2, (P0 .+ P0') ./ 2
    (
        all(isfinite, Q) &&
        isposdef(Symmetric(Q)) &&
        all(isfinite, P0) &&
        isposdef(Symmetric(P0))
    ) || return nothing
    if dynamics !== nothing
        nb.A .= view(W, :, 1:m)
        nb.b .= view(W, :, m + 1)
    end
    nb.Q .= Q
    nb.x0 .= x0
    nb.P0 .= P0
    return nothing
end

# Σ E[ε_t ν_t'] for the signal's transition residual without the cross term,
# `ε_t = x_{t+1} − A x_t − b − B u_t`.
function _cross_moment(model::NuisanceLDS{T}, suf::SufficientStatistics{T}, mom) where {T}
    sm = model.signal.state_model
    k, m = model.signal.latent_dim, _nuisance_dim(model)
    reg = size(suf.dyn_xx[].mat, 1)
    Ws = zeros(T, k, reg)
    Ws[:, 1:k] .= sm.A
    Ws[:, k + m + 1] .= sm.b
    isempty(sm.B) || (Ws[:, (k + m + 2):reg] .= sm.B)
    return mom.xν .- Ws * mom.ρν, Ws
end

# `L`: the regression of the signal's transition residual on the nuisance's,
# given the signal's dynamics. An ECM step (the signal's own M-step holds `L`).
function _update_nuisance_cross!(
    model::NuisanceLDS{T}, suf::SufficientStatistics{T}, mom
) where {T}
    model.fit_cross || return nothing
    εν, _ = _cross_moment(model, suf, mom)
    L = εν / cholesky(Symmetric(mom.νν))
    all(isfinite, L) && (model.cross .= L)
    return nothing
end

"""
    nuisance_cross(model, y; ux0=nothing, ux=nothing, uy=nothing) -> NamedTuple

What the data say about a process-noise covariance between the signal and the
held nuisance block, at the model's parameters: the cross block a full
process-noise M-step would give. With `ε_t = x_{t+1} − A x_t − b − B u_t` and
`ν_t = z_{t+1} − A_n z_t − b_n`, under the joint smoother's `q(x, z)`:

- `covariance`: `Σ_t E[ε_t ν_t'] / n` (`k × m`);
- `signal`, `nuisance`: `Σ_t E[ε_t ε_t'] / n` and `Σ_t E[ν_t ν_t'] / n`;
- `correlation`: `covariance` scaled by the two diagonals;
- `canonical`: the canonical correlations between `ε` and `ν`, the singular
  values of `signal^-½ covariance nuisance^-½`;
- `coefficient`: `covariance nuisance⁻¹`, the `L` an M-step would move to;
- `n`: the transitions.

At the parameters that generated the data the expected cross block is the
model's (zero without a fitted `cross`), since it is the score of that block.
What is left is sampling error: about `1/√n` for an entry of `correlation`,
and up to about `√((k + m)/n)` for the largest canonical correlation (smaller
where the smoother leaves the latents uncertain, since these are moments under
`q`, not of sampled innovations). Values well beyond that say the two blocks
share innovations in these data: because the processes do, or because the
signal's latents hold part of the nuisance (a held block that does not
describe it, or a signal model that had taken it before the block was added).
"""
function nuisance_cross(
    model::NuisanceLDS{T}, y; ux0=nothing, ux=nothing, uy=nothing
) where {T}
    state = _nuisance_fit_state(model, y; ux0, ux, uy)
    _nuisance_estep!(state)
    return _cross_summary(model, state.suf, state.mom)
end

function _cross_summary(model::NuisanceLDS{T}, suf::SufficientStatistics{T}, mom) where {T}
    sm = model.signal.state_model
    k, m = model.signal.latent_dim, _nuisance_dim(model)
    s = 1:k
    εν, Ws = _cross_moment(model, suf, mom)
    XX, XY, YY = suf.dyn_xx[].mat, suf.dyn_xy, suf.dyn_yy[].mat
    WXY = Ws * XY[:, s]
    εε = YY[s, s] .- WXY .- WXY' .+ Ws * XX * Ws'
    n = suf.dyn_n
    covariance, signal, nuisance = εν ./ n, (εε .+ εε') ./ (2n), mom.νν ./ n
    correlation = covariance ./ sqrt.(diag(signal)) ./ sqrt.(diag(nuisance))'
    Fs, Fn = cholesky(Symmetric(signal)), cholesky(Symmetric(nuisance))
    canonical = svdvals(Fs.L \ covariance / Fn.U)
    return (;
        covariance,
        signal,
        nuisance,
        correlation,
        canonical,
        coefficient=covariance / Fn,
        n=Int(round(n)),
    )
end

# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------

mutable struct _NuisanceFitState{T<:Real,J,D,S}
    const model::NuisanceLDS{T}
    joint::J
    const data::D
    const tfs::TrialFilterSmooth{T}
    const pool::Vector{SmoothWorkspace{T}}
    const suf::SufficientStatistics{T}
    const suf_s::SufficientStatistics{T}
    const sws_s::SmoothWorkspace{T}
    mom::S
end

function _nuisance_fit_state(
    model::NuisanceLDS{T}, y; ux0=nothing, ux=nothing, uy=nothing
) where {T}
    joint = _joint_lds(model)
    data = Data(joint, y; ux0, ux, uy)
    tsteps = data.tsteps
    ntrials = length(tsteps)
    cov_alias = ntrials > 1 && all(==(tsteps[1]), tsteps)
    tfs = initialize_FilterSmooth(joint, tsteps; cov_alias)::TrialFilterSmooth{T}
    batched =
        _batched_ntrials(joint, ntrials) > 1 && cov_alias && isempty(joint.state_model.B0)
    pool_size = batched ? 1 : Threads.maxthreadid()
    pool = [
        SmoothWorkspace(
            T,
            joint.latent_dim,
            joint.obs_dim,
            maximum(tsteps);
            ux_dim=joint.ux_dim,
            uy_dim=joint.uy_dim,
            ntrials=i == 1 ? _batched_ntrials(joint, ntrials) : 1,
        ) for i in 1:pool_size
    ]
    suf = _initialize_td_sufficient_statistics(T, joint, tsteps)
    _td_init_const_blocks!(pool[1], joint, data)
    signal = model.signal
    suf_s = _initialize_td_sufficient_statistics(T, signal, tsteps)
    # scratch for the signal's M-step and bound; no smoothing is done in it
    sws_s = SmoothWorkspace(
        T, signal.latent_dim, signal.obs_dim, 2; ux_dim=signal.ux_dim, uy_dim=signal.uy_dim
    )
    return _NuisanceFitState{T,typeof(joint),typeof(data),Any}(
        model, joint, data, tfs, pool, suf, suf_s, sws_s, nothing
    )
end

# The joint smoother at the model's parameters, and the reduced statistics.
function _nuisance_estep!(state::_NuisanceFitState{T}) where {T}
    model = state.model
    state.joint = _joint_lds(model)
    estep!(state.joint, state.suf, state.tfs, state.data, state.pool)
    state.mom = _nuisance_moments(model, state.suf)
    _signal_statistics!(state.suf_s, model, state.suf, state.mom)
    return state
end

# The bound at the E-step's posterior: the signal's on its reduced statistics,
# plus E log p(z).
function _nuisance_bound!(state::_NuisanceFitState{T}) where {T}
    model = state.model
    compute_smooth_constants!(state.sws_s, model.signal)
    entropy = sum(fs.entropy for fs in state.tfs.FilterSmooths; init=zero(T))
    return elbo!(model.signal, state.suf_s, state.sws_s, entropy) +
           _nuisance_term(model, state.suf, state.mom)
end

# The kernel-prior emission's gauge step, on the signal block; `L` moves with it.
function _nuisance_gauge!(
    model::NuisanceLDS{T}, Tm::Union{Nothing,AbstractMatrix{T}}
) where {T}
    Tm === nothing && return nothing
    _apply_latent_gauge!(model.signal, Tm)
    model.cross .= Tm * model.cross
    return nothing
end

function _nuisance_gauge_step!(state::_NuisanceFitState{T}) where {T}
    signal = state.model.signal
    om = signal.obs_model
    om isa StructuredGaussianObservationModel || return nothing
    prior, q = om.prior, om.posterior
    (prior === nothing || q === nothing || om.gauge === :none) && return nothing
    _gauge_is_free(signal) || return nothing
    Tm = if om.gauge === :bound
        _bound_gauge(q, kernel_covariance(prior))
    else
        _moment_gauge(signal, state.suf_s)
    end
    return _nuisance_gauge!(state.model, Tm)
end

# `_start_kernel_fit!` for the signal block: the gauge of its starting latents,
# the prior's weights on the starting loading, and a first q(H).
function _nuisance_start!(state::_NuisanceFitState{T}; start_rounds::Int=30) where {T}
    signal = state.model.signal
    om = signal.obs_model
    om isa StructuredGaussianObservationModel || return nothing
    prior = om.prior
    (prior === nothing || om.posterior !== nothing) && return nothing
    k = signal.latent_dim
    _nuisance_estep!(state)
    if om.gauge !== :none && _gauge_is_free(signal)
        Tm = _moment_gauge(signal, state.suf_s)
        if Tm !== nothing
            _nuisance_gauge!(state.model, Tm)
            _nuisance_estep!(state)
        end
    end
    H = _loading_coefficients(om)
    S = H * H' ./ k
    if signal.fit_bool[7]
        prior.initialized ||
            fit_kernel_weights!(prior, S, k; max_iter=5000, rounds=start_rounds)
    else
        prior.initialized || _initialize_prior!(prior, Matrix(Symmetric(S)))
    end
    if signal.fit_bool[5]
        _update_loading!(signal, state.suf_s)
        _refresh_excess!(om)
    end
    return nothing
end

function _nuisance_mstep!(state::_NuisanceFitState{T}) where {T}
    model = state.model
    mstep!(model.signal, state.suf_s, state.sws_s)
    _nuisance_gauge_step!(state)
    _update_nuisance_cross!(model, state.suf, state.mom)
    _update_nuisance_scale!(model, state.suf, state.mom)
    _update_nuisance_noise!(model, state.suf, state.mom)
    return nothing
end

"""
    fit!(model::NuisanceLDS, y; max_iter=100, tol=1e-6, rtol=0.0, progress=true,
         start_rounds=30, ux0, ux, uy, y_test, ..., callback)

Fit the signal model of a [`NuisanceLDS`](@ref) by (variational) EM with the
nuisance block held: the joint smoother, then the signal model's own M-step on
the statistics of `y − C_n z`, then the block's `cross` and `scale` if they are
fitted. The keywords are those of the signal model's `fit!` (without
`depends_on` and the Gaussian fit's `gauge_*` options); `callback(model, iter)`
and the held-out options take the `NuisanceLDS`.

Returns the trace of the bound, which is the signal model's on those statistics
plus `E log p(z)`. It never decreases where the signal model's own does not
(see [`KernelGaussianObservationModel`](@ref) for the kernel prior's trees and
the `:moment` gauge).
"""
function fit!(
    model::NuisanceLDS{T},
    y::Observations{T};
    max_iter::Int=100,
    tol::Float64=1e-6,
    rtol::Float64=0.0,
    progress::Bool=true,
    start_rounds::Int=30,
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    y_test=nothing,
    ux0_test=nothing,
    ux_test=nothing,
    uy_test=nothing,
    test_every::Int=1,
    early_stopping::Bool=false,
    patience::Int=1,
    min_delta::Real=0.0,
    restore_best::Bool=true,
    test_kwargs::NamedTuple=NamedTuple(),
    test_diagnostics::Bool=true,
    test_callback=nothing,
    callback=nothing,
) where {T<:Real}
    monitor = _holdout_monitor(
        T,
        y_test;
        ux0_test,
        ux_test,
        uy_test,
        test_every,
        early_stopping,
        patience,
        min_delta,
        restore_best,
        test_kwargs,
        test_diagnostics,
        test_callback,
    )
    state = _nuisance_fit_state(model, y; ux0, ux, uy)
    elbos = Vector{T}(undef, max_iter)
    _nuisance_start!(state; start_rounds)
    prog = if progress
        Progress(
            max_iter;
            desc="Fitting LDS with a nuisance block...",
            barlen=50,
            showspeed=true,
        )
    else
        nothing
    end
    for iter in 1:max_iter
        _nuisance_estep!(state)
        iter == 1 && _start_covariance_priors!(model.signal, state.suf_s)
        elbos[iter] = _nuisance_bound!(state)

        _holdout_due(monitor, iter) &&
            _holdout_record!(monitor, model, iter; train_elbo=elbos[iter])
        converged = _em_converged(elbos, iter, tol, rtol)
        stop = callback !== nothing && callback(model, iter) === true
        if _holdout_stop(monitor) || converged || stop || iter == max_iter
            prog !== nothing && finish!(prog)
            resize!(elbos, iter)
            return _fit_result(monitor, elbos, model)
        end
        _nuisance_mstep!(state)
        prog !== nothing && next!(prog)
    end
    prog !== nothing && finish!(prog)
    return _fit_result(monitor, elbos, model)
end

# The held-out monitor's hooks.
function _param_snapshot(model::NuisanceLDS)
    nb = model.block
    return (
        _param_snapshot(model.signal),
        copy(model.cross),
        (nb.scale, copy(nb.Q), copy(nb.x0), copy(nb.P0), copy(nb.A), copy(nb.b)),
    )
end

function _restore_params!(model::NuisanceLDS, snap::Tuple{Any,Any,Any})
    _restore_params!(model.signal, snap[1])
    copyto!(model.cross, snap[2])
    nb = model.block
    nb.scale = snap[3][1]
    nb.Q .= snap[3][2]
    nb.x0 .= snap[3][3]
    nb.P0 .= snap[3][4]
    nb.A .= snap[3][5]
    nb.b .= snap[3][6]
    return model
end

function parameter_diagnostics(model::NuisanceLDS; posterior=nothing)
    result = parameter_diagnostics(model.signal)
    result["nuisance"] = Dict{String,Any}(
        "latents" => _nuisance_dim(model),
        "scale" => _diagnostic_finite(model.block.scale),
        "cross_norm" => _diagnostic_finite(norm(model.cross)),
    )
    return result
end

"""
    elbo(model::NuisanceLDS, y; ux0=nothing, ux=nothing, uy=nothing)

The bound `fit!` reports, at the model's parameters, on these trials.
"""
function elbo(
    model::NuisanceLDS{T}, y; ux0=nothing, ux=nothing, uy=nothing, depends_on=nothing
) where {T<:Real}
    depends_on === nothing ||
        throw(ArgumentError("`depends_on` is not supported with a nuisance block"))
    state = _nuisance_fit_state(model, y; ux0, ux, uy)
    _nuisance_estep!(state)
    _start_covariance_priors!(model.signal, state.suf_s; fit=false)
    return _nuisance_bound!(state)
end

"""
    loglikelihood(model::NuisanceLDS, y; ux0=nothing, ux=nothing, uy=nothing)

The marginal log-likelihood of the joint Gaussian LDS of `[x; z]`
([`joint_model`](@ref)) by the Kalman filter: with a kernel prior, the plug-in
score at the mean loading, as for the signal model alone.
"""
function StatsAPI.loglikelihood(
    model::NuisanceLDS{T}, y::Observations{T}; ux0=nothing, ux=nothing, uy=nothing
) where {T<:Real}
    return loglikelihood(joint_model(model), y; ux0, ux, uy)
end

"""
    smooth(model::NuisanceLDS, y; ux0=nothing, ux=nothing, uy=nothing) -> NamedTuple

The joint smoother's posterior, split: `x` and `z` (the signal's and the
nuisance's smoothed means, per trial as `smooth` of an LDS returns them),
`nuisance` (`C_n z`, the block's part of the observations, to subtract from
them), and `covariance` (the joint smoothed covariances of `[x; z]`). With a
kernel prior the smoother carries the loading's uncertainty, as in `fit!`.
"""
function smooth(
    model::NuisanceLDS{T}, y; ux0=nothing, ux=nothing, uy=nothing
) where {T<:Real}
    k = model.signal.latent_dim
    joint = _joint_lds(model)
    kwargs = ux0 === nothing ? (; ux, uy) : (; ux0, ux, uy)
    means, covariance = smooth(joint, y; kwargs...)
    Cn = model.block.C
    split(f, M::AbstractMatrix) = f(M)
    split(f, M::AbstractVector) = map(f, M)
    x = split(M -> M[1:k, :], means)
    z = split(M -> M[(k + 1):end, :], means)
    return (; x, z, nuisance=split(M -> Cn * M, z), covariance)
end
