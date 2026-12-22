#=============================================================================
Changepoint LDS

    x_1 ~ N(x0, P0)                               (N(B0 u0, P0) with ux0)
    x_t = A₁ x_{t-1} + b₁ + B₁ u_{t-1} + N(0, Q₁)            before the change
    x_t = Aⱼ x_{t-1} + bⱼ + Bⱼ u_{t-1} + N(0, Qⱼ)            from the change on
    y_t = C x_t + d + D v_t + N(0, R)

A trial starts in regime 1 and changes at most once, to one of the regimes
`2, …, K`, where it stays. The prior over the change may depend on trial-varying
inputs `uz` (`changepoint_timing.jl`). It is a discrete-time competing-risks hazard,

    P(change to j at the transition into t | none before)
        = exp(ηⱼ) / (1 + Σᵢ exp(ηᵢ)),   ηⱼ = h0ⱼ + Wⱼ uz_{t-1},

or the first passage of a diffusion with drift `v0ⱼ + Wⱼ uz` to a bound `aⱼ`, whose
time is inverse Gaussian.

The likelihood is exact (`numerics/changepoint.jl`), so `fit!` is EM without
sampling or a variational bound.

    Model:           ChangepointLDS, changepoint_lds, ChangepointHazard,
                     ChangepointDiffusion, ChangepointJump
    Fit:             fit!(cp, y; ux0, ux, uy, uz, branch, onset, ...)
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

in place of branch `j`'s own dynamics, which take over from the next bin. Without
a jump the state is continuous: the change's transition is the branch's.

`state_models` are the model's regimes, `1` first. `g` starts at zero and `V` at
the branches' `Q` (or `V`, one matrix for every branch). Each trial has at most
one such transition, so `V` has an inverse-Wishart prior with its mode at its
start and `dof` degrees of freedom (`D + 2` by default).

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

"""
    ChangepointLDS{T,S,O}

An LDS whose dynamics change at most once in each trial. A trial starts in regime
1 and may change to one of the regimes `2, …, K`, where it stays; the regimes
`2, …, K` never exchange. Every regime has its own `A`, `b`, `B` and `Q`; the
emission and the initial state are shared. Build one with
[`changepoint_lds`](@ref).

Unlike an [`SLDS`](@ref)'s, its likelihood is exact, at the cost of about `K`
Kalman passes: see [`fit!`](@ref fit!(::ChangepointLDS, ::Any)).

# Fields
- `LDSs`: one `LinearDynamicalSystem` per regime, all holding the same emission
  object.
- `hazard`: when the change happens, and to which regime: a
  [`ChangepointHazard`](@ref) or a [`ChangepointDiffusion`](@ref).
- `jump`: `nothing` for a continuous state, or a [`ChangepointJump`](@ref).
"""
mutable struct ChangepointLDS{
    T<:Real,S<:GaussianStateModel{T},O<:GaussianObservationModel{T}
}
    LDSs::Vector{LinearDynamicalSystem{T,S,O}}
    hazard::AbstractChangepointHazard{T}
    jump::Union{Nothing,ChangepointJump{T}}
end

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
"""
function changepoint_lds(
    obs_model::GaussianObservationModel{T},
    state_models::AbstractVector{<:GaussianStateModel{T}};
    hazard::Union{Nothing,AbstractChangepointHazard{T}}=nothing,
    jump::Union{Symbol,ChangepointJump{T}}=:none,
    fit_bool=nothing,
) where {T<:Real}
    K = length(state_models)
    K >= 2 || throw(ArgumentError("a changepoint LDS needs at least two regimes, got $K"))
    first_ = state_models[1]
    for sm in state_models[2:end]
        for field in (:x0, :P0, :B0, :x0_prior, :P0_prior)
            setproperty!(sm, field, deepcopy(getproperty(first_, field)))
        end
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

Check that a [`ChangepointLDS`](@ref) is one that can be fitted and scored: every
regime valid and of the same size, one shared emission object and one initial
state, a hazard and a jump of matching sizes, and none of the options that a
changepoint model does not have (`depends_on`, a gauge, kernel priors).
"""
function validate_changepoint_lds(cp::ChangepointLDS{T}) where {T<:Real}
    K = length(cp.LDSs)
    K >= 2 || throw(ArgumentError("a changepoint LDS needs at least two regimes, got $K"))
    lds1 = cp.LDSs[1]
    D, B = lds1.latent_dim, K - 1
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
        _uses_kernel_noise_or_fixed_loading(lds) && throw(
            ArgumentError(
                "kernel priors and C_fixed are not available in a changepoint LDS"
            ),
        )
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

struct _ChangepointData{T<:Real}
    data::Data{T}
    uz::Vector{Matrix{T}}
    branch::Union{Nothing,Vector{Int}}
    onset::Union{Nothing,Vector{Int}}
end

_changepoint_trials(x::AbstractArray{<:Real,3}) = [Matrix(s) for s in eachslice(x; dims=3)]
_changepoint_trials(x::AbstractMatrix) = [x]
_changepoint_trials(x) = x

function _ChangepointData(
    cp::ChangepointLDS{T},
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    uz=nothing,
    branch=nothing,
    onset=nothing,
) where {T<:Real}
    data = Data(cp.LDSs[1], y; ux0=ux0, ux=ux, uy=uy)
    inputs = _normalize_multitrial_ux(
        _changepoint_trials(uz), size(cp.hazard.W, 2), data.tsteps, T, "uz"
    )
    K, ntrials = length(cp.LDSs), length(data.tsteps)
    br = if branch === nothing
        nothing
    else
        b = branch isa Integer ? [Int(branch)] : collect(Int, branch)
        length(b) == ntrials ||
            throw(DimensionMismatchError("branch (one per trial)", ntrials, length(b)))
        all(v -> v == 0 || 2 <= v <= K, b) || throw(
            ArgumentError(
                "branch must be the regime a trial can change to (2 to $K), or 0 when it " *
                "is not known",
            ),
        )
        b
    end
    from = if onset === nothing
        nothing
    else
        o = onset isa Integer ? fill(Int(onset), ntrials) : collect(Int, onset)
        length(o) == ntrials ||
            throw(DimensionMismatchError("onset (one per trial)", ntrials, length(o)))
        all(>=(1), o) || throw(ArgumentError("onset must be a bin, 1 or later"))
        o
    end
    _validate_hazard_inputs(cp.hazard, inputs, data.tsteps, from)
    return _ChangepointData{T}(data, inputs, br, from)
end

#= Trials in chunks of one length each. The chunks are a function of the trials'
lengths alone, so a fit does not depend on the number of threads. Each chunk
repeats some `O(D³)` work, so they are not made small. =#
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
        om.C' * RiC,
        lds1.state_model.P0,
        tmax;
        entry=entry,
    )
end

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
        logp[:, :, i], logp0[i] = _changepoint_logpriors(
            cp.hazard, d.uz[n], Tn, _branch_of(d.branch, n), _onset_of(d.onset, n)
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

#= The statistics of an E-step, summed over trials: each regime's transitions
(regressors `[x_{t-1}; 1; u_{t-1}]`), the emission (`[x_t; 1; v_t]`), the initial
state and the jumps. `init` and `emission` read the shared parts. =#
struct _ChangepointStats{T<:Real}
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

function _add_stats!(a::_ChangepointStats, b::_ChangepointStats)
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

#= The E-step over every trial: the statistics (unless `stats = false`), and what
`keep(trial, post, i)` takes from each trial's posterior. =#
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

function _changepoint_sufficient!(
    suf::SufficientStatistics{T}, st::_ChangepointStats{T}, k::Int
) where {T<:Real}
    suf.dyn_n = st.dyn_n[k]
    copyto!(suf.dyn_xy, st.dyn_xy[k])
    suf.dyn_xx[] = pd_gram(copy(st.dyn_xx[k]); name="regime $k's dynamics Gram [x b ux]")
    suf.dyn_yy[] = pd_gram(copy(st.dyn_yy[k]); name="regime $k's dynamics scatter")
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

#= The M-step: each regime's `[A b B]` and `Q`, the shared emission and initial
state, by the LDS's own updates on the statistics; the jump; the hazard. A regime
with less than `D + 1` transitions of weight keeps its dynamics, which its
statistics do not determine. =#
function _changepoint_mstep!(
    cp::ChangepointLDS{T},
    st::_ChangepointStats{T},
    d::_ChangepointData{T},
    w,
    w0,
    suf::SufficientStatistics{T},
    sws::SmoothWorkspace{T},
) where {T<:Real}
    lds1 = cp.LDSs[1]
    for k in eachindex(cp.LDSs)
        starved = st.dyn_n[k] < lds1.latent_dim + 1
        starved && k > 1 && continue
        _changepoint_sufficient!(suf, st, k)
        if !starved
            update_A_b!(cp.LDSs[k], suf, sws)
            update_Q!(cp.LDSs[k], suf, sws)
        end
        k == 1 || continue
        update_initial_state_mean!(lds1, suf)
        update_initial_state_covariance!(lds1, suf, sws)
        update_C_d!(lds1, suf, sws)
        update_R!(lds1, suf, sws)
    end
    for lds in cp.LDSs[2:end], field in (:x0, :P0, :B0)
        copyto!(getproperty(lds.state_model, field), getproperty(lds1.state_model, field))
    end
    cp.jump === nothing || _changepoint_jump_mstep!(cp.jump, st)
    _changepoint_hazard_mstep!(cp.hazard, d.uz, d.branch, d.onset, w, w0)
    return cp
end

"""
    _changepoint_logprior(cp) -> T

The log density of the parameters' priors (each up to a constant): the regimes'
dynamics, the shared emission and initial state once, the change's prior and the
jump's covariances.
"""
function _changepoint_logprior(cp::ChangepointLDS{T}) where {T<:Real}
    lds1 = cp.LDSs[1]
    tied = _resolve_tied_params(lds1.state_model, lds1.obs_model, (:C, :d, :D, :R))
    cell_slot = [[1] for _ in 1:last(last(_obs_slot_ordinals(lds1.obs_model)))]
    total = _slds_units_prior_logdensity(cp.LDSs, cell_slot, length(cp.LDSs), tied, T)
    total += _hazard_logprior(cp.hazard)
    if cp.jump !== nothing
        total += sum(iw_logprior_term(V, p) for (V, p) in zip(cp.jump.V, cp.jump.V_prior))
    end
    return total
end

# ----------------------------------------------------------------------------
# Fit
# ----------------------------------------------------------------------------

function _param_snapshot(cp::ChangepointLDS)
    return ([_param_snapshot(l) for l in cp.LDSs], deepcopy(cp.hazard), deepcopy(cp.jump))
end

function _restore_params!(cp::ChangepointLDS, snap::Tuple)
    foreach(_restore_params!, cp.LDSs, snap[1])
    _copy_model!(cp.hazard, snap[2])
    cp.jump === nothing || _copy_model!(cp.jump, snap[3])
    return cp
end

_diagnostic_ldss(cp::ChangepointLDS) = cp.LDSs

"""
    fit!(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset, max_iter=100,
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
- `branch`: per trial, the regime (`2` to `K`) it changes to if it changes, or `0`
  when that is not known. `nothing` (the default) leaves every trial free.
- `onset`: per trial (or one for all), the bin from which the trial can change: the
  earliest change is the transition `onset → onset + 1`, and a diffusion starts at
  `onset`. The first bin by default.

`tol` (nats) and `rtol` stop the fit as they do for a `LinearDynamicalSystem`.
With `y_test` (and `ux0_test`, `ux_test`, `uy_test`, `uz_test`, `branch_test`,
`onset_test`) the held-out trials are scored every `test_every` iterations and a
[`FitTrace`](@ref) is returned; `early_stopping`, `patience`, `min_delta` and
`restore_best` are as there. The result does not depend on the number of threads.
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
    max_iter::Int=100,
    tol::Real=1e-6,
    rtol::Real=0.0,
    progress::Bool=true,
    y_test=nothing,
    ux0_test=nothing,
    ux_test=nothing,
    uy_test=nothing,
    uz_test=nothing,
    branch_test=nothing,
    onset_test=nothing,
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
    validate_changepoint_lds(cp)
    d = _ChangepointData(cp, y; ux0=ux0, ux=ux, uy=uy, uz=uz, branch=branch, onset=onset)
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
            (; uz=uz_test, branch=branch_test, onset=onset_test), test_kwargs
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
    suf = _initialize_td_sufficient_statistics(T, lds1, d.data.tsteps)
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
    for iter in 1:max_iter
        st = _changepoint_estep(cp, d, keep)
        push!(trace, sum(loglik) + _changepoint_logprior(cp))
        _holdout_due(monitor, iter) &&
            _holdout_record!(monitor, cp, iter; train_elbo=trace[iter])
        # The returned parameters are always the last scored ones.
        if _holdout_stop(monitor) ||
            iter == max_iter ||
            _em_converged(trace, iter, tol, rtol)
            break
        end
        _changepoint_mstep!(cp, st, d, w, w0, suf, sws)
        prog === nothing || next!(prog)
    end
    prog === nothing || finish!(prog)
    return _fit_result(monitor, trace, cp)
end

# ----------------------------------------------------------------------------
# Scores and the posterior
# ----------------------------------------------------------------------------

"""
    trial_elbos(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset) -> Vector

Each trial's exact log-likelihood `log p(y)`, summed over every time and branch of
its change. With a known `branch` it is the likelihood given that branch.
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
)
    validate_changepoint_lds(cp)
    d = _ChangepointData(cp, y; ux0=ux0, ux=ux, uy=uy, uz=uz, branch=branch, onset=onset)
    return _changepoint_trial_logliks(cp, d)
end

"""
    loglikelihood(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset)

The exact log-likelihood of the trials, without the parameters' priors.
"""
StatsAPI.loglikelihood(cp::ChangepointLDS, y; kwargs...) =
    sum(trial_elbos(cp, y; kwargs...))

"""
    elbo(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset)

What [`fit!`](@ref fit!(::ChangepointLDS, ::Any)) maximizes: the exact
log-likelihood plus the log-prior of the parameters. The bound is tight.
"""
function elbo(cp::ChangepointLDS, y; depends_on=nothing, kwargs...)
    depends_on === nothing ||
        throw(ArgumentError("depends_on is not available in a changepoint LDS"))
    return loglikelihood(cp, y; kwargs...) + _changepoint_logprior(cp)
end

"""
    smooth(cp::ChangepointLDS, y; ux0, ux, uy, uz, branch, onset, return_cov=false)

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
    return_cov::Bool=false,
) where {T<:Real}
    validate_changepoint_lds(cp)
    d = _ChangepointData(cp, y; ux0=ux0, ux=ux, uy=uy, uz=uz, branch=branch, onset=onset)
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
            cov = copy(post.xx)          # one trial per chunk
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
    rand([rng,] cp::ChangepointLDS, tsteps; ux0, ux, uy, uz, branch, onset)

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
) where {T<:Real}
    validate_changepoint_lds(cp)
    lds1 = cp.LDSs[1]
    om, sm1 = lds1.obs_model, lds1.state_model
    D, K = lds1.latent_dim, length(cp.LDSs)
    blank = [zeros(T, lds1.obs_dim, Int(n)) for n in tsteps]
    d = _ChangepointData(
        cp, blank; ux0=ux0, ux=ux, uy=uy, uz=uz, branch=branch, onset=onset
    )
    draw(S) = cholesky(Symmetric(Matrix(S))).L * randn(rng, T, size(S, 1))
    zs, xs, ys = Vector{Int}[], Matrix{T}[], Matrix{T}[]
    for (n, len) in enumerate(Int.(tsteps))
        logp, _ = _changepoint_logpriors(
            cp.hazard, d.uz[n], len, _branch_of(d.branch, n), _onset_of(d.onset, n)
        )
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
