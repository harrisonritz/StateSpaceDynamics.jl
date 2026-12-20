#=============================================================================
Group priors across fits (docs/dev/group-priors/PLAN.md §3, S3): what one fit's
data say about the coefficients of a transition matrix's structured mean, for
a group model.

A [`KernelMNPrior`](@ref) puts `vec A ~ N(F θ, V ⊗ U)` on the transition
matrix, `F` the mean's design (`vec I` for `m`, one column per coefficient of
an `MNMeanBasis`) and `θ = [m; β]`. A group model pools `θ` across subjects; a
subject contributes the Laplace approximation of `θ`'s likelihood with `A`'s
deviation `E = A − Fθ` integrated and the other blocks `ψ` (`b`, `B`, `Q`,
`x0` or `B0`, `P0`; flat priors) profiled:

    f(A, ψ) = −log p(y | A, ψ) + ½ (vec A − F θ̃)' Π (vec A − F θ̃),   Π = V⁻¹ ⊗ U⁻¹
    (Â*, ψ*) = argmin f                         (the polish: trust-region Newton)
    K        = the observed information of vec A at (Â*, ψ*), ψ profiled
    a = F'Π vec(Â* − F θ̃),   I = F'ΠF − F'Π (K + Π)⁻¹ ΠF,   r = I θ̃ + a

`(K + Π)⁻¹ ΠF` is the `A` block of the solution of the joint system
`(H + Π_joint) X = [ΠF; 0]` over every block, `H` the observed information
(`observed_information_mul`), which is what profiling `ψ` means. `Π` is applied
as `X ↦ U⁻¹ X V⁻¹` and never formed.

The solves are preconditioned by the complete-data precision of the blocks (the
curvature of the expected complete-data log-likelihood, plus `Π`), which is
inverted exactly block by block: `[A b B]` by eliminating `[b B]` and two
generalized eigendecompositions, `Q`, `x0`/`B0` and `P0` in closed form.
=============================================================================#

# ----------------------------------------------------------------------------
# The mean's design
# ----------------------------------------------------------------------------

"""
    mean_design(kp::KernelMNPrior) -> (; F, names)

The design of a [`KernelMNPrior`](@ref)'s mean in the latents' coordinates:
`vec(E[A]) = F θ`, `F` (`k² × d`, columns of `vec` in column-major order) and
`θ = [m; β]` named by `names`. With `mean = :identity` the first column is
`vec I`, named `"m"`; with a mean basis ([`MNMeanBasis`](@ref)) each
coefficient `p` then has the column `vec(Σ_{c: coef[c] = p} a_c b_c')`, with
`a_c`, `b_c` its terms seen in the latents (`P l_c` and `H' r_c` through a
learned loading `H`, at the prior's latent ridge; as given with a fixed basis).
The columns move with the latents (`x → T x` takes `F`'s matrices `M` to
`T M T⁻¹`), so `θ` means the same in every gauge.
"""
function mean_design(kp::KernelMNPrior{T}) where {T<:Real}
    k = _mn_dim(kp)
    mb = kp.mean_basis
    identity = kp.mean === :identity
    (mb === nothing && !identity) && throw(
        ArgumentError(
            "the prior's mean is zero (`mean = :zero`) and it has no mean basis: " *
            "it has no coefficients",
        ),
    )
    columns = Vector{Vector{T}}()
    names = String[]
    if identity
        push!(columns, vec(Matrix{T}(I, k, k)))
        push!(names, "m")
    end
    if mb !== nothing
        a, b = _mean_columns(kp)
        for p in 1:_mean_count(mb)
            cols = findall(==(p), mb.coef)
            push!(columns, vec(a[:, cols] * b[:, cols]'))
            push!(names, mb.names[p])
        end
    end
    return (; F=reduce(hcat, columns), names)
end

# θ̃ by default: the prior's own `[m; β]` (the mean of q(β)).
function _mean_centre(kp::KernelMNPrior{T}) where {T<:Real}
    centre = kp.mean === :identity ? T[kp.m] : T[]
    kp.mean_basis === nothing || append!(centre, kp.mean_basis.mean)
    return centre
end

# ----------------------------------------------------------------------------
# The objective
# ----------------------------------------------------------------------------

#= `F`, the prior's precision factors `U⁻¹`, `V⁻¹` and the centre `M =
reshape(F θ̃)`: what the objective adds to the NLL; and the blocks held at
their values (`held`: not profiled, the summary conditional on them). =#
struct _MeanPrior{T<:Real}
    F::Matrix{T}
    Ui::Matrix{T}
    Vi::Matrix{T}
    M::Matrix{T}
    held::Vector{Symbol}
end

# The blocks that may be held: `b` and `B` are always profiled (they enter the
# closed-form update of `A`).
const _HOLDABLE = (:Q, :x0, :B0, :P0)
const _NUISANCE = (:b, :B, :Q, :x0, :B0, :P0)
#= The default: every block but `P0`. With a flat prior `P0`'s maximiser needs
more trials than its `k(k + 1)/2` free entries, which no realistic fit has
(560 trials against 2080 entries at `k = 64`), and holding it changed the
information for `A` by a few percent in the prototype. =#
const _DEFAULT_NUISANCE = (:b, :B, :Q, :x0, :B0)

function _held_blocks(nuisance)
    names = Tuple(Symbol(b) for b in nuisance)
    for b in names
        b in _NUISANCE || throw(
            ArgumentError("unknown nuisance block :$b; they are $(join(_NUISANCE, ", "))"),
        )
    end
    (:b in names && :B in names) ||
        throw(ArgumentError("b and B are always profiled: nuisance must name :b and :B"))
    return Symbol[b for b in _HOLDABLE if !(b in names)]
end

function _MeanPrior(
    F::AbstractMatrix,
    U::AbstractMatrix,
    V::AbstractMatrix,
    θ::AbstractVector;
    nuisance=_DEFAULT_NUISANCE,
)
    T = promote_type(eltype(F), eltype(U), eltype(V), eltype(θ))
    k = size(U, 1)
    size(U) == (k, k) && size(V) == (k, k) ||
        throw(DimensionMismatch("U and V must be k × k; got $(size(U)) and $(size(V))"))
    size(F, 1) == k * k ||
        throw(DimensionMismatch("F must have k² = $(k * k) rows; got $(size(F, 1))"))
    length(θ) == size(F, 2) ||
        throw(DimensionMismatch("the centre needs $(size(F, 2)) entries; got $(length(θ))"))
    all(isfinite, θ) || throw(ArgumentError("the centre must be finite"))
    Fm = Matrix{T}(F)
    Ui, Vi = _symmetric_inverse(Matrix{T}(U)), _symmetric_inverse(Matrix{T}(V))
    M = reshape(Fm * Vector{T}(θ), k, k)
    return _MeanPrior{T}(Fm, Ui, Vi, M, _held_blocks(nuisance))
end

# A direction with the held blocks zeroed.
function _mask(p::_MeanPrior, v::NamedTuple)
    isempty(p.held) && return v
    return NamedTuple{keys(v)}(Tuple(b in p.held ? zero(v[b]) : v[b] for b in keys(v)))
end

_apply_Π(p::_MeanPrior, X::AbstractMatrix) = p.Ui * X * p.Vi

# `f = NLL + ½ ⟨A − M, Π(A − M)⟩`, constants dropped.
function _mean_objective(cache::MarginalCache, p::_MeanPrior)
    D = cache.lds.state_model.A .- p.M
    return marginal_nll(cache) + dot(D, _apply_Π(p, D)) / 2
end

# ∇f: minus the score, plus `Π(A − M)` on `A`.
function _mean_gradient(cache::MarginalCache, p::_MeanPrior)
    score = marginal_score(cache)
    g = map(x -> -x, score)
    return _mask(p, merge(g, (A=g.A .+ _apply_Π(p, cache.lds.state_model.A .- p.M),)))
end

#= The Hessian of `f` along each direction: the observed information plus `Π` on
`A`. The one place the information operator is called; it runs the directions
on Julia's threads. =#
function _mean_hessian_mul(cache::MarginalCache, p::_MeanPrior, directions::AbstractVector)
    # The exact operator (the tangent smoother), one task per direction.
    out = observed_information_mul(cache, collect(directions))
    return [
        _mask(p, merge(h, (A=h.A .+ _apply_Π(p, v.A),))) for (h, v) in zip(out, directions)
    ]
end

# ----------------------------------------------------------------------------
# The preconditioner: the complete-data precision of the blocks
# ----------------------------------------------------------------------------

#= The complete-data precision at the cache's point, block-diagonal across
`[A b B]`, `Q`, `x0`/`B0` and `P0`, with `Π` on `A`. Holds what applying it and
its inverse need: `Ω = Q⁻¹`, `Szz` with `Sxx_c`'s factors, the generalized
eigenvectors `Y`, `Z` and values `α`, `β` of `(U⁻¹, Ω)` and `(V⁻¹, Sxx_c)`, the
counts `N` (transitions) and `n` (trials), `Σ u0 u0'`. =#
struct _CompletePrecision{T<:Real}
    k::Int
    Q::Matrix{T}
    Ω::Matrix{T}
    P0::Matrix{T}
    P0i::Matrix{T}
    Szz::Matrix{T}
    Srr_F::Union{Cholesky{T,Matrix{T}},Nothing}
    Srr_pinv::Matrix{T}
    Sxr::Matrix{T}
    Y::Matrix{T}
    α::Vector{T}
    Z::Matrix{T}
    β::Vector{T}
    N::T
    n::T
    Su0::Matrix{T}
    Su0_pinv::Matrix{T}
    Ui::Matrix{T}
    Vi::Matrix{T}
end

# The moments the score is linear in, summed over the trials.
function _total_moments(cache::MarginalCache)
    sums = IdDict{Any,Any}()
    total = _trial_moments(cache, 1, sums)
    for n in 2:length(cache.data.tsteps)
        total = _add_moments(total, _trial_moments(cache, n, sums))
    end
    return total
end

# A symmetric positive definite matrix, nudged by a relative jitter when it is
# only semidefinite (a regressor without variance).
function _jittered_cholesky(S::AbstractMatrix{T}) where {T<:Real}
    Ss = Symmetric(Matrix{T}(S))
    F = cholesky(Ss; check=false)
    issuccess(F) && return F
    scale = max(maximum(abs, diag(Ss)), floatmin(T))
    return cholesky(Symmetric(Matrix(Ss) + sqrt(eps(T)) * scale * I))
end

function _complete_precision(
    cache::MarginalCache{T}, p::_MeanPrior{T}, s::_ScoreMoments{T}=_total_moments(cache)
) where {T<:Real}
    sm = cache.lds.state_model
    k = size(sm.A, 1)
    Q = _sym_part(Matrix{T}(sm.Q))
    Ω = _symmetric_inverse(Q)
    P0 = _sym_part(Matrix{T}(sm.P0))
    P0i = _symmetric_inverse(P0)
    Szz = _sym_part(s.Szz)
    x, rest = 1:k, (k + 1):size(Szz, 1)
    Srr = Szz[rest, rest]
    Sxr = Szz[x, rest]
    Srr_F = cholesky(Symmetric(Srr); check=false)
    if issuccess(Srr_F)
        Srr_pinv = zeros(T, 0, 0)
        Sxx_c = Szz[x, x] .- Sxr * (Srr_F \ Sxr')
    else
        Srr_F = nothing
        Srr_pinv = pinv(Srr)
        Sxx_c = Szz[x, x] .- Sxr * Srr_pinv * Sxr'
    end
    Sxx_c = _sym_part(Sxx_c)
    Sxx_c = Matrix(_jittered_cholesky(Sxx_c))
    # U⁻¹ y = α Ω y with Y'ΩY = I, and V⁻¹ z = β Sxx_c z with Z'Sxx_c Z = I
    gu = eigen(Symmetric(p.Ui), Symmetric(Ω))
    gv = eigen(Symmetric(p.Vi), Symmetric(Sxx_c))
    u0 = cache.data.ux0
    Su0 = size(u0, 1) == 0 ? zeros(T, 0, 0) : _sym_part(u0 * u0')
    return _CompletePrecision{T}(
        k,
        Q,
        Ω,
        P0,
        P0i,
        Szz,
        Srr_F,
        Srr_pinv,
        Sxr,
        gu.vectors,
        gu.values,
        gv.vectors,
        gv.values,
        s.N,
        s.n,
        Su0,
        size(Su0, 1) == 0 ? Su0 : pinv(Su0),
        p.Ui,
        p.Vi,
    )
end

# `[A b B]` stacked, and back.
function _stack_W(v::NamedTuple)
    parts = Any[v.A, reshape(v.b, :, 1)]
    haskey(v, :B) && push!(parts, v.B)
    return reduce(hcat, parts)
end

function _unstack_W(v::NamedTuple, W::AbstractMatrix, k::Int)
    out = merge(v, (A=Matrix(W[:, 1:k]), b=Vector(W[:, k + 1])))
    haskey(v, :B) && (out = merge(out, (B=Matrix(W[:, (k + 2):end]),)))
    return out
end

# The complete-data precision applied to a direction.
function _precision_apply(P::_CompletePrecision{T}, v::NamedTuple) where {T<:Real}
    k = P.k
    W = _stack_W(v)
    GW = P.Ω * W * P.Szz
    GW[:, 1:k] .+= P.Ui * v.A * P.Vi
    out = _unstack_W(v, GW, k)
    out = merge(out, (Q=_sym_part((P.N / 2) .* (P.Ω * v.Q * P.Ω)),))
    haskey(v, :x0) && (out = merge(out, (x0=P.n .* (P.P0i * v.x0),)))
    haskey(v, :B0) && (out = merge(out, (B0=P.P0i * v.B0 * P.Su0,)))
    return merge(out, (P0=_sym_part((P.n / 2) .* (P.P0i * v.P0 * P.P0i)),))
end

_srr_solve(P::_CompletePrecision, X) = P.Srr_F === nothing ? X * P.Srr_pinv : X / P.Srr_F

# Its inverse, block by block.
function _precondition(P::_CompletePrecision{T}, g::NamedTuple) where {T<:Real}
    k = P.k
    G = _stack_W(g)
    GA, GR = G[:, 1:k], G[:, (k + 1):end]
    # Ω A Sxx_c + U⁻¹ A V⁻¹ = G_A − G_R Srr⁻¹ Srx, then R = (Q G_R − A Sxr) Srr⁻¹
    rhs = GA .- _srr_solve(P, GR) * P.Sxr'
    X̃ = (P.Y' * rhs * P.Z) ./ (one(T) .+ P.α .* P.β')
    A = P.Y * X̃ * P.Z'
    R = _srr_solve(P, P.Q * GR .- A * P.Sxr)
    out = _unstack_W(g, hcat(A, R), k)
    out = merge(out, (Q=_sym_part((2 / P.N) .* (P.Q * g.Q * P.Q)),))
    haskey(g, :x0) && (out = merge(out, (x0=(P.P0 * g.x0) ./ P.n,)))
    haskey(g, :B0) && (out = merge(out, (B0=P.P0 * g.B0 * P.Su0_pinv,)))
    return merge(out, (P0=_sym_part((2 / P.n) .* (P.P0 * g.P0 * P.P0)),))
end

# ----------------------------------------------------------------------------
# Flat directions
# ----------------------------------------------------------------------------

_flat(v::NamedTuple) = _flatten_direction(v)
_dot(a::NamedTuple, b::NamedTuple) = dot(_flat(a), _flat(b))
_axpy(α::Real, x::NamedTuple, y::NamedTuple) = map((a, b) -> b .+ α .* a, x, y)
_scale(α::Real, x::NamedTuple) = map(a -> α .* a, x)

# Q and P0 positive definite, the other blocks finite.
function _admissible(θ::NamedTuple)
    all(x -> all(isfinite, x), values(θ)) || return false
    for b in (:Q, :P0)
        haskey(θ, b) || continue
        isposdef(Symmetric(θ[b])) || return false
    end
    return true
end

# ----------------------------------------------------------------------------
# The polish: trust-region Newton with Steihaug–Toint conjugate gradients
# ----------------------------------------------------------------------------

#= Minimise the quadratic model `gᵀs + ½ sᵀHs` within `‖s‖_M ≤ Δ`, `M` the
preconditioner's precision, by preconditioned CG (Steihaug–Toint). Returns the
step, its predicted decrease, whether it reached the boundary and the
iterations. The `M`-norms come from recurrences, without applying `M`. =#
function _steihaug(
    cache::MarginalCache{T},
    p::_MeanPrior{T},
    P::_CompletePrecision{T},
    g::NamedTuple,
    Δ::T;
    tol::T,
    maxiter::Int,
) where {T<:Real}
    s = map(zero, g)
    r = g
    y = _mask(p, _precondition(P, r))
    d = _scale(-one(T), y)
    ry = _dot(r, y)
    ss, sd, dd = zero(T), zero(T), ry       # ‖s‖²_M, sᵀM d, ‖d‖²_M
    stop = tol * sqrt(max(ry, zero(T)))
    iters, boundary = 0, false
    for _ in 1:maxiter
        iters += 1
        Hd = only(_mean_hessian_mul(cache, p, [d]))
        dHd = _dot(d, Hd)
        # τ ≥ 0 with ‖s + τ d‖_M = Δ
        to_edge() = (-sd + sqrt(max(sd^2 + dd * (Δ^2 - ss), zero(T)))) / dd
        if dHd <= 0
            s = _axpy(to_edge(), d, s)
            boundary = true
            break
        end
        α = ry / dHd
        ss_next = ss + 2α * sd + α^2 * dd
        if ss_next >= Δ^2
            s = _axpy(to_edge(), d, s)
            boundary = true
            break
        end
        s = _axpy(α, d, s)
        r = _axpy(α, Hd, r)
        y = _mask(p, _precondition(P, r))
        ry_next = _dot(r, y)
        ss = ss_next
        sqrt(max(ry_next, zero(T))) <= stop && break
        βcg = ry_next / ry
        sd = βcg * (sd + α * dd)
        dd = ry_next + βcg^2 * dd
        d = _axpy(βcg, d, _scale(-one(T), y))
        ry = ry_next
    end
    Hs = only(_mean_hessian_mul(cache, p, [s]))
    predicted = -(_dot(g, s) + _dot(s, Hs) / 2)
    return s, predicted, boundary, iters
end

#= One ECM step on `f` from the cache's point: with the exact posterior of the
latents, `[A b B]` maximises the expected complete-data log-likelihood plus the
prior on `A` given `Q` (the preconditioner's solve of
`Ω W Szz + [Π(A − M), 0] = Ω Sxz`), then `Q`, the initial mean (`x0`, or `B0`
by regression on `ux0`) and `P0` their maximisers given the rest. Each keeps
`Q` and `P0` positive definite, and `f` cannot increase. =#
function _mean_em_step(cache::MarginalCache{T}, p::_MeanPrior{T}) where {T<:Real}
    sm = cache.lds.state_model
    k = size(sm.A, 1)
    s = _total_moments(cache)
    P = _complete_precision(cache, p, s)
    θ = _parameter_values(cache)
    G = P.Ω * s.Sxz
    G[:, 1:k] .+= p.Ui * p.M * p.Vi
    rhs = _unstack_W(map(zero, θ), G, k)
    W = _stack_W(_precondition(P, rhs))
    S = s.Sxx .- W * s.Sxz' .- s.Sxz * W' .+ W * s.Szz * W'
    next = _unstack_W(θ, W, k)
    next = merge(next, (Q=_sym_part(S ./ s.N),))
    if haskey(θ, :x0)
        r̄ = s.r1 ./ s.n
        next = merge(
            next, (x0=θ.x0 .+ r̄, P0=_sym_part((s.S0 .- s.n .* (r̄ * r̄')) ./ s.n))
        )
    else
        shift = s.r1u * P.Su0_pinv
        next = merge(
            next, (B0=θ.B0 .+ shift, P0=_sym_part((s.S0 .- shift * s.r1u') ./ s.n))
        )
    end
    # held blocks keep their values
    return NamedTuple{keys(next)}(Tuple(b in p.held ? θ[b] : next[b] for b in keys(next)))
end

const _PolishStep{T} = NamedTuple{
    (:kind, :objective, :gradient, :radius, :cg, :accepted),Tuple{Symbol,T,T,T,Int,Bool}
}

#= Minimise `f` from the cache's point: up to `em` ECM steps (monotone, robust
far from the mode, where the covariances make `f` far from quadratic), then up to
`steps` trust-region Newton steps (Steihaug–Toint, preconditioned by the
complete-data precision), an ECM step standing in for each Newton step the
trust region rejects. Each accepted step rebuilds the cache (one E-step).
Stops at an interior Newton step whose decrement `√(gᵀH⁻¹g)` (from its
predicted decrease) is below `gtol`, or once no decrease can be measured. The
ECM warm-up stops early once the preconditioned gradient norm `√(gᵀM⁻¹g)` is
below `gtol` or a step gains nothing.
Returns the final cache and a trace: per step its kind (`:em`, `:newton`,
`:final`), the objective and gradient norm before it, the radius, the CG
iterations and whether it was taken. =#
function _mean_polish(
    cache::MarginalCache{T},
    p::_MeanPrior{T};
    steps::Int,
    gtol::Real,
    em::Int=10,
    cg_maxiter::Int=200,
) where {T<:Real}
    trace = _PolishStep{T}[]
    f = _mean_objective(cache, p)
    function measure(c)
        g = _mean_gradient(c, p)
        P = _complete_precision(c, p)
        return g, P, sqrt(max(_dot(g, _mask(p, _precondition(P, g))), zero(T)))
    end
    g, P, gnorm = measure(cache)
    function em_step!(Δ)
        θ = _mean_em_step(cache, p)
        _admissible(θ) || return false
        trial = _recache(cache, θ)
        f_trial = _mean_objective(trial, p)
        taken = isfinite(f_trial) && f_trial <= f
        push!(
            trace, (; kind=:em, objective=f, gradient=gnorm, radius=Δ, cg=0, accepted=taken)
        )
        if taken
            cache, f = trial, f_trial
            g, P, gnorm = measure(cache)
        end
        return taken
    end
    Δ = T(2) * max(gnorm, sqrt(eps(T)))
    for _ in 1:em
        gnorm <= gtol && break
        before = f
        em_step!(Δ) || break
        before - f <= sqrt(eps(T)) * (1 + abs(f)) && break
    end
    Δ = T(2) * max(gnorm, sqrt(eps(T)))
    floor = 16 * eps(T)
    for _ in 1:steps
        # the inner tolerance tightens as the gradient falls (a forcing term)
        η = min(T(0.1), sqrt(gnorm))
        s, predicted, boundary, iters = _steihaug(
            cache, p, P, g, Δ; tol=η, maxiter=cg_maxiter
        )
        # at the mode to round-off: no step can be measured
        predicted <= floor * (1 + abs(f)) && break
        # converged: an interior Newton step whose decrement √(2 × predicted
        # decrease) is below `gtol`, taken below if it lowers `f`
        converged = !boundary && sqrt(2predicted) <= gtol
        θ = _step_parameters(_parameter_values(cache), s, one(T))
        snorm = sqrt(max(_dot(s, _precision_apply(P, s)), zero(T)))
        trial = (_admissible(θ) && predicted > 0) ? _recache(cache, θ) : nothing
        f_trial = trial === nothing ? T(Inf) : _mean_objective(trial, p)
        ρ = (f - f_trial) / predicted
        accepted = isfinite(f_trial) && ρ > T(1e-4)
        push!(
            trace,
            (; kind=:newton, objective=f, gradient=gnorm, radius=Δ, cg=iters, accepted),
        )
        if !accepted || ρ < T(0.25)
            Δ = snorm / 4
        elseif ρ > T(0.75) && boundary
            Δ = 2Δ
        end
        if accepted
            cache, f = trial, f_trial
            g, P, gnorm = measure(cache)
        else
            converged && break
            em_step!(Δ) || break
        end
        converged && break
    end
    push!(
        trace, (; kind=:final, objective=f, gradient=gnorm, radius=Δ, cg=0, accepted=true)
    )
    return cache, trace
end

# ----------------------------------------------------------------------------
# The summary
# ----------------------------------------------------------------------------

#= Preconditioned CG for `(H + Π_joint) X = B`, the columns run in lockstep (one
batched Hessian product per iteration over the columns still running). Each
column stops at a preconditioned residual below `rtol` of its start. Returns
the solutions, the iterations and the final relative residuals. =#
function _mean_solve(
    cache::MarginalCache{T},
    p::_MeanPrior{T},
    P::_CompletePrecision{T},
    B::Vector{<:NamedTuple};
    rtol::Real,
    maxiter::Int,
) where {T<:Real}
    ncol = length(B)
    X = [map(zero, b) for b in B]
    R = copy(B)
    Y = [_mask(p, _precondition(P, r)) for r in R]
    D = copy(Y)
    ry = [_dot(r, y) for (r, y) in zip(R, Y)]
    start = sqrt.(max.(ry, zero(T)))
    iters = zeros(Int, ncol)
    residual = ones(T, ncol)
    running = [start[j] > 0 for j in 1:ncol]
    for j in 1:ncol
        running[j] || (residual[j] = zero(T))
    end
    for _ in 1:maxiter
        active = findall(running)
        isempty(active) && break
        HD = _mean_hessian_mul(cache, p, D[active])
        for (i, j) in enumerate(active)
            iters[j] += 1
            dHd = _dot(D[j], HD[i])
            if !(dHd > 0)
                running[j] = false
                continue
            end
            α = ry[j] / dHd
            X[j] = _axpy(α, D[j], X[j])
            R[j] = _axpy(-α, HD[i], R[j])
            Y[j] = _mask(p, _precondition(P, R[j]))
            ry_next = _dot(R[j], Y[j])
            residual[j] = sqrt(max(ry_next, zero(T))) / start[j]
            if residual[j] <= rtol
                running[j] = false
                continue
            end
            D[j] = _axpy(ry_next / ry[j], D[j], Y[j])
            ry[j] = ry_next
        end
    end
    return X, iters, residual
end

# Project a symmetric `I` onto the PSD cone, dropping `a`'s components on the
# eigenvectors whose eigenvalues were negative. Returns `I`, `a` and those values.
function _psd_project(I::AbstractMatrix{T}, a::AbstractVector{T}) where {T<:Real}
    values, vectors = eigen(Symmetric(_sym_part(I)))
    negative = values .< 0
    any(negative) || return _sym_part(I), Vector{T}(a), T[]
    kept = vectors[:, .!negative]
    I_psd = _sym_part(kept * Diagonal(values[.!negative]) * kept')
    dropped = vectors[:, negative]
    a_psd = a .- dropped * (dropped' * a)
    return I_psd, a_psd, values[negative]
end

"""
    MeanSummary{T}

What one fit's data say about the coefficients `θ = [m; β]` of its transition
matrix's structured mean, for a group model (docs/dev/group-priors/PLAN.md
§3): the score and the information of the Laplace approximation of `θ`'s
likelihood at the centre `θ̃`, with `A`'s deviation from its mean integrated
and the other blocks of the state model profiled. Built by
[`mean_summary`](@ref).

# Fields
- `names`: one per coefficient (`"m"` first with `mean = :identity`).
- `theta`: the centre `θ̃` at which the summary was taken.
- `score`, `information`: `a = F'Π vec(Â* − F θ̃)` and
  `I = F'ΠF − F'Π (K + Π)⁻¹ ΠF`, `I` projected onto the positive semidefinite
  cone (see `diagnostics.negative`).
- `natural`: `information * theta + score`, the linear coefficient of the
  quadratic `natural' θ − ½ θ' information θ` that stands in for the
  log-likelihood of `θ`. It holds no prior on `θ`, so it can be pooled with
  other subjects' without counting a prior twice.
- `Ahat`: `Â*`, the polished transition matrix.
- `parameters`: every block of the state model at the polished point.
- `objective`: `f = −log p(y | Â*, ψ*) + ½ (vec Â* − Fθ̃)'Π(vec Â* − Fθ̃)`
  there, without the constants of the Gaussian prior and without the
  log-determinant of the Laplace approximation.
- `eigenvalues`: of `Â*`, a description of its dynamics, not pooled.
- `diagnostics`: `held` (the blocks held at their values, not profiled),
  `polish` (per trust-region step: `objective`, `gradient`, the
  preconditioned gradient norm `√(gᵀM⁻¹g)`, `radius`, `cg` iterations,
  `accepted`; the last entry is the final point), `cg_iterations` and
  `cg_residuals` of the information's solves, `negative` (the eigenvalues of
  the information removed by the projection) and `information_diagonal`
  (before the projection).
"""
struct MeanSummary{T<:Real}
    names::Vector{String}
    theta::Vector{T}
    score::Vector{T}
    information::Matrix{T}
    natural::Vector{T}
    Ahat::Matrix{T}
    parameters::NamedTuple
    objective::T
    eigenvalues::Vector{Complex{T}}
    diagnostics::NamedTuple
end

function Base.show(io::IO, ms::MeanSummary)
    return print(
        io,
        "MeanSummary(",
        length(ms.theta),
        " coefficients, objective ",
        ms.objective,
        ", final gradient ",
        last(ms.diagnostics.polish).gradient,
        ")",
    )
end

"""
    mean_summary(cache, F, U, V; centre, nuisance=(:b, :B, :Q, :x0, :B0),
                 polish=5, em=10, gtol=1e-6, rtol=1e-6, maxiter=200,
                 names=nothing) -> MeanSummary
    mean_summary(lds, y; ux0=nothing, ux=nothing, uy=nothing, centre=nothing,
                 kwargs...) -> MeanSummary

Summarise what one fit's data say about the coefficients `θ` of its transition
matrix's mean `vec(E[A]) = F θ`, for a group model
(docs/dev/group-priors/PLAN.md §3). The summary is the quadratic surrogate of
the Laplace approximation of `θ`'s likelihood at `centre` (`θ̃`): `A`'s
deviation from its mean, `vec A − Fθ ~ N(0, V ⊗ U)`, integrated, and the
other blocks `ψ` of the state model (`b`, `B`, `Q`, `x0` or `B0`, `P0`; flat
priors) profiled out:

1. the polish, from the cache's point to the mode `(Â*, ψ*)` of
   `f = −log p(y | A, ψ) + ½ (vec A − Fθ̃)'Π(vec A − Fθ̃)`, `Π = V⁻¹ ⊗ U⁻¹`:
   up to `em` ECM steps (closed-form updates under the exact posterior, which
   keep `Q` and `P0` positive definite and never raise `f`), then up to `polish`
   trust-region Newton steps (Steihaug–Toint conjugate gradients, preconditioned
   by the complete-data precision; an ECM step stands in for a rejected one),
   stopping at an interior Newton step whose decrement `√(gᵀH⁻¹g)` is below
   `gtol`. The trace is in `diagnostics.polish`;
2. the score `a = F'Π vec(Â* − Fθ̃)` and the information
   `I = F'ΠF − F'Π (K + Π)⁻¹ ΠF`, `K` the observed information of `vec A` with
   `ψ` profiled: `(K + Π)⁻¹ ΠF` is the `A` block of the solution of
   `(H + Π) X = [ΠF; 0]` over every block, `H` the observed information
   ([`observed_information_mul`](@ref)), by preconditioned conjugate gradients
   to a relative residual `rtol` (at most `maxiter` iterations per column);
3. `I` projected onto the positive semidefinite cone, `a` without its
   components on the eigenvectors removed, and `natural = I θ̃ + a`.

`nuisance` names the blocks of `ψ` that are profiled; `Q`, `x0`/`B0` and
`P0` may be left out of it, and are then held at the cache's values (the
summary is conditional on them; `b` and `B` are always profiled). By default
`P0` is held: with fewer trials than its `k(k + 1)/2` free entries, its
maximiser under the flat prior is singular, which makes the polish and the
solves ill-conditioned, and realistic fits have far fewer trials than that.
Name `:P0` to profile it when the trials allow.

The likelihood is the plug-in one of the cache ([`information_cache`](@ref)):
conditional on the emission (`Ĥ`, `R`, `d`, `D`) and on `U` and `V`. The
surrogate leaves out the dependence of the Laplace approximation's
log-determinant on `θ`. It holds no prior on `θ`.

The second method takes a fitted LDS whose state model has a
[`KernelMNPrior`](@ref) on `A` (with a fixed basis or a constrained or
kernel-prior emission): `F` and the names from [`mean_design`](@ref), `U` and
`V` the prior's covariances at its weights and loading, `centre` by default
the prior's own `[m; β]` (the mean of `q(β)`), and the cache built from `lds`
and the trials. A kernel prior on `B` (`B_prior`) and parameter groups are
refused. See [`MeanSummary`](@ref) and [`laplace_objective`](@ref).
"""
function mean_summary(
    cache::MarginalCache{T},
    F::AbstractMatrix,
    U::AbstractMatrix,
    V::AbstractMatrix;
    centre::AbstractVector,
    nuisance=_DEFAULT_NUISANCE,
    polish::Int=5,
    em::Int=10,
    gtol::Real=1e-6,
    rtol::Real=1e-6,
    maxiter::Int=200,
    names=nothing,
) where {T<:Real}
    k = cache.lds.latent_dim
    size(U) == (k, k) ||
        throw(DimensionMismatch("U and V must be $k × $k (the latents); got $(size(U))"))
    polish >= 0 || throw(ArgumentError("polish must be nonnegative"))
    p = _MeanPrior(F, U, V, centre; nuisance)
    d = size(F, 2)
    names_ = names === nothing ? ["theta$(i)" for i in 1:d] : String.(collect(names))
    length(names_) == d || throw(DimensionMismatch("need $d names; got $(length(names_))"))
    cache, trace = _mean_polish(cache, p; steps=polish, em, gtol=T(gtol))
    Ahat = Matrix{T}(cache.lds.state_model.A)
    P = _complete_precision(cache, p)
    zero_ = _zero_direction(cache)
    ΠF = [_apply_Π(p, reshape(view(p.F, :, j), k, k)) for j in 1:d]
    rhs = [merge(zero_, (A=ΠF[j],)) for j in 1:d]
    X, iters, residuals = _mean_solve(cache, p, P, rhs; rtol=T(rtol), maxiter)
    ΠFm = reduce(hcat, (vec(x) for x in ΠF))
    XA = reduce(hcat, (vec(x.A) for x in X))
    information = _sym_part(p.F' * ΠFm .- ΠFm' * XA)
    score = ΠFm' * vec(Ahat .- p.M)
    θ = Vector{T}(centre)
    I_psd, a_psd, negative = _psd_project(information, score)
    diagnostics = (;
        held=[b for b in p.held if haskey(zero_, b)],
        polish=trace,
        cg_iterations=iters,
        cg_residuals=residuals,
        negative,
        information_diagonal=diag(information),
    )
    return MeanSummary{T}(
        names_,
        θ,
        a_psd,
        I_psd,
        I_psd * θ .+ a_psd,
        Ahat,
        _parameter_values(cache),
        _mean_objective(cache, p),
        Vector{Complex{T}}(eigvals(Ahat)),
        diagnostics,
    )
end

# The A prior of a fitted state model, checked.
function _summary_prior(lds::LinearDynamicalSystem)
    sm = lds.state_model
    sm isa GaussianStateModel || throw(
        ArgumentError(
            "mean_summary needs a GaussianStateModel; got $(typeof(sm).name.name)"
        ),
    )
    kp = sm.A_prior
    kp isa KernelMNPrior ||
        throw(ArgumentError("mean_summary needs a KernelMNPrior on A (`A_prior`)"))
    sm.B_prior === nothing || throw(
        ArgumentError(
            "mean_summary does not support a kernel prior on B (`B_prior`): B is " *
            "profiled under a flat prior",
        ),
    )
    _has_parameter_dependence(sm) && throw(
        ArgumentError("mean_summary does not support parameter groups (`depends_on`)")
    )
    return kp
end

function mean_summary(
    lds::LinearDynamicalSystem,
    y;
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    centre=nothing,
    kwargs...,
)
    kp = _summary_prior(lds)
    F, names = mean_design(kp)
    U, V = _mn_covariances(kp)
    θ = centre === nothing ? _mean_centre(kp) : centre
    cache = information_cache(lds, y; ux0=ux0, ux=ux, uy=uy)
    return mean_summary(cache, F, U, V; centre=θ, names, kwargs...)
end

"""
    laplace_objective(cache, F, U, V, θ; nuisance=(:b, :B, :Q, :x0, :B0),
                      polish=5, em=10, gtol=1e-6) -> Real

The objective of [`mean_summary`](@ref) at its mode for the centre `θ`:
`min_{A, ψ} −log p(y | A, ψ) + ½ (vec A − Fθ)'Π(vec A − Fθ)`, `Π = V⁻¹ ⊗ U⁻¹`,
found by the same polish from the cache's point (constants and the Laplace
approximation's log-determinant left out). The change between two centres,
against a summary's prediction `aᵀΔ − ½ Δᵀ I Δ` (with the opposite sign: this
is the negative log-likelihood), is a trust ratio for the summary's quadratic.
"""
function laplace_objective(
    cache::MarginalCache{T},
    F::AbstractMatrix,
    U::AbstractMatrix,
    V::AbstractMatrix,
    θ::AbstractVector;
    nuisance=_DEFAULT_NUISANCE,
    polish::Int=5,
    em::Int=10,
    gtol::Real=1e-6,
) where {T<:Real}
    p = _MeanPrior(F, U, V, θ; nuisance)
    cache, _ = _mean_polish(cache, p; steps=polish, em, gtol=T(gtol))
    return _mean_objective(cache, p)
end
