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
    # a prior on a profiled `R`: `noise_count` pseudo-observations whose
    # residual scatter is `noise_centre` (empty and 0: none)
    noise_centre::Matrix{T}
    noise_count::T
end

# The blocks that may be held: `b` and `B` are always profiled (they enter the
# closed-form update of `A`).
const _HOLDABLE = (:Q, :x0, :B0, :P0, :R)
const _NUISANCE = (:b, :B, :Q, :x0, :B0, :P0, :R)
#= The default: every block but `P0`. With a flat prior `P0`'s maximiser needs
more trials than its `k(k + 1)/2` free entries, which no realistic fit has
(560 trials against 2080 entries at `k = 64`). The prototype never held `P0`
alone: holding the initial state's mean and covariance together, with `B` and
`Q` held, changed the information's eigenvalues by 4 to 14 % at most; with `B`
and `Q` profiled, profiling the initial state too about doubled the largest
change at SNR 0.7 (prototype/README.md).

The emission's noise covariance `R` is profiled: its part on the emission's
columns trades off with `Q` and with `A` (the same variance is state noise
carried by the dynamics, or white noise), a fit's `R̂` creeps along that
trade-off for thousands of EM iterations, and a summary that holds it inherits
where the fit stopped (docs/dev/group-priors/rounds_expansion.jl). =#
const _DEFAULT_NUISANCE = (:b, :B, :Q, :x0, :B0, :R)

#= The emission's numerical rank. Below the number of latents some latents are
unseen, and under a flat prior on `Q` the objective has no mode: the polish
drives `Q`'s part on them to zero (`_at_boundary`). =#
function _emission_rank(cache::MarginalCache)
    σ = svdvals(Matrix(cache.lds.obs_model.C))
    isempty(σ) && return 0
    return count(>(maximum(size(cache.lds.obs_model.C)) * eps(eltype(σ)) * σ[1]), σ)
end

#= The blocks to profile: those named, or by default (`nothing`) every block but
`P0`, and `Q` only when the emission's rank is the number of latents. Naming
`Q` for an emission of lower rank is refused. =#
function _resolve_nuisance(cache::MarginalCache, nuisance)
    k, rank_ = cache.lds.latent_dim, _emission_rank(cache)
    if nuisance === nothing
        rank_ < k || return _DEFAULT_NUISANCE
        return Tuple(b for b in _DEFAULT_NUISANCE if b !== :Q)
    end
    (rank_ < k && :Q in Tuple(Symbol(b) for b in nuisance)) && throw(
        ArgumentError(
            "the emission has rank $rank_, below the $k latents: with Q profiled under a " *
            "flat prior the objective has no mode (Q's part on the latents the emission " *
            "does not see goes to zero); leave :Q out of `nuisance`",
        ),
    )
    return nuisance
end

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
    noise_centre=nothing,
    noise_count::Real=0,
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
    held = _held_blocks(nuisance)
    noise_count >= 0 || throw(ArgumentError("the noise prior's count must be nonnegative"))
    if :R in held || noise_count == 0 || noise_centre === nothing
        return _MeanPrior{T}(Fm, Ui, Vi, M, held, zeros(T, 0, 0), zero(T))
    end
    centre = _sym_part(Matrix{T}(noise_centre))
    isposdef(Symmetric(centre)) ||
        throw(ArgumentError("the noise prior's centre must be positive definite"))
    return _MeanPrior{T}(Fm, Ui, Vi, M, held, centre, T(noise_count))
end

#= The prior on a profiled `R`: `ν` pseudo-observations whose residual scatter
is `R₀`, `g(R) = ν/2 (log|R| + tr(R⁻¹R₀))`, least at `R = R₀`. Without it the
objective may have no mode in `R`: as in factor analysis, the likelihood can
prefer a singular `R` (all of a direction's variance given to the states). =#
_has_noise_prior(p::_MeanPrior) = p.noise_count > 0

function _noise_penalty(cache::MarginalCache{T}, p::_MeanPrior{T}) where {T<:Real}
    (_has_noise_prior(p) && cache.noise) || return zero(T)
    F = cholesky(Symmetric(Matrix{T}(cache.lds.obs_model.R)))
    return p.noise_count / 2 * (logdet(F) + tr(F \ p.noise_centre))
end

# Its gradient in `R`, `ν/2 (R⁻¹ − R⁻¹R₀R⁻¹)`.
function _noise_penalty_gradient(cache::MarginalCache{T}, p::_MeanPrior{T}) where {T<:Real}
    om = cache.lds.obs_model
    Ri = _symmetric_inverse(Matrix{T}(om.R))
    return _noise_project(om, (p.noise_count / 2) .* (Ri .- Ri * p.noise_centre * Ri))
end

# Its Hessian along `δR`.
function _noise_penalty_hessian(
    cache::MarginalCache{T}, p::_MeanPrior{T}, δR::AbstractMatrix
) where {T<:Real}
    om = cache.lds.obs_model
    Ri = _symmetric_inverse(Matrix{T}(om.R))
    Ḟ = -Ri * _noise_project(om, Matrix{T}(δR)) * Ri
    X = Ḟ * p.noise_centre * Ri
    return _noise_project(om, (p.noise_count / 2) .* (Ḟ .- X .- X'))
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
    return marginal_nll(cache) + dot(D, _apply_Π(p, D)) / 2 + _noise_penalty(cache, p)
end

# ∇f: minus the score, plus `Π(A − M)` on `A`.
function _mean_gradient(cache::MarginalCache, p::_MeanPrior)
    score = marginal_score(cache)
    g = map(x -> -x, score)
    g = merge(g, (A=g.A .+ _apply_Π(p, cache.lds.state_model.A .- p.M),))
    if _has_noise_prior(p) && haskey(g, :R)
        g = merge(g, (R=g.R .+ _noise_penalty_gradient(cache, p),))
    end
    return _mask(p, g)
end

#= The Hessian of `f` along each direction: the observed information plus `Π` on
`A`. The one place the information operator is called; it runs the directions
on Julia's threads. =#
function _mean_hessian_mul(cache::MarginalCache, p::_MeanPrior, directions::AbstractVector)
    # The exact operator (the tangent smoother), one task per direction.
    out = observed_information_mul(cache, collect(directions))
    noise = _has_noise_prior(p) && cache.noise
    return map(zip(out, directions)) do (h, v)
        h = merge(h, (A=h.A .+ _apply_Π(p, v.A),))
        noise && (h = merge(h, (R=h.R .+ _noise_penalty_hessian(cache, p, v.R),)))
        return _mask(p, h)
    end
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
    # with `R` a parameter: `R`, `R⁻¹`, the observations' count and the
    # emission (for `R`'s structure); empty and `nothing` otherwise
    R::Matrix{T}
    Ri::Matrix{T}
    Nobs::T
    emission::Union{Nothing,GaussianObservationModel{T}}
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
    R, Ri, emission = zeros(T, 0, 0), zeros(T, 0, 0), nothing
    if cache.noise
        emission = cache.lds.obs_model
        R = _sym_part(Matrix{T}(emission.R))
        Ri = _symmetric_inverse(R)
    end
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
        R,
        Ri,
        s.Nobs + p.noise_count,
        emission,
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
    out = merge(out, (P0=_sym_part((P.n / 2) .* (P.P0i * v.P0 * P.P0i)),))
    haskey(v, :R) || return out
    δR = _noise_project(P.emission, v.R)
    return merge(out, (R=_noise_project(P.emission, (P.Nobs / 2) .* (P.Ri * δR * P.Ri)),))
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
    out = merge(out, (P0=_sym_part((2 / P.n) .* (P.P0 * g.P0 * P.P0)),))
    haskey(g, :R) || return out
    # exact for a full or block `R`; for a diagonal one, the diagonal of it
    gR = _noise_project(P.emission, g.R)
    return merge(out, (R=_noise_project(P.emission, (2 / P.Nobs) .* (P.R * gR * P.R)),))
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
    for b in _SYMMETRIC_BLOCKS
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
step, its predicted decrease, whether it reached the boundary, the
iterations and the Hessian products taken. The `M`-norms come from recurrences, without applying `M`. =#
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
    return s, predicted, boundary, iters, iters + 1
end

#= One ECM step on `f` from the cache's point: with the exact posterior of the
latents, `[A b B]` maximises the expected complete-data log-likelihood plus the
prior on `A` given `Q` (the preconditioner's solve of
`Ω W Szz + [Π(A − M), 0] = Ω Sxz`), then `Q`, the initial mean (`x0`, or `B0`
by regression on `ux0`) and `P0` their maximisers given the rest: `P0` is the
scatter of the first states about the initial mean as updated, or as it is when
it is held. Each keeps `Q` and `P0` positive definite, and `f` cannot
increase. =#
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
    # `S0` is the scatter about the current initial mean; moving the mean to
    # its maximiser lowers it, and a held mean leaves it as it is
    if haskey(θ, :x0)
        r̄ = s.r1 ./ s.n
        moved = !(:x0 in p.held)
        S0 = moved ? s.S0 .- s.n .* (r̄ * r̄') : s.S0
        next = merge(next, (x0=moved ? θ.x0 .+ r̄ : θ.x0, P0=_sym_part(S0 ./ s.n)))
    else
        shift = s.r1u * P.Su0_pinv
        moved = !(:B0 in p.held)
        S0 = moved ? s.S0 .- shift * s.r1u' : s.S0
        next = merge(next, (B0=moved ? θ.B0 .+ shift : θ.B0, P0=_sym_part(S0 ./ s.n)))
    end
    if haskey(θ, :R)
        # the residuals' expected scatter at the emission as it is
        See, Nobs = s.See, s.Nobs
        if _has_noise_prior(p)
            See = See .+ p.noise_count .* p.noise_centre
            Nobs += p.noise_count
        end
        next = merge(next, (R=_noise_project(cache.lds.obs_model, See ./ Nobs),))
    end
    # held blocks keep their values
    return NamedTuple{keys(next)}(Tuple(b in p.held ? θ[b] : next[b] for b in keys(next)))
end

const _PolishStep{T} = NamedTuple{
    (:kind, :objective, :gradient, :radius, :cg, :accepted),Tuple{Symbol,T,T,T,Int,Bool}
}

#= The profiled blocks among `Q` and `P0`, each with its smallest eigenvalue at
the start of the polish. =#
function _profiled_covariances(p::_MeanPrior, θ::NamedTuple)
    return [
        (b, eigmin(Symmetric(Matrix(θ[b])))) for
        b in _SYMMETRIC_BLOCKS if haskey(θ, b) && !(b in p.held)
    ]
end

#= Whether a profiled `Q` or `P0` is heading for singularity: its smallest
eigenvalue below 1e-3 of its value at the start, or below `√eps` of its largest.
The objective then has no mode inside the cone in that block (a latent the
emission barely sees, under flat priors), and the polish would follow it to the
boundary. =#
function _at_boundary(start, θ::NamedTuple)
    for (b, λ0) in start
        λ = eigvals(Symmetric(Matrix(θ[b])))
        (first(λ) < 1e-3 * λ0 || first(λ) < sqrt(eps(eltype(λ))) * last(λ)) && return true
    end
    return false
end

#= Minimise `f` from the cache's point: up to `em` ECM steps (monotone, robust
far from the mode, where the covariances make `f` far from quadratic), then up to
`steps` trust-region Newton steps (Steihaug–Toint, preconditioned by the
complete-data precision), an ECM step standing in for each Newton step the
trust region rejects. Each accepted step rebuilds the cache (one E-step).
The ECM warm-up stops early once the preconditioned gradient norm `√(gᵀM⁻¹g)`
is below `gtol` or a step gains nothing.
Returns the final cache, a trace (per step its kind, `:em`, `:newton` or
`:final`, the objective and gradient norm before it, the radius, the CG
iterations and whether it was taken) and how it ended, `(; status, hvps)`:
- `:converged`: an interior Newton step whose decrement `√(gᵀH⁻¹g)` (from its
  predicted decrease) is below `gtol`;
- `:floor`: an interior Newton step whose predicted decrease is at round-off;
- `:steps`: the Newton steps ran out first;
- `:stalled`: a step limited by the trust region predicted nothing measurable,
  or neither the Newton step nor the ECM step after it lowered `f`;
- `:boundary`: a profiled `Q` or `P0` is heading for singularity
  (`_at_boundary`);
and `hvps` the Hessian products taken. The first two are converged. =#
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
    hvps = 0
    start = _profiled_covariances(p, _parameter_values(cache))
    degenerate = false
    function measure(c)
        g = _mean_gradient(c, p)
        P = _complete_precision(c, p)
        return g, P, sqrt(max(_dot(g, _mask(p, _precondition(P, g))), zero(T)))
    end
    g, P, gnorm = measure(cache)
    function accept!(trial, f_trial)
        cache, f = trial, f_trial
        g, P, gnorm = measure(cache)
        degenerate = _at_boundary(start, _parameter_values(cache))
        return nothing
    end
    function em_step!(Δ)
        θ = _mean_em_step(cache, p)
        _admissible(θ) || return false
        trial = _recache(cache, θ)
        f_trial = _mean_objective(trial, p)
        taken = isfinite(f_trial) && f_trial <= f
        push!(
            trace, (; kind=:em, objective=f, gradient=gnorm, radius=Δ, cg=0, accepted=taken)
        )
        taken && accept!(trial, f_trial)
        return taken
    end
    Δ = T(2) * max(gnorm, sqrt(eps(T)))
    for _ in 1:em
        gnorm <= gtol && break
        before = f
        em_step!(Δ) || break
        degenerate && break
        before - f <= sqrt(eps(T)) * (1 + abs(f)) && break
    end
    status = if degenerate
        :boundary
    elseif steps == 0
        gnorm <= gtol ? :converged : :steps
    else
        :steps
    end
    Δ = T(2) * max(gnorm, sqrt(eps(T)))
    floor = 16 * eps(T)
    for _ in 1:(degenerate ? 0 : steps)
        # the inner tolerance tightens as the gradient falls (a forcing term)
        η = min(T(0.1), sqrt(gnorm))
        s, predicted, boundary, iters, products = _steihaug(
            cache, p, P, g, Δ; tol=η, maxiter=cg_maxiter
        )
        hvps += products
        # no decrease can be measured: at the mode to round-off when the step
        # is interior, stalled when the trust region limits it
        if predicted <= floor * (1 + abs(f))
            status = boundary ? :stalled : :floor
            break
        end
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
            accept!(trial, f_trial)
        elseif converged
            status = :converged
            break
        elseif !em_step!(Δ)
            status = :stalled
            break
        end
        if degenerate
            status = :boundary
            break
        end
        if converged
            status = :converged
            break
        end
    end
    push!(
        trace, (; kind=:final, objective=f, gradient=gnorm, radius=Δ, cg=0, accepted=true)
    )
    return cache, trace, (; status, hvps)
end

# ----------------------------------------------------------------------------
# The summary
# ----------------------------------------------------------------------------

#= Preconditioned CG for `(H + Π_joint) X = B`, the columns run in lockstep (one
batched Hessian product per iteration over the columns still running). Each
column stops at a preconditioned residual below `rtol` of its start, or where
it meets curvature that is not positive (a breakdown: the point is not a
minimum of `f`). Returns the solutions, the iterations, the final relative
residuals and the breakdowns. =#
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
    breakdown = falses(ncol)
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
                breakdown[j] = true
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
    return X, iters, residual, Vector{Bool}(breakdown)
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

# Why a summary did not converge, in words.
function _unconverged_reasons(status::Symbol, residuals, breakdown, rtol)
    reasons = String[]
    status === :steps &&
        push!(reasons, "the polish used its Newton steps (`polish`) before converging")
    status === :stalled && push!(reasons, "the polish stalled before converging")
    status === :boundary && push!(
        reasons,
        "a profiled Q or P0 is heading for singularity, so the objective has no " *
        "mode inside the cone (a latent the emission barely sees, under flat priors): " *
        "hold it by leaving it out of `nuisance`",
    )
    nb = count(breakdown)
    nb > 0 && push!(
        reasons,
        "the information's solve met curvature that is not positive in $nb of " *
        "$(length(breakdown)) columns: the polished point is not a minimum",
    )
    nr = count(j -> !breakdown[j] && residuals[j] > rtol, eachindex(residuals))
    nr > 0 && push!(
        reasons,
        "the information's solve ended above `rtol` in $nr of $(length(residuals)) " *
        "columns (`maxiter`)",
    )
    return reasons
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
- `diagnostics`:
  - `converged`: whether the summary can be used: the polish converged and
    every column of the information's solve reached `rtol` without a
    breakdown. A summary that did not converge is not at the mode, or its
    information is not that of a minimum; [`mean_summary`](@ref) warns.
  - `status`: how the polish ended: `:converged` (an interior Newton step's
    decrement below `gtol`), `:floor` (an interior step's predicted decrease
    at round-off), both converged; `:steps` (the Newton steps ran out),
    `:stalled` (no step could lower the objective) or `:boundary` (a profiled
    `Q` or `P0` heading for singularity: its smallest eigenvalue fell below
    1e-3 of its start or `√eps` of its largest).
  - `held`: the blocks held at their values, not profiled.
  - `polish`: per step, `kind` (`:em`, `:newton`, `:final`), `objective`,
    `gradient` (the norm `√(gᵀM⁻¹g)` in the preconditioner's metric, which
    can be small far from a mode when `Q` degenerates), `radius`, `cg`
    iterations and `accepted`; the last entry is the final point.
  - `cg_iterations`, `cg_residuals` and `cg_breakdown` of the information's
    solves, one per coefficient.
  - `hvps`: the Hessian products taken, by the polish and the solves.
  - `conditioning`: the condition numbers of `Q` and `P0` at the polished
    point (see [`observed_information_mul`](@ref) on accuracy).
  - `negative`: the eigenvalues of the information removed by the projection.
  - `information_diagonal`: before the projection.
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
        ms.diagnostics.converged ? "" : ", not converged",
        ")",
    )
end

"""
    mean_summary(cache, F, U, V; centre, nuisance=nothing, noise_strength=0.1,
                 noise_centre=nothing, polish=50, em=10, gtol=1e-6, rtol=1e-6,
                 maxiter=200, names=nothing) -> MeanSummary
    mean_summary(lds, y; ux0=nothing, ux=nothing, uy=nothing, centre=nothing,
                 kwargs...) -> MeanSummary

Summarise what one fit's data say about the coefficients `θ` of its transition
matrix's mean `vec(E[A]) = F θ`, for a group model
(docs/dev/group-priors/PLAN.md §3). The summary is the quadratic surrogate of
the Laplace approximation of `θ`'s likelihood at `centre` (`θ̃`): `A`'s
deviation from its mean, `vec A − Fθ ~ N(0, V ⊗ U)`, integrated, and the
other blocks `ψ` (the state model's `b`, `B`, `Q`, `x0` or `B0`, `P0` under
flat priors, and the emission's noise covariance `R` under a weak one)
profiled out:

1. the polish, from the cache's point to the mode `(Â*, ψ*)` of
   `f = −log p(y | A, ψ) + ½ (vec A − Fθ̃)'Π(vec A − Fθ̃)`, `Π = V⁻¹ ⊗ U⁻¹`:
   up to `em` ECM steps (closed-form updates under the exact posterior, which
   keep `Q` and `P0` positive definite and never raise `f`), then up to `polish`
   trust-region Newton steps (Steihaug–Toint conjugate gradients, preconditioned
   by the complete-data precision; an ECM step stands in for a rejected one),
   stopping at an interior Newton step whose decrement `√(gᵀH⁻¹g)` is below
   `gtol`, or when a profiled `Q` or `P0` heads for singularity. The trace is
   in `diagnostics.polish`, how it ended in `diagnostics.status`;
2. the score `a = F'Π vec(Â* − Fθ̃)` and the information
   `I = F'ΠF − F'Π (K + Π)⁻¹ ΠF`, `K` the observed information of `vec A` with
   `ψ` profiled: `(K + Π)⁻¹ ΠF` is the `A` block of the solution of
   `(H + Π) X = [ΠF; 0]` over every block, `H` the observed information
   ([`observed_information_mul`](@ref)), by preconditioned conjugate gradients
   to a relative residual `rtol` (at most `maxiter` iterations per column);
3. `I` projected onto the positive semidefinite cone, `a` without its
   components on the eigenvectors removed, and `natural = I θ̃ + a`.

`nuisance` names the blocks of `ψ` that are profiled; `Q`, `x0`/`B0`, `P0`
and `R` may be left out of it, and are then held at the cache's values (the
summary is conditional on them; `b` and `B` are always profiled;
`diagnostics.held` lists the blocks held). The default (`nothing`) profiles
`b`, `B`, `Q`, `x0`/`B0` and `R`, and holds:
- `P0`: with fewer trials than its `k(k + 1)/2` free entries, its maximiser
  under the flat prior is singular, which makes the polish and the solves
  ill-conditioned, and realistic fits have far fewer trials than that. Name
  `:P0` to profile it when the trials allow;
- `Q` too when the emission's rank is below the number of latents (a learned
  loading `C = ΦĤ` with more latents than the basis has columns): some
  latents are then unseen, and under a flat prior the objective has no mode in
  `Q`, whose part on them the polish would drive to zero. Naming `:Q` for such
  an emission is an error.

**The noise covariance.** The variance along the emission's columns is state
noise carried by the dynamics or white observation noise, and only timing
tells them apart: `R` there trades off with `Q` and with `A`, a fit's `R̂`
creeps along that trade-off for thousands of EM iterations, and a summary that
holds `R̂` inherits where the fit stopped. Profiled, `R` goes to its own
optimum for the summary's objective, whatever the fit's value. Under a flat
prior that optimum may be singular (as in factor analysis, the likelihood can
give all of a direction's variance to the states), so `R` has a prior of
`noise_strength` pseudo-observations per observation whose residual scatter
is `noise_centre`, `ν/2 (log|R| + tr(R⁻¹R₀))`, least at `R₀`. The centre is by
default the cache's `R`; give a noise covariance measured apart from the fit
(an empty-room recording; the identity for data whitened by it), which makes
the summary independent of the fit's `R̂` altogether. The default strength,
0.1, kept the pool stable and the subjects' estimates accurate in simulation
with the centre at the true `R` (docs/dev/group-priors/rounds_noise.jl), and
leaves `R` room for noise the measured covariance does not hold. `noise_strength = 0` is the flat
prior. `R` keeps its structure (`R_diagonal`, `R_blocks`).

Check `diagnostics.converged` before using a summary; a warning is given when
it is false. An emission of full rank that barely sees a latent (a column the
prior on the loading shrank) can leave the objective without a mode in the
same way: the polish then stops with `status = :boundary` when a profiled `Q`
or `P0` heads for singularity. Hold `Q` (leave it out of `nuisance`) for such
fits. A warning is also given when a profiled `Q` or `P0` has a condition
number above 1e4 at the polished point, where the information loses accuracy
(see [`observed_information_mul`](@ref)).

The likelihood is the plug-in one of the cache ([`information_cache`](@ref)):
conditional on the rest of the emission (`Ĥ`, `d`, `D`) and on `U` and `V`. The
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
    nuisance=nothing,
    noise_strength::Real=_NOISE_STRENGTH,
    noise_centre=nothing,
    polish::Int=50,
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
    p = _MeanPrior(
        F,
        U,
        V,
        centre;
        nuisance=_resolve_nuisance(cache, nuisance),
        _noise_prior(cache, noise_strength, noise_centre)...,
    )
    d = size(F, 2)
    names_ = names === nothing ? ["theta$(i)" for i in 1:d] : String.(collect(names))
    length(names_) == d || throw(DimensionMismatch("need $d names; got $(length(names_))"))
    # `R` is a parameter of the cache exactly when it is profiled
    cache = _with_noise(cache, !(:R in p.held))
    cache, trace, run = _mean_polish(cache, p; steps=polish, em, gtol=T(gtol))
    Ahat = Matrix{T}(cache.lds.state_model.A)
    P = _complete_precision(cache, p)
    zero_ = _zero_direction(cache)
    ΠF = [_apply_Π(p, reshape(view(p.F, :, j), k, k)) for j in 1:d]
    rhs = [merge(zero_, (A=ΠF[j],)) for j in 1:d]
    X, iters, residuals, breakdown = _mean_solve(cache, p, P, rhs; rtol=T(rtol), maxiter)
    ΠFm = reduce(hcat, (vec(x) for x in ΠF))
    XA = reduce(hcat, (vec(x.A) for x in X))
    information = _sym_part(p.F' * ΠFm .- ΠFm' * XA)
    score = ΠFm' * vec(Ahat .- p.M)
    θ = Vector{T}(centre)
    I_psd, a_psd, negative = _psd_project(information, score)
    conditioning = _block_conditioning(cache)
    profiled = [b for b in _SYMMETRIC_BLOCKS if !(b in p.held)]
    _warn_conditioning(conditioning, profiled; context="mean_summary")
    reasons = _unconverged_reasons(run.status, residuals, breakdown, rtol)
    converged = isempty(reasons) && run.status in (:converged, :floor)
    converged || @warn("mean_summary did not converge: " * join(reasons, "; "))
    diagnostics = (;
        converged,
        status=run.status,
        held=[b for b in p.held if haskey(zero_, b) || b === :R],
        polish=trace,
        cg_iterations=iters,
        cg_residuals=residuals,
        cg_breakdown=breakdown,
        hvps=run.hvps + sum(iters; init=0),
        conditioning,
        negative,
        information_diagonal=diag(information),
        noise_count=p.noise_count,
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

#= The summary's prior on a profiled `R`: `strength` pseudo-observations per
observation, their scatter `centre` (default: the cache's `R`). The strength
is the user's choice of 2026-12-20 (PLAN.md §3). =#
const _NOISE_STRENGTH = 0.1
function _noise_prior(cache::MarginalCache{T}, strength::Real, centre) where {T<:Real}
    strength >= 0 || throw(ArgumentError("noise_strength must be nonnegative"))
    R0 = centre === nothing ? Matrix{T}(cache.lds.obs_model.R) : Matrix{T}(centre)
    size(R0) == size(cache.lds.obs_model.R) ||
        throw(DimensionMismatch("noise_centre must have the size of R"))
    count = T(strength) * sum(cache.data.tsteps)
    return (; noise_centre=_noise_project(cache.lds.obs_model, R0), noise_count=count)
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
    laplace_objective(cache, F, U, V, θ; nuisance=nothing, polish=50, em=10,
                      gtol=1e-6) -> Real

The objective of [`mean_summary`](@ref) at its mode for the centre `θ`:
`min_{A, ψ} −log p(y | A, ψ) + ½ (vec A − Fθ)'Π(vec A − Fθ)`, `Π = V⁻¹ ⊗ U⁻¹`,
found by the same polish from the cache's point, over the same blocks
(`nuisance` as there; constants and the Laplace approximation's
log-determinant left out). The change between two centres,
against a summary's prediction `aᵀΔ − ½ Δᵀ I Δ` (with the opposite sign: this
is the negative log-likelihood), is a trust ratio for the summary's quadratic.
A warning is given when the polish does not converge (see
[`MeanSummary`](@ref)'s `status`).
"""
function laplace_objective(
    cache::MarginalCache{T},
    F::AbstractMatrix,
    U::AbstractMatrix,
    V::AbstractMatrix,
    θ::AbstractVector;
    nuisance=nothing,
    noise_strength::Real=_NOISE_STRENGTH,
    noise_centre=nothing,
    polish::Int=50,
    em::Int=10,
    gtol::Real=1e-6,
) where {T<:Real}
    p = _MeanPrior(
        F,
        U,
        V,
        θ;
        nuisance=_resolve_nuisance(cache, nuisance),
        _noise_prior(cache, noise_strength, noise_centre)...,
    )
    cache = _with_noise(cache, !(:R in p.held))
    cache, _, run = _mean_polish(cache, p; steps=polish, em, gtol=T(gtol))
    if !(run.status in (:converged, :floor))
        reasons = _unconverged_reasons(run.status, T[], Bool[], zero(T))
        @warn("laplace_objective: the polish did not converge: " * join(reasons, "; "))
    end
    return _mean_objective(cache, p)
end
