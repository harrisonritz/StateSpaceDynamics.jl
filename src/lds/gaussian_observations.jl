#=============================================================================
Gaussian Observations

    Emission kernels: observation_loglikelihood!(cc, dyt, _, om, x, y, t[, uy])
                      observation_gradient!(out, cc, buf, om, x, y, t[, uy])
                      observation_hessian!(out, cc, _, _, om, x, y, t[, α])

    E-Step: Q_obs!(sws, lds, suf)

    M-Step: update_C_d!(lds, suf, sws)
            update_R!(lds, suf, sws)
=============================================================================#

"""
    Q_obs!(ws, lds, E_z, E_zz, y, uy)

Full observation Q-term for Gaussian LDS over all time steps with affine
observation `y_t ~ N(C x_t + d + D uy_t, R)`. `uy` is the per-trial obs-input
matrix `(uy_dim, T_i)`; pass a `0×T_i` matrix when no obs inputs.
"""
function Q_obs!(
    ws::SmoothWorkspace{T},
    lds::LinearDynamicalSystem{T,S,O},
    E_z::AbstractMatrix{T},
    E_zz::AbstractArray{T,3},
    y::AbstractMatrix{T},
    uy::AbstractMatrix{T},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    obs_dim = lds.obs_dim
    tsteps = size(y, 2)
    C = lds.obs_model.C
    d = lds.obs_model.d
    D_obs = lds.obs_model.D
    uy_dim = size(uy, 1)

    R_U = ws.consts.R_PD.chol.U
    log_det_R = logdet(ws.consts.R_PD)
    const_term = obs_dim * log(T(2π))

    temp = ws.elbo.obs_temp
    work_matrix = ws.elbo.obs_work
    ytil = ws.elbo.ytil
    sum_yy = ws.elbo.sum_yy
    sum_yz = ws.elbo.sum_yz
    work1 = ws.elbo.obs_work1
    work2 = ws.elbo.obs_work2

    fill!(temp, zero(T))

    @views for t in axes(y, 2)
        # Residualize: ytil = y[:,t] - d - D · uy[:,t]
        ytil .= y[:, t] .- d
        if uy_dim > 0
            mul!(ytil, D_obs, uy[:, t], -one(T), one(T))
        end

        mul!(sum_yy, ytil, ytil')

        fill!(sum_yz, zero(T))
        BLAS.ger!(one(T), ytil, E_z[:, t], sum_yz)

        # work_matrix = sum_yy - C·sum_yz' - sum_yz·C' + C·E_zz·C'
        copyto!(work_matrix, sum_yy)
        mul!(work_matrix, C, sum_yz', -one(T), one(T))
        mul!(work1, sum_yz, C')
        work_matrix .-= work1
        mul!(work2, E_zz[:, :, t], C')
        mul!(work_matrix, C, work2, one(T), one(T))

        temp .+= work_matrix
    end

    ldiv!(R_U', temp)
    ldiv!(R_U, temp)
    return T(-0.5) * (tsteps * (const_term + log_det_R) + tr(temp))
end

# Backward-compatible no-input overload.
function Q_obs!(
    ws::SmoothWorkspace{T},
    lds::LinearDynamicalSystem{T,S,O},
    E_z::AbstractMatrix{T},
    E_zz::AbstractArray{T,3},
    y::AbstractMatrix{T},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    uy = zeros(T, 0, size(y, 2))
    return Q_obs!(ws, lds, E_z, E_zz, y, uy)
end

"""
    Q_obs!(sws, lds, suf)

Total log-likelihood Q-obs term across all trials and time, computed from
the aggregated sufficient statistics in `suf`. Replaces the per-trial,
per-timestep loop of the legacy `Q_obs!(sws, lds, E_z, E_zz, y, uy)`.
"""
function Q_obs!(
    sws::SmoothWorkspace{T}, lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    return _gaussian_Q_obs!(sws, lds, suf)
end

# The Gaussian emission term at the model's `C`, `d`, `D`, `R`; shared with the
# emissions that add to it (`kernel_observations.jl`).
function _gaussian_Q_obs!(
    sws::SmoothWorkspace{T}, lds::LinearDynamicalSystem{T}, suf::SufficientStatistics{T}
) where {T<:Real}
    D = lds.latent_dim
    p = lds.obs_dim
    uy_dim = lds.uy_dim
    obs_reg_dim = D + 1 + uy_dim
    C = lds.obs_model.C
    d = lds.obs_model.d
    D_obs = lds.obs_model.D

    R_U = sws.consts.R_PD.chol.U
    log_det_R = logdet(sws.consts.R_PD)
    const_term = p * log(T(2π))

    obs_n = suf.obs_n

    # V = [C d D_obs] (p × obs_reg_dim)
    V = view(sws.reg.CD, :, 1:obs_reg_dim)
    copyto!(view(V, :, 1:D), C)
    copyto!(view(V, :, D + 1), d)
    if uy_dim > 0
        copyto!(view(V, :, (D + 2):obs_reg_dim), D_obs)
    end

    # S_obs = obs_yy - V·obs_xy - obs_xy'·V' + V·obs_xx·V'
    S_obs = sws.elbo.obs_temp
    copyto!(S_obs, _moment_matrix(suf, :obs_yy))
    mul!(S_obs, V, suf.obs_xy, -one(T), one(T))
    mul!(S_obs, transpose(suf.obs_xy), transpose(V), -one(T), one(T))
    V_XX = view(sws.reg.Syz, :, 1:obs_reg_dim)
    mul!(V_XX, V, _moment_matrix(suf, :obs_xx))
    mul!(S_obs, V_XX, transpose(V), one(T), one(T))

    ldiv!(R_U', S_obs)
    ldiv!(R_U, S_obs)
    return T(-0.5) * (T(obs_n) * (const_term + log_det_R) + tr(S_obs))
end

"""Zero-constrained columns of [C d D], combining a hidden LQR costate and
an optional fixed-zero intercept. Both form a contiguous block ending at d.
"""
function _fixed_obs_cols(lds)
    mask = _costate_range(lds)
    om = lds.obs_model
    if hasproperty(om, :d_fixed_zero) && om.d_fixed_zero
        return (mask === nothing ? lds.latent_dim + 1 : first(mask)):(lds.latent_dim + 1)
    end
    return mask
end

function _free_obs_cols(lds, width, cols=nothing)
    owned = cols === nothing ? collect(1:width) : collect(cols)
    mask = _fixed_obs_cols(lds)
    return mask === nothing ? owned : setdiff(owned, mask)
end

function update_C_d!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    lds.fit_bool[5] || return nothing
    lds.obs_model.C_fixed && return _update_d_D_given_C!(lds, suf)
    D = lds.latent_dim
    uy_dim = lds.uy_dim
    CD_prior = lds.obs_model.CD_prior

    mask = _fixed_obs_cols(lds)
    if mask !== nothing
        width = size(suf.obs_xx[].mat, 1)
        free = _free_obs_cols(lds, width)
        prior = _restrict_mn_prior(CD_prior, free)
        V = zeros(T, lds.obs_dim, width)
        V[:, free] .= mn_map(
            Matrix(suf.obs_xx[].mat[free, free]), Matrix(suf.obs_xy[free, :]), prior
        )
        _unpack_obs_V!(lds, V)
        return nothing
    end

    if CD_prior === nothing
        #=
        Zero-alloc OLS fast path. `sws.reg.Syz` is exactly (p × obs_reg_dim);
        its transpose is the (obs_reg_dim × p) view we ldiv! into. After
        the in-place solve, `sws.reg.Syz` itself holds V = [C d D].
        =#
        Syz_T = transpose(sws.reg.Syz)
        copyto!(Syz_T, suf.obs_xy)
        ldiv!(suf.obs_xx[].chol, Syz_T)
        V = sws.reg.Syz
    else
        V = mn_map(suf.obs_xx[], suf.obs_xy, CD_prior)
    end

    _unpack_obs_V!(lds, V)
    return nothing
end

#= With `C_fixed`: `[d D]` by least squares of `y − C x` on `[1; uy]`, from the
same moments (`[x; 1; uy]` against `y`), `C` held. `d` stays zero under
`d_fixed_zero`. =#
function _update_d_D_given_C!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    D = lds.latent_dim
    XX, XY = suf.obs_xx[].mat, suf.obs_xy
    width = size(XX, 1)
    first_free = lds.obs_model.d_fixed_zero ? D + 2 : D + 1
    first_free > width && return nothing
    free = first_free:width
    C = lds.obs_model.C
    target = XY[free, :] .- XX[free, 1:D] * C'
    V = zeros(T, lds.obs_dim, width)
    _pack_obs_V!(V, lds)
    V[:, free] .= (Symmetric(Matrix(XX[free, free])) \ target)'
    _unpack_obs_V!(lds, V)
    return nothing
end

"""
    _unpack_obs_V!(lds, V)

Write a stacked emission regression `V = [C d D]` back into `lds`. The inverse
of [`_pack_obs_V!`](@ref); shared by the ordinary M-step and by callers that
solve for `V` themselves (see `_tied_gls_regression`).
"""
function _unpack_obs_V!(
    lds::LinearDynamicalSystem{T,S,O}, V::AbstractMatrix{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:AbstractObservationModel{T}}
    D = lds.latent_dim
    uy_dim = lds.uy_dim
    copyto!(lds.obs_model.C, view(V, :, 1:D))
    copyto!(lds.obs_model.d, view(V, :, D + 1))
    if uy_dim > 0
        copyto!(lds.obs_model.D, view(V, :, (D + 2):(D + 1 + uy_dim)))
    end
    return nothing
end

"""
    _pack_obs_V!(V, lds)

Write the stacked emission regression `[C d D]` into `V`
(`obs_dim × (latent_dim + 1 + uy_dim)`).
"""
function _pack_obs_V!(
    V::AbstractMatrix{T}, lds::LinearDynamicalSystem{T,S,O}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:AbstractObservationModel{T}}
    D = lds.latent_dim
    uy_dim = lds.uy_dim
    copyto!(view(V, :, 1:D), lds.obs_model.C)
    copyto!(view(V, :, D + 1), lds.obs_model.d)
    if uy_dim > 0
        copyto!(view(V, :, (D + 2):(D + 1 + uy_dim)), lds.obs_model.D)
    end
    return V
end

"""
    _accumulate_obs_scatter!(S_res, lds, suf, sws)

Add this model's emission residual scatter
`obs_yy - V·obs_xy - obs_xy'·V' + V·obs_xx·V'` (with `V = [C d D]`) to `S_res`.

`S_res` is accumulated into rather than overwritten, so a caller fitting one `R`
from several models can sum their scatter — each contributing with its own
`[C d D]`. Does **not** include the `CD_prior` term: that is one term per
distinct `[C d D]`, added by `_accumulate_cd_prior_scatter!`.
"""
function _accumulate_obs_scatter!(
    S_res::AbstractMatrix{T},
    lds::LinearDynamicalSystem{T,S,O},
    suf::SufficientStatistics{T},
    sws::SmoothWorkspace{T},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:_GaussianNoiseEmission{T}}
    # sws.reg.CD is exactly (p × obs_reg_dim); no view needed.
    V = _pack_obs_V!(sws.reg.CD, lds)

    Vxy = sws.elbo.obs_temp                    # p × p scratch (free post-Q_obs!)
    mul!(Vxy, V, suf.obs_xy)

    S_res .+= suf.obs_yy[].mat
    S_res .-= Vxy
    S_res .-= Vxy'
    #=
    In-place X_A_Xt = V · obs_xx · V'. Mirror PDMats' X_A_Xt: compute
    `VL = V · L` (obs_xx = L·L' via the cached Cholesky) and add
    `VL · VL'` to the upper triangle via a symmetric rank-k BLAS call,
    then reflect upper → lower for exact symmetry. (`mul!` + `Symmetrize!`
    would halve the off-diagonal contribution because gemm can produce
    1-ULP-asymmetric output that averaging then collapses.)
    =#
    VL = sws.reg.Syz                           # (p × obs_reg_dim) scratch
    #=
    See `update_Q!`: `BLAS.trmm!` on the raw upper-stored
    `chol.factors` (with transa='T' since L = U') avoids the
    `LowerTriangular(...)` wrapper alloc that `mul!(VL, V, chol.L)`
    would do.
    =#
    copyto!(VL, V)
    BLAS.trmm!('R', 'U', 'T', 'N', one(T), suf.obs_xx[].chol.factors, VL)
    mul!(S_res, VL, transpose(VL), one(T), one(T))
    return S_res
end

"""
    _accumulate_cd_prior_scatter!(S_res, lds, sws)

Add the `CD_prior` contribution `Wm Λ Wm'` (`Wm = [C d D] - M₀`) to the IW
posterior scale of `R`. One call per distinct `[C d D]`.

`cols` restricts the prior to the columns this unit owns (see
[`_owned_prior_cols`](@ref)); `nothing` is all of them.
"""
function _accumulate_cd_prior_scatter!(
    S_res::AbstractMatrix{T},
    lds::LinearDynamicalSystem{T,S,O},
    sws::SmoothWorkspace{T},
    cols=nothing,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    CD_prior = lds.obs_model.CD_prior
    CD_prior === nothing && return S_res
    V = _pack_obs_V!(sws.reg.CD, lds)
    if _fixed_obs_cols(lds) !== nothing
        cols = _free_obs_cols(lds, size(V, 2), cols)
    end
    if cols === nothing
        Wm = V .- CD_prior.M₀
        S_res .+= Wm * CD_prior.Λ * Wm'
    else
        prior = _restrict_mn_prior(CD_prior, cols)
        Wm = V[:, cols] .- prior.M₀
        S_res .+= Wm * prior.Λ * Wm'
    end
    return S_res
end

"""
    _cd_prior_width(lds) -> Int

Columns `q` of `[C d D]` the `CD_prior` prices (`D + 1 + uy_dim`, fewer for an
inverse-LQR model whose emission may not read the costate), or `0` without one:
what each distinct emission regression adds to the `R` MAP's count under the
normalized matrix-normal prior. See [`_x0_prior_width`](@ref).
"""
function _cd_prior_width(lds::LinearDynamicalSystem, cols=nothing)
    prior = lds.obs_model.CD_prior
    prior === nothing && return 0
    return length(_free_obs_cols(lds, size(prior.Λ, 1), cols))
end

"""
    _project_R_blocks!(R, blocks) -> R

Zero the entries of `R` between channels of different `blocks` (index vectors
partitioning its rows), in place.
"""
function _project_R_blocks!(R::AbstractMatrix{T}, blocks) where {T}
    p = size(R, 1)
    owner = zeros(Int, p)
    for (b, block) in enumerate(blocks), i in block
        owner[i] = b
    end
    @inbounds for j in 1:p, i in 1:p
        owner[i] == owner[j] || (R[i, j] = zero(T))
    end
    return R
end

"""
    _validate_R_blocks(om, obs_dim)

Check an emission's `R_blocks`: a partition of `1:obs_dim` into non-empty
blocks, a starting `R` that is zero between them, and none of the options whose
`R` update is not the blocks of the unconstrained one.
"""
function _validate_R_blocks(om, obs_dim::Int)
    blocks = om.R_blocks
    blocks === nothing && return nothing
    om.R_diagonal &&
        throw(ArgumentError("R_blocks and R_diagonal are two constraints on R; give one"))
    om.R_prior isa KernelIWPrior && throw(
        ArgumentError(
            "R_blocks is not available with a KernelIWPrior on R: its q(R) is one " *
            "inverse-Wishart over every channel",
        ),
    )
    om.depends_on === nothing ||
        throw(ArgumentError("R_blocks is not available with depends_on"))
    isempty(blocks) && throw(ArgumentError("R_blocks is empty"))
    seen = falses(obs_dim)
    for (b, block) in enumerate(blocks)
        isempty(block) && throw(ArgumentError("R_blocks[$b] is empty"))
        for i in block
            1 <= i <= obs_dim ||
                throw(ArgumentError("R_blocks[$b] holds $i, outside 1:$obs_dim (obs_dim)"))
            seen[i] && throw(ArgumentError("R_blocks names observation $i twice"))
            seen[i] = true
        end
    end
    all(seen) || throw(
        ArgumentError(
            "R_blocks must partition 1:$obs_dim; observation $(findfirst(!, seen)) " *
            "is in no block",
        ),
    )
    owner = zeros(Int, obs_dim)
    for (b, block) in enumerate(blocks), i in block
        owner[i] = b
    end
    for j in 1:obs_dim, i in 1:obs_dim
        (owner[i] == owner[j] || iszero(om.R[i, j])) || throw(
            ArgumentError(
                "the starting R is nonzero between R_blocks (entry ($i, $j)); " *
                "zero those entries first",
            ),
        )
    end
    return nothing
end

"""
    _finalize_R!(lds, S_res, N)

Symmetrize an accumulated emission residual scatter and turn it into `R`:
`S_res / N`, the IW MAP under an `IWPrior`, or `E[R⁻¹]⁻¹` of the variational
posterior under a [`KernelIWPrior`](@ref) (which also moves its weights).

`N` is the effective count: bins plus the width of every distinct `CD_prior`
folded into `S_res` ([`_cd_prior_width`](@ref)).
"""
function _finalize_R!(
    lds::LinearDynamicalSystem{T,S,O}, S_res::AbstractMatrix{T}, N::T
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:_GaussianNoiseEmission{T}}
    p = lds.obs_dim
    for j in 2:p, i in 1:(j - 1)
        S_res[j, i] = S_res[i, j]
    end

    R_prior = lds.obs_model.R_prior
    if R_prior === nothing
        S_res ./= N
    elseif R_prior isa KernelIWPrior
        # q(R) = IW(ν + N, Ψ + S); the model holds E[R⁻¹]⁻¹, then the weights move
        _kernel_iw_posterior!(lds.obs_model.R, R_prior, S_res, N)
        return nothing
    else
        S_res .= iw_map(R_prior.Ψ, R_prior.ν, S_res, N, p)
    end
    #= A diagonal R's M-step is the diagonal of the unconstrained one: the
    Gaussian objective in R separates over channels once the off-diagonals are
    pinned at zero, and each channel's maximiser is its own residual variance. =#
    if lds.obs_model.R_diagonal
        for j in 1:p, i in 1:p
            i == j || (S_res[i, j] = zero(T))
        end
    end
    #= A block-diagonal R, likewise: with the entries between blocks pinned at
    zero, `log det R` and `tr(R⁻¹ S)` are sums over the blocks, so the objective
    separates and each block's maximiser is its own block of the unconstrained
    one. The IW MAP keeps that form, `tr(Ψ R⁻¹) = Σ_b tr(Ψ_bb R_b⁻¹)` with the
    count `ν + N + p + 1` shared by the blocks, and so does a `CD_prior`, whose
    `Wm Λ Wm'` and count are already in `S_res` and `N`. (A `KernelIWPrior`
    returned above; it is refused with `R_blocks`.) =#
    blocks = lds.obs_model.R_blocks
    blocks === nothing || _project_R_blocks!(S_res, blocks)
    copyto!(lds.obs_model.R, S_res)
    return nothing
end

function update_R!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    lds.fit_bool[6] || return nothing

    S_res = sws.elbo.obs_work                  # p × p scratch
    fill!(S_res, zero(T))
    _accumulate_obs_scatter!(S_res, lds, suf, sws)
    _accumulate_cd_prior_scatter!(S_res, lds, sws)
    _finalize_R!(lds, S_res, T(suf.obs_n) + T(_cd_prior_width(lds)))
    return nothing
end

"""
    _obs_prior_logdensity(lds, sws) -> T

`log p(θ)` for this model's emission parameters at their current values: the
Inverse-Wishart term for `R` and the matrix-normal term for the stacked
`[C d D]` (paired with `R`). See `_state_prior_logdensity` for why the
MN term belongs in the ELBO rather than only in the M-step.

Called once per observation model, so a composite emission sums it over its
members — each with its own priors and its own sub-workspace scratch. `sws`
supplies the scratch for the stacked `[C d D]`; pass `nothing` to allocate it.
"""
function _obs_prior_logdensity(
    lds::LinearDynamicalSystem{T,S,O}, sws::Union{Nothing,SmoothWorkspace{T}}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    om = lds.obs_model
    total = zero(T)

    om.R_prior === nothing || (total += _covariance_prior_term(om.R, om.R_prior))
    if om.CD_prior !== nothing
        W_cd = _obs_pack_scratch(lds, sws)
        _pack_obs_V!(W_cd, lds)
        if _fixed_obs_cols(lds) === nothing
            total += mn_logprior_term(W_cd, om.R, om.CD_prior)
        else
            free = _free_obs_cols(lds, size(W_cd, 2))
            total += mn_logprior_term(
                W_cd[:, free], om.R, _restrict_mn_prior(om.CD_prior, free)
            )
        end
    end

    return total
end

"""
    observation_loglikelihood!(cc, dyt, _, obs_model, x, y, t[, uy])

Gaussian emission term: `cR - 0.5*||R^{-1/2}(y_t - Cx_t - d - D uy_t)||^2`.
`dyt` is the `obs_dim` residual scratch; the second buffer is unused.
"""
function observation_loglikelihood!(
    cc::SmoothConstants{T},
    dyt::AbstractVector{T},
    ::AbstractVector{T},
    om::GaussianObservationModel{T0},
    x::AbstractMatrix{T},
    y::AbstractMatrix{T0},
    t::Int,
    uy::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Real,T0<:Real}
    C = om.C
    d = om.d

    @views mul!(dyt, C, x[:, t])
    if uy !== nothing
        @views mul!(dyt, om.D, uy[:, t], one(T), one(T))
    end
    @views dyt .= y[:, t] .- dyt .- d
    _whiten!(cc.R_PD.chol, dyt)
    return cc.cR - T(0.5) * sum(abs2, dyt)
end

"""
    observation_gradient!(out, cc, buf, obs_model, x, y, t[, uy])

Gaussian emission gradient: `out = C'R⁻¹ (y_t - Cx_t - d - D uy_t)`, using the
cached `C_inv_R = C'R⁻¹` from `cc`.
"""
function observation_gradient!(
    out::AbstractVector{T},
    cc::SmoothConstants{T},
    buf::AbstractVector{T},
    om::GaussianObservationModel{T0},
    x::AbstractMatrix{T},
    y::AbstractMatrix{T0},
    t::Int,
    uy::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Real,T0<:Real}
    @views mul!(buf, om.C, x[:, t])
    if uy !== nothing
        @views mul!(buf, om.D, uy[:, t], one(T), one(T))
    end
    @views buf .= y[:, t] .- buf .- om.d
    return mul!(out, cc.C_inv_R, buf)
end

"""
    observation_hessian!(out, cc, _, _, obs_model, x, y, t[, α, uy])

Gaussian emission curvature: `out .+= α .* (-C'R⁻¹C)`, using the cached
`yt_given_xt = -C'R⁻¹C` from `cc` — constant in `x`, `y`, and any observation
input. Both scratch buffers and `uy` are unused (accepted for interface parity
with the Poisson curvature, which depends on the rate).
"""
function observation_hessian!(
    out::AbstractMatrix{T},
    cc::SmoothConstants{T},
    ::AbstractVector{T},
    ::AbstractVector{T},
    ::GaussianObservationModel{T0},
    x::AbstractMatrix{T},
    y::AbstractMatrix{T0},
    t::Int,
    α::T=one(T),
    ::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Real,T0<:Real}
    @. out += α * cc.yt_given_xt
    return out
end
