#=============================================================================
Gaussian LDS

    Log-Likelihood: joint_loglikelihood!(ws, lds, x, y)
                    loglikelihood(lds, y; ux, uy)

    Gradient:       gradient!(ws, lds, x, y)
                    gradient_batched!(ws, lds, x, y, ux, uy)

    Hessian:        (generic hessian! lives in continuous_latents.jl;
                    emission kernels in gaussian_observations.jl)

    Smooth:         smooth(lds, y; ux, uy)          — public, allocating
                    smooth!(lds, fs, y, sws[, ux, uy])   — single trial
                    smooth!(lds, tfs, data, sws_pool)    — multi-trial (Data)

    E-Step:         estep!(lds, suf, tfs, data, sws_pool)

    ELBO:           elbo(lds, y; ux, uy)            — public, allocating
                    elbo!(lds, suf, sws, total_entropy)

    M-Step:         mstep!(lds, suf, sws)

    Fit:            fit!(lds, y; ux, uy)

    Public entry points take plain arrays and construct a validated `Data`
    (see `utils/validation.jl`); the multi-trial backend consumes `Data`.
=============================================================================#

"""
Linear Dynamical System (LDS) implementation with Gaussian state and observation models.
This module defines functions specific to the Gaussian observation model: log-likelihoods,
gradients, Hessians, smoothing, the ELBO/sufficient-statistics machinery, and the EM
fit driver. Model-agnostic helpers (parameter extraction, `initialize_FilterSmooth`)
live in `common.jl`; sampling lives in `simulate.jl`.
"""

"""
    joint_loglikelihood!(ws, lds, x, y[, ux, uy])

Per-timestep complete-data log-likelihood of a Gaussian LDS, written into
`ws.opt.ll_vec` (an active-length view is returned — the workspace may be
sized for a longer trial):

- `ll[1]` includes: log p(x₁) + log p(y₁ | x₁)
- `ll[t]` for t≥2 includes: log p(x_t | x_{t-1}, u_{t-1}) + log p(y_t | x_t, uy_t)

Convenience wrapper around the shared per-timestep kernel
`joint_loglikelihood!(ll, ws, cc, lds, x, y, ux, uy)` in
`continuous_latents.jl`; requires `compute_smooth_constants!(ws, lds)` to have
been called. `ux` / `uy` are optional control inputs (`nothing` or zero-row
matrices skip the `B u` / `D uy` terms).
"""
function joint_loglikelihood!(
    ws::SmoothWorkspace{T},
    lds::LinearDynamicalSystem{T0,S,O},
    x::AbstractMatrix{T},
    y::Union{AbstractMatrix{T0},NamedTuple},
    ux::Union{Nothing,AbstractMatrix{T0}}=nothing,
    uy::Union{Nothing,AbstractMatrix{T0},NamedTuple}=nothing,
) where {T<:Real,T0<:Real,S<:AbstractGaussianStateModel{T0},O<:QuadraticEmission{T0}}
    ll_vec = view(ws.opt.ll_vec, 1:_ntsteps(y))
    return joint_loglikelihood!(ll_vec, ws, ws.consts, lds, x, y, ux, uy)
end

# type promotion wrapper for the common case of mixed-type inputs (e.g. Float32 latent states, Float64 observations)
function joint_loglikelihood(
    lds::LinearDynamicalSystem{T,S,O},
    x::AbstractMatrix{XT},
    y::AbstractMatrix{YT},
    ux::Union{Nothing,AbstractMatrix{YT}}=nothing,
    uy::Union{Nothing,AbstractMatrix{YT}}=nothing,
) where {
    T<:Real,
    YT<:Real,
    XT<:Real,
    S<:AbstractGaussianStateModel{T},
    O<:GaussianObservationModel{T},
}
    tsteps = size(y, 2)
    WT = promote_type(T, YT, XT)
    ws = SmoothWorkspace(WT, lds.latent_dim, lds.obs_dim, tsteps)
    compute_smooth_constants!(ws, lds)
    return joint_loglikelihood!(ws, lds, x, y, ux, uy)
end

#=
Length-only Hessian assembly. The BT Hessian for a Gaussian LDS is
observation-independent — its blocks depend only on `A, Q, C, R, P0`
(already cached in `sws` by `compute_smooth_constants!`) and the trial
length. Factored out so the equal-length multi-trial fast path can fill
blocks without constructing dummy `x`/`y` matrices for `hessian!`.
=#
function _fill_hessian_blocks!(
    sws::SmoothWorkspace{T}, sm::AbstractGaussianStateModel, tsteps::Int
) where {T<:Real}
    btd = sws.btd
    _state_hessian_blocks!(btd, sws.consts, sm, tsteps)
    for t in 1:tsteps
        btd.H_diag[t] .+= sws.consts.yt_given_xt
    end
    return nothing
end

"""
    smooth(lds, y; ux=nothing, uy=nothing)

Direct smoothing: posterior mean and covariance of the latent trajectory
given the observations (allocating convenience wrapper; for the in-place
variant see `smooth!`).

# Arguments
- `lds::LinearDynamicalSystem`: The model.
- `y`: observations — a `(obs_dim, T)` matrix (single trial), a
  `(obs_dim, T, ntrials)` array, or a `Vector{<:AbstractMatrix}` of per-trial
  `(obs_dim, T_i)` matrices (ragged lengths allowed).
- `ux` / `uy`: optional dynamics / observation input sequences in the same
  shape family as `y`. Required when `size(state_model.B, 2) > 0` /
  `size(obs_model.D, 2) > 0`.
- `depends_on`: optional `NamedTuple` of per-trial label vectors overriding the
  `depends_on` declared on the models for this call (see the ancillary parameter
  dependency docs). Needed when this dataset's trial count differs from the one
  the labels on the model were written for.

# Returns
For a single-trial (matrix) `y`:
- `x_smooth::Matrix`: smoothed latent means (latent_dim × tsteps).
- `p_smooth::Array{T,3}`: smoothed latent covariances (latent_dim × latent_dim × tsteps).

For multi-trial `y`: `Vector`s of the above, one entry per trial. Trials whose
posterior covariance is the same (equal-length trials of a Gaussian LDS) share
one `p_smooth` array: copy it before changing it in place.
"""
function smooth(
    lds::LinearDynamicalSystem{T,S,O},
    y::CompositeObservations{T};
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    depends_on::Union{Nothing,NamedTuple}=nothing,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    #= A warped member needs its embedding refreshed before anything Gaussian
    runs; see `fit_spline_composite.jl` for why this is a run-time branch rather
    than dispatch. =#
    if _warped_route(lds, depends_on)
        return _spline_composite_smooth(lds, y, ux0, ux, uy)
    end
    data = Data(lds, y; ux0=ux0, ux=ux, uy=uy)
    grp = parameter_grouping(lds, length(data.tsteps); depends_on=depends_on, y=data.y)
    grp === nothing || return _grouped_smooth(lds, data, grp, y)
    tfs = _smooth_data(lds, data)
    return _collect_smooth_output(tfs, y)
end

#=
Shared allocating-smooth driver: build a TrialFilterSmooth + workspace pool
and run the multi-trial smoother over a validated `Data`. The pool is capped
at the trial count — workspaces beyond `ntrials` would never be touched
(`smooth!` chunks trials over `min(ntrials, length(pool))` tasks), and each
one carries O(D²·T) of block-tridiagonal storage.
=#
function _smooth_data(
    lds::LinearDynamicalSystem{T,S,O}, data::Data{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tfs = initialize_FilterSmooth(
        lds, data.tsteps; cov_alias=_shares_covariance(lds, data)
    )::TrialFilterSmooth{T}
    npool = min(Threads.maxthreadid(), length(data.tsteps))
    sws_pool = [
        SmoothWorkspace(T, lds.latent_dim, _ws_obs_dim(lds), maximum(data.tsteps)) for
        _ in 1:npool
    ]
    smooth!(lds, tfs, data, sws_pool)
    return tfs
end

#=
Whether the multi-trial `smooth!` below will point every trial's `p_smooth` /
`p_smooth_tt1` at one shared array (its equal-length fast path), so that the
per-trial arrays need not be allocated (`cov_alias`). Mirrors the branches
`smooth!` takes before that path; at `latent_dim² · T` numbers per array per
trial, allocating them anyway dominates the memory of `smooth`, `elbo` and
`trial_elbos` on many trials.
=#
function _shares_covariance(
    lds::LinearDynamicalSystem{T,S,O}, data::Data{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tsteps = data.tsteps
    return length(tsteps) > 1 &&
           all(==(tsteps[1]), tsteps) &&
           !_has_cost_offsets(data) &&
           !_has_switches(lds)
end
_shares_covariance(lds, data) = false

#=
Public-shape return convention for `smooth`: matrix in → matrix out
(single trial); vector / 3-D array in → per-trial vectors out. The `y`
argument is only inspected for its container type.

Single trial returns the (function-local) smoother arrays directly; the
multi-trial path must copy because the equal-length fast path aliases every
trial's `p_smooth` to shared workspace storage.
=#
function _collect_smooth_output(tfs::TrialFilterSmooth{T}, y::AbstractMatrix) where {T}
    fs = tfs[1]
    return fs.x_smooth, fs.p_smooth
end

function _collect_smooth_output(tfs::TrialFilterSmooth{T}, y) where {T}
    N = length(tfs)
    xs = Vector{Matrix{T}}(undef, N)
    Ps = Vector{Array{T,3}}(undef, N)
    # Trials that share a covariance get one copy of it, not one each.
    copies = IdDict{Array{T,3},Array{T,3}}()
    for n in 1:N
        fs = tfs[n]
        xs[n] = copy(fs.x_smooth)
        Ps[n] = get!(() -> copy(fs.p_smooth), copies, fs.p_smooth)
    end
    return xs, Ps
end

"""
    smooth!(lds, fs, y, sws::SmoothWorkspace)

Low-allocation smoothing using `SmoothWorkspace`. Uses a direct single-step
Newton solver (since the Gaussian LDS has a quadratic log-likelihood),
exploiting the block tridiagonal structure of the Hessian for efficient solving.
"""
function smooth!(
    lds::LinearDynamicalSystem{T,S,O},
    fs::FilterSmooth{T},
    y::Union{AbstractMatrix{T},NamedTuple},
    sws::SmoothWorkspace{T},
    ux::AbstractMatrix{T},
    uy::Union{AbstractMatrix{T},NamedTuple},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tsteps, D = _ntsteps(y), lds.latent_dim
    n_active = D * tsteps
    btd = sws.btd

    compute_smooth_constants!(sws, lds)

    # Workspace buffers may be sized for a longer trial; take active-length views.
    X0 = view(sws.opt.X0, 1:n_active)
    grad_vec = view(sws.opt.grad_vec, 1:n_active)
    neg_diag_v = view(btd.neg_diag, 1:tsteps)
    neg_sub_v = view(btd.neg_sub, 1:(tsteps - 1))
    neg_super_v = view(btd.neg_super, 1:(tsteps - 1))

    # Warm-start from previous E[z].
    copyto!(X0, fs.E_z)

    x_mat = reshape(X0, D, tsteps)
    gradient!(sws, lds, x_mat, y, ux, uy)
    # grad_vec = -gradient (minimize negative log-likelihood)
    for t in 1:tsteps, i in 1:D
        sws.opt.grad_vec[(t - 1) * D + i] = -sws.opt.grad_buf[i, t]
    end

    # Hessian is independent of `ux`/`uy` (linear-Gaussian model has identical
    # precision blocks regardless of input means).
    hessian!(sws, lds, x_mat, y)
    _negate_blocks!(btd, tsteps)

    # Save x_old in fs.x_smooth before we overwrite sws.opt.X0 with the Newton step.
    fs.x_smooth .= x_mat

    #=
    SPD path: smoother's negated Hessian is PSD at the MAP, and the
    sub/super blocks are transposes of each other (Hessian is
    symmetric). Up to `latent_dim = 32` this routes to LAPACK's
    `pbsv` which is 30-60× faster than the general block-Thomas code.
    =#
    block_tridiagonal_solve_spd!(X0, neg_sub_v, neg_diag_v, neg_super_v, grad_vec, btd)

    step_mat = reshape(X0, D, tsteps)
    fs.x_smooth .-= step_mat

    logdet_precision = block_tridiagonal_inverse_logdet!(
        fs.p_smooth, fs.p_smooth_tt1, neg_sub_v, neg_diag_v, neg_super_v, btd
    )

    fs.entropy = gaussian_entropy_from_logdet(logdet_precision, n_active)

    @views for i in 1:tsteps
        Symmetrize!(fs.p_smooth[:, :, i])
    end

    return fs
end

# Backward-compatible no-input overload (zero-row ux/uy).
function smooth!(
    lds::LinearDynamicalSystem{T,S,O},
    fs::FilterSmooth{T},
    y::Union{AbstractMatrix{T},NamedTuple},
    sws::SmoothWorkspace{T},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tsteps = _ntsteps(y)
    ux = zeros(T, 0, tsteps)
    uy = _zero_uy(lds, tsteps)
    return smooth!(lds, fs, y, sws, ux, uy)
end

"""
    smooth!(lds, tfs, data::Data, sws_pool)

Low-allocation multi-trial smoothing. Trials are grouped by length, partitioned
into chunks, and run in parallel via OhMyThreads' `tforeach`; each chunk owns
one workspace from `sws_pool`, indexed by chunk position rather than
`threadid()` (see
https://julialang.org/blog/2023/07/PSA-dont-use-threadid/).

# Arguments
- `lds::LinearDynamicalSystem`
- `tfs::TrialFilterSmooth`: one `FilterSmooth` per trial, sized at each trial's length
- `data::Data`: validated per-trial observations + inputs (see `Data(lds, y; ux, uy)`)
- `sws_pool::Vector{SmoothWorkspace{T}}`: chunk-local workspaces, each sized at
  `max(T_i)`
"""
function smooth!(
    lds::LinearDynamicalSystem{T,S,O},
    tfs::TrialFilterSmooth{T},
    data::Data{T},
    sws_pool::Vector{SmoothWorkspace{T}},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    y = data.y
    ux = data.ux
    uy = data.uy
    ntrials = length(data.tsteps)

    if ntrials == 1
        smooth!(
            _trial_model(lds, data, 1),
            tfs[1],
            _trial(y, 1),
            sws_pool[1],
            ux[1],
            _trial(uy, 1),
        )
        return tfs
    end

    #=
    Per-trial cost-schedule offsets (LQR only). The smoothed covariance depends on
    which stretch of the schedule a trial reads, so it is shared only by trials of
    one length *and* one offset, and the leading blocks of different lengths agree
    only when their offsets do. None of the shortcuts below hold, so each
    (length, offset) bucket runs its own covariance pass.
    =#
    _has_cost_offsets(data) && return _smooth_offset_buckets!(lds, tfs, data, sws_pool)
    #= Schedule boundaries make the precision depend on whether a trial crosses
    each switch, so lengths no longer share a prefix and the batched mean pass
    (which has no boundary terms) does not apply; the bucket path reads the
    per-trial kernels throughout. =#
    _has_switches(lds) && return _smooth_offset_buckets!(lds, tfs, data, sws_pool)
    #= A `:causal` LQR model's transition at step `t` depends on the steps left
    (its Riccati sweep runs back from the trial's own end), so trials of
    different lengths share no leading blocks either: the ragged prefix
    shortcut below would smooth every shorter trial with the longest one's
    dynamics. Equal lengths keep the batched path. =#
    if _time_to_go_dynamics(lds) && !all(==(data.tsteps[1]), data.tsteps)
        return _smooth_offset_buckets!(lds, tfs, data, sws_pool)
    end

    #=
    Equal-length fast path: the BT Hessian (and its inverse) is observation-
    independent, so the smoothed covariance is identical across trials. Run
    the cov pass once on `sws_pool[1]`, alias each FilterSmooth's
    `p_smooth` / `p_smooth_tt1` to the shared storage, then do gradient-and-
    solve per trial in parallel.
    =#
    T1 = data.tsteps[1]
    all_equal = all(==(T1), data.tsteps)

    if all_equal
        #=
        `_precompute_shared_cov!` populates `sws_pool[1]`'s smoothing constants
        (`R_PD`/`Q_PD`/`P0_PD`/`C_inv_R`/`A_inv_Q`/…), the `btd.neg_*` blocks,
        and the BT forward-sweep LU cache (`btd.LU_factors`/`LU_ipivs`/`D`).
        Per-chunk back-subs and gradient evaluations read from that same
        workspace (no mutation), so it's safe to share across parallel chunks.
        =#
        shared_entropy = _precompute_shared_cov!(sws_pool[1], lds, T1)
        source_sws = sws_pool[1]
        for trial in 1:ntrials
            tfs[trial].p_smooth = source_sws.agg.p_smooth_shared
            tfs[trial].p_smooth_tt1 = source_sws.agg.p_smooth_tt1_shared
            tfs[trial].entropy = shared_entropy
        end

        #=
        Batched mean pass: when `sws_pool[1]` was constructed with the right
        `ntrials` (it then carries a `BatchedBuffers`), every per-trial
        Newton step collapses into a single `(D*T) × N` matrix-RHS
        backsubst, doing the same total math as the per-trial loop below but
        with BLAS-3 dispatch.
        =#
        bat = source_sws.batched
        if bat !== nothing && size(bat.x_mat, 3) == ntrials && isempty(lds.state_model.B0)
            if !bat.data_valid[]
                _populate_batched_data!(source_sws, data)
            end
            _smooth_mean_only_batched!(lds, tfs, source_sws)
            return tfs
        end

        ntasks = min(ntrials, length(sws_pool))
        let chunksize = cld(ntrials, ntasks)
            tforeach(1:ntasks) do i
                lo = (i - 1) * chunksize + 1
                hi = min(i * chunksize, ntrials)
                lo > hi && return nothing
                sws = sws_pool[i]
                for trial in lo:hi
                    _smooth_mean_only!(
                        _trial_model(lds, data, trial),
                        tfs[trial],
                        _trial(y, trial),
                        sws,
                        ux[trial],
                        _trial(uy, trial),
                        source_sws,
                    )
                end
            end
        end
        return tfs
    end

    # The precision is also shared by trials of the same length in a ragged
    # dataset. Reuse its factorization and covariance within each length bucket
    # instead of recomputing them for every trial. The covariance arrays must be
    # copied once per bucket: the source workspace is reused for the next length.
    by_length = Dict{Int,Vector{Int}}()
    for (trial, tsteps) in enumerate(data.tsteps)
        push!(get!(by_length, tsteps, Int[]), trial)
    end
    #=
    Nearly-distinct lengths leave most buckets with one or two trials, so the
    per-bucket covariance pass — the `O(T D³)` part — is the work. With a second
    workspace to hold it, the forward half of that pass is shared by every
    length and the buckets run in parallel; see `_smooth_ragged_prefix!`.
    =#
    if length(sws_pool) >= 2
        return _smooth_ragged_prefix!(lds, tfs, data, sws_pool, by_length)
    end
    bucket_sws = sws_pool[1]
    for tsteps in unique(data.tsteps)
        trials = by_length[tsteps]
        if length(trials) == 1
            _smooth_bucket!(lds, tfs, data, bucket_sws, sws_pool, tsteps, trials)
            continue
        end
        shared_entropy = _precompute_shared_cov!(bucket_sws, lds, tsteps)
        shared_p, shared_p_tt1 = _bucket_cov_storage(
            tfs[first(trials)], bucket_sws, sws_pool, tsteps
        )
        for trial in trials
            tfs[trial].p_smooth = shared_p
            tfs[trial].p_smooth_tt1 = shared_p_tt1
            tfs[trial].entropy = shared_entropy
        end
        ntasks = min(length(trials), length(sws_pool))
        let chunksize = cld(length(trials), ntasks),
            trials = trials,
            bucket_sws = bucket_sws

            tforeach(1:ntasks) do i
                lo = (i - 1) * chunksize + 1
                hi = min(i * chunksize, length(trials))
                lo > hi && return nothing
                sws = sws_pool[i]
                for j in lo:hi
                    local trial = trials[j]
                    _smooth_mean_only!(
                        _trial_model(lds, data, trial),
                        tfs[trial],
                        _trial(y, trial),
                        sws,
                        ux[trial],
                        _trial(uy, trial),
                        bucket_sws,
                    )
                end
            end
        end
    end

    return tfs
end

"""
    _smooth_offset_buckets!(lds, tfs, data, sws_pool)

Smooth a dataset whose trials start at different places on an LQR cost schedule.

Trials are bucketed by `(length, offset)`: the block-tridiagonal precision, and so
the smoothed covariance, is the same for every trial in a bucket and for no other.
Each bucket does a whole covariance pass on one workspace, with the bucket's
offset applied to the model, then the per-trial mean solves against it. Buckets
run in parallel, largest first, one workspace each; a dataset whose trials all
fall in a few buckets therefore parallelizes less than the equal-length path does.

For ordinary LQR trials with many starts but few endpoints, the backward Schur
complements after the first block are shared within each endpoint. In that case
one backward sweep per endpoint replaces the full factorization per bucket;
each bucket adds its initial-prior block and a forward covariance recursion.
Schedule boundaries and time-to-go dynamics keep their independent bucket path.
"""
function _smooth_offset_buckets!(
    lds::LinearDynamicalSystem{T,S,O},
    tfs::TrialFilterSmooth{T},
    data::Data{T},
    sws_pool::Vector{SmoothWorkspace{T}},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    by_bucket = Dict{Tuple{Int,Int},Vector{Int}}()
    for (trial, tsteps) in enumerate(data.tsteps)
        push!(get!(by_bucket, (tsteps, _trial_cost_offset(data, trial)), Int[]), trial)
    end
    # Variable starts at a common endpoint share a suffix of their precision.
    # The ordinary forward prefix cannot be reused here, but a backward sweep
    # can: only the first block changes with the initial-state prior.
    if length(sws_pool) >= 2 &&
        minimum(data.tsteps) >= 2 &&
        !_has_switches(lds) &&
        !_time_to_go_dynamics(lds)
        by_end = Dict{Int,Vector{Pair{Tuple{Int,Int},Vector{Int}}}}()
        for bucket in by_bucket
            h, off = bucket.first
            push!(get!(by_end, h + off, Pair{Tuple{Int,Int},Vector{Int}}[]), bucket)
        end
        if length(by_bucket) >= 2length(by_end)
            for endpoint in sort!(collect(keys(by_end)))
                _smooth_shared_suffix!(lds, tfs, data, sws_pool, by_end[endpoint])
            end
            return tfs
        end
    end
    buckets = sort!(collect(by_bucket); by=b -> (-b.first[1], b.first[2]))
    ntasks = min(length(buckets), length(sws_pool))
    free = Channel{SmoothWorkspace{T}}(ntasks)
    foreach(i -> put!(free, sws_pool[i]), 1:ntasks)
    tforeach(buckets; scheduler=:greedy, ntasks=ntasks) do bucket
        (tsteps, offset), trials = bucket
        ws = take!(free)
        try
            _smooth_bucket!(
                _with_cost_offset(lds, offset), tfs, data, ws, sws_pool, tsteps, trials
            )
        finally
            put!(free, ws)
        end
        return nothing
    end
    return tfs
end

# The reverse counterpart of `_prefix_forward!`. At a common schedule endpoint
# every block after the first is independent of the trial's start. `D[i]` now
# holds K_i^-1 A_{i-1}, where K_i is the backward Schur complement, and the
# workspace's covariance buffer temporarily holds K_i^-1.
function _suffix_backward!(
    src::SmoothWorkspace{T}, lds::LinearDynamicalSystem, h::Int
) where {T<:Real}
    compute_smooth_constants!(src, lds)
    _fill_hessian_blocks!(src, lds.state_model, h)
    btd = src.btd
    _negate_blocks!(btd, h)
    invs = src.agg.p_smooth_shared::Array{T,3}
    logs = zeros(T, h + 1)
    for i in h:-1:2
        Mi = btd.chol_factors[i]
        copyto!(Mi, btd.neg_diag[i])
        i == h || mul!(Mi, btd.neg_super[i], btd.D[i + 1], -one(T), one(T))
        F = cholesky!(Symmetric(Mi, :U))
        acc = logs[i + 1]
        for j in 1:(btd.block_size)
            acc += 2log(Mi[j, j])
        end
        logs[i] = acc
        ldiv!(btd.D[i], F, btd.neg_sub[i - 1])
        Ki_inv = tview(invs, :, :, i)
        copyto!(Ki_inv, btd.Ibs)
        ldiv!(F, Ki_inv)
    end
    return logs
end

function _bucket_from_suffix!(
    ws::SmoothWorkspace{T},
    src::SmoothWorkspace{T},
    lds::LinearDynamicalSystem,
    h::Int,
    shift::Int,
    logs::AbstractVector{T},
) where {T<:Real}
    _mirror_smooth_constants!(ws, src, lds)
    _fill_hessian_blocks!(ws, lds.state_model, h)
    btd = ws.btd
    _negate_blocks!(btd, h)
    for i in 2:h
        copyto!(btd.chol_factors[i], src.btd.chol_factors[shift + i])
        copyto!(btd.D[i], src.btd.D[shift + i])
    end
    M1 = btd.chol_factors[1]
    copyto!(M1, btd.neg_diag[1])
    h == 1 || mul!(M1, btd.neg_super[1], btd.D[2], -one(T), one(T))
    F = cholesky!(Symmetric(M1, :U))
    logdet_precision = logs[shift + 2]
    for j in 1:(btd.block_size)
        logdet_precision += 2log(M1[j, j])
    end
    P = ws.agg.p_smooth_shared::Array{T,3}
    Q = ws.agg.p_smooth_tt1_shared::Array{T,3}
    copyto!(tview(P, :, :, 1), btd.Ibs)
    ldiv!(F, tview(P, :, :, 1))
    fill!(tview(Q, :, :, 1), zero(T))
    for i in 2:h
        Pi, Qi = tview(P, :, :, i), tview(Q, :, :, i)
        mul!(Qi, btd.D[i], tview(P, :, :, i - 1), -one(T), zero(T))
        copyto!(Pi, tview(src.agg.p_smooth_shared, :, :, shift + i))
        mul!(Pi, Qi, transpose(btd.D[i]), -one(T), one(T))
    end
    for i in 1:h
        Symmetrize!(tview(P, :, :, i))
    end
    return gaussian_entropy_from_logdet(logdet_precision, lds.latent_dim * h)
end

# Solve against a backward factorization, using the same storage as the ordinary
# forward solve. The first pass goes from the end to the start; substitution
# then goes forward. No factorization is repeated for a design's mean.
function _backsubst_suffix!(x, b, btd, h::Int)
    d = btd.block_size
    for i in h:-1:1
        xi = view(x, ((i - 1) * d + 1):(i * d))
        copyto!(xi, view(b, ((i - 1) * d + 1):(i * d)))
        if i < h
            mul!(
                xi,
                btd.neg_super[i],
                view(x, (i * d + 1):((i + 1) * d)),
                -one(eltype(x)),
                one(eltype(x)),
            )
        end
        F = LinearAlgebra.Cholesky(btd.chol_factors[i], 'U', 0)
        ldiv!(F, xi)
    end
    for i in 2:h
        mul!(
            view(x, ((i - 1) * d + 1):(i * d)),
            btd.D[i],
            view(x, ((i - 2) * d + 1):((i - 1) * d)),
            -one(eltype(x)),
            one(eltype(x)),
        )
    end
    return x
end

function _smooth_shared_suffix!(lds, tfs, data, pool, buckets)
    sort!(buckets; by=b -> -b.first[1])
    hmax, offmin = first(buckets).first
    src = pool[1]
    logs = _suffix_backward!(src, _with_cost_offset(lds, offmin), hmax)
    workers = pool[2:end]
    ntasks = min(length(buckets), length(workers))
    free = Channel{eltype(pool)}(ntasks)
    foreach(i -> put!(free, workers[i]), 1:ntasks)
    tforeach(buckets; scheduler=:greedy, ntasks=ntasks) do bucket
        (h, off), trials = bucket
        ws = take!(free)
        try
            model = _with_cost_offset(lds, off)
            entropy = _bucket_from_suffix!(ws, src, model, h, off - offmin, logs)
            p, q = _bucket_cov_storage(tfs[first(trials)], ws, pool, h)
            for trial in trials
                tfs[trial].p_smooth = p
                tfs[trial].p_smooth_tt1 = q
                tfs[trial].entropy = entropy
                _smooth_mean_only!(
                    _trial_model(lds, data, trial),
                    tfs[trial],
                    _trial(data.y, trial),
                    ws,
                    data.ux[trial],
                    _trial(data.uy, trial),
                    ws;
                    reverse=true,
                )
            end
        finally
            put!(free, ws)
        end
    end
    return tfs
end

"""
    _bucket_cov_storage(fs, sws, sws_pool, tsteps) -> (p_smooth, p_smooth_tt1)

Copy a length bucket's shared covariance out of `sws` — which the next bucket
will overwrite — into arrays the bucket's trials can alias.

The arrays of the bucket's first trial are reused when they already have the
bucket's shape and are not a pool workspace's own buffer (which the equal-length
path aliases trials to, and which this pass may overwrite). After one E-step every
trial of the bucket aliases them, so from then on nothing is allocated here. That
matters where the same `tfs` is re-smoothed many times at new parameters, as the
terminal-conditioning probe is on every objective evaluation of an M-step.
Trials of different lengths never share a bucket, so a reused array is only ever
shared by trials that should share it.
"""
function _bucket_cov_storage(
    fs::FilterSmooth{T},
    sws::SmoothWorkspace{T},
    sws_pool::Vector{SmoothWorkspace{T}},
    tsteps::Int,
) where {T<:Real}
    src_p = view(sws.agg.p_smooth_shared::Array{T,3}, :, :, 1:tsteps)
    src_q = view(sws.agg.p_smooth_tt1_shared::Array{T,3}, :, :, 1:tsteps)
    p = fs.p_smooth::Array{T,3}
    q = fs.p_smooth_tt1::Array{T,3}
    function in_pool(a)
        return any(
            ws -> a === ws.agg.p_smooth_shared || a === ws.agg.p_smooth_tt1_shared, sws_pool
        )
    end
    if size(p) == size(src_p) &&
        size(q) == size(src_q) &&
        p !== q &&
        !in_pool(p) &&
        !in_pool(q)
        copyto!(p, src_p)
        copyto!(q, src_q)
        return p, q
    end
    return copy(src_p), copy(src_q)
end

"""
    _prefix_forward!(src, lds, tmax) -> logprefix

The length-independent half of every bucket's covariance pass, run once.

The negated Hessian of a trial of length `h` agrees with that of the longest
trial on every block before `h`: the state blocks are indexed forward from
`t = 1` (a cost schedule too), and only the last diagonal block — no outgoing
transition, plus any terminal factor — depends on where the trial ends. The
forward sweep of [`block_tridiagonal_inverse_logdet!`](@ref) therefore produces
the same Schur-complement factors `chol_factors[i]`, the same `D[i+1] = Mᵢ⁻¹Cᵢ`
and the same inverses `Mᵢ⁻¹` for `i < h` whatever `h` is. This runs that sweep
over blocks `1 … tmax-1` of the longest trial on `src`, keeps the inverses in
`src.agg.p_smooth_shared` (scratch on this path — no trial aliases a pool
buffer), and returns the running log-determinant after each block.

Every operation is the one the per-bucket sweep performs, in the same order, so
a bucket completed from this prefix is bit-for-bit the bucket computed alone.
"""
function _prefix_forward!(
    src::SmoothWorkspace{T}, lds::LinearDynamicalSystem{T,S,O}, tmax::Int
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    compute_smooth_constants!(src, lds)
    _fill_hessian_blocks!(src, lds.state_model, tmax)
    btd = src.btd
    _negate_blocks!(btd, tmax)
    D = btd.D
    Minv = src.agg.p_smooth_shared::Array{T,3}
    fill!(D[1], zero(T))
    logprefix = Vector{T}(undef, max(tmax - 1, 0))
    acc = zero(T)
    for i in 1:(tmax - 1)
        Ai = i == 1 ? btd.Z : btd.neg_sub[i - 1]
        Mi = btd.chol_factors[i]
        copyto!(Mi, btd.neg_diag[i])
        mul!(Mi, Ai, D[i], -one(T), one(T))
        F = cholesky!(Symmetric(Mi, :U))
        for j in 1:(btd.block_size)
            acc += 2 * log(Mi[j, j])
        end
        logprefix[i] = acc
        ldiv!(D[i + 1], F, btd.neg_super[i])
        Mi_inv = tview(Minv, :, :, i)
        copyto!(Mi_inv, btd.Ibs)
        ldiv!(LinearAlgebra.Cholesky{T,Matrix{T}}(Mi, 'U', 0), Mi_inv)
    end
    return logprefix
end

"""
    _bucket_from_prefix!(ws, src, lds, h, logprefix) -> entropy

What `_precompute_shared_cov!(ws, lds, h)` computes — the covariance of a
length-`h` trial in `ws.agg.p_smooth_shared` / `p_smooth_tt1_shared`, and in
`ws.btd` the complete factorization `block_tridiagonal_backsubst!` reads — but
completed from the shared forward prefix on `src` (see
[`_prefix_forward!`](@ref)) instead of recomputed.

The per-bucket work drops to the last block's factorization, an `O(h D²)` copy
of the prefix factors, and the backward covariance recursion: two block products
per step, against the three products and a Cholesky solve pair the full pass
spends there and in the forward sweep.
"""
function _bucket_from_prefix!(
    ws::SmoothWorkspace{T},
    src::SmoothWorkspace{T},
    lds::LinearDynamicalSystem{T,S,O},
    h::Int,
    logprefix::AbstractVector{T},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    _mirror_smooth_constants!(ws, src, lds)
    _fill_hessian_blocks!(ws, lds.state_model, h)
    btd = ws.btd
    sbtd = src.btd
    _negate_blocks!(btd, h)
    for i in 1:(h - 1)
        copyto!(btd.chol_factors[i], sbtd.chol_factors[i])
        copyto!(btd.D[i + 1], sbtd.D[i + 1])
    end

    # Last block: the only factor that depends on the length.
    Mh = btd.chol_factors[h]
    copyto!(Mh, btd.neg_diag[h])
    mul!(Mh, btd.neg_sub[h - 1], btd.D[h], -one(T), one(T))
    cholesky!(Symmetric(Mh, :U))
    logdet_precision = logprefix[h - 1]
    for j in 1:(btd.block_size)
        logdet_precision += 2 * log(Mh[j, j])
    end

    # Backward recursion of `block_tridiagonal_inverse_logdet!`, with each
    # `Mᵢ⁻¹` read from the prefix rather than solved for again.
    P = ws.agg.p_smooth_shared::Array{T,3}
    Q = ws.agg.p_smooth_tt1_shared::Array{T,3}
    Minv = src.agg.p_smooth_shared::Array{T,3}
    @views begin
        copyto!(P[:, :, h], btd.Ibs)
        ldiv!(LinearAlgebra.Cholesky{T,Matrix{T}}(Mh, 'U', 0), P[:, :, h])
        for i in h:-1:2
            mul!(Q[:, :, i], P[:, :, i], transpose(btd.D[i]), -one(T), zero(T))
            copyto!(P[:, :, i - 1], Minv[:, :, i - 1])
            mul!(P[:, :, i - 1], btd.D[i], Q[:, :, i], -one(T), one(T))
        end
    end
    for i in 1:h
        Symmetrize!(tview(P, :, :, i))
    end
    return gaussian_entropy_from_logdet(logdet_precision, lds.latent_dim * h)
end

"""
    _smooth_bucket!(lds, tfs, data, sws, sws_pool, tsteps, trials, prefix)

Smooth every trial of one length bucket on workspace `sws`: the shared
covariance once, then each trial's mean against its factorization. `prefix`
is `(src, logprefix)` from [`_prefix_forward!`](@ref), or `nothing` to run the
whole covariance pass on `sws`.

A bucket of one trial goes the same way. The single-trial `smooth!` would solve
for the mean with a banded factorization and then factor the same precision a
second time for the covariance; here the covariance pass's factors serve both.
"""
function _smooth_bucket!(
    lds::LinearDynamicalSystem{T,S,O},
    tfs::TrialFilterSmooth{T},
    data::Data{T},
    sws::SmoothWorkspace{T},
    sws_pool::Vector{SmoothWorkspace{T}},
    tsteps::Int,
    trials::Vector{Int},
    prefix=nothing,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    y, ux, uy = data.y, data.ux, data.uy
    shared_entropy = if prefix === nothing
        _precompute_shared_cov!(sws, lds, tsteps)
    else
        _bucket_from_prefix!(sws, prefix[1], lds, tsteps, prefix[2])
    end
    shared_p, shared_p_tt1 = _bucket_cov_storage(tfs[first(trials)], sws, sws_pool, tsteps)
    for trial in trials
        tfs[trial].p_smooth = shared_p
        tfs[trial].p_smooth_tt1 = shared_p_tt1
        tfs[trial].entropy = shared_entropy
    end
    for trial in trials
        _smooth_mean_only!(
            _trial_model(lds, data, trial),
            tfs[trial],
            _trial(y, trial),
            sws,
            ux[trial],
            _trial(uy, trial),
            sws,
        )
    end
    return nothing
end

"""
    _smooth_ragged_prefix!(lds, tfs, data, sws_pool, by_length)

Ragged multi-trial smoothing with the forward half of every bucket's covariance
pass shared ([`_prefix_forward!`](@ref) on `sws_pool[1]`) and the rest spread
over the other workspaces.

With at least as many buckets as worker workspaces, each task takes a workspace,
completes whole buckets on it and hands it back; buckets are issued longest
first, so the last to finish are the cheapest. With fewer, the buckets run one
at a time and each bucket's per-trial mean solves are split across the workers
instead — the shape of a dataset with a few lengths and many trials each.

Every trial's arithmetic is the same on either schedule and on any workspace, so
the result does not depend on the thread count.
"""
function _smooth_ragged_prefix!(
    lds::LinearDynamicalSystem{T,S,O},
    tfs::TrialFilterSmooth{T},
    data::Data{T},
    sws_pool::Vector{SmoothWorkspace{T}},
    by_length::Dict{Int,Vector{Int}},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    y, ux, uy = data.y, data.ux, data.uy
    src = sws_pool[1]
    workers = sws_pool[2:end]
    logprefix = _prefix_forward!(src, lds, maximum(keys(by_length)))
    prefix = (src, logprefix)
    buckets = sort!(collect(by_length); by=b -> (-b.first, -length(b.second)))

    if length(workers) > 1 && length(buckets) >= length(workers)
        free = Channel{SmoothWorkspace{T}}(length(workers))
        foreach(ws -> put!(free, ws), workers)
        tforeach(buckets; scheduler=:greedy, ntasks=length(workers)) do bucket
            ws = take!(free)
            try
                _smooth_bucket!(
                    lds, tfs, data, ws, sws_pool, bucket.first, bucket.second, prefix
                )
            finally
                put!(free, ws)
            end
            return nothing
        end
        return tfs
    end

    bucket_ws = workers[1]
    for (tsteps, trials) in buckets
        if length(trials) == 1 || length(workers) == 1
            _smooth_bucket!(lds, tfs, data, bucket_ws, sws_pool, tsteps, trials, prefix)
            continue
        end
        shared_entropy = _bucket_from_prefix!(bucket_ws, src, lds, tsteps, logprefix)
        shared_p, shared_p_tt1 = _bucket_cov_storage(
            tfs[first(trials)], bucket_ws, sws_pool, tsteps
        )
        for trial in trials
            tfs[trial].p_smooth = shared_p
            tfs[trial].p_smooth_tt1 = shared_p_tt1
            tfs[trial].entropy = shared_entropy
        end
        ntasks = min(length(trials), length(workers))
        chunksize = cld(length(trials), ntasks)
        tforeach(1:ntasks) do i
            lo = (i - 1) * chunksize + 1
            hi = min(i * chunksize, length(trials))
            lo > hi && return nothing
            ws = workers[i]
            for j in lo:hi
                trial = trials[j]
                _smooth_mean_only!(
                    _trial_model(lds, data, trial),
                    tfs[trial],
                    _trial(y, trial),
                    ws,
                    ux[trial],
                    _trial(uy, trial),
                    bucket_ws,
                )
            end
            return nothing
        end
    end
    return tfs
end

"""
    _precompute_shared_cov!(sws, lds, tsteps)

Fill `sws.agg.p_smooth_shared` and `sws.agg.p_smooth_tt1_shared` with the smoothed
covariance and lag-1 cross-covariance for a single trial of length `tsteps`
(any trial; the result is shared across all equal-length trials). Returns
the per-trial Gaussian entropy contribution `H[q(x_{1:T} | y)]`, which is
identical for every trial because it depends only on the covariances.
"""
function _precompute_shared_cov!(
    sws::SmoothWorkspace{T}, lds::LinearDynamicalSystem{T,S,O}, tsteps::Int
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    D = lds.latent_dim
    btd = sws.btd
    # Hoist `p_smooth_shared` with a concrete eltype so the `Symmetrize!`
    # call below stays in JET's typed union branch (JET can't propagate `T`
    # through `maybeview` without the assertion).
    p_smooth_shared = sws.agg.p_smooth_shared::Array{T,3}

    compute_smooth_constants!(sws, lds)
    _fill_hessian_blocks!(sws, lds.state_model, tsteps)
    _negate_blocks!(btd, tsteps)

    neg_diag_v = view(btd.neg_diag, 1:tsteps)
    neg_sub_v = view(btd.neg_sub, 1:(tsteps - 1))
    neg_super_v = view(btd.neg_super, 1:(tsteps - 1))

    p_smooth_v = view(p_smooth_shared, :, :, (1:tsteps))
    p_smooth_tt1_v = view((sws.agg.p_smooth_tt1_shared::Array{T,3}), :, :, (1:tsteps))

    logdet_precision = block_tridiagonal_inverse_logdet!(
        p_smooth_v, p_smooth_tt1_v, neg_sub_v, neg_diag_v, neg_super_v, btd
    )

    for i in 1:tsteps
        Symmetrize!(tview(p_smooth_shared, :, :, i))
    end

    return gaussian_entropy_from_logdet(logdet_precision, D * tsteps)
end

"""
    _smooth_mean_only!(lds, fs, y, sws, ux, uy, source_sws)

Per-trial Newton step that **assumes**:

- `fs.p_smooth` / `fs.p_smooth_tt1` are already filled (by
  `_precompute_shared_cov!`),
- `source_sws.btd` contains the **forward-sweep LU cache**, the modified
  upper diagonals `D[i+1]`, and the negated Hessian sub-diagonal blocks
  (also produced by the same `_precompute_shared_cov!` call), and
- `source_sws` itself holds the Cholesky factors and derived gradient
  constants — `compute_smooth_constants!` is **not** called per trial.

Per-task workspaces copy the constants from `source_sws` (cheap fixed-size
`copyto!`s) instead of redoing the Cholesky factorizations. When `sws ===
source_sws` (the task running on the designated workspace), even the copy
is skipped. Under a composite emission each member's constants are mirrored
too — see [`_mirror_smooth_constants!`](@ref).

Computes the gradient (per-trial), then runs `block_tridiagonal_backsubst!`
against the shared LU cache. No `lu!` and no Cholesky calls happen here —
those are amortized across all equal-length trials in a single E-step.
"""
function _smooth_mean_only!(
    lds::LinearDynamicalSystem{T,S,O},
    fs::FilterSmooth{T},
    y::Union{AbstractMatrix{T},NamedTuple},
    sws::SmoothWorkspace{T},
    ux::AbstractMatrix{T},
    uy::Union{AbstractMatrix{T},NamedTuple},
    source_sws::SmoothWorkspace{T};
    reverse::Bool=false,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tsteps, D = _ntsteps(y), lds.latent_dim
    n_active = D * tsteps

    #=
    Cholesky factors and derived gradient terms were filled on `source_sws`
    by `_precompute_shared_cov!` already; just mirror them into the local
    task workspace. No-op when `sws === source_sws`.
    =#
    if sws !== source_sws
        _mirror_smooth_constants!(sws, source_sws, lds)
    end

    shared_btd = source_sws.btd
    X0 = view(sws.opt.X0, 1:n_active)
    grad_vec = view(sws.opt.grad_vec, 1:n_active)
    neg_sub_v = view(shared_btd.neg_sub, 1:(tsteps - 1))

    copyto!(X0, fs.E_z)

    x_mat = reshape(X0, D, tsteps)
    gradient!(sws, lds, x_mat, y, ux, uy)
    for t in 1:tsteps, i in 1:D
        sws.opt.grad_vec[(t - 1) * D + i] = -sws.opt.grad_buf[i, t]
    end

    fs.x_smooth .= x_mat
    if reverse
        _backsubst_suffix!(X0, grad_vec, shared_btd, tsteps)
    else
        block_tridiagonal_backsubst!(X0, neg_sub_v, grad_vec, shared_btd, tsteps)
    end
    step_mat = reshape(X0, D, tsteps)
    fs.x_smooth .-= step_mat

    return fs
end

# The emissions with a batched mean pass: one `C`, `d`, `D` for every trial.
const _BatchedEmission{T} = Union{
    GaussianObservationModel{T},StructuredGaussianObservationModel{T}
}

# `−Δ x` of a constrained or kernel-prior emission (`kernel_observations.jl`);
# a plain Gaussian emission has none.
_subtract_excess!(out, ::GaussianObservationModel, x) = out

"""
    gradient_batched!(ws, lds, x_batched, y_batched, u_batched, v_batched)

Batched form of `gradient!`: every `mul!` is promoted from BLAS-2
(`bs × bs × bs`) to BLAS-3 (`bs × bs × bs × N`) by stacking the trial axis as
the trailing matrix dimension. The shared-cov fast path only ever needs
gradient evaluation at the *current iterate* across all trials, so the work
is structurally identical to N independent per-trial gradients — but BLAS
dispatch overhead is paid once instead of N times.

Writes the result into `ws.batched.grad_buf` (shape `(D, T, N)`); the affine
bias subtractions (`-b`, `-d_obs`, `-x0`) broadcast across the trial axis.
A constrained or kernel-prior emission also subtracts its `Δ x` term
(`_subtract_excess!`), as its per-trial `observation_gradient!` does.
"""
function gradient_batched!(
    ws::SmoothWorkspace{T},
    lds::LinearDynamicalSystem{T,S,O},
    x::AbstractArray{T,3},
    y::AbstractArray{T,3},
    ux::AbstractArray{T,3},
    uy::AbstractArray{T,3},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:_BatchedEmission{T}}
    tsteps = size(x, 2)
    A = lds.state_model.A
    b = lds.state_model.b
    B = lds.state_model.B
    x0 = lds.state_model.x0
    C = lds.obs_model.C
    d_obs = lds.obs_model.d
    D_obs = lds.obs_model.D

    C_inv_R = ws.consts.C_inv_R
    A_inv_Q = ws.consts.A_inv_Q
    neg_P0_inv = ws.consts.x_t            # = -P0^{-1}
    neg_Q_inv = ws.consts.xt_given_xt_1   # = -Q^{-1}

    bat = ws.batched::BatchedBuffers{T}
    grad = bat.grad_buf
    dxt = bat.dxt
    dxt_next = bat.dxt_next
    dyt = bat.dyt
    tmp1 = bat.tmp1
    tmp2 = bat.tmp2
    tmp3 = bat.tmp3

    # First time step
    @views begin
        dxt .= x[:, 1, :] .- x0
        mul!(dxt_next, A, x[:, 1, :])
        mul!(dxt_next, B, ux[:, 1, :], one(T), one(T))
        dxt_next .= x[:, 2, :] .- dxt_next .- b
        mul!(dyt, C, x[:, 1, :])
        mul!(dyt, D_obs, uy[:, 1, :], one(T), one(T))
        dyt .= y[:, 1, :] .- dyt .- d_obs
    end

    mul!(tmp1, C_inv_R, dyt)
    @views _subtract_excess!(tmp1, lds.obs_model, x[:, 1, :])
    mul!(tmp2, A_inv_Q, dxt_next)
    mul!(tmp3, neg_P0_inv, dxt)
    @views grad[:, 1, :] .= tmp1 .+ tmp2 .+ tmp3

    # Middle steps
    @views for t in 2:(tsteps - 1)
        mul!(dxt, A, x[:, t - 1, :])
        mul!(dxt, B, ux[:, t - 1, :], one(T), one(T))
        dxt .= x[:, t, :] .- dxt .- b

        mul!(dxt_next, A, x[:, t, :])
        mul!(dxt_next, B, ux[:, t, :], one(T), one(T))
        dxt_next .= x[:, t + 1, :] .- dxt_next .- b

        mul!(dyt, C, x[:, t, :])
        mul!(dyt, D_obs, uy[:, t, :], one(T), one(T))
        dyt .= y[:, t, :] .- dyt .- d_obs

        mul!(tmp1, C_inv_R, dyt)
        _subtract_excess!(tmp1, lds.obs_model, x[:, t, :])
        mul!(tmp2, A_inv_Q, dxt_next)
        mul!(tmp3, neg_Q_inv, dxt)

        grad[:, t, :] .= tmp1 .+ tmp3 .+ tmp2
    end

    # Last time step
    @views begin
        mul!(dxt, A, x[:, tsteps - 1, :])
        mul!(dxt, B, ux[:, tsteps - 1, :], one(T), one(T))
        dxt .= x[:, tsteps, :] .- dxt .- b
        mul!(dyt, C, x[:, tsteps, :])
        mul!(dyt, D_obs, uy[:, tsteps, :], one(T), one(T))
        dyt .= y[:, tsteps, :] .- dyt .- d_obs

        mul!(tmp1, C_inv_R, dyt)
        _subtract_excess!(tmp1, lds.obs_model, x[:, tsteps, :])
        mul!(tmp3, neg_Q_inv, dxt)

        grad[:, tsteps, :] .= tmp1 .+ tmp3
    end

    # an uncertain A (a KernelMNPrior): −Δ_A x_t for every state with a
    # successor, as in the per-trial `gradient!`
    Δ = _dynamics_excess(lds.state_model)
    if Δ !== nothing
        @views for t in 1:(tsteps - 1)
            mul!(grad[:, t, :], Δ, x[:, t, :], -one(T), one(T))
        end
    end

    return grad
end

"""
    _populate_batched_data!(sws, data)

Stack the per-trial `y`/`ux`/`uy` matrices from `data` into the contiguous
`(p, T, N)` / `(ux_dim, T, N)` / `(uy_dim, T, N)` tensors used by the batched
mean pass. Called once per fit (data is constant across EM iterations).
"""
function _populate_batched_data!(sws::SmoothWorkspace{T}, data::Data{T}) where {T<:Real}
    y = data.y
    ux = data.ux
    uy = data.uy
    bat = sws.batched::BatchedBuffers{T}
    @views for trial in eachindex(y)
        bat.y[:, :, trial] .= y[trial]
    end
    if size(bat.ux, 1) > 0
        @views for trial in eachindex(ux)
            bat.ux[:, :, trial] .= ux[trial]
        end
    end
    if size(bat.uy, 1) > 0
        @views for trial in eachindex(uy)
            bat.uy[:, :, trial] .= uy[trial]
        end
    end
    bat.data_valid[] = true
    return sws
end

"""
    _smooth_mean_only_batched!(lds, tfs, sws)

Batched form of `_smooth_mean_only!`: runs one Newton step for *all trials at
once* by stacking the per-trial iterate / gradient / RHS into `(D, T, N)`
tensors and performing a single BLAS-3 backsubst.

Assumes `_precompute_shared_cov!` has already populated `sws.btd`'s Cholesky
cache and `sws.batched.data_valid[] == true` (data was stacked at fit entry).
"""
function _smooth_mean_only_batched!(
    lds::LinearDynamicalSystem{T,S,O}, tfs::TrialFilterSmooth{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:_BatchedEmission{T}}
    ntrials = length(tfs)
    D = lds.latent_dim
    tsteps = size(tfs[1].x_smooth, 2)
    bat = sws.batched::BatchedBuffers{T}

    # Stage previous-iter smoothed means into the batched iterate buffer.
    @views for trial in 1:ntrials
        bat.x_mat[:, :, trial] .= tfs[trial].E_z
    end

    gradient_batched!(sws, lds, bat.x_mat, bat.y, bat.ux, bat.uy)

    # Pack negated gradient into the (D*T, N) matrix RHS layout.
    n_active = D * tsteps
    grad_flat = reshape(bat.grad_buf, n_active, ntrials)
    x_flat = reshape(bat.x_mat, n_active, ntrials)
    @. grad_flat = -grad_flat

    neg_sub_v = tview(sws.btd.neg_sub, 1:(tsteps - 1))
    block_tridiagonal_backsubst!(x_flat, neg_sub_v, grad_flat, sws.btd, tsteps)

    # x_flat now holds the Newton step. Update each tfs[trial].x_smooth.
    @views for trial in 1:ntrials
        tfs[trial].x_smooth .= tfs[trial].E_z .- bat.x_mat[:, :, trial]
    end

    return tfs
end

# Convenience overload: validate + canonicalize raw observations into a `Data`
# (no inputs) before smoothing.
function smooth!(
    lds::LinearDynamicalSystem{T,S,O},
    tfs::TrialFilterSmooth{T},
    y::Union{AbstractVector{<:AbstractMatrix{T}},NamedTuple},
    sws_pool::Vector{SmoothWorkspace{T}},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    data = Data(lds, y)
    return smooth!(lds, tfs, data, sws_pool)
end

"""
    estep!(lds, suf, tfs, data::Data, sws_pool)

Gaussian E-step. Smooths, aggregates state-side sufficient
statistics into `suf` from each trial's smoother output (`x_smooth`,
`p_smooth`, `p_smooth_tt1`), and returns the suf-based ELBO. The legacy
per-trial `sufficient_statistics!(tfs)` call is skipped — the suf-based
M-step doesn't need `fs.E_z` / `fs.E_zz` / `fs.E_zz_prev`, and the
Gaussian emission update now reads `fs.x_smooth` directly.
"""
function estep!(
    lds::LinearDynamicalSystem{T,S,O},
    suf::Union{SufficientStatistics{T},NamedTuple},
    tfs::TrialFilterSmooth{T},
    data::Data{T},
    sws_pool::Vector{SmoothWorkspace{T}},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}

    # smooth each trial
    smooth!(lds, tfs, data, sws_pool)

    # compute the sufficient statistics
    return _aggregate_td_suff_stats!(suf, tfs, lds, data, sws_pool[1])
end

"""
    elbo!(lds, suf, sws, total_entropy)

Total ELBO from aggregated sufficient statistics. Computes the same quantity
as the legacy `elbo(lds, tfs, y, sws_pool, ...)` but in
O(D³ + p²·D) instead of O(N·T·p²·D). The Gaussian-posterior entropy comes
from each trial's `fs.entropy` (filled by the smoother) and is summed by
the caller before this function is invoked.
"""
function elbo!(
    lds::LinearDynamicalSystem{T,S,O},
    suf::SufficientStatistics{T},
    sws::SmoothWorkspace{T},
    total_entropy::T,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    Q_total = Q_state!(sws, lds, suf) + Q_obs!(sws, lds, suf)
    prior_term = _state_prior_logdensity(lds, sws) + _obs_prior_logdensity(lds, sws)
    return Q_total + prior_term + total_entropy
end

"""
    elbo(lds, y; ux=nothing, uy=nothing)

Evidence lower bound of a Gaussian `LinearDynamicalSystem` at the current
parameters (allocating convenience wrapper around the workspace-based
[`elbo!`](@ref)): runs one E-step (smooth + sufficient-statistics
aggregation) and evaluates the ELBO at the resulting posterior `q(x)`.

For the Gaussian LDS the smoother computes the exact posterior, so with no
parameter priors this equals the marginal [`loglikelihood`](@ref); with
IW/MN priors it additionally includes their log-density terms (the MAP
objective the M-step optimizes).

# Arguments
- `y`: observations — a `(obs_dim, T)` matrix, a `(obs_dim, T, ntrials)`
  array, or a `Vector{<:AbstractMatrix}` of per-trial `(obs_dim, T_i)`
  matrices (ragged lengths allowed).
- `ux` / `uy`: optional dynamics / observation input sequences in the same
  shape family as `y`. Required when `size(state_model.B, 2) > 0` /
  `size(obs_model.D, 2) > 0`.
- `depends_on`: optional `NamedTuple` of per-trial label vectors overriding the
  `depends_on` declared on the models for this call (see the ancillary parameter
  dependency docs). Needed when this dataset's trial count differs from the one
  the labels on the model were written for.

Returns a scalar.
"""
function elbo(
    lds::LinearDynamicalSystem{T,S,O},
    y::CompositeObservations{T};
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    depends_on::Union{Nothing,NamedTuple}=nothing,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    if _warped_route(lds, depends_on)
        return _spline_composite_elbo(lds, y, ux0, ux, uy)
    end
    data = Data(lds, y; ux0=ux0, ux=ux, uy=uy)
    grp = parameter_grouping(lds, length(data.tsteps); depends_on=depends_on, y=data.y)
    if grp !== nothing
        sws_pool = _grouped_sws_pool(lds, data)
        state = _grouped_fit_state(lds, data, grp, sws_pool; batched=true)
        return _grouped_estep_elbo_gaussian!(state, grp, sws_pool)
    end
    tfs = initialize_FilterSmooth(
        lds, data.tsteps; cov_alias=_shares_covariance(lds, data)
    )::TrialFilterSmooth{T}
    npool = min(Threads.maxthreadid(), length(data.tsteps))
    sws_pool = [
        SmoothWorkspace(
            T,
            lds.latent_dim,
            _ws_obs_dim(lds),
            maximum(data.tsteps);
            ux_dim=lds.ux_dim,
            uy_dim=_ws_uy_dim(lds),
        ) for _ in 1:npool
    ]
    suf = _initialize_td_sufficient_statistics(T, lds, data.tsteps)
    _td_init_const_blocks!(sws_pool[1], lds, data)

    estep!(lds, suf, tfs, data, sws_pool)
    _start_covariance_priors!(lds, suf; fit=false)

    total_entropy = sum(fs.entropy for fs in tfs.FilterSmooths; init=zero(T))
    return elbo!(lds, suf, sws_pool[1], total_entropy)
end

"""
    mstep!(lds, suf::SufficientStatistics, sws)

Aggregated M-step: runs the six suf-based `update_*!` overloads in sequence
(`x0`, `P0`, `A&b&B`, `Q`, `C&d&D`, `R`). Each respects the corresponding
`lds.fit_bool` flag. The fit hot path in `_fit_tridiag!` calls this once per
EM iteration after `_aggregate_td_suff_stats!`.
"""
function mstep!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:GaussianObservationModel{T}}
    update_initial_state_mean!(lds, suf)
    update_initial_state_covariance!(lds, suf, sws)
    update_A_b!(lds, suf, sws)
    update_Q!(lds, suf, sws)
    update_C_d!(lds, suf, sws)
    update_R!(lds, suf, sws)
    return nothing
end

"""
    fit!(lds, y; max_iter=100, tol=1e-6, progress=true,
         ux=nothing, uy=nothing)

Fit a Gaussian Linear Dynamical System via Expectation-Maximization.

# Arguments
- `lds::LinearDynamicalSystem{T,S,O}`: model to fit in place
- `y`: observations. Three shapes accepted:
    * `AbstractMatrix{T}` of size `(obs_dim, T)` — single trial
    * `AbstractArray{T,3}` of size `(obs_dim, T, ntrials)` — equal-length multi-trial
    * `AbstractVector{<:AbstractMatrix{T}}` — multi-trial, each `(obs_dim, T_i)`,
      trial lengths may differ

# Keywords
- `max_iter::Int=100`: maximum number of scored iterations.
  Every entry of the returned trace is the ELBO of a set of parameters, and
  the fit stops right after scoring — on convergence or at `max_iter` — so the
  last entry is the ELBO of the model handed back. A fit therefore runs at most
  `max_iter − 1` M-steps (`max_iter = 1` only scores the initial model).
- `tol::Float64=1e-6`: convergence tolerance on the ELBO change between
  iterations, absolute (in nats)
- `rtol::Float64=0.0`: the same, relative to the ELBO's magnitude. The fit stops
  once the change is below `max(tol, rtol * |ELBO|)`, so the default of zero is
  the absolute test alone. The bound grows with the number of trials and
  timesteps, and an absolute `tol` asks a large fit for more significant
  figures than a small one; `rtol = 1e-8` or so asks every fit for the same.
- `progress::Bool=true`: show progress bar
- `spline_iters::Int=25`: L-BFGS iterations per warp conditional-maximization
  step. Read only when the emission contains a
  [`SplineGaussianObservationModel`](@ref); ignored otherwise.
- `ux`: optional dynamics-input sequence in the same shape family as `y`
  (each trial `(ux_dim, T_i)`); required when `size(state_model.B, 2) > 0`.
- `uy`: optional observation-input sequence (same shape family) for the
  obs-side input matrix `D`. Required when `size(obs_model.D, 2) > 0`.
- `depends_on`: optional `NamedTuple` of per-trial label vectors overriding the
  `depends_on` stored on the state / observation models for this call. Use it
  to fit or score a dataset whose trial count differs from the one the labels
  on the model were written for; it may only re-assign trials to groups the
  model already declares.
- `y_test`: optional held-out observations, in any shape `y` accepts. When
  given, the held-out ELBO is scored every `test_every` iterations and `fit!`
  returns a [`FitTrace`](@ref) instead of a plain `Vector` — a `FitTrace` *is*
  the training-ELBO vector (same indexing, iteration and plotting), with the
  held-out trace carried alongside in `.test` / `.test_iters` / `.best_iter`.
  Scoring happens at the same parameters the training ELBO was just evaluated
  at, so the two traces are directly comparable iteration by iteration.
- `ux_test` / `uy_test`: input sequences for the held-out set, matching `y_test`.
- `depends_on_test`: per-trial group labels for the held-out set, needed when
  the model is grouped and the test set has a different trial count.
- `test_every::Int=1`: score the held-out set every this many iterations.
  Iteration 1 is always scored.
- `early_stopping::Bool=false`: stop when the held-out ELBO stops improving.
  Off by default, so passing `y_test` alone only records the trace.
- `patience::Int=1`: consecutive scored iterations without improvement before
  stopping. The default of 1 stops on the first decrease.
- `min_delta::Real=0.0`: how much a held-out ELBO must beat the running best by
  to count as an improvement.
- `restore_best::Bool=true`: on an early stop, roll the model back to the
  parameters that scored best. Applies only when early stopping actually fires;
  a fit that runs to completion is always left at its final iterate.
- `test_kwargs::NamedTuple=(;)`: extra keywords forwarded to the scoring
  [`elbo`](@ref) call, e.g. `(smoothing_iters=20,)` for an SLDS or
  `(newton_max_iter=10,)` for a Poisson emission.
- `callback=nothing`: `callback(lds, iter)` runs at every scored iterate, after
  the E-step and the ELBO of iteration `iter` and before its M-step; returning
  `true` stops the fit there, with those parameters. It may read the model but
  must not change it. One fit with a callback replaces many short fits, each
  of which builds its workspaces and repeats an E-step. Not with `depends_on`
  grouping or a warped composite emission.

Returns a `Vector{T}` of ELBO values, one per iteration — or a
[`FitTrace`](@ref) when `y_test` is given, which behaves as that same vector.
"""
function fit!(
    lds::LinearDynamicalSystem{T,S,O},
    y::CompositeObservations{T};
    max_iter::Int=100,
    tol::Float64=1e-6,
    rtol::Float64=0.0,
    progress::Bool=true,
    gauge_center::Bool=false,
    gauge_whiten::Bool=false,
    gauge_max_condition::Real=1e8,
    spline_iters::Int=25,
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    depends_on::Union{Nothing,NamedTuple}=nothing,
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
    callback=nothing,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    _validate_gauge(lds, gauge_center, gauge_whiten, gauge_max_condition)
    data = Data(lds, y; ux0=ux0, ux=ux, uy=uy)
    monitor = _holdout_monitor(
        T,
        y_test;
        ux0_test=ux0_test,
        ux_test=ux_test,
        uy_test=uy_test,
        depends_on_test=depends_on_test,
        test_every=test_every,
        early_stopping=early_stopping,
        patience=patience,
        min_delta=min_delta,
        restore_best=restore_best,
        test_kwargs=test_kwargs,
        test_diagnostics=test_diagnostics,
        test_callback=test_callback,
    )
    #= A composite with a warped member runs the ECM driver instead: its
    embedding has to be rebuilt every E-step, and its warps get a second
    conditional-maximization step. =#
    if _warped_route(lds, depends_on, depends_on_test)
        callback === nothing || throw(
            ArgumentError("`callback` is not supported for a warped composite emission")
        )
        return _fit_spline_composite!(
            lds,
            data;
            max_iter=max_iter,
            tol=tol,
            rtol=rtol,
            progress=progress,
            spline_iters=spline_iters,
            monitor=monitor,
        )
    end
    grp = parameter_grouping(lds, length(data.tsteps); depends_on=depends_on, y=data.y)
    _validate_gauge_groups(lds, grp, gauge_center, gauge_whiten)
    grp === nothing ||
        callback === nothing ||
        throw(ArgumentError("`callback` is not supported with `depends_on` grouping"))
    grp === nothing || return _fit_tridiag_grouped!(
        lds,
        data,
        grp;
        max_iter=max_iter,
        tol=tol,
        rtol=rtol,
        progress=progress,
        monitor=monitor,
        gauge_center,
        gauge_whiten,
        gauge_max_condition,
    )
    return _fit_tridiag!(
        lds,
        data;
        max_iter=max_iter,
        tol=tol,
        rtol=rtol,
        progress=progress,
        monitor=monitor,
        callback=callback,
        gauge_center,
        gauge_whiten,
        gauge_max_condition,
    )
end

"""
    _grouped_estep_elbo_gaussian!(state, grp, sws_pool)

One grouped E-step: smooth and aggregate each cell with its own parameters, and
return the total ELBO.

Each cell runs the ordinary `estep!` on its sub-`Data`, so a cell whose trials
are equal-length still computes its smoothed covariance once and shares it
across the cell — the efficiency of same-length epochs is preserved *within*
each group of labels rather than across the whole dataset (parameters differ
between cells, so their covariances genuinely differ). The Q-terms are summed
per cell while the workspace still holds that cell's Cholesky constants; the
prior terms are added once per distinct parameter version.
"""
function _grouped_estep_elbo_gaussian!(
    state::GroupedFitState{T,L},
    grp::ParameterGrouping,
    sws_pool::Vector{SmoothWorkspace{T}},
) where {
    T<:Real,
    L<:LinearDynamicalSystem{T,<:AbstractGaussianStateModel{T},<:QuadraticEmission{T}},
}
    total = zero(T)
    for c in 1:(grp.ncells)
        lds_c = state.cell_lds[c]
        suf_c = state.sufs[c]
        cell_pool = _prepare_cell!(sws_pool, state, c)
        estep!(lds_c, suf_c, state.cell_tfs[c], state.cell_data[c], cell_pool)

        #=
        `estep!` leaves the cell's constants on `cell_pool[1]` already, but the
        parallel per-trial fallback reaches that state through a task, so
        recompute explicitly rather than rely on which chunk ran last.
        =#
        compute_smooth_constants!(cell_pool[1], lds_c)
        total += Q_state!(cell_pool[1], lds_c, _state_suf(suf_c))
        total += Q_obs!(cell_pool[1], lds_c, suf_c)
        for fs in state.cell_tfs[c].FilterSmooths
            total += fs.entropy
        end
    end
    total += _grouped_state_prior_logdensity(state.cell_lds, grp.cell_slot, T)
    total += _grouped_obs_prior_logdensity(
        state.cell_lds[1], state.cell_lds, grp.cell_slot, T
    )
    return total
end

"""
    _em_converged(elbos, iter, tol, rtol) -> Bool

Whether an EM trace has converged at `iter`: its last change is below
`max(tol, rtol * |elbos[iter]|)`.

`tol` is absolute, and was the whole test before `rtol` existed; `rtol = 0` keeps
exactly that test. The relative half is there because the bound is a sum over
every trial and timestep: an absolute `1e-6` asks a fit whose ELBO is `-1e6` for
twelve significant figures and one whose ELBO is `-10` for seven, while a
relative tolerance asks both for the same.
"""
function _em_converged(elbos::AbstractVector{<:Real}, iter::Int, tol::Real, rtol::Real)
    iter > 1 || return false
    return abs(elbos[iter] - elbos[iter - 1]) < max(tol, rtol * abs(elbos[iter]))
end

"""
    _fit_tridiag_grouped!(lds, data, grp; max_iter, tol, progress)

EM driver for a Gaussian LDS whose parameters depend on an ancillary variable.
Identical in structure to [`_fit_tridiag!`](@ref): E-step, ELBO, M-step,
convergence check — but the E-step runs per cell and the M-step pools each
cell's sufficient statistics per parameter version.
"""
function _fit_tridiag_grouped!(
    lds::LinearDynamicalSystem{T,S,O},
    data::Data{T},
    grp::ParameterGrouping;
    max_iter::Int=100,
    tol::Float64=1e-6,
    rtol::Float64=0.0,
    progress::Bool=true,
    gauge_center::Bool=false,
    gauge_whiten::Bool=false,
    gauge_max_condition::Real=1e8,
    monitor=nothing,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    sws_pool = _grouped_sws_pool(lds, data)
    state = _grouped_fit_state(lds, data, grp, sws_pool; batched=true)
    #=
    The emission M-step regresses per parameter version, and `[C d D]` / `R` are
    `obs_dim`-shaped, so each cell's own workspace has to be used. With uniform
    widths every entry is `sws_pool[1]` itself.
    =#
    cell_ws1 = [p[1] for p in state.cell_sws]
    elbos = Vector{T}(undef, max_iter)

    prog = if progress
        Progress(max_iter; desc="Fitting grouped LDS via EM...", barlen=50, showspeed=true)
    else
        nothing
    end

    for iter in 1:max_iter
        elbos[iter] = _grouped_estep_elbo_gaussian!(state, grp, sws_pool)

        # Held-out score at the same parameters the training ELBO just used.
        _holdout_due(monitor, iter) && _holdout_record!(
            monitor,
            lds,
            iter;
            posterior=state.cell_tfs,
            train_elbo=elbos[iter],
            prior_terms=_checkpoint_prior_terms(state, grp),
        )
        if _holdout_stop(monitor)
            prog !== nothing && finish!(prog)
            resize!(elbos, iter)
            return _fit_result(monitor, elbos, lds)
        end

        converged = _em_converged(elbos, iter, tol, rtol)
        #= Return a scored iterate: the trace's last entry is always the score of
        the parameters handed back, so no M-step runs after it. =#
        if converged || iter == max_iter
            prog !== nothing && finish!(prog)
            resize!(elbos, iter)
            return _fit_result(monitor, elbos, lds)
        end

        _grouped_state_mstep!(
            state.cell_lds,
            _state_sufs(state.sufs),
            grp.cell_slot,
            sws_pool[1],
            _state_bufs(state.bufs),
        )
        _grouped_obs_mstep!(
            lds, state.cell_lds, _obs_sufs(state.sufs), grp.cell_slot, cell_ws1, state.bufs
        )
        _affine_gauge!(
            lds,
            state.cell_lds,
            state.cell_tfs,
            grp;
            center=gauge_center,
            whiten=gauge_whiten,
            max_condition=gauge_max_condition,
        )

        prog !== nothing && next!(prog)
    end

    prog !== nothing && finish!(prog)
    return _fit_result(monitor, elbos, lds)
end

function _fit_tridiag!(
    lds::LinearDynamicalSystem{T,S,O},
    data::Data{T};
    max_iter::Int=100,
    tol::Float64=1e-6,
    rtol::Float64=0.0,
    progress::Bool=true,
    gauge_center::Bool=false,
    gauge_whiten::Bool=false,
    gauge_max_condition::Real=1e8,
    monitor=nothing,
    callback=nothing,
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tsteps_per_trial = data.tsteps
    T_max = maximum(tsteps_per_trial)
    elbos = Vector{T}(undef, max_iter)

    #=
    Opt in to the cov-alias stub for `p_smooth` / `p_smooth_tt1` when the
    cov-cache fast path is going to fire (equal-length multi-trial). The
    smoother aliases them to shared storage on every E-step, so per-trial
    allocations of `(D, D, T)` are pure waste at large `N`.
    =#
    ntrials_total = length(data.tsteps)
    cov_alias = ntrials_total > 1 && all(t -> t == tsteps_per_trial[1], tsteps_per_trial)
    tfs = initialize_FilterSmooth(
        lds, tsteps_per_trial; cov_alias=cov_alias
    )::TrialFilterSmooth{T}

    ux_dim = lds.ux_dim
    uy_dim = _ws_uy_dim(lds)
    #=
    Only `sws_pool[1]` needs the batched mean-pass buffers (used by the
    equal-length cov-cache fast path); the other workspaces back the
    per-trial fallback / parallel chunks and stay at `ntrials = 1`.
    =#
    pool_size = Threads.maxthreadid()
    sws_pool = Vector{SmoothWorkspace{T}}(undef, pool_size)
    sws_pool[1] = SmoothWorkspace(
        T,
        lds.latent_dim,
        _ws_obs_dim(lds),
        T_max;
        ux_dim=ux_dim,
        uy_dim=uy_dim,
        ntrials=_batched_ntrials(lds, ntrials_total),
    )
    for i in 2:pool_size
        sws_pool[i] = SmoothWorkspace(
            T, lds.latent_dim, _ws_obs_dim(lds), T_max; ux_dim=ux_dim, uy_dim=uy_dim
        )
    end

    #=
    Sufficient-statistics aggregator: allocated once, mutated each E-step.
    Data-only constants (Σ y y', Σ y, Σ ux ux' …) are precomputed here once
    and reused across iterations.
    =#
    suf = _initialize_td_sufficient_statistics(T, lds, tsteps_per_trial)
    _td_init_const_blocks!(sws_pool[1], lds, data)

    prog = if progress
        Progress(max_iter; desc="Fitting LDS via EM...", barlen=50, showspeed=true)
    else
        nothing
    end

    for iter in 1:max_iter

        # E-step: smooth + aggregate sufficient statistics
        estep!(lds, suf, tfs, data, sws_pool)
        # kernel priors on Q, R: their posteriors start from the first E-step's counts
        iter == 1 && _start_covariance_priors!(lds, suf)

        # compute the ELBO
        total_entropy = sum(fs.entropy for fs in tfs.FilterSmooths; init=zero(T))
        elbos[iter] = elbo!(lds, suf, sws_pool[1], total_entropy)

        # Held-out score at the same parameters the training ELBO just used.
        _holdout_due(monitor, iter) && _holdout_record!(
            monitor,
            lds,
            iter;
            posterior=tfs,
            train_elbo=elbos[iter],
            prior_terms=_checkpoint_prior_terms(lds, sws_pool[1]),
        )
        if _holdout_stop(monitor)
            prog !== nothing && finish!(prog)
            resize!(elbos, iter)
            return _fit_result(monitor, elbos, lds)
        end

        converged = _em_converged(elbos, iter, tol, rtol)
        stop = callback !== nothing && callback(lds, iter) === true
        #= Return a scored iterate: the trace's last entry is always the score of
        the parameters handed back, so no M-step runs after it. =#
        if converged || stop || iter == max_iter
            prog !== nothing && finish!(prog)
            resize!(elbos, iter)
            return _fit_result(monitor, elbos, lds)
        end

        # M-step: regression + IW MAP from the aggregated stats. No tfs needed.
        mstep!(lds, suf, sws_pool[1])
        _affine_gauge!(
            lds,
            [lds],
            [tfs],
            nothing;
            center=gauge_center,
            whiten=gauge_whiten,
            max_condition=gauge_max_condition,
        )

        # print progress
        prog !== nothing && next!(prog)
    end

    prog !== nothing && finish!(prog)
    return _fit_result(monitor, elbos, lds)
end

function smooth!(
    lds::LinearDynamicalSystem{T,S,O},
    tfs::TrialFilterSmooth{T},
    y::Union{AbstractVector{<:AbstractMatrix{T}},NamedTuple},
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    T_max = maximum(_trial_lengths(y))
    npool = Threads.maxthreadid()
    sws_pool = [
        SmoothWorkspace(T, lds.latent_dim, _ws_obs_dim(lds), T_max) for _ in 1:npool
    ]
    return smooth!(lds, tfs, y, sws_pool)
end

"""
    _filter_cov_pass(lds, T_max) -> (S_chol, K)

Observation-independent half of the Kalman filter (ported from the retired
information-form Kalman path). The predicted/filtered covariances, innovation
covariances `S_t = C·P_pred[t]·C' + R`, and gains `K_t = P_pred[t]·C'·S_t⁻¹`
depend only on `A, Q, C, R, P0`, never on the data, so they are computed
once and shared across all trials. Because the recursion is
data-independent, a trial of length `T_i ≤ T_max` simply uses the first `T_i`
entries, which makes ragged multi-trial input free.
"""
function _filter_cov_pass(
    lds::LinearDynamicalSystem{T,SM,OM}, T_max::Int
) where {T<:Real,SM<:GaussianStateModel{T},OM<:GaussianObservationModel{T}}
    A = lds.state_model.A
    C = lds.obs_model.C
    D = lds.latent_dim

    P0_PD = PDMat(Matrix(hermitianpart(lds.state_model.P0)))
    R_PD = PDMat(Matrix(hermitianpart(lds.obs_model.R)))
    Q = lds.state_model.Q
    CiRC = Matrix(hermitianpart(Xt_invA_X(R_PD, C)))

    S_chol = Vector{Cholesky{T,Matrix{T}}}(undef, T_max)
    K = Vector{Matrix{T}}(undef, T_max)

    # Rolling filtered covariance, overwritten in place each step.
    filt_cov = PDMat(Matrix{T}(I, D, D))
    scratch = Matrix{T}(undef, D, D)

    for t in 1:T_max
        # Predicted covariance: P0 at t=1, else A·P_filt·A' + Q.
        # (`X_A_Xt` may return a `Symmetric` wrapper — materialize before mutating.)
        pred_cov = if t == 1
            P0_PD
        else
            M = Matrix(X_A_Xt(filt_cov, A))
            M .+= Q
            Symmetrize!(M)
            PDMat(M)
        end

        # Innovation covariance S_t = C·P_pred·C' + R and gain K_t = P_pred·C'·S_t⁻¹.
        Smat = Matrix(X_A_Xt(pred_cov, C))
        Smat .+= R_PD.mat
        Symmetrize!(Smat)
        S_chol[t] = cholesky!(Hermitian(Smat))
        K[t] = rdiv!(pred_cov.mat * C', S_chol[t])

        # Filtered covariance (information form; PD by construction).
        info_update!(filt_cov, scratch, pred_cov, CiRC)
    end

    return S_chol, K
end

function _filter_ll_trial(
    lds::LinearDynamicalSystem{T,SM,OM},
    y::AbstractMatrix{T},
    ux::AbstractMatrix{T},
    uy::AbstractMatrix{T},
    S_chol::Vector{Cholesky{T,Matrix{T}}},
    K::Vector{Matrix{T}},
) where {T<:Real,SM<:GaussianStateModel{T},OM<:GaussianObservationModel{T}}
    A = lds.state_model.A
    b = lds.state_model.b
    B = lds.state_model.B
    x0 = lds.state_model.x0
    C = lds.obs_model.C
    d = lds.obs_model.d
    Dm = lds.obs_model.D

    D = lds.latent_dim
    p = lds.obs_dim
    tsteps = size(y, 2)
    log2πp = T(p) * log(T(2π))

    x_p = Vector{T}(undef, D)
    x_f = Vector{T}(undef, D)
    innov = Vector{T}(undef, p)
    Si_e = Vector{T}(undef, p)

    ll = zero(T)
    @views for t in 1:tsteps
        # Predicted mean (t=1: prediction == prior).
        if t == 1
            x_p .= x0
        else
            mul!(x_p, A, x_f)
            x_p .+= b
            if size(B, 2) > 0
                mul!(x_p, B, ux[:, t - 1], one(T), one(T))
            end
        end

        # Innovation: e = y_t - C x_p - d - D uy_t
        mul!(innov, C, x_p)
        innov .= y[:, t] .- innov .- d
        if size(Dm, 2) > 0
            mul!(innov, Dm, uy[:, t], -one(T), one(T))
        end

        # One-step predictive log-likelihood: log N(e; 0, S_t)
        Si_e .= innov
        ldiv!(S_chol[t], Si_e)          # Si_e ← S⁻¹ e
        ll -= T(0.5) * (log2πp + logdet(S_chol[t]) + dot(innov, Si_e))

        # Update: x_f = x_p + K_t e
        mul!(x_f, K[t], innov)
        x_f .+= x_p
    end

    return ll
end

#=
The mean half of the filter for every trial of `trials`, which must share one
length: the trials are the columns of one matrix, so each step is a handful of
matrix products instead of matrix-vector products per trial (the same filter,
summed in a different order). The covariance pass (`S_chol`, `K`) is shared.
=#
function _filter_ll_batched(
    lds::LinearDynamicalSystem{T,SM,OM},
    data::Data,
    trials::AbstractVector{<:Integer},
    S_chol::Vector{Cholesky{T,Matrix{T}}},
    K::Vector{Matrix{T}},
) where {T<:Real,SM<:GaussianStateModel{T},OM<:GaussianObservationModel{T}}
    sm, om = lds.state_model, lds.obs_model
    A, b, B, C, d, Dm = sm.A, sm.b, sm.B, om.C, om.d, om.D
    D, p, n = lds.latent_dim, lds.obs_dim, length(trials)
    tsteps = data.tsteps[first(trials)]
    all(i -> data.tsteps[i] == tsteps, trials) ||
        throw(ArgumentError("_filter_ll_batched needs trials of one length"))
    m, q = size(B, 2), size(Dm, 2)
    log2πp = T(p) * log(T(2π))

    X_p = Matrix{T}(undef, D, n)
    X_f = Matrix{T}(undef, D, n)
    Y = Matrix{T}(undef, p, n)
    E = Matrix{T}(undef, p, n)
    W = Matrix{T}(undef, p, n)
    U = Matrix{T}(undef, m, n)
    V = Matrix{T}(undef, q, n)
    # each trial's initial mean (its own with initial-state inputs)
    if isempty(sm.B0)
        X_p .= sm.x0
    else
        for (j, i) in enumerate(trials)
            X_p[:, j] .= _trial_model(lds, data, i).state_model.x0
        end
    end

    ll = zero(T)
    @views for t in 1:tsteps
        if t > 1
            mul!(X_p, A, X_f)
            X_p .+= b
            if m > 0
                for (j, i) in enumerate(trials)
                    U[:, j] .= data.ux[i][:, t - 1]
                end
                mul!(X_p, B, U, one(T), one(T))
            end
        end
        for (j, i) in enumerate(trials)
            Y[:, j] .= data.y[i][:, t]
        end
        mul!(E, C, X_p)
        E .= Y .- E .- d
        if q > 0
            for (j, i) in enumerate(trials)
                V[:, j] .= data.uy[i][:, t]
            end
            mul!(E, Dm, V, -one(T), one(T))
        end
        W .= E
        ldiv!(S_chol[t], W)
        ll -= T(0.5) * (n * (log2πp + logdet(S_chol[t])) + dot(E, W))
        mul!(X_f, K[t], E)
        X_f .+= X_p
    end
    return ll
end

# The filter log-likelihood of `trials`: batched over the trials of each length.
function _filter_ll_trials(
    lds::LinearDynamicalSystem{T},
    data::Data,
    trials::AbstractVector{<:Integer},
    S_chol::Vector{Cholesky{T,Matrix{T}}},
    K::Vector{Matrix{T}},
) where {T<:Real}
    total = zero(T)
    for len in unique(data.tsteps[trials])
        group = [i for i in trials if data.tsteps[i] == len]
        if length(group) == 1
            i = only(group)
            total += _filter_ll_trial(
                _trial_model(lds, data, i), data.y[i], data.ux[i], data.uy[i], S_chol, K
            )
        else
            total += _filter_ll_batched(lds, data, group, S_chol, K)
        end
    end
    return total
end

"""
    loglikelihood(lds, y; ux=nothing, uy=nothing)

Marginal (observed-data) log-likelihood `∑_{t,n} log p(y_t^n | y_{1:t-1}^n)` of a
Gaussian `LinearDynamicalSystem`, computed by running the Kalman filter and summing
the one-step-ahead predictive densities (latent states integrated out). Valid for
any fitted model with a `GaussianObservationModel`.

The covariance half of the filter (innovation covariances and gains) is
observation-independent and computed once, then shared across all trials
(see `_filter_cov_pass`); the mean half runs over all trials of one length at
once, as matrix products. Trial lengths may differ.

# Arguments
- `y`: observations — `(obs_dim, T)` matrix, `(obs_dim, T, ntrials)` array, or
  `Vector{<:AbstractMatrix}` of per-trial `(obs_dim, T_i)` matrices.
- `ux` / `uy`: optional dynamics / observation input sequences, in the same
  shape family as `y` (matrix, 3-D array, or vector of matrices). Required
  when `size(state_model.B, 2) > 0` / `size(obs_model.D, 2) > 0`.
- `depends_on`: optional `NamedTuple` of per-trial label vectors overriding the
  `depends_on` declared on the models for this call (see the ancillary parameter
  dependency docs). Needed when this dataset's trial count differs from the one
  the labels on the model were written for.

This is the `StatsAPI.loglikelihood` method for the LDS; for the complete-data
log-likelihood `log p(x, y)` given a trajectory `x`, see `joint_loglikelihood`.

Returns the **total** log-likelihood. Divide by `obs_dim * tsteps * ntrials` for a
per-observation score that is comparable across configurations.
"""
function StatsAPI.loglikelihood(
    lds::LinearDynamicalSystem{T,SM,OM},
    y::Observations{T};
    ux0=nothing,
    ux=nothing,
    uy=nothing,
    depends_on::Union{Nothing,NamedTuple}=nothing,
) where {T<:Real,SM<:GaussianStateModel{T},OM<:GaussianObservationModel{T}}
    data = Data(lds, y; ux0=ux0, ux=ux, uy=uy)
    grp = parameter_grouping(lds, length(data.tsteps); depends_on=depends_on, y=data.y)

    #=
    The filter's covariance pass depends only on the parameters and the trial
    length, so it is shared across the trials of one cell exactly as it is
    shared across all trials of an ungrouped model.
    =#
    if grp !== nothing
        total_ll = zero(T)
        for c in 1:(grp.ncells)
            trials = grp.cell_trials[c]
            lds_c = _cell_lds(lds, grp, c)
            S_chol, K = _filter_cov_pass(lds_c, maximum(data.tsteps[n] for n in trials))
            total_ll += _filter_ll_trials(lds_c, data, trials, S_chol, K)
        end
        return total_ll
    end

    S_chol, K = _filter_cov_pass(lds, maximum(data.tsteps))
    return _filter_ll_trials(lds, data, eachindex(data.y), S_chol, K)
end

#=
    marginal_loglikelihood(lds, y; ux=nothing, uy=nothing)

Specific-name companion to [`loglikelihood`](@ref): the marginal (observed-data)
log-likelihood of `lds` with the latent states integrated out. Identical in value
to `loglikelihood(lds, y)`; this name exists so internal call sites can disambiguate
from the complete-data [`joint_loglikelihood`](@ref). Accepts the same observation
forms (3-D array, vector-of-matrices, single matrix) and input kwargs.
=#
function marginal_loglikelihood(lds::LinearDynamicalSystem, y; kwargs...)
    return loglikelihood(lds, y; kwargs...)
end
