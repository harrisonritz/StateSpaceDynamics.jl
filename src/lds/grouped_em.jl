#=============================================================================
Grouped M-step and ELBO for models with `depends_on` set.

The E-step needs no group-specific code: the trials of one cell share every
parameter, so the ordinary smoother + sufficient-statistics aggregator runs on
each cell's sub-`Data` unchanged (see `parameter_groups.jl`). What is left is

  * pooling the per-cell sufficient statistics per parameter *version*, and
  * evaluating the prior terms once per parameter version rather than once per
    cell.

Both are written against a flat list of "units". A unit is one thing that
produced a `SufficientStatistics`: a cell for a `LinearDynamicalSystem`, or a
(regime, cell) pair for an `SLDS`. Each unit carries the `LinearDynamicalSystem`
holding its parameter arrays and, per parameter group, the slot index it uses.
Parameters shared by several units are the *same array object*, so writing
through any one of those units updates all of them.
=============================================================================#

"""
    GroupedSufBuffers{T}

Scratch for pooling per-cell sufficient statistics into one parameter version.
Only the blocks the regression updates read are pooled (`init_n`/`init_xy`,
`dyn_xx`/`dyn_xy`, `obs_xx`/`obs_xy`); the covariance updates never need a
pooled `*_yy` because they accumulate the residual scatter cell by cell, each
with its own regression matrix. That also avoids taking a Cholesky of a pooled
`obs_yy`, which can be rank-deficient for a small group.
"""
struct GroupedSufBuffers{T<:Real}
    suf::SufficientStatistics{T}
    init_yy::Matrix{T}
    dyn_xx::Matrix{T}
    obs_xx::Matrix{T}
    #=
    Pooling writes `obs_xy`, whose column count is the slot's channel count. A
    stitching fit has more than one of those, so the odd-width scratch is built
    on first use and cached for the rest of the fit — bounded by the number of
    distinct widths, and never re-allocated per iteration. Stays empty whenever
    every slot has the model's own `obs_dim`.
    =#
    obs_alt::Dict{Int,SufficientStatistics{T}}
    proto::LinearDynamicalSystem{T}
    tsteps::Vector{Int}
end

function GroupedSufBuffers(
    ::Type{T}, lds::LinearDynamicalSystem{T}, tsteps_per_trial::AbstractVector{Int}
) where {T<:Real}
    D = lds.latent_dim
    dyn_reg_dim = D + 1 + lds.ux_dim
    obs_reg_dim = D + 1 + lds.uy_dim
    #=
    Pooling scratch, so it wants the plain block layout regardless of what the
    state model's own statistics type is — an `LQRSufficientStatistics`
    wraps this layout rather than replacing it.
    =#
    return GroupedSufBuffers{T}(
        _base_td_sufficient_statistics(T, lds, tsteps_per_trial),
        zeros(T, D, D),
        zeros(T, dyn_reg_dim, dyn_reg_dim),
        zeros(T, obs_reg_dim, obs_reg_dim),
        Dict{Int,SufficientStatistics{T}}(),
        lds,
        collect(tsteps_per_trial),
    )
end

#=
The pooling target for a slot of width `p`: the preallocated one when it
already matches, otherwise this fit's cached scratch for that width.
=#
function _obs_pool_target(bufs::GroupedSufBuffers{T}, p::Int) where {T<:Real}
    size(bufs.suf.obs_xy, 2) == p && return bufs.suf
    return get!(bufs.obs_alt, p) do
        lds = bufs.proto
        om = lds.obs_model
        wide = LinearDynamicalSystem{T,typeof(lds.state_model),typeof(om)}(
            lds.state_model, om, lds.latent_dim, p, lds.ux_dim, lds.uy_dim, lds.fit_bool
        )
        return _initialize_td_sufficient_statistics(T, wide, bufs.tsteps)
    end
end

#=
Pooling. A version backed by a single unit reuses that unit's statistics
verbatim, which keeps a fit whose groups happen to be singletons numerically
identical to the corresponding ungrouped fit.
=#
function _pool_init!(
    bufs::GroupedSufBuffers{T}, sufs::AbstractVector, units::AbstractVector{Int}
) where {T<:Real}
    length(units) == 1 && return sufs[units[1]]
    suf = bufs.suf
    n = zero(T)
    fill!(suf.init_xy, zero(T))
    fill!(suf.init_u0y, zero(T))
    fill!(suf.init_u0u0, zero(T))
    M = bufs.init_yy
    fill!(M, zero(T))
    for u in units
        src = sufs[u]
        n += T(src.init_n)
        suf.init_xy .+= src.init_xy
        suf.init_u0y .+= src.init_u0y
        suf.init_u0u0 .+= src.init_u0u0
        M .+= src.init_yy[]
    end
    suf.init_n = n
    suf.init_yy[] = M
    return suf
end

function _pool_dyn!(
    bufs::GroupedSufBuffers{T}, sufs::AbstractVector, units::AbstractVector{Int}
) where {T<:Real}
    length(units) == 1 && return sufs[units[1]]
    suf = bufs.suf
    n = zero(T)
    fill!(suf.dyn_xy, zero(T))
    XX = bufs.dyn_xx
    fill!(XX, zero(T))
    for u in units
        src = sufs[u]
        n += T(src.dyn_n)
        suf.dyn_xy .+= src.dyn_xy
        XX .+= src.dyn_xx[].mat
    end
    suf.dyn_n = n
    Symmetrize!(XX)
    suf.dyn_xx[] = pd_gram(copy(XX); name="grouped dynamics Gram [x b ux]")
    return suf
end

function _pool_obs!(
    bufs::GroupedSufBuffers{T}, sufs::AbstractVector, units::AbstractVector{Int}
) where {T<:Real}
    length(units) == 1 && return sufs[units[1]]
    suf = _obs_pool_target(bufs, size(sufs[units[1]].obs_xy, 2))
    n = zero(T)
    fill!(suf.obs_xy, zero(T))
    XX = bufs.obs_xx
    fill!(XX, zero(T))
    for u in units
        src = sufs[u]
        n += T(src.obs_n)
        suf.obs_xy .+= src.obs_xy
        XX .+= src.obs_xx[].mat
    end
    suf.obs_n = n
    Symmetrize!(XX)
    suf.obs_xx[] = pd_gram(copy(XX); name="grouped emission Gram [x d uy]")
    return suf
end

"""
    CellConstBlocks{T}

The data-only aggregator constants (`Σ y y'`, the bias/`uy` blocks of `obs_xx`
and `obs_xy`, the bias/`ux` blocks of `dyn_xx`) for one cell.

The emission-side blocks are held one per observation model — a single emission
is the one-element case — because a composite's live on its per-member
sub-workspaces, which is also where they are restored to. `dyn_xx` is shared:
it depends only on `ux`.

A grouped fit shares a single `SmoothWorkspace` pool across cells — the O(D²·T)
block-tridiagonal and shared-covariance storage is the expensive part and is
safe to reuse, because a cell's smoothed covariances are consumed by its own
aggregation before the next cell overwrites them. These blocks, by contrast, are
per-cell and must survive between iterations, so they are cached here (all of
them are small: no `tsteps` dimension) and copied back in before each cell's
aggregation instead of being recomputed every E-step.
"""
struct ObsConstBlocks{T<:Real}
    obs_yy::Matrix{T}
    obs_xy::Matrix{T}
    obs_xx::Matrix{T}
end

struct CellConstBlocks{T<:Real}
    obs::Vector{ObsConstBlocks{T}}
    dyn_xx::Matrix{T}
end

"""
    _cache_const_blocks!(sws, lds, data) -> CellConstBlocks

Run `_td_init_const_blocks!` for one cell and take a copy of the result.
"""
function _cache_const_blocks!(
    sws::SmoothWorkspace{T}, lds::LinearDynamicalSystem{T}, data::Data{T}
) where {T<:Real}
    _td_init_const_blocks!(sws, lds, data)
    #=
    Both blocks come from the workspaces the aggregation actually reads. For a
    composite that is the sub-workspaces — the parent has no emission buffers,
    and its `dyn_xx_const` is never filled, so snapshotting it here would restore
    a zero dynamics block and leave `dyn_xx` singular.
    =#
    blocks = _const_block_workspaces(sws, lds)
    return CellConstBlocks{T}(
        [_snapshot_obs_consts(w) for w in blocks], copy(first(blocks).agg.dyn_xx_const)
    )
end

#=
Where a model's emission-side aggregator constants live: on the workspace itself
for a single emission, and on the per-member sub-workspaces for a composite
(whose parent has no emission buffers at all).
=#
_const_block_workspaces(sws::SmoothWorkspace, ::LinearDynamicalSystem) = (sws,)

function _const_block_workspaces(
    sws::SmoothWorkspace{T}, lds::LinearDynamicalSystem{T,S,O}
) where {T<:Real,S<:AbstractStateModel{T},O<:CompositeObservationModel{T}}
    return _obs_workspaces!(sws, lds)
end

function _snapshot_obs_consts(sws::SmoothWorkspace{T}) where {T<:Real}
    return ObsConstBlocks{T}(
        copy(sws.agg.obs_yy_const), copy(sws.agg.obs_xy_const), copy(sws.agg.obs_xx_const)
    )
end

"""
    _restore_const_blocks!(sws, lds, blocks)

Copy a cell's cached aggregator constants back into the shared workspace — into
each member's sub-workspace for a composite emission, which is where the
per-member aggregation reads them.
"""
function _restore_const_blocks!(
    sws::SmoothWorkspace{T}, lds::LinearDynamicalSystem{T}, blocks::CellConstBlocks{T}
) where {T<:Real}
    for (w, b) in zip(_const_block_workspaces(sws, lds), blocks.obs)
        copyto!(w.agg.obs_yy_const, b.obs_yy)
        copyto!(w.agg.obs_xy_const, b.obs_xy)
        copyto!(w.agg.obs_xx_const, b.obs_xx)
        copyto!(w.agg.dyn_xx_const, blocks.dyn_xx)
    end
    return sws
end

"""
    GroupedFitState{T,L,DT}

Everything a grouped EM fit needs per cell: the cell's `LinearDynamicalSystem`
view, its sub-`Data`, its slice of the per-trial smoother output, its
sufficient statistics, its cached aggregator constants, and (Gaussian only) its
batched mean-pass buffers.

`tfs_all` holds the same `FilterSmooth` objects as `cell_tfs`, in original trial
order, for the callers that need results per trial rather than per cell.

`sufs[cell]` is a `SufficientStatistics` for a single observation model, and a
`NamedTuple` of one per member for a composite (see `_state_suf`).

`bufs` is a [`GroupedSufBuffers`](@ref) for a single observation model, and a
`NamedTuple` of them — one per member, each shaped by that member's own widths —
for a composite. The state-side pooling reads any of them (see
[`_state_bufs`](@ref)).
"""
struct GroupedFitState{T<:Real,L,DT,B,SF}
    cell_lds::Vector{L}
    cell_data::Vector{DT}
    cell_tfs::Vector{TrialFilterSmooth{T}}
    tfs_all::TrialFilterSmooth{T}
    sufs::Vector{SF}
    cell_consts::Vector{CellConstBlocks{T}}
    cell_batched::Vector{Union{Nothing,BatchedBuffers{T}}}
    cell_sws::Vector{Vector{SmoothWorkspace{T}}}
    bufs::B
end

"""
    _grouped_fit_state(lds, data, grp, sws_pool; batched=false)

Build the per-cell fit state. `batched=true` additionally allocates each cell's
BLAS-3 mean-pass buffers (Gaussian path only, and only for cells whose trials
are equal-length and plural); their total footprint is proportional to the
number of trials, so it matches an ungrouped fit's.
"""
function _grouped_fit_state(
    lds::LinearDynamicalSystem{T,S,O},
    data::Data{T},
    grp::ParameterGrouping,
    sws_pool::Vector{SmoothWorkspace{T}};
    batched::Bool=false,
) where {T<:Real,S<:AbstractStateModel{T},O<:AbstractObservationModel{T}}
    ncells = grp.ncells
    ntrials = length(data.tsteps)
    cell_lds = _cell_ldss(lds, grp)
    cell_data = [_subset_data(data, grp.cell_trials[c]) for c in 1:ncells]

    #=
    Per-trial smoother storage. `cov_alias` is decided per cell: the smoother
    aliases every equal-length trial's `p_smooth` to the shared cache, so those
    trials would otherwise each carry a dead (D, D, T) allocation. A Laplace
    fit that is not aliased keeps its posteriors compact (see `FilterSmooth`).
    =#
    compact = _compact_posteriors(lds)
    fs_all = Vector{FilterSmooth{T}}(undef, ntrials)
    cell_batched = Vector{Union{Nothing,BatchedBuffers{T}}}(undef, ncells)
    for c in 1:ncells
        trials = grp.cell_trials[c]
        tsteps = data.tsteps[trials]
        equal_len = length(trials) > 1 && all(t -> t == tsteps[1], tsteps)
        alias = batched && equal_len
        for (i, n) in enumerate(trials)
            fs_all[n] = initialize_FilterSmooth(
                lds, tsteps[i]; cov_alias=alias, compact=compact && !alias
            )
        end
        cell_batched[c] = if batched && equal_len && _supports_batched(lds)
            #=
            The cell's own channel count, not the parent's: these buffers hold
            that cell's `y`, which under stitching is one session's channels.
            Identical to `lds.obs_dim` whenever every session has the same
            width, so the uniform case is unchanged.
            =#
            BatchedBuffers(
                T,
                lds.latent_dim,
                cell_lds[c].obs_dim,
                tsteps[1],
                length(trials);
                ux_dim=lds.ux_dim,
                uy_dim=lds.uy_dim,
            )
        else
            nothing
        end
    end

    cell_tfs = [
        TrialFilterSmooth([fs_all[n] for n in grp.cell_trials[c]]) for c in 1:ncells
    ]
    sufs = [
        _initialize_td_sufficient_statistics(T, cell_lds[c], cell_data[c].tsteps) for
        c in 1:ncells
    ]
    #=
    Each cell's constants are cached from that cell's own workspace, whose
    aggregator blocks are already the right width. With uniform `obs_dim` every
    cell aliases the shared pool, so this is the previous behaviour exactly.
    =#
    cell_sws = _cell_sws_pools(lds, data, grp, cell_lds, sws_pool)
    cell_consts = [
        _cache_const_blocks!(cell_sws[c][1], cell_lds[c], cell_data[c]) for c in 1:ncells
    ]

    return GroupedFitState(
        cell_lds,
        cell_data,
        cell_tfs,
        TrialFilterSmooth(fs_all),
        sufs,
        cell_consts,
        cell_batched,
        cell_sws,
        _grouped_suf_buffers(lds, data.tsteps),
    )
end

"""
    _cell_workspace(base, latent_dim, obs_dim, tsteps; ux_dim, uy_dim)

A `SmoothWorkspace` for one cell of a stitching fit, reusing every expensive
buffer in `base` and allocating only the ones whose shape depends on the cell's
channel count.

The shared storage is the O(D²·T) part — the block-tridiagonal solver and the
two smoothed-covariance caches — and it is safe to share for exactly the reason
the pool itself is: a cell's covariances are consumed by its own aggregation
before the next cell runs. What cannot be shared is anything shaped by
`obs_dim`, since under stitching that differs per session.

These are built once per fit, not per iteration, so a long fit allocates no
more than a short one.
"""
function _cell_workspace(
    base::SmoothWorkspace{T},
    latent_dim::Int,
    obs_dim::Int,
    tsteps::Int;
    ux_dim::Int=0,
    uy_dim::Int=0,
) where {T<:Real}
    dyn_reg_dim = latent_dim + 1 + ux_dim
    obs_reg_dim = latent_dim + 1 + uy_dim
    agg = TDAggBuffers{T}(
        base.agg.p_smooth_shared,                  # shared (D, D, T)
        base.agg.p_smooth_tt1_shared,              # shared (D, D, T)
        zeros(T, 1, latent_dim),                   # init_xy
        zeros(T, dyn_reg_dim, latent_dim),         # dyn_xy
        zeros(T, obs_reg_dim, obs_dim),            # obs_xy
        zeros(T, latent_dim, latent_dim),          # sum_smooth_cov_prev
        zeros(T, latent_dim, latent_dim),          # sum_smooth_cov_next
        zeros(T, latent_dim, latent_dim),          # sum_smooth_cov_all
        zeros(T, latent_dim, latent_dim),          # sum_smooth_xcov
        zeros(T, obs_dim, obs_dim),                # obs_yy_const
        zeros(T, obs_reg_dim, obs_dim),            # obs_xy_const
        zeros(T, obs_reg_dim, obs_reg_dim),        # obs_xx_const
        zeros(T, dyn_reg_dim, dyn_reg_dim),        # dyn_xx_const
    )
    return SmoothWorkspace{T}(
        base.btd,                                  # shared block-tridiagonal storage
        SmoothConstants(T, latent_dim, obs_dim),
        NewtonBuffers(T, latent_dim, obs_dim, tsteps),
        RegressionBuffers(T, latent_dim, obs_dim; ux_dim=ux_dim, uy_dim=uy_dim),
        ElboBuffers(T, latent_dim, obs_dim),
        agg,
        nothing,                                   # set by `_prepare_cell!`
        nothing,                                   # batched Poisson scratch, allocated on first use
        nothing,                                   # per-observation-model sub-workspaces
        base.vi,                                   # shared Gaussian variational scratch
    )
end

"""
    _cell_sws_pools(lds, data, grp, cell_lds, sws_pool)

One workspace pool per cell, parallel to `sws_pool`.

When every cell has the parent's `obs_dim` — which includes every fit that does
not use `depends_on` at all, and every grouped fit whose sessions have the same
width — each cell simply aliases `sws_pool`, so nothing extra is allocated and
the code path is the one that existed before stitching. Only a genuinely ragged
fit builds per-cell workspaces, and even then the O(D²·T) storage is shared.
"""
function _cell_sws_pools(
    lds::LinearDynamicalSystem{T},
    data::Data{T},
    grp::ParameterGrouping,
    cell_lds::AbstractVector,
    sws_pool::Vector{SmoothWorkspace{T}},
) where {T<:Real}
    #=
    Comparing the *shape* rather than `obs_dim` alone is what makes this correct
    for a composite: its parent workspace carries no emission buffers, so every
    cell's `obs_dim` is zero and the widths that actually differ are the
    members'.
    =#
    parent_shape = _cell_obs_shape(lds)
    all(c -> _cell_obs_shape(cell_lds[c]) == parent_shape, 1:(grp.ncells)) &&
        return [sws_pool for _ in 1:(grp.ncells)]

    T_max = maximum(data.tsteps)
    return [
        [
            _cell_workspace(
                base,
                lds.latent_dim,
                _ws_obs_dim(cell_lds[c]),
                T_max;
                ux_dim=lds.ux_dim,
                uy_dim=_ws_uy_dim(cell_lds[c]),
            ) for base in sws_pool
        ] for c in 1:(grp.ncells)
    ]
end

"""
    _prepare_cell!(sws_pool, state, cell) -> Vector{SmoothWorkspace}

Point the workspaces at one cell: swap in that cell's batched buffers and
restore its aggregator constants. Returns the pool the cell's E-step should
run on, which is `sws_pool` itself unless the fit stitches sessions of
differing width.
"""
function _prepare_cell!(
    sws_pool::Vector{SmoothWorkspace{T}}, state::GroupedFitState, cell::Int
) where {T<:Real}
    pool = state.cell_sws[cell]
    pool[1].batched = state.cell_batched[cell]
    _restore_const_blocks!(pool[1], state.cell_lds[cell], state.cell_consts[cell])
    return pool
end

"""
    _grouped_sws_pool(lds, data)

Workspace pool shared by every cell of a grouped fit. Sized at the longest trial
across all cells; `batched` stays `nothing` here because each cell's BLAS-3
buffers are swapped in from the `GroupedFitState` by `_prepare_cell!`.

Sharing the pool is what keeps a grouped fit's memory at the ungrouped fit's
level: the O(D²·T) block-tridiagonal and shared-covariance storage is allocated
once rather than once per group, which matters when the groups are recording
sessions and there are dozens of them.
"""
function _grouped_sws_pool(lds::LinearDynamicalSystem{T}, data::Data{T}) where {T<:Real}
    T_max = maximum(data.tsteps)
    npool = min(Threads.maxthreadid(), length(data.tsteps))
    #=
    Sized at the widest session, not at the parent's `obs_dim`: under stitching
    each cell has its own channel count and the parent's is only the template's.
    Cells narrower than the maximum use the leading rows and columns. A composite
    parent carries no emission buffers at all, so its width is zero and each
    cell's members are sized on their own sub-workspaces.
    =#
    obs_max = _pool_obs_width(lds, data)
    return [
        SmoothWorkspace(
            T, lds.latent_dim, obs_max, T_max; ux_dim=lds.ux_dim, uy_dim=_ws_uy_dim(lds)
        ) for _ in 1:npool
    ]
end

#=
Widest emission the shared pool has to accommodate: the widest session for a
single observation model, and nothing at all for a composite.
=#
_pool_obs_width(::LinearDynamicalSystem, data::Data) = maximum(size(yt, 1) for yt in data.y)

function _pool_obs_width(
    ::LinearDynamicalSystem{T,S,O}, ::Data
) where {T<:Real,S<:AbstractStateModel{T},O<:CompositeObservationModel{T}}
    return 0
end

"""
    _grouped_smooth(lds, data, grp, y)

Smooth each cell with its own parameters and reassemble the results in the
original trial order. Results are copied out per cell before the next one runs:
the equal-length fast path aliases every trial's `p_smooth` to the workspace's
shared covariance cache, which the next cell overwrites.
"""
function _grouped_smooth(
    lds::LinearDynamicalSystem{T},
    data::Data{T},
    grp::ParameterGrouping,
    y;
    newton_max_iter=20,
    newton_tol=1e-6,
    inference=:laplace,
    variational_max_iter=100,
    variational_tol=1e-4,
) where {T<:Real}
    ntrials = length(data.tsteps)
    xs = Vector{Matrix{T}}(undef, ntrials)
    Ps = Vector{Array{T,3}}(undef, ntrials)
    sws_pool = _grouped_sws_pool(lds, data)
    cell_lds = _cell_ldss(lds, grp)
    cell_pools = _cell_sws_pools(lds, data, grp, cell_lds, sws_pool)

    for c in 1:(grp.ncells)
        trials = grp.cell_trials[c]
        cell_data = _subset_data(data, trials)
        tfs = initialize_FilterSmooth(cell_lds[c], cell_data.tsteps)::TrialFilterSmooth{T}
        if cell_lds[c].obs_model isa NonQuadraticEmission
            smooth!(
                cell_lds[c],
                tfs,
                cell_data,
                cell_pools[c];
                max_iter=newton_max_iter,
                tol=T(newton_tol),
                inference,
                variational_max_iter,
                variational_tol,
            )
        else
            smooth!(cell_lds[c], tfs, cell_data, cell_pools[c])
        end
        for (i, n) in enumerate(trials)
            xs[n] = copy(tfs[i].x_smooth)
            Ps[n] = copy(tfs[i].p_smooth)
        end
    end

    return _grouped_smooth_output(xs, Ps, y)
end

# Public-shape return convention, matching `_collect_smooth_output`.
_grouped_smooth_output(xs, Ps, ::AbstractMatrix) = (xs[1], Ps[1])
_grouped_smooth_output(xs, Ps, _) = (xs, Ps)
# A composite's members all have the same container shape, so any of them says
# whether this was a single-trial or a multi-trial call.
function _grouped_smooth_output(xs, Ps, y::NamedTuple)
    return _grouped_smooth_output(xs, Ps, first(values(y)))
end

"""
    _units_by_slot(slots) -> Vector{Vector{Int}}

Group unit indices by the parameter version they use, one entry per occupied
version. A `depends_on` label that no unit uses is skipped rather than fitted
from an empty sufficient statistic.
"""
function _units_by_slot(slots::AbstractVector{Int})
    out = Vector{Int}[]
    seen = Int[]
    for (u, s) in enumerate(slots)
        i = findfirst(isequal(s), seen)
        if i === nothing
            push!(seen, s)
            push!(out, [u])
        else
            push!(out[i], u)
        end
    end
    return out
end

"""
    _distinct_by_slot(slots, units) -> Vector{Int}

One representative unit per distinct value of `slots` within `units`. Used to
add a prior term once per distinct parameter version when the prior's group is
finer than the group being updated (e.g. several `[A b B]` sharing one `Q`).
"""
function _distinct_by_slot(slots::AbstractVector{Int}, units::AbstractVector{Int})
    reps = Int[]
    seen = Int[]
    for u in units
        s = slots[u]
        if !(s in seen)
            push!(seen, s)
            push!(reps, u)
        end
    end
    return reps
end

# ============================================================================
# Shared regression under per-unit residual covariance
# ============================================================================

"""
    _shared_noise(noise_slots, units) -> Bool

Whether every unit in `units` also shares one residual-covariance version.
Decides which estimator [`_grouped_update_A_b!`](@ref) /
[`_grouped_update_C_d!`](@ref) reach for.
"""
function _shared_noise(noise_slots::AbstractVector{Int}, units::AbstractVector{Int})
    length(units) == 1 && return true
    s = noise_slots[units[1]]
    return all(u -> noise_slots[u] == s, units)
end

"""
    _tied_gls_regression(Szz, Szy, Σ, prior, Σ_prior) -> W

Fit one regression matrix `W` (`p × m`) shared by several units whose residual
covariances `Σ[u]` (`p × p`) differ. `Szz[u]` is the unit's `m × m` regressor
Gram matrix and `Szy[u]` its `m × p` cross-product (the `*_xx` / `*_xy` blocks
of a `SufficientStatistics`).

Pooling the units' statistics and solving the ordinary normal equations
maximizes the objective only when the units also share `Σ` — held fixed, it
divides out of `∂/∂W`. When it does not, the output rows couple:

```math
Σᵤ Σᵤ⁻¹ (Szyᵤ' − W Szzᵤ) = 0
```

which vectorizes to the `(p·m)`-square system

```math
[Σᵤ (Szzᵤ ⊗ Σᵤ⁻¹)] vec(W) = vec(Σᵤ Σᵤ⁻¹ Szyᵤ')
```

(the leading `Σᵤ` of each side is the sum over units, not a covariance.)

A matrix-normal `prior` on `W` contributes `Λ ⊗ Σ_prior⁻¹` on the left and
`Σ_prior⁻¹ M₀ Λ` on the right, where `Σ_prior` is the covariance the prior's
row scale refers to. Its row scale is a residual covariance, and there is no
single one here, so the caller picks the representative it stores the fitted
`W` on.

With every `Σ[u]` equal this returns exactly [`mn_map`](@ref)'s answer — the
common factor cancels from both sides — so the cheap pooled path is a special
case of this one rather than a different estimator.

Costs `O((p·m)³)` and `O((p·m)²)` memory. For a wide emission that dominates
the whole M-step, so callers should reach for it only when the residual
covariance genuinely is not shared.
"""
function _tied_gls_regression(
    Szz::AbstractVector{<:AbstractMatrix{T}},
    Szy::AbstractVector{<:AbstractMatrix{T}},
    Σ::AbstractVector{<:AbstractMatrix{T}},
    prior::Union{Nothing,MNPrior},
    Σ_prior::AbstractMatrix{T},
    ;
    free_cols::Union{Nothing,AbstractVector{Int}}=nothing,
) where {T<:Real}
    m = size(Szz[1], 1)
    p = size(Szy[1], 2)

    if free_cols !== nothing && length(free_cols) < m
        cols = collect(free_cols)
        Wfree = _tied_gls_regression(
            [Matrix(S[cols, cols]) for S in Szz],
            [Matrix(Y[cols, :]) for Y in Szy],
            Σ,
            _restrict_mn_prior(prior, cols),
            Σ_prior,
        )
        W = zeros(T, p, m)
        W[:, cols] .= Wfree
        return W
    end

    lhs = zeros(T, m * p, m * p)
    rhs = zeros(T, p, m)
    for u in eachindex(Szz)
        Σinv = inv(cholesky(Symmetric(Σ[u])))
        # vec(Σ⁻¹ W Szz) = (Szz ⊗ Σ⁻¹) vec(W), Szz symmetric.
        lhs .+= kron(Szz[u], Σinv)
        mul!(rhs, Σinv, transpose(Szy[u]), one(T), one(T))
    end

    if prior !== nothing
        Σinv0 = inv(cholesky(Symmetric(Σ_prior)))
        lhs .+= kron(prior.Λ, Σinv0)
        mul!(rhs, Σinv0, prior.M₀ * prior.Λ, one(T), one(T))
    end

    return reshape(Symmetric(lhs) \ vec(rhs), p, m)
end

#= A matrix-normal prior on one unit's regression, as observations added to its
statistics: its maximum has the same normal equations as `Λ` more of the regressors'
moments, and `Λ M₀'` more of their moments with the outcomes. The residual covariance
that scales the prior is then the unit's own. =#
_add_mn_prior(Szz::AbstractMatrix, Szy::AbstractMatrix, ::Nothing) = (Szz, Szy)
function _add_mn_prior(Szz::AbstractMatrix, Szy::AbstractMatrix, prior::MNPrior)
    return Szz .+ prior.Λ, Szy .+ prior.Λ * transpose(prior.M₀)
end

"""
    _tied_gls_blocks(Szz, Szy, Σ; tol=1e-10, max_iter=500) -> W

The regression of [`_tied_gls_regression`](@ref) (without a prior) in `O(p³ + m³)` time
and `O(p² + m²)` memory: it solves

```math
Σᵤ Pᵤ (Szyᵤ' − W Szzᵤ) = 0,   Pᵤ = Σᵤ⁻¹
```

without forming the `(p·m)`-square system, for a regression with thousands of rows and
columns between them.

With two units it is a closed form. There are matrices `L` and `S` that diagonalise both
precisions and both Gram matrices, `L'PᵤL = diag(pᵤ)` and `S'SzzᵤS = diag(gᵤ)`, scaled so
that `p₁ + p₂ = 1` and `g₁ + g₂ = 1`. In those coordinates the equation is one division per
entry: `Z[i, j] = (L'(Σᵤ PᵤSzyᵤ')S)[i, j] / Σᵤ pᵤ[i] gᵤ[j]`, and `W = L Z S'`. Only the
units' summed Gram matrix has to be invertible, so a regressor that one unit never sees
does no harm.

With more units there is no such pair in general, and conjugate gradients solve it to a
relative residual of `tol`. The preconditioner is the system's Kronecker product
approximation: the units' summed Gram matrix, and their precisions averaged by their shares
of it. It warns when `max_iter` iterations do not get there.
"""
function _tied_gls_blocks(
    Szz::AbstractVector{<:AbstractMatrix{T}},
    Szy::AbstractVector{<:AbstractMatrix{T}},
    Σ::AbstractVector{<:AbstractMatrix{T}};
    tol::Real=1e-10,
    max_iter::Int=500,
) where {T<:Real}
    U = length(Szz)
    P = [_symmetric_inverse(Matrix{T}(S)) for S in Σ]
    rhs = sum(P[u] * transpose(Szy[u]) for u in 1:U)
    #= A regressor that no unit sees makes the sum singular. Its ridge (`pd_gram`), which
    then pins that coefficient near zero, has to be part of the equation as well. =#
    total = Matrix(Symmetric(sum(Szz)))
    gram = pd_gram(copy(total); name="tied Gram", warn_on_ridge=false)
    ridge = (gram.mat[1, 1] - total[1, 1]) / U
    G = [Matrix(Symmetric(S + ridge * I)) for S in Szz]

    if U == 2
        L, p = _simultaneous_diagonals(P[1], P[2], cholesky(Symmetric(P[1] + P[2])))
        S, g = _simultaneous_diagonals(G[1], G[2], gram.chol)
        scale = p[1] .* g[1]' .+ p[2] .* g[2]'
        return L * ((L' * rhs * S) ./ scale) * S'
    end

    share = [dot(inv(gram.chol), S) for S in G] ./ size(total, 1)
    mean_precision = cholesky(Symmetric(sum(share .* P)))
    apply(W) = sum(P[u] * W * G[u] for u in 1:U)
    precondition(R) = (mean_precision \ R) / gram.chol
    return _conjugate_gradients(apply, precondition, rhs, T(tol), max_iter)
end

# The matrix `L` with `L'XL` and `L'YL` diagonal and of sum one, and those diagonals, for
# symmetric positive semidefinite `X` and `Y`. `F` is the Cholesky factor of `X + Y`.
function _simultaneous_diagonals(X::AbstractMatrix, Y::AbstractMatrix, F::Cholesky)
    half = F.L \ X
    whitened = transpose(F.L \ transpose(half))
    V = eigvecs(Symmetric(Matrix(whitened)))
    L = F.U \ V
    diagonal(M) = max.(vec(sum(L .* (M * L); dims=1)), 0)
    return L, (diagonal(X), diagonal(Y))
end

#= Conjugate gradients for the symmetric positive definite operator `apply` on matrices,
from the preconditioner's solution. The recursion's residual drifts from the true one, which
is therefore computed again when it is small enough, and the iteration continued if the
true one is not. =#
function _conjugate_gradients(
    apply, precondition, rhs::AbstractMatrix{T}, tol::T, max_iter::Int
) where {T<:Real}
    W = precondition(rhs)
    target = tol * norm(rhs)
    residual, iterations = rhs .- apply(W), 0
    while norm(residual) > target && iterations < max_iter
        R = residual
        Z = precondition(R)
        direction, rz = Z, dot(R, Z)
        while iterations < max_iter && norm(R) > target / 2
            iterations += 1
            image = apply(direction)
            step = rz / dot(direction, image)
            W = W .+ step .* direction
            R = R .- step .* image
            Z = precondition(R)
            rz_new = dot(R, Z)
            direction = Z .+ (rz_new / rz) .* direction
            rz = rz_new
        end
        residual = rhs .- apply(W)
    end
    norm(residual) <= target || @warn(
        "the regression that several states share did not reach its tolerance in an " *
            "M-step; the last iterate is used. Shown once.",
        iterations,
        relative_residual = norm(residual) / norm(rhs),
        tolerance = tol,
        maxlog = 1,
    )
    return W
end

"""
    _split_mn_prior(prior, tied, free, context) -> (prior_tied, prior_free)

Split a matrix-normal prior on a regression across a column partition, for a
regression whose `tied` columns are shared and whose `free` columns are not.

The prior term is `−½ tr(Σ⁻¹ (W − M₀) Λ (W − M₀)')`, which separates into a
tied part and a free part exactly when `Λ[tied, free]` is zero — true for the
ridge and per-column priors that make up the common cases. When it is not, the
prior ties the two blocks together and there is no split to make: that throws
rather than quietly dropping the cross term.

`nothing` in, `(nothing, nothing)` out.
"""
_split_mn_prior(::Nothing, ::AbstractVector{Int}, ::AbstractVector{Int}, ::AbstractString) =
    (nothing, nothing)

function _split_mn_prior(
    prior::MNPrior,
    tied::AbstractVector{Int},
    free::AbstractVector{Int},
    context::AbstractString,
)
    Λ = prior.Λ
    coupling = @views maximum(abs, Λ[tied, free]; init=zero(eltype(Λ)))
    iszero(coupling) || throw(
        ArgumentError(
            "$context: the matrix-normal prior on this regression has a column " *
            "precision `Λ` that couples the tied columns to the free ones " *
            "(`maximum(abs, Λ[tied, free]) = $coupling`), so the prior cannot be " *
            "split between the shared block and the per-regime ones. Tie the whole " *
            "regression, use a prior whose `Λ` is block-diagonal across the split " *
            "(a diagonal `Λ` always is), or drop the prior.",
        ),
    )
    return (
        MNPrior(prior.M₀[:, tied], Λ[tied, tied]), MNPrior(prior.M₀[:, free], Λ[free, free])
    )
end

# A unit's part of a matrix-normal prior on the columns `cols`: that on its `own` ones,
# where another unit prices the others.
function _owned_mn_prior(
    prior::MNPrior, own::AbstractVector{Int}, cols::AbstractVector{Int}
)
    others = setdiff(cols, own)
    return last(_split_mn_prior(prior, others, own, "a regression shared in part"))
end

"""
    _partial_tied_regression(Szz, Szy, Σ, priors, tied, context) -> Vector{Matrix}

Fit one regression per unit under a *column* tie: the `tied` columns of `W` are
shared by every unit, the rest stay free. Returns each unit's full `p × m` `W`,
with the shared columns identical across them.

Sharing part of a regression is still a linear problem, and it reduces to the
whole-regression one. Stationarity in a unit's free block gives

```math
Wᶠᵤ = (Szyᵤ[free,:]' − Wᵗ Szzᵤ[tied,free]') Szzᵤ[free,free]⁻¹
```

with the unit's own noise cancelling, since only that unit's term involves it.
Substituting it into the shared block's condition leaves the same system
[`_tied_gls_regression`](@ref) solves, over statistics with the free columns
projected out — Frisch–Waugh–Lovell, once per unit:

```math
S̃zzᵤ = Szzᵤ[tied,tied] − Szzᵤ[tied,free] Szzᵤ[free,free]⁻¹ Szzᵤ[free,tied]
```

So the cheap pooled path, the whole-regression GLS and this one are the same
estimator seen at three levels of sharing, and a partial tie costs one extra
`|free|`-square solve per unit on top of the tied fit.

A matrix-normal prior is scaled by the residual covariance, so the prior on the shared
columns is counted once per `Σ`, as for a regression tied whole. `noise_slots[u]` is the
version of `Σ` that unit `u` has; by default all units share one. When every unit has a
`Σ` of its own, each has its whole prior. When some share one, the prior splits: every
unit has the part on its free columns, and the first unit with each `Σ` that on the shared
ones too — see [`_split_mn_prior`](@ref) for when that split is available.

`held[u]`, a `p × m` matrix, keeps unit `u`'s free columns at that matrix's; its
statistics still inform the shared ones. `blocks=true` solves for the shared columns with
[`_tied_gls_blocks`](@ref), for ties whose system is too large to form.
"""
function _partial_tied_regression(
    Szz::AbstractVector{<:AbstractMatrix{T}},
    Szy::AbstractVector{<:AbstractMatrix{T}},
    Σ::AbstractVector{<:AbstractMatrix{T}},
    priors::AbstractVector,
    tied::AbstractVector{Int},
    context::AbstractString;
    noise_slots::AbstractVector{Int}=ones(Int, length(Szz)),
    held::AbstractVector=fill(nothing, length(Szz)),
    blocks::Bool=false,
) where {T<:Real}
    m = size(Szz[1], 1)
    U = length(Szz)
    free = setdiff(1:m, tied)

    # Whole-regression tie: no free block to project out.
    if isempty(free)
        W = _tied_gls_regression(Szz, Szy, Σ, priors[1], Σ[1])
        return [copy(W) for _ in 1:U]
    end

    priced = _distinct_by_slot(noise_slots, 1:U)    # the first unit with each `Σ`
    prior_tied = nothing
    Sff = Vector{Matrix{T}}(undef, U)   # free Gram, prior-augmented
    Sfy = Vector{Matrix{T}}(undef, U)   # free cross-product, prior-augmented
    Sft = Vector{Matrix{T}}(undef, U)   # free × tied block
    Szz_r = Vector{Matrix{T}}(undef, U)
    Szy_r = Vector{Matrix{T}}(undef, U)

    for u in 1:U
        Gu, Yu, pt, pf = Szz[u], Szy[u], nothing, nothing
        if length(priced) == U
            Gu, Yu = _add_mn_prior(Gu, Yu, priors[u])
        else
            pt, pf = _split_mn_prior(priors[u], tied, free, context)
            u == 1 && (prior_tied = pt)
        end

        Aff = Matrix(@view Gu[free, free])
        Aft = Matrix(@view Gu[free, tied])
        Att = Matrix(@view Gu[tied, tied])
        Yf = Matrix(@view Yu[free, :])
        Yt = Matrix(@view Yu[tied, :])
        # unit 1's is `prior_tied`
        u > 1 && u in priced && ((Att, Yt) = _add_mn_prior(Att, Yt, pt))
        if pf !== nothing
            Aff .+= pf.Λ
            Yf .+= pf.Λ * transpose(pf.M₀)
        end
        Sff[u], Sfy[u], Sft[u] = Aff, Yf, Aft

        if held[u] !== nothing
            Szz_r[u] = Att
            Szy_r[u] = Yt - transpose(Aft) * transpose(held[u][:, free])
            continue
        end
        Fchol = cholesky(Symmetric(Aff))
        Szz_r[u] = Att - transpose(Aft) * (Fchol \ Aft)
        Szy_r[u] = Yt - transpose(Aft) * (Fchol \ Yf)
    end

    W_tied = if blocks
        Szz_r[1], Szy_r[1] = _add_mn_prior(Szz_r[1], Szy_r[1], prior_tied)
        _tied_gls_blocks(Szz_r, Szy_r, Σ)
    else
        _tied_gls_regression(Szz_r, Szy_r, Σ, prior_tied, Σ[1])
    end

    p = size(W_tied, 1)
    out = Vector{Matrix{T}}(undef, U)
    for u in 1:U
        W_free = if held[u] === nothing
            (transpose(Sfy[u]) - W_tied * transpose(Sft[u])) / Symmetric(Sff[u])
        else
            held[u][:, free]
        end
        W = Matrix{T}(undef, p, m)
        W[:, tied] .= W_tied
        W[:, free] .= W_free
        out[u] = W
    end
    return out
end

# ============================================================================
# Grouped parameter updates
# ============================================================================

function _grouped_update_x0!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots::AbstractVector{Int},
    noise_slots::AbstractVector{Int},
    bufs::GroupedSufBuffers,
)
    ldss[1].fit_bool[_G_X0] || return nothing
    for units in _units_by_slot(slots)
        if _shared_noise(noise_slots, units)
            update_initial_state_mean!(ldss[units[1]], _pool_init!(bufs, sufs, units))
            continue
        end
        # A shared initial regression with distinct P0s is GLS, just like a
        # shared dynamics/emission regression with distinct noise covariances.
        # Match the objective's MN prior once per coefficient/P0 pair, never
        # once per session cell that happens to reuse that pair.
        T = eltype(ldss[first(units)].state_model.P0)
        gram = Matrix{T}[]
        cross = Matrix{T}[]
        noise = Matrix{T}[]
        reps = _distinct_by_slot(noise_slots, units)
        for u in units
            sm, suf = ldss[u].state_model, sufs[u]
            xx = isempty(sm.B0) ? fill(T(suf.init_n), 1, 1) : copy(suf.init_u0u0)
            xy = isempty(sm.B0) ? copy(suf.init_xy) : copy(suf.init_u0y)
            if u in reps && sm.x0_prior !== nothing
                xx .+= sm.x0_prior.Λ
                xy .+= sm.x0_prior.Λ * sm.x0_prior.M₀'
            end
            push!(gram, xx)
            push!(cross, xy)
            push!(noise, sm.P0)
        end
        W = _tied_gls_regression(gram, cross, noise, nothing, first(noise))
        _initial_coefficients(ldss[first(units)].state_model) .= W
    end
    return nothing
end

function _grouped_update_P0!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots::AbstractVector{Int},
    slots_x0::AbstractVector{Int},
    sws::SmoothWorkspace{T},
) where {T<:Real}
    ldss[1].fit_bool[_G_P0] || return nothing
    S0 = sws.reg.S0_sum
    for units in _units_by_slot(slots)
        fill!(S0, zero(T))
        N = zero(T)
        for u in units
            _accumulate_init_scatter!(S0, ldss[u], sufs[u])
            N += T(sufs[u].init_n)
        end
        for u in _distinct_by_slot(slots_x0, units)
            _accumulate_x0_prior_scatter!(S0, ldss[u])
            N += T(_x0_prior_width(ldss[u]))
        end
        Symmetrize!(S0)
        _finalize_P0!(ldss[units[1]], S0, N)
    end
    return nothing
end

# Identify the columns that alias across dynamics slots. This also works when
# several emission cells use the same state-parameter version.
function _grouped_dyn_tied_cols(ldss, slots)
    reps = _slot_representatives(slots)
    length(reps) > 1 || return Int[]
    sm = ldss[first(reps)].state_model
    sm isa GaussianStateModel || return Int[]
    shared = Symbol[
        n for n in (:A, :b, :B) if
        all(getproperty(ldss[u].state_model, n) === getproperty(sm, n) for u in reps)
    ]
    cols = _tied_dyn_cols(shared, ldss[1].latent_dim, ldss[1].ux_dim)
    return length(cols) == ldss[1].latent_dim + 1 + ldss[1].ux_dim ? Int[] : cols
end

#= The columns of its `[A b B]` that each unit's prior prices (`nothing`: all), when the
dynamics slots share some of them. `Q` scales the prior, so the one on the shared columns
counts once per `Q`, with the first dynamics slot that has it: `_tied_prior_cols` for units
that may share some of their `Q`s. =#
function _grouped_dyn_prior_cols(ldss, slots, slots_q)
    tied = _grouped_dyn_tied_cols(ldss, slots)
    isempty(tied) && return nothing
    width = ldss[1].latent_dim + 1 + ldss[1].ux_dim
    free = setdiff(1:width, tied)
    first_slot(q) = slots[findfirst(==(q), slots_q)]
    return Union{Nothing,Vector{Int}}[
        s == first_slot(q) ? nothing : free for (s, q) in zip(slots, slots_q)
    ]
end

function _grouped_update_A_b!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots::AbstractVector{Int},
    slots_q::AbstractVector{Int},
    sws::SmoothWorkspace,
    bufs::GroupedSufBuffers,
)
    tied = _grouped_dyn_tied_cols(ldss, slots)
    if !isempty(tied)
        ldss[1].fit_bool[_G_AB] || return nothing
        groups = _units_by_slot(slots)
        all(_shared_noise(slots_q, units) for units in groups) || throw(
            ArgumentError(
                "partial dynamics dependence requires one Q version per dynamics level"
            ),
        )
        reps = first.(groups)
        xx = [copy(_pool_dyn!(bufs, sufs, units).dyn_xx[].mat) for units in groups]
        xy = [copy(_pool_dyn!(bufs, sufs, units).dyn_xy) for units in groups]
        W = _partial_tied_regression(
            xx,
            xy,
            [ldss[u].state_model.Q for u in reps],
            [ldss[u].state_model.AB_prior for u in reps],
            tied,
            "partial dynamics depends_on";
            noise_slots=slots_q[reps],
        )
        for (j, units) in enumerate(groups), u in units
            _unpack_dyn_W!(ldss[u], W[j])
        end
        return nothing
    end
    for units in _units_by_slot(slots)
        lds = ldss[units[1]]
        if _shared_noise(slots_q, units)
            # One `Q` over these units ⇒ it divides out and pooled OLS is exact.
            update_A_b!(lds, _pool_dyn!(bufs, sufs, units), sws)
        elseif lds.fit_bool[_G_AB]
            #= The prior's row scale is `Q`. Units with different `Q`s are different
            instances of the prior, one per `Q`, which is how the update of `Q` and the
            log prior count it. =#
            priced = _distinct_by_slot(slots_q, units)
            stats = map(units) do u
                prior = u in priced ? ldss[u].state_model.AB_prior : nothing
                _add_mn_prior(sufs[u].dyn_xx[].mat, sufs[u].dyn_xy, prior)
            end
            W = _tied_gls_regression(
                first.(stats),
                last.(stats),
                [ldss[u].state_model.Q for u in units],
                nothing,
                lds.state_model.Q,
            )
            _unpack_dyn_W!(lds, W)
        end
        _share_slot_dyn!(ldss, units)
    end
    return nothing
end

#=
A slot's version is fitted onto its first unit. The `depends_on` cells of one
model alias a slot's arrays, so that write is the whole update, but an `SLDS`'s
regimes hold arrays of their own. So the value is copied onto the slot's other
units here, before the noise update, which forms each unit's residual scatter
from that unit's own regression matrix; otherwise a tie's `Q` / `R` would be
fitted from the other regimes' previous `[A b B]` / `[C d D]`, and the fit would
depend on the order of the regimes. `_broadcast_tied_params!` makes the same copy
at the end of the M-step, gated on the same `fit_bool`.
=#
function _share_slot_dyn!(ldss::AbstractVector, units::AbstractVector{Int})
    src = ldss[units[1]]
    W = nothing
    for u in @view units[2:end]
        dst = ldss[u]
        (dst.state_model.A === src.state_model.A || !dst.fit_bool[_G_AB]) && continue
        if W === nothing
            D = src.latent_dim
            W = _pack_dyn_W!(similar(src.state_model.A, D, D + 1 + src.ux_dim), src)
        end
        _unpack_dyn_W!(dst, W)
    end
    return nothing
end

function _share_slot_obs!(ldss::AbstractVector, units::AbstractVector{Int})
    src = ldss[units[1]]
    V = nothing
    for u in @view units[2:end]
        dst = ldss[u]
        (dst.obs_model.C === src.obs_model.C || !dst.fit_bool[_G_CD]) && continue
        if V === nothing
            V = similar(src.obs_model.C, src.obs_dim, src.latent_dim + 1 + src.uy_dim)
            _pack_obs_V!(V, src)
        end
        _unpack_obs_V!(dst, V)
    end
    return nothing
end

"""
    _owned_prior_cols(tied_cols, width, K, nunits) -> Vector or nothing

Which columns of a stacked regression's matrix-normal prior each of the
`nunits` regime-major units prices, when the regression is tied across the `K`
discrete states on `tied_cols` only, and so is its residual covariance.

A partial tie fits the shared columns once, under one prior, and each regime's free
columns under its own (see [`_partial_tied_regression`](@ref)). The prior is then one
factor on the shared block plus one per regime on its free block, and the covariance
update and the ELBO must count it the same way: the first regime's units own every
column, the others only their free ones. With nothing tied, or everything, each unit's
regression is one whole matrix under one prior, and this returns `nothing`.
"""
function _owned_prior_cols(tied_cols::AbstractVector{Int}, width::Int, K::Int, nunits::Int)
    (isempty(tied_cols) || length(tied_cols) == width) && return nothing
    ncells = nunits ÷ K
    free = setdiff(1:width, tied_cols)
    return Union{Nothing,Vector{Int}}[u <= ncells ? nothing : free for u in 1:nunits]
end

"""
    _tied_prior_cols(tied_cols, width, tied_noise, K, nunits) -> Vector or nothing

The columns of a stacked regression's matrix-normal prior that each unit prices when the
regression is tied on `tied_cols` (`nothing`, for a unit or for every one: all of them).
Its residual covariance is tied too (`tied_noise`), or every regime has its own.

The covariance scales the prior. Regimes with covariances of their own therefore each have
the whole prior, on the shared columns too, and it is counted once per regime. Regimes with
one covariance have the prior on the shared columns once ([`_owned_prior_cols`](@ref)). So
no regime is special, and the fit does not depend on their order.
"""
function _tied_prior_cols(
    tied_cols::AbstractVector{Int}, width::Int, tied_noise::Bool, K::Int, nunits::Int
)
    owned = _owned_prior_cols(tied_cols, width, K, nunits)
    (tied_noise || owned === nothing) && return owned
    return fill!(owned, nothing)
end

@inline _unit_prior_cols(::Nothing, ::Int) = nothing
@inline _unit_prior_cols(cols::AbstractVector, u::Int) = cols[u]

function _grouped_update_Q!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots::AbstractVector{Int},
    slots_ab::AbstractVector{Int},
    sws::SmoothWorkspace{T};
    prior_cols=nothing,
) where {T<:Real}
    ldss[1].fit_bool[_G_Q] || return nothing
    S_res = sws.reg.Q_sum
    for units in _units_by_slot(slots)
        fill!(S_res, zero(T))
        N = zero(T)
        for u in units
            _accumulate_dyn_scatter!(S_res, ldss[u], sufs[u], sws)
            N += T(sufs[u].dyn_n)
        end
        for u in _distinct_by_slot(slots_ab, units)
            cols = _unit_prior_cols(prior_cols, u)
            _accumulate_ab_prior_scatter!(S_res, ldss[u], sws, cols)
            N += T(_ab_prior_width(ldss[u], cols))
        end
        _finalize_Q!(ldss[units[1]], S_res, N)
    end
    return nothing
end

#=
Which workspace a unit's emission regression runs on. Ungrouped and
equal-width fits pass `nothing` and share one; a stitching fit passes one
workspace per unit, since `[C d D]` and `R` are shaped by the unit's width.
=#
_unit_ws(::Nothing, sws::SmoothWorkspace, ::Int) = sws
_unit_ws(v::AbstractVector, ::SmoothWorkspace, u::Int) = v[u]

function _grouped_update_C_d!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots::AbstractVector{Int},
    slots_r::AbstractVector{Int},
    sws::SmoothWorkspace,
    bufs::GroupedSufBuffers;
    unit_sws::Union{Nothing,AbstractVector}=nothing,
)
    for units in _units_by_slot(slots)
        lds = ldss[units[1]]
        if _shared_noise(slots_r, units)
            # One `R` over these units ⇒ it divides out and pooled OLS is exact.
            update_C_d!(
                lds, _pool_obs!(bufs, sufs, units), _unit_ws(unit_sws, sws, units[1])
            )
        elseif lds.fit_bool[_G_CD]
            mask = _fixed_obs_cols(lds)
            free_cols = if mask === nothing
                nothing
            else
                setdiff(1:size(sufs[units[1]].obs_xx[].mat, 1), mask)
            end
            # The prior once per `R`, as the dynamics' once per `Q` (`_grouped_update_A_b!`).
            priced = _distinct_by_slot(slots_r, units)
            stats = map(units) do u
                prior = u in priced ? ldss[u].obs_model.CD_prior : nothing
                _add_mn_prior(
                    sufs[u].obs_xx[].mat, sufs[u].obs_xy, _masked_mn_prior(prior, mask)
                )
            end
            V = _tied_gls_regression(
                first.(stats),
                last.(stats),
                [ldss[u].obs_model.R for u in units],
                nothing,
                lds.obs_model.R;
                free_cols=free_cols,
            )
            _unpack_obs_V!(lds, V)
        end
        _share_slot_obs!(ldss, units)
    end
    return nothing
end

function _grouped_update_R!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots::AbstractVector{Int},
    slots_cd::AbstractVector{Int},
    sws::SmoothWorkspace{T};
    unit_sws::Union{Nothing,AbstractVector}=nothing,
    prior_cols=nothing,
) where {T<:Real}
    ldss[1].fit_bool[_G_R] || return nothing
    for units in _units_by_slot(slots)
        # `obs_work` is (p, p), so the scratch has to be this slot's width.
        ws = _unit_ws(unit_sws, sws, units[1])
        S_res = ws.elbo.obs_work
        fill!(S_res, zero(T))
        N = zero(T)
        for u in units
            _accumulate_obs_scatter!(S_res, ldss[u], sufs[u], _unit_ws(unit_sws, sws, u))
            N += T(sufs[u].obs_n)
        end
        for u in _distinct_by_slot(slots_cd, units)
            cols = _unit_prior_cols(prior_cols, u)
            _accumulate_cd_prior_scatter!(S_res, ldss[u], _unit_ws(unit_sws, sws, u), cols)
            N += T(_cd_prior_width(ldss[u], cols))
        end
        _finalize_R!(ldss[units[1]], S_res, N)
    end
    return nothing
end

#=============================================================================
Single emission vs composite

Everything below this point is written against a flat list of *units* (a cell for
an LDS, a (regime, cell) pair for an SLDS) and, per parameter group, the slot
each unit uses. A composite emission fans that out one member at a time: the
member's per-unit views, its per-unit sufficient-statistics block, its
sub-workspaces, and the slice of `cell_slot` holding its own groups. What each
member then runs is the ordinary single-emission grouped update.
=============================================================================#

"""
    _obs_slot_ordinals(obs_model) -> Vector{UnitRange{Int}}

Where each observation model's parameter groups sit in `cell_slot` (and in
`fit_bool`): after the four state groups, in member order.
"""
_obs_slot_ordinals(om::AbstractObservationModel) = [r .+ 4 for r in _obs_group_ranges(om)]

"""
    _state_sufs(sufs) -> Vector

The per-unit state-side sufficient statistics. Identity for a single emission;
for a composite it picks any member's block, since the state blocks agree.
"""
_state_sufs(sufs::AbstractVector) = [_state_suf(s) for s in sufs]

"""
    _obs_suf(suf)
    _obs_sufs(sufs)

The emission-side sufficient statistics. Identity for the plain layout; a state
model with its own statistics type (see `LQRSufficientStatistics`) wraps
that layout, and the emission updates want what is inside.
"""
_obs_suf(suf) = suf
_obs_sufs(sufs::AbstractVector) = [_obs_suf(s) for s in sufs]

"""
    _state_bufs(bufs) -> GroupedSufBuffers

The pooling scratch the state-side updates use. A composite's members all carry
correctly shaped state blocks, so any of them serves.
"""
_state_bufs(bufs::GroupedSufBuffers) = bufs
_state_bufs(bufs::NamedTuple) = first(values(bufs))

function _grouped_suf_buffers(lds::LinearDynamicalSystem{T}, tsteps) where {T<:Real}
    return GroupedSufBuffers(T, lds, tsteps)
end

function _grouped_suf_buffers(
    lds::LinearDynamicalSystem{T,S,O}, tsteps
) where {T<:Real,S<:AbstractStateModel{T},O<:CompositeObservationModel{T}}
    return map(v -> GroupedSufBuffers(T, v, tsteps), _obs_views(lds))
end

"""
    _member_unit_views(unit_ldss, key) -> Vector{LinearDynamicalSystem}

One member's view of every unit, so the single-emission grouped updates can run
over it unchanged.
"""
_member_unit_views(unit_ldss::AbstractVector, key::Symbol) =
    [_obs_view(u, key) for u in unit_ldss]

"""
    _member_unit_sws(unit_sws, unit_ldss, m) -> Vector{SmoothWorkspace}

Member `m`'s sub-workspace from each unit's workspace. `[C d D]` and `R` are
shaped by the member's channel count, so a grouped emission update needs the
member's own scratch, not the parent's.
"""
function _member_unit_sws(unit_sws::AbstractVector, unit_ldss::AbstractVector, m::Int)
    return [_obs_workspaces!(unit_sws[u], unit_ldss[u])[m] for u in eachindex(unit_ldss)]
end

"""
    _grouped_obs_prior_logdensity(lds, unit_ldss, cell_slot, T) -> T

`log p(θ)` for the emission parameters of a grouped model, summed over a
composite's members.
"""
function _grouped_obs_prior_logdensity(
    lds::LinearDynamicalSystem{T,S,O},
    unit_ldss::AbstractVector,
    cell_slot::AbstractVector{Vector{Int}},
    ::Type{T};
    cd_cols=nothing,
) where {T<:Real,S<:AbstractStateModel{T},O<:GaussianObservationModel{T}}
    ord = _obs_slot_ordinals(lds.obs_model)[1]
    return _grouped_gaussian_obs_prior_logdensity(
        unit_ldss,
        cell_slot[ord[1]],
        cell_slot[ord[2]],
        T;
        cd_cols=(cd_cols === nothing ? nothing : cd_cols(nothing)),
    )
end

function _grouped_obs_prior_logdensity(
    lds::LinearDynamicalSystem{T,S,O},
    unit_ldss::AbstractVector,
    cell_slot::AbstractVector{Vector{Int}},
    ::Type{T};
    cd_cols=nothing,
) where {T<:Real,S<:AbstractStateModel{T},O<:PoissonObservationModel{T}}
    ord = _obs_slot_ordinals(lds.obs_model)[1]
    return _grouped_poisson_obs_prior_logdensity(unit_ldss, cell_slot[ord[1]], T)
end

function _grouped_obs_prior_logdensity(
    lds::LinearDynamicalSystem{T,S,O},
    unit_ldss::AbstractVector,
    cell_slot::AbstractVector{Vector{Int}},
    ::Type{T};
    cd_cols=nothing,
) where {T<:Real,S<:AbstractStateModel{T},O<:CompositeObservationModel{T}}
    ords = _obs_slot_ordinals(lds.obs_model)
    total = zero(T)
    for (m, key) in enumerate(_obs_keys(lds.obs_model))
        total += _member_obs_prior_logdensity(
            _member_unit_views(unit_ldss, key),
            cell_slot,
            ords[m],
            T;
            cd_cols=(cd_cols === nothing ? nothing : cd_cols(key)),
        )
    end
    return total
end

function _member_obs_prior_logdensity(
    views::AbstractVector{<:LinearDynamicalSystem{T,S,O}},
    cell_slot::AbstractVector{Vector{Int}},
    ord::UnitRange{Int},
    ::Type{T};
    cd_cols=nothing,
) where {T<:Real,S<:AbstractStateModel{T},O<:GaussianObservationModel{T}}
    return _grouped_gaussian_obs_prior_logdensity(
        views, cell_slot[ord[1]], cell_slot[ord[2]], T; cd_cols=cd_cols
    )
end

function _member_obs_prior_logdensity(
    views::AbstractVector{<:LinearDynamicalSystem{T,S,O}},
    cell_slot::AbstractVector{Vector{Int}},
    ord::UnitRange{Int},
    ::Type{T};
    cd_cols=nothing,
) where {T<:Real,S<:AbstractStateModel{T},O<:PoissonObservationModel{T}}
    return _grouped_poisson_obs_prior_logdensity(views, cell_slot[ord[1]], T)
end

"""
    _grouped_obs_mstep!(lds, unit_ldss, sufs, cell_slot, unit_sws, bufs)

The conjugate emission M-step of a grouped model, per observation model.
`unit_sws` holds each unit's *parent* workspace; a composite member's updates run
on the sub-workspace taken out of it.

Defined for the emissions with a closed-form update — a Poisson emission's
grouped M-step needs the smoother output and goes through
`_grouped_update_observation_model!` instead.
"""
function _grouped_obs_mstep!(
    lds::LinearDynamicalSystem{T,S,O},
    unit_ldss::AbstractVector,
    sufs::AbstractVector,
    cell_slot::AbstractVector{Vector{Int}},
    unit_sws::AbstractVector,
    bufs,
) where {T<:Real,S<:AbstractStateModel{T},O<:GaussianObservationModel{T}}
    ord = _obs_slot_ordinals(lds.obs_model)[1]
    _grouped_gaussian_obs_mstep!(
        unit_ldss,
        sufs,
        cell_slot[ord[1]],
        cell_slot[ord[2]],
        unit_sws[1],
        _state_bufs(bufs);
        unit_sws=unit_sws,
    )
    return nothing
end

function _grouped_obs_mstep!(
    lds::LinearDynamicalSystem{T,S,O},
    unit_ldss::AbstractVector,
    sufs::AbstractVector,
    cell_slot::AbstractVector{Vector{Int}},
    unit_sws::AbstractVector,
    bufs::NamedTuple,
) where {T<:Real,S<:AbstractStateModel{T},O<:CompositeObservationModel{T,true}}
    ords = _obs_slot_ordinals(lds.obs_model)
    for (m, key) in enumerate(_obs_keys(lds.obs_model))
        views = _member_unit_views(unit_ldss, key)
        member_sws = _member_unit_sws(unit_sws, unit_ldss, m)
        _grouped_gaussian_obs_mstep!(
            views,
            [s[key] for s in sufs],
            cell_slot[ords[m][1]],
            cell_slot[ords[m][2]],
            member_sws[1],
            bufs[key];
            unit_sws=member_sws,
        )
    end
    return nothing
end

"""
    _grouped_state_mstep!(ldss, sufs, slots, sws, bufs)

The four state-side updates (`x0`, `P0`, `[A b B]`, `Q`) over a flat unit list.
`slots[g][unit]` is the version of parameter group `g` that a unit uses. Shared
by the Gaussian LDS, the Poisson LDS, and the SLDS.
"""
function _grouped_state_mstep!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots::AbstractVector{Vector{Int}},
    sws::SmoothWorkspace,
    bufs::GroupedSufBuffers,
)
    _grouped_update_x0!(ldss, sufs, slots[_G_X0], slots[_G_P0], bufs)
    _grouped_update_P0!(ldss, sufs, slots[_G_P0], slots[_G_X0], sws)
    _grouped_update_A_b!(ldss, sufs, slots[_G_AB], slots[_G_Q], sws, bufs)
    _grouped_update_Q!(
        ldss,
        sufs,
        slots[_G_Q],
        slots[_G_AB],
        sws;
        prior_cols=_grouped_dyn_prior_cols(ldss, slots[_G_AB], slots[_G_Q]),
    )
    return nothing
end

"""
    _grouped_gaussian_obs_mstep!(ldss, sufs, slots_cd, slots_r, sws, bufs)

The two Gaussian emission updates (`[C d D]`, `R`) over a flat unit list.

The two slot vectors are passed directly rather than looked up in the full
`cell_slot` by fixed ordinal, so a member of a composite emission can hand over
its own — its groups sit wherever its member falls in the `fit_bool` layout.
"""
function _grouped_gaussian_obs_mstep!(
    ldss::AbstractVector,
    sufs::AbstractVector,
    slots_cd::AbstractVector{Int},
    slots_r::AbstractVector{Int},
    sws::SmoothWorkspace,
    bufs::GroupedSufBuffers;
    unit_sws::Union{Nothing,AbstractVector}=nothing,
)
    _grouped_update_C_d!(ldss, sufs, slots_cd, slots_r, sws, bufs; unit_sws=unit_sws)
    _grouped_update_R!(ldss, sufs, slots_r, slots_cd, sws; unit_sws=unit_sws)
    return nothing
end

# ============================================================================
# Grouped prior log-density (the ELBO's `log p(θ)` term)
# ============================================================================

"""
    _slot_representatives(slots) -> Vector{Int}

One representative unit per occupied parameter version.
"""
_slot_representatives(slots::AbstractVector{Int}) = [u[1] for u in _units_by_slot(slots)]

"""
    _pair_slot_representatives(slots_a, slots_b) -> Vector{Int}

One representative unit per distinct `(slots_a, slots_b)` pair. The MN priors
couple a regression with its noise covariance (`x0` with `P0`, `[A b B]` with
`Q`, `[C d D]` with `R`), so each distinct pair is one instance of that prior —
which stays consistent with the M-step, where the same pairs decide how often
the `Wm Λ Wm'` term is folded into the IW scale.
"""
function _pair_slot_representatives(
    slots_a::AbstractVector{Int}, slots_b::AbstractVector{Int}
)
    seen = Tuple{Int,Int}[]
    reps = Int[]
    for u in eachindex(slots_a)
        key = (slots_a[u], slots_b[u])
        if !(key in seen)
            push!(seen, key)
            push!(reps, u)
        end
    end
    return reps
end

"""
    _grouped_state_prior_logdensity(ldss, slots)

`log p(θ)` for the state-side parameters of a grouped model: the IW terms once
per covariance version, the MN terms once per distinct regression/covariance
pair. `ab_cols[u]` are the columns of `[A b B]` that unit `u`'s prior prices
(`nothing`: all); another unit prices the rest, so the prior must split there
([`_split_mn_prior`](@ref)).
"""
function _grouped_state_prior_logdensity(
    ldss::AbstractVector, slots::AbstractVector{Vector{Int}}, ::Type{T}; ab_cols=nothing
) where {T<:Real}
    if ab_cols === nothing
        ab_cols = _grouped_dyn_prior_cols(ldss, slots[_G_AB], slots[_G_Q])
    end
    gauge = first(ldss).state_model.gauge
    total = gauge === nothing ? zero(T) : gauge.logprior_offset
    for u in _slot_representatives(slots[_G_P0])
        sm = ldss[u].state_model
        sm.P0_prior === nothing || (total += iw_logprior_term(sm.P0, sm.P0_prior))
    end
    for u in _slot_representatives(slots[_G_Q])
        sm = ldss[u].state_model
        sm.Q_prior === nothing || (total += _covariance_prior_term(sm.Q, sm.Q_prior))
    end
    for u in _pair_slot_representatives(slots[_G_X0], slots[_G_P0])
        sm = ldss[u].state_model
        sm.x0_prior === nothing && continue
        total += mn_logprior_term(_initial_coefficients(sm), sm.P0, sm.x0_prior)
    end
    for u in _pair_slot_representatives(slots[_G_AB], slots[_G_Q])
        lds = ldss[u]
        sm = lds.state_model
        sm.AB_prior === nothing && continue
        D = lds.latent_dim
        W_ab = _pack_dyn_W!(Matrix{T}(undef, D, D + 1 + lds.ux_dim), lds)
        cols = _unit_prior_cols(ab_cols, u)
        if cols === nothing
            total += mn_logprior_term(W_ab, sm.Q, sm.AB_prior)
        else
            prior = _owned_mn_prior(sm.AB_prior, cols, axes(W_ab, 2))
            total += mn_logprior_term(W_ab[:, cols], sm.Q, prior)
        end
    end
    return total
end

"""
    _grouped_gaussian_obs_prior_logdensity(ldss, slots_cd, slots_r)

`log p(θ)` for the Gaussian emission parameters of a grouped model.
"""
function _grouped_gaussian_obs_prior_logdensity(
    ldss::AbstractVector,
    slots_cd::AbstractVector{Int},
    slots_r::AbstractVector{Int},
    ::Type{T};
    cd_cols=nothing,
) where {T<:Real}
    total = zero(T)
    for u in _slot_representatives(slots_r)
        om = ldss[u].obs_model
        om.R_prior === nothing || (total += iw_logprior_term(om.R, om.R_prior))
    end
    for u in _pair_slot_representatives(slots_cd, slots_r)
        lds = ldss[u]
        om = lds.obs_model
        om.CD_prior === nothing && continue
        D = lds.latent_dim
        W_cd = _pack_obs_V!(Matrix{T}(undef, lds.obs_dim, D + 1 + lds.uy_dim), lds)
        mask = _fixed_obs_cols(lds)
        owned = _unit_prior_cols(cd_cols, u)
        if mask === nothing && owned === nothing
            total += mn_logprior_term(W_cd, om.R, om.CD_prior)
        else
            # the columns that are not held at zero, and the unit's own among them
            fitted = collect(axes(W_cd, 2))
            mask === nothing || setdiff!(fitted, mask)
            free = owned === nothing ? fitted : intersect(owned, fitted)
            prior = _owned_mn_prior(om.CD_prior, free, fitted)
            total += mn_logprior_term(W_cd[:, free], om.R, prior)
        end
    end
    return total
end

"""
    _grouped_poisson_obs_prior_logdensity(ldss, slots_cd)

`log p(θ)` for the Poisson emission parameters of a grouped model. Poisson has
no observation-noise covariance, so the MN prior on `[C d D]` contributes the
bare quadratic that the LBFGS emission objective penalizes, once per version.
"""
function _grouped_poisson_obs_prior_logdensity(
    ldss::AbstractVector, slots_cd::AbstractVector{Int}, ::Type{T}
) where {T<:Real}
    total = zero(T)
    for u in _slot_representatives(slots_cd)
        lds = ldss[u]
        om = lds.obs_model
        om.CD_prior === nothing && continue
        D = lds.latent_dim
        W_cd = _pack_obs_V!(Matrix{T}(undef, lds.obs_dim, D + 1 + lds.uy_dim), lds)
        Wm = W_cd .- om.CD_prior.M₀
        total -= T(0.5) * sum(Wm .* (Wm * om.CD_prior.Λ))
    end
    return total
end
