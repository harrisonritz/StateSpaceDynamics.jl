#=============================================================================
Group priors across fits (docs/dev/group-priors/PLAN.md): the exact marginal
likelihood of a fitted Gaussian-state LDS, its score, and the tools a caller
needs to summarise one fit for a group model.

    One E-step:   _estep_once (shared with stats/weight_information.jl)
=============================================================================#

"""
    _estep_once(lds, data) -> (suf, tfs, sws_pool)

One E-step of `lds` on `data` with the workspaces the fits set up: the
smoother's posterior of every trial (`tfs`), the aggregated sufficient
statistics (`suf`) and the workspaces that hold them (`sws_pool`; the shared
covariance of equal-length trials lives in `sws_pool[1]`, so keep the pool
alive as long as `tfs` is read). The model is not changed. With equal trial
lengths and no initial-state inputs the batched mean pass runs on one
workspace, as in the kernel-emission fit, since each workspace holds several
`k² T` blocks.
"""
function _estep_once(
    lds::LinearDynamicalSystem{T,S,O}, data::Data{T}
) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:QuadraticEmission{T}}
    tsteps = data.tsteps
    ntrials = length(tsteps)
    cov_alias = ntrials > 1 && all(t -> t == tsteps[1], tsteps)
    tfs = initialize_FilterSmooth(lds, tsteps; cov_alias=cov_alias)::TrialFilterSmooth{T}
    batched =
        _batched_ntrials(lds, ntrials) > 1 && cov_alias && isempty(lds.state_model.B0)
    pool_size = batched ? 1 : Threads.maxthreadid()
    T_max = maximum(tsteps)
    sws_pool = [
        SmoothWorkspace(
            T,
            lds.latent_dim,
            _ws_obs_dim(lds),
            T_max;
            ux_dim=lds.ux_dim,
            uy_dim=_ws_uy_dim(lds),
            ntrials=i == 1 ? _batched_ntrials(lds, ntrials) : 1,
        ) for i in 1:pool_size
    ]
    suf = _initialize_td_sufficient_statistics(T, lds, tsteps)::SufficientStatistics{T}
    _td_init_const_blocks!(sws_pool[1], lds, data)
    estep!(lds, suf, tfs, data, sws_pool)
    return suf, tfs, sws_pool
end
