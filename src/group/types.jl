# A group model over the summaries of separately fitted models
# (docs/dev/group-priors/PLAN.md, §4). Types.

"""
    GroupComponent{T}

One variance component of a group model: the coefficients `indices` share the
between-subject covariance `τ² kernel`. `name` labels it.
"""
struct GroupComponent{T<:Real}
    name::String
    indices::Vector{Int}
    kernel::Matrix{T}
end

"""
    GroupPosterior{T}

What [`fit_group`](@ref) returns. With `S` subjects, `d` coefficients, `p`
group coefficients and `G` variance components:

  - `names`: the `d` coefficients; `subjects`: the subjects' labels.
  - `gamma_names`, `gamma`, `gamma_cov`: the group coefficients `γ`, their
    mean and covariance (`reml=true`: `γ` integrated under a flat prior, given
    the fitted variances and scales; otherwise its estimate and the inverse of
    its information).
  - `components`, `tau`: the variance components and their fitted standard
    deviations; `tau_ml`: the maximum-likelihood ones beside a restricted fit
    (`tau` itself otherwise); `tau_interval`: a `G × 2` matrix of
    profile-likelihood bounds (`NaN` when not computed; a lower bound of 0
    when the objective does not fall by the threshold towards 0, and an upper
    bound of `Inf` likewise).
  - `df`, `lambda`: the Student-t degrees of freedom and each subject's
    expected scale `E[λ_s]` (below 1: an atypical subject; all 1 for
    `df = Inf`).
  - `design`: each subject's `d × p` design block.
  - `subject_mean`, `subject_cov`: each subject's posterior, `d × S` and
    `d × d × S`.
  - `refit_mean`, `refit_cov`: the prior a refit of subject `s` takes, an
    approximation to `p(θ_s | y₋ₛ)`: `N(X_s γ̂₋ₛ, Ω̂/E[λ_s] + X_s Cov(γ₋ₛ) X_s')`
    with `γ` fitted without `s`. `NaN` where the other subjects do not
    identify `γ`.
  - `loo_z`: `d × S` leave-one-out z-scores of each subject's own estimate
    `I_s⁻¹ r_s` against the predictive from the others, with scale
    `Ω̂ + X_s Cov(γ₋ₛ) X_s' + I_s⁻¹` (the scale of a `t_df` for finite `df`:
    `λ_s` is at its prior, so an outlier does not widen its own predictive).
    `NaN` for a subject whose information is singular.
  - `group_share`: `G × S`, the share of each subject's estimate that comes
    from the group, per component: the mean diagonal of `I − S_s I_s` on the
    component, with `S_s = Cov(θ_s | γ)`.
  - `objective`: the fitted value of the objective: the log of the restricted
    (or the maximised) marginal likelihood of the summaries, with the prior of
    the standard deviations, a lower bound for finite `df`. Comparable
    between group designs on the same summaries.
  - `trace`: the objective per iteration; `converged`, `iterations`.
  - `projected`: per subject, how many negative eigenvalues of its
    information were set to zero.
  - `settings`: `reml`, `sd_prior`, `info_scale` (per coefficient), `level`.
"""
struct GroupPosterior{T<:Real}
    names::Vector{String}
    subjects::Vector{String}
    gamma_names::Vector{String}
    gamma::Vector{T}
    gamma_cov::Matrix{T}
    components::Vector{GroupComponent{T}}
    tau::Vector{T}
    tau_ml::Vector{T}
    tau_interval::Matrix{T}
    df::T
    lambda::Vector{T}
    design::Vector{Matrix{T}}
    subject_mean::Matrix{T}
    subject_cov::Array{T,3}
    refit_mean::Matrix{T}
    refit_cov::Array{T,3}
    loo_z::Matrix{T}
    group_share::Matrix{T}
    objective::T
    trace::Vector{T}
    converged::Bool
    iterations::Int
    projected::Vector{Int}
    settings::NamedTuple
end

function Base.show(io::IO, gp::GroupPosterior)
    return print(
        io,
        "GroupPosterior(",
        length(gp.subjects),
        " subjects, ",
        length(gp.names),
        " coefficients, ",
        length(gp.gamma),
        " group coefficients, tau ",
        round.(gp.tau; sigdigits=3),
        gp.converged ? "" : ", not converged",
        ")",
    )
end
