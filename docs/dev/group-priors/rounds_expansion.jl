#=
What moves the second pool of `rounds_small.jl`: a summary depends on the
point it is expanded around through its centre θ̃ and through the prior's
covariances `U`, `V` (the kernel weights, which a refit changes). After the
refits of round 1, each subject is summarised four ways and each set pooled:

  refit      the refit's centre and the refit's U, V   (round 1 as built)
  centre     the refit's centre, round 0's U, V
  weights    round 0's centre, the refit's U, V
  held       round 0's centre and U, V, on the refit's model: only what the
             summary holds fixed (R, P0) differs from the first pool
  moved      the refit's centre and U, V, on round 0's model
  longer     no group prior: round 0's fits run on for as many iterations
  converged  the same run on to convergence (400 more iterations at most)
  truth      round 0's model, centre and U, V with R and P0 at their true values
  round 0    round 0's centre and U, V                 (the first pool)

Reported per set: the largest move of γ from the first pool in its standard
errors, the ratio of each τ to the first pool's, and the error of the group's
posterior means against the truth.

Run: julia -t 1 --project=<an environment with StateSpaceDynamics>
     rounds_expansion.jl [S] [trials] [seed]       (default: 24 20 1)
=#
let source = read(joinpath(@__DIR__, "rounds_small.jl"), String)
    body = first(split(source, "rng = MersenneTwister(SEED)"))
    include_string(@__MODULE__, last(split(body, "=#"; limit=2)))
end

function summarise(lds, y, centre, UV)
    kp = lds.state_model.A_prior
    F, names = mean_design(kp)
    return mean_summary(information_cache(lds, y), F, UV...; centre, names)
end

rng = MersenneTwister(SEED)
subjects = [subject(rng) for _ in 1:S]
truth = reduce(hcat, [s.theta for s in subjects])
fits = map(subjects) do s
    lds = new_model(s.Φ, new_prior())
    fit!(lds, s.y; max_iter=40, progress=false)
    lds
end
centre0 = [theta_of(lds.state_model.A_prior) for lds in fits]
UV0 = [SSD._mn_covariances(lds.state_model.A_prior) for lds in fits]
sum0 = [summarise(fits[i], subjects[i].y, centre0[i], UV0[i]) for i in 1:S]
gp0 = pool(sum0)
refits = map(enumerate(subjects)) do (i, s)
    prior = new_prior()
    seed!(prior, prior_state(fits[i].state_model.A_prior))
    set_given_prior!(
        prior,
        gp0.refit_mean[:, i],
        inv(Symmetric(gp0.refit_cov[:, :, i]));
        names=gp0.names,
    )
    lds = deepcopy(fits[i])
    lds.state_model.A_prior = prior
    fit!(lds, s.y; max_iter=40, progress=false)
    lds
end
centre1 = [theta_of(lds.state_model.A_prior) for lds in refits]
UV1 = [SSD._mn_covariances(lds.state_model.A_prior) for lds in refits]
scale = [sqrt(tr(UV1[i][1]) * tr(UV1[i][2]) / (tr(UV0[i][1]) * tr(UV0[i][2]))) for i in 1:S]
@printf(
    "seed %d: %d subjects; the refit changes sqrt(tr U tr V) by a factor %.2f–%.2f (median %.2f)\n",
    SEED,
    S,
    minimum(scale),
    maximum(scale),
    median(scale)
)
@printf(
    "  the refit moves each centre by RMSE %.4f\n",
    rmse(reduce(hcat, centre1), reduce(hcat, centre0))
)
# The independent fits run on without a group prior, for as long as the refits.
longer = map(enumerate(subjects)) do (i, s)
    lds = deepcopy(fits[i])
    fit!(lds, s.y; max_iter=40, progress=false)
    lds
end
centre2 = [theta_of(lds.state_model.A_prior) for lds in longer]
UV2 = [SSD._mn_covariances(lds.state_model.A_prior) for lds in longer]
function held(models)
    return mean(
        norm(models[i].obs_model.R - fits[i].obs_model.R) / norm(fits[i].obs_model.R) for
        i in 1:S
    )
end
@printf(
    "  relative change of R from round 0: the refits %.4f, the longer fits %.4f\n",
    held(refits),
    held(longer)
)
# Run to convergence, and with what the summary holds at the truth.
converged = map(enumerate(subjects)) do (i, s)
    lds = deepcopy(longer[i])
    fit!(lds, s.y; max_iter=400, tol=1e-9, progress=false)
    lds
end
centre3 = [theta_of(lds.state_model.A_prior) for lds in converged]
UV3 = [SSD._mn_covariances(lds.state_model.A_prior) for lds in converged]
exact = map(fits) do lds
    out = deepcopy(lds)
    out.obs_model.R .= Matrix(0.5I, P, P)
    out.state_model.P0 .= Matrix(1.0I, K, K)
    out
end
@printf("  relative change of R from round 0: the converged fits %.4f\n", held(converged))
sets = [
    ("refit", refits, centre1, UV1),
    ("centre", refits, centre1, UV0),
    ("weights", refits, centre0, UV1),
    ("held", refits, centre0, UV0),
    ("moved", fits, centre1, UV1),
    ("longer", longer, centre2, UV2),
    ("converged", converged, centre3, UV3),
    ("truth", exact, centre0, UV0),
]
se0 = sqrt.(diag(gp0.gamma_cov))
@printf("  %-8s γ moved by (se)  tau ratios        error of the posterior means\n", "set")
z0 = (gp0.gamma .- GAMMA) ./ se0
@printf(
    "  %-9s %14s  %-16s  %.4f   z of γ against the truth: m %5.2f, rms %.2f\n",
    "round 0",
    "-",
    "-",
    rmse(gp0.subject_mean, truth),
    z0[1],
    sqrt(mean(abs2, z0))
)
for (label, models, centres, UVs) in sets
    sums = [summarise(models[i], subjects[i].y, centres[i], UVs[i]) for i in 1:S]
    bad = count(!m.diagnostics.converged for m in sums)
    gp = fit_group(
        sums;
        components=["m" => ["m"], "beta" => NAMES[2:end]],
        df=4,
        allow_unconverged=true,
    )
    z = (gp.gamma .- GAMMA) ./ sqrt.(diag(gp.gamma_cov))
    @printf(
        "  %-9s %14.2f  %-16s  %.4f   z of γ against the truth: m %5.2f, rms %.2f%s\n",
        label,
        maximum(abs.(gp.gamma .- gp0.gamma) ./ se0),
        string(round.(gp.tau ./ gp0.tau; digits=3)),
        rmse(gp.subject_mean, truth),
        z[1],
        sqrt(mean(abs2, z)),
        bad > 0 ? "  ($bad summaries not converged)" : "",
    )
end
