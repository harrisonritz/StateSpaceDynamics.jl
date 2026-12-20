#=
Whether the split-half calibration covers what a summary holds fixed.

`rounds_expansion.jl` showed that a summary of `A`'s mean coefficients depends
on the fitted `R` it holds: the split between `R` on the emission's columns
and `Q` is weakly identified, EM creeps along it for thousands of iterations,
and its spread between subjects grows as it does. Pooled as if `R̂` were
known, that spread inflates τ.

Here each subject is fitted for `n` iterations on all its trials and on each
half, and summarised. Pools: the full-data summaries as they are, and scaled by
the halves' κ (`calibrate_summaries`, `fit_group(...; info_scale=κ)`).

Run: julia -t 1 --project=<an environment with StateSpaceDynamics>
     rounds_calibration.jl [S] [trials] [seed] [iterations ...]
     (default: 24 20 1, iterations 40 480)
=#
let source = read(joinpath(@__DIR__, "rounds_small.jl"), String)
    body = first(split(source, "rng = MersenneTwister(SEED)"))
    include_string(@__MODULE__, last(split(body, "=#"; limit=2)))
end
const ITERATIONS = length(ARGS) >= 4 ? parse.(Int, ARGS[4:end]) : [40, 480]
const COMPONENTS = ["m" => ["m"], "beta" => NAMES[2:end]]

function fitted(Φ, y, n)
    lds = new_model(Φ, new_prior())
    fit!(lds, y; max_iter=n, tol=1e-10, progress=false)
    return lds, mean_summary(lds, y)
end

function line(label, gp, truth)
    z = (gp.gamma .- GAMMA) ./ sqrt.(diag(gp.gamma_cov))
    @printf(
        "    %-12s tau %s (truth %s)  error of the posterior means %.4f  rms z of γ %.2f\n",
        label,
        string(round.(gp.tau; digits=3)),
        string(TAU),
        rmse(gp.subject_mean, truth),
        sqrt(mean(abs2, z))
    )
end

rng = MersenneTwister(SEED)
subjects = [subject(rng) for _ in 1:S]
truth = reduce(hcat, [s.theta for s in subjects])
half = TRIALS ÷ 2
@printf("seed %d: %d subjects, %d trials × %d bins\n", SEED, S, TRIALS, TSTEPS)
for n in ITERATIONS
    full = [fitted(s.Φ, s.y, n)[2] for s in subjects]
    first_half = [fitted(s.Φ, s.y[1:half], n)[2] for s in subjects]
    second_half = [fitted(s.Φ, s.y[(half + 1):end], n)[2] for s in subjects]
    bad = count(!m.diagnostics.converged for m in vcat(full, first_half, second_half))
    cal = calibrate_summaries(first_half, second_half; groups=COMPONENTS)
    @printf(
        "  %d iterations: κ %s (%d of %d summaries not converged)\n",
        n,
        string(round.(cal.kappa; digits=2)),
        bad,
        3S
    )
    plain = fit_group(full; components=COMPONENTS, df=4, allow_unconverged=true)
    scaled = fit_group(
        full; components=COMPONENTS, df=4, info_scale=cal.kappa, allow_unconverged=true
    )
    line("as they are", plain, truth)
    line("calibrated", scaled, truth)
end
