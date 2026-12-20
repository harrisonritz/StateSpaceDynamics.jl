#=
Whether profiling the noise covariance `R` in the summaries removes the pool's
dependence on how long the subjects' fits ran (`rounds_expansion.jl`,
`rounds_calibration.jl`: a summary that holds `R̂` inherits where EM stopped
along the weakly identified split between `R` and `Q`).

Each subject is fitted for `n` iterations and summarised three ways:

  held       `R` held at the fit's value (as before);
  profiled   `R` profiled, under a prior of 1 % of the observations (the
             default is now 10 %),
             centred at the fit's `R̂`);
  known      `R` profiled, the prior centred at the true `R` (what a measured
             noise covariance would give), at 1 % and at 10 %.

Run: julia -t 1 --project=<an environment with StateSpaceDynamics>
     rounds_noise.jl [S] [trials] [seed] [iterations ...]
     (default: 24 20 1, iterations 40 480)
=#
let source = read(joinpath(@__DIR__, "rounds_small.jl"), String)
    body = first(split(source, "rng = MersenneTwister(SEED)"))
    include_string(@__MODULE__, last(split(body, "=#"; limit=2)))
end
const ITERATIONS = length(ARGS) >= 4 ? parse.(Int, ARGS[4:end]) : [40, 480]
const COMPONENTS = ["m" => ["m"], "beta" => NAMES[2:end]]
const TRUE_R = Matrix(0.5I, P, P)

function line(label, sums, truth)
    bad = count(!m.diagnostics.converged for m in sums)
    gp = fit_group(sums; components=COMPONENTS, df=4, allow_unconverged=true)
    z = (gp.gamma .- GAMMA) ./ sqrt.(diag(gp.gamma_cov))
    hvps = mean(m.diagnostics.hvps for m in sums)
    @printf(
        "    %-14s tau %-15s error of the posterior means %.4f  rms z of γ %.2f  mean information trace %6.0f  products %4.0f%s\n",
        label,
        string(round.(gp.tau; digits=3)),
        rmse(gp.subject_mean, truth),
        sqrt(mean(abs2, z)),
        mean(tr(m.information) for m in sums),
        hvps,
        bad > 0 ? "  ($bad not converged)" : ""
    )
    return gp
end

rng = MersenneTwister(SEED)
subjects = [subject(rng) for _ in 1:S]
truth = reduce(hcat, [s.theta for s in subjects])
@printf(
    "seed %d: %d subjects, %d trials × %d bins; truth tau %s\n",
    SEED,
    S,
    TRIALS,
    TSTEPS,
    string(TAU)
)
pools = Dict{Tuple{String,Int},Any}()
for n in ITERATIONS
    fits = map(subjects) do s
        lds = new_model(s.Φ, new_prior())
        fit!(lds, s.y; max_iter=n, tol=1e-10, progress=false)
        lds
    end
    println("  $n iterations")
    variants = [
        ("held", (; nuisance=(:b, :B, :Q, :x0))),
        ("profiled", (; noise_strength=0.01)),
        ("known 1 %", (; noise_centre=TRUE_R, noise_strength=0.01)),
        ("known 10 %", (; noise_centre=TRUE_R, noise_strength=0.1)),
    ]
    for (label, options) in variants
        sums = [mean_summary(lds, s.y; options...) for (lds, s) in zip(fits, subjects)]
        pools[(label, n)] = line(label, sums, truth)
    end
end
if length(ITERATIONS) >= 2
    a, b = ITERATIONS[1], ITERATIONS[end]
    println("  between $a and $b iterations:")
    for label in ("held", "profiled", "known 1 %", "known 10 %")
        g0, g1 = pools[(label, a)], pools[(label, b)]
        @printf(
            "    %-14s γ moves by %.2f se, tau by a factor %s, the posterior means by RMSE %.4f\n",
            label,
            maximum(abs.(g1.gamma .- g0.gamma) ./ sqrt.(diag(g0.gamma_cov))),
            string(round.(g1.tau ./ g0.tau; digits=2)),
            rmse(g1.subject_mean, g0.subject_mean)
        )
    end
end
