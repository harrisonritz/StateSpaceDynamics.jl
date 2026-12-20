#=
The rounds at small size, end to end, on a ground-truth LDS (a first, cheap
part of V6 in PLAN.md; no HMC reference).

`S` subjects share a group distribution of the mean coefficients of `A`:
θ_s = [m; β] ~ N(γ, diag(τ²)), A_s = m_s I + Σ_p β_{s,p} (block p) + E_s. Each
subject has its own emission basis and data. Then:

  round 0  fit each subject alone (its own N(0, sd²) prior on β),
           `mean_summary`, `fit_group`;
  round 1  refit each subject under its refit prior (`set_given_prior!`, from
           the fitted state with `seed!`), summarise again at the new centre,
           `fit_group` again.

Reported: γ and τ against the truth, the error of each subject's θ (its own
estimate I⁻¹r, the independent fit's posterior mean, the group's posterior
mean, the refit's posterior mean), the z-scores of γ, and how far round 1's
pool moves from round 0's.

Run: julia -t 1 --project=<an environment with StateSpaceDynamics>
     rounds_small.jl [S] [trials] [seed]       (default: 24 20 1)
=#
using StateSpaceDynamics, LinearAlgebra, Random, Printf, Statistics
const SSD = StateSpaceDynamics

BLAS.set_num_threads(1)

const S = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 24
const TRIALS = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20
const SEED = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
const K, P, TSTEPS = 4, 8, 50
const NAMES = ["m", "within1", "within2", "to2from1", "to1from2"]
const GAMMA = [0.55, 0.10, -0.10, 0.15, 0.0]
const TAU = [0.05, 0.08]                       # m; the four β

function kernels(d)
    near = [exp(-(i - j)^2 / 2) for i in 1:d, j in 1:d]
    return KernelPrior([
        Kernel(Matrix(1.0I, d, d); name="noise"), Kernel(near; name="smooth")
    ])
end

# Two networks of two units: within each, and between them in each direction.
function blocks(k)
    half = k ÷ 2
    nets = (1:half, (half + 1):k)
    out = Matrix{Float64}[]
    for (to, from) in ((1, 1), (2, 2), (2, 1), (1, 2))
        M = zeros(k, k)
        for i in nets[to], j in nets[from]
            i == j || (M[i, j] = 1.0)
        end
        push!(out, M)
    end
    return out
end

function network_basis(k)
    e(i) = Float64.(1:k .== i)
    left, right, coef = Vector{Float64}[], Vector{Float64}[], Int[]
    for (q, M) in enumerate(blocks(k)), idx in findall(!iszero, M)
        push!(left, e(idx[1]))
        push!(right, e(idx[2]))
        push!(coef, q)
    end
    return MNMeanBasis(
        reduce(hcat, left),
        reduce(hcat, right);
        coef,
        names=NAMES[2:end],
        sd=0.3,
        pooled=false,
    )
end

function new_prior()
    return KernelMNPrior(kernels(K), kernels(K); mean_basis=network_basis(K))
end

function new_model(Φ, prior)
    sm = GaussianStateModel(;
        A=Matrix(0.5I, K, K),
        Q=Matrix(0.5I, K, K),
        b=zeros(K),
        x0=zeros(K),
        P0=Matrix(1.0I, K, K),
        A_prior=prior,
    )
    om = GaussianObservationModel(;
        C=copy(Φ), R=Matrix(1.0I, P, P), d=zeros(P), C_fixed=true
    )
    return LinearDynamicalSystem(sm, om)
end

function subject(rng)
    theta = GAMMA .+ vcat(TAU[1], fill(TAU[2], 4)) .* randn(rng, 5)
    A = theta[1] * I + sum(theta[1 + q] .* M for (q, M) in enumerate(blocks(K)))
    A += 0.03 .* randn(rng, K, K)
    Φ = Matrix(qr(randn(rng, P, K)).Q)[:, 1:K]
    truth = LinearDynamicalSystem(
        GaussianStateModel(;
            A, Q=Matrix(0.3I, K, K), b=zeros(K), x0=zeros(K), P0=Matrix(1.0I, K, K)
        ),
        GaussianObservationModel(; C=copy(Φ), R=Matrix(0.5I, P, P), d=zeros(P)),
    )
    y = rand(rng, truth, fill(TSTEPS, TRIALS))[2]
    return (; theta, Φ, y, radius=maximum(abs, eigvals(A)))
end

theta_of(prior) = vcat(prior.m, prior.mean_basis.mean)
rmse(a, b) = sqrt(mean(abs2, a .- b))

function pool(summaries)
    return fit_group(summaries; components=["m" => ["m"], "beta" => NAMES[2:end]], df=4)
end

function report(label, gp)
    @printf("%s: %d iterations, converged %s\n", label, gp.iterations, gp.converged)
    z = (gp.gamma .- GAMMA) ./ sqrt.(diag(gp.gamma_cov))
    for (j, name) in enumerate(NAMES)
        @printf(
            "  %-9s truth %6.3f  estimate %6.3f  se %.3f  z %5.2f\n",
            name,
            GAMMA[j],
            gp.gamma[j],
            sqrt(gp.gamma_cov[j, j]),
            z[j]
        )
    end
    for (g, c) in enumerate(gp.components)
        @printf(
            "  tau %-5s truth %.3f  estimate %.3f  (ML %.3f)  95 %% [%.3f, %.3f]\n",
            c.name,
            TAU[g],
            gp.tau[g],
            gp.tau_ml[g],
            gp.tau_interval[g, 1],
            gp.tau_interval[g, 2]
        )
    end
    @printf(
        "  share from the group, mean over subjects: m %.2f, beta %.2f; E[λ] %.2f–%.2f\n",
        mean(gp.group_share[1, :]),
        mean(gp.group_share[2, :]),
        extrema(gp.lambda)...
    )
end

rng = MersenneTwister(SEED)
subjects = [subject(rng) for _ in 1:S]
truth = reduce(hcat, [s.theta for s in subjects])
@printf(
    "%d subjects, %d trials × %d bins, k = %d; spectral radius %.2f–%.2f\n",
    S,
    TRIALS,
    TSTEPS,
    K,
    extrema(s.radius for s in subjects)...
)

# Round 0: each subject alone.
fits = map(subjects) do s
    lds = new_model(s.Φ, new_prior())
    fit!(lds, s.y; max_iter=40, progress=false)
    lds
end
sum0 = [mean_summary(lds, s.y) for (lds, s) in zip(fits, subjects)]
ok = [m.diagnostics.converged for m in sum0]
println("round 0 summaries converged: ", count(ok), " of ", S)
# As dynameg will: a subject whose summary did not converge is left out.
keep = findall(ok)
subjects, fits, sum0 = subjects[keep], fits[keep], sum0[keep]
truth = truth[:, keep]
gp0 = pool(sum0)
report("round 0", gp0)
own = reduce(hcat, [Symmetric(m.information) \ m.natural for m in sum0])
alone = reduce(hcat, [theta_of(lds.state_model.A_prior) for lds in fits])

# Round 1: refit under the refit prior, from the fitted state.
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
again = reduce(hcat, [theta_of(lds.state_model.A_prior) for lds in refits])
sum1 = [mean_summary(lds, s.y) for (lds, s) in zip(refits, subjects)]
println(
    "round 1 summaries converged: ",
    count(m.diagnostics.converged for m in sum1),
    " of ",
    length(sum1),
    " (all pooled)",
)
gp1 = fit_group(
    sum1; components=["m" => ["m"], "beta" => NAMES[2:end]], df=4, allow_unconverged=true
)
report("round 1", gp1)

println(
    "error of each subject's θ against the truth (RMSE over subjects and coefficients):"
)
@printf("  its own estimate I⁻¹r (round 0)        %.4f\n", rmse(own, truth))
@printf("  the independent fit's posterior mean   %.4f\n", rmse(alone, truth))
@printf("  the group's posterior mean (round 0)   %.4f\n", rmse(gp0.subject_mean, truth))
@printf("  the refit's posterior mean             %.4f\n", rmse(again, truth))
@printf("  the group's posterior mean (round 1)   %.4f\n", rmse(gp1.subject_mean, truth))
println("round 1 against round 0:")
@printf(
    "  γ moves by at most %.4f (%.2f of its standard error)\n",
    maximum(abs, gp1.gamma .- gp0.gamma),
    maximum(abs.(gp1.gamma .- gp0.gamma) ./ sqrt.(diag(gp0.gamma_cov)))
)
@printf("  tau %s -> %s\n", round.(gp0.tau; digits=4), round.(gp1.tau; digits=4))
@printf(
    "  the refit's mean against the group's posterior mean (round 0): RMSE %.4f\n",
    rmse(again, gp0.subject_mean)
)
