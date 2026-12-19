# (e): complete-data ("frozen E-step") information for A vs observed information
# for A (conditional on the other parameters), at the true parameters.
# Run: julia --project=. missing_info.jl
include(joinpath(@__DIR__, "lds.jl"))
using Printf

med(v) = (s = sort(v); k = length(s); isodd(k) ? s[(k+1)÷2] : (s[k÷2] + s[k÷2+1]) / 2)

function case(seed, rscale; n=4, m=8, p=2, ntr=100, T=60, check=false)
    rng = MersenneTwister(seed)
    A = random_stable(rng, n; rho=0.9)
    B = randn(rng, n, p)
    C = randn(rng, m, n)
    Lq = randn(rng, n, n); Q = 0.3 * (Lq * Lq' / n + I)
    Lr = randn(rng, m, m); R = rscale * (Lr * Lr' / m + I)
    m1 = randn(rng, n); Lp = randn(rng, n, n); P1 = Lp * Lp' / n + I
    Us = make_inputs(rng, ntr, T)
    Ys, Xs = simulate(rng, A, B, C, Q, R, m1, P1, Us)
    S = smooth(A, B, C, Q, R, m1, P1, Ys, Us)
    Hobs = hessian_A_tangent(A, B, Q, S, Us)
    if check
        fA(a) = kalman_nll(reshape(a, n, n), B, C, Q, R, m1, P1, Ys, Us)
        Had = ForwardDiff.hessian(fA, vec(A))
        @printf("   [check vs ForwardDiff: rel err %.1e]\n", relerr(Hobs, Had))
    end
    Ic = complete_info_A(Q, S)
    # μ = observed / complete along each generalised eigendirection (Ic is PD)
    μ = sort(eigvals(Symmetric(sym(Hobs)), Symmetric(Ic)))
    λ = sort(1 ./ μ[μ .> 0])               # overstatement factors
    npos = count(>(0), μ)
    # posterior-variance view: diag of inverses (only when H is PD)
    vr = npos == length(μ) ? diag(inv(sym(Hobs))) ./ diag(inv(Ic)) : fill(NaN, length(μ))
    (snr=snr(C, Xs, R), λ=λ, μ=μ, npos=npos, vr=vr, minH=eigmin(Symmetric(sym(Hobs))))
end

println("(e) generalised eigenvalues λ of (I_complete, H_observed) for vec(A), n=4, m=8, 100 trials x T=60, at the truth")
println("    λ = how many times the frozen-E-step curvature overstates precision along a direction")
@printf("%8s %8s | %8s %8s %8s | %9s %9s | %s\n", "R scale", "SNR", "λ min", "λ med", "λ max",
        "var ratio", "var ratio", "seeds")
@printf("%8s %8s | %8s %8s %8s | %9s %9s |\n", "", "(/chan)", "", "", "", "med", "max")
case(11, 1.0; check=true)
for rscale in (0.1, 1.0, 10.0, 30.0, 100.0)
    rs = [case(s, rscale) for s in 11:15]
    @printf("%8.1f %8.3f | %8.2f %8.2f %8.2f | %9.2f %9.2f | median over 5 seeds (λmin %.2f-%.2f, λmax %.2f-%.2f)\n",
            rscale, med([r.snr for r in rs]),
            med([r.λ[1] for r in rs]), med([med(r.λ) for r in rs]), med([r.λ[end] for r in rs]),
            med([med(r.vr) for r in rs]), med([maximum(r.vr) for r in rs]),
            minimum(r.λ[1] for r in rs), maximum(r.λ[1] for r in rs),
            minimum(r.λ[end] for r in rs), maximum(r.λ[end] for r in rs))
    any(r.npos < length(r.μ) for r in rs) && println("         H_obs indefinite at the truth in seeds: ",
        [(s, count(<=(0), r.μ)) for (s, r) in zip(11:15, rs) if r.npos < length(r.μ)], " (seed, #non-positive)")
end

println("\n same, m = 4 channels for n = 4 latents (no redundancy across channels)")
for rscale in (0.1, 1.0, 10.0)
    rs = [case(s, rscale; m=4) for s in 11:15]
    @printf("%8.1f %8.3f | %8.2f %8.2f %8.2f | %9.2f %9.2f |\n",
            rscale, med([r.snr for r in rs]),
            med([r.λ[1] for r in rs]), med([med(r.λ) for r in rs]), med([r.λ[end] for r in rs]),
            med([med(r.vr) for r in rs]), med([maximum(r.vr) for r in rs]))
end
