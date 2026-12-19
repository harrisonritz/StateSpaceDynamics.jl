# (a)-(d): Kalman NLL, canonical NLL, Fisher-identity score for A, tangent HVP for A.
# Run: julia --project=. check_abcd.jl
include(joinpath(@__DIR__, "lds.jl"))
using Printf

function run_case(; n, m, p=2, ntr, T, seed, rscale=1.0)
    rng = MersenneTwister(seed)
    A = random_stable(rng, n; rho=0.9)
    B = randn(rng, n, p)
    C = randn(rng, m, n)
    Lq = randn(rng, n, n); Q = 0.3 * (Lq * Lq' / n + I)
    Lr = randn(rng, m, m); R = rscale * (Lr * Lr' / m + I)
    m1 = randn(rng, n); Lp = randn(rng, n, n); P1 = Lp * Lp' / n + I
    Us = make_inputs(rng, ntr, T)
    Ys, Xs = simulate(rng, A, B, C, Q, R, m1, P1, Us)

    # evaluate away from the truth, so the score is not ~0
    Ae = A + 0.05 * randn(rng, n, n)

    # (a) vs (b)
    nll_kf = kalman_nll(Ae, B, C, Q, R, m1, P1, Ys, Us)
    S = smooth(Ae, B, C, Q, R, m1, P1, Ys, Us)
    # (c)
    fA(a) = kalman_nll(reshape(a, n, n), B, C, Q, R, m1, P1, Ys, Us)
    g_ad = ForwardDiff.gradient(fA, vec(Ae))
    g_fi = vec(score_A(Ae, B, Q, S, Us))
    # (d)
    t0 = time()
    H_ad = ForwardDiff.hessian(fA, vec(Ae))
    t_ad = time() - t0
    t0 = time()
    H_tg = hessian_A_tangent(Ae, B, Q, S, Us)
    t_tg = time() - t0
    # symmetry of the operator on random pairs
    v = randn(rng, n, n); w = randn(rng, n, n)
    Hv = hvp_A(v, Ae, B, Q, S, Us); Hw = hvp_A(w, Ae, B, Q, S, Us)
    asym_pair = abs(dot(w, Hv) - dot(v, Hw)) / abs(dot(w, Hv))
    asym_mat = norm(H_tg - H_tg') / norm(H_tg)
    @printf("n=%d m=%d p=%d trials=%d T=%d SNR=%.2f\n", n, m, p, ntr, T, snr(C, Xs, R))
    @printf("  (a)/(b) NLL Kalman = %.10f  canonical = %.10f  |diff| = %.2e  rel = %.2e\n",
            nll_kf, S.nll, abs(nll_kf - S.nll), abs(nll_kf - S.nll) / abs(nll_kf))
    @printf("  (c) score A: rel err vs ForwardDiff = %.2e  (|g| = %.3e)\n", relerr(g_fi, g_ad), norm(g_ad))
    @printf("  (d) HVP A:   rel err (Frobenius) vs ForwardDiff Hessian = %.2e, max abs = %.2e\n",
            relerr(H_tg, H_ad), maximum(abs, H_tg - H_ad))
    @printf("      asym ||H-H'||/||H|| = %.2e;  |<w,Hv>-<v,Hw>|/|<w,Hv>| = %.2e\n", asym_mat, asym_pair)
    @printf("      eig range of H_AA: [%.3e, %.3e]; time FD-Hessian %.2fs, %d tangent HVPs %.3fs\n",
            eigmin(Symmetric(H_ad)), eigmax(Symmetric(H_ad)), t_ad, n^2, t_tg)
end

run_case(n=3, m=6, ntr=8, T=40, seed=1)     # includes compile time
run_case(n=4, m=8, ntr=12, T=60, seed=2)
run_case(n=4, m=8, ntr=12, T=60, seed=3, rscale=20.0)
