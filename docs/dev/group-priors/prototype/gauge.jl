# (f) gauge: profile information for A when C, Q, B, m1, P1 are free (all at the MLE),
#     then conditional on C; then C = Φ H with a Gaussian prior on H and Q = I (MAP).
# (g) profile vs conditional information for A with C held, Q and B (and m1, P1) free.
# Run: julia --project=. gauge.jl [rscale]
include(joinpath(@__DIR__, "lds.jl"))
using Printf

const RSCALE = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 1.0
const n, m, p, ntr, T = 3, 6, 2, 30, 50

rng = MersenneTwister(7)
A0 = random_stable(rng, n; rho=0.9)
B0 = randn(rng, n, p)
C0 = randn(rng, m, n)
Lq = randn(rng, n, n); Q0 = 0.3 * (Lq * Lq' / n + I)
Lr = randn(rng, m, m); R = RSCALE * (Lr * Lr' / m + I)
m10 = randn(rng, n); Lp = randn(rng, n, n); P10 = Lp * Lp' / n + I
Us = make_inputs(rng, ntr, T)
Ys, Xs = simulate(rng, A0, B0, C0, Q0, R, m10, P10, Us)
@printf("n=%d m=%d p=%d, %d trials x T=%d, R held at truth, SNR/channel = %.2f, eig(A) = %s\n",
        n, m, p, ntr, T, snr(C0, Xs, R), string(round.(eigvals(A0); digits=3)))

# ---------------------------------------------------------------- full model
# θ = [vec A; vec B; vec C; logchol Q; m1; logchol P1]
sizes = [n^2, n * p, m * n, ntri(n), n, ntri(n)]
offs = cumsum([0; sizes])
blk(i) = offs[i]+1:offs[i+1]
iA, iB, iC, iQ, im1, iP1 = blk.(1:6)
function unpack(θ)
    A = reshape(θ[iA], n, n); B = reshape(θ[iB], n, p); C = reshape(θ[iC], m, n)
    A, B, C, lchol(θ[iQ], n), θ[im1], lchol(θ[iP1], n)
end
f(θ) = ((A, B, C, Q, m1, P1) = unpack(θ); kalman_nll(A, B, C, Q, R, m1, P1, Ys, Us))
θ0 = [vec(A0); vec(B0); vec(C0); inv_lchol(Q0); m10; inv_lchol(P10)]

t0 = time()
θ̂, gn, its = newton(f, θ0; gtol=1e-7)
@printf("MLE from the truth: %d Newton steps, |grad| = %.1e, NLL %.4f -> %.4f (%.0fs)\n",
        its, gn, f(θ0), f(θ̂), time() - t0)
H = ForwardDiff.hessian(f, θ̂)
Â = reshape(θ̂[iA], n, n)
ev = eigvals(Symmetric(H))
@printf("full Hessian (%d params): smallest 12 |eig|/max = %s\n", length(θ̂),
        join([@sprintf("%.1e", e) for e in sort(abs.(ev))[1:12] ./ maximum(ev)], " "))
@printf("  -> %d eigenvalues below 1e-8 x max (expected n^2 = %d gauge directions)\n",
        count(<(1e-8 * maximum(ev)), abs.(ev)), n^2)

Kc, Kperp = commutator_basis(Â, unitmats(n))       # span{TA - AT}, dim n^2 - n
function report(name, SA, K, Kp)
    e = sort(eigvals(Symmetric(sym(SA))))
    top = maximum(abs, e)
    onK = eigvals(Symmetric(K' * sym(SA) * K))
    offK = eigvals(Symmetric(Kp' * sym(SA) * Kp))
    @printf("%s\n   eig(S_A)/max: %s\n", name, join([@sprintf("%.1e", x / top) for x in e], " "))
    @printf("   on the %d-dim commutator subspace: max |Rayleigh|/max = %.1e;  on its %d-dim complement: eig/max = %s\n",
            size(K, 2), maximum(abs, onK) / top, size(Kp, 2), join([@sprintf("%.2e", x / top) for x in offK], " "))
    e
end

ir_all = setdiff(1:length(θ̂), iA)
SA_prof = schur_onto(H, iA, ir_all)
report("(f1) Schur onto A, profiling B, C, Q, m1, P1 (pinv of H_rr, rtol 1e-9; H_rr has an n-dim null space, the commutant of A):",
       SA_prof, Kc, Kperp)
evr = sort(abs.(eigvals(Symmetric(H[ir_all, ir_all]))))
@printf("   H_rr smallest |eig|/max: %s\n", join([@sprintf("%.1e", x / evr[end]) for x in evr[1:5]], " "))

# conditional on C
iNC = setdiff(1:length(θ̂), iC)
evNC = eigvals(Symmetric(H[iNC, iNC]))
@printf("(f2) C held: Hessian over A,B,Q,m1,P1 has eig range [%.3e, %.3e] (min/max %.1e)\n",
        minimum(evNC), maximum(evNC), minimum(evNC) / maximum(evNC))
SA_C = schur_onto(H, iA, setdiff(iNC, iA))
eC = report("     Schur onto A, profiling B, Q, m1, P1 with C held:", SA_C, Kc, Kperp)

# (g) profile vs conditional, C held
HAA = H[iA, iA]
function ratio(name, SA)
    g = sort(eigvals(Symmetric(sym(HAA)), Symmetric(sym(SA))))
    @printf("   %-28s eig(H_AA, S_A): min %.3f  median %.3f  max %.3f;  tr(S_A^-1)/tr(H_AA^-1) = %.3f\n",
            name, g[1], g[(end+1)÷2], g[end], tr(inv(sym(SA))) / tr(inv(sym(HAA))))
end
println("(g) C held: conditional A block H_AA vs Schur complements (ratios >= 1 = precision lost by profiling)")
ratio("profile B, Q, m1, P1:", SA_C)
ratio("profile Q only:", schur_onto(H, iA, iQ))
ratio("profile B only:", schur_onto(H, iA, iB))
ratio("profile m1, P1 only:", schur_onto(H, iA, [im1; iP1]))
ratio("profile Q, B:", schur_onto(H, iA, [iQ; iB]))

# ------------------------------------- C = Φ H, prior on H, Q = I (moment-like)
println("\n---- C = Φ H, vec H ~ N(0, I_k ⊗ S), Q = I fixed (truth regenerated in the Q = I gauge)")
r = 5
rng2 = MersenneTwister(8)
Φ = Matrix(qr(randn(rng2, m, r)).Q)[:, 1:r]       # orthonormal basis, m x r
dist = [abs(i - j) for i in 1:r, j in 1:r]
Sk = exp.(-dist ./ 2.0) + 0.05I                   # r x r spatial kernel
Sinv = inv(Sk)
Hm0 = cholesky(Symmetric(Sk)).L * randn(rng2, r, n)
Qi = Matrix(1.0I, n, n)
Ys2, Xs2 = simulate(rng2, A0, B0, Φ * Hm0, Qi, R, m10, P10, Us)
@printf("SNR/channel = %.2f\n", snr(Φ * Hm0, Xs2, R))
sizes2 = [n^2, n * p, r * n, n, ntri(n)]
offs2 = cumsum([0; sizes2]); blk2(i) = offs2[i]+1:offs2[i+1]
jA, jB, jH, jm1, jP1 = blk2.(1:5)
function g2(θ)
    A = reshape(θ[jA], n, n); B = reshape(θ[jB], n, p); Hm = reshape(θ[jH], r, n)
    kalman_nll(A, B, Φ * Hm, Qi, R, θ[jm1], lchol(θ[jP1], n), Ys2, Us) + tr(Hm' * Sinv * Hm) / 2
end
φ0 = [vec(A0); vec(B0); vec(Hm0); m10; inv_lchol(P10)]
t0 = time()
φ̂, gn2, its2 = newton(g2, φ0; gtol=1e-7)
@printf("MAP from the truth: %d Newton steps, |grad| = %.1e (%.0fs)\n", its2, gn2, time() - t0)
H2 = ForwardDiff.hessian(g2, φ̂)
ev2 = eigvals(Symmetric(H2))
@printf("full Hessian (%d params): smallest 6 |eig|/max = %s;  %d below 1e-8 x max (expected n(n-1)/2 = %d)\n",
        length(φ̂), join([@sprintf("%.1e", e) for e in sort(abs.(ev2))[1:6] ./ maximum(ev2)], " "),
        count(<(1e-8 * maximum(ev2)), abs.(ev2)), n * (n - 1) ÷ 2)
Â2 = reshape(φ̂[jA], n, n)
Ks, Ksperp = commutator_basis(Â2, skewmats(n))   # span{WA - AW, W skew}
SA2 = schur_onto(H2, jA, setdiff(1:length(φ̂), jA))
report("(f3) Schur onto A, profiling B, H, m1, P1:", SA2, Ks, Ksperp)
Kc2, Kc2perp = commutator_basis(Â2, unitmats(n))
onall = eigvals(Symmetric(Kc2' * sym(SA2) * Kc2)) ./ maximum(eigvals(Symmetric(sym(SA2))))
@printf("   on the full %d-dim commutator subspace eig/max: %s\n", size(Kc2, 2),
        join([@sprintf("%.1e", x) for x in sort(onall)], " "))
SA2H = schur_onto(H2, jA, [jB; jm1; jP1])
e2H = sort(eigvals(Symmetric(sym(SA2H))))
@printf("     H held (conditional on H): Schur onto A eig/max = %s\n",
        join([@sprintf("%.1e", x / e2H[end]) for x in e2H], " "))
gr = sort(eigvals(Symmetric(Ksperp' * sym(SA2H) * Ksperp), Symmetric(Ksperp' * sym(SA2) * Ksperp)))
@printf("     H held vs H profiled, on the %d informed directions: eig ratios %s\n", size(Ksperp, 2),
        join([@sprintf("%.2f", x) for x in gr], " "))
