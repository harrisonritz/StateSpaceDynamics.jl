# Decompose prototype f3's "H held vs H profiled" ratio into spectral
# (orthogonal to every commutator, includes vec I = the m direction) and commutator parts.
# Variant Q = I fixed (as gauge.jl), or Q free (log-Cholesky; `qfree`): with Q free the
# objective has no mode along T = cI (the H prior is not pushed forward), so Newton fails.
# Run: julia --project=. f3_decomp.jl [rscale] [qfree]
include(joinpath(@__DIR__, "lds.jl"))
using Printf, ForwardDiff
const RSCALE = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 1.0
const QFREE = length(ARGS) > 1 && ARGS[2] == "qfree"
const n, m, p, ntr, T = 3, 6, 2, 30, 50
rng = MersenneTwister(7)
A0 = random_stable(rng, n; rho=0.9); B0 = randn(rng, n, p); C0 = randn(rng, m, n)
Lq = randn(rng, n, n); Q0 = 0.3 * (Lq * Lq' / n + I)
Lr = randn(rng, m, m); R = RSCALE * (Lr * Lr' / m + I)
m10 = randn(rng, n); Lp = randn(rng, n, n); P10 = Lp * Lp' / n + I
Us = make_inputs(rng, ntr, T)
r = 5
rng2 = MersenneTwister(8)
Φ = Matrix(qr(randn(rng2, m, r)).Q)[:, 1:r]
dist = [abs(i - j) for i in 1:r, j in 1:r]
Sk = exp.(-dist ./ 2.0) + 0.05I; Sinv = inv(Sk)
Hm0 = cholesky(Symmetric(Sk)).L * randn(rng2, r, n)
Qi = Matrix(1.0I, n, n)
Ys2, Xs2 = simulate(rng2, A0, B0, Φ * Hm0, Qi, R, m10, P10, Us)
@printf("Q %s, SNR/channel = %.2f\n", QFREE ? "free" : "= I fixed", snr(Φ * Hm0, Xs2, R))
sizes2 = QFREE ? [n^2, n*p, r*n, n, ntri(n), ntri(n)] : [n^2, n*p, r*n, n, ntri(n)]
offs2 = cumsum([0; sizes2]); blk2(i) = offs2[i]+1:offs2[i+1]
jA, jB, jH, jm1, jP1 = blk2.(1:5)
jQ = QFREE ? blk2(6) : Int[]
function g2(θ)
    A = reshape(θ[jA], n, n); B = reshape(θ[jB], n, p); Hm = reshape(θ[jH], r, n)
    Q = QFREE ? lchol(θ[jQ], n) : Qi
    kalman_nll(A, B, Φ * Hm, Q, R, θ[jm1], lchol(θ[jP1], n), Ys2, Us) + tr(Hm' * Sinv * Hm) / 2
end
φ0 = QFREE ? [vec(A0); vec(B0); vec(Hm0); m10; inv_lchol(P10); inv_lchol(Qi)] :
             [vec(A0); vec(B0); vec(Hm0); m10; inv_lchol(P10)]
φ̂, gn2, its2 = newton(g2, φ0; gtol=1e-7)
@printf("MAP: %d Newton steps, |grad| = %.1e\n", its2, gn2)
H2 = ForwardDiff.hessian(g2, φ̂)
Â2 = reshape(φ̂[jA], n, n)
nuis = [jB; jm1; jP1; jQ]
SA2 = sym(schur_onto(H2, jA, [nuis; jH]))       # H profiled
SA2H = sym(schur_onto(H2, jA, nuis))            # H held
Kc, Kcp = commutator_basis(Â2, unitmats(n))     # all commutators (6), spectral complement (3)
Ks, Ksp = commutator_basis(Â2, skewmats(n))
# restricted (Rayleigh) ratios on the spectral complement
g_sp = sort(eigvals(Symmetric(Kcp' * SA2H * Kcp), Symmetric(Kcp' * SA2 * Kcp)))
@printf("restricted to the 3-dim spectral complement: ratios %s\n", join([@sprintf("%.2f", x) for x in g_sp], " "))
# marginal precision of the spectral coordinates w = Kcp' a (other directions integrated)
Vp = pinv(SA2; rtol=1e-9); VH = inv(SA2H)
Mp = inv(Symmetric(Kcp' * Vp * Kcp)); MH = inv(Symmetric(Kcp' * VH * Kcp))
g_m = sort(eigvals(Symmetric(MH), Symmetric(Mp)))
@printf("marginal on the spectral coordinates: ratios %s\n", join([@sprintf("%.2f", x) for x in g_m], " "))
w = vec(Matrix(1.0I, n, n)) / sqrt(n)
@printf("m direction vec(I): marginal variance profiled/held = %.2f  (Rayleigh ratio held/profiled = %.2f)\n",
        dot(w, Vp * w) / dot(w, VH * w), dot(w, SA2H * w) / dot(w, SA2 * w))
@printf("sym-commutator part: S_A(profiled) eig/max on all 6 commutators: %s\n",
        join([@sprintf("%.1e", x) for x in sort(eigvals(Symmetric(Kc' * SA2 * Kc))) ./ maximum(eigvals(Symmetric(SA2)))], " "))
