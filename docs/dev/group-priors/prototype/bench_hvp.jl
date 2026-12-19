# Rough cost of one tangent HVP vs one smoother pass (unoptimised, allocating code).
include(joinpath(@__DIR__, "lds.jl"))
using Printf
BLAS.set_num_threads(1)
for (n, m, ntr, T) in ((16, 32, 20, 200), (64, 100, 20, 200), (128, 150, 20, 200))
    rng = MersenneTwister(1)
    A = random_stable(rng, n; rho=0.95); B = randn(rng, n, 2); C = randn(rng, m, n) / sqrt(n)
    Q = 0.1 * Matrix(1.0I, n, n); R = Matrix(1.0I, m, m); m1 = zeros(n); P1 = Matrix(1.0I, n, n)
    Us = make_inputs(rng, ntr, T); Ys, _ = simulate(rng, A, B, C, Q, R, m1, P1, Us)
    S = smooth(A, B, C, Q, R, m1, P1, Ys, Us); hvp_A(randn(rng, n, n), A, B, Q, S, Us)
    ts = @elapsed S = smooth(A, B, C, Q, R, m1, P1, Ys, Us)
    th = @elapsed for _ in 1:3; hvp_A(randn(rng, n, n), A, B, Q, S, Us); end
    @printf("n=%3d m=%3d %d trials x T=%d: smoother %.3fs, one HVP %.3fs (ratio %.2f); n^2 = %d HVPs ≈ %.0fs\n",
            n, m, ntr, T, ts, th / 3, th / 3 / ts, n^2, n^2 * th / 3)
end
