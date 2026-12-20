#=============================================================================
The cost of the observed information along one direction (the tangent
smoother, `observed_information_mul`) against one exact E-step
(`information_cache`), docs/dev/group-priors/PLAN.md §2 (S2). Not CI.

Run from the repository with an environment that develops it, e.g.

    julia -t 1 --project=<env> docs/dev/group-priors/bench_information.jl k N T p

BLAS runs on one thread. Each size is run twice and the second run timed.

Measured 2026-12-20 on a 4-core container (15 GB), Julia 1.13, OpenBLAS,
one Julia thread and one BLAS thread, at the recovery size (560 trials × 200
bins, all of one length), a random stable model:

    k =  64, p =  96: E-step 0.63 s, factorization 0.27 s (once per cache),
                      one HVP 0.45 s (HVP / E-step 0.72)
    k = 256, p = 300: E-step 6.08 s, factorization 2.54 s (once per cache),
                      one HVP 6.60 s (HVP / E-step 1.09)

The k = 256 run (three passes) took 4 min 40 s in all and fit in memory.
=============================================================================#

using StateSpaceDynamics, LinearAlgebra, Random, Printf
const SSD = StateSpaceDynamics

BLAS.set_num_threads(1)

function bench_model(rng, k, p)
    A = 0.95 .* Matrix(qr(randn(rng, k, k)).Q)
    sm = GaussianStateModel(;
        A, Q=Matrix(0.1I, k, k), b=zeros(k), x0=zeros(k), P0=Matrix(1.0I, k, k)
    )
    om = GaussianObservationModel(;
        C=randn(rng, p, k) ./ sqrt(k), R=Matrix(1.0I, p, p), d=zeros(p)
    )
    return LinearDynamicalSystem(sm, om)
end

function bench(k, N, T, p; seed=1)
    rng = MersenneTwister(seed)
    lds = bench_model(rng, k, p)
    ys = rand(rng, lds, fill(T, N))[2]
    GC.gc()
    t_cache = @elapsed cache = information_cache(lds, ys)
    t_state = @elapsed SSD._tangent_state(cache)
    θ = SSD._parameter_values(cache)
    v = map(z -> randn(rng, size(z)...), θ)
    v = merge(v, (Q=SSD._sym_part(v.Q), P0=SSD._sym_part(v.P0)))
    t_hvp = @elapsed observed_information_mul(cache, v)
    return (; t_cache, t_state, t_hvp)
end

function report(k, N, T, p)
    bench(min(k, 8), 3, 10, min(p, 12))     # compile
    bench(k, N, T, p)                       # warm up at size
    r = bench(k, N, T, p)
    scale = (560 * 200) / (N * T)
    println(
        @sprintf(
            "k = %d, %d trials × %d bins, p = %d: E-step %.2f s, factorization %.2f s, one HVP %.2f s (HVP / E-step %.2f); per-trial extrapolation to 560 × 200: E-step %.1f s, HVP %.1f s",
            k,
            N,
            T,
            p,
            r.t_cache,
            r.t_state,
            r.t_hvp,
            r.t_hvp / r.t_cache,
            r.t_cache * scale,
            r.t_hvp * scale,
        )
    )
    return r
end

# Run as a script with the four sizes; included, it only defines `report`.
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 || error("usage: bench_information.jl k N T p")
    k, N, T, p = parse.(Int, ARGS)
    report(k, N, T, p)
end
