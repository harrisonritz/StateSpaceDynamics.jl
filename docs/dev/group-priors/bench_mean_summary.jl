#=
V4 of PLAN.md: the cost of `mean_summary` (wall time, E-steps, Hessian-vector
products and conjugate-gradient iterations) at the sizes this machine allows,
and its extrapolation to the recovery size (560 trials × 200 bins, k = 256).

The model is a fixed basis (C = Φ held, the latents in the kernels'
coordinates) with a KernelMNPrior on A and a mean basis of `d - 1`
network-block coefficients. `x0` and `P0` are held (`nuisance = (:b, :B, :Q)`):
with fewer trials than `P0` has free entries its flat-prior maximiser is
singular, which leaves the solves ill-conditioned (at k = 32 and 40 trials the
information's CG did not reach 1e-6 in 200 iterations). Until S2 merges, `observed_information_mul` is the
placeholder by central differences of the score: two E-steps per product. The
tangent smoother's product is expected at about 1.2–2 E-steps, so the HVP
column below is the quantity that carries over, and its time will change.

Run: julia -t <threads> --project=<an environment with StateSpaceDynamics>
     bench_mean_summary.jl [k ...]        (default: 8 16 32)
=#
using StateSpaceDynamics, LinearAlgebra, Random, Printf
const SSD = StateSpaceDynamics

const KS = isempty(ARGS) ? [8, 16, 32] : parse.(Int, ARGS)
const TSTEPS = 50
# Trials in proportion to Q's free entries, as the recovery size has them
# (560 × 199 transitions for k = 256: about 3.4 per entry); at least 40.
ntrials(k) = max(40, ceil(Int, 3.5 * k * (k + 1) / 2 / (TSTEPS - 1)))

function kernels(d)
    near = [exp(-(i - j)^2 / (2 * max(d / 8, 1)^2)) for i in 1:d, j in 1:d]
    return KernelPrior([
        Kernel(Matrix(1.0I, d, d); name="noise"), Kernel(near; name="smooth")
    ])
end

# Two networks: within-1, within-2, from 1 to 2, from 2 to 1 (one coefficient
# each, every unit pair of the block a column).
function network_basis(k)
    half = k ÷ 2
    nets = (1:half, (half + 1):k)
    e(i) = Float64.(1:k .== i)
    left, right, coef = Vector{Float64}[], Vector{Float64}[], Int[]
    for (q, (to, from)) in enumerate(((1, 1), (2, 2), (2, 1), (1, 2)))
        for i in nets[to], j in nets[from]
            i == j && continue
            push!(left, e(i))
            push!(right, e(j))
            push!(coef, q)
        end
    end
    return MNMeanBasis(
        reduce(hcat, left),
        reduce(hcat, right);
        coef,
        names=["within1", "within2", "to2from1", "to1from2"],
        sd=0.3,
        pooled=false,
    )
end

function setup(k; seed=1)
    rng = MersenneTwister(seed)
    p = 2k
    Φ = Matrix(qr(randn(rng, p, k)).Q)[:, 1:k]
    truth = LinearDynamicalSystem(
        GaussianStateModel(;
            A=0.8 .* Matrix(qr(randn(rng, k, k)).Q),
            Q=Matrix(0.3I, k, k),
            b=zeros(k),
            x0=zeros(k),
            P0=Matrix(2.0I, k, k),
            B=0.5 .* randn(rng, k, 1),
        ),
        GaussianObservationModel(; C=copy(Φ), R=Matrix(0.5I, p, p), d=zeros(p)),
    )
    us = [randn(rng, 1, TSTEPS) for _ in 1:ntrials(k)]
    ys = rand(rng, truth, fill(TSTEPS, ntrials(k)); ux=us)[2]
    sm = GaussianStateModel(;
        A=Matrix(0.5I, k, k),
        Q=Matrix(0.5I, k, k),
        b=zeros(k),
        x0=zeros(k),
        P0=Matrix(1.0I, k, k),
        B=zeros(k, 1),
        A_prior=KernelMNPrior(
            kernels(k),
            kernels(k);
            mean_basis=network_basis(k),
            start_rounds=3,
            weight_iters=5,
        ),
    )
    om = GaussianObservationModel(;
        C=copy(Φ), R=Matrix(1.0I, p, p), d=zeros(p), C_fixed=true
    )
    lds = LinearDynamicalSystem(sm, om)
    fit!(lds, ys; ux=us, max_iter=20, progress=false)
    return lds, ys, us
end

# E-step flops by the plan's count (§2): 10 k³ T + 17 k² N T (p ≈ k).
estep_flops(k, N, T) = 10.0 * k^3 * T + 17.0 * k^2 * N * T

println("threads: ", Threads.nthreads(), ", BLAS threads: ", BLAS.get_num_threads())
println(
    "bins per trial: ",
    TSTEPS,
    "; trials: ",
    join(["$(ntrials(k)) at k = $k" for k in KS], ", "),
)
@printf(
    "%5s %4s %10s %10s %8s %8s %8s %10s %10s %10s\n",
    "k",
    "d",
    "E-step s",
    "HVP s",
    "polish",
    "CG(pol)",
    "CG(I)",
    "max res",
    "total s",
    "HVPs"
)
rows = []
for k in KS
    lds, ys, us = setup(k)
    # warm the compiled paths at this size once
    cache = information_cache(lds, ys; ux=us)
    t_estep = @elapsed information_cache(lds, ys; ux=us)
    v = SSD._zero_direction(cache)
    v = merge(v, (A=randn(k, k),))
    observed_information_mul(cache, v)
    t_hvp = @elapsed observed_information_mul(cache, v)
    t_total = @elapsed ms = mean_summary(
        lds, ys; ux=us, nuisance=(:b, :B, :Q), polish=20, gtol=1e-6, rtol=1e-6
    )
    trace = ms.diagnostics.polish
    cg_polish = sum(t.cg for t in trace)
    cg_info = sum(ms.diagnostics.cg_iterations)
    d = length(ms.theta)
    hvps = cg_polish + length(trace) + cg_info
    @printf(
        "%5d %4d %10.4f %10.4f %8d %8d %8d %10.1e %10.2f %10d\n",
        k,
        d,
        t_estep,
        t_hvp,
        count(t -> t.kind !== :final, trace),
        cg_polish,
        cg_info,
        maximum(ms.diagnostics.cg_residuals),
        t_total,
        hvps
    )
    converged = maximum(ms.diagnostics.cg_residuals) <= 1e-5
    push!(rows, (; k, d, t_estep, t_hvp, cg_polish, cg_info, t_total, hvps, converged))
end

# Extrapolation: the measured seconds per E-step flop and CG iterations per
# column at the largest k whose solves converged, the recovery size, d = 35.
good = filter(r -> r.converged, rows)
isempty(good) && error("no size converged; nothing to extrapolate from")
last_ = good[end]
rate = last_.t_estep / estep_flops(last_.k, ntrials(last_.k), TSTEPS)
iters_per_column = last_.cg_info / last_.d
println()
println(
    "extrapolation to 560 × 200 at d = 35, with this machine's rate at k = $(last_.k) ",
    "($(round(1e-9 / rate; sigdigits=3)) GFLOP/s by the E-step count), ",
    "$(round(iters_per_column; sigdigits=3)) CG iterations per column:",
)
for k in (64, 128, 256)
    t_e = rate * estep_flops(k, 560, 200)
    for (label, per_hvp) in
        (("FD placeholder (2 E-steps)", 2.0), ("tangent (≈1.5 E-steps)", 1.5))
        hvps = 35 * iters_per_column
        @printf(
            "  k = %3d: one E-step %.3g s; information solve %s: %.3g h on one core\n",
            k,
            t_e,
            label,
            hvps * per_hvp * t_e / 3600
        )
    end
end
