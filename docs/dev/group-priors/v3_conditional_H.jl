#=
V3 of PLAN.md: how much does the mean summary's conditioning on Ĥ overstate the
information about θ = [m; β]?

A small learned-loading model (C = ΦH, a kernel prior on H, a KernelMNPrior with
a mean basis on A) is fitted. Then, on the gauge slice Q = I (the latents
rescaled so that Q = I; on it only rotations of the latents remain, and every
term below is invariant under them), the profiled Laplace objective

    g(θ, z) = −log p(y | A, H, ψ) − log N(vec A; F(H)θ, V(H) ⊗ U(H)) − log p(H)

is minimised over z by dense Newton (ForwardDiff on a Kalman filter written for
any element type), with `F`, `U`, `V` the prior's design and covariances seen
through `H` (as `mean_design` and `_mn_covariances` build them), and
`p(H) = N(0, I ⊗ Σ_H)` the loading's kernel prior at its fitted weights. The
information about θ is the Schur complement onto θ of g's Hessian over (θ, z):

- full:        z = (A, H, b, B, x0, P0), H integrated (Laplace);
- conditional: z = (A, b, B, x0, P0), H held at the full mode's H.

Without the slice the objective has no mode: the prior on H is not pushed
forward when the latents are rescaled, so stretching them lowers g without end.

Also reported: `mean_summary` itself, with H at the fit's Ĥ, Q held at I (the
slice) and P0 profiled, against the same Schur complement with H held at Ĥ
(`I_cond at Ĥ`), which it should equal. A case is skipped when the dense
Newton does not reach a mode (`|∇| > 1e-6`) or the summary does not converge:
when the prior on H shrinks a column of the loading, a latent is barely seen,
and the flat priors on x0 and P0 leave the objective without an interior mode
(the third case, k = 3 with seed 2, at rscale = 1).

Run: julia --project=<an environment with StateSpaceDynamics, ForwardDiff>
     v3_conditional_H.jl [rscale ...]       (default: 1 10; R = rscale × 0.5 I)
=#
using StateSpaceDynamics, LinearAlgebra, Random, ForwardDiff, Printf
const SSD = StateSpaceDynamics

const RSCALES = isempty(ARGS) ? [1.0, 10.0] : parse.(Float64, ARGS)

# ----------------------------------------------------------------------------
# a dense Kalman NLL, generic in element type
# ----------------------------------------------------------------------------
function kalman_nll(A, b, B, Q, x0, P0, C, d, R, ys, us)
    m = size(C, 1)
    T = promote_type(eltype(A), eltype(b), eltype(B), eltype(x0), eltype(P0), eltype(C))
    nll = zero(T)
    for (Y, U) in zip(ys, us)
        a, P = x0, P0
        for t in 1:size(Y, 2)
            e = Y[:, t] - C * a - d
            CP = C * P
            S = CP * C' + R
            F = cholesky(Symmetric((S + S') / 2))
            nll += (logdet(F) + dot(e, F \ e) + m * log(2π)) / 2
            K = (F \ CP)'
            af, Pf = a + K * e, P - K * CP
            if t < size(Y, 2)
                a = A * af + b + B * U[:, t]
                P = A * Pf * A' + Q
                P = (P + P') / 2
            end
        end
    end
    return nll
end

vech(X) = [X[i, j] for j in 1:size(X, 1) for i in j:size(X, 1)]
function unvech(v, k)
    X = zeros(eltype(v), k, k)
    n = 0
    for j in 1:k, i in j:k
        n += 1
        X[i, j] = v[n]
        X[j, i] = v[n]
    end
    return X
end

# ----------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------
function kernels(d)
    near = [exp(-(i - j)^2 / 4) for i in 1:d, j in 1:d]
    return KernelPrior([
        Kernel(Matrix(1.0I, d, d); name="noise"), Kernel(near; name="smooth")
    ])
end

function basis(d)
    e(i) = Float64.(1:d .== i)
    return MNMeanBasis(
        hcat(e(1), e(2), e(3)),
        hcat(e(2), e(1), e(1));
        coef=[1, 1, 2],
        names=["pair12", "from1to3"],
        sd=0.5,
        pooled=false,
    )
end

function build(rng; k, r, p, mx, rscale, ntrials=16, tsteps=20)
    Φ = Matrix(qr(randn(rng, p, r)).Q)[:, 1:r]
    truth = LinearDynamicalSystem(
        GaussianStateModel(;
            A=0.7 .* Matrix(qr(randn(rng, k, k)).Q),
            Q=Matrix(0.5I, k, k),
            b=0.1 .* randn(rng, k),
            x0=randn(rng, k),
            P0=Matrix(3.0I, k, k),
            B=0.5 .* randn(rng, k, mx),
        ),
        GaussianObservationModel(;
            C=Φ * randn(rng, r, k), R=Matrix(0.5rscale * I, p, p), d=0.2 .* randn(rng, p)
        ),
    )
    us = [randn(rng, mx, tsteps) for _ in 1:ntrials]
    ys = rand(rng, truth, fill(tsteps, ntrials); ux=us)[2]
    sm = GaussianStateModel(;
        A=Matrix(0.5I, k, k),
        Q=Matrix(0.5I, k, k),
        b=zeros(k),
        x0=zeros(k),
        P0=Matrix(1.0I, k, k),
        B=zeros(k, mx),
        A_prior=KernelMNPrior(
            kernels(r), kernels(r); mean_basis=basis(r), start_rounds=3, weight_iters=5
        ),
    )
    om = ConstrainedKernelGaussianObservationModel(;
        basis=Φ, prior=kernels(r), H=randn(rng, r, k), R=Matrix(1.0I, p, p)
    )
    lds = LinearDynamicalSystem(sm, om)
    fit!(lds, ys; ux=us, max_iter=60, progress=false)
    # the slice: rescale the latents so that Q = I
    E = eigen(Symmetric(lds.state_model.Q))
    transform_latents!(lds, E.vectors * Diagonal(1 ./ sqrt.(E.values)) * E.vectors')
    return lds, ys, us
end

# F(H), U(H), V(H) as the KernelMNPrior builds them (noise-weighted rows,
# sandwiched columns, no latent ridge), generic in H's element type.
function prior_terms(H, kp)
    Zr = kernel_covariance(kp.rows)
    Zc = kernel_covariance(kp.cols)
    mb = kp.mean_basis
    k = size(H, 2)
    P = (H' * H) \ H'
    a, bcols = P * mb.left, H' * mb.right
    columns = Any[vec(Matrix{eltype(H)}(I, k, k))]
    for q in 1:length(mb.names)
        c = findall(==(q), mb.coef)
        push!(columns, vec(a[:, c] * bcols[:, c]'))
    end
    F = reduce(hcat, columns)
    U = inv(H' * (Zr \ H))
    V = H' * Zc * H
    return F, (U + U') / 2, (V + V') / 2
end

# ----------------------------------------------------------------------------
# dense Newton (pseudo-inverse on the null rotations) and Schur complements
# ----------------------------------------------------------------------------
function newton(f, z0; iters=80, gtol=1e-9)
    z = copy(z0)
    fz = f(z)
    gn = Inf
    for _ in 1:iters
        g = ForwardDiff.gradient(f, z)
        gn = norm(g)
        gn < gtol && break
        H = ForwardDiff.hessian(f, z)
        E = eigen(Symmetric(H))
        λmax = maximum(abs, E.values)
        step = zeros(length(z))
        for (λ, u) in zip(E.values, eachcol(E.vectors))
            abs(λ) > 1e-10 * λmax || continue
            step -= u * dot(u, g) / abs(λ)
        end
        α = 1.0
        safe(w) =
            try
                f(w)
            catch
                Inf
            end
        while safe(z + α * step) > fz + 1e-4 * α * dot(g, step) && α > 1e-12
            α /= 2
        end
        z += α * step
        fz = f(z)
    end
    return z, gn
end

function schur_onto_first(Hm, d; rtol=1e-9)
    a, rest = 1:d, (d + 1):size(Hm, 1)
    return Hm[a, a] -
           Hm[a, rest] * pinv(Matrix(Symmetric(Hm[rest, rest])); rtol) * Hm[rest, a]
end

# ----------------------------------------------------------------------------
function run_case(; k, r, p=8, mx=1, rscale, seed)
    rng = MersenneTwister(seed)
    lds, ys, us = build(rng; k, r, p, mx, rscale)
    sm, om = lds.state_model, lds.obs_model
    kp = sm.A_prior
    Φ, R, d = om.basis, Matrix(om.R), Vector(om.d)
    ΣH = kernel_covariance(om.prior)
    ΣHi = inv(Symmetric(ΣH))
    θ̃ = SSD._mean_centre(kp)
    nθ = length(θ̃)
    H0 = SSD._loading_coefficients(om)
    sv = svdvals(Φ * H0)
    @printf(
        "k=%d r=%d seed=%d rscale=%g: singular values of C = ΦĤ %s\n",
        k,
        r,
        seed,
        rscale,
        string(round.(sv; sigdigits=3))
    )
    # the dense terms match the package's at the fitted loading
    F0, U0, V0 = prior_terms(H0, kp)
    @assert F0 ≈ mean_design(kp).F
    U1, V1 = SSD._mn_covariances(kp)
    @assert U0 ≈ U1 && V0 ≈ V1

    Qs = Matrix(1.0I, k, k)
    sizes = [k * k, r * k, k, k * mx, k, k * (k + 1) ÷ 2]
    stops = cumsum(sizes)
    part(z, i) = z[(stops[i] - sizes[i] + 1):stops[i]]
    function g_full(θ, z)
        A = reshape(part(z, 1), k, k)
        H = reshape(part(z, 2), r, k)
        b, B = part(z, 3), reshape(part(z, 4), k, mx)
        x0, P0 = part(z, 5), unvech(part(z, 6), k)
        F, U, V = prior_terms(H, kp)
        D = A - reshape(F * θ, k, k)
        nll = kalman_nll(A, b, B, Qs, x0, P0, Φ * H, d, R, ys, us)
        return nll +
               dot(D, U \ D / V) / 2 +
               k * (logdet(U) + logdet(V)) / 2 +
               tr(H' * ΣHi * H) / 2
    end
    z0 = vcat(vec(sm.A), vec(H0), sm.b, vec(sm.B), sm.x0, vech(sm.P0))
    z_full, g_end = newton(z -> g_full(θ̃, z), z0)
    if g_end > 1e-6
        @printf("  skipped: the dense Newton stopped at |∇| = %.1e, not at a mode\n", g_end)
        return nothing
    end
    H_full = reshape(part(z_full, 2), r, k)
    Hm = ForwardDiff.hessian(w -> g_full(w[1:nθ], w[(nθ + 1):end]), vcat(θ̃, z_full))
    I_full = schur_onto_first(Hm, nθ)

    # conditional on H = H_full, on the same slice
    keep = vcat(1:stops[1], (stops[2] + 1):stops[end])
    function g_cond(θ, zc)
        z = convert(Vector{eltype(zc)}, z_full)
        z[keep] = zc
        return g_full(θ, z)
    end
    Hc = ForwardDiff.hessian(w -> g_cond(w[1:nθ], w[(nθ + 1):end]), vcat(θ̃, z_full[keep]))
    I_cond = schur_onto_first(Hc, nθ)

    # conditional on the fit's Ĥ: what mean_summary computes with Q held
    function g_hat(θ, zc)
        z = convert(Vector{eltype(zc)}, z0)
        z[keep] = zc
        return g_full(θ, z)
    end
    z_hat, g_hat_end = newton(zc -> g_hat(θ̃, zc), z0[keep])
    Hh = ForwardDiff.hessian(w -> g_hat(w[1:nθ], w[(nθ + 1):end]), vcat(θ̃, z_hat))
    I_hat = schur_onto_first(Hh, nθ)
    ms = mean_summary(
        lds, ys; ux=us, nuisance=(:b, :B, :x0, :P0), polish=40, gtol=1e-8, rtol=1e-10
    )
    if !ms.diagnostics.converged
        println("  skipped: mean_summary did not converge ($(ms.diagnostics.status))")
        return nothing
    end

    snr = let C = Φ * H_full
        tr(C * C') / tr(R)
    end
    ratios = sort(real.(eigvals(I_cond, Symmetric(I_full))))
    @printf(
        "  signal/noise per channel ≈ %.2f; |∇| at the full mode %.1e, at Ĥ %.1e\n",
        snr,
        g_end,
        g_hat_end
    )
    println("  names:                 ", ms.names)
    println("  I_full diag:           ", round.(diag(I_full); sigdigits=4))
    println("  I_cond diag (H held):  ", round.(diag(I_cond); sigdigits=4))
    println("  I_cond at Ĥ diag:      ", round.(diag(I_hat); sigdigits=4))
    println("  mean_summary diag:     ", round.(diag(ms.information); sigdigits=4))
    @printf(
        "  mean_summary against I_cond at Ĥ: relative error %.1e (%s, %d Hessian products)\n",
        norm(ms.information - I_hat) / norm(I_hat),
        ms.diagnostics.status,
        ms.diagnostics.hvps
    )
    println("  eig(I_cond, I_full):   ", round.(ratios; sigdigits=4))
    println(
        "  variance ratio (full/cond) per coefficient: ",
        round.(diag(pinv(I_full)) ./ diag(pinv(I_cond)); sigdigits=4),
    )
    return (; I_full, I_cond, ms, ratios)
end

for rscale in RSCALES, (k, r, seed) in ((2, 4, 1), (3, 4, 1), (3, 4, 2))
    run_case(; k, r, rscale, seed)
end
