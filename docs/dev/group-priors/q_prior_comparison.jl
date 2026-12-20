#=
Holding Q against a weak prior on Q, for fits with more latents than the
emission's rank (PLAN.md §3, "Which blocks are profiled").

With k > r some latents are unseen by C = ΦH, and `mean_summary` cannot profile
Q under a flat prior. Two ways out are compared with a reference, all by dense
Newton and ForwardDiff as in v3_conditional_H.jl (whose definitions this
includes), on the slice Q = I, with P0 and the latent ridge Λ_D held and x0
profiled:

- reference:  the Laplace over (A, H, b, B, x0), H integrated under its prior;
- (a) hold Q: H held at the reference's mode, Q held at I;
- (b) prior:  H held there, Q profiled under an inverse-Wishart prior with its
              mode at I, −log p(Q) = c/2 (log|Q| + tr Q⁻¹), for several
              strengths c (a count of pseudo-transitions; the data have N).

Each gives an information for θ = [m; β] as a Schur complement. Reported: the
generalised eigenvalues of each against the reference (above 1: overconfident)
and the variance ratio per coefficient.

Run: julia --project=<env with StateSpaceDynamics, ForwardDiff>
     q_prior_comparison.jl k r seed rscale
=#
using StateSpaceDynamics, LinearAlgebra, Random, ForwardDiff, Printf
const SSD = StateSpaceDynamics

# v3's definitions (Kalman NLL, kernels, basis, Newton, Schur), not its cases
let src = read(joinpath(@__DIR__, "v3_conditional_H.jl"), String)
    body = src[(last(findfirst("=#", src)) + 1):(first(findfirst("function run_case", src)) - 1)]
    body = replace(body, r"const RSCALES[^\n]*\n" => "")
    include_string(Main, body)
end

# Newton iterations of each dense minimisation (the reference needs many at k > r)
const NEWTON_ITERS = parse(Int, get(ENV, "Q_PRIOR_NEWTON", "300"))

function build_wide(rng; k, r, p, mx, rscale, latent_scale=0.5, ntrials=16, tsteps=20)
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
            kernels(r),
            kernels(r);
            mean_basis=basis(r),
            latent_scale,
            start_rounds=3,
            weight_iters=5,
        ),
    )
    om = ConstrainedKernelGaussianObservationModel(;
        basis=Φ, prior=kernels(r), H=randn(rng, r, k), R=Matrix(1.0I, p, p)
    )
    lds = LinearDynamicalSystem(sm, om)
    fit!(lds, ys; ux=us, max_iter=60, progress=false)
    E = eigen(Symmetric(lds.state_model.Q))
    transform_latents!(lds, E.vectors * Diagonal(1 ./ sqrt.(E.values)) * E.vectors')
    return lds, ys, us
end

# F(H), U(H), V(H) with the latent ridge D, generic in H's element type.
function ridge_terms(H, kp, D)
    Zr = kernel_covariance(kp.rows)
    Zc = kernel_covariance(kp.cols)
    mb = kp.mean_basis
    k = size(H, 2)
    P = (H' * H + D) \ H'
    a, bcols = P * mb.left, H' * mb.right
    columns = Any[vec(Matrix{eltype(H)}(I, k, k))]
    for q in 1:length(mb.names)
        c = findall(==(q), mb.coef)
        push!(columns, vec(a[:, c] * bcols[:, c]'))
    end
    F = reduce(hcat, columns)
    U = inv(H' * (Zr \ H) + D)
    V = H' * Zc * H + D
    return F, (U + U') / 2, (V + V') / 2
end

function compare(; k, r, seed, rscale, p=8, mx=1, strengths=(3.0, 30.0, 300.0))
    lds, ys, us = build_wide(MersenneTwister(seed); k, r, p, mx, rscale)
    sm, om = lds.state_model, lds.obs_model
    kp = sm.A_prior
    Φ, R, d = om.basis, Matrix(om.R), Vector(om.d)
    ΣHi = inv(Symmetric(kernel_covariance(om.prior)))
    D = Matrix(SSD._mn_latent_ridge(kp))
    θ̃ = SSD._mean_centre(kp)
    nθ = length(θ̃)
    H0 = SSD._loading_coefficients(om)
    P0 = Matrix(sm.P0)
    N = sum(size(y, 2) - 1 for y in ys)
    F0, U0, V0 = ridge_terms(H0, kp, D)
    @assert F0 ≈ mean_design(kp).F
    U1, V1 = SSD._mn_covariances(kp)
    @assert U0 ≈ U1 && V0 ≈ V1
    @printf(
        "k=%d r=%d seed=%d rscale=%g: %d transitions; singular values of C %s\n",
        k,
        r,
        seed,
        rscale,
        N,
        string(round.(svdvals(Φ * H0); sigdigits=3))
    )
    flush(stdout)

    # g over (A, H, b, B, x0, vech Q); the variants hold some of the parts
    sizes = [k * k, r * k, k, k * mx, k, k * (k + 1) ÷ 2]
    stops = cumsum(sizes)
    part(z, i) = z[(stops[i] - sizes[i] + 1):stops[i]]
    function g(θ, z, c)
        A = reshape(part(z, 1), k, k)
        H = reshape(part(z, 2), r, k)
        b, B = part(z, 3), reshape(part(z, 4), k, mx)
        x0, Q = part(z, 5), unvech(part(z, 6), k)
        F, U, V = ridge_terms(H, kp, D)
        Dev = A - reshape(F * θ, k, k)
        nll = kalman_nll(A, b, B, Q, x0, P0, Φ * H, d, R, ys, us)
        return nll +
               dot(Dev, U \ Dev / V) / 2 +
               k * (logdet(U) + logdet(V)) / 2 +
               tr(H' * ΣHi * H) / 2 +
               c * (logdet(Q) + tr(inv(Q))) / 2
    end
    z0 = vcat(vec(sm.A), vec(H0), sm.b, vec(sm.B), sm.x0, vech(Matrix(1.0I, k, k)))
    iA, iH, iQ = 1:stops[1], (stops[1] + 1):stops[2], (stops[5] + 1):stops[6]
    irest = (stops[2] + 1):stops[5]
    # the information for θ with the coordinates `free` of z free, from `base`
    function information(free, base, c; start=base[free])
        function gf(θ, zf)
            z = convert(Vector{eltype(zf)}, base)
            z[free] = zf
            return g(θ, z, c)
        end
        zf, gn = newton(w -> gf(θ̃, w), start; iters=NEWTON_ITERS)
        Hm = ForwardDiff.hessian(w -> gf(w[1:nθ], w[(nθ + 1):end]), vcat(θ̃, zf))
        z = copy(base)
        z[free] = zf
        return schur_onto_first(Hm, nθ), z, gn
    end
    function report(label, Iv, Iref, gn, extra="")
        ratios = sort(
            real.(eigvals(Symmetric((Iv + Iv') / 2), Symmetric((Iref + Iref') / 2)))
        )
        @printf(
            "  %-22s |∇| %.0e  eig vs reference %s  variance ratio %s %s\n",
            label,
            gn,
            string(round.(ratios; sigdigits=3)),
            string(round.(diag(inv(Iref)) ./ diag(inv(Iv)); sigdigits=3)),
            extra
        )
        return flush(stdout)
    end

    I_ref, z_ref, g_ref = information(vcat(iA, iH, irest), z0, 0.0)
    println(
        "  reference (H integrated): |∇| ",
        @sprintf("%.0e", g_ref),
        "  diag ",
        round.(diag(I_ref); sigdigits=4),
    )
    g_ref > 1e-5 && (println("  skipped: the reference is not at a mode"); return nothing)
    I_a, z_a, g_a = information(vcat(iA, irest), z_ref, 0.0)
    report("(a) Q held", I_a, I_ref, g_a)
    for c in strengths
        I_b, z_b, g_b = information(vcat(iA, irest, iQ), z_a, c)
        λ = eigvals(Symmetric(unvech(z_b[iQ], k)))
        report(
            @sprintf("(b) prior c=%g (%.2g N)", c, c / N),
            I_b,
            I_ref,
            g_b,
            @sprintf(" eig Q %.2g–%.2g", λ[1], λ[end]),
        )
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 || error("usage: q_prior_comparison.jl k r seed rscale")
    compare(;
        k=parse(Int, ARGS[1]),
        r=parse(Int, ARGS[2]),
        seed=parse(Int, ARGS[3]),
        rscale=parse(Float64, ARGS[4]),
    )
end
