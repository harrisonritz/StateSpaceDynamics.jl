#=============================================================================
Summaries of a transition matrix's mean coefficients for a group model
(`mean_design`, `mean_summary`, `laplace_objective`)
(docs/dev/group-priors/PLAN.md, S3).

Included after `MarginalInformation.jl`, whose dense reference
(`mi_reference_nll`) and helpers (`mi_spd`, `mi_params`) it uses: the summary's
information is checked against the ForwardDiff Hessian of that reference over
every block, with the prior's term added on `A` and the other blocks profiled
out by a Schur complement.
=============================================================================#

# A noise and a smooth kernel, or the noise alone (`smooth=false`: a prior close
# to isotropic, which keeps the summary's solves well conditioned).
function ms_kernels(d; smooth=true)
    noise = Kernel(Matrix(1.0I, d, d); name="noise")
    smooth || return KernelPrior([noise])
    near = [exp(-(i - j)^2 / 4) for i in 1:d, j in 1:d]
    return KernelPrior([noise, Kernel(near; name="smooth")])
end

# Two coefficients on `d` units: a symmetric coupling between units 1 and 2 (a
# term of two columns) and a coupling from unit 1 to unit 3.
function ms_basis(d)
    e(i) = Float64.(1:d .== i)
    left = hcat(e(1), e(2), e(3))
    right = hcat(e(2), e(1), e(1))
    return MNMeanBasis(
        left, right; coef=[1, 1, 2], names=["pair12", "from1to3"], sd=0.5, pooled=false
    )
end

# A fixed basis (C = Φ held, the latents in the kernels' coordinates) or a learned
# loading (C = Φ H), with a KernelMNPrior and a mean basis on A.
function ms_model(rng; k=3, r=k, p=7, mx=1, learned=false, latent_scale=0.0, smooth=true)
    Φ = Matrix(qr(randn(rng, p, r)).Q)[:, 1:r]
    prior = KernelMNPrior(
        ms_kernels(r; smooth),
        ms_kernels(r; smooth);
        mean_basis=ms_basis(r),
        latent_scale,
        start_rounds=3,
        weight_iters=5,
    )
    sm = GaussianStateModel(;
        A=0.6 .* Matrix(qr(randn(rng, k, k)).Q),
        Q=mi_spd(rng, k),
        b=0.1 .* randn(rng, k),
        x0=randn(rng, k),
        P0=mi_spd(rng, k),
        B=0.3 .* randn(rng, k, mx),
        A_prior=prior,
    )
    om = if learned
        ConstrainedGaussianObservationModel(; basis=Φ, H=randn(rng, r, k), R=Matrix(0.5I, p, p))
    else
        GaussianObservationModel(; C=copy(Φ), R=Matrix(0.5I, p, p), d=zeros(p), C_fixed=true)
    end
    return LinearDynamicalSystem(sm, om)
end

# Trials from a different system with the model's emission. A wide initial
# spread and enough trials keep the mode of the summary's objective interior
# (with few trials the likelihood of `P0` under a flat prior peaks at an
# indefinite matrix).
function ms_data(rng, lds; ntrials=16, tsteps=20)
    k, mx = lds.latent_dim, lds.ux_dim
    p = lds.obs_dim
    sm = lds.state_model
    truth = LinearDynamicalSystem(
        GaussianStateModel(;
            A=0.7 .* Matrix(qr(randn(rng, k, k)).Q),
            Q=mi_spd(rng, k),
            b=0.1 .* randn(rng, k),
            x0=randn(rng, k),
            P0=Matrix(3.0I, k, k),
            B=0.5 .* randn(rng, k, mx),
        ),
        GaussianObservationModel(;
            C=copy(lds.obs_model.C), R=Matrix(0.5I, p, p), d=0.2 .* randn(rng, p)
        ),
    )
    us = [randn(rng, mx, tsteps) for _ in 1:ntrials]
    ys = rand(rng, truth, fill(tsteps, ntrials); ux=us)[2]
    return ys, us
end

# The dense objective over every block: [vec A; b; vec B; vech Q; x0; vech P0].
function ms_vech(X)
    k = size(X, 1)
    return [X[i, j] for j in 1:k for i in j:k]
end
function ms_unvech(v, k)
    X = zeros(eltype(v), k, k)
    n = 0
    for j in 1:k, i in j:k
        n += 1
        X[i, j] = v[n]
        X[j, i] = v[n]
    end
    return X
end

function ms_dense_objective(params, M, Ui, Vi, ys, us; noise=false)
    k, mx = size(params.A, 1), size(params.B, 2)
    p = size(params.R, 1)
    sizes = [k * k, k, k * mx, k * (k + 1) ÷ 2, k, k * (k + 1) ÷ 2]
    noise && push!(sizes, p * (p + 1) ÷ 2)
    stops = cumsum(sizes)
    part(i, z) = z[(stops[i] - sizes[i] + 1):stops[i]]
    vs = [zeros(0, size(y, 2)) for y in ys]
    function f(z)
        A = reshape(part(1, z), k, k)
        moved = merge(
            params,
            (;
                A,
                b=part(2, z),
                B=reshape(part(3, z), k, mx),
                Q=ms_unvech(part(4, z), k),
                x0=part(5, z),
                P0=ms_unvech(part(6, z), k),
            ),
        )
        noise && (moved = merge(moved, (; R=ms_unvech(part(7, z), p))))
        D = A - M
        return mi_reference_nll(moved, ys, us, vs, zeros(0, length(ys))) +
               dot(D, Ui * D * Vi) / 2
    end
    z = vcat(
        vec(params.A),
        params.b,
        vec(params.B),
        ms_vech(params.Q),
        params.x0,
        ms_vech(params.P0),
    )
    noise && (z = vcat(z, ms_vech(params.R)))
    return f, z
end

@testset "mean summaries: the design and the preconditioner" begin
    rng = StableRNG(61)
    lds = ms_model(rng)
    ys, us = ms_data(rng, lds)
    fit!(lds, ys; ux=us, max_iter=3, progress=false)
    kp = lds.state_model.A_prior
    k = lds.latent_dim
    (; F, names) = mean_design(kp)
    @test names == ["m", "pair12", "from1to3"]
    @test size(F) == (k * k, 3)
    @test reshape(F[:, 1], k, k) == Matrix(1.0I, k, k)
    @test reshape(F[:, 2], k, k) ≈ [0 1 0; 1 0 0; 0 0 0]
    @test reshape(F[:, 3], k, k) ≈ [0 0 0; 0 0 0; 1 0 0]
    # the prior's own mean is F times its centre
    @test reshape(F * SSD._mean_centre(kp), k, k) ≈ SSD._mn_mean(kp)

    zero_only = KernelMNPrior(ms_kernels(k), ms_kernels(k); mean=:zero)
    @test_throws ArgumentError mean_design(zero_only)

    # the preconditioner inverts the complete-data precision exactly
    cache = information_cache(lds, ys; ux=us)
    U, V = SSD._mn_covariances(kp)
    p = SSD._MeanPrior(F, U, V, SSD._mean_centre(kp))
    P = SSD._complete_precision(cache, p)
    θ = SSD._parameter_values(cache)
    v = map(x -> randn(rng, size(x)...), θ)
    v = merge(v, (Q=SSD._sym_part(v.Q), P0=SSD._sym_part(v.P0)))
    x = SSD._precondition(P, v)
    back = SSD._precision_apply(P, x)
    for b in keys(v)
        @test back[b] ≈ v[b] rtol = 1e-9
    end
    # against the dense precision of [A b B]: Szz ⊗ Ω, plus Π on A
    m = size(θ.B, 2)
    width = k * (k + 1 + m)
    dense = kron(P.Szz, P.Ω)
    dense[1:(k * k), 1:(k * k)] .+= kron(p.Vi, p.Ui)
    W = SSD._stack_W(v)
    @test vec(SSD._stack_W(x)) ≈ dense \ vec(W) rtol = 1e-9
    @test size(dense) == (width, width)

    # initial inputs (B0): the preconditioner, and an ECM step that lowers f
    lds0 = mi_model(rng; q0=2, my=0)
    k0 = lds0.latent_dim
    tsteps = fill(15, 12)
    us0, _, u0 = mi_inputs(rng, lds0, tsteps)
    ys0 = rand(rng, lds0, tsteps; ux=us0, ux0=u0)[2]
    lds0.state_model.A .+= 0.1 .* randn(rng, k0, k0)
    cache0 = information_cache(lds0, ys0; ux=us0, ux0=u0)
    p0 = SSD._MeanPrior(
        reshape(vec(Matrix(1.0I, k0, k0)), :, 1), mi_spd(rng, k0), mi_spd(rng, k0), [0.3]
    )
    P0 = SSD._complete_precision(cache0, p0)
    θ0 = SSD._parameter_values(cache0)
    @test haskey(θ0, :B0) && !haskey(θ0, :x0)
    v0 = map(x -> randn(rng, size(x)...), θ0)
    v0 = merge(v0, (Q=SSD._sym_part(v0.Q), P0=SSD._sym_part(v0.P0)))
    back0 = SSD._precision_apply(P0, SSD._precondition(P0, v0))
    for b in keys(v0)
        @test back0[b] ≈ v0[b] rtol = 1e-9
    end
    f0 = SSD._mean_objective(cache0, p0)
    stepped = SSD._recache(cache0, SSD._mean_em_step(cache0, p0))
    @test SSD._mean_objective(stepped, p0) < f0

    #= P0 profiled: its ECM update is the scatter of the first states about the
    initial mean as updated, or as it is when that mean is held, and the step
    does not raise f either way. =#
    s0 = SSD._total_moments(cache0)
    F0, U0, V0 = p0.F, inv(p0.Ui), inv(p0.Vi)
    for (nuisance, moved) in (((:b, :B, :Q, :B0, :P0), true), ((:b, :B, :Q, :P0), false))
        pp = SSD._MeanPrior(F0, U0, V0, [0.3]; nuisance)
        θn = SSD._mean_em_step(cache0, pp)
        S0 = if moved
            shift = s0.r1u * pinv(cache0.data.ux0 * cache0.data.ux0')
            @test θn.B0 ≈ θ0.B0 .+ shift
            s0.S0 .- shift * s0.r1u'
        else
            @test θn.B0 == θ0.B0
            s0.S0
        end
        @test θn.P0 ≈ (S0 .+ S0') ./ (2s0.n)
        @test SSD._mean_objective(SSD._recache(cache0, θn), pp) <= f0
    end
    # the same with an initial mean x0 held
    px = SSD._MeanPrior(F, U, V, SSD._mean_centre(kp); nuisance=(:b, :B, :Q, :P0))
    sx = SSD._total_moments(cache)
    θx = SSD._mean_em_step(cache, px)
    @test θx.x0 == θ.x0
    @test θx.P0 ≈ (sx.S0 .+ sx.S0') ./ (2sx.n)
    fx = SSD._mean_objective(cache, px)
    @test SSD._mean_objective(SSD._recache(cache, θx), px) <= fx
end

@testset "mean summaries: against a dense Laplace" begin
    rng = StableRNG(62)
    lds = ms_model(rng)
    ys, us = ms_data(rng, lds)
    fit!(lds, ys; ux=us, max_iter=3, progress=false)
    kp = lds.state_model.A_prior
    k = lds.latent_dim
    # every block profiled, P0 included (the default holds P0)
    ms = mean_summary(
        lds, ys; ux=us, nuisance=(:b, :B, :Q, :x0, :P0), polish=30, gtol=1e-9, rtol=1e-10
    )
    @test ms.diagnostics.held == [:R]
    @test ms.parameters.Q != lds.state_model.Q && !haskey(ms.parameters, :R)
    @test ms.diagnostics.converged
    @test ms.diagnostics.status in (:converged, :floor)
    @test !any(ms.diagnostics.cg_breakdown)
    @test ms.diagnostics.hvps >= sum(ms.diagnostics.cg_iterations)
    @test ms.names == ["m", "pair12", "from1to3"]
    @test ms.theta == SSD._mean_centre(kp)
    @test last(ms.diagnostics.polish).gradient < 1e-6
    @test all(<=(1e-10), ms.diagnostics.cg_residuals)
    # the defaults hold P0 and converge
    defaults = @test_logs mean_summary(lds, ys; ux=us)
    @test defaults.diagnostics.held == [:P0]
    @test defaults.diagnostics.converged
    @test haskey(defaults.parameters, :R)
    # too few Newton steps: not converged, with a warning
    short = @test_logs (:warn, r"did not converge") mean_summary(
        lds, ys; ux=us, em=0, polish=1, gtol=1e-12
    )
    @test !short.diagnostics.converged
    @test short.diagnostics.status === :steps

    (; F) = mean_design(kp)
    U, V = SSD._mn_covariances(kp)
    Ui, Vi = inv(U), inv(V)
    M = reshape(F * ms.theta, k, k)
    params = merge(mi_params(lds), ms.parameters, (; D=zeros(lds.obs_dim, 0)))
    f, z = ms_dense_objective(params, M, Ui, Vi, ys, us)
    # the polished point is the mode
    g = ForwardDiff.gradient(f, z)
    @test norm(g) < 1e-5 * (1 + norm(z))
    @test f(z) ≈ ms.objective rtol = 1e-10
    # the information: Π F against the Schur complement of the dense Hessian
    H = ForwardDiff.hessian(f, z)
    a = 1:(k * k)
    rest = (k * k + 1):length(z)
    S = H[a, a] - H[a, rest] * (H[rest, rest] \ H[rest, a])
    Π = kron(Vi, Ui)
    ΠF = Π * F
    information = F' * ΠF - ΠF' * (S \ ΠF)
    @test ms.information ≈ (information + information') / 2 rtol = 1e-5
    @test ms.score ≈ ΠF' * vec(ms.Ahat - M) rtol = 1e-8
    @test ms.natural ≈ ms.information * ms.theta + ms.score
    @test isempty(ms.diagnostics.negative)
    @test ms.eigenvalues ≈ eigvals(ms.Ahat)

    # The noise covariance profiled with every other block: the Schur complement
    # over R's free entries too, without a prior on R and with the default one
    # (1 % of the observations, centred at the fit's R). The polished R is not
    # the fit's.
    every_r = (:b, :B, :Q, :x0, :P0, :R)
    R0 = Matrix(lds.obs_model.R)
    p_obs = lds.obs_dim
    for strength in (0.0, 0.01)
        msr = mean_summary(
            lds,
            ys;
            ux=us,
            nuisance=every_r,
            noise_strength=strength,
            polish=40,
            gtol=1e-9,
            rtol=1e-10,
        )
        count = strength * sum(size(y, 2) for y in ys)
        @test msr.diagnostics.noise_count == count
        @test isempty(msr.diagnostics.held) && msr.diagnostics.converged
        @test haskey(msr.diagnostics.conditioning, :R)
        @test msr.parameters.R != R0 && isposdef(Symmetric(msr.parameters.R))
        params_r = merge(mi_params(lds), msr.parameters, (; D=zeros(p_obs, 0)))
        f0, zr = ms_dense_objective(params_r, M, Ui, Vi, ys, us; noise=true)
        function fr(z)
            R = ms_unvech(z[(end - p_obs * (p_obs + 1) ÷ 2 + 1):end], p_obs)
            return f0(z) + count / 2 * (logdet(R) + tr(R \ R0))
        end
        gr = ForwardDiff.gradient(fr, zr)
        @test norm(gr) < 1e-5 * (1 + norm(zr))
        @test fr(zr) ≈ msr.objective rtol = 1e-10
        Hr = ForwardDiff.hessian(fr, zr)
        rest_r = (k * k + 1):length(zr)
        Sr = Hr[a, a] - Hr[a, rest_r] * (Hr[rest_r, rest_r] \ Hr[rest_r, a])
        information_r = F' * ΠF - ΠF' * (Sr \ ΠF)
        @test msr.information ≈ (information_r + information_r') / 2 rtol = 1e-5
        # Profiling R takes information away.
        @test tr(msr.information) < tr(ms.information)
        @test laplace_objective(
            information_cache(lds, ys; ux=us),
            F,
            U,
            V,
            ms.theta;
            nuisance=every_r,
            noise_strength=strength,
            polish=40,
            gtol=1e-9,
        ) ≈ msr.objective rtol = 1e-8
    end
    # A stronger prior holds R nearer its centre; a centre of another size or
    # one that is not positive definite is refused.
    near(strength) =
        norm(mean_summary(lds, ys; ux=us, noise_strength=strength).parameters.R - R0)
    @test near(1.0) < near(0.01)
    @test mean_summary(lds, ys; ux=us).diagnostics.noise_count ≈
        0.1 * sum(size(y, 2) for y in ys)
    @test_throws DimensionMismatch mean_summary(lds, ys; ux=us, noise_centre=zeros(2, 2))
    @test_throws ArgumentError mean_summary(lds, ys; ux=us, noise_centre=-R0)
    @test_throws ArgumentError mean_summary(lds, ys; ux=us, noise_strength=-1)

    # P0 and x0 held at the cache's values: the Schur complement without them
    held = mean_summary(
        lds, ys; ux=us, nuisance=(:b, :B, :Q), polish=30, gtol=1e-9, rtol=1e-10
    )
    @test held.diagnostics.held == [:x0, :P0, :R]
    @test held.parameters.P0 == lds.state_model.P0
    @test held.parameters.x0 == lds.state_model.x0
    params_h = merge(mi_params(lds), held.parameters, (; D=zeros(lds.obs_dim, 0)))
    fh, zh = ms_dense_objective(params_h, M, Ui, Vi, ys, us)
    free = 1:(length(zh) - k - k * (k + 1) ÷ 2)       # all but x0 and vech P0
    gh = ForwardDiff.gradient(fh, zh)
    @test norm(gh[free]) < 1e-5 * (1 + norm(zh))
    Hh = ForwardDiff.hessian(fh, zh)[free, free]
    rest_h = (k * k + 1):length(free)
    Sh = Hh[a, a] - Hh[a, rest_h] * (Hh[rest_h, rest_h] \ Hh[rest_h, a])
    information_h = F' * ΠF - ΠF' * (Sh \ ΠF)
    @test held.information ≈ (information_h + information_h') / 2 rtol = 1e-5
    @test_throws ArgumentError mean_summary(lds, ys; ux=us, nuisance=(:B, :Q))

    # the quadratic stands in for the profiled objective near the centre
    cache = information_cache(lds, ys; ux=us)
    every = (:b, :B, :Q, :x0, :P0)
    base = laplace_objective(cache, F, U, V, ms.theta; nuisance=every, polish=30, gtol=1e-9)
    @test base ≈ ms.objective rtol = 1e-8
    for scale in (1e-2, 5e-3)
        Δ = scale .* randn(rng, length(ms.theta))
        moved = laplace_objective(
            cache, F, U, V, ms.theta .+ Δ; nuisance=every, polish=30, gtol=1e-9
        )
        predicted = -(dot(ms.score, Δ) - dot(Δ, ms.information * Δ) / 2)
        @test moved - base ≈ predicted rtol = 0.02 atol = 1e-6
    end
end

# Rescale the latents to a unit second moment (as a moment gauge would), so the
# blocks' curvatures are of one order.
function ms_normalize!(lds, ys, us)
    xs, Ps = smooth(lds, ys; ux=us)
    N = sum(size(x, 2) for x in xs)
    M = sum(x * x' + dropdims(sum(P; dims=3); dims=3) for (x, P) in zip(xs, Ps)) / N
    E = eigen(Symmetric(M))
    transform_latents!(lds, E.vectors * Diagonal(1 ./ sqrt.(E.values)) * E.vectors')
    return lds
end

@testset "mean summaries: gauge invariance with a learned loading" begin
    rng = StableRNG(63)
    lds = ms_model(rng; k=3, r=4, p=8, learned=true, smooth=false)
    ys, us = ms_data(rng, lds)
    fit!(lds, ys; ux=us, max_iter=40, progress=false)
    ms_normalize!(lds, ys, us)
    # (a stronger prior on R than the default: with these few trials a profiled
    # Q heads for singularity otherwise)
    options = (; ux=us, polish=40, gtol=1e-8, rtol=1e-9, noise_strength=0.1)
    before = mean_summary(lds, ys; options...)
    @test all(<=(1e-9), before.diagnostics.cg_residuals)
    T = randn(rng, 3, 3) + 2I
    transform_latents!(lds, T)
    after = mean_summary(lds, ys; options...)
    @test after.theta ≈ before.theta
    @test after.score ≈ before.score rtol = 1e-5 atol = 1e-8
    @test after.information ≈ before.information rtol = 1e-5
    @test after.natural ≈ before.natural rtol = 1e-5
    @test after.objective ≈ before.objective rtol = 1e-8
    @test sort(abs.(after.eigenvalues)) ≈ sort(abs.(before.eigenvalues)) rtol = 1e-5

    # the coefficients' own priors (sd, τ) do not enter
    mb = lds.state_model.A_prior.mean_basis
    mb.sd .*= 3
    mb.tau .*= 2
    again = mean_summary(lds, ys; options...)
    @test again.information == after.information
    @test again.score == after.score
end

#= Latents the emission does not see. With more latents than the emission's
rank, the default holds `Q` (under a flat prior the objective has no mode in
it) and naming `:Q` is refused. An emission of full rank that barely sees a
latent (a long fit with a latent ridge) can leave the objective without a mode
too: the polish follows `Q` towards singularity, stops, and the summary says
so; with `Q` held the mode is interior. =#
@testset "mean summaries: latents the emission does not see" begin
    rng = StableRNG(63)
    lds = ms_model(rng; k=4, r=3, p=8, learned=true, smooth=false, latent_scale=0.5)
    ys, us = ms_data(rng, lds)
    fit!(lds, ys; ux=us, max_iter=20, progress=false)
    ms_normalize!(lds, ys, us)
    cache = information_cache(lds, ys; ux=us)
    @test SSD._emission_rank(cache) == 3
    ms = @test_logs mean_summary(lds, ys; ux=us)
    @test ms.diagnostics.held == [:Q, :P0]
    @test ms.diagnostics.converged
    @test ms.parameters.Q == lds.state_model.Q
    @test_throws ArgumentError mean_summary(lds, ys; ux=us, nuisance=(:b, :B, :Q, :x0))
    (; F) = mean_design(lds.state_model.A_prior)
    U, V = SSD._mn_covariances(lds.state_model.A_prior)
    @test laplace_objective(cache, F, U, V, ms.theta) ≈ ms.objective rtol = 1e-8

    rng = StableRNG(63)
    full = ms_model(rng; k=4, r=4, p=8, learned=true, smooth=false, latent_scale=0.5)
    ys, us = ms_data(rng, full)
    fit!(full, ys; ux=us, max_iter=200, progress=false)
    ms_normalize!(full, ys, us)
    @test SSD._emission_rank(information_cache(full, ys; ux=us)) == 4
    stuck = @test_logs (:warn, r"heading for singularity") match_mode = :any mean_summary(
        full, ys; ux=us
    )
    @test !stuck.diagnostics.converged
    @test stuck.diagnostics.status === :boundary
    @test occursin("not converged", sprint(show, stuck))
    held = @test_logs mean_summary(full, ys; ux=us, nuisance=(:b, :B, :x0, :R))
    @test held.diagnostics.converged
    @test held.diagnostics.held == [:Q, :P0]
    @test mean_summary(full, ys; ux=us, nuisance=(:b, :B, :x0)).diagnostics.held ==
        [:Q, :P0, :R]
end

@testset "mean summaries: the projection and what is refused" begin
    I_psd, a_psd, negative = SSD._psd_project([2.0 0.0; 0.0 -1.0], [1.0, 3.0])
    @test I_psd ≈ [2.0 0.0; 0.0 0.0]
    @test a_psd ≈ [1.0, 0.0]
    @test negative ≈ [-1.0]
    I_same, a_same, none = SSD._psd_project([2.0 0.5; 0.5 1.0], [1.0, 3.0])
    @test I_same ≈ [2.0 0.5; 0.5 1.0]
    @test a_same == [1.0, 3.0]
    @test isempty(none)

    rng = StableRNG(64)
    lds = ms_model(rng)
    ys, us = ms_data(rng, lds; ntrials=2, tsteps=10)
    # no prior on A
    plain = LinearDynamicalSystem(
        GaussianStateModel(;
            A=Matrix(0.5I, 3, 3),
            Q=Matrix(1.0I, 3, 3),
            b=zeros(3),
            x0=zeros(3),
            P0=Matrix(1.0I, 3, 3),
            B=zeros(3, 1),
        ),
        GaussianObservationModel(; C=randn(rng, 7, 3), R=Matrix(1.0I, 7, 7), d=zeros(7)),
    )
    @test_throws ArgumentError mean_summary(plain, ys; ux=us)
    # a kernel prior on B
    lds.state_model.B_prior = KernelInputPrior([ms_kernels(3)], [[1]])
    @test_throws ArgumentError mean_summary(lds, ys; ux=us)
end
