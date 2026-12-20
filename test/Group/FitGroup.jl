#=============================================================================
The group solver and the calibration of the summaries (`fit_group`,
`group_contrast`, `calibrate_summaries`; docs/dev/group-priors/PLAN.md, S4, V1).

Subjects are synthetic Gaussian summaries, so the model is exactly the one the
solver assumes and a brute-force restricted likelihood is the reference.
=============================================================================#

fg_spd(rng, d; scale=1.0) = (A = randn(rng, d, d); Symmetric(scale * (A * A' / d + 0.5I)))

# `S` subjects: `θ_s ~ N(X_s γ, Ω)`, each observed as `θ̂_s ~ N(θ_s, I_s⁻¹)`.
function fg_subjects(
    rng, S, d; gamma=zeros(d), Omega=Matrix(1.0I, d, d), X=nothing, info=5.0
)
    names = ["c$j" for j in 1:d]
    L = cholesky(Symmetric(Omega + 1e-14I)).L
    out = NamedTuple[]
    for s in 1:S
        Xs = X === nothing ? Matrix(1.0I, d, d) : X[s]
        theta = Xs * gamma + L * randn(rng, d)
        Is = fg_spd(rng, d; scale=info)
        est = theta + cholesky(inv(Is)).L * randn(rng, d)
        push!(out, (; names, natural=Is * est, information=Matrix(Is)))
    end
    return out
end

# The log of the marginal likelihood of the summaries at `Ω`, `γ` integrated
# under a flat prior (`reml`) or maximised, by the textbook formulas on the
# subjects' own estimates. Equal to `fit_group`'s objective for `df = Inf`.
function fg_brute(summaries, X, Omega; reml=true)
    d = length(first(summaries).natural)
    p = size(first(X), 2)
    A, c, value = zeros(p, p), zeros(p), 0.0
    for (s, sm) in enumerate(summaries)
        Is = Symmetric(sm.information)
        est = Is \ sm.natural
        V = Symmetric(Omega + inv(Is))
        A += X[s]' * (V \ X[s])
        c += X[s]' * (V \ est)
        value += -0.5 * logdet(V) - 0.5 * dot(est, V \ est) - d / 2 * log(2pi)
        # the summary's own constant
        value += 0.5 * dot(sm.natural, est) + d / 2 * log(2pi) - 0.5 * logdet(Is)
    end
    value += 0.5 * dot(c, A \ c)
    reml && (value += p / 2 * log(2pi) - 0.5 * logdet(A))
    return value, A \ c, inv(A)
end

fg_eye(S, d) = [Matrix(1.0I, d, d) for _ in 1:S]

@testset "fit_group: the objective and γ against brute force" begin
    rng = StableRNG(1)
    S, d = 12, 3
    sums = fg_subjects(rng, S, d; gamma=[1.0, -0.5, 0.2], Omega=0.3 * Matrix(1.0I, d, d))
    for tau in (0.0, 0.4, 30.0), reml in (true, false)
        gp = fit_group(sums; df=Inf, tau, fit_tau=false, reml, intervals=false)
        value, gamma, cov = fg_brute(sums, fg_eye(S, d), tau^2 * Matrix(1.0I, d, d); reml)
        @test gp.objective ≈ value rtol = 1e-10
        @test gp.gamma ≈ gamma rtol = 1e-9
        @test gp.gamma_cov ≈ cov rtol = 1e-9
        @test gp.converged && all(gp.lambda .== 1)
        @test all(isnan, gp.tau_interval)
    end
    # A kernel and two components.
    K = [1.0 0.6; 0.6 1.0]
    comps = ["pair" => ["c1", "c2"], "single" => ["c3"]]
    gp = fit_group(
        sums;
        df=Inf,
        components=comps,
        kernels=Dict("pair" => K),
        tau=[0.5, 0.2],
        fit_tau=false,
        intervals=false,
    )
    Omega = zeros(3, 3)
    Omega[1:2, 1:2] .= 0.25 * K
    Omega[3, 3] = 0.04
    @test gp.objective ≈ fg_brute(sums, fg_eye(S, d), Omega)[1] rtol = 1e-10
    @test [c.name for c in gp.components] == ["pair", "single"]
end

@testset "fit_group: the fitted variances maximise the restricted likelihood" begin
    rng = StableRNG(2)
    S, d = 25, 2
    sums = fg_subjects(rng, S, d; gamma=[0.5, 0.0], Omega=Diagonal([0.5, 0.05]))
    comps = ["a" => [1], "b" => [2]]
    gp = fit_group(sums; df=Inf, components=comps, intervals=false, tol=1e-10)
    @test gp.converged
    @test issorted(gp.trace) || minimum(diff(gp.trace)) > -1e-8
    obj(v) = -fg_brute(sums, fg_eye(S, d), Diagonal(exp.(v)))[1]
    res = optimize(
        obj,
        log.(gp.tau .^ 2) .+ 0.3,
        NelderMead(),
        Optim.Options(; g_tol=1e-12, iterations=4000),
    )
    @test gp.objective ≈ -Optim.minimum(res) atol = 1e-6
    @test log.(gp.tau .^ 2) ≈ Optim.minimizer(res) atol = 2e-3

    # Maximum likelihood: lower variances, and what `reml=false` fits.
    ml = fit_group(sums; df=Inf, components=comps, reml=false, intervals=false, tol=1e-10)
    @test ml.tau ≈ gp.tau_ml rtol = 1e-4
    @test all(ml.tau .< gp.tau)
    @test ml.tau_ml == ml.tau
    objml(v) = -fg_brute(sums, fg_eye(S, d), Diagonal(exp.(v)); reml=false)[1]
    @test objml(log.(ml.tau .^ 2)) <= objml(log.(gp.tau .^ 2)) + 1e-8

    # The prior of the standard deviations: its stationary point.
    prior = (0.3, 4.0)
    gpp = fit_group(
        sums; df=Inf, components=comps, sd_prior=prior, intervals=false, tol=1e-10
    )
    penal(v) = obj(v) + sum(2.0 .* v .+ 4.0 * 0.09 ./ (2 .* exp.(v)))
    resp = optimize(
        penal,
        log.(gpp.tau .^ 2),
        NelderMead(),
        Optim.Options(; g_tol=1e-12, iterations=4000),
    )
    @test gpp.objective ≈ -Optim.minimum(resp) atol = 1e-6
    @test log.(gpp.tau .^ 2) ≈ Optim.minimizer(resp) atol = 2e-3
end

@testset "fit_group: no spread, and a large one" begin
    rng = StableRNG(3)
    S, d = 30, 2
    none = fg_subjects(rng, S, d; gamma=[1.0, 2.0], Omega=zeros(d, d))
    gp = fit_group(none; df=Inf)
    @test all(gp.tau_interval[:, 1] .== 0)
    @test all(gp.tau_interval[:, 2] .< 0.5)
    @test all(gp.group_share .> 0.5)
    @test gp.gamma ≈ [1.0, 2.0] atol = 0.3

    wide = fg_subjects(rng, S, d; gamma=[1.0, 2.0], Omega=400.0 * Matrix(1.0I, d, d))
    gw = fit_group(wide; df=Inf)
    @test 12 < gw.tau[1] < 30
    @test gw.tau_interval[1, 1] < gw.tau[1] < gw.tau_interval[1, 2]
    @test all(gw.group_share .< 0.02)
    own = reduce(hcat, [Symmetric(s.information) \ s.natural for s in wide])
    @test gw.subject_mean ≈ own rtol = 0.02
end

@testset "fit_group: an outlying subject" begin
    rng = StableRNG(4)
    S, d = 20, 2
    sums = fg_subjects(rng, S, d; Omega=0.1 * Matrix(1.0I, d, d), info=20.0)
    far = Symmetric(sums[7].information)
    sums[7] = (; names=sums[7].names, natural=far * [4.0, -4.0], information=Matrix(far))
    gauss = fit_group(sums; df=Inf, intervals=false)
    t4 = fit_group(sums; df=4, intervals=false)
    @test t4.converged
    @test argmin(t4.lambda) == 7
    @test t4.lambda[7] < 0.3 * minimum(t4.lambda[setdiff(1:S, 7)])
    @test t4.tau[1] < gauss.tau[1]
    @test norm(t4.gamma) < norm(gauss.gamma)
    @test maximum(abs, t4.loo_z[:, 7]) > 4
    @test argmax(vec(maximum(abs, t4.loo_z; dims=1))) == 7
    @test minimum(diff(t4.trace)) > -1e-8
    # The outlier is shrunk less than under the Gaussian.
    @test t4.group_share[1, 7] < gauss.group_share[1, 7]
end

@testset "fit_group: the Student-t objective is a lower bound" begin
    # One coefficient, γ maximised: the exact marginal by quadrature over λ.
    rng = StableRNG(5)
    S = 15
    sums = fg_subjects(rng, S, 1; gamma=[0.3], Omega=fill(0.4, 1, 1), info=3.0)
    gp = fit_group(sums; df=3, reml=false, intervals=false)
    grid = range(-12, 6; length=4001)
    exact = 0.0
    for sm in sums
        Is = sm.information[1]
        est = sm.natural[1] / Is
        dens = [
            pdf(Normal(gp.gamma[1], sqrt(gp.tau[1]^2 / exp(l) + 1 / Is)), est) *
            pdf(Gamma(1.5, 1 / 1.5), exp(l)) *
            exp(l) for l in grid
        ]
        exact += log(sum(dens) * step(grid))
        exact += 0.5 * sm.natural[1] * est + 0.5 * log(2pi) - 0.5 * log(Is)
    end
    @test gp.objective <= exact + 1e-8
    # The gap is the dependence of θ_s and λ_s that the factorised posterior drops.
    @test gp.objective > exact - 0.15 * S
end

@testset "fit_group: covariates and contrasts" begin
    rng = StableRNG(6)
    S, d = 40, 2
    x = hcat(ones(S), randn(rng, S))
    Gamma0 = [1.0 0.8; -1.0 0.0]                  # d × q
    blocks = [kron(x[s:s, :], Matrix(1.0I, d, d)) for s in 1:S]
    sums = fg_subjects(
        rng, S, d; gamma=vec(Gamma0), Omega=0.05 * Matrix(1.0I, d, d), X=blocks, info=30.0
    )
    gp = fit_group(sums, x; df=Inf, covariates=["mean", "age"], intervals=false)
    @test gp.gamma_names == ["c1:mean", "c2:mean", "c1:age", "c2:age"]
    @test gp.gamma ≈ vec(Gamma0) atol = 0.2
    _, gamma, cov = fg_brute(sums, blocks, gp.tau[1]^2 * Matrix(1.0I, d, d))
    @test gp.gamma ≈ gamma rtol = 1e-8
    @test gp.gamma_cov ≈ cov rtol = 1e-8
    # The same design given as blocks.
    gb = fit_group(sums, blocks; df=Inf, intervals=false)
    @test gb.gamma ≈ gp.gamma rtol = 1e-10
    @test gb.gamma_names == ["gamma$j" for j in 1:4]

    con = group_contrast(gp, [0, 0, 1, 0])
    @test con.estimate[1] == gp.gamma[3]
    @test con.se[1] ≈ sqrt(gp.gamma_cov[3, 3])
    @test con.z[1] > 4
    both = group_contrast(gp, [0 0 1 0; 0 0 0 1])
    @test both.covariance ≈ gp.gamma_cov[3:4, 3:4]
    @test_throws DimensionMismatch group_contrast(gp, [1, 0])
    # Too few subjects for the design.
    @test_throws ArgumentError fit_group(sums[1:1], x[1:1, :]; df=Inf)
end

@testset "fit_group: the subjects' posteriors and the refit priors" begin
    rng = StableRNG(7)
    S, d = 10, 2
    sums = fg_subjects(rng, S, d; gamma=[1.0, -1.0], Omega=0.2 * Matrix(1.0I, d, d))
    gp = fit_group(sums; df=Inf, intervals=false)
    Omega = gp.tau[1]^2 * Matrix(1.0I, d, d)
    for s in (1, 6)
        Is = Symmetric(sums[s].information)
        # Given γ, a conjugate update; γ's uncertainty added through it.
        prec = inv(Omega) + Is
        B = prec \ inv(Omega)
        @test gp.subject_mean[:, s] ≈ prec \ (sums[s].natural + Omega \ gp.gamma) rtol =
            1e-8
        @test gp.subject_cov[:, :, s] ≈ inv(prec) + B * gp.gamma_cov * B' rtol = 1e-8
        # The refit prior: γ from the other subjects at the fitted variance.
        rest = fit_group(
            sums[setdiff(1:S, s)]; df=Inf, tau=gp.tau, fit_tau=false, intervals=false
        )
        @test gp.refit_mean[:, s] ≈ rest.gamma rtol = 1e-8
        @test gp.refit_cov[:, :, s] ≈ Omega + rest.gamma_cov rtol = 1e-8
        own = Is \ sums[s].natural
        scale = sqrt.(diag(Omega + rest.gamma_cov + inv(Is)))
        @test gp.loo_z[:, s] ≈ (own - rest.gamma) ./ scale rtol = 1e-8
    end
    # With scales, the refit prior is wider for an atypical subject.
    t4 = fit_group(sums; df=4, intervals=false)
    s = argmin(t4.lambda)
    @test tr(t4.refit_cov[:, :, s]) > tr(t4.refit_cov[:, :, argmax(t4.lambda)])
    # Two subjects: without one, the other still gives γ; one alone has no rest.
    two = fit_group(sums[1:2]; df=Inf, tau=0.3, fit_tau=false, intervals=false)
    @test all(isfinite, two.refit_mean)
    one = fit_group(sums[1:1]; df=Inf, tau=0.3, fit_tau=false, intervals=false)
    @test all(isnan, one.refit_mean) && all(isnan, one.loo_z)
end

@testset "fit_group: singular and indefinite information" begin
    rng = StableRNG(8)
    S, d = 16, 3
    sums = fg_subjects(rng, S, d; gamma=[1.0, 0.0, -1.0], Omega=0.2 * Matrix(1.0I, d, d))
    # Subject 2 does not see the third coefficient.
    P = Diagonal([1.0, 1.0, 0.0])
    sums[2] = (;
        names=sums[2].names,
        natural=P * sums[2].natural,
        information=P * sums[2].information * P,
    )
    # Subject 3 has a negative direction.
    v = normalize([1.0, 1.0, 1.0])
    bad = sums[3].information - (dot(v, sums[3].information, v) + 0.5) * v * v'
    sums[3] = (; names=sums[3].names, natural=sums[3].natural, information=bad)
    gp = fit_group(sums; df=Inf, intervals=false)
    @test gp.converged
    @test gp.projected[3] == 1 && sum(gp.projected) == 1
    @test all(isnan, gp.loo_z[:, 2]) && all(isnan, gp.loo_z[:, 3])
    @test all(isfinite, gp.loo_z[:, 1])
    @test all(isfinite, gp.subject_mean) && all(isfinite, gp.refit_mean)
    # The unseen coefficient is the group's prediction.
    @test gp.subject_mean[3, 2] ≈ gp.gamma[3] atol = 0.3
    @test gp.subject_cov[3, 3, 2] ≈ gp.tau[1]^2 + gp.gamma_cov[3, 3] rtol = 0.2
    for s in 1:S
        @test isposdef(Symmetric(gp.subject_cov[:, :, s]))
    end
end

@testset "fit_group: names, scales and refusals" begin
    rng = StableRNG(9)
    S, d = 8, 3
    sums = fg_subjects(rng, S, d; gamma=[1.0, 0.0, -1.0], Omega=0.2 * Matrix(1.0I, d, d))
    gp = fit_group(sums; df=4, intervals=false)
    # A subject with its coefficients in another order.
    perm = [3, 1, 2]
    moved = copy(sums)
    moved[4] = (;
        names=sums[4].names[perm],
        natural=sums[4].natural[perm],
        information=sums[4].information[perm, perm],
    )
    gm = fit_group(moved; df=4, intervals=false)
    @test gm.gamma ≈ gp.gamma rtol = 1e-10
    @test gm.tau ≈ gp.tau rtol = 1e-10
    other = copy(sums)
    other[2] = (;
        names=["c1", "c2", "x"], natural=sums[2].natural, information=sums[2].information
    )
    @test_throws ArgumentError fit_group(other)
    @test_throws ArgumentError fit_group(sums; components=["a" => [1, 2]])
    @test_throws ArgumentError fit_group(sums; components=["a" => [1, 2], "b" => [2, 3]])
    @test_throws ArgumentError fit_group(sums; components=["a" => ["c1", "zz"]])
    @test_throws ArgumentError fit_group(sums; tau=0.0, fit_tau=false, df=4)
    @test_throws ArgumentError fit_group(NamedTuple[])
    @test occursin("8 subjects", sprint(show, gp))

    # The calibration scales both natural parameters.
    kappa = [2.0, 2.0, 0.5]
    scaled = [
        (;
            names=s.names,
            natural=(s.information ./ sqrt.(kappa) ./ sqrt.(kappa)') *
                    (Symmetric(s.information) \ s.natural),
            information=s.information ./ sqrt.(kappa) ./ sqrt.(kappa)',
        ) for s in sums
    ]
    a = fit_group(sums; df=4, info_scale=kappa, intervals=false)
    b = fit_group(scaled; df=4, intervals=false)
    @test a.gamma ≈ b.gamma rtol = 1e-10
    @test a.tau ≈ b.tau rtol = 1e-10
    @test a.settings.info_scale == kappa
    per = fit_group(
        sums;
        df=4,
        components=["ab" => [1, 2], "c" => [3]],
        info_scale=[2.0, 0.5],
        intervals=false,
    )
    @test per.settings.info_scale == kappa
    @test fit_group(sums; df=4, info_scale=2.0, intervals=false).settings.info_scale ==
        fill(2.0, 3)
    @test_throws DimensionMismatch fit_group(sums; info_scale=[1.0, 2.0])
    @test_throws ArgumentError fit_group(sums; info_scale=-1.0)

    # A mean summary that did not converge is refused unless allowed.
    function summary(converged)
        return SSD.MeanSummary{Float64}(
            sums[1].names,
            zeros(d),
            zeros(d),
            sums[1].information,
            sums[1].natural,
            zeros(1, 1),
            (;),
            0.0,
            ComplexF64[],
            (; converged, polish=[(; gradient=0.0)]),
        )
    end
    mixed = Any[summary(true), summary(false), sums[3:end]...]
    @test_throws ArgumentError fit_group(mixed; intervals=false)
    @test fit_group(mixed; intervals=false, allow_unconverged=true).converged
end

@testset "fit_group: coverage of the intervals" begin
    rng = StableRNG(10)
    S, tau, reps = 20, 0.5, 120
    hit_tau, hit_gamma = 0, 0
    for _ in 1:reps
        sums = fg_subjects(rng, S, 1; gamma=[1.0], Omega=fill(tau^2, 1, 1), info=8.0)
        gp = @test_logs fit_group(sums; df=Inf)
        hit_tau += gp.tau_interval[1, 1] <= tau <= gp.tau_interval[1, 2]
        hit_gamma += abs(gp.gamma[1] - 1.0) <= 1.96 * sqrt(gp.gamma_cov[1, 1])
    end
    # Nominal 95 %; γ's interval ignores the variance's uncertainty.
    @test 0.88 <= hit_tau / reps <= 0.995
    @test 0.85 <= hit_gamma / reps <= 0.995
end

@testset "calibrate_summaries" begin
    rng = StableRNG(11)
    S, d = 60, 3
    names = ["c$j" for j in 1:d]
    function halves(inflate; hide=false)
        A, B = NamedTuple[], NamedTuple[]
        for s in 1:S
            theta = randn(rng, d)
            for out in (A, B)
                Is = fg_spd(rng, d; scale=6.0)
                est = theta + cholesky(inv(Is)).L * randn(rng, d)
                claimed = Matrix(inflate * Is)
                natural = claimed * est
                if hide && s == 1
                    P = Diagonal([1.0, 1.0, 0.0])
                    claimed, natural = P * claimed * P, P * natural
                end
                push!(out, (; names, natural, information=claimed))
            end
        end
        return A, B
    end
    A, B = halves(1.0)
    cal = calibrate_summaries(A, B)
    @test cal.names == ["all"] && cal.subjects == S
    @test all(cal.dof .== d)
    @test 0.8 < cal.kappa[1] < 1.2
    A2, B2 = halves(2.0)
    groups = ["ab" => ["c1", "c2"], "c" => ["c3"]]
    cal2 = calibrate_summaries(A2, B2; groups)
    @test all(1.5 .< cal2.kappa .< 2.6)
    @test size(cal2.statistic) == (2, S)
    # A direction one half does not see leaves the statistic.
    A3, B3 = halves(1.0; hide=true)
    cal3 = calibrate_summaries(A3, B3; groups)
    @test cal3.dof[:, 1] == [2, 0]
    @test all(cal3.dof[:, 2:end] .== [2, 1])
    @test 0.7 < cal3.kappa[2] < 1.3
    @test_throws DimensionMismatch calibrate_summaries(A, B[1:3])
    # Scaled by κ, the halves are calibrated.
    k = cal2.kappa[1]
    rescale(h) =
        [(; names, natural=s.natural ./ k, information=s.information ./ k) for s in h]
    @test calibrate_summaries(rescale(A2), rescale(B2)).kappa[1] ≈
        calibrate_summaries(A2, B2).kappa[1] / k rtol = 1e-8
end

@testset "fit_group: regressions from the review of the solver" begin
    rng = StableRNG(12)
    S, d = 30, 2
    sums = fg_subjects(rng, S, d; gamma=[3.0, -2.0], Omega=0.25 * Matrix(1.0I, d, d))
    # The calibration leaves the subjects' estimates, and so γ's scale, alone.
    base = fit_group(sums; df=Inf, intervals=false)
    for kappa in (4.0, 0.25, [4.0, 0.5])
        gp = fit_group(sums; df=Inf, info_scale=kappa, intervals=false)
        @test gp.gamma ≈ base.gamma atol = 0.15
        wide = fit_group(
            sums; df=Inf, info_scale=kappa, tau=1e4, fit_tau=false, intervals=false
        )
        own = reduce(hcat, [Symmetric(s.information) \ s.natural for s in sums])
        @test wide.subject_mean ≈ own rtol = 1e-6
    end
    @test fit_group(sums; df=Inf, info_scale=4.0, intervals=false).gamma_cov[1, 1] >
        base.gamma_cov[1, 1]

    # Plain steps do not lower the objective with Student-t scales.
    for (dd, SS, df, reml) in
        ((20, 12, 4.0, false), (20, 30, 1.0, false), (40, 30, 4.0, true))
        many = fg_subjects(rng, SS, dd; info=1000.0)
        gp = fit_group(many; df, reml, intervals=false, sd_prior=(0.5, 2.0))
        @test gp.converged
        @test minimum(diff(gp.trace)) > -1e-7 * abs(last(gp.trace))
        comps = SSD._group_components(Float64, nothing, nothing, ["c$j" for j in 1:dd])
        _, r, info, _ = SSD._group_inputs(Float64, many, true)
        prob = SSD._GroupProblem{Float64}(
            r,
            info,
            [Matrix(1.0I, dd, dd) for _ in 1:SS],
            comps,
            [Matrix(1.0I, dd, dd)],
            df,
            (0.5, 2.0),
            reml,
        )
        t2, lam, values = [1e-3], ones(SS), Float64[]
        for _ in 1:40
            t2, lam, value, _ = SSD._group_step(prob, t2, lam, trues(1), 1e-13)
            push!(values, value)
        end
        @test minimum(diff(values)) > -1e-7 * abs(last(values))
    end

    # The start does not decide which variances end at zero.
    for trial in 1:25
        few = fg_subjects(rng, 5, 4; Omega=Diagonal([0.3, 0.3, 0.0, 0.0]), info=4.0)
        comps = ["a" => [1, 2], "b" => [3, 4]]
        gp = fit_group(few; df=Inf, components=comps, intervals=false)
        far = fit_group(few; df=Inf, components=comps, tau=30.0, intervals=false)
        @test far.objective ≈ gp.objective atol = 1e-5
        low = fit_group(few; df=Inf, components=comps, tau=1e-4, intervals=false)
        @test low.objective ≈ gp.objective atol = 1e-5
        obj(v) = -fg_brute(few, fg_eye(5, 4), Diagonal(repeat(exp.(v); inner=2)))[1]
        res = optimize(obj, [-1.0, -1.0], NelderMead(), Optim.Options(; iterations=3000))
        @test gp.objective >= -Optim.minimum(res) - 1e-5
    end

    # A covariate in large units still gives refit priors.
    x = hcat(ones(S), 1e5 .* randn(rng, S))
    big = fit_group(sums, x; df=Inf, intervals=false)
    @test all(isfinite, big.refit_mean) && all(isfinite, big.loo_z)

    # A numerically singular information has no z-scores; a natural parameter
    # outside its range is refused.
    P = [1.0 1.0; 1.0 1.0] ./ 2
    flat = copy(sums)
    for s in 1:4
        flat[s] = (;
            names=sums[s].names,
            natural=P * sums[s].natural,
            information=P * sums[s].information * P,
        )
    end
    gp = fit_group(flat; df=Inf, intervals=false)
    @test all(isnan, gp.loo_z[:, 1:4]) && all(isfinite, gp.loo_z[:, 5:end])
    out = copy(sums)
    out[1] = (; names=sums[1].names, natural=[1.0, -1.0], information=P)
    @test_throws ArgumentError fit_group(out; df=Inf, intervals=false)
    @test_throws ArgumentError fit_group(sums; kernels=Dict("typo" => Matrix(1.0I, 2, 2)))
end

@testset "calibrate_summaries: a direction one half alone does not see" begin
    rng = StableRNG(13)
    names = ["c1", "c2"]
    IA = [4.0 3.0; 3.0 4.0]
    A, B = NamedTuple[], NamedTuple[]
    for s in 1:400
        theta = [randn(rng), 3.0]
        estA = theta + cholesky(inv(IA)).L * randn(rng, 2)
        estB = theta[1] + randn(rng) / 2
        push!(A, (; names, natural=IA * estA, information=IA))
        push!(B, (; names, natural=[4.0 * estB, 0.0], information=[4.0 0.0; 0.0 0.0]))
    end
    cal = calibrate_summaries(A, B)
    @test all(cal.dof .== 1)
    @test 0.8 < cal.kappa[1] < 1.2
end
