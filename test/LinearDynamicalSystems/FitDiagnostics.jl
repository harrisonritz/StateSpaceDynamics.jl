using Test, StateSpaceDynamics, LinearAlgebra, Random

function diagnostic_fixture(; poisson=false, grouped=false)
    labels = ["low", "low", "high", "high"]
    state = GaussianStateModel(;
        A=Matrix(0.85I, 2, 2),
        Q=Matrix(0.15I, 2, 2),
        b=[0.1, -0.1],
        x0=zeros(2),
        P0=Matrix(1.0I, 2, 2),
        depends_on=grouped ? (A=labels,) : nothing,
    )
    C = [0.3 0.1; 0.1 -0.2; -0.2 0.2]
    obs = if poisson
        PoissonObservationModel(; C, d=fill(-1.0, 3))
    else
        GaussianObservationModel(; C, R=Matrix(0.2I, 3, 3), d=fill(-1.0, 3))
    end
    return LinearDynamicalSystem(state, obs)
end

@testset "Numerical Gram repairs do not enter likelihood scores" begin
    mu = [1e6, 0.0]
    P = [0.0 0; 0 1.0]
    state = GaussianStateModel(;
        A=Matrix{Float64}(I, 2, 2),
        Q=Matrix{Float64}(I, 2, 2),
        b=zeros(2),
        x0=mu,
        P0=Matrix{Float64}(I, 2, 2),
    )
    model = LinearDynamicalSystem(
        state, GaussianObservationModel(; C=zeros(1, 2), R=[1.0;;], d=[0.0])
    )
    suf = SSD._initialize_td_sufficient_statistics(Float64, model, [2])
    previous_fields = fieldnames(typeof(suf))[1:13]
    legacy = SSD.SufficientStatistics((getfield(suf, name) for name in previous_fields)...)
    @test isempty(legacy.raw_moments)
    suf.init_n = 1.0
    suf.dyn_n = 1.0
    suf.init_xy .= mu'
    suf.init_yy[] = mu * mu' + P
    gram = [mu * mu'+P mu; mu' 1.0]
    suf.dyn_xy .= vcat(mu * mu' + P / 2, mu')
    SSD._store_moment!(suf, :dyn_xx, copy(gram); warn_on_ridge=false)
    SSD._store_moment!(suf, :dyn_yy, mu * mu' + P; warn_on_ridge=false)
    @test haskey(suf.raw_moments, :dyn_xx)
    @test suf.dyn_xx[].mat != gram
    @test SSD._moment_matrix(suf, :dyn_xx) == gram
    sws = SSD.SmoothWorkspace(Float64, 2, 1, 2)
    SSD.compute_smooth_constants!(sws, model)
    # Two Gaussian state factors, each with covariance I. The supplied PSD
    # moments have one unit of initial and one unit of innovation scatter.
    expected = -2log(2pi) - 1
    @test SSD.Q_state!(sws, model, suf) ≈ expected atol = 1e-8
    cached = copy(suf.raw_moments)
    empty!(suf.raw_moments)
    @test SSD.Q_state!(sws, model, suf) < expected - 10
    merge!(suf.raw_moments, cached)
    # Replacing a PDMat outside the aggregation helper invalidates its cache.
    replacement = SSD.pd_gram(Matrix{Float64}(I, 3, 3))
    suf.dyn_xx[] = replacement
    @test SSD._moment_matrix(suf, :dyn_xx) === replacement.mat
    SSD._store_moment!(suf, :dyn_xx, Matrix{Float64}(I, 3, 3))
    @test !haskey(suf.raw_moments, :dyn_xx)
    model.obs_model.C .= [1.0 0.0]
    model.obs_model.d[1] = -1e6
    suf.obs_n = 2.0
    suf.obs_xy .= 0
    SSD._store_moment!(suf, :obs_xx, 2gram; warn_on_ridge=false)
    SSD._store_moment!(suf, :obs_yy, zeros(1, 1); warn_on_ridge=false)
    SSD.compute_smooth_constants!(sws, model)
    @test SSD.Q_obs!(sws, model, suf) ≈ -log(2pi) atol = 1e-7
    @test SSD._moment_matrix(suf, :obs_yy) == zeros(1, 1)
end

@testset "fit checkpoint diagnostics" begin
    for poisson in (false, true), grouped in (false, true)
        model = diagnostic_fixture(; poisson, grouped)
        rng = MersenneTwister(43)
        y = if poisson
            [Float64.(rand(rng, 0:1, 3, 15)) for _ in 1:4]
        else
            [randn(rng, 3, 15) for _ in 1:4]
        end
        plain, measured = deepcopy(model), deepcopy(model)
        baseline = fit!(
            plain, y; y_test=y, max_iter=3, progress=false, test_diagnostics=false
        )
        records = Any[]
        trace = fit!(
            measured,
            y;
            y_test=y,
            max_iter=3,
            progress=false,
            test_callback=r -> push!(records, r),
        )
        @test baseline.train == trace.train
        @test baseline.test == trace.test
        @test plain.state_model.A == measured.state_model.A
        @test plain.obs_model.C == measured.obs_model.C
        @test isempty(baseline.diagnostics)
        @test length(trace.diagnostics) == 4
        @test records == trace.diagnostics
        @test records[end]["event"] == "returned"
        first = records[1]["diagnostics"]
        @test first["latent"]["n_bins"] == 60
        @test length(first["states"]) == (grouped ? 2 : 1)
        @test all(!haskey(row, "diagnostic_error") for row in first["states"])
        @test first["states"][1]["A_spectral_radius"] ≈ 0.85
        @test first["states"][1]["Q_condition"] ≈ 1
        @test first["states"][1]["Q_logdet"] ≈ logdet(model.state_model.Q)
        @test first["states"][1]["Q_trace_inverse"] ≈ tr(inv(model.state_model.Q))
        @test records[1]["parameter_logprior"] == 0
        @test records[1]["train_data_elbo"] == records[1]["train_elbo"]
        @test first["observations"][1]["d_maxabs"] ≈ 1
        @test haskey(first["observations"][1], "d_plus_C_mean_norm")
    end
    # Stable eigenvalues can conceal large transient amplification.
    model = diagnostic_fixture()
    model.state_model.A .= [0.9 1000.0; 0 0.9]
    row = parameter_diagnostics(model)["states"][1]
    @test row["A_spectral_radius"] ≈ 0.9
    @test row["A_opnorm"] > 1000
    @test row["I_minus_A_condition"] > 1e7
    model.state_model.Q .= 0
    row = parameter_diagnostics(model)["states"][1]
    @test !row["Q_positive_definite"]
    @test row["Q_condition"] === nothing
    @test row["Q_logdet"] === nothing
    @test row["Q_trace_inverse"] === nothing
    # A failed held-out likelihood still delivers the diagnostic record.
    bad = StateSpaceDynamics._holdout_monitor(
        Float64, zeros(2, 4); test_callback=r -> nothing
    )
    @test_throws Exception StateSpaceDynamics._holdout_record!(bad, diagnostic_fixture(), 1)
    @test length(bad.diagnostics) == 1
    @test haskey(bad.diagnostics[1], "error")
    # Previous positional FitTrace constructor remains supported.
    legacy = StateSpaceDynamics.FitTrace{Float64}([1.0], [2.0], [1], 1, false, 1)
    @test isempty(legacy.diagnostics)
end

@testset "Checkpoint prior decomposition follows the fitted objective" begin
    for poisson in (false, true), grouped in (false, true)
        model = diagnostic_fixture(; poisson, grouped)
        sm = model.state_model
        sm.Q_prior = IWPrior(; Ψ=Matrix(0.4I, 2, 2), ν=5.0)
        sm.P0_prior = IWPrior(; Ψ=Matrix(0.3I, 2, 2), ν=5.0)
        sm.x0_prior = x0_mean_prior([0.1, -0.2]; κ₀=3.0)
        sm.AB_prior = MNPrior(; M₀=zeros(2, 3), Λ=Matrix(0.2I, 3, 3))
        model.obs_model.CD_prior = MNPrior(; M₀=zeros(3, 3), Λ=Matrix(0.1I, 3, 3))
        rng = MersenneTwister(418)
        y = if poisson
            [Float64.(rand(rng, 0:1, 3, 12)) for _ in 1:4]
        else
            [randn(rng, 3, 12) for _ in 1:4]
        end
        # Individual parameter cells carry the same initial arrays. Summing
        # independent trial data bounds excludes every parameter prior.
        ungrouped = deepcopy(model)
        ungrouped.state_model.depends_on = nothing
        reference = sum(trial_elbos(ungrouped, y))
        trace = fit!(model, y; y_test=y, max_iter=1, progress=false)
        record = first(trace.diagnostics)
        @test record["train_data_elbo"] ≈ reference atol = 1e-7
        @test record["train_elbo"] ≈
            record["train_data_elbo"] + record["parameter_logprior"] atol = 1e-7
        @test record["parameter_logprior"] ≈ sum(values(record["prior_terms"])) atol = 1e-12
    end
end
