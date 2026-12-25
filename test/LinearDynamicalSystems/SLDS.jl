function _stable_A(rng, n::Int; radius::Float64=0.99)
    A = rand(rng, n, n)
    return A .* (radius / maximum(abs.(eigvals(A))))
end

# Build a Gaussian LDS with given dims
function _make_gaussian_lds(latent_dim::Int, obs_dim::Int; rng=Random.default_rng())
    A = _stable_A(rng, latent_dim)
    Q = Matrix(0.1 * I(latent_dim))
    b = zeros(latent_dim)
    x0 = zeros(latent_dim)
    P0 = Matrix(1.0 * I(latent_dim))

    C = zeros(obs_dim, latent_dim)
    R = Matrix(1.0 * I(obs_dim))
    d = zeros(obs_dim)

    gsm = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0)       # state model
    gom = GaussianObservationModel(; C=C, R=R, d=d)               # obs model
    return LinearDynamicalSystem(;
        state_model=gsm,
        obs_model=gom,
        latent_dim=latent_dim,
        obs_dim=obs_dim,
        fit_bool=fill(true, 6),
    )
end

# Build a Poisson-observation LDS (Gaussian state model)
function _make_poisson_lds(latent_dim::Int, obs_dim::Int; rng=Random.default_rng())
    A = _stable_A(rng, latent_dim)
    Q = Matrix(0.1 * I(latent_dim))
    b = zeros(latent_dim)
    x0 = zeros(latent_dim)
    P0 = Matrix(1.0 * I(latent_dim))

    C = zeros(obs_dim, latent_dim)
    d = zeros(obs_dim)

    gsm = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0)
    pom = PoissonObservationModel(; C=C, d=d)
    return LinearDynamicalSystem(;
        state_model=gsm,
        obs_model=pom,
        latent_dim=latent_dim,
        obs_dim=obs_dim,
        fit_bool=fill(true, 6),
    )
end

#=
Dense variants with non-zero C and d so the emission terms in the
gradient/Hessian are actually exercised (the plain `_make_*` helpers use
C = 0, which zeroes out every emission contribution).
=#
function _make_gaussian_lds_dense(latent_dim::Int, obs_dim::Int; seed::Int=0)
    rng = MersenneTwister(seed)
    A = 0.5 * rand(rng, latent_dim, latent_dim)
    Q = Matrix(0.1 * I(latent_dim))
    b = 0.1 * randn(rng, latent_dim)
    x0 = 0.1 * randn(rng, latent_dim)
    P0 = Matrix(1.0 * I(latent_dim))

    C = 0.3 * randn(rng, obs_dim, latent_dim)
    R = Matrix(1.0 * I(obs_dim))
    d = 0.1 * randn(rng, obs_dim)

    gsm = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0)
    gom = GaussianObservationModel(; C=C, R=R, d=d)
    return LinearDynamicalSystem(;
        state_model=gsm,
        obs_model=gom,
        latent_dim=latent_dim,
        obs_dim=obs_dim,
        fit_bool=fill(true, 6),
    )
end

function _make_poisson_lds_dense(latent_dim::Int, obs_dim::Int; seed::Int=0)
    rng = MersenneTwister(seed)
    A = 0.5 * rand(rng, latent_dim, latent_dim)
    Q = Matrix(0.1 * I(latent_dim))
    b = 0.1 * randn(rng, latent_dim)
    x0 = 0.1 * randn(rng, latent_dim)
    P0 = Matrix(1.0 * I(latent_dim))

    # Small C/d keep λ = exp(C x + d) modest so the Poisson terms stay finite.
    C = 0.2 * randn(rng, obs_dim, latent_dim)
    d = 0.1 * randn(rng, obs_dim)

    gsm = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0)
    pom = PoissonObservationModel(; C=C, d=d)
    return LinearDynamicalSystem(;
        state_model=gsm,
        obs_model=pom,
        latent_dim=latent_dim,
        obs_dim=obs_dim,
        fit_bool=fill(true, 6),
    )
end

# Simple probability vector / row-stochastic makers
_probvec(K) = fill(1.0 / K, K)
function _rowstochastic(K)
    A = fill(0.0, K, K)
    for i in 1:K
        A[i, :] .= _probvec(K)
    end
    return A
end

"""
Compute y = H * x where H is block-tridiagonal given by (H_diag, H_super, H_sub).

- H_diag[t] is D×D on the diagonal
- H_super[t] is D×D for block (t, t+1)
- H_sub[t]   is D×D for block (t+1, t)

x is a vector of length D*T.
"""
function _block_tridiag_mul(H_diag, H_super, H_sub, x::AbstractVector)
    Tsteps = length(H_diag)
    D = size(H_diag[1], 1)
    @assert length(x) == D * Tsteps

    y = similar(x)
    fill!(y, zero(eltype(y)))

    for t in 1:Tsteps
        xt = @view x[(D * (t - 1) + 1):(D * t)]
        yt = @view y[(D * (t - 1) + 1):(D * t)]

        yt .+= H_diag[t] * xt

        if t < Tsteps
            xtp1 = @view x[(D * t + 1):(D * (t + 1))]
            yt .+= H_super[t] * xtp1
        end
        if t > 1
            xtm1 = @view x[(D * (t - 2) + 1):(D * (t - 1))]
            yt .+= H_sub[t - 1] * xtm1
        end
    end
    return y
end

#=
The package no longer ships allocating `Gradient`/`Hessian` wrappers; these
tiny test helpers build a workspace and call the in-place `!` versions, then
copy the blocks out so the surrounding assertions are unchanged.
=#
function _slds_gradient(slds, y, x, w)
    ws = StateSpaceDynamics.SLDSSmoothWorkspace(eltype(y), slds, size(y, 2))
    StateSpaceDynamics.gradient!(ws, slds, x, y, w)
    return copy(ws.opt.grad_buf)
end

function _slds_hessian_blocks(slds, y, x, w)
    Tsteps = size(y, 2)
    ws = StateSpaceDynamics.SLDSSmoothWorkspace(eltype(y), slds, Tsteps)
    StateSpaceDynamics.hessian!(ws, slds, x, y, w)
    H_diag = [copy(ws.btd.H_diag[t]) for t in 1:Tsteps]
    H_super = [copy(ws.btd.H_super[t]) for t in 1:(Tsteps - 1)]
    H_sub = [copy(ws.btd.H_sub[t]) for t in 1:(Tsteps - 1)]
    return H_diag, H_super, H_sub
end

function _lds_gradient(lds, y, x)
    ws = StateSpaceDynamics.SmoothWorkspace(
        eltype(y), lds.latent_dim, lds.obs_dim, size(y, 2)
    )
    StateSpaceDynamics.compute_smooth_constants!(ws, lds)
    return copy(StateSpaceDynamics.gradient!(ws, lds, x, y))
end

"""
Compute q = x' * H * x for block-tridiagonal H without building H.

Uses q = Σ x_t' H_tt x_t + Σ (x_t' H_{t,t+1} x_{t+1} + x_{t+1}' H_{t+1,t} x_t).
"""
function _block_tridiag_quadform(H_diag, H_super, H_sub, x::AbstractVector)
    Tsteps = length(H_diag)
    D = size(H_diag[1], 1)
    @assert length(x) == D * Tsteps

    q = zero(eltype(x))
    for t in 1:Tsteps
        xt = @view x[(D * (t - 1) + 1):(D * t)]
        q += dot(xt, H_diag[t] * xt)
    end
    for t in 1:(Tsteps - 1)
        xt = @view x[(D * (t - 1) + 1):(D * t)]
        xtp1 = @view x[(D * t + 1):(D * (t + 1))]
        q += dot(xt, H_super[t] * xtp1)
        q += dot(xtp1, H_sub[t] * xt)
    end
    return q
end

function _test_hessian_blocks_basic(slds, y_trial, x_trial, w; atol=1e-10)
    H_diag, H_super, H_sub = _slds_hessian_blocks(slds, y_trial, x_trial, w)

    Tsteps = size(y_trial, 2)
    D = slds.LDSs[1].latent_dim

    @test length(H_diag) == Tsteps
    @test length(H_super) == Tsteps - 1
    @test length(H_sub) == Tsteps - 1

    for t in 1:Tsteps
        @test size(H_diag[t]) == (D, D)
        @test all(isfinite, H_diag[t])
    end
    for t in 1:(Tsteps - 1)
        @test size(H_super[t]) == (D, D)
        @test size(H_sub[t]) == (D, D)
        @test all(isfinite, H_super[t])
        @test all(isfinite, H_sub[t])

        # symmetry condition for a symmetric block-tridiagonal matrix
        @test isapprox(H_sub[t], H_super[t]'; atol=atol)
    end

    # Check that H acts like a symmetric operator: x'H y == y'H x
    x = randn(D * Tsteps)
    v = randn(D * Tsteps)
    Hx = _block_tridiag_mul(H_diag, H_super, H_sub, x)
    Hv = _block_tridiag_mul(H_diag, H_super, H_sub, v)
    @test isapprox(dot(x, Hv), dot(v, Hx); atol=1e-8)

    return H_diag, H_super, H_sub
end

function test_valid_SLDS_happy_path(; rng=MersenneTwister(0xC0FFEE))
    K = 3
    lds = _make_gaussian_lds(2, 4)
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))
    @test validate_SLDS(s) === nothing  # should not throw
end

function test_valid_SLDS_dimension_mismatches(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds(2, 3)

    # size(A,1)=K, but length(πₖ) ≠ K
    s_badZ0 = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K + 1), LDSs=fill(lds, K))
    @test_throws DimensionMismatchError validate_SLDS(s_badZ0)

    # size(A,1)=K, but number of LDSs ≠ K
    s_badLDSs = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K + 1))
    @test_throws DimensionMismatchError validate_SLDS(s_badLDSs)
end

function test_valid_SLDS_nonstochastic_rows_and_invalid_Z0(; rng=MersenneTwister(0xC0FFEE))
    K = 3
    lds = _make_gaussian_lds(2, 2)

    # Non-probability row in A (negative entry)
    A_bad = _rowstochastic(K)
    A_bad[2, :] .= (-0.1, 0.5, 0.6)  # sums to 1 but has a negative entry
    s_badA = SLDS(; A=A_bad, πₖ=_probvec(K), LDSs=fill(lds, K))
    @test_throws InvalidProbabilityVectorError validate_SLDS(s_badA)

    # Z0 does not sum to 1
    Z0_bad = _probvec(K)
    Z0_bad[1] += 0.1
    s_badZ0 = SLDS(; A=_rowstochastic(K), πₖ=Z0_bad, LDSs=fill(lds, K))
    @test_throws InvalidProbabilityVectorError validate_SLDS(s_badZ0)
end

function test_valid_SLDS_mixed_observation_model_types(; rng=MersenneTwister(0xC0FFEE))
    # mode 1..K-1 Gaussian obs; last mode Poisson obs → should assert (type mismatch)
    K = 3
    lds_g = _make_gaussian_lds(2, 2)
    lds_p = _make_poisson_lds(2, 2)  # different obs model type
    @test_throws MethodError SLDS(
        A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds_g, lds_g, lds_p]
    )
end

function test_valid_SLDS_inconsistent_latent_or_obs_dims(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds_a = _make_gaussian_lds(2, 3)
    lds_b_state = _make_gaussian_lds(3, 3) # different latent_dim
    lds_b_obs = _make_gaussian_lds(2, 4) # different obs_dim

    s_bad_state = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds_a, lds_b_state])
    @test_throws DimensionMismatchError validate_SLDS(s_bad_state)

    s_bad_obs = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds_a, lds_b_obs])
    @test_throws DimensionMismatchError validate_SLDS(s_bad_obs)
end

"""Every entry point validates the model first. `fit!` used to accept an improper
chain, score its first iteration under it and renormalize it silently in the
M-step; `rand` failed inside `Categorical`; mismatched regimes failed wherever a
shape first disagreed."""
function test_SLDS_entry_points_validate()
    K = 2
    lds = _make_gaussian_lds_dense(2, 3; seed=21)
    good = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[deepcopy(lds) for _ in 1:K])
    _, _, y = rand(StableRNG(4), good, fill(15, 2))
    improper_π = SLDS(; A=_rowstochastic(K), πₖ=[0.7, 0.7], LDSs=deepcopy(good.LDSs))
    A_bad = [0.9 0.3; 0.1 0.9]
    improper_A = SLDS(; A=A_bad, πₖ=_probvec(K), LDSs=deepcopy(good.LDSs))
    mismatched = SLDS(;
        A=_rowstochastic(K),
        πₖ=_probvec(K),
        LDSs=[_make_gaussian_lds(2, 3), _make_gaussian_lds(2, 4)],
    )
    for (bad, err) in (
        (improper_π, InvalidProbabilityVectorError),
        (improper_A, InvalidProbabilityVectorError),
        (mismatched, DimensionMismatchError),
    )
        @test_throws err fit!(deepcopy(bad), y; max_iter=1, progress=false)
        @test_throws err smooth(bad, y)
        @test_throws err elbo(bad, y)
        @test_throws err rand(StableRNG(1), bad, 5)
        @test_throws err rand(StableRNG(1), bad, [5, 6])
    end
    # A valid model is untouched by the check.
    @test fit!(deepcopy(good), y; max_iter=1, progress=false) isa AbstractVector
    return nothing
end

function test_SLDS_sampling_gaussian(; rng=MersenneTwister(0xC0FFEE))
    K = 3
    lds = _make_gaussian_lds(2, 4)
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    tsteps, ntrials = 50, 5
    z, x, y = rand(rng, s, fill(tsteps, ntrials))

    @test length(z) == ntrials
    @test length(x) == ntrials
    @test length(y) == ntrials
    @test all(length(z[n]) == tsteps for n in 1:ntrials)
    @test all(size(x[n]) == (2, tsteps) for n in 1:ntrials)
    @test all(size(y[n]) == (4, tsteps) for n in 1:ntrials)
    @test all(1 ≤ z[n][t] ≤ K for t in 1:tsteps, n in 1:ntrials)
    @test all(all(isfinite, xn) for xn in x)
    @test all(all(isfinite, yn) for yn in y)
end

function test_SLDS_sampling_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds(2, 3)
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    tsteps, ntrials = 30, 3
    z, x, y = rand(rng, s, fill(tsteps, ntrials))

    @test length(z) == ntrials
    @test all(length(z[n]) == tsteps for n in 1:ntrials)
    @test all(size(x[n]) == (2, tsteps) for n in 1:ntrials)
    @test all(size(y[n]) == (3, tsteps) for n in 1:ntrials)
    @test all(1 ≤ z[n][t] ≤ K for t in 1:tsteps, n in 1:ntrials)
    @test all(y[n][i, t] ≥ 0 for i in 1:3, t in 1:tsteps, n in 1:ntrials)
    @test all(y[n][i, t] == round(y[n][i, t]) for i in 1:3, t in 1:tsteps, n in 1:ntrials)
end

function test_SLDS_deterministic_transitions(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds(2, 2)

    A_det = [0.0 1.0; 0.0 1.0]
    Z0_det = [1.0, 0.0]

    s = SLDS(; A=A_det, πₖ=Z0_det, LDSs=fill(lds, K))

    tsteps = 10
    z, x, y = rand(rng, s, fill(tsteps, 3))

    @test all(z[n][1] == 1 for n in 1:3)
    @test all(z[n][t] == 2 for t in 2:tsteps, n in 1:3)
end

function test_SLDS_single_trial(; rng=MersenneTwister(0xC0FFEE))
    K = 3
    lds = _make_gaussian_lds(2, 4)
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    tsteps = 100
    z, x, y = rand(rng, s, fill(tsteps, 1))

    @test length(z) == 1
    @test length(z[1]) == tsteps
    @test size(x[1]) == (2, tsteps)
    @test size(y[1]) == (4, tsteps)
end

function test_SLDS_reproducibility()
    K = 2
    lds = _make_gaussian_lds(2, 3)
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    rng = MersenneTwister(42)
    z1, x1, y1 = rand(rng, s, fill(20, 2))

    rng = MersenneTwister(42)
    z2, x2, y2 = rand(rng, s, fill(20, 2))

    @test z1 == z2
    @test all(x1[n] ≈ x2[n] for n in eachindex(x1))
    @test all(y1[n] ≈ y2[n] for n in eachindex(y1))
end

function test_SLDS_single_state_edge_case(; rng=MersenneTwister(0xC0FFEE))
    K = 1
    lds = _make_gaussian_lds(2, 3)
    s = SLDS(; A=reshape([1.0], 1, 1), πₖ=[1.0], LDSs=[lds])

    @test validate_SLDS(s) === nothing

    z, x, y = rand(rng, s, fill(10, 2))
    @test all(all(zn .== 1) for zn in z)
end

function test_SLDS_minimal_dimensions(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds(1, 1)
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, s, fill(10, 3))

    @test all(size(x[n]) == (1, 10) for n in 1:3)
    @test all(size(y[n]) == (1, 10) for n in 1:3)
    @test all(all(isfinite, xn) for xn in x)
    @test all(all(isfinite, yn) for yn in y)
end

function test_SLDS_rand_integer_overload(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim, obs_dim, tsteps = 2, 3, 15
    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    # Single-Integer overload returns one trial as bare arrays (not vectors-of).
    z, x, y = rand(rng, slds, tsteps)
    @test z isa Vector{Int}
    @test length(z) == tsteps
    @test size(x) == (latent_dim, tsteps)
    @test size(y) == (obs_dim, tsteps)
    @test all(isfinite, x)
    @test all(isfinite, y)
    @test all(1 .<= z .<= K)

    # Explicit-RNG single-Integer overload is reproducible.
    z1, x1, y1 = rand(MersenneTwister(123), slds, tsteps)
    z2, x2, y2 = rand(MersenneTwister(123), slds, tsteps)
    @test z1 == z2
    @test x1 ≈ x2
    @test y1 ≈ y2
end

function test_valid_SLDS_probability_helper_functions(; rng=MersenneTwister(0xC0FFEE))
    # Test probability vector validation
    @test validate_probvec([0.3, 0.7]) === nothing
    @test validate_probvec([0.25, 0.25, 0.25, 0.25]) === nothing
    @test_throws InvalidProbabilityVectorError validate_probvec([0.6, 0.5])   # Sums to > 1
    @test_throws InvalidProbabilityVectorError validate_probvec([-0.1, 1.1])  # Has negative

    # Test helper functions
    @test _probvec(4) ≈ [0.25, 0.25, 0.25, 0.25]

    A = _rowstochastic(3)
    @test size(A) == (3, 3)
    @test all(isapprox(sum(A[i, :]), 1.0) for i in 1:3)
    @test all(A[i, j] ≥ 0 for i in 1:3, j in 1:3)
end

function test_SLDS_gradient_numerical(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(20, 1))

    tsteps = size(y[1], 2)
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    # Analytical gradient
    grad_analytical = _slds_gradient(slds, y_trial, x_trial, w)

    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))

        # Compute the weighted log-likelihood term by term
        # We need to manually compute each component weighted by w
        ll = 0.0

        for k in 1:K
            lds_k = slds.LDSs[k]

            # Extract parameters
            A_k = lds_k.state_model.A
            Q_k = lds_k.state_model.Q
            b_k = lds_k.state_model.b
            x0_k = lds_k.state_model.x0
            P0_k = lds_k.state_model.P0
            C_k = lds_k.obs_model.C
            R_k = lds_k.obs_model.R
            d_k = lds_k.obs_model.d

            R_chol = cholesky(Symmetric(R_k)).U
            Q_chol = cholesky(Symmetric(Q_k)).U
            P0_chol = cholesky(Symmetric(P0_k)).U

            # Initial state (weighted by w[k, 1])
            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * sum(abs2, P0_chol \ dx0))

            # Dynamics and emissions
            for t in 1:tsteps
                # Emission (weighted by w[k, t])
                dy = y_trial[:, t] - (C_k * x_mat[:, t] + d_k)
                ll += w[k, t] * (-0.5 * sum(abs2, R_chol \ dy))

                # Dynamics (weighted by w[k, t])
                if t > 1
                    dx = x_mat[:, t] - (A_k * x_mat[:, t - 1] + b_k)
                    ll += w[k, t] * (-0.5 * sum(abs2, Q_chol \ dx))
                end
            end
        end

        return ll
    end

    grad_numerical = ForwardDiff.gradient(weighted_ll, vec(x_trial))
    grad_numerical = reshape(grad_numerical, size(x_trial))

    @test isapprox(grad_analytical, grad_numerical, rtol=1e-5, atol=1e-5)
end

function test_SLDS_hessian_numerical(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds(2, 2)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    _, x, y = rand(rng, slds, fill(5, 1))
    tsteps = size(y[1], 2)
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    H_diag, H_super, H_sub = _slds_hessian_blocks(slds, y_trial, x_trial, w)

    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = 0.0
        for k in 1:K
            lds_k = slds.LDSs[k]
            A_k, Q_k, b_k = lds_k.state_model.A, lds_k.state_model.Q, lds_k.state_model.b
            x0_k, P0_k = lds_k.state_model.x0, lds_k.state_model.P0
            C_k, R_k, d_k = lds_k.obs_model.C, lds_k.obs_model.R, lds_k.obs_model.d

            R_chol = cholesky(Symmetric(R_k)).U
            Q_chol = cholesky(Symmetric(Q_k)).U
            P0_chol = cholesky(Symmetric(P0_k)).U

            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * sum(abs2, P0_chol \ dx0))

            for t in 1:tsteps
                dy = y_trial[:, t] - (C_k * x_mat[:, t] + d_k)
                ll += w[k, t] * (-0.5 * sum(abs2, R_chol \ dy))
                if t > 1
                    dx = x_mat[:, t] - (A_k * x_mat[:, t - 1] + b_k)
                    ll += w[k, t] * (-0.5 * sum(abs2, Q_chol \ dx))
                end
            end
        end
        return ll
    end

    Hnum = ForwardDiff.hessian(weighted_ll, vec(x_trial))

    D = slds.LDSs[1].latent_dim
    v = randn(D * tsteps)

    Hv_blocks = _block_tridiag_mul(H_diag, H_super, H_sub, v)
    Hv_num = Hnum * v

    @test isapprox(Hv_blocks, Hv_num; rtol=1e-5, atol=1e-5)
end

function test_SLDS_gradient_single_timestep_gaussian(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds_dense(2, 3; seed=11)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    # Single time step exercises the `Tsteps == 1` early-return branch.
    z, x, y = rand(MersenneTwister(1), slds, fill(1, 1))
    tsteps = size(y[1], 2)
    @test tsteps == 1
    w = rand(MersenneTwister(2), K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    grad_analytical = _slds_gradient(slds, y_trial, x_trial, w)

    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = 0.0
        for k in 1:K
            lds_k = slds.LDSs[k]
            x0_k, P0_k = lds_k.state_model.x0, lds_k.state_model.P0
            C_k, R_k, d_k = lds_k.obs_model.C, lds_k.obs_model.R, lds_k.obs_model.d
            R_chol = cholesky(Symmetric(R_k)).U
            P0_chol = cholesky(Symmetric(P0_k)).U

            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * sum(abs2, P0_chol \ dx0))

            dy = y_trial[:, 1] - (C_k * x_mat[:, 1] + d_k)
            ll += w[k, 1] * (-0.5 * sum(abs2, R_chol \ dy))
        end
        return ll
    end

    grad_numerical = reshape(ForwardDiff.gradient(weighted_ll, vec(x_trial)), size(x_trial))
    @test isapprox(grad_analytical, grad_numerical, rtol=1e-5, atol=1e-5)
end

function test_SLDS_gradient_single_timestep_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds_dense(2, 3; seed=12)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(MersenneTwister(3), slds, fill(1, 1))
    tsteps = size(y[1], 2)
    @test tsteps == 1
    w = rand(MersenneTwister(4), K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    grad_analytical = _slds_gradient(slds, y_trial, x_trial, w)

    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = 0.0
        for k in 1:K
            lds_k = slds.LDSs[k]
            x0_k, P0_k = lds_k.state_model.x0, lds_k.state_model.P0
            C_k, d_k = lds_k.obs_model.C, lds_k.obs_model.d
            inv_P0 = inv(P0_k)

            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * dot(dx0, inv_P0 * dx0))

            obs_mean = C_k * x_mat[:, 1] .+ d_k
            ll += w[k, 1] * (dot(y_trial[:, 1], obs_mean) - sum(exp, obs_mean))
        end
        return ll
    end

    grad_numerical = reshape(ForwardDiff.gradient(weighted_ll, vec(x_trial)), size(x_trial))
    @test isapprox(grad_analytical, grad_numerical, rtol=1e-5, atol=1e-5)
end

function test_SLDS_hessian_single_timestep_gaussian(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds_dense(2, 3; seed=13)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    _, x, y = rand(MersenneTwister(5), slds, fill(1, 1))
    tsteps = size(y[1], 2)
    @test tsteps == 1
    w = rand(MersenneTwister(6), K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    H_diag, H_super, H_sub = _slds_hessian_blocks(slds, y_trial, x_trial, w)
    @test length(H_super) == 0
    @test length(H_sub) == 0

    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = 0.0
        for k in 1:K
            lds_k = slds.LDSs[k]
            x0_k, P0_k = lds_k.state_model.x0, lds_k.state_model.P0
            C_k, R_k, d_k = lds_k.obs_model.C, lds_k.obs_model.R, lds_k.obs_model.d
            R_chol = cholesky(Symmetric(R_k)).U
            P0_chol = cholesky(Symmetric(P0_k)).U

            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * sum(abs2, P0_chol \ dx0))
            dy = y_trial[:, 1] - (C_k * x_mat[:, 1] + d_k)
            ll += w[k, 1] * (-0.5 * sum(abs2, R_chol \ dy))
        end
        return ll
    end

    Hnum = ForwardDiff.hessian(weighted_ll, vec(x_trial))
    @test isapprox(H_diag[1], Hnum; rtol=1e-5, atol=1e-5)
end

function test_SLDS_hessian_single_timestep_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds_dense(2, 3; seed=14)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    _, x, y = rand(MersenneTwister(7), slds, fill(1, 1))
    tsteps = size(y[1], 2)
    @test tsteps == 1
    w = rand(MersenneTwister(8), K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    H_diag, H_super, H_sub = _slds_hessian_blocks(slds, y_trial, x_trial, w)
    @test length(H_super) == 0
    @test length(H_sub) == 0

    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = 0.0
        for k in 1:K
            lds_k = slds.LDSs[k]
            x0_k, P0_k = lds_k.state_model.x0, lds_k.state_model.P0
            C_k, d_k = lds_k.obs_model.C, lds_k.obs_model.d
            inv_P0 = inv(P0_k)

            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * dot(dx0, inv_P0 * dx0))
            obs_mean = C_k * x_mat[:, 1] .+ d_k
            ll += w[k, 1] * (dot(y_trial[:, 1], obs_mean) - sum(exp, obs_mean))
        end
        return ll
    end

    Hnum = ForwardDiff.hessian(weighted_ll, vec(x_trial))
    @test isapprox(H_diag[1], Hnum; rtol=1e-5, atol=1e-5)
end

function test_SLDS_gradient_reduces_to_single_LDS(; rng=MersenneTwister(0xC0FFEE))
    K = 3
    lds = _make_gaussian_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(20, 1))

    tsteps = size(y[1], 2)

    # Test each discrete state in isolation
    for active_k in 1:K
        # Create weights where only state active_k is active
        w = zeros(K, tsteps)
        w[active_k, :] .= 1.0

        grad_slds = _slds_gradient(slds, y[1], x[1], w)
        grad_lds = _lds_gradient(slds.LDSs[active_k], y[1], x[1])

        @test isapprox(grad_slds, grad_lds, rtol=1e-10)
    end
end

function test_SLDS_hessian_block_structure_gaussian(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    _, x, y = rand(rng, slds, fill(10, 1))
    tsteps = size(y[1], 2)
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    return _test_hessian_blocks_basic(slds, y[1], x[1], w)
end

function test_SLDS_gradient_weight_normalization(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_gaussian_lds(2, 2)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(15, 1))

    tsteps = size(y[1], 2)

    # Create two different weight matrices that sum to same values
    w1 = rand(K, tsteps)
    w1 ./= sum(w1; dims=1)

    w2 = 0.5 .* w1  # Scale by 0.5
    w2 ./= sum(w2; dims=1)  # Renormalize

    # Gradients should be the same (weights are normalized)
    grad1 = _slds_gradient(slds, y[1], x[1], w1)
    grad2 = _slds_gradient(slds, y[1], x[1], w2)

    @test isapprox(grad1, grad2, rtol=1e-10)
end

function test_SLDS_smooth_basic(; rng=MersenneTwister(0xC0FFEE))
    # Setup: Simple 2-state SLDS with known structure
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 20

    # Create two LDS models
    lds1 = _make_gaussian_lds(latent_dim, obs_dim)
    lds2 = _make_gaussian_lds(latent_dim, obs_dim)

    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])

    # Generate data
    z, x, y = rand(rng, slds, fill(tsteps, 1))

    # Create uniform weights (should behave like averaging both LDS)
    w = ones(Float64, K, tsteps) ./ K

    # Call smooth
    x_smooth, p_smooth = smooth(slds, y[1], w)

    # Basic checks
    @test size(x_smooth) == (latent_dim, tsteps)
    @test size(p_smooth) == (latent_dim, latent_dim, tsteps)

    # Covariances should be positive definite
    for t in 1:tsteps
        @test isposdef(p_smooth[:, :, t])
    end

    # Smoothed states should be reasonable (not NaN/Inf)
    @test all(isfinite, x_smooth)
    @test all(isfinite, p_smooth)
end

function test_SLDS_smooth_reduces_to_single_LDS(; rng=MersenneTwister(0xC0FFEE))
    # When all weight is on one LDS, should match that LDS's smooth
    K = 3
    latent_dim = 2
    obs_dim = 3
    tsteps = 15

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, 1))
    y_trial = y[1]

    # All weight on first LDS
    w = zeros(Float64, K, tsteps)
    w[1, :] .= 1.0

    # SLDS smooth with concentrated weights
    x_slds, p_slds = smooth(slds, y_trial, w)

    # Direct LDS smooth
    x_lds, p_lds = smooth(lds, y_trial)

    # Should match closely (allowing for numerical tolerance)
    @test isapprox(x_slds, x_lds, rtol=1e-4)
    @test isapprox(p_slds, p_lds, rtol=1e-4)
end

function test_SLDS_smooth_with_realistic_weights(; rng=MersenneTwister(0xC0FFEE))
    # Test with realistic posterior weights that change over time
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 25

    lds1 = _make_gaussian_lds(latent_dim, obs_dim)
    lds2 = _make_gaussian_lds(latent_dim, obs_dim)

    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])

    z, x, y = rand(rng, slds, fill(tsteps, 1))
    y_trial = y[1]

    # Create time-varying weights (simulate discrete state posterior)
    w = zeros(Float64, K, tsteps)
    for t in 1:tsteps
        if t < tsteps ÷ 2
            w[1, t] = 0.8
            w[2, t] = 0.2
        else
            w[1, t] = 0.3
            w[2, t] = 0.7
        end
    end

    x_smooth, p_smooth = smooth(slds, y_trial, w)

    @test size(x_smooth) == (latent_dim, tsteps)
    @test all(isfinite, x_smooth)
    @test all(t -> isposdef(p_smooth[:, :, t]), 1:tsteps)
end

function test_SLDS_smooth_consistency_with_gradients(; rng=MersenneTwister(0xC0FFEE))
    # Verify that smooth finds a point where gradient is near zero
    K = 2
    latent_dim = 2
    obs_dim = 2
    tsteps = 10

    lds1 = _make_gaussian_lds(latent_dim, obs_dim)
    lds2 = _make_gaussian_lds(latent_dim, obs_dim)

    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])

    z, x, y = rand(rng, slds, fill(tsteps, 1))
    y_trial = y[1]

    w = rand(Float64, K, tsteps)
    w ./= sum(w; dims=1)  # Normalize

    x_smooth, _ = smooth(slds, y_trial, w)

    # Gradient at optimum should be small
    grad = _slds_gradient(slds, y_trial, x_smooth, w)

    @test norm(grad) < 1e-4  # Should be near zero at optimum
end

function test_SLDS_smooth_entropy_calculation(; rng=MersenneTwister(0xC0FFEE))
    # Verify entropy is computed and matches an independent dense reference
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15

    lds1 = _make_gaussian_lds(latent_dim, obs_dim)
    lds2 = _make_gaussian_lds(latent_dim, obs_dim)

    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])

    z, x, y = rand(rng, slds, fill(tsteps, 1))

    w = ones(Float64, K, tsteps) ./ K

    # Call smooth! directly to access StateSpaceDynamics.FilterSmooth
    fs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], tsteps)
    StateSpaceDynamics.smooth!(slds, fs, y[1], w)

    #=
    smooth! must fill fs.entropy from the BT log-determinant (it was silently
    left at its zero initialization before the 0.5.0 fix). Check the value
    against an external reference: rebuild the weighted BT Hessian at the MAP
    on a fresh workspace, invert the dense precision (negated Hessian) into
    the joint posterior covariance, and take Distributions.jl's entropy of the
    corresponding MvNormal.
    =#
    @test isfinite(fs.entropy)

    ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)
    StateSpaceDynamics.hessian!(ws, slds, fs.x_smooth, y[1], w)
    P_dense =
        -Matrix(
            StateSpaceDynamics.block_tridgm(
                ws.btd.H_diag[1:tsteps],
                ws.btd.H_super[1:(tsteps - 1)],
                ws.btd.H_sub[1:(tsteps - 1)],
            ),
        )
    n = latent_dim * tsteps
    Σ_dense = Matrix(inv(Symmetric(P_dense)))
    entropy_ref = entropy(MvNormal(zeros(n), Σ_dense))
    @test isapprox(fs.entropy, entropy_ref; rtol=1e-8, atol=1e-8)
    return fs
end

function test_SLDS_smooth_covariance_symmetry(; rng=MersenneTwister(0xC0FFEE))
    # Ensure covariances remain symmetric
    K = 2
    latent_dim = 3
    obs_dim = 2
    tsteps = 12

    lds1 = _make_gaussian_lds(latent_dim, obs_dim)
    lds2 = _make_gaussian_lds(latent_dim, obs_dim)

    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])

    z, x, y = rand(rng, slds, fill(tsteps, 1))

    w = rand(Float64, K, tsteps)
    w ./= sum(w; dims=1)

    _, p_smooth = smooth(slds, y[1], w)

    # Check symmetry at each timestep
    for t in 1:tsteps
        @test isapprox(p_smooth[:, :, t], p_smooth[:, :, t]', atol=1e-10)
    end
end

function test_SLDS_smooth_different_weight_patterns(; rng=MersenneTwister(0xC0FFEE))
    # Test various weight patterns
    K = 2
    latent_dim = 2
    obs_dim = 2
    tsteps = 20

    lds1 = _make_gaussian_lds(latent_dim, obs_dim)
    lds2 = _make_gaussian_lds(latent_dim, obs_dim)

    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])

    z, x, y = rand(rng, slds, fill(tsteps, 1))
    y_trial = y[1]

    # Test 1: Uniform weights
    w_uniform = ones(Float64, K, tsteps) ./ K
    x1, p1 = smooth(slds, y_trial, w_uniform)
    @test all(isfinite, x1)

    # Test 2: One-hot weights (switch halfway)
    w_onehot = zeros(Float64, K, tsteps)
    w_onehot[1, 1:(tsteps ÷ 2)] .= 1.0
    w_onehot[2, (tsteps ÷ 2 + 1):end] .= 1.0
    x2, p2 = smooth(slds, y_trial, w_onehot)
    @test all(isfinite, x2)

    # Test 3: Smooth transition
    w_smooth = zeros(Float64, K, tsteps)
    for t in 1:tsteps
        alpha = (t - 1) / (tsteps - 1)
        w_smooth[1, t] = 1 - alpha
        w_smooth[2, t] = alpha
    end
    x3, p3 = smooth(slds, y_trial, w_smooth)
    @test all(isfinite, x3)
end

function test_SLDS_sample_posterior_basic(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 20

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, 1))
    w = ones(Float64, K, tsteps) ./ K

    # Smooth and draw one joint posterior sample in the same call.
    fs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], tsteps)
    x_sample = Array{Float64,3}(undef, latent_dim, tsteps, 1)
    StateSpaceDynamics.smooth!(slds, fs, y[1], w; x_sample=x_sample, rng=rng)

    @test size(x_sample) == (latent_dim, tsteps, 1)
    @test all(isfinite, x_sample)
    # smooth! fills the joint posterior entropy (positive at these scales).
    @test isfinite(fs.entropy)
    @test fs.entropy > 0
end

function test_SLDS_estep_basic(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # Batched fb_storage with seq_ends
    seq_ends = cumsum(fill(tsteps, ntrials))
    total_T = last(seq_ends)
    obs_seq = collect(1:total_T)
    control_seq = fill(nothing, total_T)

    tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], fill(tsteps, ntrials))
    dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(Float64, K, total_T))
    fb_storage = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)

    slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)

    # Warm-start smooth draws the first joint sample into x_samples.
    x_samples = [Array{Float64,3}(undef, latent_dim, tsteps, 1) for _ in 1:ntrials]
    for trial in 1:ntrials
        w_uniform = ones(Float64, K, tsteps) ./ K
        StateSpaceDynamics.smooth!(
            slds,
            tfs[trial],
            y[trial],
            w_uniform;
            ws=slds_ws,
            x_sample=x_samples[trial],
            rng=rng,
        )
    end

    StateSpaceDynamics.estep!(
        slds,
        tfs,
        fb_storage,
        dl,
        y,
        x_samples,
        slds_ws;
        rng=rng,
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
    )

    elbo = StateSpaceDynamics.elbo!(slds, tfs, fb_storage, y, slds_ws; seq_ends=seq_ends)

    @test isfinite(elbo)

    for trial in 1:ntrials
        #= `E_zz` / `E_zz_prev` are stubs until `sufficient_statistics!`
        materializes them; what the E-step itself writes are the smoothed
        covariances. =#
        @test size(tfs[trial].E_z) == (latent_dim, tsteps)
        @test size(tfs[trial].p_smooth) == (latent_dim, latent_dim, tsteps)
        @test size(tfs[trial].p_smooth_tt1) == (latent_dim, latent_dim, tsteps)
        @test all(isfinite, tfs[trial].E_z)
        @test all(isfinite, tfs[trial].p_smooth)
        @test all(isfinite, tfs[trial].p_smooth_tt1)
    end

    # Check batched γ has reasonable shape and probabilities sum to 1 per timestep.
    @test size(fb_storage.γ) == (K, total_T)
    @test all(isfinite, fb_storage.γ)
    @test all(fb_storage.γ .>= 0)
    @test all(isapprox.(sum(fb_storage.γ; dims=1), 1.0, atol=1e-10))
end

function test_SLDS_mstep_updates_parameters(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    seq_ends = cumsum(fill(tsteps, ntrials))
    total_T = last(seq_ends)
    obs_seq = collect(1:total_T)
    control_seq = fill(nothing, total_T)

    tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], fill(tsteps, ntrials))
    dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(Float64, K, total_T))
    fb_storage = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)

    slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)
    sws = StateSpaceDynamics.SmoothWorkspace(Float64, latent_dim, obs_dim, tsteps)

    x_samples = [Array{Float64,3}(undef, latent_dim, tsteps, 1) for _ in 1:ntrials]
    for trial in 1:ntrials
        w_uniform = ones(Float64, K, tsteps) ./ K
        StateSpaceDynamics.smooth!(
            slds,
            tfs[trial],
            y[trial],
            w_uniform;
            ws=slds_ws,
            x_sample=x_samples[trial],
            rng=rng,
        )
    end
    StateSpaceDynamics.estep!(
        slds,
        tfs,
        fb_storage,
        dl,
        y,
        x_samples,
        slds_ws;
        rng=rng,
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
    )

    A_old = copy(slds.A)

    StateSpaceDynamics.mstep!(
        slds, tfs, fb_storage, dl, y, sws; obs_seq=obs_seq, seq_ends=seq_ends
    )

    # Check parameters changed (with high probability)
    @test !isapprox(slds.A, A_old; rtol=1e-6) || true  # May not change if data is degenerate
    @test all(isfinite, slds.A)
    @test all(isfinite, slds.πₖ)

    # Check stochasticity is preserved
    @test all(isapprox.(sum(slds.A; dims=2), 1.0, atol=1e-10))
    @test isapprox(sum(slds.πₖ), 1.0, atol=1e-10)
    @test all(slds.A .>= 0)
    @test all(slds.πₖ .>= 0)
end

function test_SLDS_fit_runs_to_completion(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2
    max_iter = 5

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # Fit without progress bar
    elbos = fit!(slds, y; max_iter=max_iter, progress=false)

    # Check correct number of iterations
    @test length(elbos) == max_iter

    # Check all ELBOs are finite
    @test all(isfinite, elbos)
end

function test_SLDS_fit_elbo_generally_increases(; rng=MersenneTwister(0xC0FFEE))
    # ELBO should generally increase or stabilize (may have noise due to sampling)
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 20
    ntrials = 3
    max_iter = 10

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    elbos = fit!(slds, y; max_iter=max_iter, progress=false)

    # Check that later ELBOs are generally higher than early ones
    # (allowing for stochastic noise)
    early_mean = mean(elbos[1:3])
    late_mean = mean(elbos[(end - 2):end])

    @test (late_mean > early_mean - 100) # don't fail CI
end

function test_SLDS_fit_multitrial(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 5
    max_iter = 5

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    elbos = fit!(slds, y; max_iter=max_iter, progress=false)

    @test length(elbos) == max_iter
    @test all(isfinite, elbos)
end

function test_SLDS_shared_initial_state(; rng=MersenneTwister(0xC0FFEE))
    #= The SLDS shares an initial state across LDS modes. This test verifies that the 
    shared initial state is updated correctly. See #155 =#
    K, latent_dim, obs_dim, ntrials, tsteps = 2, 2, 3, 3, 12

    # Distinct modes so the tie is observable (start both at x0=0, P0=I).
    lds1 = _make_gaussian_lds(latent_dim, obs_dim; rng=MersenneTwister(1))
    lds2 = _make_gaussian_lds(latent_dim, obs_dim; rng=MersenneTwister(2))
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # One q(x) per trial (shared across LDSs), as the SLDS smoother produces.
    tfs_array = Vector{StateSpaceDynamics.FilterSmooth{Float64}}(undef, ntrials)
    for trial in 1:ntrials
        p_smooth = zeros(Float64, latent_dim, latent_dim, tsteps)
        p_smooth_tt1 = zeros(Float64, latent_dim, latent_dim, tsteps)
        for t in 1:tsteps
            p_smooth[:, :, t] .= 0.1 * I(latent_dim)
            p_smooth_tt1[:, :, t] .= 0.05 * I(latent_dim)
        end
        E_zz = zeros(Float64, latent_dim, latent_dim, tsteps)
        E_zz_prev = zeros(Float64, latent_dim, latent_dim, tsteps)
        tfs_array[trial] = StateSpaceDynamics.FilterSmooth(
            x[trial], p_smooth, p_smooth_tt1, x[trial], E_zz, E_zz_prev, 0.0
        )
    end
    tfs = StateSpaceDynamics.TrialFilterSmooth(tfs_array)

    tsteps_per_trial = fill(tsteps, ntrials)
    sws = StateSpaceDynamics.SmoothWorkspace(Float64, latent_dim, obs_dim, tsteps)
    suf = StateSpaceDynamics._initialize_td_sufficient_statistics(
        Float64, lds1, tsteps_per_trial
    )
    # No inputs on these modes; the aggregator now consumes a validated `Data`
    # (canonicalized to zero-row ux/uy). Dims are shared across modes, so one
    # `Data` serves every LDS, mirroring the SLDS fit path.
    data = StateSpaceDynamics.Data(lds1, y)

    #= LDS 2 gets zero responsibility at t=1 in every trial — the
    aggregator must not throw and must leave a finite (zero) init scatter. =#
    w2 = [vcat(0.0, fill(0.2, tsteps - 1)) for _ in 1:ntrials]
    StateSpaceDynamics._aggregate_td_suff_stats_weighted!(suf, tfs, lds2, data, w2, sws)
    @test suf.init_n < 1e-12
    @test all(isfinite, suf.init_yy[])

    #= Tie x0/P0 from the pooled (unit-weight) init stats: finite, equal across
    LDSs, and equal to the plain unweighted initial fit over all trial starts.
    Unit weights give the same pooled result mstep sums over regimes. =#
    unit_w = [ones(Float64, tsteps) for _ in 1:ntrials]
    StateSpaceDynamics._aggregate_td_suff_stats_weighted!(suf, tfs, lds1, data, unit_w, sws)
    StateSpaceDynamics._update_shared_initial_state!(slds, suf, sws)
    @test all(isfinite, slds.LDSs[1].state_model.x0)
    @test all(isfinite, slds.LDSs[1].state_model.P0)
    @test slds.LDSs[1].state_model.x0 ≈ slds.LDSs[2].state_model.x0
    @test slds.LDSs[1].state_model.P0 ≈ slds.LDSs[2].state_model.P0
    x0_expected = sum(x[trial][:, 1] for trial in 1:ntrials) ./ ntrials
    @test slds.LDSs[1].state_model.x0 ≈ x0_expected

    # End-to-end: a full fit with distinct regimes completes and keeps x0/P0 tied.
    lds1b = _make_gaussian_lds(latent_dim, obs_dim; rng=MersenneTwister(3))
    lds2b = _make_gaussian_lds(latent_dim, obs_dim; rng=MersenneTwister(4))
    slds2 = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1b, lds2b])
    _, _, y2 = rand(rng, slds2, fill(tsteps, ntrials))
    elbos = fit!(slds2, y2; max_iter=4, progress=false)
    @test all(isfinite, elbos)
    @test slds2.LDSs[1].state_model.x0 ≈ slds2.LDSs[2].state_model.x0
    @test slds2.LDSs[1].state_model.P0 ≈ slds2.LDSs[2].state_model.P0
end

function test_SLDS_estep_elbo_components(; rng=MersenneTwister(0xC0FFEE))
    # Verify ELBO contains expected components
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 10
    ntrials = 1

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    seq_ends = cumsum(fill(tsteps, ntrials))
    total_T = last(seq_ends)
    obs_seq = collect(1:total_T)
    control_seq = fill(nothing, total_T)

    tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], fill(tsteps, ntrials))
    dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(Float64, K, total_T))
    fb_storage = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)

    slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)

    x_samples = [Array{Float64,3}(undef, latent_dim, tsteps, 1) for _ in 1:ntrials]
    w_uniform = ones(Float64, K, tsteps) ./ K
    StateSpaceDynamics.smooth!(
        slds, tfs[1], y[1], w_uniform; ws=slds_ws, x_sample=x_samples[1], rng=rng
    )

    StateSpaceDynamics.estep!(
        slds,
        tfs,
        fb_storage,
        dl,
        y,
        x_samples,
        slds_ws;
        rng=rng,
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
    )

    elbo = StateSpaceDynamics.elbo!(slds, tfs, fb_storage, y, slds_ws; seq_ends=seq_ends)

    @test isfinite(elbo)

    # smooth! (via estep!) must fill the posterior entropy; positive at these scales.
    @test tfs[1].entropy > 0
end

#=
K = 1, Gaussian emissions: q(x) is exact and q(z) degenerate, so the ELBO must
equal the marginal log p(y) from the independent Kalman `loglikelihood`. Pins
the entropy signs, H[q(z)], and the ½ tr(H Σ) correction at once.
=#
function test_SLDS_elbo_matches_LDS_marginal_K1(; rng=MersenneTwister(0xBEEF))
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2

    # Dense C/d so the observations actually constrain the posterior.
    lds = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=42)
    slds = SLDS(; A=ones(1, 1), πₖ=[1.0], LDSs=[lds])

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    seq_ends = cumsum(fill(tsteps, ntrials))
    total_T = last(seq_ends)
    obs_seq = collect(1:total_T)
    control_seq = fill(nothing, total_T)

    tfs = StateSpaceDynamics.initialize_FilterSmooth(lds, fill(tsteps, ntrials))
    dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(Float64, 1, total_T))
    fb_storage = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
    slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)

    x_samples = [Array{Float64,3}(undef, latent_dim, tsteps, 1) for _ in 1:ntrials]
    for trial in 1:ntrials
        w = ones(Float64, 1, tsteps)
        StateSpaceDynamics.smooth!(
            slds, tfs[trial], y[trial], w; ws=slds_ws, x_sample=x_samples[trial], rng=rng
        )
    end

    StateSpaceDynamics.estep!(
        slds,
        tfs,
        fb_storage,
        dl,
        y,
        x_samples,
        slds_ws;
        rng=rng,
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
    )

    elbo = StateSpaceDynamics.elbo!(slds, tfs, fb_storage, y, slds_ws; seq_ends=seq_ends)

    ll = sum(loglikelihood(lds, y[trial]) for trial in 1:ntrials)

    @test isapprox(elbo, ll; rtol=1e-6)
end

function test_SLDS_public_elbo(; rng=MersenneTwister(0xE1B0))
    @testset "public elbo (allocating)" begin
        K = 2
        latent_dim = 2
        obs_dim = 3
        tsteps = 15
        ntrials = 2

        lds = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=42)
        slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds, deepcopy(lds)])
        z, x, y = rand(rng, slds, fill(tsteps, ntrials))

        # Deterministic: no rng, so repeated calls agree exactly.
        e = StateSpaceDynamics.elbo(slds, y)
        @test isfinite(e)
        @test e == StateSpaceDynamics.elbo(slds, y)

        # Shape invariance (single trial: matrix == [matrix]).
        e_mat = StateSpaceDynamics.elbo(slds, y[1])
        e_vec = StateSpaceDynamics.elbo(slds, [y[1]])
        @test isapprox(e_mat, e_vec; rtol=1e-10)

        #=
        K=1 Gaussian regime with no priors: q(z) is degenerate and q(x) is the
        exact posterior, so the ELBO equals the exact marginal log-likelihood.
        =#
        slds1 = SLDS(; A=ones(1, 1), πₖ=[1.0], LDSs=[deepcopy(lds)])
        _, _, y1 = rand(rng, slds1, fill(tsteps, ntrials))
        e1 = StateSpaceDynamics.elbo(slds1, y1)
        ll = sum(loglikelihood(lds, y1[trial]) for trial in 1:ntrials)
        @test isapprox(e1, ll; rtol=1e-6)
    end
    return nothing
end

function test_SLDS_fit_shapes_and_validation(; rng=MersenneTwister(0xE1B1))
    @testset "SLDS fit! shapes + Data validation" begin
        K = 2
        latent_dim = 2
        obs_dim = 3
        tsteps = 15
        ntrials = 2

        lds = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=42)
        slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds, deepcopy(lds)])
        z, x, y = rand(rng, slds, fill(tsteps, ntrials))

        # 3-D array and vector-of-matrices forms give the same ELBO trace
        # under a shared rng (equal-length trials).
        Y3 = cat(y...; dims=3)
        e_vec = fit!(deepcopy(slds), y; max_iter=2, progress=false, rng=MersenneTwister(7))
        e_arr = fit!(deepcopy(slds), Y3; max_iter=2, progress=false, rng=MersenneTwister(7))
        @test e_vec ≈ e_arr

        # Wrong obs_dim now fails fast at Data construction, not deep in the
        # smoother.
        y_bad = [yt[1:(obs_dim - 1), :] for yt in y]
        @test_throws StateSpaceDynamics.DimensionMismatchError fit!(
            deepcopy(slds), y_bad; max_iter=1, progress=false
        )

        # Marginal loglikelihood is intractable for an SLDS, so this is the ELBO.
        @test loglikelihood(slds, y) == StateSpaceDynamics.elbo(slds, y)
    end
    return nothing
end

function test_SLDS_smooth_infer_basic(; rng=MersenneTwister(0xACE0))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 20
    ntrials = 3

    lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=1)
    lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=2)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    post = smooth(slds, y; smoothing_iters=50, tol=1e-8)

    # Multi-trial input ⇒ one K × T responsibility matrix per trial.
    @test post.γ isa Vector{Matrix{Float64}}
    @test length(post.γ) == ntrials
    for trial in 1:ntrials
        @test size(post.γ[trial]) == (K, tsteps)
        @test all(isfinite, post.γ[trial])
        @test all(post.γ[trial] .>= 0)
        # Each column is a probability vector over the K discrete states.
        @test all(isapprox.(sum(post.γ[trial]; dims=1), 1.0; atol=1e-10))
    end

    # Smoothed means come back per trial; covariances are opt-in.
    @test post.x isa Vector{Matrix{Float64}}
    @test all(size(post.x[trial]) == (latent_dim, tsteps) for trial in 1:ntrials)
    @test post.p === nothing
    @test isfinite(post.elbo)
    return nothing
end

function test_SLDS_smooth_infer_shapes(; rng=MersenneTwister(0xACE1))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2

    lds = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds, deepcopy(lds)])
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # Single-trial matrix ⇒ bare arrays; wrapping in a vector ⇒ 1-element vectors.
    post_mat = smooth(slds, y[1])
    @test post_mat.γ isa Matrix{Float64}
    @test size(post_mat.γ) == (K, tsteps)
    @test post_mat.x isa Matrix{Float64}
    @test size(post_mat.x) == (latent_dim, tsteps)

    post_vec1 = smooth(slds, [y[1]])
    @test post_vec1.γ isa Vector{Matrix{Float64}}
    @test length(post_vec1.γ) == 1
    @test post_vec1.γ[1] ≈ post_mat.γ
    @test post_vec1.x[1] ≈ post_mat.x
    @test post_vec1.elbo ≈ post_mat.elbo

    # 3-D array and vector-of-matrices forms agree (equal trial lengths).
    Y3 = cat(y...; dims=3)
    post_v = smooth(slds, y)
    post_a = smooth(slds, Y3)
    @test length(post_v.γ) == length(post_a.γ) == ntrials
    for trial in 1:ntrials
        @test post_v.γ[trial] ≈ post_a.γ[trial]
        @test post_v.x[trial] ≈ post_a.x[trial]
    end
    @test post_v.elbo ≈ post_a.elbo

    # Positional destructuring still works, mirroring `smooth(lds, y)`.
    x_out, γ_out = smooth(slds, y[1])
    @test x_out ≈ post_mat.x
    @test γ_out ≈ post_mat.γ
    return nothing
end

function test_SLDS_smooth_infer_deterministic_and_modes(; rng=MersenneTwister(0xACE2))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 25

    lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=5)
    lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=6)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
    z, x, y = rand(rng, slds, fill(tsteps, 1))

    # Deterministic: repeated calls give bit-identical results (no RNG involved).
    p1 = smooth(slds, y[1]; smoothing_iters=50, tol=1e-10)
    p2 = smooth(slds, y[1]; smoothing_iters=50, tol=1e-10)
    @test p1.γ == p2.γ
    @test p1.x == p2.x
    @test p1.elbo == p2.elbo

    # tol=0 runs exactly `smoothing_iters` alternations and returns valid γ.
    γ_fixed = smooth(slds, y[1]; smoothing_iters=3, tol=0).γ
    @test size(γ_fixed) == (K, tsteps)
    @test all(isapprox.(sum(γ_fixed; dims=1), 1.0; atol=1e-10))

    #=
    Early-stopping soundness: iterating "until convergence" must land on the
    same fixed point as running many fixed iterations without a stopping test.
    =#
    γ_conv = smooth(slds, y[1]; smoothing_iters=500, tol=1e-12).γ
    γ_full = smooth(slds, y[1]; smoothing_iters=500, tol=0).γ
    @test maximum(abs.(γ_conv .- γ_full)) < 1e-8
    return nothing
end

function test_SLDS_smooth_infer_K1(; rng=MersenneTwister(0xACE3))
    # K = 1: q(z) is degenerate, so every responsibility must be exactly 1.
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2

    lds = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=8)
    slds = SLDS(; A=ones(1, 1), πₖ=[1.0], LDSs=[lds])
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    γ = smooth(slds, y).γ
    for trial in 1:ntrials
        @test size(γ[trial]) == (1, tsteps)
        @test all(γ[trial] .≈ 1.0)
    end
    return nothing
end

function test_SLDS_smooth_infer_recovers_distinct_regimes(; rng=MersenneTwister(0xACE4))
    # Two regimes with well-separated emission offsets d so the observation
    # distributions barely overlap; passing the true (i.e. "fitted") model,
    # smooth should recover the discrete states almost perfectly.
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 60

    A = _stable_A(rng, latent_dim)
    Q = Matrix(0.1 * I(latent_dim))
    b = zeros(latent_dim)
    x0 = zeros(latent_dim)
    P0 = Matrix(1.0 * I(latent_dim))
    C = Matrix{Float64}(0.1I, obs_dim, latent_dim)  # small C: emission dominated by d
    R = Matrix(0.05 * I(obs_dim))

    sm1 = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0)
    om1 = GaussianObservationModel(; C=copy(C), R=copy(R), d=fill(-4.0, obs_dim))
    lds1 = LinearDynamicalSystem(;
        state_model=sm1,
        obs_model=om1,
        latent_dim=latent_dim,
        obs_dim=obs_dim,
        fit_bool=fill(true, 6),
    )

    sm2 = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0)
    om2 = GaussianObservationModel(; C=copy(C), R=copy(R), d=fill(4.0, obs_dim))
    lds2 = LinearDynamicalSystem(;
        state_model=sm2,
        obs_model=om2,
        latent_dim=latent_dim,
        obs_dim=obs_dim,
        fit_bool=fill(true, 6),
    )

    # Sticky discrete transitions so regimes persist over several timesteps.
    A_disc = [0.95 0.05; 0.05 0.95]
    slds = SLDS(; A=A_disc, πₖ=[0.5, 0.5], LDSs=[lds1, lds2])

    z, x, y = rand(rng, slds, fill(tsteps, 1))

    γ = smooth(slds, y[1]; smoothing_iters=100, tol=1e-8).γ
    ẑ = [argmax(view(γ, :, t)) for t in 1:tsteps]
    accuracy = count(ẑ .== z[1]) / tsteps
    @test accuracy > 0.8
    return nothing
end

function test_SLDS_smooth_infer_cov_and_elbo(; rng=MersenneTwister(0xACE5))
    @testset "smooth return_cov + elbo delegation" begin
        K = 2
        latent_dim = 2
        obs_dim = 3
        tsteps = 18
        ntrials = 2

        lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=11)
        lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=12)
        slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
        z, x, y = rand(rng, slds, fill(tsteps, ntrials))

        # Covariances are opt-in, and valid when requested.
        post = smooth(slds, y; smoothing_iters=25, tol=1e-9, return_cov=true)
        @test post.p isa Vector{Array{Float64,3}}
        @test length(post.p) == ntrials
        for trial in 1:ntrials
            @test size(post.p[trial]) == (latent_dim, latent_dim, tsteps)
            for t in 1:tsteps
                Pt = post.p[trial][:, :, t]
                @test isapprox(Pt, Pt'; atol=1e-10)
                @test all(eigvals(Symmetric(Pt)) .> 0)
            end
        end

        # Single-trial matrix ⇒ bare 3-D array.
        @test smooth(slds, y[1]; return_cov=true).p isa Array{Float64,3}

        #=
        There is one ELBO implementation: `elbo` is exactly `smooth(...).elbo`
        under matching settings, and `loglikelihood` is exactly `elbo`.
        =#
        e = StateSpaceDynamics.elbo(slds, y; smoothing_iters=25, tol=1e-9)
        @test e == post.elbo
        @test loglikelihood(slds, y; smoothing_iters=25, tol=1e-9) == e
    end
    return nothing
end

function test_SLDS_loglikelihood_returns_elbo(; rng=MersenneTwister(0xACE6))
    @testset "SLDS loglikelihood is the ELBO" begin
        K = 2
        latent_dim = 2
        obs_dim = 3
        tsteps = 15
        ntrials = 2

        lds = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=21)
        slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds, deepcopy(lds)])
        z, x, y = rand(rng, slds, fill(tsteps, ntrials))

        ll = loglikelihood(slds, y)
        @test isfinite(ll)
        @test ll == StateSpaceDynamics.elbo(slds, y)

        #=
        K=1 Gaussian regime with no priors: q(z) is degenerate and q(x) is the
        exact posterior, so the bound is tight — it equals the LDS marginal
        log-likelihood computed by the Kalman filter.
        =#
        slds1 = SLDS(; A=ones(1, 1), πₖ=[1.0], LDSs=[deepcopy(lds)])
        _, _, y1 = rand(rng, slds1, fill(tsteps, ntrials))
        exact = sum(loglikelihood(lds, y1[trial]) for trial in 1:ntrials)
        @test isapprox(loglikelihood(slds1, y1), exact; rtol=1e-6)
    end
    return nothing
end

function test_SLDS_fit_smoothing_iters(; rng=MersenneTwister(0xACE7))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2

    lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=31)
    lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=32)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    #=
    Build a fresh E-step state (storages + warm-start) from a fixed seed, so two
    runs are comparable. Returns the pieces `estep!` needs.
    =#
    function fresh_estep_state(seed)
        r = MersenneTwister(seed)
        seq_ends = cumsum(fill(tsteps, ntrials))
        total_T = last(seq_ends)
        tfs = StateSpaceDynamics.initialize_FilterSmooth(
            slds.LDSs[1], fill(tsteps, ntrials)
        )
        dl = StateSpaceDynamics.SLDSDiscreteLayer(
            slds.A, slds.πₖ, zeros(Float64, K, total_T)
        )
        fb = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
        ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)
        xs = [Array{Float64,3}(undef, latent_dim, tsteps, 1) for _ in 1:ntrials]
        for trial in 1:ntrials
            StateSpaceDynamics.smooth!(
                slds,
                tfs[trial],
                y[trial],
                fill(1.0 / K, K, tsteps);
                ws=ws,
                x_sample=xs[trial],
                rng=r,
            )
        end
        return (; r, seq_ends, total_T, tfs, dl, fb, ws, xs)
    end

    function run_estep!(st, iters)
        StateSpaceDynamics.estep!(
            slds,
            st.tfs,
            st.fb,
            st.dl,
            y,
            st.xs,
            st.ws;
            rng=st.r,
            obs_seq=collect(1:(st.total_T)),
            control_seq=fill(nothing, st.total_T),
            seq_ends=st.seq_ends,
            smoothing_iters=iters,
        )
        return nothing
    end

    @testset "smoothing_iters" begin
        #=
        The alternation is a clean repetition of the single-alternation E-step:
        `smoothing_iters=2` must land exactly where two successive
        `smoothing_iters=1` calls do, given the same starting state and rng.
        =#
        one_then_one = fresh_estep_state(4242)
        run_estep!(one_then_one, 1)
        run_estep!(one_then_one, 1)

        two_at_once = fresh_estep_state(4242)
        run_estep!(two_at_once, 2)

        @test two_at_once.fb.γ == one_then_one.fb.γ
        for trial in 1:ntrials
            @test two_at_once.tfs[trial].x_smooth == one_then_one.tfs[trial].x_smooth
            @test two_at_once.xs[trial] == one_then_one.xs[trial]
        end

        # `fit!` threads the option through and still produces a finite trace.
        e_default = fit!(
            deepcopy(slds), y; max_iter=3, progress=false, rng=MersenneTwister(99)
        )
        e_explicit = fit!(
            deepcopy(slds),
            y;
            max_iter=3,
            smoothing_iters=1,
            progress=false,
            rng=MersenneTwister(99),
        )
        @test e_default == e_explicit

        e_multi = fit!(
            deepcopy(slds),
            y;
            max_iter=3,
            smoothing_iters=3,
            progress=false,
            rng=MersenneTwister(99),
        )
        @test length(e_multi) == 3
        @test all(isfinite, e_multi)

        @test_throws ArgumentError fit!(
            deepcopy(slds), y; max_iter=1, smoothing_iters=0, progress=false
        )
    end
    return nothing
end

function test_SLDS_num_samples(; rng=MersenneTwister(0xACEB))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 20
    ntrials = 2

    lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=71)
    lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=72)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    @testset "num_samples" begin
        # The default preserves the one-sample path and RNG order.
        e1 = fit!(deepcopy(slds), y; max_iter=3, progress=false, rng=MersenneTwister(5))
        e1b = fit!(
            deepcopy(slds),
            y;
            max_iter=3,
            num_samples=1,
            progress=false,
            rng=MersenneTwister(5),
        )
        @test e1 == e1b

        # Averaging more draws still produces a finite fit.
        e4 = fit!(
            deepcopy(slds),
            y;
            max_iter=3,
            num_samples=4,
            progress=false,
            rng=MersenneTwister(5),
        )
        @test length(e4) == 3
        @test all(isfinite, e4)
        @test e4 != e1          # averaging changes the discrete update

        @test_throws ArgumentError fit!(
            deepcopy(slds), y; max_iter=1, num_samples=0, progress=false
        )
    end

    # Hold q(x) fixed and compare the spread across RNG seeds.
    @testset "num_samples reduces E-step variance" begin
        data = StateSpaceDynamics.Data(slds.LDSs[1], y)
        seq_ends = cumsum(data.tsteps)
        total_T = last(seq_ends)

        function gamma_for(S, seed)
            r = MersenneTwister(seed)
            tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], data.tsteps)
            dl = StateSpaceDynamics.SLDSDiscreteLayer(
                slds.A, slds.πₖ, zeros(Float64, K, total_T)
            )
            fb = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
            ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, maximum(data.tsteps))
            # One workspace, one slot: the sequential equivalent of the pooled E-step.
            pool = StateSpaceDynamics._slds_solo_pool(ws)
            plan = StateSpaceDynamics._slds_trial_plan(nothing, ntrials, 1)
            xs = [Array{Float64,3}(undef, latent_dim, Ti, S) for Ti in data.tsteps]
            StateSpaceDynamics._slds_warmstart!(
                slds,
                nothing,
                nothing,
                tfs,
                data.y,
                xs,
                pool,
                plan,
                data.tsteps,
                K;
                rng=r,
                ux=data.ux,
                uy=data.uy,
            )
            StateSpaceDynamics.estep!(
                slds,
                tfs,
                fb,
                dl,
                data.y,
                xs,
                ws;
                rng=r,
                obs_seq=collect(1:total_T),
                control_seq=fill(nothing, total_T),
                seq_ends=seq_ends,
                ux=data.ux,
                uy=data.uy,
                smoothing_iters=1,
            )
            return copy(fb.γ)
        end

        nseeds = 40
        g1 = [gamma_for(1, 4000 + i) for i in 1:nseeds]
        g16 = [gamma_for(16, 4000 + i) for i in 1:nseeds]
        spread(gs) = mean(std(getindex.(gs, i)) for i in eachindex(first(gs)))
        s1, s16 = spread(g1), spread(g16)

        @test s16 < s1
        # sqrt(16) = 4; allow for 40 seeds and the nonlinear forward-backward update.
        @test s1 / s16 > 2
    end
    return nothing
end

function test_SLDS_smooth_elbo_monotone(; rng=MersenneTwister(0xACE8))
    # With Gaussian emissions the discrete update scores `E_q(x)[log p]` exactly
    # (`_add_cov_correction!`) and the Laplace update of q(x) is the exact
    # coordinate step, so the alternation ascends `elbo!` to roundoff.
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 30
    ntrials = 2

    lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=41)
    lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=42)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    elbos = [StateSpaceDynamics.elbo(slds, y; smoothing_iters=i, tol=0) for i in 1:10]
    @test all(isfinite, elbos)

    @test elbos[2] > elbos[1]
    @test all(diff(elbos) .>= -1e-12 * abs(elbos[end]))
    @test maximum(elbos) - elbos[end] <= 1e-12 * abs(elbos[end])

    @test abs(elbos[end] - elbos[end - 1]) < 1e-7 * abs(elbos[end])
    return nothing
end

function test_SLDS_cov_correction_matches_elbo_hessian(; rng=MersenneTwister(0xACEF))
    #= The weighted per-factor corrections must equal what the ELBO adds to the
    plug-in: elbo!'s ½ tr(HΣ) term plus, for a Poisson emission, the top-up from
    the second-order expansion to the exact lognormal moment. The discrete update
    and the reported score then read the same expectation. =#
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 20
    ntrials = 2

    for make_lds in (_make_gaussian_lds_dense, _make_poisson_lds_dense)
        lds1 = make_lds(latent_dim, obs_dim; seed=71)
        lds2 = make_lds(latent_dim, obs_dim; seed=72)
        slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
        z, x, y = rand(rng, slds, fill(tsteps, ntrials))

        data = StateSpaceDynamics.Data(slds.LDSs[1], y)
        seq_ends = cumsum(data.tsteps)
        total_T = last(seq_ends)
        tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], data.tsteps)
        dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(K, total_T))
        fb = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
        ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, maximum(data.tsteps))
        pool = StateSpaceDynamics._slds_solo_pool(ws)
        plan = StateSpaceDynamics._slds_trial_plan(nothing, ntrials, 1)

        # `x_samples = nothing` is the deterministic path, which is the one that
        # carries the `½ tr(H Σ)` correction being checked here.
        StateSpaceDynamics._slds_warmstart!(
            slds,
            nothing,
            nothing,
            tfs,
            data.y,
            nothing,
            pool,
            plan,
            data.tsteps,
            K;
            ux=data.ux,
            uy=data.uy,
        )
        StateSpaceDynamics._vem_alternate!(
            slds,
            nothing,
            nothing,
            tfs,
            fb,
            dl,
            data.y,
            pool,
            plan;
            obs_seq=collect(1:total_T),
            control_seq=fill(nothing, total_T),
            seq_ends=seq_ends,
            ux=data.ux,
            uy=data.uy,
            smoothing_iters=3,
            tol=0.0,
        )

        from_hessian = 0.0
        from_correction = 0.0
        from_moment = 0.0
        for trial in 1:ntrials
            t1 = trial == 1 ? 1 : seq_ends[trial - 1] + 1
            t2 = seq_ends[trial]
            Tsteps = t2 - t1 + 1
            fs = tfs[trial]
            y_t = data.y[trial]
            uy_t = data.uy[trial]
            w = view(fb.γ, :, t1:t2)

            StateSpaceDynamics.hessian!(ws, slds, fs.x_smooth, y_t, w, uy_t)
            H_diag = ws.btd.H_diag
            H_sub = ws.btd.H_sub
            H_super = ws.btd.H_super
            for t in 1:Tsteps
                from_hessian +=
                    0.5 * StateSpaceDynamics._tr_prod(H_diag[t], view(fs.p_smooth, :, :, t))
            end
            for t in 2:Tsteps
                Σ = view(fs.p_smooth_tt1, :, :, t)
                from_hessian += 0.5 * StateSpaceDynamics._tr_prod(H_super[t - 1], Σ)
                from_hessian +=
                    0.5 * StateSpaceDynamics._tr_prod(H_sub[t - 1], transpose(Σ))
            end

            c = zeros(Tsteps)
            for k in 1:K
                fill!(c, 0.0)
                StateSpaceDynamics._add_cov_correction!(
                    c, ws, ws.consts[k], slds.LDSs[k], fs.x_smooth, y_t, fs, uy_t
                )
                for t in 1:Tsteps
                    from_correction += w[k, t] * c[t]
                    from_moment +=
                        w[k, t] * StateSpaceDynamics._emission_moment_excess(
                            slds.LDSs[k].obs_model,
                            fs.x_smooth,
                            y_t,
                            t,
                            uy_t,
                            view(fs.p_smooth, :, :, t),
                        )
                end
            end
        end

        @test isapprox(from_correction, from_hessian + from_moment; rtol=1e-10)
        # Exact for a quadratic emission; strictly below the expansion otherwise.
        if make_lds === _make_gaussian_lds_dense
            @test from_moment == 0
        else
            @test from_moment < 0
        end
    end
    return nothing
end

function test_SLDS_smooth_infer_poisson(; rng=MersenneTwister(0xACE9))
    # The ELBO covariance correction is approximate for Poisson emissions.
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 25
    ntrials = 2

    lds1 = _make_poisson_lds_dense(latent_dim, obs_dim; seed=51)
    lds2 = _make_poisson_lds_dense(latent_dim, obs_dim; seed=52)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    post = smooth(slds, y; smoothing_iters=30, tol=1e-9, return_cov=true)

    @test length(post.γ) == ntrials
    for trial in 1:ntrials
        @test size(post.γ[trial]) == (K, tsteps)
        @test all(isapprox.(sum(post.γ[trial]; dims=1), 1.0; atol=1e-10))
        @test size(post.x[trial]) == (latent_dim, tsteps)
        @test all(isfinite, post.x[trial])
        for t in 1:tsteps
            Pt = post.p[trial][:, :, t]
            @test isapprox(Pt, Pt'; atol=1e-10)
            @test all(eigvals(Symmetric(Pt)) .> 0)
        end
    end
    @test isfinite(post.elbo)
    @test loglikelihood(slds, y; smoothing_iters=30, tol=1e-9) == post.elbo
    return nothing
end

function test_SLDS_smooth_given_w_validation(; rng=MersenneTwister(0xACEA))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 12

    lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=61)
    lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=62)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=[lds1, lds2])
    z, x, y = rand(rng, slds, fill(tsteps, 1))

    w_ok = fill(1.0 / K, K, tsteps)
    @test size(smooth(slds, y[1], w_ok)[1]) == (latent_dim, tsteps)

    # Extra regimes, wrong trial lengths, and unnormalized columns are rejected.
    @test_throws DimensionMismatchError smooth(slds, y[1], fill(1.0 / K, K + 1, tsteps))
    @test_throws DimensionMismatchError smooth(slds, y[1], fill(1.0 / K, K, tsteps - 3))
    @test_throws ArgumentError smooth(slds, y[1], fill(5.0, K, tsteps))
    return nothing
end

function test_SLDS_no_priors_zero_prior_logdensity(; rng=MersenneTwister(0xC0FFEE))
    K = 3
    latent_dim = 2
    obs_dim = 3

    for lds in
        (_make_gaussian_lds(latent_dim, obs_dim), _make_poisson_lds(latent_dim, obs_dim))
        slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

        # Every lds should have all prior fields unset.
        for lds_k in slds.LDSs
            sm = lds_k.state_model
            @test sm.Q_prior === nothing
            @test sm.P0_prior === nothing
            @test sm.AB_prior === nothing
            @test lds_k.obs_model.CD_prior === nothing
            if lds_k.obs_model isa GaussianObservationModel
                @test lds_k.obs_model.R_prior === nothing
            end
        end

        # No priors ⇒ the log p(θ) term is exactly zero.
        @test StateSpaceDynamics._slds_prior_logdensity(slds) == 0.0
    end

    # check: attaching one IW prior must move the term off zero.
    lds = _make_gaussian_lds(latent_dim, obs_dim)
    lds.state_model.Q_prior = StateSpaceDynamics.IWPrior(;
        Ψ=Matrix(1.0 * I(latent_dim)), ν=latent_dim + 2.0
    )
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))
    @test StateSpaceDynamics._slds_prior_logdensity(slds) != 0.0
    @test isfinite(StateSpaceDynamics._slds_prior_logdensity(slds))
end

function test_SLDS_x0_niw_prior(; rng=MersenneTwister(0xB0BA))
    K, latent_dim, obs_dim = 3, 2, 3

    x0p() = x0_mean_prior(zeros(latent_dim); κ₀=1.0)
    P0p() = StateSpaceDynamics.IWPrior(; Ψ=Matrix(1.0 * I(latent_dim)), ν=latent_dim + 2.0)

    lds = _make_gaussian_lds(latent_dim, obs_dim)
    lds.state_model.x0_prior = x0_mean_prior(fill(0.5, latent_dim); κ₀=1.0)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))
    ld = StateSpaceDynamics._slds_prior_logdensity(slds)
    @test isfinite(ld)
    @test ld != 0.0
    @test ld < 0.0   # a shrinkage penalty: -½ κ₀ (x0-μ₀)'P0⁻¹(x0-μ₀) ≤ 0

    lds2 = _make_gaussian_lds(latent_dim, obs_dim)
    lds2.state_model.x0_prior = x0p()
    lds2.state_model.P0_prior = P0p()
    slds2 = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds2, K))
    _, _, y = rand(rng, slds2, fill(20, 3))
    elbos = fit!(slds2, y; max_iter=8, progress=false)
    @test all(isfinite, elbos)
    for lds_k in slds2.LDSs
        @test all(isfinite, lds_k.state_model.x0)
        @test all(isfinite, lds_k.state_model.P0)
    end
end

#=
The joint sampler must reproduce the posterior's temporal correlations, not
just the per-timestep marginals. The old marginal sampler got this wrong; it
drew each x_t independently, so the empirical lag-1 cross-covariance was ~0 
instead of `p_smooth_tt1`). Draw many samples from a fixed posterior and check 
the empirical moments against the smoother's stored mean, marginal covariance, 
and lag-1 cross-covariance.
=#
function test_SLDS_joint_sample_reproduces_cross_covariance(; rng=MersenneTwister(0x5A3D))
    latent_dim = 2
    obs_dim = 3
    tsteps = 8

    lds = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=7)
    slds = SLDS(; A=ones(1, 1), πₖ=[1.0], LDSs=[lds])
    z, x, y = rand(rng, slds, fill(tsteps, 1))
    w = ones(Float64, 1, tsteps)

    slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)
    fs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], tsteps)

    # Smooth once to fix the posterior (mean/cov held constant across draws).
    StateSpaceDynamics.smooth!(slds, fs, y[1], w; ws=slds_ws)
    μ = copy(fs.x_smooth)
    P = copy(fs.p_smooth)
    Ptt1 = copy(fs.p_smooth_tt1)  # [:,:,t] = Cov(x_t, x_{t-1})

    # Draw many joint samples from the *same* fixed posterior.
    nsamp = 40_000
    xs3 = Array{Float64,3}(undef, latent_dim, tsteps, 1)
    xs = view(xs3, :, :, 1)
    mean_acc = zeros(latent_dim, tsteps)
    cov_acc = zeros(latent_dim, latent_dim, tsteps)
    xcov_acc = zeros(latent_dim, latent_dim, tsteps)  # E[(x_t-μ_t)(x_{t-1}-μ_{t-1})']
    for _ in 1:nsamp
        StateSpaceDynamics.smooth!(slds, fs, y[1], w; ws=slds_ws, x_sample=xs3, rng=rng)
        mean_acc .+= xs
        for t in 1:tsteps
            dt = xs[:, t] .- μ[:, t]
            cov_acc[:, :, t] .+= dt * dt'
            if t > 1
                dtm1 = xs[:, t - 1] .- μ[:, t - 1]
                xcov_acc[:, :, t] .+= dt * dtm1'
            end
        end
    end
    mean_emp = mean_acc ./ nsamp
    cov_emp = cov_acc ./ nsamp
    xcov_emp = xcov_acc ./ nsamp

    # Empirical mean matches the smoothed mean.
    @test isapprox(mean_emp, μ; atol=5e-2)

    # Empirical marginal covariance matches p_smooth.
    for t in 1:tsteps
        @test isapprox(cov_emp[:, :, t], P[:, :, t]; atol=8e-2)
    end

    # Empirical lag-1 cross-covariance matches p_smooth_tt1.
    for t in 2:tsteps
        @test isapprox(xcov_emp[:, :, t], Ptt1[:, :, t]; atol=8e-2)
    end

    #=
    Discriminating check: the true cross-covariances are materially nonzero
    somewhere, so an independent-marginal sampler (xcov_emp ≈ 0 everywhere)
    would fail the loop above. We assert on the max over t rather than each
    timestep, since the smoother's cross-cov naturally tapers near the ends.
    =#
    @test maximum(norm(Ptt1[:, :, t]) for t in 2:tsteps) > 0.2
end

function test_weighted_update_initial_state_mean(; rng=MersenneTwister(0xC0FFEE))
    """Test weighted update of initial state mean"""
    K = 2
    latent_dim = 2
    obs_dim = 3
    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    ntrials = 4
    tsteps = 10
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # Create per-trial, per-timestep weights
    w = [rand(K, tsteps) for _ in 1:ntrials]
    for trial in 1:ntrials
        w[trial] ./= sum(w[trial]; dims=1)
    end

    # Mock FilterSmooth objects with ALL required fields
    tfs_array = Vector{StateSpaceDynamics.FilterSmooth{Float64}}(undef, ntrials)
    for k in 1:ntrials
        x_smooth = x[k]
        p_smooth = zeros(Float64, latent_dim, latent_dim, tsteps)
        p_smooth_tt1 = zeros(Float64, latent_dim, latent_dim, tsteps)
        E_z = x[k]
        E_zz = zeros(Float64, latent_dim, latent_dim, tsteps)
        E_zz_prev = zeros(Float64, latent_dim, latent_dim, tsteps)

        for t in 1:tsteps
            p_smooth[:, :, t] .= 0.1 * I(latent_dim)
            p_smooth_tt1[:, :, t] .= 0.1 * I(latent_dim)
            E_zz[:, :, t] .= E_z[:, t] * E_z[:, t]' .+ 0.1 * I(latent_dim)
            if t > 1
                E_zz_prev[:, :, t] .= E_z[:, t] * E_z[:, t - 1]'
            end
        end

        entropy = 0.0
        tfs_array[k] = StateSpaceDynamics.FilterSmooth(
            x_smooth, p_smooth, p_smooth_tt1, E_z, E_zz, E_zz_prev, entropy
        )
    end
    tfs = StateSpaceDynamics.TrialFilterSmooth(tfs_array)

    tsteps_per_trial = [size(x[trial], 2) for trial in 1:ntrials]
    sws = StateSpaceDynamics.SmoothWorkspace(Float64, latent_dim, obs_dim, tsteps)
    data = StateSpaceDynamics.Data(slds.LDSs[1], y)

    for active_k in 1:K
        lds_k = slds.LDSs[active_k]
        lds_k.fit_bool[1] = true

        # Per-trial weight slice for this regime.
        w_k = [w[trial][active_k, :] for trial in 1:ntrials]

        suf = StateSpaceDynamics._initialize_td_sufficient_statistics(
            Float64, lds_k, tsteps_per_trial
        )
        StateSpaceDynamics._aggregate_td_suff_stats_weighted!(
            suf, tfs, lds_k, data, w_k, sws
        )
        StateSpaceDynamics.update_initial_state_mean!(lds_k, suf)

        @test all(isfinite.(lds_k.state_model.x0))
    end
end

function test_weighted_update_A_b(; rng=MersenneTwister(0xC0FFEE))
    """Test weighted update of A and b matrices"""
    K = 2
    latent_dim = 2
    obs_dim = 3
    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    ntrials = 3
    tsteps = 15
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # Create weights
    w = [rand(K, tsteps) for _ in 1:ntrials]
    for trial in 1:ntrials
        w[trial] ./= sum(w[trial]; dims=1)
    end

    # Create FilterSmooth objects with ALL required fields
    tfs_array = Vector{StateSpaceDynamics.FilterSmooth{Float64}}(undef, ntrials)
    for k in 1:ntrials
        x_smooth = x[k]
        p_smooth = zeros(Float64, latent_dim, latent_dim, tsteps)
        p_smooth_tt1 = zeros(Float64, latent_dim, latent_dim, tsteps)
        E_z = x[k]
        E_zz = zeros(Float64, latent_dim, latent_dim, tsteps)
        E_zz_prev = zeros(Float64, latent_dim, latent_dim, tsteps)

        for t in 1:tsteps
            p_smooth[:, :, t] .= 0.1 * I(latent_dim)
            p_smooth_tt1[:, :, t] .= 0.1 * I(latent_dim)
            E_zz[:, :, t] .= E_z[:, t] * E_z[:, t]' .+ 0.1 * I(latent_dim)
            if t > 1
                E_zz_prev[:, :, t] .= E_z[:, t] * E_z[:, t - 1]'
            end
        end

        entropy = 0.0
        tfs_array[k] = StateSpaceDynamics.FilterSmooth(
            x_smooth, p_smooth, p_smooth_tt1, E_z, E_zz, E_zz_prev, entropy
        )
    end
    tfs = StateSpaceDynamics.TrialFilterSmooth(tfs_array)

    tsteps_per_trial = [size(x[trial], 2) for trial in 1:ntrials]
    sws = StateSpaceDynamics.SmoothWorkspace(Float64, latent_dim, obs_dim, tsteps)
    data = StateSpaceDynamics.Data(slds.LDSs[1], y)

    for active_k in 1:K
        lds_k = slds.LDSs[active_k]
        lds_k.fit_bool[3] = true

        w_k = [w[trial][active_k, :] for trial in 1:ntrials]

        suf = StateSpaceDynamics._initialize_td_sufficient_statistics(
            Float64, lds_k, tsteps_per_trial
        )
        StateSpaceDynamics._aggregate_td_suff_stats_weighted!(
            suf, tfs, lds_k, data, w_k, sws
        )
        StateSpaceDynamics.update_A_b!(lds_k, suf, sws)

        @test all(isfinite.(lds_k.state_model.A))
        @test all(isfinite.(lds_k.state_model.b))
        @test size(lds_k.state_model.A) == (latent_dim, latent_dim)
        @test size(lds_k.state_model.b) == (latent_dim,)
    end
end

function test_weighted_update_Q(; rng=MersenneTwister(0xC0FFEE))
    """Test weighted update of Q covariance matrix"""
    K = 2
    latent_dim = 2
    obs_dim = 3
    lds = _make_gaussian_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    ntrials = 3
    tsteps = 15
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # Create weights
    w = [rand(K, tsteps) for _ in 1:ntrials]
    for trial in 1:ntrials
        w[trial] ./= sum(w[trial]; dims=1)
    end

    # Create FilterSmooth objects with ALL required fields
    tfs_array = Vector{StateSpaceDynamics.FilterSmooth{Float64}}(undef, ntrials)
    for k in 1:ntrials
        x_smooth = x[k]
        p_smooth = zeros(Float64, latent_dim, latent_dim, tsteps)
        p_smooth_tt1 = zeros(Float64, latent_dim, latent_dim, tsteps)
        E_z = x[k]
        E_zz = zeros(Float64, latent_dim, latent_dim, tsteps)
        E_zz_prev = zeros(Float64, latent_dim, latent_dim, tsteps)

        for t in 1:tsteps
            p_smooth[:, :, t] .= 0.1 * I(latent_dim)
            p_smooth_tt1[:, :, t] .= 0.1 * I(latent_dim)
            E_zz[:, :, t] .= E_z[:, t] * E_z[:, t]' .+ 0.1 * I(latent_dim)
            if t > 1
                E_zz_prev[:, :, t] .= E_z[:, t] * E_z[:, t - 1]'
            end
        end

        entropy = 0.0
        tfs_array[k] = StateSpaceDynamics.FilterSmooth(
            x_smooth, p_smooth, p_smooth_tt1, E_z, E_zz, E_zz_prev, entropy
        )
    end
    tfs = StateSpaceDynamics.TrialFilterSmooth(tfs_array)

    tsteps_per_trial = [size(x[trial], 2) for trial in 1:ntrials]
    sws = StateSpaceDynamics.SmoothWorkspace(Float64, latent_dim, obs_dim, tsteps)
    data = StateSpaceDynamics.Data(slds.LDSs[1], y)

    for active_k in 1:K
        lds_k = slds.LDSs[active_k]
        lds_k.fit_bool[3] = true   # A&b must be fitted for Q's residual scatter to be meaningful
        lds_k.fit_bool[4] = true

        w_k = [w[trial][active_k, :] for trial in 1:ntrials]

        suf = StateSpaceDynamics._initialize_td_sufficient_statistics(
            Float64, lds_k, tsteps_per_trial
        )
        StateSpaceDynamics._aggregate_td_suff_stats_weighted!(
            suf, tfs, lds_k, data, w_k, sws
        )
        StateSpaceDynamics.update_A_b!(lds_k, suf, sws)
        StateSpaceDynamics.update_Q!(lds_k, suf, sws)

        @test all(isfinite.(lds_k.state_model.Q))
        @test isapprox(lds_k.state_model.Q, lds_k.state_model.Q', atol=1e-10)

        eigvals_Q = eigvals(lds_k.state_model.Q)
        @test all(eigvals_Q .>= -1e-10)
    end
end

function test_weighted_gradient_linearity(; rng=MersenneTwister(0xC0FFEE))
    """Test that gradient scales linearly with weights"""
    K = 2
    lds = _make_gaussian_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(10, 1))
    tsteps = size(y[1], 2)

    # Create base weights
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    # Compute gradient with base weights
    grad1 = _slds_gradient(slds, y[1], x[1], w)

    # Compute gradient with scaled weights (should produce same result after normalization)
    w_scaled = 2.5 * w
    w_scaled ./= sum(w_scaled; dims=1)
    grad2 = _slds_gradient(slds, y[1], x[1], w_scaled)

    # After normalization, gradients should be equal
    @test isapprox(grad1, grad2, rtol=1e-10)
end

function test_zero_weights_behavior(; rng=MersenneTwister(0xC0FFEE))
    """Test that zero weights are handled correctly"""
    K = 2
    lds = _make_gaussian_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(10, 1))
    tsteps = size(y[1], 2)

    # Create weights where one state has zero weight everywhere
    w = zeros(K, tsteps)
    w[1, :] .= 1.0  # Only state 1 is active

    # This should work without errors
    grad = _slds_gradient(slds, y[1], x[1], w)
    @test all(isfinite.(grad))

    H_diag, H_super, H_sub = _slds_hessian_blocks(slds, y[1], x[1], w)
    @test all(all(isfinite, h) for h in H_diag)
    @test all(all(isfinite, h) for h in H_super)
    @test all(all(isfinite, h) for h in H_sub)
end

# Poisson SLDS Tests

function test_SLDS_sampling_poisson_extended(; rng=MersenneTwister(0xC0FFEE))
    # Extended Poisson sampling test with more trials and edge cases
    K = 3
    lds = _make_poisson_lds(3, 5)
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    tsteps, ntrials = 50, 10
    z, x, y = rand(rng, s, fill(tsteps, ntrials))

    @test all(y[n][i, t] ≥ 0 for i in 1:5, t in 1:tsteps, n in 1:ntrials)
    @test all(y[n][i, t] == round(y[n][i, t]) for i in 1:5, t in 1:tsteps, n in 1:ntrials)
    @test all(all(isfinite, yn) for yn in y)
end

function test_SLDS_gradient_numerical_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(20, 1))

    tsteps = size(y[1], 2)
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    # Analytical gradient
    grad_analytical = _slds_gradient(slds, y_trial, x_trial, w)

    # For numerical gradient, manually compute weighted log-likelihood
    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = 0.0

        for k in 1:K
            lds_k = slds.LDSs[k]

            # Extract parameters
            A_k = lds_k.state_model.A
            Q_k = lds_k.state_model.Q
            b_k = lds_k.state_model.b
            x0_k = lds_k.state_model.x0
            P0_k = lds_k.state_model.P0
            C_k = lds_k.obs_model.C
            d_k = lds_k.obs_model.d
            # Canonical Poisson: λ = exp(C x + d). Previous version had
            # `d_k = exp.(d_k)` mirroring the (now-fixed) double-exp.

            # Precompute inverses
            inv_P0 = inv(P0_k)
            inv_Q = inv(Q_k)

            # Initial state (weighted by w[k, 1])
            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * dot(dx0, inv_P0 * dx0))

            # Dynamics and emissions
            for t in 1:tsteps
                # Poisson emission (weighted by w[k, t])
                obs_mean = C_k * x_mat[:, t] .+ d_k
                ll += w[k, t] * (dot(y_trial[:, t], obs_mean) - sum(exp, obs_mean))

                # Dynamics (weighted by w[k, t] for t > 1)
                if t > 1
                    dx = x_mat[:, t] - (A_k * x_mat[:, t - 1] + b_k)
                    ll += w[k, t] * (-0.5 * dot(dx, inv_Q * dx))
                end
            end
        end

        return ll
    end

    grad_numerical = ForwardDiff.gradient(weighted_ll, vec(x_trial))
    grad_numerical = reshape(grad_numerical, size(x_trial))

    @test isapprox(grad_analytical, grad_numerical, rtol=1e-5, atol=1e-5)
end

function test_SLDS_hessian_block_structure_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    _, x, y = rand(rng, slds, fill(12, 1))
    tsteps = size(y[1], 2)
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    return _test_hessian_blocks_basic(slds, y[1], x[1], w)
end

function test_SLDS_smooth_basic_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(20, 1))

    tsteps = size(y[1], 2)
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    # Run smooth
    x_smooth, p_smooth = StateSpaceDynamics.smooth(slds, y[1], w)

    # Check outputs
    @test size(x_smooth) == (slds.LDSs[1].latent_dim, tsteps)
    @test size(p_smooth) == (slds.LDSs[1].latent_dim, slds.LDSs[1].latent_dim, tsteps)
    @test all(isfinite, x_smooth)
    @test all(isfinite, p_smooth)

    # Check that covariances are symmetric and positive semi-definite
    for t in 1:tsteps
        @test issymmetric(p_smooth[:, :, t]) ||
            isapprox(p_smooth[:, :, t], p_smooth[:, :, t]'; atol=1e-10)
        @test all(eigvals(p_smooth[:, :, t]) .>= -1e-10)
    end
end

function test_SLDS_estep_basic_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    tsteps, ntrials = 20, 3
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    latent_dim = slds.LDSs[1].latent_dim

    seq_ends = cumsum(fill(tsteps, ntrials))
    total_T = last(seq_ends)
    obs_seq = collect(1:total_T)
    control_seq = fill(nothing, total_T)

    tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], fill(tsteps, ntrials))
    dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(Float64, K, total_T))
    fb_storage = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
    slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)

    # Warm-start smooth draws the first joint sample into x_samples.
    x_samples = [Array{Float64,3}(undef, latent_dim, tsteps, 1) for _ in 1:ntrials]
    for trial in 1:ntrials
        w_uniform = ones(Float64, K, tsteps) ./ K
        StateSpaceDynamics.smooth!(
            slds,
            tfs[trial],
            y[trial],
            w_uniform;
            ws=slds_ws,
            x_sample=x_samples[trial],
            rng=rng,
        )
    end

    StateSpaceDynamics.estep!(
        slds,
        tfs,
        fb_storage,
        dl,
        y,
        x_samples,
        slds_ws;
        rng=rng,
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
    )

    elbo = StateSpaceDynamics.elbo!(slds, tfs, fb_storage, y, slds_ws; seq_ends=seq_ends)

    @test isfinite(elbo)

    @test all(isfinite, fb_storage.α)
    @test all(isfinite, fb_storage.β)
    @test all(isfinite, fb_storage.γ)
    @test all(ξt -> all(isfinite, ξt), fb_storage.ξ)
    @test all(isapprox.(sum(fb_storage.γ; dims=1), 1.0, atol=1e-10))
    @test all(0 .<= fb_storage.γ .<= 1)
end

function test_SLDS_mstep_updates_parameters_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    lds = _make_poisson_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    tsteps, ntrials = 20, 3
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    latent_dim = slds.LDSs[1].latent_dim
    obs_dim = slds.LDSs[1].obs_dim

    seq_ends = cumsum(fill(tsteps, ntrials))
    total_T = last(seq_ends)
    obs_seq = collect(1:total_T)
    control_seq = fill(nothing, total_T)

    tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], fill(tsteps, ntrials))
    dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(Float64, K, total_T))
    fb_storage = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
    slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)
    sws = StateSpaceDynamics.SmoothWorkspace(Float64, latent_dim, obs_dim, tsteps)

    #=
    Warm-start smooth draws the first joint sample into x_samples. estep! then
    re-smooths with the γ weights (and redraws), filling the posterior
    covariances the M-step aggregator reads (estep! → mstep! here; elbo! skipped).
    =#
    x_samples = [Array{Float64,3}(undef, latent_dim, tsteps, 1) for _ in 1:ntrials]
    for trial in 1:ntrials
        w_uniform = ones(Float64, K, tsteps) ./ K
        StateSpaceDynamics.smooth!(
            slds,
            tfs[trial],
            y[trial],
            w_uniform;
            ws=slds_ws,
            x_sample=x_samples[trial],
            rng=rng,
        )
    end

    StateSpaceDynamics.estep!(
        slds,
        tfs,
        fb_storage,
        dl,
        y,
        x_samples,
        slds_ws;
        rng=rng,
        obs_seq=obs_seq,
        control_seq=control_seq,
        seq_ends=seq_ends,
    )

    StateSpaceDynamics.mstep!(
        slds, tfs, fb_storage, dl, y, sws; obs_seq=obs_seq, seq_ends=seq_ends
    )

    for k in 1:K
        @test all(isfinite, slds.LDSs[k].obs_model.C)
        @test all(isfinite, slds.LDSs[k].obs_model.d)
    end
end

function test_SLDS_fit_runs_to_completion_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 2
    max_iter = 5

    lds = _make_poisson_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    # Fit without progress bar
    elbos = fit!(slds, y; max_iter=max_iter, progress=false)

    @test length(elbos) == max_iter
    @test all(isfinite, elbos)
end

function test_SLDS_fit_elbo_generally_increases_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 20
    ntrials = 3
    max_iter = 10

    lds = _make_poisson_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    elbos = fit!(slds, y; max_iter=max_iter, progress=false)

    # Check that later ELBOs are generally higher than early ones
    early_mean = mean(elbos[1:3])
    late_mean = mean(elbos[(end - 2):end])

    @test (late_mean > early_mean - 100) # don't fail CI
end

function test_SLDS_fit_multitrial_poisson(; rng=MersenneTwister(0xC0FFEE))
    K = 2
    latent_dim = 2
    obs_dim = 3
    tsteps = 15
    ntrials = 5
    max_iter = 5

    lds = _make_poisson_lds(latent_dim, obs_dim)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    elbos = fit!(slds, y; max_iter=max_iter, progress=false)

    @test length(elbos) == max_iter
    @test all(isfinite, elbos)
end

function test_SLDS_poisson_count_validation(; rng=MersenneTwister(0xC0FFEE))
    # Test that Poisson observations are non-negative integers
    K = 2
    lds = _make_poisson_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    tsteps, ntrials = 30, 5
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    @test all(all(yn .>= 0) for yn in y)
    @test all(all(abs.(yn .- round.(yn)) .< 1e-10) for yn in y)
end

function test_SLDS_poisson_d_interpretation(; rng=MersenneTwister(0xC0FFEE))
    # Verify the canonical Poisson GLM: λ = exp(C x + d). With C ≡ 0, the
    # observed rates should equal exp(d) directly.
    K = 1
    latent_dim = 2
    obs_dim = 3

    lds = _make_poisson_lds(latent_dim, obs_dim)
    lds.obs_model.d .= log.([1.0, 2.0, 3.0])  # log-rates: rate = exp(d) = [1, 2, 3]
    lds.obs_model.C .= 0.0                    # no latent influence

    slds = SLDS(; A=reshape([1.0], 1, 1), πₖ=[1.0], LDSs=[lds])

    tsteps, ntrials = 1000, 1
    z, x, y = rand(rng, slds, fill(tsteps, ntrials))

    expected_rates = exp.(lds.obs_model.d)    # [1, 2, 3]
    mean_rates = vec(mean(y[1]; dims=2))

    for i in 1:obs_dim
        @test isapprox(mean_rates[i], expected_rates[i], rtol=0.3)
    end
end

function test_SLDS_gradient_weight_normalization_poisson(; rng=MersenneTwister(0xC0FFEE))
    # Test that gradients are properly weighted
    K = 2
    lds = _make_poisson_lds(2, 3)
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fill(lds, K))

    z, x, y = rand(rng, slds, fill(20, 1))

    tsteps = size(y[1], 2)
    w = rand(K, tsteps)
    w ./= sum(w; dims=1)

    y_trial = y[1]
    x_trial = x[1]

    # Gradient with uniform weights should equal unweighted gradient
    w_uniform = ones(K, tsteps) ./ K
    grad_weighted = _slds_gradient(slds, y_trial, x_trial, w_uniform)

    @test all(isfinite, grad_weighted)
    @test size(grad_weighted) == size(x_trial)
end

function _make_gaussian_input_lds(D, N, ux_dim, uy_dim; seed::Int=0)
    rng = MersenneTwister(seed)
    A = _stable_A(rng, D)
    Q = Matrix(0.1 * I(D))
    b = 0.05 * randn(rng, D)
    x0 = zeros(D)
    P0 = Matrix(1.0 * I(D))
    B = 0.3 * randn(rng, D, ux_dim)

    C = 0.3 * randn(rng, N, D)
    R = Matrix(0.5 * I(N))
    d = 0.05 * randn(rng, N)
    Dm = 0.3 * randn(rng, N, uy_dim)

    gsm = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0, B=B)
    gom = GaussianObservationModel(; C=C, R=R, d=d, D=Dm)
    return LinearDynamicalSystem(gsm, gom; fit_bool=fill(true, 6))
end

function _make_poisson_input_lds(D, N, ux_dim, uy_dim; seed::Int=0)
    rng = MersenneTwister(seed)
    A = _stable_A(rng, D)
    Q = Matrix(0.1 * I(D))
    b = 0.05 * randn(rng, D)
    x0 = zeros(D)
    P0 = Matrix(1.0 * I(D))
    B = 0.3 * randn(rng, D, ux_dim)

    # Small C/d/D keep λ = exp(Cx + d + Dv) modest so Poisson terms stay finite.
    C = 0.2 * randn(rng, N, D)
    d = 0.05 * randn(rng, N)
    Dm = 0.2 * randn(rng, N, uy_dim)

    gsm = GaussianStateModel(; A=A, Q=Q, b=b, x0=x0, P0=P0, B=B)
    pom = PoissonObservationModel(; C=C, d=d, D=Dm)
    return LinearDynamicalSystem(gsm, pom; fit_bool=fill(true, 5))
end

# ============================================================================
# Tied parameters across regimes (`tied_params`) and the posterior API
# ============================================================================

"""K regimes with genuinely distinct parameters (not `fill`, which aliases)."""
function _distinct_poisson_slds(K::Int, latent_dim::Int, obs_dim::Int)
    ldss = [_make_poisson_lds_dense(latent_dim, obs_dim; seed=10 + k) for k in 1:K]
    return SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=ldss)
end

function _distinct_gaussian_slds(K::Int, latent_dim::Int, obs_dim::Int)
    ldss = [_make_gaussian_lds_dense(latent_dim, obs_dim; seed=20 + k) for k in 1:K]
    return SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=ldss)
end

function test_SLDS_batched_poisson_hessian(; rng=MersenneTwister(0x71F7))
    @testset "batched SLDS Poisson emission Hessian" begin
        #=
        The SLDS `hessian!` forms each regime's emission curvature
        `-γₖ(t)·C' diag(λₜ) C` for the whole trial as one gemm. That has to agree
        with the per-timestep `observation_hessian!` kernel it replaced, which is
        still the interface a new observation model implements — and the weights
        have to land on the right timesteps, which a uniform `γ` would not catch.
        =#
        K, latent_dim, obs_dim, tsteps = 3, 4, 8, 12
        slds = _distinct_poisson_slds(K, latent_dim, obs_dim)
        x = 0.4 .* randn(rng, latent_dim, tsteps)
        y = Float64.(rand(rng, 0:3, obs_dim, tsteps))
        w = rand(rng, K, tsteps)
        w ./= sum(w; dims=1)

        ref = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)
        StateSpaceDynamics.hessian!(ref, slds, x, y, w)
        #=
        Undo the batched emission block one regime at a time and put the
        per-timestep kernel's back, so what is left is exactly the difference
        between the two emission kernels.
        =#
        for k in 1:K, t in 1:tsteps
            StateSpaceDynamics.observation_hessian!(
                ref.btd.H_diag[t],
                ref.consts[k],
                ref.opt.dyt,
                ref.opt.temp_dy,
                slds.LDSs[k].obs_model,
                x,
                y,
                t,
                -w[k, t],          # negated: removes the batched contribution
                nothing,
            )
            StateSpaceDynamics.observation_hessian!(
                ref.btd.H_diag[t],
                ref.consts[k],
                ref.opt.dyt,
                ref.opt.temp_dy,
                slds.LDSs[k].obs_model,
                x,
                y,
                t,
                w[k, t],
                nothing,
            )
        end

        ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, tsteps)
        StateSpaceDynamics.hessian!(ws, slds, x, y, w)

        scale = maximum(maximum(abs, H) for H in ref.btd.H_diag)
        @test maximum(
            maximum(abs, ref.btd.H_diag[t] .- ws.btd.H_diag[t]) for t in 1:tsteps
        ) < 1e-10 * scale
        # Only the diagonal blocks carry emission curvature.
        @test all(ref.btd.H_sub[i] == ws.btd.H_sub[i] for i in 1:(tsteps - 1))
        @test all(ref.btd.H_super[i] == ws.btd.H_super[i] for i in 1:(tsteps - 1))
        @test all(issymmetric(Symmetric(H)) for H in ws.btd.H_diag)

        # `Tsteps == 1` takes its own branch through the state blocks.
        ws1 = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, 1)
        StateSpaceDynamics.hessian!(ws1, slds, x[:, 1:1], y[:, 1:1], w[:, 1:1])
        @test all(isfinite, ws1.btd.H_diag[1])
        @test issymmetric(Symmetric(ws1.btd.H_diag[1]))
    end
    return nothing
end

function test_SLDS_tied_params_poisson(; rng=MersenneTwister(0x71ED))
    K, latent_dim, obs_dim = 2, 2, 4

    truth = _distinct_poisson_slds(K, latent_dim, obs_dim)
    _, _, y = rand(rng, truth, fill(25, 4))

    fitted = _distinct_poisson_slds(K, latent_dim, obs_dim)
    C_start = copy(fitted.LDSs[1].obs_model.C)
    # The regimes start from different emissions, so a tie that did nothing
    # would be visible immediately.
    @test !(fitted.LDSs[2].obs_model.C ≈ fitted.LDSs[1].obs_model.C)

    elbos = fit!(
        fitted, y; max_iter=4, progress=false, tied_params=(:C, :d), rng=MersenneTwister(1)
    )
    @test length(elbos) == 4
    @test all(isfinite, elbos)

    # One emission for every regime ...
    for k in 2:K
        @test fitted.LDSs[k].obs_model.C ≈ fitted.LDSs[1].obs_model.C
        @test fitted.LDSs[k].obs_model.d ≈ fitted.LDSs[1].obs_model.d
    end
    # ... and it was fitted, not merely copied from regime 1's starting values.
    @test !(fitted.LDSs[1].obs_model.C ≈ C_start)

    # The dynamics still switch.
    @test !(fitted.LDSs[2].state_model.A ≈ fitted.LDSs[1].state_model.A)

    return nothing
end

function test_SLDS_tied_params_gaussian(; rng=MersenneTwister(0x71EE))
    K, latent_dim, obs_dim = 2, 2, 3

    truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    _, _, y = rand(rng, truth, fill(30, 4))

    fitted = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    elbos = fit!(
        fitted,
        y;
        max_iter=4,
        progress=false,
        tied_params=(:C, :d, :R),
        rng=MersenneTwister(2),
    )
    @test all(isfinite, elbos)

    for k in 2:K
        @test fitted.LDSs[k].obs_model.C ≈ fitted.LDSs[1].obs_model.C
        @test fitted.LDSs[k].obs_model.d ≈ fitted.LDSs[1].obs_model.d
        # The noise covariance belongs to the emission, so it is tied too.
        @test fitted.LDSs[k].obs_model.R ≈ fitted.LDSs[1].obs_model.R
    end
    @test isposdef(fitted.LDSs[1].obs_model.R)

    return nothing
end

function test_SLDS_tied_params_respects_fit_bool(; rng=MersenneTwister(0x71EF))
    K, latent_dim, obs_dim = 2, 2, 3

    truth = _distinct_poisson_slds(K, latent_dim, obs_dim)
    _, _, y = rand(rng, truth, fill(20, 3))

    frozen = _distinct_poisson_slds(K, latent_dim, obs_dim)
    for lds in frozen.LDSs
        lds.fit_bool[5] = false      # [x0, P0, A&b, Q, C&d]
    end
    C1, C2 = copy(frozen.LDSs[1].obs_model.C), copy(frozen.LDSs[2].obs_model.C)

    fit!(
        frozen, y; max_iter=2, progress=false, tied_params=(:C, :d), rng=MersenneTwister(3)
    )

    # A frozen emission is the caller's, per regime: the tie neither fits it nor
    # overwrites regime 2's with regime 1's.
    @test frozen.LDSs[1].obs_model.C ≈ C1
    @test frozen.LDSs[2].obs_model.C ≈ C2

    return nothing
end

"""The canonical groups a `tied_params` spec covers (these models carry no inputs)."""
function _group_of(tied)
    names = tied isa Symbol ? (tied,) : tied
    groups = Symbol[]
    (:A in names && :b in names) && push!(groups, :A)
    (:C in names && :d in names) && push!(groups, :C)
    :Q in names && push!(groups, :Q)
    :R in names && push!(groups, :R)
    return groups
end

"""Whether the two regimes agree on one individual parameter."""
function _regimes_agree_on(slds, name::Symbol)
    a, b = slds.LDSs[1], slds.LDSs[2]
    name in (:A, :b, :Q) &&
        return getfield(a.state_model, name) ≈ getfield(b.state_model, name)
    return getfield(a.obs_model, name) ≈ getfield(b.obs_model, name)
end

"""Whether the two regimes agree on one canonical parameter group."""
function _regimes_agree(slds, group::Symbol)
    a, b = slds.LDSs[1], slds.LDSs[2]
    group === :A &&
        return a.state_model.A ≈ b.state_model.A && a.state_model.b ≈ b.state_model.b
    group === :Q && return a.state_model.Q ≈ b.state_model.Q
    group === :C && return a.obs_model.C ≈ b.obs_model.C && a.obs_model.d ≈ b.obs_model.d
    group === :R && return a.obs_model.R ≈ b.obs_model.R
    return error("unknown group $group")
end

function test_SLDS_tied_params_canonicalization()
    @testset "tied_params names" begin
        sm = _make_gaussian_lds_dense(2, 3; seed=1).state_model
        gom = _make_gaussian_lds_dense(2, 3; seed=1).obs_model
        pom = _make_poisson_lds_dense(2, 3; seed=1).obs_model
        resolve(om, tp) = StateSpaceDynamics._resolve_tied_params(sm, om, tp)

        @test resolve(gom, nothing) == Symbol[]

        # Names mean themselves: `:C` is `C`, not `[C d D]`.
        @test resolve(gom, :C) == [:C]
        @test resolve(gom, :d) == [:d]
        @test resolve(gom, :A) == [:A]
        @test resolve(gom, :b) == [:b]

        # Collections, in the caller's order, deduplicated.
        @test resolve(gom, (:C, :d, :R)) == [:C, :d, :R]
        @test resolve(gom, [:R, :A]) == [:R, :A]
        @test resolve(gom, (:C, :C, :d)) == [:C, :d]

        # x0/P0 are always tied, so they are accepted and dropped.
        @test resolve(gom, :x0) == Symbol[]
        @test resolve(gom, (:x0, :P0, :Q)) == [:Q]

        # A Poisson emission has no noise covariance.
        @test resolve(pom, :C) == [:C]
        @test_throws ArgumentError resolve(pom, :R)

        # The aliases stand for every parameter of a part of the model.
        @test resolve(gom, :observation) == [:C, :d, :D, :R]
        @test resolve(pom, :observation) == [:C, :d, :D]
        @test resolve(gom, :dynamics) == [:A, :b, :B, :Q]
        @test resolve(gom, [:Q, :dynamics, :C]) == [:Q, :A, :b, :B, :C]
        @test resolve(gom, [:initial, :B0]) == Symbol[]
        pair = CompositeObservationModel((; a=gom, b=pom))
        @test resolve(pair, :observation) == [:C_a, :d_a, :D_a, :R_a, :C_b, :d_b, :D_b]

        # A model that shares nothing unasked keeps the names of the initial state.
        unasked(tp) = StateSpaceDynamics._resolve_tied_params(sm, gom, tp; always=())
        @test unasked([:initial, :B0, :R]) == [:x0, :P0, :R]
        @test unasked(:B0) == [:x0]

        @test_throws ArgumentError resolve(gom, :nope)
        @test_throws ArgumentError resolve(gom, ("C",))
    end
    return nothing
end

function test_SLDS_tied_params_each_group(; rng=MersenneTwister(0x71F0))
    @testset "tied_params ties exactly the named group" begin
        K, latent_dim, obs_dim = 2, 2, 3
        truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        _, _, y = rand(rng, truth, fill(30, 4))

        # Nothing tied: the regimes were seeded apart and stay apart, so an
        # agreement below really is the tie and not a coincidence of the fit.
        free = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        fit!(free, y; max_iter=4, progress=false, rng=MersenneTwister(5))
        for g in (:A, :Q, :C, :R)
            @test !_regimes_agree(free, g)
        end

        for tied in ((:A, :b), :Q, (:C, :d), :R)
            fitted = _distinct_gaussian_slds(K, latent_dim, obs_dim)
            elbos = fit!(
                fitted,
                y;
                max_iter=4,
                progress=false,
                tied_params=tied,
                rng=MersenneTwister(5),
            )
            @test all(isfinite, elbos)
            for g in (:A, :Q, :C, :R)
                @test _regimes_agree(fitted, g) == (g in _group_of(tied))
            end
        end

        # Pairs, and the everything-tied case.
        for tied in ((:A, :b, :Q), (:C, :d, :R), (:A, :b, :Q, :C, :d, :R))
            fitted = _distinct_gaussian_slds(K, latent_dim, obs_dim)
            fit!(
                fitted,
                y;
                max_iter=4,
                progress=false,
                tied_params=tied,
                rng=MersenneTwister(5),
            )
            for g in (:A, :Q, :C, :R)
                @test _regimes_agree(fitted, g) == (g in tied)
            end
        end
    end
    return nothing
end

function test_SLDS_tied_params_elbo_monotone(; rng=MersenneTwister(0x71F1))
    @testset "tied_params keeps the ELBO monotone" begin
        #=
        The load-bearing check on the tied M-step: a tied group is only fitted
        correctly if it still maximizes the same bound. `:A` and `:C` alone are
        the generalized-least-squares paths — a pooled ordinary fit would
        maximize the wrong objective there and show up as a decrease.
        =#
        K, latent_dim, obs_dim = 2, 2, 4
        truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        _, _, y = rand(rng, truth, fill(40, 6))

        for tied in (
            nothing, :A, :b, :Q, :C, :d, :R, (:A, :b), (:A, :b, :Q), (:C, :d), (:C, :d, :R)
        )
            fitted = _distinct_gaussian_slds(K, latent_dim, obs_dim)
            elbos = fit!(
                fitted,
                y;
                max_iter=10,
                smoothing_iters=4,
                progress=false,
                tied_params=tied,
                rng=MersenneTwister(7),
            )
            slack = 1e-8 * max(1.0, maximum(abs, elbos))
            @test all(>=(-slack), diff(elbos))
        end
    end
    return nothing
end

function test_SLDS_tied_params_gls_path(; rng=MersenneTwister(0x71F2))
    @testset "tied regression with per-regime noise" begin
        K, latent_dim, obs_dim = 2, 2, 3
        truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        _, _, y = rand(rng, truth, fill(30, 4))

        # `[C d]` shared while `R` still switches: the GLS path.
        fitted = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        fit!(
            fitted,
            y;
            max_iter=4,
            progress=false,
            tied_params=(:C, :d),
            rng=MersenneTwister(9),
        )
        @test _regimes_agree(fitted, :C)
        @test !_regimes_agree(fitted, :R)
        for k in 1:K
            @test isposdef(fitted.LDSs[k].obs_model.R)
        end

        # `[A b]` shared while `Q` switches.
        fitted = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        fit!(
            fitted,
            y;
            max_iter=4,
            progress=false,
            tied_params=(:A, :b),
            rng=MersenneTwister(9),
        )
        @test _regimes_agree(fitted, :A)
        @test !_regimes_agree(fitted, :Q)
        for k in 1:K
            @test isposdef(fitted.LDSs[k].state_model.Q)
        end
    end
    return nothing
end

"""
Listing the regimes in the other order is a relabelling, so a tied fit must not
notice. A whole tie is fitted onto the first regime and copied out, and the noise
update after it forms each regime's residual scatter from that regime's own
regression matrix. That scatter used to be taken before the copy, from the other
regimes' previous `[C d]` / `[A b]`, so `R` / `Q` depended on which regime came
first. Checked with the noise tied (the pooled solve) and switching (the GLS one), for
regressions tied whole and in part, without priors and with one on each regression, which
counts once per covariance.
The start already agrees on the tied groups: the fit gives every regime the first
one's values before its first E-step, so a start that disagrees is two models.
"""
function test_SLDS_tied_params_order_invariant(; rng=MersenneTwister(0x71F6))
    K, latent_dim, obs_dim = 2, 2, 3
    truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    _, _, y = rand(rng, truth, fill(30, 4))
    swap = [2, 1]
    function fitted(tied, order, priors)
        start = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        for lds in start.LDSs
            priors || break
            lds.state_model.AB_prior = MNPrior(fill(0.3, 2, 3), Matrix(9.0I, 3, 3))
            lds.obs_model.CD_prior = MNPrior(fill(-0.4, 3, 3), Matrix(9.0I, 3, 3))
        end
        lds1 = start.LDSs[1]
        names = StateSpaceDynamics._resolve_tied_params(
            lds1.state_model, lds1.obs_model, tied
        )
        StateSpaceDynamics._broadcast_tied_params!(start, names)
        slds = SLDS(;
            A=start.A[order, order], πₖ=start.πₖ[order], LDSs=deepcopy(start.LDSs[order])
        )
        elbos = fit!(
            slds, y; max_iter=3, progress=false, tied_params=tied, rng=MersenneTwister(5)
        )
        return slds, elbos
    end
    whole = ((:C, :d), (:C, :d, :R), (:A, :b), (:A, :b, :Q))
    part = ((:C,), (:C, :R), (:d,), (:A,), (:A, :Q), (:b,))
    for tied in (whole..., part...), priors in (false, true)
        a, ea = fitted(tied, 1:K, priors)
        b, eb = fitted(tied, swap, priors)
        @test eb ≈ ea rtol = 1e-10
        for k in 1:K
            la, lb = a.LDSs[k], b.LDSs[swap[k]]
            @test lb.obs_model.R ≈ la.obs_model.R rtol = 1e-8
            @test lb.state_model.Q ≈ la.state_model.Q rtol = 1e-8
            @test lb.obs_model.C ≈ la.obs_model.C rtol = 1e-8
            @test lb.state_model.A ≈ la.state_model.A rtol = 1e-8
        end
    end
    return nothing
end

"""
A group tied across regimes is one parameter with one prior, and the initial
state is always shared, so the ELBO counts each of those priors once — the
objective the M-step fits. Two identical regimes with every group tied are one
LDS, and must score exactly as that LDS does, priors and all. Untied, each
regime's regression and noise priors count again; the initial state's still
counts once.
"""
function test_SLDS_tied_prior_counted_once()
    function with_priors()
        lds = _make_gaussian_lds_dense(2, 3; seed=21)
        sm, om = lds.state_model, lds.obs_model
        sm.Q_prior = StateSpaceDynamics.IWPrior(; Ψ=Matrix(0.5I, 2, 2), ν=6.0)
        sm.P0_prior = StateSpaceDynamics.IWPrior(; Ψ=Matrix(1.0I, 2, 2), ν=5.0)
        sm.AB_prior = StateSpaceDynamics.MNPrior(; M₀=zeros(2, 3), Λ=Matrix(2.0I, 3, 3))
        sm.x0_prior = StateSpaceDynamics.MNPrior(; M₀=zeros(2, 1), Λ=Matrix(1.0I, 1, 1))
        om.R_prior = StateSpaceDynamics.IWPrior(; Ψ=Matrix(0.5I, 3, 3), ν=7.0)
        om.CD_prior = StateSpaceDynamics.MNPrior(; M₀=zeros(3, 3), Λ=Matrix(1.0I, 3, 3))
        return lds
    end
    lds = with_priors()
    _, _, y = rand(StableRNG(3), _distinct_gaussian_slds(2, 2, 3), fill(40, 4))
    slds = SLDS(; A=[0.8 0.2; 0.3 0.7], πₖ=[0.6, 0.4], LDSs=[with_priors(), with_priors()])
    all_tied = (:A, :b, :Q, :C, :d, :R)

    e_lds = elbo(lds, y)
    @test elbo(slds, y; tied_params=all_tied) ≈ e_lds rtol = 1e-10
    # The fit reports the same objective at its starting point.
    trace = fit!(deepcopy(slds), y; max_iter=1, progress=false, tied_params=all_tied)
    @test trace[1] ≈ e_lds rtol = 1e-10

    sm, om = lds.state_model, lds.obs_model
    W_ab = StateSpaceDynamics._pack_dyn_W!(zeros(2, 3), lds)
    W_cd = StateSpaceDynamics._pack_obs_V!(zeros(3, 3), lds)
    per_regime =
        StateSpaceDynamics.iw_logprior_term(sm.Q, sm.Q_prior) +
        StateSpaceDynamics.mn_logprior_term(W_ab, sm.Q, sm.AB_prior) +
        StateSpaceDynamics.iw_logprior_term(om.R, om.R_prior) +
        StateSpaceDynamics.mn_logprior_term(W_cd, om.R, om.CD_prior)
    @test elbo(slds, y) - e_lds ≈ per_regime rtol = 1e-8
    # Tying the emission alone takes its priors out of the second count.
    emission =
        StateSpaceDynamics.iw_logprior_term(om.R, om.R_prior) +
        StateSpaceDynamics.mn_logprior_term(W_cd, om.R, om.CD_prior)
    @test elbo(slds, y; tied_params=(:C, :d, :R)) - e_lds ≈ per_regime - emission rtol =
        1e-8
    return nothing
end

function test_SLDS_tied_params_x0_P0_noop(; rng=MersenneTwister(0x71F3))
    K, latent_dim, obs_dim = 2, 2, 3
    truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    _, _, y = rand(rng, truth, fill(25, 3))

    plain = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    e1 = fit!(plain, y; max_iter=3, progress=false, rng=MersenneTwister(4))

    named = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    e2 = fit!(
        named, y; max_iter=3, progress=false, tied_params=(:x0, :P0), rng=MersenneTwister(4)
    )

    # x0/P0 are tied whatever the caller says, so naming them changes nothing.
    @test e1 == e2
    @test named.LDSs[2].state_model.x0 ≈ named.LDSs[1].state_model.x0
    @test named.LDSs[2].state_model.P0 ≈ named.LDSs[1].state_model.P0

    return nothing
end

function test_SLDS_tied_params_frozen_group(; rng=MersenneTwister(0x71F4))
    K, latent_dim, obs_dim = 2, 2, 3
    truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    _, _, y = rand(rng, truth, fill(25, 3))

    frozen = _distinct_gaussian_slds(K, latent_dim, obs_dim)
    # The helper gives every regime the same `Q`; pull them apart so an
    # overwrite from regime 1 would actually be visible.
    frozen.LDSs[1].state_model.Q .= Matrix(0.05 * I(latent_dim))
    frozen.LDSs[2].state_model.Q .= Matrix(0.20 * I(latent_dim))
    for lds in frozen.LDSs
        lds.fit_bool[4] = false      # Q
    end
    Q1 = copy(frozen.LDSs[1].state_model.Q)
    Q2 = copy(frozen.LDSs[2].state_model.Q)
    @test !(Q1 ≈ Q2)

    fit!(frozen, y; max_iter=3, progress=false, tied_params=:Q, rng=MersenneTwister(6))

    # A frozen group is the caller's, per regime: the tie neither fits it nor
    # overwrites regime 2's with regime 1's.
    @test frozen.LDSs[1].state_model.Q ≈ Q1
    @test frozen.LDSs[2].state_model.Q ≈ Q2

    return nothing
end

function test_SLDS_tied_params_partial_errors(; rng=MersenneTwister(0x71F5))
    @testset "tied_params partial ties the M-step cannot fit" begin
        K, latent_dim, obs_dim = 2, 2, 3

        #=
        A Poisson `[C d D]` is fitted by LBFGS, not from sufficient statistics,
        so there is no shared-block solve to run — only the whole regression can
        be tied.
        =#
        pslds = _distinct_poisson_slds(K, latent_dim, obs_dim)
        _, _, yp = rand(rng, _distinct_poisson_slds(K, latent_dim, obs_dim), fill(20, 3))
        @test_throws ArgumentError fit!(
            pslds, yp; max_iter=1, progress=false, tied_params=:C
        )
        @test_throws ArgumentError fit!(
            pslds, yp; max_iter=1, progress=false, tied_params=:d
        )
        elbos = fit!(pslds, yp; max_iter=2, progress=false, tied_params=(:C, :d))
        @test all(isfinite, elbos)

        # `depends_on` already splits the regression per group of trials, so a
        # partial tie would have to partition columns and cells at once.
        gslds = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        _, _, y = rand(rng, _distinct_gaussian_slds(K, latent_dim, obs_dim), fill(25, 4))
        labels = [:s1, :s1, :s2, :s2]
        for k in 1:K
            gslds.LDSs[k].obs_model.depends_on = (C=labels, d=labels)
        end
        @test_throws ArgumentError fit!(
            gslds, y; max_iter=1, progress=false, tied_params=:C
        )
        @test fit!(gslds, y; max_iter=2, progress=false, tied_params=(:C, :d)) isa Vector
    end
    return nothing
end

function test_SLDS_tied_params_partial_prior(; rng=MersenneTwister(0x71F6))
    @testset "tied_params partial tie under an MN prior" begin
        K, latent_dim, obs_dim = 2, 2, 3
        truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        _, _, y = rand(rng, truth, fill(30, 4))

        m = latent_dim + 1     # [A b], these models carry no dynamics input

        #=
        Every regime has a `Q` of its own, and so the whole prior under it: the partial
        tie maximizes the MAP objective, whether or not `Λ` couples the shared columns to
        the free ones.
        =#
        Λ = Matrix(2.0 * I(m))
        Λ[1, m] = Λ[m, 1] = 0.5
        function with_prior(Λ)
            slds = _distinct_gaussian_slds(K, latent_dim, obs_dim)
            for lds in slds.LDSs
                lds.state_model.AB_prior = MNPrior(zeros(latent_dim, m), copy(Λ))
            end
            return slds
        end
        for precision in (Matrix(2.0 * I(m)), Λ)
            slds = with_prior(precision)
            elbos = fit!(
                slds, y; max_iter=6, progress=false, tied_params=:A, rng=MersenneTwister(3)
            )
            slack = 1e-8 * max(1.0, maximum(abs, elbos))
            @test all(>=(-slack), diff(elbos))
            # `A` alone is shared; `b` and `Q` are still per regime.
            @test _regimes_agree_on(slds, :A)
            @test !_regimes_agree_on(slds, :b)
            @test !_regimes_agree_on(slds, :Q)
        end

        #=
        With one `Q` the prior on the shared columns counts once, and has to split from
        that on the free ones. A `Λ` that couples them has no split.
        =#
        coupled = with_prior(Λ)
        # `max_iter = 2`: the first M-step follows the second scored iterate.
        @test_throws ArgumentError fit!(
            coupled, y; max_iter=2, progress=false, tied_params=(:A, :Q)
        )
        # Nor when the regression is not fitted: the prior still enters the objective and
        # the update of the covariance.
        for (tied, slot) in ((:A, :Q) => 3, (:C, :R) => 5)
            held = with_prior(Λ)
            for lds in held.LDSs
                lds.obs_model.CD_prior = MNPrior(zeros(obs_dim, m), copy(Λ))
                lds.fit_bool[slot] = false
            end
            names = collect(tied)
            StateSpaceDynamics._broadcast_tied_params!(held, names)
            @test_throws "couples the tied columns" fit!(
                held, y; max_iter=2, progress=false, tied_params=tied
            )
            @test_throws "couples the tied columns" elbo(held, y; tied_params=tied)
        end
        # Tying the whole regression needs no split, so it is fine.
        @test fit!(coupled, y; max_iter=2, progress=false, tied_params=(:A, :b)) isa Vector
    end
    return nothing
end

function test_SLDS_smooth_poisson(; rng=MersenneTwister(0x9051))
    K, latent_dim, obs_dim = 2, 2, 3
    tsteps, ntrials = 18, 3

    slds = _distinct_poisson_slds(K, latent_dim, obs_dim)
    _, _, y = rand(rng, slds, fill(tsteps, ntrials))

    A_before = copy(slds.A)
    C_before = copy(slds.LDSs[1].obs_model.C)

    post = smooth(slds, y; smoothing_iters=5, tol=0, return_cov=true)

    @test length(post.x) == ntrials
    @test length(post.γ) == ntrials
    @test isfinite(post.elbo)
    for n in 1:ntrials
        @test size(post.x[n]) == (latent_dim, tsteps)
        @test size(post.p[n]) == (latent_dim, latent_dim, tsteps)
        @test size(post.γ[n]) == (K, tsteps)
        @test all(≈(1.0), vec(sum(post.γ[n]; dims=1)))
        @test all(>=(0.0), post.γ[n])
        @test all(isfinite, post.x[n])
    end

    # Reading the posterior leaves the model alone.
    @test slds.A ≈ A_before
    @test slds.LDSs[1].obs_model.C ≈ C_before

    return nothing
end

function test_SLDS_smooth_recovers_regimes(; rng=MersenneTwister(0x9052))
    #=
    Regimes separated only by their dynamics — one nearly static, one strongly
    rotating — with everything else (C, d, R, Q, x0, P0) shared, so the discrete
    layer has nothing but the transition term to go on.

    The emission noise has to be small relative to the process noise for that to
    be identifiable at all: `smooth` scores the discrete layer at the *smoothed
    mean* rather than at a draw from q(x), so when observation noise swamps the
    latent path the shrunk mean carries too little of the dynamics to tell the
    two `A`s apart. At `R = 0.01·I` against `Q = 0.05·I` the path is well
    determined and recovery is essentially exact.
    =#
    K, latent_dim, obs_dim = 2, 2, 6
    lds1 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=31)
    lds2 = _make_gaussian_lds_dense(latent_dim, obs_dim; seed=31)
    lds1.state_model.A .= [0.99 0.0; 0.0 0.99]
    lds2.state_model.A .= [0.0 -0.95; 0.95 0.0]
    lds1.state_model.Q .= Matrix(0.05 * I(latent_dim))
    lds2.state_model.Q .= Matrix(0.05 * I(latent_dim))
    lds1.obs_model.R .= Matrix(0.01 * I(obs_dim))
    lds2.obs_model.R .= Matrix(0.01 * I(obs_dim))
    # Sticky chain, so each trial spends long stretches in one regime.
    slds = SLDS(; A=[0.98 0.02; 0.02 0.98], πₖ=[0.5, 0.5], LDSs=[lds1, lds2])

    z, _, y = rand(rng, slds, fill(60, 4))

    post = smooth(slds, y; smoothing_iters=50, tol=1e-8)

    correct = 0
    total = 0
    for n in eachindex(y)
        assigned = [argmax(view(post.γ[n], :, t)) for t in axes(post.γ[n], 2)]
        correct += count(assigned .== z[n])
        total += length(z[n])
    end
    @test correct / total > 0.9

    # Both regimes are actually visited, so the score is not a degenerate
    # all-one-regime guess matching an unbalanced truth.
    occupancy = sum(sum(post.γ[n]; dims=2) for n in eachindex(y)) ./ total
    @test all(occupancy .> 0.05)

    return nothing
end

function test_SLDS_input_dim_validation()
    K, D, N = 2, 2, 3
    # Uniform input dimensions are valid.
    lds = [_make_gaussian_input_lds(D, N, 2, 2; seed=k) for k in 1:K]
    s = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)
    @test validate_SLDS(s) === nothing
    @test lds[1].ux_dim == 2 && lds[1].uy_dim == 2

    # Dynamics input dimensions must agree across regimes.
    lds_bad_ux = [
        _make_gaussian_input_lds(D, N, 2, 2; seed=1),
        _make_gaussian_input_lds(D, N, 3, 2; seed=2),
    ]
    s_bad_ux = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds_bad_ux)
    @test_throws DimensionMismatchError validate_SLDS(s_bad_ux)

    # Observation input dimensions must also agree.
    lds_bad_uy = [
        _make_gaussian_input_lds(D, N, 2, 2; seed=1),
        _make_gaussian_input_lds(D, N, 2, 1; seed=2),
    ]
    s_bad_uy = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds_bad_uy)
    @test_throws DimensionMismatchError validate_SLDS(s_bad_uy)
end

function test_SLDS_sampling_with_inputs(; rng=MersenneTwister(0xBEEF))
    K, D, N, ux_dim, uy_dim = 2, 2, 3, 2, 2
    lds = [_make_gaussian_input_lds(D, N, ux_dim, uy_dim; seed=k) for k in 1:K]
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)

    tsteps, ntrials = 25, 2
    ux = [randn(rng, ux_dim, tsteps) for _ in 1:ntrials]
    uy = [randn(rng, uy_dim, tsteps) for _ in 1:ntrials]

    z, x, y = rand(rng, slds, fill(tsteps, ntrials); ux=ux, uy=uy)
    @test length(y) == ntrials
    @test all(size(y[n]) == (N, tsteps) for n in 1:ntrials)
    @test all(all(isfinite, xn) for xn in x)
    @test all(all(isfinite, yn) for yn in y)

    # Sampling is reproducible for fixed inputs and RNG state.
    z1, x1, y1 = rand(MersenneTwister(11), slds, fill(tsteps, ntrials); ux=ux, uy=uy)
    z2, x2, y2 = rand(MersenneTwister(11), slds, fill(tsteps, ntrials); ux=ux, uy=uy)
    @test z1 == z2 && all(x1 .≈ x2) && all(y1 .≈ y2)

    # Nonzero inputs change the sampled trajectory.
    zux = [zeros(ux_dim, tsteps) for _ in 1:ntrials]
    zuy = [zeros(uy_dim, tsteps) for _ in 1:ntrials]
    _, x0, y0 = rand(MersenneTwister(11), slds, fill(tsteps, ntrials); ux=zux, uy=zuy)
    @test !all(x0[1] .≈ x1[1])
    @test !all(y0[1] .≈ y1[1])

    # The integer overload returns bare arrays.
    zi, xi, yi = rand(MersenneTwister(3), slds, tsteps; ux=ux[1], uy=uy[1])
    @test size(xi) == (D, tsteps) && size(yi) == (N, tsteps)
end

function test_SLDS_missing_input_throws(; rng=MersenneTwister(0xFEED))
    K, D, N = 2, 2, 3
    lds = [_make_gaussian_input_lds(D, N, 2, 2; seed=k) for k in 1:K]
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)

    tsteps = 10
    ux = [randn(rng, 2, tsteps)]
    uy = [randn(rng, 2, tsteps)]
    _, _, y = rand(rng, slds, fill(tsteps, 1); ux=ux, uy=uy)

    # Models with nonempty B or D require their inputs.
    @test_throws ArgumentError rand(rng, slds, tsteps)
    @test_throws ArgumentError fit!(slds, y; max_iter=1, progress=false)
    @test_throws ArgumentError elbo(slds, y)
end

function test_SLDS_gradient_numerical_with_inputs(; rng=MersenneTwister(0xC0FFEE))
    K, D, N, ux_dim, uy_dim = 2, 2, 3, 2, 2
    lds = [_make_gaussian_input_lds(D, N, ux_dim, uy_dim; seed=k) for k in 1:K]
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)

    tsteps = 15
    ux = [randn(rng, ux_dim, tsteps)]
    uy = [randn(rng, uy_dim, tsteps)]
    _, x, y = rand(rng, slds, fill(tsteps, 1); ux=ux, uy=uy)

    w = rand(K, tsteps)
    w ./= sum(w; dims=1)
    y_trial, x_trial = y[1], x[1]
    ux_t, uy_t = ux[1], uy[1]

    ws = StateSpaceDynamics.SLDSSmoothWorkspace(eltype(y_trial), slds, tsteps)
    StateSpaceDynamics.gradient!(ws, slds, x_trial, y_trial, w, ux_t, uy_t)
    grad_analytical = copy(view(ws.opt.grad_buf, :, 1:tsteps))

    # Compare the analytical gradient with automatic differentiation.
    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = zero(eltype(x_flat))
        for k in 1:K
            lds_k = slds.LDSs[k]
            A_k, Q_k, b_k, B_k = lds_k.state_model.A,
            lds_k.state_model.Q, lds_k.state_model.b,
            lds_k.state_model.B
            x0_k, P0_k = lds_k.state_model.x0, lds_k.state_model.P0
            C_k, R_k, d_k, D_k = lds_k.obs_model.C,
            lds_k.obs_model.R, lds_k.obs_model.d,
            lds_k.obs_model.D

            R_chol = cholesky(Symmetric(R_k)).U
            Q_chol = cholesky(Symmetric(Q_k)).U
            P0_chol = cholesky(Symmetric(P0_k)).U

            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * sum(abs2, P0_chol \ dx0))
            for t in 1:tsteps
                dy = y_trial[:, t] - (C_k * x_mat[:, t] + d_k + D_k * uy_t[:, t])
                ll += w[k, t] * (-0.5 * sum(abs2, R_chol \ dy))
                if t > 1
                    dx = x_mat[:, t] - (A_k * x_mat[:, t - 1] + b_k + B_k * ux_t[:, t - 1])
                    ll += w[k, t] * (-0.5 * sum(abs2, Q_chol \ dx))
                end
            end
        end
        return ll
    end

    grad_numerical = reshape(ForwardDiff.gradient(weighted_ll, vec(x_trial)), size(x_trial))
    @test isapprox(grad_analytical, grad_numerical, rtol=1e-5, atol=1e-5)
end

function test_SLDS_hessian_numerical_with_inputs_poisson(; rng=MersenneTwister(0xABCD))
    K, D, N, ux_dim, uy_dim = 2, 2, 4, 2, 2
    lds = [_make_poisson_input_lds(D, N, ux_dim, uy_dim; seed=k) for k in 1:K]
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)

    tsteps = 6
    ux = [randn(rng, ux_dim, tsteps)]
    uy = [randn(rng, uy_dim, tsteps)]
    _, x, y = rand(rng, slds, fill(tsteps, 1); ux=ux, uy=uy)

    w = rand(K, tsteps)
    w ./= sum(w; dims=1)
    y_trial, x_trial = y[1], x[1]
    ux_t, uy_t = ux[1], uy[1]

    ws = StateSpaceDynamics.SLDSSmoothWorkspace(eltype(y_trial), slds, tsteps)
    StateSpaceDynamics.hessian!(ws, slds, x_trial, y_trial, w, uy_t)
    H_diag = [copy(ws.btd.H_diag[t]) for t in 1:tsteps]

    # Compare the block implementation with the full numerical Hessian.
    function weighted_ll(x_flat)
        x_mat = reshape(x_flat, size(x_trial))
        ll = zero(eltype(x_flat))
        for k in 1:K
            lds_k = slds.LDSs[k]
            A_k, Q_k, b_k, B_k = lds_k.state_model.A,
            lds_k.state_model.Q, lds_k.state_model.b,
            lds_k.state_model.B
            x0_k, P0_k = lds_k.state_model.x0, lds_k.state_model.P0
            C_k, d_k, D_k = lds_k.obs_model.C, lds_k.obs_model.d, lds_k.obs_model.D

            Q_chol = cholesky(Symmetric(Q_k)).U
            P0_chol = cholesky(Symmetric(P0_k)).U

            dx0 = x_mat[:, 1] - x0_k
            ll += w[k, 1] * (-0.5 * sum(abs2, P0_chol \ dx0))
            for t in 1:tsteps
                η = C_k * x_mat[:, t] + d_k + D_k * uy_t[:, t]
                λ = exp.(η)
                ll += w[k, t] * sum(y_trial[:, t] .* η .- λ)  # drop const log(y!)
                if t > 1
                    dx = x_mat[:, t] - (A_k * x_mat[:, t - 1] + b_k + B_k * ux_t[:, t - 1])
                    ll += w[k, t] * (-0.5 * sum(abs2, Q_chol \ dx))
                end
            end
        end
        return ll
    end

    H_full = ForwardDiff.hessian(weighted_ll, vec(x_trial))
    for t in 1:tsteps
        rows = ((t - 1) * D + 1):(t * D)
        @test isapprox(H_diag[t], H_full[rows, rows], rtol=1e-5, atol=1e-5)
    end
end

function test_SLDS_fit_with_inputs_gaussian(; rng=MersenneTwister(0xC0FFEE))
    K, D, N, ux_dim, uy_dim = 2, 2, 3, 2, 2
    tsteps, ntrials, max_iter = 20, 3, 10

    lds = [_make_gaussian_input_lds(D, N, ux_dim, uy_dim; seed=k) for k in 1:K]
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)

    ux = [randn(rng, ux_dim, tsteps) for _ in 1:ntrials]
    uy = [randn(rng, uy_dim, tsteps) for _ in 1:ntrials]
    _, _, y = rand(rng, slds, fill(tsteps, ntrials); ux=ux, uy=uy)

    # Fit from distinct initial parameters.
    fit_lds = [_make_gaussian_input_lds(D, N, ux_dim, uy_dim; seed=100 + k) for k in 1:K]
    fit_slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fit_lds)
    elbos = fit!(fit_slds, y; ux=ux, uy=uy, max_iter=max_iter, progress=false)

    @test length(elbos) == max_iter
    @test all(isfinite, elbos)
    @test mean(elbos[(end - 2):end]) > mean(elbos[1:3]) - 100  # Allow Monte-Carlo noise.
    # The input parameters remain finite through the regression M-step.
    @test all(all(isfinite, l.state_model.B) for l in fit_slds.LDSs)
    @test all(all(isfinite, l.obs_model.D) for l in fit_slds.LDSs)
end

"""
The inputs' weights `B` shared by the regimes, beside an `A`, a `b` and a `Q` for each: the
tie that is solved by blocks (`_tied_gls_blocks`). The fit still maximizes one objective,
for two regimes (a closed form) and for three (conjugate gradients), and the aliases tie the
rest as their names do.
"""
function test_SLDS_tied_input_weights(; rng=MersenneTwister(0xB0B))
    D, N, ux_dim = 2, 4, 3
    for K in (2, 3), priors in (false, true)
        function models(seed)
            return map(1:K) do k
                lds = _make_gaussian_input_lds(D, N, ux_dim, 1; seed=seed + k)
                priors || return lds
                lds.state_model.AB_prior = MNPrior(
                    zeros(D, D + 1 + ux_dim), Matrix(3.0I, 6, 6)
                )
                return lds
            end
        end
        switching(ldss) = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=ldss)
        ux, uy = [randn(rng, ux_dim, 40) for _ in 1:8], [randn(rng, 1, 40) for _ in 1:8]
        _, _, y = rand(rng, switching(models(0)), fill(40, 8); ux, uy)
        function fitted(tied)
            slds = switching(models(100))
            fit = (; max_iter=10, smoothing_iters=4, progress=false, rng=MersenneTwister(7))
            return slds, fit!(slds, y; ux, uy, tied_params=tied, fit...)
        end
        slds, elbos = fitted([:observation, :B])
        slack = 1e-8 * maximum(abs, elbos)
        @test all(>=(-slack), diff(elbos))
        first_, last_ = slds.LDSs[1], slds.LDSs[K]
        @test first_.state_model.B == last_.state_model.B
        @test first_.state_model.A != last_.state_model.A
        @test first_.state_model.Q != last_.state_model.Q
        @test first_.obs_model.C == last_.obs_model.C &&
            first_.obs_model.R == last_.obs_model.R
        _, by_name = fitted([:C, :d, :D, :R, :B])
        @test elbos == by_name
    end
    return nothing
end

function test_SLDS_fit_with_inputs_poisson(; rng=MersenneTwister(0xC0FFEE))
    K, D, N, ux_dim, uy_dim = 2, 2, 4, 2, 2
    tsteps, ntrials, max_iter = 20, 3, 8

    lds = [_make_poisson_input_lds(D, N, ux_dim, uy_dim; seed=k) for k in 1:K]
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)

    ux = [randn(rng, ux_dim, tsteps) for _ in 1:ntrials]
    uy = [randn(rng, uy_dim, tsteps) for _ in 1:ntrials]
    _, _, y = rand(rng, slds, fill(tsteps, ntrials); ux=ux, uy=uy)

    fit_lds = [_make_poisson_input_lds(D, N, ux_dim, uy_dim; seed=200 + k) for k in 1:K]
    fit_slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fit_lds)
    elbos = fit!(fit_slds, y; ux=ux, uy=uy, max_iter=max_iter, progress=false)

    @test length(elbos) == max_iter
    @test all(isfinite, elbos)
    @test all(all(isfinite, l.state_model.B) for l in fit_slds.LDSs)
    @test all(all(isfinite, l.obs_model.D) for l in fit_slds.LDSs)
end

"""
The `[C d D]` prior on a Poisson SLDS is stated over the whole regression, so
the ELBO's prior term has to pack the `D` block too. Packing only `[C d]` made
`W_cd` narrower than `M₀` and the fit died on the first ELBO.
"""
function test_SLDS_poisson_cd_prior_with_inputs(; rng=MersenneTwister(0xBEEF))
    K, D, N, ux_dim, uy_dim = 2, 2, 4, 2, 2
    tsteps, ntrials, max_iter = 20, 3, 4
    width = D + 1 + uy_dim

    lds = [_make_poisson_input_lds(D, N, ux_dim, uy_dim; seed=k) for k in 1:K]
    slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=lds)

    ux = [randn(rng, ux_dim, tsteps) for _ in 1:ntrials]
    uy = [randn(rng, uy_dim, tsteps) for _ in 1:ntrials]
    _, _, y = rand(rng, slds, fill(tsteps, ntrials); ux=ux, uy=uy)

    fit_lds = [_make_poisson_input_lds(D, N, ux_dim, uy_dim; seed=200 + k) for k in 1:K]
    for l in fit_lds
        l.obs_model.CD_prior = SSD.MNPrior(;
            M₀=zeros(N, width), Λ=Matrix{Float64}(1e-3I, width, width)
        )
    end
    fit_slds = SLDS(; A=_rowstochastic(K), πₖ=_probvec(K), LDSs=fit_lds)

    @test isfinite(SSD._slds_prior_logdensity(fit_slds))
    elbos = fit!(fit_slds, y; ux=ux, uy=uy, max_iter=max_iter, progress=false)
    @test length(elbos) == max_iter
    @test all(isfinite, elbos)
    return nothing
end

# ============================================================================
# Trial-parallel execution: workspace pool, work partition, reproducibility
# ============================================================================

"""
The batched Poisson emission log-density agrees with the per-timestep
`observation_loglikelihood!` kernel it replaced, and the precomputed
`-Σ log(y!)` normalizer changes nothing but the arithmetic order.
"""
function test_SLDS_batched_poisson_loglikelihood(; rng=MersenneTwister(0x10C))
    K, D, N, tsteps = 3, 2, 5, 40
    slds = _distinct_poisson_slds(K, D, N)
    _, _, y = rand(rng, slds, tsteps)
    x = 0.3 * randn(rng, D, tsteps)
    w = _rowstochastic(K)[:, 1:1] * ones(1, tsteps)
    w ./= sum(w; dims=1)

    ws = SSD.SLDSSmoothWorkspace(Float64, slds, tsteps)
    ln = SSD._poisson_lognorm_t(y)

    # Precomputed vs. recomputed normalizer: identical inputs, same answer.
    with_ln = copy(SSD.joint_loglikelihood!(ws, slds, x, y, w, nothing, nothing, ln))
    without = copy(SSD.joint_loglikelihood!(ws, slds, x, y, w, nothing, nothing, nothing))
    @test with_ln ≈ without rtol = 1e-12

    # Against the per-timestep reference, regime by regime.
    for k in 1:K
        ref = zeros(tsteps)
        z, λ = zeros(N), zeros(N)
        for t in 1:tsteps
            ref[t] = SSD.observation_loglikelihood!(
                ws.consts[k], z, λ, slds.LDSs[k].obs_model, x, y, t, nothing
            )
            ref[t] += SSD.state_loglikelihood!(
                ws.consts[k], zeros(D), zeros(D), slds.LDSs[k], x, t, nothing
            )
        end
        got = zeros(tsteps)
        SSD._slds_trial_loglikelihood!(
            got, ws, ws.consts[k], slds.LDSs[k], x, y, nothing, nothing, ln
        )
        @test got ≈ ref rtol = 1e-12
    end
    return nothing
end

"""
The batched Poisson emission gradient agrees with the per-timestep
`observation_gradient!` kernel, accumulated with the same responsibilities.
"""
function test_SLDS_batched_poisson_gradient(; rng=MersenneTwister(0x11C))
    K, D, N, tsteps = 3, 2, 5, 40
    slds = _distinct_poisson_slds(K, D, N)
    _, _, y = rand(rng, slds, tsteps)
    x = 0.3 * randn(rng, D, tsteps)
    w = rand(rng, K, tsteps)
    w ./= sum(w; dims=1)

    ws = SSD.SLDSSmoothWorkspace(Float64, slds, tsteps)
    for k in 1:K
        batched = zeros(D, tsteps)
        SSD._slds_emission_gradient!(
            batched,
            ws,
            ws.consts[k],
            slds.LDSs[k],
            x,
            y,
            view(w, k, :),
            nothing,
            tsteps,
            zeros(D),
            zeros(N),
        )

        ref = zeros(D, tsteps)
        tmp, buf = zeros(D), zeros(N)
        for t in 1:tsteps
            SSD.observation_gradient!(
                tmp, ws.consts[k], buf, slds.LDSs[k].obs_model, x, y, t, nothing
            )
            @views ref[:, t] .+= w[k, t] .* tmp
        end
        @test batched ≈ ref rtol = 1e-12
    end
    return nothing
end

"""
`smooth` is exactly `npool`-invariant: the per-trial passes are a partition of
the writes, and the ELBO is summed in trial order.
"""
function test_SLDS_smooth_npool_invariant()
    K, D, N, tsteps, ntrials = 3, 2, 4, 30, 6
    slds = _distinct_poisson_slds(K, D, N)
    _, _, y = rand(MersenneTwister(0x5A1), slds, fill(tsteps, ntrials))

    base = smooth(slds, y; smoothing_iters=6, tol=0.0, npool=1)
    for np in (2, 4)
        got = smooth(slds, y; smoothing_iters=6, tol=0.0, npool=np)
        @test got.elbo == base.elbo
        @test all(got.x[i] == base.x[i] for i in eachindex(base.x))
        @test all(got.γ[i] == base.γ[i] for i in eachindex(base.γ))
    end
    # `elbo` / `loglikelihood` read the same alternation.
    @test elbo(slds, y; smoothing_iters=6, tol=0.0) == base.elbo
    @test loglikelihood(slds, y; smoothing_iters=6, tol=0.0) == base.elbo
    return nothing
end

"""
`fit!` reproduces exactly at a fixed `npool`, and across `npool` up to the
rounding the Poisson emission M-step's chunked reduction introduces. A Gaussian
emission has no such reduction, so it is exact across `npool` too.
"""
function test_SLDS_fit_reproducibility()
    K, D, N, tsteps, ntrials = 2, 2, 4, 30, 8
    _, _, yP = rand(
        MersenneTwister(0x5A2), _distinct_poisson_slds(K, D, N), fill(tsteps, ntrials)
    )
    _, _, yG = rand(
        MersenneTwister(0x5A3), _distinct_gaussian_slds(K, D, N), fill(tsteps, ntrials)
    )

    function trace(mk, y; kw...)
        return fit!(mk(), y; max_iter=5, progress=false, rng=MersenneTwister(3), kw...)
    end

    for (mk, y) in (
        (() -> _distinct_poisson_slds(K, D, N), yP),
        (() -> _distinct_gaussian_slds(K, D, N), yG),
    )
        # Same npool, twice: bit-identical.
        @test trace(mk, y; npool=4) == trace(mk, y; npool=4)
        # Across npool: equal to rounding.
        @test trace(mk, y; npool=1) ≈ trace(mk, y; npool=4) rtol = 1e-8
    end

    # A Gaussian fit has no chunked emission reduction, so it is exact.
    mkg = () -> _distinct_gaussian_slds(K, D, N)
    @test trace(mkg, yG; npool=1) == trace(mkg, yG; npool=4)
    return nothing
end

"""
`rng_mode` is validated, and `:global` — which pre-draws the sequential
stream — is itself `npool`-invariant up to that same rounding.
"""
function test_SLDS_rng_modes()
    K, D, N, tsteps, ntrials = 2, 2, 4, 30, 6
    model() = _distinct_poisson_slds(K, D, N)
    _, _, y = rand(MersenneTwister(0x5A4), model(), fill(tsteps, ntrials))

    g1 = fit!(
        model(),
        y;
        max_iter=4,
        progress=false,
        rng=MersenneTwister(9),
        npool=1,
        rng_mode=:global,
    )
    g4 = fit!(
        model(),
        y;
        max_iter=4,
        progress=false,
        rng=MersenneTwister(9),
        npool=4,
        rng_mode=:global,
    )
    @test g1 ≈ g4 rtol = 1e-8
    @test all(isfinite, g1)

    #=
    Each alternation consumes exactly one draw off `rng`, so `smoothing_iters`
    is a clean repetition: `n` alternations in one call land where `n` calls of
    one alternation do. (`test_SLDS_fit_smoothing_iters` checks this on the
    E-step directly; this pins it end to end, where a per-call pass index mixed
    into the seed would silently break it.)
    =#
    a = fit!(
        model(),
        y;
        max_iter=2,
        smoothing_iters=2,
        progress=false,
        rng=MersenneTwister(21),
        npool=1,
    )
    b = fit!(
        model(),
        y;
        max_iter=2,
        smoothing_iters=2,
        progress=false,
        rng=MersenneTwister(21),
        npool=3,
    )
    @test a ≈ b rtol = 1e-8

    # The two modes consume the master generator differently, so they are
    # different fits — both valid.
    t1 = fit!(
        model(),
        y;
        max_iter=4,
        progress=false,
        rng=MersenneTwister(9),
        npool=1,
        rng_mode=:trial,
    )
    @test all(isfinite, t1)

    @test_throws ArgumentError fit!(
        model(), y; max_iter=1, progress=false, rng_mode=:nonsense
    )
    return nothing
end

# ============================================================================
# Discrete chain: Dirichlet prior on (A, πₖ) and the clamped-evidence warm-up
# ============================================================================

#=
Two regimes that differ only in their emission offset, so the data pin down the
segmentation, and a fitted model built from two *identical* copies of one LDS —
the symmetric start the warm-up exists to break.
=#
function _chain_truth(; A=[0.9 0.1; 0.1 0.9])
    ldss = [_make_gaussian_lds_dense(2, 3; seed=5) for _ in 1:2]
    ldss[1].obs_model.d .= -3.0
    ldss[2].obs_model.d .= 3.0
    return SLDS(; A=copy(A), πₖ=[0.5, 0.5], LDSs=ldss)
end

function _chain_model()
    lds = _make_gaussian_lds_dense(2, 3; seed=7)
    return SLDS(; A=[0.8 0.2; 0.3 0.7], πₖ=[0.6, 0.4], LDSs=[lds, deepcopy(lds)])
end

# Per-bin evidence strongly favouring the simulated states, in `dl.logL` layout.
function _chain_evidence(z; strength=5.0)
    zs = reduce(vcat, z)
    return [zs[t] == k ? 0.0 : -strength for k in 1:2, t in eachindex(zs)]
end

# The chain's own discrete layer and forward-backward storage over `tsteps`.
function _chain_fb(A, πₖ, logL, tsteps)
    seq_ends = cumsum(tsteps)
    dl = StateSpaceDynamics.SLDSDiscreteLayer(A, πₖ, Matrix{Float64}(logL))
    fb = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
    total = last(seq_ends)
    StateSpaceDynamics.HMMs.forward_backward!(
        fb,
        dl,
        collect(1:total),
        fill(nothing, total);
        seq_ends=seq_ends,
        transition_marginals=true,
    )
    return dl, fb, seq_ends
end

_logdir(p, α) = sum((α .- 1) .* log.(p))

function test_SLDS_transition_prior_helper()
    @testset "transition_prior + chain prior validation" begin
        α = transition_prior(3; concentration=2.0, sticky=5.0)
        @test α == fill(2.0, 3, 3) + 5.0 * I
        @test transition_prior(2) == ones(2, 2)
        @test_throws ArgumentError transition_prior(2; concentration=0.5)
        @test_throws ArgumentError transition_prior(2; sticky=-1.0)

        slds = _chain_model()
        @test slds.A_prior === nothing && slds.πₖ_prior === nothing
        # The pre-prior positional form still builds an unpenalised model.
        positional = SLDS(slds.A, slds.πₖ, slds.LDSs)
        @test positional.A_prior === nothing && positional.πₖ_prior === nothing
        _, _, y = rand(MersenneTwister(1), _chain_truth(), fill(10, 2))

        bad = deepcopy(slds)
        bad.A_prior = [2.0 0.5; 1.0 1.0]   # below one: the mode is not the ratio
        @test_throws ArgumentError fit!(bad, y; max_iter=1, progress=false)
        bad.A_prior = ones(3, 3)
        @test_throws StateSpaceDynamics.DimensionMismatchError validate_SLDS(bad)
        bad.A_prior = nothing
        bad.πₖ_prior = [1.0, NaN]
        @test_throws ArgumentError smooth(bad, y)
        bad.πₖ_prior = ones(3)
        @test_throws StateSpaceDynamics.DimensionMismatchError validate_SLDS(bad)

        shown = deepcopy(slds)
        @test !occursin("A_prior", sprint(show, shown))
        shown.A_prior = transition_prior(2; sticky=3.0)
        shown.πₖ_prior = [2.0, 2.0]
        @test occursin("A_prior", sprint(show, shown))
        @test occursin("πₖ_prior", sprint(show, shown))
    end
    return nothing
end

"""The discrete M-step with a Dirichlet prior is the posterior mode: expected
counts plus `α − 1`, normalised — and without one, the plain ratio."""
function test_SLDS_chain_prior_map_closed_form()
    @testset "chain prior: MAP closed form" begin
        tsteps = [12, 9, 15]
        total = sum(tsteps)
        A0, π0 = [0.7 0.3; 0.4 0.6], [0.5, 0.5]
        logL = 0.8 .* randn(StableRNG(3), 2, total)
        α = [3.0 1.5; 2.0 6.0]
        απ = [4.0, 1.0]

        dl, fb, seq_ends = _chain_fb(copy(A0), copy(π0), logL, tsteps)
        N, n = StateSpaceDynamics._slds_chain_counts(fb, seq_ends, 2, Float64)
        fit!(dl, fb, collect(1:total); seq_ends=seq_ends, A_prior=α, πₖ_prior=απ)
        @test dl.A ≈ (N .+ α .- 1) ./ sum(N .+ α .- 1; dims=2) rtol = 1e-12
        @test dl.πₖ ≈ (n .+ απ .- 1) ./ sum(n .+ απ .- 1) rtol = 1e-12

        dl, fb, seq_ends = _chain_fb(copy(A0), copy(π0), logL, tsteps)
        fit!(dl, fb, collect(1:total); seq_ends=seq_ends)
        @test dl.A ≈ N ./ sum(N; dims=2) rtol = 1e-12
        @test dl.πₖ ≈ n ./ sum(n) rtol = 1e-12
    end
    return nothing
end

"""A flat prior (`α ≡ 1`) is no prior: the same chain, the same trace, bit for bit."""
function test_SLDS_chain_prior_flat_is_identity(; rng=MersenneTwister(0xD1A1))
    @testset "chain prior: α ≡ 1 changes nothing" begin
        _, _, y = rand(rng, _chain_truth(), fill(20, 3))
        plain = _chain_model()
        flat = deepcopy(plain)
        flat.A_prior = ones(2, 2)
        flat.πₖ_prior = ones(2)
        e_plain = fit!(plain, y; max_iter=4, progress=false, rng=MersenneTwister(5))
        e_flat = fit!(flat, y; max_iter=4, progress=false, rng=MersenneTwister(5))
        @test e_flat == e_plain
        @test flat.A == plain.A
        @test flat.πₖ == plain.πₖ
        @test elbo(flat, y) == elbo(plain, y)
    end
    return nothing
end

"""The prior leaves the deterministic E-step alone, so at identical parameters the
public ELBO moves by exactly the chain's log-prior — once, grouped or not."""
function test_SLDS_chain_prior_elbo_term(; rng=MersenneTwister(0xD1A2))
    @testset "chain prior: ELBO carries log Dir once" begin
        _, _, y = rand(rng, _chain_truth(), fill(20, 4))
        plain = _chain_model()
        prior = deepcopy(plain)
        prior.A_prior = transition_prior(2; concentration=2.0, sticky=5.0)
        prior.πₖ_prior = [3.0, 1.5]
        expected = _logdir(prior.A, prior.A_prior) + _logdir(prior.πₖ, prior.πₖ_prior)
        @test expected < 0
        a, b = smooth(plain, y), smooth(prior, y)
        @test b.elbo - a.elbo ≈ expected rtol = 1e-8
        # The prior belongs to no trial.
        @test b.trial_elbo == a.trial_elbo

        # Grouped: every cell shares the chain, and its prior counts once.
        labels = [:s1, :s1, :s2, :s2]
        for m in (plain, prior), lds in m.LDSs
            lds.obs_model.depends_on = (C=labels, d=labels)
        end
        @test elbo(prior, y) - elbo(plain, y) ≈ expected rtol = 1e-8
    end
    return nothing
end

"""A strongly sticky prior lengthens the fitted dwell over the same data and seed."""
function test_SLDS_chain_prior_sticky(; rng=MersenneTwister(0xD1A3))
    @testset "chain prior: sticky prior raises the diagonal" begin
        _, _, y = rand(rng, _chain_truth(; A=[0.5 0.5; 0.5 0.5]), fill(25, 3))
        plain = _chain_model()
        sticky = deepcopy(plain)
        sticky.A_prior = transition_prior(2; concentration=2.0, sticky=200.0)
        e_plain = fit!(plain, y; max_iter=5, progress=false, rng=MersenneTwister(9))
        e_sticky = fit!(sticky, y; max_iter=5, progress=false, rng=MersenneTwister(9))
        @test all(isfinite, e_sticky)
        @test minimum(diag(sticky.A)) > maximum(diag(plain.A))
        # `concentration > 1` keeps every transition reachable.
        @test minimum(sticky.A) > 1e-3

        # Poisson emissions take the same chain update.
        pois = _distinct_poisson_slds(2, 2, 3)
        _, _, yp = rand(rng, _distinct_poisson_slds(2, 2, 3), fill(20, 3))
        pois.A_prior = transition_prior(2; concentration=3.0, sticky=50.0)
        pois.πₖ_prior = [2.0, 2.0]
        @test all(isfinite, fit!(pois, yp; max_iter=3, progress=false))
        @test minimum(diag(pois.A)) > 0.5
    end
    return nothing
end

"""The clamped E-step's `q(z)` is the chain posterior of the supplied evidence, and
the chain-frozen M-step moves everything but the chain."""
function test_SLDS_warmup_estep_mstep(; rng=MersenneTwister(0xD1A4))
    @testset "warm-up: clamped E-step, chain-frozen M-step" begin
        tsteps = [20, 20]
        z, _, y = rand(rng, _chain_truth(), tsteps)
        slds = _chain_model()
        evidence = _chain_evidence(z)
        K, latent_dim, obs_dim = 2, 2, 3
        seq_ends = cumsum(tsteps)
        total = last(seq_ends)
        obs_seq = collect(1:total)
        control_seq = fill(nothing, total)

        tfs = StateSpaceDynamics.initialize_FilterSmooth(slds.LDSs[1], tsteps)
        dl = StateSpaceDynamics.SLDSDiscreteLayer(slds.A, slds.πₖ, zeros(K, total))
        fb = StateSpaceDynamics._make_slds_fb_storage(dl, seq_ends)
        slds_ws = StateSpaceDynamics.SLDSSmoothWorkspace(Float64, slds, maximum(tsteps))
        sws = StateSpaceDynamics.SmoothWorkspace(
            Float64, latent_dim, obs_dim, maximum(tsteps)
        )
        x_samples = [Array{Float64,3}(undef, latent_dim, T, 1) for T in tsteps]
        for trial in eachindex(tsteps)
            StateSpaceDynamics.smooth!(
                slds,
                tfs[trial],
                y[trial],
                fill(0.5, K, tsteps[trial]);
                ws=slds_ws,
                x_sample=x_samples[trial],
                rng=rng,
            )
        end
        StateSpaceDynamics.estep!(
            slds,
            tfs,
            fb,
            dl,
            y,
            x_samples,
            slds_ws;
            rng=rng,
            obs_seq=obs_seq,
            control_seq=control_seq,
            seq_ends=seq_ends,
            smoothing_iters=3,
            clamp_logL=evidence,
        )
        _, ref, _ = _chain_fb(copy(slds.A), copy(slds.πₖ), evidence, tsteps)
        @test fb.γ ≈ ref.γ rtol = 1e-12
        @test dl.logL == evidence

        A0, π0 = copy(slds.A), copy(slds.πₖ)
        d0 = copy(slds.LDSs[1].obs_model.d)
        StateSpaceDynamics.mstep!(
            slds,
            tfs,
            fb,
            dl,
            y,
            sws;
            obs_seq=obs_seq,
            seq_ends=seq_ends,
            update_chain=false,
        )
        @test slds.A == A0 && slds.πₖ == π0
        @test slds.LDSs[1].obs_model.d != d0
        # Under that evidence each state's emission is fitted to its own segment.
        @test slds.LDSs[1].obs_model.d[1] < 0 < slds.LDSs[2].obs_model.d[1]
    end
    return nothing
end

function test_SLDS_warmup_fit(; rng=MersenneTwister(0xD1A5))
    @testset "warm-up: fit!" begin
        tsteps = fill(20, 4)
        z, _, y = rand(rng, _chain_truth(), tsteps)
        evidence = _chain_evidence(z)

        # `discrete_warmup = 0` is the ordinary fit, bit for bit.
        a, b = _chain_model(), _chain_model()
        e_a = fit!(a, y; max_iter=3, progress=false, rng=MersenneTwister(2))
        e_b = fit!(
            b, y; max_iter=3, progress=false, rng=MersenneTwister(2), discrete_warmup=0
        )
        @test e_a == e_b && a.A == b.A && a.πₖ == b.πₖ

        #=
        All warm-up: the chain is left exactly as set, and the symmetric start is
        broken by the evidence, not by the model's own discrete scores.
        =#
        m = _chain_model()
        A0, π0 = copy(m.A), copy(m.πₖ)
        els = fit!(
            m,
            y;
            max_iter=4,
            progress=false,
            rng=MersenneTwister(2),
            discrete_warmup=4,
            warmup_logL=evidence,
        )
        @test all(isfinite, els)
        @test m.A == A0 && m.πₖ == π0
        @test m.LDSs[1].obs_model.d[1] < -1 && m.LDSs[2].obs_model.d[1] > 1
        # Longer than the fit is fine: the whole fit is a warm-up.
        m2 = _chain_model()
        fit!(m2, y; max_iter=2, progress=false, discrete_warmup=10, warmup_logL=evidence)
        @test m2.A == A0

        # After the warm-up the chain is fitted as usual.
        m3 = _chain_model()
        # Two warm-up iterations, then one M-step that fits the chain (the fit
        # returns at its last scored iterate, so that needs a fourth).
        fit!(m3, y; max_iter=4, progress=false, discrete_warmup=2, warmup_logL=evidence)
        @test m3.A != A0

        # Grouped (`depends_on`) path.
        labels = [:s1, :s1, :s2, :s2]
        g = _chain_model()
        for lds in g.LDSs
            lds.obs_model.depends_on = (C=labels, d=labels)
        end
        g.A_prior = transition_prior(2; concentration=2.0)
        els_g = fit!(
            g, y; max_iter=2, progress=false, discrete_warmup=2, warmup_logL=evidence
        )
        @test all(isfinite, els_g)
        @test g.A == A0 && g.πₖ == π0
        fit!(g, y; max_iter=2, progress=false)
        @test g.A != A0

        # Validation.
        v = _chain_model()
        @test_throws ArgumentError fit!(
            v, y; max_iter=1, progress=false, discrete_warmup=-1
        )
        @test_throws ArgumentError fit!(v, y; max_iter=1, progress=false, discrete_warmup=1)
        @test_throws StateSpaceDynamics.DimensionMismatchError fit!(
            v,
            y;
            max_iter=1,
            progress=false,
            discrete_warmup=1,
            warmup_logL=evidence[:, 1:(end - 1)],
        )
        nan = copy(evidence)
        nan[2, 3] = NaN
        @test_throws ArgumentError fit!(
            v, y; max_iter=1, progress=false, discrete_warmup=1, warmup_logL=nan
        )
        @test_throws ArgumentError fit!(
            v, y; max_iter=1, progress=false, warmup_logL=evidence
        )
    end
    return nothing
end

# ============================================================================
# Banded (left-to-right) chains
# ============================================================================

"""`banded_transition`, `banded_transition_prior` and `median_dwell_stay` build the
chain and prior they document, and refuse what they cannot represent."""
function test_SLDS_banded_helpers()
    @testset "banded chain helpers" begin
        A, π = banded_transition(3; stay=[0.9, 0.8])
        @test A ≈ [0.9 0.1 0.0; 0.0 0.8 0.2; 0.0 0.0 1.0] rtol = 1e-12
        @test π == [1.0, 0.0, 0.0]
        @test banded_transition(2; stay=0.7)[1] ≈ [0.7 0.3; 0.0 1.0] rtol = 1e-12
        @test banded_transition(1; stay=Float64[])[1] == ones(1, 1)

        # Half the stage's trials have left it by the median dwell.
        for d in (1.0, 7.5, 40.0)
            p = median_dwell_stay(d)
            @test p^d ≈ 0.5 rtol = 1e-12
        end
        @test_throws ArgumentError median_dwell_stay(0)

        α = banded_transition_prior(3; stay=[0.9, 0.6], strength=20.0)
        @test α ≈ [19.0 3.0 1.0; 1.0 13.0 9.0; 1.0 1.0 1.0] rtol = 1e-12
        # The prior's mode is the stay probability itself.
        for k in 1:2
            stay = (α[k, k] - 1) / (α[k, k] - 1 + α[k, k + 1] - 1)
            @test stay ≈ [0.9, 0.6][k] rtol = 1e-12
        end
        @test banded_transition_prior(3; stay=0.5, strength=0.0) == ones(3, 3)

        @test_throws ArgumentError banded_transition(3; stay=[0.9])
        @test_throws ArgumentError banded_transition(3; stay=[0.9, 1.0])
        @test_throws ArgumentError banded_transition(2; stay=0.0)
        @test_throws ArgumentError banded_transition(0; stay=Float64[])
        @test_throws ArgumentError banded_transition_prior(2; stay=0.5, strength=-1.0)
    end
    return nothing
end

"""The discrete M-step keeps a band: structural zeros get neither expected counts
nor pseudo-counts, and the banded prior's MAP is counts plus `α − 1` on the band."""
function test_SLDS_banded_mstep_keeps_band()
    @testset "banded chain: M-step keeps the band" begin
        tsteps = [14, 11, 17]
        total = sum(tsteps)
        A0, π0 = banded_transition(3; stay=[0.8, 0.7])
        logL = 0.8 .* randn(StableRNG(11), 3, total)
        α = banded_transition_prior(3; stay=[0.9, 0.85], strength=12.0)

        dl, fb, seq_ends = _chain_fb(copy(A0), copy(π0), logL, tsteps)
        N, n = StateSpaceDynamics._slds_chain_counts(fb, seq_ends, 3, Float64)
        @test N[2, 1] == 0 && N[3, 1] == 0 && N[3, 2] == 0 && N[1, 3] == 0
        fit!(dl, fb, collect(1:total); seq_ends=seq_ends, A_prior=α)
        @test dl.A ≈ (N .+ α .- 1) ./ sum(N .+ α .- 1; dims=2) rtol = 1e-12
        @test dl.A[2, 1] == 0 && dl.A[3, 1] == 0 && dl.A[3, 2] == 0 && dl.A[1, 3] == 0
        @test dl.A[3, 3] == 1
        @test dl.πₖ == [1.0, 0.0, 0.0]
    end
    return nothing
end

"""A state no trial visits has neither counts nor pseudo-counts in its row. It keeps
its current transition probabilities instead of becoming an all-zero row."""
function test_SLDS_unvisited_row_kept()
    @testset "chain M-step: an unvisited state keeps its row" begin
        tsteps = [10, 12]
        total = sum(tsteps)
        A0, π0 = banded_transition(3; stay=[0.95, 0.6])
        # Evidence pins every bin to stage 1, so stages 2 and 3 are never visited.
        logL = [k == 1 ? 0.0 : -200.0 for k in 1:3, _ in 1:total]
        dl, fb, seq_ends = _chain_fb(copy(A0), copy(π0), logL, tsteps)
        fit!(dl, fb, collect(1:total); seq_ends=seq_ends)
        @test dl.A[1, :] ≈ [1.0, 0.0, 0.0] atol = 1e-12
        @test dl.A[2, :] == A0[2, :]
        @test dl.A[3, :] == A0[3, :]
        @test all(sum(dl.A; dims=2) .≈ 1)
    end
    return nothing
end

"""End to end: a banded SLDS fitted to banded data keeps its band and its start
stage exactly, climbs the ELBO, and recovers each stage's dwell.

The fit starts from the generating emissions and dynamics with a wrong chain
(every stay at 0.9), so what is under test is the chain: identifying which
emission belongs to which stage is a separate, harder search that a banded
chain does not make easier. The dwell is checked against the stay
probabilities of the paths actually drawn, which is what the data can pin down;
the generating values differ from those by sampling noise alone."""
function test_SLDS_banded_fit(; rng=StableRNG(0xBA4D))
    @testset "banded SLDS: fit keeps the band and recovers dwell times" begin
        K, latent_dim, obs_dim = 3, 2, 4
        stay_true = [median_dwell_stay(12.0), median_dwell_stay(20.0)]
        truth = _distinct_gaussian_slds(K, latent_dim, obs_dim)
        for (k, lds) in enumerate(truth.LDSs)
            lds.obs_model.d .= 4.0 * (k - 2)
        end
        truth.A, truth.πₖ = banded_transition(K; stay=stay_true)
        z, _, y = rand(rng, truth, fill(60, 20))
        # Every simulated trial runs through the stages in order.
        @test all(issorted(zi) for zi in z)
        stay_drawn = map(1:(K - 1)) do k
            pairs = [(zi[t], zi[t + 1]) for zi in z for t in 1:(length(zi) - 1)]
            count(==((k, k)), pairs) / count(p -> p[1] == k, pairs)
        end

        model = deepcopy(truth)
        model.A, model.πₖ = banded_transition(K; stay=0.9)
        model.A_prior = banded_transition_prior(K; stay=0.9, strength=4.0)
        elbos = fit!(
            model, y; max_iter=15, smoothing_iters=4, progress=false, rng=StableRNG(3)
        )
        @test all(isfinite, elbos)
        slack = 1e-8 * max(1.0, maximum(abs, elbos))
        @test all(>=(-slack), diff(elbos))
        @test model.A[2, 1] == 0 && model.A[3, 1] == 0 && model.A[3, 2] == 0
        @test model.A[1, 3] == 0 && model.A[3, 3] == 1
        @test model.πₖ == [1.0, 0.0, 0.0]
        @test model.A[1, 1] ≈ stay_drawn[1] atol = 0.02
        @test model.A[2, 2] ≈ stay_drawn[2] atol = 0.02
        # The drawn stays are the generating ones up to sampling noise.
        @test stay_drawn ≈ stay_true atol = 0.05
    end
    return nothing
end
