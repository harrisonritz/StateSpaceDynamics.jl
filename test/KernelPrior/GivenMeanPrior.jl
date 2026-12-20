#=============================================================================
A given Gaussian prior on the mean coefficients `θ = [m; β]` of a
`KernelMNPrior` (`set_given_prior!`), and the prior's saved state
(`prior_state`, `seed!`) (docs/dev/group-priors/PLAN.md, S5).

Included after `KernelDynamicsPrior.jl`, whose helpers (`kd_*`) it uses.
=============================================================================#

# A prior with weights, a mean basis and a posterior, at kernel dimension `k`.
function gm_ready(rng, k; mean=:identity, basis=true)
    kp = KernelMNPrior(
        kd_kernels(rng, k),
        kd_kernels(rng, k);
        mean,
        mean_basis=basis ? kd_network_basis(k) : nothing,
    )
    KDSSD._initialize_prior!(kp.rows, kd_spd(rng, k))
    KDSSD._initialize_prior!(kp.cols, kd_spd(rng, k))
    Qinv, Sxx, Sxx_c = inv(kd_spd(rng, k)), 20 .* kd_spd(rng, k), 15 .* kd_spd(rng, k)
    KDSSD._mn_posterior!(kp, Qinv, 5 .* randn(rng, k, k), Sxx_c, Sxx)
    return kp, (Qinv, Sxx, Sxx_c)
end

# The design of `vec M` on `θ`, dense.
function gm_design(kp, k)
    columns = kp.mean === :identity ? [vec(Matrix(1.0I, k, k))] : Vector{Float64}[]
    mb = kp.mean_basis
    if mb !== nothing
        terms = [zeros(k, k) for _ in 1:length(mb.names)]
        for (c, p) in enumerate(mb.coef)
            terms[p] .+= mb.left[:, c] * mb.right[:, c]'
        end
        append!(columns, vec.(terms))
    end
    return reduce(hcat, columns)
end

@testset "a given prior on [m; β]: q(θ) and the bound against dense formulas" begin
    rng = MersenneTwister(61)
    k = 4
    for (mean, basis) in ((:identity, true), (:identity, false), (:zero, true))
        kp, (Qinv, Sxx, Sxx_c) = gm_ready(rng, k; mean, basis)
        X = gm_design(kp, k)
        d = size(X, 2)
        centre = 0.3 .* randn(rng, d)
        root = randn(rng, d, d)
        precision = 4 .* (root * root' / d + 0.3I)
        @test set_given_prior!(kp, centre, precision) === kp
        U, V = KDSSD._mn_covariances(kp)
        W = inv(kron(V, U))
        Â = kp.posterior.mean
        KDSSD._mn_update_mean!(kp, U, V)
        Λ = X' * W * X + precision
        expected = Λ \ (X' * W * vec(Â) + precision * centre)
        theta, cov = KDSSD._mn_theta(kp)
        @test theta ≈ expected rtol = 1e-9
        @test cov ≈ inv(Λ) rtol = 1e-9
        if mean === :identity
            @test kp.m ≈ expected[1] && kp.m_var ≈ inv(Λ)[1, 1]
        else
            @test kp.m == 0 && kp.m_var == 0
        end
        basis && @test kp.mean_basis.started
        @test vec(KDSSD._mn_mean(kp)) ≈ X * expected rtol = 1e-9

        # The bound over q(A) q(θ), with the given prior's own terms.
        prior_cov = kron(V, U)
        covariance = inv(kron(Sxx, Qinv) + W)
        centred = vec(Â) - X * theta
        e = theta - centre
        dense =
            -k^2 / 2 * log(2π) - logdet(prior_cov) / 2 -
            (dot(centred, W * centred) + tr(W * covariance) + tr(W * (X * cov * X'))) / 2 +
            logdet(2π * ℯ * covariance) / 2 +
            (
                -d * log(2π) + logdet(precision) - dot(e, precision * e) -
                tr(precision * cov)
            ) / 2 +
            logdet(2π * ℯ * cov) / 2
        bound =
            KDSSD._mn_bound(kp) - KDSSD._kernel_logprior(kp.rows) -
            KDSSD._kernel_logprior(kp.cols)
        @test bound ≈ dense rtol = 1e-9

        # Names in another order give the same prior.
        own = vcat(
            mean === :identity ? ["m"] : String[], basis ? kp.mean_basis.names : String[]
        )
        perm = randperm(rng, d)
        stored = deepcopy(kp.given)
        set_given_prior!(kp, centre[perm], precision[perm, perm]; names=own[perm])
        @test kp.given[1] ≈ stored[1] && kp.given[2] ≈ stored[2]

        # Refusals, and clearing.
        @test_throws DimensionMismatch set_given_prior!(
            kp, zeros(d + 1), Matrix(1.0I, d + 1, d + 1)
        )
        @test_throws ArgumentError set_given_prior!(kp, centre, -precision)
        d > 1 && @test_throws ArgumentError set_given_prior!(
            kp, centre, precision .+ triu(ones(d, d), 1)
        )
        @test_throws ArgumentError set_given_prior!(
            kp, centre, precision; names=fill("x", d)
        )
        @test_throws ArgumentError set_given_prior!(kp, fill(NaN, d), precision)
        clear_given_prior!(kp)
        @test kp.given === nothing && kp.m_var == 0 && all(iszero, kp.m_cov)
    end
    none = KernelMNPrior(kd_kernels(rng, k), kd_kernels(rng, k); mean=:zero)
    @test_throws ArgumentError set_given_prior!(none, Float64[], zeros(0, 0))
end

@testset "a given prior on [m; β]: A's term in the loading and its gradient" begin
    rng = MersenneTwister(62)
    for (r, k, latent_scale, basis) in
        ((6, 3, 0.0, true), (3, 5, 0.05, true), (6, 3, 0.0, false))
        H = randn(rng, r, k)
        E(i) = 1e-6 .* reshape(1:(r * k) .== i, r, k)
        kp = KernelMNPrior(
            kd_kernels(rng, r),
            kd_kernels(rng, r);
            latent_scale,
            mean_basis=basis ? kd_network_basis(r) : nothing,
        )
        KDSSD._initialize_prior!(kp.rows, kd_spd(rng, r))
        KDSSD._initialize_prior!(kp.cols, kd_spd(rng, r))
        d = 1 + (basis ? 2r : 0)
        root = randn(rng, d, d)
        cov = 0.02 .* (root * root' / d + 0.1I)
        set_given_prior!(kp, zeros(d), Matrix(1.0I, d, d))
        kp.m, kp.m_var = 0.3, cov[1, 1]
        if basis
            kp.mean_basis.mean .= 0.2 .* randn(rng, 2r)
            kp.mean_basis.cov = cov[2:end, 2:end]
            kp.m_cov = cov[2:end, 1]
        end
        kp.loading = H
        kp.posterior = KDSSD.LoadingPosterior(
            0.5 .* randn(rng, k, k), kd_spd(rng, k), kd_spd(rng, k), rand(rng, k, k)
        )
        FU = cholesky(Symmetric(kernel_covariance(kp.rows)))
        FV = cholesky(Symmetric(kernel_covariance(kp.cols)))
        term(Hx) = first(KDSSD._projected_dynamics_term(Hx, kp, FU, FV))
        _, ∂g = KDSSD._projected_dynamics_term(H, kp, FU, FV)
        numeric = reshape(
            [(term(H .+ E(i)) - term(H .- E(i))) / 2e-6 for i in 1:(r * k)], r, k
        )
        @test ∂g ≈ numeric rtol = 1e-5 atol = 1e-7
        U, V = KDSSD._mn_covariances(kp)
        @test term(H) ≈
            -k / 2 * (logdet(U) + logdet(V)) - tr(U \ KDSSD._mn_row_moment(kp, V)) / 2 rtol =
            1e-10
        # The two moments agree on the shared trace, with m's part in both.
        @test tr(U \ KDSSD._mn_row_moment(kp, V)) ≈ tr(V \ KDSSD._mn_col_moment(kp, U)) rtol =
            1e-9
        without = deepcopy(kp)
        clear_given_prior!(without)
        @test tr(U \ KDSSD._mn_row_moment(kp, V)) > tr(U \ KDSSD._mn_row_moment(without, V))
    end
end

@testset "a given prior on [m; β]: fits" begin
    rng = MersenneTwister(63)
    for (learned, r, k) in ((false, 4, 4), (true, 6, 3))
        Φ, H, truth = kd_system(rng; k, r, p=12)
        y = rand(rng, truth, fill(50, 6))[2]
        d = 1 + 2r
        centre = vcat(0.6, 0.05 .* randn(rng, 2r))
        # A moderate prior: the fit is monotone and θ has a joint posterior.
        prior = KernelMNPrior(
            kd_kernels(rng, r), kd_kernels(rng, r); mean_basis=kd_network_basis(r)
        )
        set_given_prior!(prior, centre, Matrix(25.0I, d, d))
        lds = kd_model(rng, Φ, H; learned, A_prior=prior)
        trace = fit!(lds, y; max_iter=15, progress=false)
        @test all(isfinite, collect(trace)) && kd_nondecreasing(trace)
        @test prior.m_var > 0 && any(!iszero, prior.m_cov)
        theta, cov = KDSSD._mn_theta(prior)
        @test isposdef(Symmetric(cov))
        # The basis's own groups were left alone.
        @test all(prior.mean_basis.lambda .== 1) && prior.mean_basis.mu == zeros(2)
        # A tight prior pins θ at its centre.
        tight = KernelMNPrior(
            kd_kernels(rng, r), kd_kernels(rng, r); mean_basis=kd_network_basis(r)
        )
        set_given_prior!(tight, centre, Matrix(1e8 * I, d, d))
        lds = kd_model(rng, Φ, H; learned, A_prior=tight)
        fit!(lds, y; max_iter=5, progress=false)
        @test first(KDSSD._mn_theta(tight)) ≈ centre atol = 1e-4
    end
end

@testset "prior_state and seed!" begin
    rng = MersenneTwister(64)
    function build(r, k; learned, latent_scale=0.0)
        prior = KernelMNPrior(
            kd_kernels(rng, r; levels=:hierarchical),
            kd_kernels(rng, r);
            latent_scale,
            mean_basis=kd_network_basis(r; df=4.0),
        )
        return prior
    end
    same(a, b) = isequal(a, b)
    function same_state(a, b)
        for side in (:rows, :cols)
            x, y = getfield(a, side), getfield(b, side)
            x === nothing && (@test y === nothing; continue)
            @test same(x.weights, y.weights) && same(x.weights_cov, y.weights_cov)
            @test x.initialized == y.initialized
            for (s, t) in zip(x.trees, y.trees), f in KDSSD._TREE_STATE
                f === :unit_structure && continue
                @test same(getfield(s, f), getfield(t, f))
            end
        end
        @test a.m == b.m && same(a.latent_ridge, b.latent_ridge)
        for f in KDSSD._MEAN_STATE
            @test same(getfield(a.mean_basis, f), getfield(b.mean_basis, f))
        end
    end
    for (learned, r, k, latent_scale) in
        ((false, 4, 4, 0.0), (true, 6, 3, 0.0), (true, 3, 4, 0.1))
        Φ, H, truth = kd_system(rng; k, r, p=12)
        y = rand(rng, truth, fill(50, 6))[2]
        prior = build(r, k; learned, latent_scale)
        lds = kd_model(rng, Φ, H; learned, A_prior=prior)
        fit!(lds, y; max_iter=8, progress=false)
        state = prior_state(prior)
        @test state.rows.initialized && state.mean_basis.started
        latent_scale > 0 && @test state.latent_ridge !== nothing
        # The state is a copy.
        prior.rows.weights .+= 1
        @test state.rows.weights != prior.rows.weights
        prior.rows.weights .-= 1

        # A new prior of the same structure, on the fitted model's parameters.
        fresh = build(r, k; learned, latent_scale)
        other = deepcopy(lds)
        other.state_model.A_prior = fresh
        @test seed!(fresh, state) === fresh
        same_state(prior_state(fresh), state)
        # The start keeps the seeded weights; an unseeded prior re-centres.
        @test isfinite(elbo(other, y))
        @test fresh.posterior !== nothing
        @test same(fresh.rows.weights, state.rows.weights)
        @test same(fresh.cols.weights, state.cols.weights)
        unseeded = build(r, k; learned, latent_scale)
        plain = deepcopy(lds)
        plain.state_model.A_prior = unseeded
        elbo(plain, y)
        @test unseeded.rows.weights != state.rows.weights
        # The seeded fit goes on, finite.
        trace = fit!(other, y; max_iter=3, progress=false)
        @test all(isfinite, collect(trace))
        @test all(isfinite, fresh.rows.weights) && all(isfinite, fresh.mean_basis.mean)
    end
    # A seeded fit carries on exactly as the saved one would have; a given
    # prior set on a seeded prior (a refit) has a finite first bound.
    Φ2, H2, truth2 = kd_system(rng; k=4, r=4, p=12)
    data = rand(rng, truth2, fill(50, 6))[2]
    first_prior = build(4, 4; learned=false)
    lds = kd_model(rng, Φ2, H2; learned=false, A_prior=first_prior)
    fit!(lds, data; max_iter=8, progress=false)
    saved = prior_state(first_prior)
    resumed = deepcopy(lds)
    resumed.state_model.A_prior = build(4, 4; learned=false)
    seed!(resumed.state_model.A_prior, saved)
    fit!(resumed, data; max_iter=6, progress=false)
    same_object = deepcopy(lds)
    fit!(same_object, data; max_iter=6, progress=false)
    @test resumed.state_model.A ≈ same_object.state_model.A rtol = 1e-8
    @test resumed.state_model.Q ≈ same_object.state_model.Q rtol = 1e-8
    refit = deepcopy(lds)
    refit.state_model.A_prior = build(4, 4; learned=false)
    seed!(refit.state_model.A_prior, saved)
    set_given_prior!(
        refit.state_model.A_prior,
        zeros(9),
        Matrix(4.0I, 9, 9);
        names=Symbol.(vcat("m", first_prior.mean_basis.names)),
    )
    @test isfinite(elbo(refit, data))
    trace = fit!(refit, data; max_iter=6, progress=false)
    @test all(isfinite, collect(trace)) && kd_nondecreasing(trace)
    @test kernel_weights(refit.state_model.A_prior).m_sd > 0
    @test kernel_weights(first_prior).m_sd == 0

    # Another structure is refused, and leaves the prior as it was.
    target = build(6, 6; learned=false)
    before = prior_state(target)
    @test_throws DimensionMismatch seed!(target, saved)
    @test !target.rows.initialized
    @test isequal(prior_state(target).rows.weights, before.rows.weights)
    bad = merge(saved, (; m=NaN))
    @test_throws ArgumentError seed!(build(4, 4; learned=false), bad)
    a = build(4, 4; learned=false)
    KDSSD._initialize_prior!(a.rows, kd_spd(rng, 4))
    KDSSD._initialize_prior!(a.cols, kd_spd(rng, 4))
    state = prior_state(a)
    @test_throws DimensionMismatch seed!(build(6, 6; learned=false), state)
    bare = KernelMNPrior(kd_kernels(rng, 4; levels=:hierarchical), kd_kernels(rng, 4))
    @test_throws ArgumentError seed!(bare, state)
end
