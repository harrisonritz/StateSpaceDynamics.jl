#=============================================================================
Summaries of a kernel prior's weights for a group model (`weight_summary`,
`weight_loglik`, `weight_profile`, `offset_summary`) and given priors on them
(`set_given_prior!`) (docs/dev/group-priors/PLAN.md, S6).

The reference for the summaries is the type-II log-likelihood formed densely
over `vec H`, with no rotation into the eigenbasis the package uses.
=============================================================================#

const WISSD = StateSpaceDynamics

wi_spd(rng, n; ridge=0.2) = (X = randn(rng, n, n + 2); X * X' / n + ridge * I)

# A prior with a flat nuisance kernel and a hierarchical type of two kernels.
function wi_plain_prior(rng, r)
    kernels = [
        Kernel(Matrix(1.0I, r, r); name="I", type=:nuisance),
        Kernel(randn(rng, r, 2); name="a", type=:scale, factor=true),
        Kernel(randn(rng, r, 2); name="b", type=:scale, factor=true),
        Kernel(randn(rng, r, 1); name="c", type=:scale, factor=true),
    ]
    return KernelPrior(kernels; levels=(; scale=:hierarchical))
end

# A prior with a scale–correlation structure: scale blocks and one family.
function wi_sc_prior(rng, r)
    n = 8
    G = randn(rng, r, n)
    v = 0.5 .+ rand(rng, n)
    block = [1, 1, 2, 2, 2, 3, 3, 1]
    factor(cols) = (F = zeros(n, 1); F[cols, 1] .= randn(rng, length(cols)); F)
    family = CorrelationFamily([factor(1:4), factor(5:8)]; type=:net, names=["n1", "n2"])
    sc = ScaleCorrelation(G, v, block; names=["b1", "b2", "b3"], families=[family])
    return KernelPrior(
        [Kernel(Matrix(1.0I, r, r); name="I", type=:nuisance)];
        structure=sc,
        levels=(; scale=:hierarchical),
    )
end

# Fit a prior once to a moment, so that its weights and trees are set.
function wi_fitted!(rng, prior; k=4)
    r = prior.dim
    H = cholesky(wi_spd(rng, r)).L * randn(rng, r, k)
    fit_kernel_weights!(prior, H * H' ./ k, k; rounds=3)
    return prior
end

# Statistics of a loading likelihood: A1, rhs, Sxx_c.
function wi_stats(rng, r, k)
    return wi_spd(rng, r), randn(rng, r, k), wi_spd(rng, k; ridge=1.0) .* 20
end

# The type-II log-likelihood over vec H, dense: −½ log|I + (I⊗Σ)K| + ½ η'(K + Π)⁻¹η.
function wi_dense_loglik(Σ, A1, rhs, Sxx_c)
    k = size(rhs, 2)
    K = kron(Sxx_c, A1)
    S = kron(Matrix(1.0I, k, k), Σ)
    η = vec(rhs)
    return -logdet(I + S * K) / 2 + dot(η, (K + inv(S)) \ η) / 2
end

# ½ Σ_j tr(P_j ∂_iΣ P_j ∂_mΣ) with P_j = (Σ + (μ_j A1)⁻¹)⁻¹, by brute force.
function wi_dense_information(Σ, D, A1, Sxx_c)
    μ = eigvals(Symmetric(Sxx_c))
    nw = size(D, 3)
    I_ = zeros(nw, nw)
    for m in μ
        P = inv(Σ + inv(m * A1))
        for i in 1:nw, j in 1:nw
            I_[i, j] += tr(P * D[:, :, i] * P * D[:, :, j]) / 2
        end
    end
    return I_
end

@testset "weight summaries: the type-II likelihood, score and information" begin
    rng = StableRNG(11)
    r, k = 5, 4
    for prior in
        (wi_fitted!(rng, wi_plain_prior(rng, r)), wi_fitted!(rng, wi_sc_prior(rng, r)))
        A1, rhs, Sxx_c = wi_stats(rng, r, k)
        ws = weight_summary(prior, A1, rhs, Sxx_c)
        w = copy(prior.weights)
        nw = length(w)
        @test ws.pooled == collect(1:nw)
        @test isempty(ws.profiled)
        @test ws.theta == w
        @test ws.natural ≈ ws.information * ws.theta .+ ws.score

        # the value: the summary's rotated form against the dense one, as
        # differences (the dense form keeps a constant the package drops)
        dense(v) = wi_dense_loglik(kernel_covariance(prior, v), A1, rhs, Sxx_c)
        w2 = w .+ 0.1 .* randn(rng, nw)
        @test weight_loglik(ws, w2) - weight_loglik(ws, w) ≈ dense(w2) - dense(w) rtol =
            1e-10

        # the score against central differences of the dense value
        h = 1e-5
        fd = [
            (dense(w .+ h .* (1:nw .== i)) - dense(w .- h .* (1:nw .== i))) / (2h) for
            i in 1:nw
        ]
        @test ws.score ≈ fd rtol = 1e-6 atol = 1e-8

        # the expected information against the brute-force sum over columns
        D = WISSD._kernel_derivatives(prior, w)
        @test ws.information ≈
            wi_dense_information(kernel_covariance(prior, w), D, A1, Sxx_c) rtol = 1e-9
        @test isposdef(Symmetric(ws.information + 1e-12I))

        # with an unbounded likelihood precision, k times the per-draw information
        big = weight_summary(prior, A1, rhs, Sxx_c .* 1e9)
        @test big.information ≈ k .* WISSD._kernel_information(prior, w) rtol = 1e-6

        # the profile along one weight is the log-likelihood along it
        grid = w[2] .+ [-0.5, 0.0, 0.3]
        prof = weight_profile(ws, 2, grid)
        @test prof ≈ [weight_loglik(ws, [i == 2 ? g : w[i] for i in 1:nw]) for g in grid]
        @test prof[2] ≈ weight_loglik(ws, w)
    end
end

@testset "weight summaries: profiling, offsets and the pooled set" begin
    rng = StableRNG(12)
    r, k = 5, 3
    prior = wi_fitted!(rng, wi_plain_prior(rng, r); k)
    A1, rhs, Sxx_c = wi_stats(rng, r, k)
    full = weight_summary(prior, A1, rhs, Sxx_c)
    ws = weight_summary(prior, A1, rhs, Sxx_c; pooled=[:scale])
    p = findall(l -> l.type === :scale, prior.labels)
    o = setdiff(1:length(prior.labels), p)
    @test ws.pooled == p
    @test ws.profiled == o
    @test [l.name for l in ws.labels] == ["a", "b", "c"]
    @test weight_summary(prior, A1, rhs, Sxx_c; pooled=p).information ≈ ws.information

    # the Schur complement over the others, under the prior's Gaussian on them
    μw, Λw = WISSD._weight_prior(prior)
    w = prior.weights
    Ioo = full.information[o, o] + Λw[o, o]
    g_o = full.score[o] - (Λw * (w - μw))[o]
    @test ws.information ≈
        full.information[p, p] - full.information[p, o] * (Ioo \ full.information[o, p])
    @test ws.score ≈ full.score[p] - full.information[p, o] * (Ioo \ g_o)
    @test ws.natural ≈ ws.information * w[p] + ws.score

    # an offset moves the quadratic, not its shape
    off = [0.3, -0.2, 1.0]
    shifted = offset_summary(ws, off)
    @test shifted.theta ≈ ws.theta + off
    @test shifted.information == ws.information
    @test shifted.score == ws.score
    @test shifted.natural ≈ ws.natural + ws.information * off
    θ = randn(rng, 3)
    quad(s, t) = dot(s.natural, t) - dot(t, s.information * t) / 2
    @test quad(shifted, θ + off) - quad(shifted, shifted.theta) ≈
        quad(ws, θ) - quad(ws, ws.theta)
    @test shifted.weights == ws.weights

    @test_throws ArgumentError weight_summary(prior, A1, rhs, Sxx_c; pooled=[:missing])
    @test_throws ArgumentError weight_summary(prior, A1, rhs, Sxx_c; pooled=[99])
    @test_throws DimensionMismatch weight_summary(prior, A1, rhs, Sxx_c[1:2, 1:2])
    @test_throws DimensionMismatch offset_summary(ws, [1.0])
    unfitted = wi_plain_prior(rng, r)
    @test_throws ArgumentError weight_summary(unfitted, A1, rhs, Sxx_c)
end

@testset "weight summaries: from a fitted kernel-emission LDS" begin
    rng = StableRNG(13)
    p, r, k = 8, 5, 2
    Φ = Matrix(qr(randn(rng, p, r)).Q)[:, 1:r]
    truth = LinearDynamicalSystem(
        GaussianStateModel(;
            A=[0.9 -0.2; 0.2 0.9],
            Q=Matrix(0.1I, k, k),
            b=zeros(k),
            x0=zeros(k),
            P0=Matrix(1.0I, k, k),
        ),
        GaussianObservationModel(;
            C=Φ * randn(rng, r, k), R=Matrix(0.5I, p, p), d=randn(rng, p)
        ),
    )
    # ragged trials and an intercept, so the centring and the per-trial E-step run
    y = rand(rng, truth, [30, 45, 22, 40, 35])[2]
    prior = KernelPrior([
        Kernel(Matrix(1.0I, r, r); name="identity"),
        Kernel(randn(rng, r, 2); name="low", factor=true),
    ])
    lds = LinearDynamicalSystem(
        GaussianStateModel(;
            A=Matrix(0.8I, k, k),
            Q=Matrix(0.1I, k, k),
            b=zeros(k),
            x0=zeros(k),
            P0=Matrix(1.0I, k, k),
        ),
        ConstrainedKernelGaussianObservationModel(;
            basis=Φ, prior, H=randn(rng, r, k), R=Matrix(1.0I, p, p)
        ),
    )
    fit!(lds, y; max_iter=5, progress=false)

    ws = weight_summary(lds, y)
    # The same from moments formed here, from the fit's own smoother (which
    # carries the loading's uncertainty), with the intercept partialled out.
    xs, Ps = smooth(lds, y)
    N = sum(size(x, 2) for x in xs)
    sx = sum(vec(sum(x; dims=2)) for x in xs)
    sy = sum(vec(sum(yy; dims=2)) for yy in y)
    Sxx = sum(x * x' + dropdims(sum(P; dims=3); dims=3) for (x, P) in zip(xs, Ps))
    Sxy = sum(x * yy' for (x, yy) in zip(xs, y))
    Sxx_c = Sxx - sx * sx' / N
    Sxy_c = Sxy - sx * sy' / N
    Ri = inv(lds.obs_model.R)
    by_hand = weight_summary(prior, Φ' * Ri * Φ, Φ' * Ri * Sxy_c', Sxx_c)
    @test ws.theta == prior.weights
    @test ws.score ≈ by_hand.score rtol = 1e-8
    @test ws.information ≈ by_hand.information rtol = 1e-8
    @test ws.natural ≈ by_hand.natural rtol = 1e-8

    plain = LinearDynamicalSystem(
        truth.state_model,
        ConstrainedGaussianObservationModel(;
            basis=Φ, H=randn(rng, r, k), R=Matrix(1.0I, p, p)
        ),
    )
    @test_throws ArgumentError weight_summary(plain, y)
end

@testset "given priors on a type's weights" begin
    rng = StableRNG(14)
    r, k = 5, 4
    prior = wi_fitted!(rng, wi_plain_prior(rng, r); k)
    rows = findall(l -> l.type === :scale, prior.labels)
    tree = only(t for t in prior.trees if :scale in t.types)
    state = WISSD._tree_state(tree)
    μ0, Λ0 = WISSD._weight_prior(prior)

    centre = [0.5, -0.3, 0.2]
    precision = [4.0 1.0 0.0; 1.0 3.0 0.5; 0.0 0.5 2.0]
    untouched = deepcopy(prior)
    set_given_prior!(prior, :scale, centre, precision)
    μ, Λ = WISSD._weight_prior(prior)
    @test μ[rows] == centre
    @test Λ[rows, rows] == precision
    others = setdiff(1:length(prior.labels), rows)
    @test Λ[others, others] == Λ0[others, others]
    @test iszero(Λ[rows, others])

    # the fit finds the MAP under the given Gaussian and holds the type's tree
    H = cholesky(wi_spd(rng, r)).L * randn(rng, r, k)
    S = H * H' ./ k
    fit_kernel_weights!(prior, S, k; rounds=3, g_tol=1e-10)
    @test WISSD._tree_state(tree) == state
    μ, Λ = WISSD._weight_prior(prior)
    grad = zeros(length(prior.weights))
    WISSD._kernel_objective!(grad, prior, prior.weights, S, Float64(k), μ, Λ)
    @test maximum(abs, grad) < 1e-6
    # the bound's prior term: the given Gaussian, without the held tree
    resid = prior.weights - μ
    expected = -dot(resid, Λ * resid) / 2 + logdet(Symmetric(Λ)) / 2
    for t in prior.trees
        t === tree && continue
        expected += WISSD._tree_logdensity(t)
    end
    @test WISSD._kernel_logprior(prior) ≈ expected

    # clearing restores the tree's prior
    clear_given_prior!(prior, :scale)
    μ, Λ = WISSD._weight_prior(prior)
    @test (μ, Λ) == WISSD._weight_prior!(similar(μ), similar(Λ), prior.trees)
    set_given_prior!(prior, :scale, centre, precision)
    clear_given_prior!(prior)
    @test isempty(prior.given)

    # a prior given and cleared again leaves every fit bit for bit as it was
    a, b = deepcopy(untouched), deepcopy(untouched)
    set_given_prior!(b, :scale, centre, precision)
    clear_given_prior!(b)
    fit_kernel_weights!(a, S, k; rounds=2)
    fit_kernel_weights!(b, S, k; rounds=2)
    @test a.weights == b.weights
    @test a.weights_cov == b.weights_cov

    @test_throws ArgumentError set_given_prior!(prior, :missing, centre, precision)
    @test_throws DimensionMismatch set_given_prior!(prior, :scale, centre[1:2], precision)
    @test_throws DimensionMismatch set_given_prior!(
        prior, :scale, centre, precision[1:2, 1:2]
    )
    @test_throws ArgumentError set_given_prior!(prior, :scale, centre, -precision)
    @test_throws ArgumentError set_given_prior!(
        prior, :scale, centre, precision + [0 1 0; 0 0 0; 0 0 0]
    )

    # a type in a correlated set cannot take a prior alone
    kernels = [
        Kernel(Matrix(1.0I, r, r); name="I", type=:nuisance),
        Kernel(randn(rng, r, 1); name="a1", type=:a, unit="u1", factor=true),
        Kernel(randn(rng, r, 1); name="a2", type=:a, unit="u2", factor=true),
        Kernel(randn(rng, r, 1); name="b1", type=:b, unit="u1", factor=true),
        Kernel(randn(rng, r, 1); name="b2", type=:b, unit="u2", factor=true),
    ]
    joint = KernelPrior(
        kernels; levels=(; a=:hierarchical, b=:hierarchical), correlated=[(:a, :b)]
    )
    @test_throws ArgumentError set_given_prior!(joint, :a, zeros(2), Matrix(1.0I, 2, 2))
end
