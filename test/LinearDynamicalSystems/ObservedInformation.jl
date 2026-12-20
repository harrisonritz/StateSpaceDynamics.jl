#=============================================================================
The observed information of the marginal likelihood by the tangent smoother
(`observed_information_mul`, `observed_information`)
(docs/dev/group-priors/PLAN.md, S2).

Included after `MarginalInformation.jl`, whose dense reference
(`mi_reference_nll`) and model helpers (`mi_model`, `mi_inputs`, `mi_params`)
it uses, and after `KernelEmissions.jl`, whose `ke_*` fixtures it uses.
=============================================================================#

# The reference's parameters moved by the coordinates `c` of
# `observed_information`'s `names`: entrywise, `Q` and `P0` symmetrically.
function oi_coordinate_params(params, names, c)
    out = Dict{Symbol,Any}(pairs(params))
    for b in unique(first.(names))
        out[b] = copy(params[b]) .+ zero(eltype(c))
    end
    for (i, name) in enumerate(names)
        b = name[1]
        if length(name) == 2
            out[b][name[2]] += c[i]
        else
            r, s = name[2], name[3]
            out[b][r, s] += c[i]
            (b in (:Q, :P0, :R) && r != s) && (out[b][s, r] += c[i])
        end
    end
    return NamedTuple{keys(params)}(Tuple(out[b] for b in keys(params)))
end

# A covariance with eigenvalues from `1/condition` to 1 on random axes.
function oi_conditioned(rng, k, condition)
    U = Matrix(qr(randn(rng, k, k)).Q)
    X = U * Diagonal(exp10.(range(-log10(condition), 0; length=k))) * U'
    return (X + X') / 2
end

# A model away from its generating values (so the score is not small) and its
# trials; `condQ`, `condP0`: `Q` or `P0` with that condition number.
function oi_case(
    rng; q0=0, tsteps=[12, 12, 9, 12], mx=2, my=1, condQ=nothing, condP0=nothing
)
    lds = mi_model(rng; k=3, p=4, mx, my, q0)
    sm = lds.state_model
    condQ === nothing || (sm.Q .= oi_conditioned(rng, 3, condQ))
    condP0 === nothing || (sm.P0 .= oi_conditioned(rng, 3, condP0))
    us, vs, u0 = mi_inputs(rng, lds, tsteps)
    ys = rand(rng, lds, tsteps; ux=us, uy=vs, ux0=u0)[2]
    sm.A .+= 0.1 .* randn(rng, 3, 3)
    sm.Q .*= 1.2
    return lds, ys, us, vs, u0
end

# The dense observed information against the Hessian of the reference. One
# chunk size for every case, so ForwardDiff compiles the nested duals once.
function oi_against_reference(rng; noise=false, structure=nothing, kwargs...)
    lds, ys, us, vs, u0 = oi_case(rng; kwargs...)
    if structure !== nothing
        om = lds.obs_model
        diagonal = structure === :diagonal
        blocks = diagonal ? nothing : structure
        R = diagonal ? Matrix(Diagonal(diag(om.R))) : copy(om.R)
        diagonal || SSD._project_R_blocks!(R, blocks)
        lds = LinearDynamicalSystem(
            lds.state_model,
            GaussianObservationModel(;
                C=om.C, R, d=om.d, D=om.D, R_diagonal=diagonal, R_blocks=blocks
            ),
        )
    end
    cache = information_cache(lds, ys; ux=us, uy=vs, ux0=u0, noise)
    H = observed_information(cache)
    params = mi_params(lds)
    u0m = u0 === nothing ? zeros(0, length(ys)) : u0
    f(c) = mi_reference_nll(oi_coordinate_params(params, H.names, c), ys, us, vs, u0m)
    x = zeros(length(H.names))
    return H,
    ForwardDiff.hessian(f, x, ForwardDiff.HessianConfig(f, x, ForwardDiff.Chunk{9}()))
end

function oi_random_direction(rng, θ)
    v = map(z -> randn(rng, size(z)...), θ)
    return merge(v, (Q=SSD._sym_part(v.Q), P0=SSD._sym_part(v.P0)))
end

oi_pair(v, w) = dot(SSD._flatten_direction(v), SSD._flatten_direction(w))

@testset "observed information against the Hessian of a dense reference" begin
    rng = StableRNG(51)
    # every block, mixed ones included: dynamics and emission inputs, an initial
    # mean; then initial inputs; ragged lengths with short trials; one trial
    # without inputs
    for case in ((;), (; q0=2), (; tsteps=[2, 5, 5, 3]), (; tsteps=[10], mx=0, my=0))
        H, reference = oi_against_reference(rng; case...)
        @test H.matrix ≈ reference rtol = 1e-7
        @test issymmetric(H.matrix)
        # the products as computed, before the symmetrization
        @test H.asymmetry < 1e-10
    end
    # the coordinates' names
    H, _ = oi_against_reference(rng; q0=2)
    @test first(H.names) == (:A, 1, 1)
    @test (:Q, 2, 1) in H.names && !((:Q, 1, 2) in H.names)
    @test (:B0, 3, 2) in H.names && !any(n -> n[1] === :x0, H.names)
end

@testset "observed information with the noise covariance a parameter" begin
    rng = StableRNG(57)
    for case in (
        (;),
        (; q0=2, tsteps=[2, 5, 5, 3]),
        (; structure=:diagonal),
        (; structure=[[1, 3], [2, 4]]),
        (; tsteps=[10], mx=0, my=0),
    )
        H, reference = oi_against_reference(rng; noise=true, case...)
        @test H.matrix ≈ reference rtol = 1e-7
        @test H.asymmetry < 1e-10
        @test haskey(H.conditioning, :R)
        r_names = filter(n -> n[1] === :R, H.names)
        expected = if get(case, :structure, nothing) === :diagonal
            4
        elseif get(case, :structure, nothing) === nothing
            10
        else
            6
        end
        @test length(r_names) == expected
        @test last(H.names)[1] === :R
    end
    # The score's R block is the reference's gradient; without `noise` the
    # cache has no R block, and its other blocks are the same.
    lds, ys, us, vs, u0 = oi_case(rng)
    with = information_cache(lds, ys; ux=us, uy=vs, ux0=u0, noise=true)
    without = information_cache(lds, ys; ux=us, uy=vs, ux0=u0)
    score = marginal_score(with)
    @test keys(score)[end] === :R && !haskey(marginal_score(without), :R)
    @test marginal_score(without; blocks=(:R,)).R == score.R
    @test score.A == marginal_score(without).A
    params = mi_params(lds)
    g = ForwardDiff.gradient(
        R -> mi_reference_nll(merge(params, (; R=(R + R') / 2)), ys, us, vs, zeros(0, 4)),
        params.R,
    )
    @test score.R ≈ -(g + g') / 2 rtol = 1e-8
    @test_throws ArgumentError observed_information(without; blocks=(:A, :R))
    # A direction's product has R's block, and matches differences of the score.
    v = oi_random_direction(rng, SSD._parameter_values(with))
    v = merge(v, (; R=SSD._sym_part(v.R)))
    out = observed_information_mul(with, v)
    fd = SSD._fd_information_mul(with, v; h=1e-5)
    for b in keys(out)
        @test out[b] ≈ fd[b] rtol = 1e-5 atol = 1e-6
    end
    w = oi_random_direction(rng, SSD._parameter_values(with))
    w = merge(w, (; R=SSD._sym_part(w.R)))
    @test oi_pair(w, out) ≈ oi_pair(v, observed_information_mul(with, w)) rtol = 1e-9
end

@testset "observed information when Q or P0 is ill-conditioned" begin
    # Just above the warning's limit (1e4) the Q (P0) blocks still hold about
    # five digits against the reference, and a warning says they lose accuracy.
    for (block, case) in ((:Q, (; condQ=2e4)), (:P0, (; condP0=2e4)))
        rng = StableRNG(54)
        H, reference = @test_logs (:warn, Regex("$block has condition number")) match_mode =
            :any oi_against_reference(rng; tsteps=[10, 7], mx=1, case...)
        @test H.conditioning[block] ≈ 2e4 rtol = 1e-6
        @test H.matrix ≈ reference rtol = 1e-4
        rows = findall(n -> n[1] === block, H.names)
        @test H.matrix[rows, rows] ≈ reference[rows, rows] rtol = 1e-4
    end
    # a well-conditioned model gives no warning
    rng = StableRNG(55)
    lds, ys, us, vs, _ = oi_case(rng)
    cache = information_cache(lds, ys; ux=us, uy=vs)
    H = @test_logs observed_information(cache)
    @test all(<(1e2), values(H.conditioning))
end

@testset "observed information along a direction" begin
    rng = StableRNG(52)
    lds, ys, us, vs, _ = oi_case(rng; tsteps=[15, 15, 11])
    cache = information_cache(lds, ys; ux=us, uy=vs)
    θ = SSD._parameter_values(cache)
    v, w = oi_random_direction(rng, θ), oi_random_direction(rng, θ)
    Hv = observed_information_mul(cache, v)
    Hw = observed_information_mul(cache, w)
    @test keys(Hv) == keys(θ)
    @test issymmetric(Hv.Q) && issymmetric(Hv.P0)

    # central differences of the score
    fd = SSD._fd_information_mul(cache, v)
    for b in keys(Hv)
        @test Hv[b] ≈ fd[b] rtol = 1e-6
    end
    # symmetry of the operator
    @test oi_pair(w, Hv) ≈ oi_pair(v, Hw) rtol = 1e-10
    # the dense matrix in its coordinates
    H = observed_information(cache)
    coefficient(name) =
        length(name) == 2 ? v[name[1]][name[2]] : v[name[1]][name[2], name[3]]
    c = [coefficient(name) for name in H.names]
    @test dot(c, H.matrix * c) ≈ oi_pair(v, Hv) rtol = 1e-10
    # a subset of the blocks is the matching submatrix
    sub = observed_information(cache; blocks=(:A, :Q))
    rows = [findfirst(==(name), H.names) for name in sub.names]
    @test sub.matrix ≈ H.matrix[rows, rows] rtol = 1e-12
    @test_throws ArgumentError observed_information(cache; blocks=(:B0,))

    # in place, and many directions at once
    out = map(similar, v)
    @test observed_information_mul!(out, cache, v) === out
    for b in keys(Hv)
        @test out[b] == Hv[b]
    end
    many = observed_information_mul(cache, [v, w])
    for b in keys(Hv)
        @test many[1][b] ≈ Hv[b] rtol = 1e-12
        @test many[2][b] ≈ Hw[b] rtol = 1e-12
    end
    # a direction with the wrong blocks is refused
    @test_throws ArgumentError observed_information_mul(cache, (; A=v.A))
end

@testset "observed information of a kernel-prior emission is its plug-in model's" begin
    rng = StableRNG(53)
    p, k, r = 6, 2, 4
    Φ = ke_basis(rng, p, r)
    structured = ke_model(rng, Φ, k; prior=ke_prior(rng, r))
    om = structured.obs_model
    root = randn(rng, k, k)
    om.excess .= root * root'
    y = ke_data(rng, Φ, k; ntrials=3, tsteps=20)
    at_c = LinearDynamicalSystem(
        ke_state(k), GaussianObservationModel(; C=copy(om.C), R=copy(om.R), d=copy(om.d))
    )
    a = observed_information(information_cache(structured, y))
    b = observed_information(information_cache(at_c, y))
    @test a.names == b.names
    @test a.matrix ≈ b.matrix rtol = 1e-10
end
