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
            (b in (:Q, :P0) && r != s) && (out[b][s, r] += c[i])
        end
    end
    return NamedTuple{keys(params)}(Tuple(out[b] for b in keys(params)))
end

# A model away from its generating values (so the score is not small) and its
# trials.
function oi_case(rng; q0=0, tsteps=[12, 12, 9, 12], mx=2, my=1)
    lds = mi_model(rng; k=3, p=4, mx, my, q0)
    us, vs, u0 = mi_inputs(rng, lds, tsteps)
    ys = rand(rng, lds, tsteps; ux=us, uy=vs, ux0=u0)[2]
    lds.state_model.A .+= 0.1 .* randn(rng, 3, 3)
    lds.state_model.Q .*= 1.2
    return lds, ys, us, vs, u0
end

# The dense observed information against the Hessian of the reference.
function oi_against_reference(rng; kwargs...)
    lds, ys, us, vs, u0 = oi_case(rng; kwargs...)
    cache = information_cache(lds, ys; ux=us, uy=vs, ux0=u0)
    H = observed_information(cache)
    params = mi_params(lds)
    u0m = u0 === nothing ? zeros(0, length(ys)) : u0
    f(c) = mi_reference_nll(oi_coordinate_params(params, H.names, c), ys, us, vs, u0m)
    return H, ForwardDiff.hessian(f, zeros(length(H.names)))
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
    end
    # the coordinates' names
    H, _ = oi_against_reference(rng; q0=2)
    @test first(H.names) == (:A, 1, 1)
    @test (:Q, 2, 1) in H.names && !((:Q, 1, 2) in H.names)
    @test (:B0, 3, 2) in H.names && !any(n -> n[1] === :x0, H.names)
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
