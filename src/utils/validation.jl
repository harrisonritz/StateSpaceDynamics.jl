"""
    DimensionMismatchError <: Exception

Custom exception for dimension mismatches in model parameters.

# Fields
- `parameter::String`: Name of the parameter with incorrect dimensions
- `expected::Union{Int,Tuple{Vararg{Int}}}`: Expected dimension(s)
- `got::Union{Int,Tuple{Vararg{Int}}}`: Actual dimension(s)
"""
struct DimensionMismatchError <: Exception
    parameter::String
    expected::Union{Int,Tuple{Vararg{Int}}}
    got::Union{Int,Tuple{Vararg{Int}}}
end

function Base.showerror(io::IO, e::DimensionMismatchError)
    print(io, "DimensionMismatchError: ")
    return print(io, "$(e.parameter) has dimensions $(e.got), expected $(e.expected)")
end

"""
    NotPositiveDefiniteError <: Exception

Custom exception for matrices that should be positive definite but aren't.

# Fields
- `matrix_name::String`: Name of the matrix
- `min_eigenvalue::Float64`: Minimum eigenvalue found
"""
struct NotPositiveDefiniteError <: Exception
    matrix_name::String
    min_eigenvalue::Float64
end

function Base.showerror(io::IO, e::NotPositiveDefiniteError)
    print(io, "NotPositiveDefiniteError: ")
    print(io, "$(e.matrix_name) is not positive definite ")
    print(io, "(minimum eigenvalue: $(e.min_eigenvalue)). ")
    return print(io, "Consider adding regularization or checking for numerical issues.")
end

"""
    NotSymmetricError <: Exception

Custom exception for matrices that should be symmetric but aren't.

# Fields
- `matrix_name::String`: Name of the matrix
- `max_asymmetry::Float64`: Maximum asymmetry measure
"""
struct NotSymmetricError <: Exception
    matrix_name::String
    max_asymmetry::Float64
end

function Base.showerror(io::IO, e::NotSymmetricError)
    print(io, "NotSymmetricError: ")
    print(io, "$(e.matrix_name) is not symmetric ")
    return print(io, "(max asymmetry: $(e.max_asymmetry))")
end

"""
    InvalidProbabilityVectorError <: Exception

Custom exception for invalid probability vectors.

# Fields
- `vector_name::String`: Name of the probability vector
- `sum_value::Float64`: Sum of the vector
- `has_negative::Bool`: Whether the vector contains negative values
- `has_greater_than_one::Bool`: Whether the vector contains values > 1.0
"""
struct InvalidProbabilityVectorError <: Exception
    vector_name::String
    sum_value::Float64
    has_negative::Bool
    has_greater_than_one::Bool
end

function Base.showerror(io::IO, e::InvalidProbabilityVectorError)
    print(io, "InvalidProbabilityVectorError: ")
    print(io, "$(e.vector_name) is not a valid probability vector. ")
    if !isapprox(e.sum_value, 1.0; atol=1e-10)
        print(io, "Sum is $(e.sum_value), not 1.0. ")
    end
    if e.has_negative
        print(io, "Contains negative values. ")
    end
    if e.has_greater_than_one
        print(io, "Contains values > 1.0.")
    end
end

"""
    NumericalStabilityError <: Exception

Custom exception for numerical stability issues.

# Fields
- `parameter::String`: Name of the parameter
- `issue::String`: Description of the numerical issue
"""
struct NumericalStabilityError <: Exception
    parameter::String
    issue::String
end

function Base.showerror(io::IO, e::NumericalStabilityError)
    print(io, "NumericalStabilityError: ")
    return print(io, "$(e.parameter) - $(e.issue)")
end

"""
    _validate_state_model(state_model::LQRStateModel{T}, latent_dim::Int) where T

Validate a [`LQRStateModel`](@ref): the LQR structure (`A` square and
invertible, `S` and every `Qc` symmetric, a schedule that indexes real cost
matrices), the shapes of the mixed-coordinate noise and bias against the doubled
latent dimension `2n`, and positive definiteness of `Σ`, `Σf` and `P0`. A
`:hold` model instead needs exactly one cost, no schedule, no terminal factor
and a stabilizing DARE solution; its `A` need not be invertible.

# Throws
- `DimensionMismatchError`, `NotSymmetricError`, `NotPositiveDefiniteError`,
  `NumericalStabilityError` (a singular plant), or `ArgumentError` (a bad
  schedule, or a `depends_on` this model cannot honor)
"""
function _validate_state_model(state_model::LQRStateModel{T}, latent_dim::Int) where {T}
    sm = state_model
    n = _plant_dim(sm)
    if latent_dim != 2n
        throw(DimensionMismatchError("LQR latent_dim (2n)", 2n, latent_dim))
    end

    #=
    A `:free` model has no plant, cost or costate to check, and no terminal
    factor — only the shapes that both modes share. Its transition is checked
    here instead of by `_check_lqr_structure`, which is about the
    symplectic form.
    =#
    if _is_free(sm)
        if size(sm.Mfree) != (2n, 2n)
            throw(DimensionMismatchError("free transition", (2n, 2n), size(sm.Mfree)))
        end
        if !isempty(sm.A) || !isempty(sm.S) || !isempty(sm.Qc)
            throw(
                ArgumentError(
                    "a `:free` state model carries no plant or cost, but `A`, `S` or " *
                    "`Qc` is non-empty. Build it with `free_state_model`.",
                ),
            )
        end
        sm.terminal && throw(
            ArgumentError(
                "a `:free` state model has no costate to pin, so it cannot carry a " *
                "terminal condition. Use `:lqr` mode for that.",
            ),
        )
    elseif _is_causal(sm)
        _check_causal_structure(sm)
        _normalize_qc_prior(T, sm.Qc_prior, length(sm.Qc), n)
    elseif _is_hold(sm)
        _check_hold_structure(sm.A, sm.S, sm.Qc, sm.schedule, sm.terminal)
        _normalize_qc_prior(T, sm.Qc_prior, 1, n)
        isempty(sm.Mfree) || throw(
            ArgumentError(
                "a `:hold` state model has no free transition, but `Mfree` is " *
                "non-empty. Build it with `hold_state_model`.",
            ),
        )
        _hold_steady_state!(
            _HoldUnit(T, n, size(sm.Bu, 2)), sm.A, sm.S, sm.Qc[1], sm.h, sm.Bu, sm.Gref
        ) || throw(
            NumericalStabilityError(
                "hold",
                "the DARE has no stabilizing solution, so the infinite-horizon " *
                "regulator is undefined (`(A, S)` must be stabilizable)",
            ),
        )
    else
        _check_lqr_structure(
            sm.A,
            sm.S,
            sm.Qc,
            sm.schedule,
            sm.terminal,
            sm.terminal_regime;
            bridge_regimes=_bridge_regimes(sm),
        )
        _validate_switches(sm)
        _normalize_qc_prior(T, sm.Qc_prior, length(sm.Qc), n)
    end
    if _is_free(sm)
        sm.A_prior === nothing || throw(
            ArgumentError("A_prior has no meaning in :free mode — there is no plant `A`"),
        )
    else
        _check_a_prior(T, sm.A_prior, n)
    end

    for (name, Σ, dim) in ((:Σ, sm.Σ, 2n), (:Σf, sm.Σf, n), (:P0, sm.P0, 2n))
        if size(Σ) != (dim, dim)
            throw(DimensionMismatchError("LQR $name", (dim, dim), size(Σ)))
        end
        if !issymmetric(Σ)
            throw(NotSymmetricError("LQR $name", maximum(abs.(Σ .- Σ'))))
        end
        if !isposdef(Σ)
            throw(NotPositiveDefiniteError("LQR $name", minimum(eigvals(Σ))))
        end
    end

    if length(sm.h) != 2n
        throw(DimensionMismatchError("LQR h", 2n, length(sm.h)))
    end
    if length(sm.x0) != 2n
        throw(DimensionMismatchError("LQR x0", 2n, length(sm.x0)))
    end
    size(sm.B0, 1) == 2n || throw(DimensionMismatchError("LQR B0 rows", 2n, size(sm.B0, 1)))
    if length(sm.hf) != n
        throw(DimensionMismatchError("LQR hf", n, length(sm.hf)))
    end
    if size(sm.Bu, 1) != 2n
        throw(DimensionMismatchError("LQR Bu rows", 2n, size(sm.Bu, 1)))
    end
    return nothing
end

"""
    _validate_state_model(state_model::GaussianStateModel{T}, latent_dim::Int) where T

Validate GaussianStateModel parameters. Throws exceptions on validation failure.

# Throws
- `DimensionMismatchError`: If dimensions don't match expected values
- `NotSymmetricError`: If covariance matrices aren't symmetric
- `NotPositiveDefiniteError`: If covariance matrices aren't positive definite
"""
function _validate_state_model(
    state_model::GaussianStateModel{T}, latent_dim::Int
) where {T}
    # Check A matrix
    if size(state_model.A) != (latent_dim, latent_dim)
        throw(
            DimensionMismatchError(
                "A matrix", (latent_dim, latent_dim), size(state_model.A)
            ),
        )
    end

    # Check optional B matrix (dynamics input)
    if size(state_model.B, 1) != latent_dim
        throw(DimensionMismatchError("B matrix rows", latent_dim, size(state_model.B, 1)))
    end

    # Check Q matrix (process noise covariance)
    if size(state_model.Q) != (latent_dim, latent_dim)
        throw(
            DimensionMismatchError(
                "Q matrix", (latent_dim, latent_dim), size(state_model.Q)
            ),
        )
    end

    if !issymmetric(state_model.Q)
        max_asym = maximum(abs.(state_model.Q - state_model.Q'))
        throw(NotSymmetricError("Q matrix", max_asym))
    end

    if !isposdef(state_model.Q)
        min_eval = minimum(eigvals(state_model.Q))
        throw(NotPositiveDefiniteError("Q matrix", min_eval))
    end

    # Check bias vector b
    if length(state_model.b) != latent_dim
        throw(DimensionMismatchError("bias vector b", latent_dim, length(state_model.b)))
    end

    # Check initial state x0
    if length(state_model.x0) != latent_dim
        throw(
            DimensionMismatchError("initial state x0", latent_dim, length(state_model.x0))
        )
    end
    size(state_model.B0, 1) == latent_dim || throw(
        DimensionMismatchError(
            "initial input B0 rows", latent_dim, size(state_model.B0, 1)
        ),
    )

    # Check P0 matrix (initial covariance)
    if size(state_model.P0) != (latent_dim, latent_dim)
        throw(
            DimensionMismatchError(
                "P0 matrix", (latent_dim, latent_dim), size(state_model.P0)
            ),
        )
    end

    if !issymmetric(state_model.P0)
        max_asym = maximum(abs.(state_model.P0 - state_model.P0'))
        throw(NotSymmetricError("P0 matrix", max_asym))
    end

    if !isposdef(state_model.P0)
        min_eval = minimum(eigvals(state_model.P0))
        throw(NotPositiveDefiniteError("P0 matrix", min_eval))
    end

    return nothing
end

"""
    _validate_obs_model(obs_model::GaussianObservationModel{T}, obs_dim::Int, latent_dim::Int) where T

Validate GaussianObservationModel parameters. Throws exceptions on validation failure.

# Throws
- `DimensionMismatchError`: If dimensions don't match expected values
- `NotSymmetricError`: If R matrix isn't symmetric
- `NotPositiveDefiniteError`: If R matrix isn't positive definite
"""
function _validate_obs_model(
    obs_model::GaussianObservationModel{T}, obs_dim::Int, latent_dim::Int
) where {T}
    # Check C matrix
    if size(obs_model.C) != (obs_dim, latent_dim)
        throw(DimensionMismatchError("C matrix", (obs_dim, latent_dim), size(obs_model.C)))
    end

    # Check R matrix (observation noise covariance)
    if size(obs_model.R) != (obs_dim, obs_dim)
        throw(DimensionMismatchError("R matrix", (obs_dim, obs_dim), size(obs_model.R)))
    end

    # TODO: check D matrix

    if !issymmetric(obs_model.R)
        max_asym = maximum(abs.(obs_model.R - obs_model.R'))
        throw(NotSymmetricError("R matrix", max_asym))
    end

    if !isposdef(obs_model.R)
        min_eval = minimum(eigvals(obs_model.R))
        throw(NotPositiveDefiniteError("R matrix", min_eval))
    end

    # Check bias vector d
    if length(obs_model.d) != obs_dim
        throw(DimensionMismatchError("observation bias d", obs_dim, length(obs_model.d)))
    end
    obs_model.d_fixed_zero &&
        !all(iszero, obs_model.d) &&
        throw(ArgumentError("d_fixed_zero requires an exactly zero observation intercept"))
    _validate_R_blocks(obs_model, obs_dim)
    return nothing
end

"""
    _validate_obs_model(obs_model::PoissonObservationModel{T}, obs_dim::Int, latent_dim::Int) where T

Validate PoissonObservationModel parameters. Throws exceptions on validation failure.

# Throws
- `DimensionMismatchError`: If dimensions don't match expected values
- `NumericalStabilityError`: If emission parameters are nonfinite
"""
function _validate_obs_model(
    obs_model::PoissonObservationModel{T}, obs_dim::Int, latent_dim::Int
) where {T}
    # Check C matrix
    if size(obs_model.C) != (obs_dim, latent_dim)
        throw(DimensionMismatchError("C matrix", (obs_dim, latent_dim), size(obs_model.C)))
    end

    # Check d vector
    if length(obs_model.d) != obs_dim
        throw(DimensionMismatchError("d vector", obs_dim, length(obs_model.d)))
    end
    obs_model.d_fixed_zero &&
        !all(iszero, obs_model.d) &&
        throw(ArgumentError("d_fixed_zero requires an exactly zero observation intercept"))

    # Check D matrix (observation-input map): (obs_dim × uy_dim). uy_dim is free,
    # but the row count must match obs_dim.
    if hasproperty(obs_model, :D) && size(obs_model.D, 1) != obs_dim
        throw(DimensionMismatchError("D matrix rows", obs_dim, size(obs_model.D, 1)))
    end

    # d alone cannot bound exp(C*x + d + D*v): a large finite intercept can
    # cancel the latent contribution. Validate parameter finiteness here;
    # predictor/rate stability depends on states and inputs unavailable here.
    for (name, values) in
        (("C matrix", obs_model.C), ("d vector", obs_model.d), ("D matrix", obs_model.D))
        all(isfinite, values) ||
            throw(NumericalStabilityError(name, "contains nonfinite values"))
    end

    return nothing
end

"""
    _validate_obs_model(obs_model::CompositeObservationModel, obs_dim, latent_dim)

Validate every member of a composite emission against its own channel count.
`obs_dim` is the composite's total and is checked against the members' sum; each
member is then handed its own width, so a per-member shape error names the
member it came from.

# Throws
- `DimensionMismatchError`: if the members' widths do not sum to `obs_dim`, or a
  member's own parameters are inconsistent
- whatever the member's validator throws, with the member named
"""
function _validate_obs_model(
    obs_model::CompositeObservationModel{T}, obs_dim::Int, latent_dim::Int
) where {T}
    models = _models(obs_model)
    total = 0
    for (key, m) in pairs(models)
        p = _obs_dim(m)
        try
            _validate_obs_model(m, p, latent_dim)
        catch err
            err isa Exception || rethrow()
            throw(
                ArgumentError(
                    "observation model `:$key` is invalid: " * sprint(showerror, err)
                ),
            )
        end
        total += p
    end

    if total != obs_dim
        throw(
            DimensionMismatchError("composite obs_dim (sum over members)", total, obs_dim)
        )
    end

    return nothing
end

"""
    validate_LDS(lds::LinearDynamicalSystem{T,S,O}) where {T,S,O}

Validate that all parameters in a LinearDynamicalSystem are dimensionally consistent
and mathematically valid. Throws descriptive exceptions on validation failure.

# Checks performed
- Matrix dimensions are consistent
- Covariance matrices are positive definite and symmetric
- fit_bool has correct length for the observation model type
- Stored dimensions match dimensions inferred from matrices

# Throws
- `DimensionMismatchError`: If dimensions don't match
- `NotPositiveDefiniteError`: If covariance matrices aren't positive definite
- `NotSymmetricError`: If covariance matrices aren't symmetric
- `NumericalStabilityError`: If numerical issues are detected

# Examples
```julia
# This will throw DimensionMismatchError if invalid
validate_LDS(my_lds)

# Can be caught for custom handling
try
    validate_LDS(my_lds)
    println("LDS is valid!")
catch e
    if e isa DimensionMismatchError
        println("Dimension error: ", e)
    end
end
```
"""
function validate_LDS(lds::LinearDynamicalSystem{T,S,O}) where {T,S,O}
    # Check state model dimensions and properties
    _validate_state_model(lds.state_model, lds.latent_dim)

    # Check observation model dimensions and properties
    _validate_obs_model(lds.obs_model, lds.obs_dim, lds.latent_dim)
    if lds.obs_model isa StructuredGaussianObservationModel &&
        !(lds.state_model isa GaussianStateModel)
        throw(
            ArgumentError(
                "a constrained or kernel-prior emission needs a GaussianStateModel; got a " *
                "$(nameof(typeof(lds.state_model)))",
            ),
        )
    end

    #=
    Resolve any ancillary parameter dependencies so a malformed `depends_on`
    (unknown parameter name, conflicting aliases of one jointly-fitted group,
    label vectors of unequal length) is reported at construction rather than at
    the first `fit!`. The resolved value is discarded — the fitting entry points
    re-resolve it against the actual trial count.
    =#
    _resolve_dependence(lds.state_model)
    _resolve_dependence(lds.obs_model)
    _validate_covariance_priors(lds)

    #=
    Check fit_bool length: four state groups, then one block per observation
    model (`[C d D]`, plus `R` when that model is Gaussian). Length 6 for a
    Gaussian LDS, 5 for a Poisson one, `4 + Σₘ blocks` for a composite.
    =#
    expected_fit_length = 4 + _obs_nblocks(lds.obs_model)
    if length(lds.fit_bool) != expected_fit_length
        throw(DimensionMismatchError("fit_bool", expected_fit_length, length(lds.fit_bool)))
    end

    # Check consistency between inferred and stored dimensions
    inferred_latent = _state_latent_dim(lds.state_model)
    inferred_obs = _obs_dim(lds.obs_model)

    if lds.latent_dim != inferred_latent
        throw(
            DimensionMismatchError(
                "latent_dim (stored vs inferred from A)", inferred_latent, lds.latent_dim
            ),
        )
    end

    if lds.obs_dim != inferred_obs
        throw(
            DimensionMismatchError(
                "obs_dim (stored vs inferred from the emission)", inferred_obs, lds.obs_dim
            ),
        )
    end

    return nothing
end

"""
    validate_SLDS(slds::SLDS)

Validate SLDS structure. Throws descriptive exceptions on validation failure.

# Checks performed
- Dimensions of A match the length of πₖ and the number of LDSs
- Rows of A and πₖ are valid probability vectors
- `A_prior` / `πₖ_prior`, when set, are `K × K` / length `K` with every
  concentration finite and `≥ 1`
- Each LDS has the same state dimension and observation dimension
- Each individual LDS is valid

# Throws
- `DimensionMismatchError`: If dimensions are inconsistent
- `InvalidProbabilityVectorError`: If probability vectors are invalid
- `ArgumentError`: If a chain prior has a concentration below one (or non-finite)
- Other exceptions from `validate_LDS` for individual LDS validation

# Examples
```julia
# This will throw if invalid
validate_SLDS(my_slds)

# Can be caught for custom handling
try
    validate_SLDS(my_slds)
catch e
    if e isa InvalidProbabilityVectorError
        println("Probability vector error: ", e)
    end
end
```
"""
function validate_SLDS(slds::SLDS)
    _validate_slds_structure(slds)
    # This will throw if invalid
    foreach(validate_LDS, slds.LDSs)
    return nothing
end

"""
    _validate_slds_structure(slds)

The switching-level half of [`validate_SLDS`](@ref): a proper chain, regimes that
agree on their dimensions, and the state-model rules. This is what every entry
point runs. Each regime's own consistency is `validate_LDS`'s, which the
positional `LinearDynamicalSystem` constructor already runs, so it is not
repeated per call.
"""
function _validate_slds_structure(slds::SLDS)
    #= A constrained or kernel-prior emission is one object shared by every
    regime, beside which the regimes' dynamics may carry kernel priors (see
    `shared_emission_slds`). Without one, kernel priors have no coordinates to
    live in, and `C_fixed` has no switching M-step. =#
    if slds.LDSs[1].obs_model isa StructuredGaussianObservationModel
        _validate_shared_emission_slds(slds)
    else
        any(_uses_kernel_noise_or_fixed_loading, slds.LDSs) && throw(
            ArgumentError(
                "kernel priors on Q, R, A or B are available in a switching LDS only " *
                "beside a constrained or kernel-prior emission shared by every regime " *
                "(shared_emission_slds); C_fixed is not available in a switching LDS",
            ),
        )
    end
    k = size(slds.A, 1)
    D = length(slds.πₖ)
    lds_count = length(slds.LDSs)

    # Checks for HMM components
    if k != D
        throw(DimensionMismatchError("size(A, 1) vs length(πₖ)", D, k))
    end

    if k != lds_count
        throw(DimensionMismatchError("size(A, 1) vs number of LDSs", lds_count, k))
    end

    # Validate transition matrix rows and the initial distribution. Delegating to
    # validate_probvec keeps a single source of truth for the type-scaled
    # tolerance (see A12) instead of re-hardcoding 1.0/atol=1e-10 here.
    for i in 1:k
        validate_probvec(@view(slds.A[i, :]); name="A[$i, :]")
    end
    validate_probvec(slds.πₖ; name="πₖ")

    # Checks for LDS models
    latent_dim = slds.LDSs[1].latent_dim
    obs_dim = slds.LDSs[1].obs_dim
    ux_dim = slds.LDSs[1].ux_dim
    ux0_dim = _state_ux0_dim(slds.LDSs[1].state_model)
    uy_dim = slds.LDSs[1].uy_dim

    for (i, lds) in enumerate(slds.LDSs)
        if lds.latent_dim != latent_dim
            throw(DimensionMismatchError("LDS[$i].latent_dim", latent_dim, lds.latent_dim))
        end

        if lds.obs_dim != obs_dim
            throw(DimensionMismatchError("LDS[$i].obs_dim", obs_dim, lds.obs_dim))
        end

        # One SLDS data object is shared across regimes.
        if lds.ux_dim != ux_dim
            throw(DimensionMismatchError("LDS[$i].ux_dim", ux_dim, lds.ux_dim))
        end

        if _state_ux0_dim(lds.state_model) != ux0_dim
            throw(
                DimensionMismatchError(
                    "LDS[$i].ux0_dim", ux0_dim, _state_ux0_dim(lds.state_model)
                ),
            )
        end

        if lds.uy_dim != uy_dim
            throw(DimensionMismatchError("LDS[$i].uy_dim", uy_dim, lds.uy_dim))
        end

        #=
        A composite emission needs no key check here: `SLDS.LDSs` is a
        `Vector{LinearDynamicalSystem{T,S,O}}` with one concrete `O`, and the
        member names and order are part of the composite's type — so regimes
        that disagree cannot be put in the same `SLDS` at all.
        =#
    end

    _validate_slds_state_models(slds.LDSs[1].state_model, slds)
    _validate_slds_chain_prior(slds)
    _validate_boundaries(slds)
    _refuse_slds_switches(slds)
    return nothing
end

"""
    _validate_slds_chain_prior(slds)

The Dirichlet concentrations on the discrete chain, when set: `A_prior` is
`K × K` and `πₖ_prior` has length `K`, and every entry is finite and `≥ 1`.

The bound is what makes the M-step a closed form. With every `α ≥ 1` the
pseudo-counts `α − 1` are non-negative, so `(N + α − 1) / rowsum` is the mode
of the Dirichlet posterior and lies in the simplex. Below one the density is
unbounded at the boundary, the mode is a vertex rather than that ratio, and the
"update" would go negative wherever the expected counts are smaller than
`1 − α`.
"""
function _validate_slds_chain_prior(slds::SLDS)
    K = size(slds.A, 1)
    if slds.A_prior !== nothing
        size(slds.A_prior) == (K, K) ||
            throw(DimensionMismatchError("A_prior", (K, K), size(slds.A_prior)))
        _check_dirichlet_concentration(slds.A_prior, "A_prior")
    end
    if slds.πₖ_prior !== nothing
        length(slds.πₖ_prior) == K ||
            throw(DimensionMismatchError("length(πₖ_prior)", K, length(slds.πₖ_prior)))
        _check_dirichlet_concentration(slds.πₖ_prior, "πₖ_prior")
    end
    return nothing
end

function _check_dirichlet_concentration(α::AbstractArray, name::String)
    bad = findfirst(a -> !(isfinite(a) && a >= one(a)), α)
    bad === nothing && return nothing
    return throw(
        ArgumentError(
            "$name: every Dirichlet concentration must be finite and ≥ 1, got " *
            "$(α[bad]) at index $(Tuple(bad)). The MAP update adds `α − 1` " *
            "pseudo-counts to the expected counts, which is the posterior mode only " *
            "when those are non-negative (the mode is then interior, or on the " *
            "boundary only where α = 1 and no transitions were seen). Use α = 1 for " *
            "a flat entry.",
        ),
    )
end

"""
    _validate_slds_state_models(state_model, slds)

State-model-specific constraints on an `SLDS`'s discrete states, beyond the
shared dimension checks. A no-op for a model with none.
"""
_validate_slds_state_models(::AbstractStateModel, ::SLDS) = nothing

#=
An inverse-LQR discrete state's transitions follow a single cost: in a switching
model the *discrete state* is the cost epoch, inferred rather than specified, so
a deterministic schedule switching costs inside a state would be a second,
competing notion of regime nested inside the first. A separate *terminal* cost
is not that — it is read only by the terminal factor, on the last step — and is
allowed. `terminal` and `observe_costate` describe the trial and the emission
rather than the state, so they must agree across states — a factor that applies
in some states and not others, or a readout mask only half the states impose,
is a modelling accident rather than a choice.
=#
function _validate_slds_state_models(::LQRStateModel, slds::SLDS)
    #=
    `terminal` and `observe_costate` are compared among the *inverse-LQR* states
    only. A `:free` state has no costate and carries no terminal condition, and
    its `observe_costate` is not its own to set in a mixed model: the readout
    mask is set by the LQR states, and `_match_costate_readout!` gives it to the
    free states, so the emission reads the same coordinates in every mode.

    A `:hold` state does have a costate — the same one, on the stable manifold —
    so it must agree on `observe_costate`. It has no terminal factor, like a free
    state, so it is left out of the `terminal` comparison: the factor is
    responsibility-weighted and simply absent while the hold state is active.
    Terminal conditioning works with it: the probe that normalizes the score
    switches into the hold state as the data side does.
    =#
    for (i, lds) in enumerate(slds.LDSs)
        _is_causal(lds.state_model) && throw(
            ArgumentError(
                "LDSs[$i] is a `:causal` inverse-LQR state, which switching models " *
                "(`SLDS`) do not support yet. Fit it on its own, or use `:lqr` / " *
                "`:hold` states in the switching model.",
            ),
        )
    end
    ref = findfirst(lds -> !_is_free(lds.state_model), slds.LDSs)
    ref === nothing && return nothing
    sm_ref = slds.LDSs[ref].state_model
    lqr_ref = findfirst(
        lds -> !_is_free(lds.state_model) && !_is_hold(lds.state_model), slds.LDSs
    )
    sm1 = lqr_ref === nothing ? sm_ref : slds.LDSs[lqr_ref].state_model
    for (i, lds) in enumerate(slds.LDSs)
        sm = lds.state_model
        _is_free(sm) && continue
        if sm.observe_costate != sm_ref.observe_costate
            throw(
                ArgumentError(
                    "LDSs[$i]: `observe_costate` is $(sm.observe_costate) but " *
                    "LDSs[$ref] has $(sm_ref.observe_costate). The costate readout " *
                    "mask is applied to the emission, so states that disagree would " *
                    "zero and fit the same columns in turn.",
                ),
            )
        end
        _is_hold(sm) && continue
        regimes = _slds_transition_regimes(sm)
        if length(regimes) != 1
            throw(
                ArgumentError(
                    "LDSs[$i]: an inverse-LQR discrete state's transitions follow one " *
                    "cost, but this one's schedule switches among costs $(regimes) " *
                    "within a trial. In a switching model the discrete state *is* the " *
                    "cost epoch — inferred instead of given by `schedule` — so add a " *
                    "discrete state per cost rather than a schedule within one. (A " *
                    "separate terminal cost, read only at the last step, is fine.)",
                ),
            )
        end
        if sm.terminal != sm1.terminal
            throw(
                ArgumentError(
                    "LDSs[$i]: `terminal` is $(sm.terminal) but LDSs[1] has " *
                    "$(sm1.terminal). The terminal condition is a property of the " *
                    "trial horizon, not of which state is active, so every discrete " *
                    "state must agree.",
                ),
            )
        end
        if sm.terminal_regime != sm1.terminal_regime
            throw(
                ArgumentError(
                    "LDSs[$i]: `terminal_regime` is $(sm.terminal_regime) but " *
                    "LDSs[1] has $(sm1.terminal_regime). Which cost the terminal " *
                    "factor is written against is a property of the trial horizon, " *
                    "not of which state is active, so every discrete state must " *
                    "agree.",
                ),
            )
        end
    end
    return nothing
end

"""
    validate_probvec(v::AbstractVector{T}; name::String="vector") where {T<:Real}

Validate that a vector is a valid probability vector (sums to 1, all non-negative, all ≤ 1).
Throws `InvalidProbabilityVectorError` if validation fails.

# Arguments
- `v`: The vector to validate
- `name`: Optional name for the vector (used in error messages)

# Examples
```julia
v1 = [0.3, 0.5, 0.2]
validate_probvec(v1)  # No error

v2 = [0.3, 0.5, 0.3]
validate_probvec(v2)  # Throws InvalidProbabilityVectorError
```
"""
function validate_probvec(v::AbstractVector{T}; name::String="vector") where {T<:Real}
    sum_val = sum(v)
    has_neg = any(x -> x < 0, v)
    has_gt1 = any(x -> x > 1, v)

    # Type-scaled tolerance:
    atol = sqrt(eps(float(T)))
    if !isapprox(sum_val, one(T); atol=atol) || has_neg || has_gt1
        throw(InvalidProbabilityVectorError(name, sum_val, has_neg, has_gt1))
    end

    return nothing
end

# ============================================================================
# input-sequence normalization helpers. The public `ux`/`uy`
# kwargs accept either `nothing` (no inputs — must match a zero-column `B`/`D`)
# or per-trial matrices. Internally every sampler/smoother/M-step expects an
# `AbstractMatrix{T}` of shape `(ux_dim, T_i)` (possibly `0 × T_i`), so these
# helpers validate the supplied sequences and canonicalize on the way in.
# ============================================================================

function _check_ux(
    cs::Nothing, expected_dim::Int, tsteps::Int, name::AbstractString, ::Type{T}
) where {T}
    expected_dim == 0 || throw(
        ArgumentError(
            "$(name)=nothing is only valid when the corresponding input matrix is " *
            "zero-column; got expected_dim=$(expected_dim). Pass a $(expected_dim)×T " *
            "matrix or shrink the input matrix.",
        ),
    )
    return zeros(T, 0, tsteps)
end

function _check_ux(
    cs::AbstractMatrix{T}, expected_dim::Int, tsteps::Int, name::AbstractString, ::Type{T}
) where {T<:Real}
    size(cs, 1) == expected_dim || throw(
        DimensionMismatchError(
            "$(name) rows vs input-matrix cols", expected_dim, size(cs, 1)
        ),
    )
    size(cs, 2) == tsteps ||
        throw(DimensionMismatchError("$(name) tsteps", tsteps, size(cs, 2)))
    return cs
end

@inline function _check_uy(
    cs, expected_dim::Int, tsteps::Int, ::_GaussianNoiseEmission{T}
) where {T}
    return _check_ux(cs, expected_dim, tsteps, "uy", T)
end

@inline function _check_uy(
    cs, expected_dim::Int, tsteps::Int, ::PoissonObservationModel{T}
) where {T}
    return _check_ux(cs, expected_dim, tsteps, "uy", T)
end

#=
A composite emission takes one input sequence per member, so the canonicalized
value is a NamedTuple of matrices rather than one matrix. A bare input is the
shorthand for "these covariates feed every readout" and is checked against each
member's own `D`; `_member_uy` picks a member's entry apart.
=#
@inline function _check_uy(
    cs, ::Int, tsteps::Int, om::CompositeObservationModel{T}
) where {T}
    models = _models(om)
    return NamedTuple{keys(models)}(
        map(
            key ->
                _check_uy(_member_uy(cs, key), _uy_dim(models[key]), tsteps, models[key]),
            keys(models),
        ),
    )
end

@inline function _normalize_multitrial_uy(
    cs, ::Int, tsteps_per_trial, ::Type{T}, om::CompositeObservationModel
) where {T<:Real}
    models = _models(om)
    return NamedTuple{keys(models)}(
        map(
            key -> _normalize_multitrial_ux(
                _member_uy(cs, key),
                _uy_dim(models[key]),
                tsteps_per_trial,
                T,
                "uy[:$key]",
            ),
            keys(models),
        ),
    )
end

function _normalize_multitrial_ux(
    cs::Nothing, expected_dim::Int, tsteps_per_trial, ::Type{T}, name::AbstractString
) where {T<:Real}
    expected_dim == 0 || throw(
        ArgumentError(
            "$(name)=nothing is only valid when expected_dim == 0; got $(expected_dim)"
        ),
    )
    return [zeros(T, 0, Int(Ti)) for Ti in tsteps_per_trial]
end

function _normalize_multitrial_ux(
    cs::AbstractVector{<:AbstractMatrix{T}},
    expected_dim::Int,
    tsteps_per_trial,
    ::Type{T},
    name::AbstractString,
) where {T<:Real}
    length(cs) == length(tsteps_per_trial) || throw(
        DimensionMismatchError("$(name) ntrials", length(tsteps_per_trial), length(cs))
    )
    for (i, ci) in enumerate(cs)
        size(ci, 1) == expected_dim ||
            throw(DimensionMismatchError("$(name)[$i] rows", expected_dim, size(ci, 1)))
        size(ci, 2) == Int(tsteps_per_trial[i]) || throw(
            DimensionMismatchError(
                "$(name)[$i] tsteps", Int(tsteps_per_trial[i]), size(ci, 2)
            ),
        )
    end
    return cs
end

@inline function _normalize_multitrial_uy(
    cs, expected_dim::Int, tsteps_per_trial, ::Type{T}, ::_GaussianNoiseEmission
) where {T<:Real}
    return _normalize_multitrial_ux(cs, expected_dim, tsteps_per_trial, T, "uy")
end

@inline function _normalize_multitrial_uy(
    cs, expected_dim::Int, tsteps_per_trial, ::Type{T}, ::PoissonObservationModel
) where {T<:Real}
    return _normalize_multitrial_ux(cs, expected_dim, tsteps_per_trial, T, "uy")
end

# The public `Data(lds, y; ux, uy)` constructors that consume the multitrial
# normalization helpers above live next to the `Data` struct in `lds/types.jl`.

# A kernel inverse-Wishart prior on Q or R, or a held loading, anywhere in `lds`.
function _uses_kernel_noise_or_fixed_loading(lds::LinearDynamicalSystem)
    sm, om = lds.state_model, lds.obs_model
    hasproperty(sm, :Q_prior) && sm.Q_prior isa KernelIWPrior && return true
    hasproperty(sm, :A_prior) && sm.A_prior isa KernelMNPrior && return true
    hasproperty(sm, :B_prior) && sm.B_prior isa KernelInputPrior && return true
    members = om isa CompositeObservationModel ? values(_models(om)) : (om,)
    for m in members
        hasproperty(m, :R_prior) && m.R_prior isa KernelIWPrior && return true
        m isa GaussianObservationModel && m.C_fixed && return true
    end
    return false
end

"""
    _validate_covariance_priors(lds)

The cases a [`KernelIWPrior`](@ref) on `Q` or `R`, a [`KernelMNPrior`](@ref) on
`A` (not with an `AB_prior`), and `C_fixed` support: a
`GaussianStateModel`, one (non-composite) Gaussian emission, no `depends_on`,
dimensions that match, `dof` above the dimension plus one, and no `R_diagonal`
(with a kernel `R` prior) or `CD_prior` (with `C_fixed`). A `Q` prior needs a
fixed basis (kernels in the latents' coordinates) or a learned loading (kernels
in its basis's coordinates, projected through `H`, its posterior mean under a
kernel prior on the loading; with an `H_mask`, in the latents' coordinates: each
latent is its own block's state); so do an `A` prior and a `B` prior
([`KernelInputPrior`](@ref), whose groups' `rows` need the latents' own
coordinates).
"""
function _validate_covariance_priors(lds::LinearDynamicalSystem)
    _uses_kernel_noise_or_fixed_loading(lds) || return nothing
    sm, om = lds.state_model, lds.obs_model
    om isa CompositeObservationModel && throw(
        ArgumentError(
            "a KernelIWPrior on R, and C_fixed, are not available in a composite emission",
        ),
    )
    sm isa GaussianStateModel || throw(
        ArgumentError(
            "a KernelIWPrior on Q or R, and C_fixed, need a GaussianStateModel; got a " *
            "$(nameof(typeof(sm)))",
        ),
    )
    if sm.Q_prior isa KernelIWPrior
        sm.depends_on === nothing ||
            throw(ArgumentError("a KernelIWPrior on Q is not available with depends_on"))
        kernels = sm.Q_prior.prior.dim
        if om isa StructuredGaussianObservationModel
            # a learned loading: the kernels are in its basis's coordinates,
            # projected onto the latents through H
            want = _latent_coordinates(om) ? lds.latent_dim : _loading_dim(om)
            kernels == want || throw(
                DimensionMismatchError(
                    if _latent_coordinates(om)
                        "the Q_prior's kernels (in the latents' " *
                        "coordinates: a masked loading)"
                    else
                        "the Q_prior's kernels (in the loading's basis coordinates)"
                    end,
                    want,
                    kernels,
                ),
            )
        elseif om isa GaussianObservationModel && om.C_fixed
            kernels == lds.latent_dim || throw(
                DimensionMismatchError("the Q_prior's kernels", lds.latent_dim, kernels)
            )
        else
            throw(
                ArgumentError(
                    "a KernelIWPrior on Q needs latent coordinates its kernels can be " *
                    "expressed in: a fixed basis (GaussianObservationModel(; C=Φ, " *
                    "C_fixed=true)) or a learned loading in a basis " *
                    "(ConstrainedGaussianObservationModel), through which it is projected",
                ),
            )
        end
        _check_dof(sm.Q_prior, lds.latent_dim, "Q")
    end
    if sm.A_prior isa KernelMNPrior
        sm.AB_prior === nothing || throw(
            ArgumentError(
                "a KernelMNPrior on A and an AB_prior are two priors on A; drop the AB_prior",
            ),
        )
        sm.depends_on === nothing ||
            throw(ArgumentError("a KernelMNPrior on A is not available with depends_on"))
        projected = om isa StructuredGaussianObservationModel && !_latent_coordinates(om)
        scale = sm.A_prior.latent_scale
        if scale > 0 && !projected
            throw(ArgumentError("A_prior.latent_scale requires a learned loading"))
        end
        if projected && lds.latent_dim > _loading_dim(om) && scale == 0
            throw(
                ArgumentError(
                    "a projected A prior with more states than loading-basis dimensions needs latent_scale > 0",
                ),
            )
        end
        kernels = sm.A_prior.rows.dim
        if om isa StructuredGaussianObservationModel
            want = _latent_coordinates(om) ? lds.latent_dim : _loading_dim(om)
            kernels == want || throw(
                DimensionMismatchError(
                    if _latent_coordinates(om)
                        "the A_prior's kernels (in the latents' " *
                        "coordinates: a masked loading)"
                    else
                        "the A_prior's kernels (in the loading's basis coordinates)"
                    end,
                    want,
                    kernels,
                ),
            )
        elseif om isa GaussianObservationModel && om.C_fixed
            kernels == lds.latent_dim || throw(
                DimensionMismatchError("the A_prior's kernels", lds.latent_dim, kernels)
            )
        else
            throw(
                ArgumentError(
                    "a KernelMNPrior on A needs latent coordinates its kernels can be " *
                    "expressed in: a fixed basis (GaussianObservationModel(; C=Φ, " *
                    "C_fixed=true)) or a learned loading in a basis " *
                    "(ConstrainedGaussianObservationModel), through which it is projected",
                ),
            )
        end
    end
    if sm.B_prior isa KernelInputPrior
        kb = sm.B_prior
        sm.AB_prior === nothing || throw(
            ArgumentError(
                "a KernelInputPrior on B and an AB_prior are two priors on B; drop the AB_prior",
            ),
        )
        sm.depends_on === nothing ||
            throw(ArgumentError("a KernelInputPrior on B is not available with depends_on"))
        m = lds.ux_dim
        m > 0 || throw(ArgumentError("a KernelInputPrior on B needs inputs (ux_dim > 0)"))
        all(c -> c <= m, reduce(vcat, kb.groups)) || throw(
            ArgumentError("the KernelInputPrior's groups index columns beyond ux_dim = $m"),
        )
        projected = om isa StructuredGaussianObservationModel && !_latent_coordinates(om)
        if projected
            all(isnothing, kb.rows) || throw(
                ArgumentError(
                    "a KernelInputPrior's rows link inputs to latents in their own " *
                    "coordinates (a fixed basis or a masked loading); with a learned " *
                    "loading give the group a kernel over the linked sources instead",
                ),
            )
            for p in kb.priors
                p.dim == _loading_dim(om) || throw(
                    DimensionMismatchError(
                        "the B_prior's kernels (in the loading's basis coordinates)",
                        _loading_dim(om),
                        p.dim,
                    ),
                )
            end
        elseif _latent_coordinates(om) || (om isa GaussianObservationModel && om.C_fixed)
            k = lds.latent_dim
            for (g, p) in enumerate(kb.priors)
                r = kb.rows[g]
                r === nothing ||
                    all(<=(k), r) ||
                    throw(ArgumentError("rows[$g] of the B_prior index latents beyond $k"))
                want = r === nothing ? k : length(r)
                p.dim == want || throw(
                    DimensionMismatchError(
                        "the B_prior's kernels of group $g", want, p.dim
                    ),
                )
            end
        else
            throw(
                ArgumentError(
                    "a KernelInputPrior on B needs latent coordinates its kernels can be " *
                    "expressed in: a fixed basis or a learned loading in a basis",
                ),
            )
        end
    end
    if hasproperty(om, :R_prior) && om.R_prior isa KernelIWPrior
        om.R_prior.prior.dim == lds.obs_dim || throw(
            DimensionMismatchError(
                "the R_prior's kernels", lds.obs_dim, om.R_prior.prior.dim
            ),
        )
        _check_dof(om.R_prior, lds.obs_dim, "R")
        om.R_diagonal &&
            throw(ArgumentError("a KernelIWPrior on R needs a full R, not R_diagonal"))
        om.depends_on === nothing ||
            throw(ArgumentError("a KernelIWPrior on R is not available with depends_on"))
    end
    if om isa GaussianObservationModel && om.C_fixed
        om.CD_prior === nothing ||
            throw(ArgumentError("C_fixed is not available with a CD_prior"))
        om.depends_on === nothing ||
            throw(ArgumentError("C_fixed is not available with depends_on"))
    end
    return nothing
end

function _check_dof(prior::KernelIWPrior, d::Int, name::String)
    isnan(prior.dof) ||
        prior.dof > d + 1 ||
        throw(
            ArgumentError(
                "the KernelIWPrior on $name needs dof > $(d + 1) (its dimension plus one), so " *
                "that it has a mean; got $(prior.dof)",
            ),
        )
    return nothing
end
