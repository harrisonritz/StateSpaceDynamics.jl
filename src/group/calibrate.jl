# Calibration of the summaries' information from two halves of each subject's
# trials (docs/dev/group-priors/PLAN.md, §5).

# An orthonormal basis of the directions both informations see, and each
# half's estimate and covariance on it.
function _informed_subspace(IA::Symmetric, IB::Symmetric, rtol)
    null = Matrix{Float64}(undef, size(IA, 1), 0)
    for info in (IA, IB)
        E = eigen(info)
        cut = rtol * max(maximum(E.values), 0.0)
        null = hcat(null, E.vectors[:, E.values .<= cut])
    end
    size(null, 2) == 0 && return Matrix{Float64}(I, size(IA)...)
    F = svd(null; full=true)
    rank = count(>(sqrt(eps())), F.S)
    return F.U[:, (rank + 1):end]
end

"""
    calibrate_summaries(halves_A, halves_B; groups=nothing, rtol=1e-8)
        -> (; kappa, names, statistic, dof, subjects)

How far the summaries' information is from the spread their estimates show.
`halves_A[s]` and `halves_B[s]` summarise two disjoint halves of subject `s`'s
trials (what [`fit_group`](@ref) takes). With the data-only estimates
`θ̂ = I⁺ r` of each half,

```
(θ̂_A − θ̂_B)' (I_A⁺ + I_B⁺)⁻¹ (θ̂_A − θ̂_B)
```

is χ² with as many degrees of freedom as coefficients when the summaries are
calibrated. `kappa[g]` is the sum of that statistic over the subjects divided
by the sum of its degrees of freedom, for each group of coefficients
(`groups`: `name => members` pairs as [`fit_group`](@ref)'s `components`; one
group of all by default): 1 when calibrated, above 1 when the summaries claim
too much information. Pass it to `fit_group(...; info_scale=kappa)`.

Only directions that both halves inform enter (eigenvalues above `rtol` of
the largest), and of a group only the directions that lie in them; `dof`
counts them. `statistic` and `dof` are groups × subjects.

Half the trials overstate the error of the full data from what the summaries
hold fixed and from likelihoods that are not quadratic, so `kappa` is an upper
guide rather than an estimate of the full-data ratio.

A `kappa` below 1 is not evidence that the summaries claim too little. The
halves share whatever a summary integrates over beside the data's noise: for
[`mean_summary`](@ref) the deviation of `A` from its mean, one draw per
subject, whose uncertainty the information holds and no split of the trials
can show. Their estimates then agree by more than the information says
(`kappa` of 0.1 to 0.5 on simulated subjects). Scale the information only by a
`kappa` above 1.
"""
function calibrate_summaries(halves_A, halves_B; groups=nothing, rtol::Real=1e-8)
    length(halves_A) == length(halves_B) ||
        throw(DimensionMismatch("the two halves need the same subjects"))
    T = Float64
    names, rA, IA, _ = _group_inputs(T, halves_A, true)
    namesB, rB, IB, _ = _group_inputs(T, halves_B, true)
    Set(names) == Set(namesB) ||
        throw(ArgumentError("the two halves have different coefficients"))
    order = [findfirst(==(name), namesB) for name in names]
    rB, IB = rB[order, :], IB[order, order, :]
    comps = _group_components(T, groups, nothing, names)
    d, S = size(rA)
    statistic = zeros(T, length(comps), S)
    dof = zeros(Int, length(comps), S)
    for s in 1:S
        A, B = Symmetric(IA[:, :, s]), Symmetric(IB[:, :, s])
        Z = _informed_subspace(A, B, rtol)
        size(Z, 2) == 0 && continue
        # Each half's marginal estimate and covariance on those directions: a
        # direction only one half misses is integrated out of the other, not
        # set to zero.
        PA, PB = pinv(A; rtol), pinv(B; rtol)
        delta = Z * (Z' * (PA * rA[:, s] - PB * rB[:, s]))
        cov = Z * (Z' * (PA + PB) * Z) * Z'
        for (g, comp) in enumerate(comps)
            # The group's directions that lie in the informed subspace.
            F = svd(Z[comp.indices, :]')
            keep = F.S .> 1 - 1e-8
            any(keep) || continue
            Tg = zeros(T, d, count(keep))
            Tg[comp.indices, :] .= F.V[:, keep]
            y = Tg' * delta
            statistic[g, s] = dot(y, Symmetric(Tg' * cov * Tg) \ y)
            dof[g, s] = count(keep)
        end
    end
    totals = vec(sum(dof; dims=2))
    kappa = [
        totals[g] > 0 ? sum(statistic[g, :]) / totals[g] : T(NaN) for g in eachindex(comps)
    ]
    return (; kappa, names=[c.name for c in comps], statistic, dof, subjects=S)
end
