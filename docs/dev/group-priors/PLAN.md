# Group priors across fits: implementation plan

What SSD.jl needs so that a caller can pool parameters across separately
fitted recordings (subjects). The caller is dynameg; the model, the group
solver and the orchestration are in its
`validate/notes/group_hierarchy_plan.md`. Working branch:
`claude/lucid-euler-ht6bm1`.

SSD stays a single-fit library. It does not learn the group distribution. It
gains three things: a summary of what one fit's data say about chosen
parameters, a public change of latent coordinates, and priors that can hold a
group's mean and precision.

Status legend: `[ ]` open, `[~]` in progress, `[x]` done. Update this file in
the same commit as the work. Items marked *(to check)* come from reading the
code and have not been tested.

## 1. Model seen from one fit

```
θ_s | group ~ N(μ, Ω)            a block of one fit's parameters
y_s ~ LDS(θ_s, rest)
```

The caller supplies `μ` and `Ω⁻¹` for the fit (already in the fit's latent
coordinates) and reads back, for the same block, the score `g` and the
observed information `I` of the marginal log-likelihood `log p(y | θ)` at the
fitted point, with the latents integrated out.

## 2. `parameter_information`

```
parameter_information(lds, y; ux, uy, ux0, blocks=(:A, :B, :Q), per_trial=true,
                      method=:difference)
    -> (names, theta, score, information, trial_scores)
```

- **Score.** Fisher's identity: the gradient of the expected complete-data
  log-likelihood at the smoothed moments of one exact E-step. The M-step
  forms these moments already (`estep!`, `SufficientStatistics`). Write the
  gradient for each block from them; do not reuse the M-step solves, which
  include the priors. The score here has no prior in it.
- **Per-trial scores.** The same gradient from each trial's own moments. They
  cost nothing more, and give the empirical Fisher information and the
  sandwich covariance to the caller.
- **Observed information.** The negative Jacobian of the score. One E-step
  per direction with a perturbed parameter (`:difference`, central by
  default), threaded over directions with one model copy per thread.
  Symmetrise, and report the asymmetry as an error estimate.
- **Parameterisation.** `A`, `B`, `b`, `B0`, `x0` entrywise. `Q` (and `P0`)
  in a symmetric coordinate that needs no constraint for small steps; decide
  between the entries of the lower triangle and the matrix logarithm, and
  return the Jacobian to the other.
- **Flat directions.** The likelihood is constant along the latent gauge
  (`x → T x`), so `information` is singular in those directions. Return it as
  it is, with no ridge and no inverse. Add a helper that returns the gauge
  tangent vectors at `θ`, so tests can check the null space and callers can
  project.
- **Structured emissions.** For an emission with `q(H)`, evaluate at
  `C = Φ Ĥ` with the plain Gaussian likelihood, and document that the result
  is conditional on `Ĥ`. Blocks of `H` are a later milestone (§5).
- **Checks.**
  - [ ] Against `ForwardDiff.hessian` of `loglikelihood` on small systems
    (test dependency; a source comment says `loglikelihood` accepts duals,
    *to check*).
  - [ ] The gauge tangents are in the null space to rounding.
  - [ ] Coverage on simulated systems: the truth falls inside the Gaussian
    intervals at the nominal rate, on the gauge-free directions.
  - [ ] Cost against one EM iteration, as a function of the number of
    parameters and threads.

A forward-mode version (duals through the smoother, `method=:dual`) can
replace the differences if the check above passes; it is exact and needs no
step size.

## 3. `transform_latents!`

A public, documented wrapper over `_apply_latent_gauge!` (structured
emissions) and the affine gauge's transforms (plain emissions):

```
transform_latents!(lds, T)        # x → T x
```

`A → T A T⁻¹`, `b, B, x0, B0 → T ·`, `Q, P0 → T · T'`, `C → C T⁻¹`, the
posteriors and the state priors carried along as the internal function does.

- [ ] Decide what happens to a zero-mean `H` prior under a `T` that is not a
  rotation: today the internal step deliberately leaves it in place.
- [ ] The likelihood is unchanged to rounding (test).
- [ ] A matching `transform_information(information, names, T)`: the action
  is linear in each block for fixed `T`, so the information transforms by
  the inverse transpose of a Kronecker product.

Fits under a group prior must keep the gauge they are given. Kernel fits
need a `gauge = :none` that also skips the step at the start (the latent
path in dynameg's worker does this already for emissions without a prior on
`H`).

## 4. Priors that hold a group

What exists and should be confirmed to suffice:

- [ ] `MNPrior(M₀, Λ)` on `[A b B]` with a non-zero `M₀`: `W | Q ~ MN(M₀,
  Q ⊗ Λ⁻¹)`, point MAP. Its covariance is tied to the fit's own `Q`, so the
  group can only choose the column precision. Usable for the first
  ROI-model round trips.
- [ ] `IWPrior(Ψ, ν)` on `Q` with the group's scale and concentration.
- [ ] `KernelMNPrior` with fixed row and column covariances and a supplied
  mean, which would give a `q(A)` under a separable group covariance
  *(to check that a held single kernel and an arbitrary mean are accepted)*.

What is new:

- [ ] **A Gaussian prior with a general precision** on `vec [A B]` (or a
  diagonal one): the group's variance components are per entry, which the
  matrix-normal form cannot hold. The M-step for `[A b B]` becomes one
  linear solve of size `k (k + 1 + m)`; `Q`'s update keeps its form with the
  prior's quadratic term added. Exclusive with `AB_prior` and `A_prior`.
- [ ] **Per-kernel prior means and SDs for scale–correlation priors**, so a
  group can supply each unit's weight prior. Today `prior_mean`/`prior_sd`
  apply to `:flat` types only.
- [ ] **A prior mean for `H`** (later): `vec H ~ N(vec M, I ⊗ Σ(w))`.
  `_loading_posterior` gains the mean term; the weight step fits `Σ(w)` to
  `E[(H − M)(H − M)']`; the `:bound` gauge step assumes a zero mean and must
  be off or rederived.

Each new prior follows the existing conventions: validation in
`validation.jl`, the gauge push-forward (`_gauge_prior_plan`), the bound's
prior term in `elbo!`.

## 5. Later: information for `H`

`H` has `r × k` entries, too many for one E-step each. Options to decide
when the group mean for `H` is taken up: Hessian-vector products on the
directions the caller names (a factor `F`, so the block is `F' vec H`), or
`q(H)`'s exact conditional precision corrected by the cross terms with the
dynamics.

## 6. Files

- `src/lds/parameter_information.jl` (new): score, differences, gauge
  tangents.
- `src/lds/fit_kernel_LDS.jl`, `src/lds/affine_gauge.jl`:
  `transform_latents!`.
- `src/lds/priors.jl`, `src/lds/continuous_latents.jl`, `validation.jl`: the
  general-precision prior.
- `src/lds/kernel_prior.jl`, `kernel_hierarchy.jl`: per-kernel means for
  scale–correlation priors.
- `test/LinearDynamicalSystems/ParameterInformation.jl`,
  `TransformLatents.jl`; additions to `test/KernelPrior/`.
- `docs/src/api.md`.

## 7. Milestones

- [ ] S1. `parameter_information` for a plain Gaussian LDS, with its checks.
- [ ] S2. `transform_latents!` and `transform_information`.
- [ ] S3. The general-precision prior on `[A B]`; confirm the `MNPrior` and
  `IWPrior` round trip from a group file.
- [ ] S4. Per-kernel means for scale–correlation priors.
- [ ] S5. Prior mean for `H`; information for `H`.

When a milestone changes what a dynameg fit holds or means, dynameg bumps
its `CONSTRAINED_VERSION` after the `dynameg` branch here moves.

## 8. Decisions log

- 2026-12-19: plan written. SSD stays single-fit; the group model lives in
  the caller. The reference curvature is the observed information of the
  marginal log-likelihood, from differences of the Fisher-identity score.
  Nothing here is implemented yet.
- 2026-12-19: dynameg's first target is the learned-`H` kernel emission, so
  S1 must cover the structured emission at `C = Φ Ĥ` and S2
  (`transform_latents!`, `gauge = :none`) comes before S3.
