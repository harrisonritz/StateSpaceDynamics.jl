# Group priors across fits: implementation plan

Partial pooling of parameters across separately fitted recordings
(subjects), starting with the dynamics matrix `A` of a kernel-emission LDS,
through its anatomical mean coefficients. The same pieces serve other prior
hyperparameters that meet §10's conditions, such as the parcel scales of
`H`'s spatial prior; the summaries are derived so far for Gaussian blocks
(`H`, `B`, and `A`'s deviation).
The statistics live here: the exact curvature of each fit's marginal
likelihood, the subject summaries, the group solver, the calibration and the
priors a refit takes. The caller (dynameg) schedules the fits on SLURM and
moves files. Its side, and the reasons behind the choices, are in dynameg's
`validate/notes/group_hierarchy_plan.md`. Working branch:
`claude/lucid-euler-ht6bm1`.

Status legend: `[ ]` open, `[~]` in progress, `[x]` done. Update this file in
the same commit as the work. *(to check)* marks claims that come from reading
the code or from flop counts and have not been run. The prototype in
[`prototype/`](prototype/README.md) is the reference implementation the tests
will compare against.

## 1. Model seen from SSD

One subject `s` is a `ConstrainedKernelGaussianObservationModel` with a
`KernelMNPrior` on `A` and its `MNMeanBasis`:

```
A_s   = m_s I + Σ_p β_{s,p} P_s L_p R_p' H_s + E_s        P_s = (H'H + Λ_D)⁻¹ H'
E_s   ~ MN(0, U_s(w_s), V_s(w_s))                          kernels through H
θ_s   = [m_s; β_s] ∈ R^d                                   d = 1 + coefficients
θ_s | λ_s ~ N(X_s γ, Ω/λ_s),   λ_s ~ Gamma(ν/2, ν/2)
Ω     = blockdiag_g τ_g² K_g,   p(τ_g) ∝ τ_g^{−ν₀} exp(−ν₀ s₀² / 2τ_g²),   γ flat
```

- `L_p`, `R_p` are the basis columns whose `coef` is `p`: a coefficient may own
  many columns (a network-level term has one per member parcel).
- `Λ_D` is the latent ridge (`latent_ridge`, from `latent_scale`). It
  transforms as `T⁻ᵀ Λ_D T⁻¹` with the latents, so it equals
  `latent_scale·I` only in the fit's starting frame. (`[d D]` below is the
  emission's offset and feedthrough.)
- `X_s` is a `d × p` design block per subject. The default is `x_s' ⊗ I_d`
  (the same covariates for every coefficient, `γ` of length `q·d`). A general
  `X_s` allows per-coefficient covariates, such as how well the subject's
  leadfield sees a term.
- The prior on `τ_g` is SSD's `sd_prior`, the one `_level_variance` maximises.
  The monitored objective and the intervals use the same prior.

`θ_s` is gauge-invariant: under `x → Tx` the loading, the mean terms, the
ridge and the kernels move together (`_gauge_projected_priors!`), and
`A → TAT⁻¹` has unit Jacobian, so `m` and `β` do not change. No alignment
between subjects is needed, and the `:moment` gauge step stays on. Pooling
`E_s`'s weights uses §10's machinery after S6; pooling all of `A` in an
aligned frame is a later option (§11).

## 2. Exact marginal likelihood, score and Hessian-vector product

New file `src/lds/marginal_information.jl`.

```
cache = information_cache(lds, y; ux, u0)      # one exact E-step, its own buffers
marginal_nll(cache)
marginal_score(cache; blocks=(:A, :b, :B, :Q, :x0, :B0, :P0), per_trial=false)
observed_information_mul!(out, cache, v)       # v: a joint direction over those blocks
complete_information(cache)                    # factors, for preconditioning
```

**The plug-in model.** The cache builds a plain Gaussian emission with
`C = ΦĤ` and a copy of the state model with `A_prior = nothing`. This strips
`Δ_H` (`om.excess`) and `Δ_A` (`_dynamics_excess`), so the E-step is the exact
posterior `p(x | y, A, Ĥ, …)`. `_plugin_gaussian` alone is not enough: it keeps
the original state model, so `Δ_A` would remain.

**Reuse** (all in `src/`):

- the shared covariance pass `_precompute_shared_cov!` (`lds/fit_LDS.jl:999`):
  `chol_factors`, `D`, `neg_*`, `p_smooth_shared`, `p_smooth_tt1_shared`;
- the matrix right-hand-side `block_tridiagonal_backsubst!`
  (`numerics/block_tridiagonal.jl:667`) for mean tangents, one column per
  trial and direction;
- `_prefix_forward!` / `_bucket_from_prefix!` for trials of different length;
- `_aggregate_td_suff_stats!` for the score. Read the raw sums
  (`sws.reg.Szz_Ab`, `sws.reg.Q_sum`, `sws.agg.dyn_xy`), not `suf.dyn_xx[]`,
  which `pd_gram` may have ridged (it warns when it does).

The cache copies the factors, because the next E-step, held-out scoring or the
next length bucket overwrites `sws_pool[1].btd`.

**Score** (Fisher's identity). For `W = [A b B]` and `z = [x; 1; u]`:
`∇_W ℓ = Q⁻¹ (dyn_xyᵀ − W dyn_xx)`, and `∇_Q ℓ = ½ (Q⁻¹ S Q⁻¹ − N Q⁻¹)` with
`S` the expected residual scatter. No prior enters. With `per_trial=true` it
also returns each trial's score, for the empirical Fisher information and the
sandwich.

**HVP** (resource §3). SSD factors `J = Uᵀ blkdiag(M) U` with
`D[i+1] = M_i⁻¹ J_{i,i+1}` (`block_tridiagonal_factor!`,
`numerics/block_tridiagonal.jl:474`). The resource's pivot `D_t` is SSD's
`M_t`, and its `L_t` is SSD's `D[t+1]'`.

- `J̇` for a direction `δA` is time-invariant: `J̇_{t+1,t} = −Q⁻¹ δA`,
  `J̇_tt = sym(2 δA' Q⁻¹ A)` for `t < T`, `J̇_TT = 0`; `ḣ_t = −δA' Q⁻¹ c_t`
  with `c_t = b + B u_t`.
- `J̇` for a direction `δQ`, with `Ω̇ = −Ω δQ Ω`: `J̇_11 = A'Ω̇A`;
  `J̇_tt = A'Ω̇A + Ω̇` for `1 < t < T`; `J̇_TT = Ω̇`; `J̇_{t+1,t} = −Ω̇A`;
  `ḣ_t = −A'Ω̇ c_t`, `ḣ_{t+1} = Ω̇ c_t`; the normalising constant changes too.
- Directions in `b`, `B`, `x0` and `B0` change only `h` (no covariance
  tangent). `P0` changes `J_11` only.
- An emission direction `δC = Φ δH` (for §10's observed tier, S6):
  `J̇_tt = δC' R⁻¹ C + C' R⁻¹ δC` for every `t`, `ḣ_t = δC' R⁻¹ (y_t − d)`; its
  score needs the emission's sufficient statistics.
- Forward: `Ṁ_i = J̇_ii − J̇_{i,i−1} D_i − J_{i,i−1} Ḋ_i`,
  `Ḋ_{i+1} = M_i⁻¹ (J̇_{i,i+1} − Ṁ_i D_{i+1})`.
- Backward, from `Σ̇_TT = −M_T⁻¹ Ṁ_T M_T⁻¹`:
  `Σ̇_{i,i−1} = −Σ̇_ii D_i' − Σ_ii Ḋ_i'`,
  `Σ̇_{i−1,i−1} = −M⁻¹ Ṁ M⁻¹ − Ḋ_i Σ_{i,i−1} − D_i Σ̇_{i,i−1}`. Only the sums
  of `Σ̇_tt` and `Σ̇_{t,t−1}` are needed, so a rolling buffer suffices.
- Mean tangent `ẋ = J⁻¹ (ḣ − J̇ x̄)` for every trial.
- The score tangent by the product rule (resource §3.3), e.g.
  `D_v ∇_Q ℓ = ½ (Ω̇ S Ω + Ω Ṡ Ω + Ω S Ω̇ − N Ω̇)`.

The prototype checked the `δA` tangent (with `B`, `Q`, `C`, `R`, `m1`, `P1`
held and no `b`) to 1e-15. The `Q`, `b`, `B`, initial-state and mixed
directions are unchecked until V0. `Q` is parameterised by its symmetric
entries.

**Cost** *(flop counts, to check)*: an E-step is about `10k³T + 17k²NT`, one
HVP about `21k³T + 20k²NT`. That is 1.2–1.4 E-steps at the recovery size;
the prototype measured about 2 smoother passes at 20 trials. A central
difference costs 2 E-steps, so the gain is mainly exactness and no step
size. The `k³T` part is shared by the trials of one length. Threads take
blocks of directions, each with its own buffers, BLAS on one thread.

**Pitfalls**: the batched mean pass is off with `B0`; the Gaussian smoother
has no missing-data mask; symmetrise `Σ̇` as `Σ` is.

## 3. Subject summaries

New file `src/stats/mean_information.jl`.

```
F = mean_design(kp::KernelMNPrior)              # d columns, names ["m"; coefficient names]
summary = mean_summary(cache, F, U, V; nuisance=(:b, :B, :Q, :x0, :B0, :P0),
                       centre=θ̃, polish=3, rtol=1e-6) -> MeanSummary
```

`F[:, 1] = vec I` when `mean = :identity` (no `m` column for `:zero`), and
`F[:, 1+p] = vec(P L_p R_p' H)` with `P = (H'H + Λ_D)⁻¹H'` at the fit's own `Λ_D`,
as `_mn_mean` builds it through `_mean_onehot`. `Π = V⁻¹ ⊗ U⁻¹` is applied
through its factors and never formed.

The summary is the quadratic surrogate of the Laplace approximation of `θ`'s
likelihood, with `E_s` integrated and the nuisance `ψ` profiled:

```
(Â*, ψ*)  mode of p(y | A, ψ, Ĥ) N(vec A; F θ̃, Σ_E) p(ψ)
K         observed information for vec A at Â*, profiled over ψ (Schur complement,
          with the nuisance priors' curvature in the ψ block)
score     a = F' Π vec(Â* − F θ̃)
info      I = F'ΠF − F'Π (K + Π)⁻¹ Π F        (= F'(Σ_E + K⁻¹)⁻¹F when K is invertible)
natural   r = I θ̃ + a
```

- **What it drops.** The `θ`-dependence of `½ log|K + Π|` (third
  derivatives) and of `log|H_ψψ|` (because `ψ` is profiled, not integrated).
  Both are small when `k² / (N T)` is small. Because the summary carries no
  constant, the group evidence compares group designs on fixed summaries only,
  not cells or re-expansions.
- **Polish.** A VB fixed point is not a stationary point of the plug-in
  objective, because the `Δ` terms move the moments. Take 2–5 Newton steps on
  `(A, ψ)` first, trust-region CG (Steihaug) with the HVP. The Hessian can be
  indefinite away from the mode: in the prototype at SNR 0.28 its smallest
  eigenvalue was −100 against a largest of 8.4e3.
- **Solve.** One block PCG for all `d` right-hand sides of
  `(H_joint + Π_joint) X = [Π F; 0]`. Preconditioner: the complete-data
  precision with `b` and `B` eliminated exactly. The `A` block,
  `Sxx_c ⊗ Q⁻¹ + V⁻¹ ⊗ U⁻¹` with `[1; u]` partialled out, is applied exactly
  by `_mn_posterior!`'s transform (whiten by `V^½`, then
  `_loading_posterior`'s two eigendecompositions). `b`, `B` are
  back-substituted. `Q` gets `(½N Q⁻¹ ⊗ Q⁻¹)⁻¹` on its symmetric entries, and
  the initial state its own small block, block-diagonal from the rest. Only
  the `A` block is exact. The prototype's missing-information spread (medians
  over 5 seeds of each seed's largest eigenvalue ratio: 5.6× at SNR 8.4 and
  47× at SNR 0.84; worst seeds 15× and 188×) suggests 10–100 iterations
  *(to check)*.
- **Conditioned, not integrated:** `Ĥ`, `R`, `[d D]`, `Λ_D` and the kernel weights
  `w_s` (so `U`, `V`). The `Ĥ` approximation is unmeasured for `θ` (§9).
- **Output** (`MeanSummary`): `θ̃`, `r`, `I`, `a`, the coefficient names,
  the descriptive eigenvalues of `Â*`, the value of the profiled Laplace
  objective at the polished point (plug-in NLL, `log N(vec Â*; Fθ̃, Σ_E)` and
  `log p(ψ*)`; the log-determinant only where computed, dense at `k ≤ 64`),
  and diagnostics: the polish's score norm,
  the PCG residuals, the leading eigenvalues of `K` in the prior metric, and
  any negative eigenvalues of `I`. `I` is then projected onto the PSD cone
  (negative eigenvalues set to 0, `r` adjusted on the same eigenvectors), so
  `fit_group` always receives a valid surrogate. The summary holds only the
  data term and the subject's own nuisance and deviation priors, never a group
  prior. `laplace_objective(cache, F, U, V, θ)` evaluates the objective at
  another `θ`, re-polishing, for dynameg's trust ratio and for V4.
- **Cost** with `d = 35` and 25 iterations (875 HVPs) on 16 threads, assuming
  20 GFLOP/s per thread and linear scaling *(flop estimate)*: about 0.5 min
  at `k = 64`, 2 min at 128 and 10 min at 256 on the recovery size (560
  trials × 200 bins). Add 10–20 % for the polish. At the prototype's
  unoptimised rate (about 5 GFLOP/s), or with 100 iterations, times are about
  4× longer. Audvis-sized data (187 × 71) is about 5–7× cheaper.

## 4. The group solver

New folder `src/group/`:
`fit_group(summaries, X; components, df=4, sd_prior, reml=true, info_scale=nothing) -> GroupPosterior`.

Each subject enters as its natural parameters `(r_s, I_s)`, so the surrogate
stays valid where `θ̃_s` is not a mode and `I_s` is never inverted. Subjects
are matched by coefficient names; a mismatched set is an error. Given `λ_s`
and `τ`, the hierarchy on these surrogates is linear-Gaussian, so each step is
exact:

1. **Subjects given `γ`:** `Λ_s = I_s + E[λ_s] Ω⁻¹`,
   `θ_s | γ ~ N(Λ_s⁻¹ (r_s + E[λ_s] Ω⁻¹ X_s γ), Λ_s⁻¹)`.
2. **`γ` integrated out (REML).** Each subject's marginal weight is
   `W_s = (Ω/E[λ_s] + I_s⁻¹)⁻¹ = E[λ_s]Ω⁻¹ − E[λ_s]² Ω⁻¹ Λ_s⁻¹ Ω⁻¹` (no inverse
   of `I_s`); `Cov(γ) = (Σ_s X_s' W_s X_s)⁻¹` and `μ_γ` its GLS mean.
3. **Joint expectations.** `Cov(θ_s, γ) = Λ_s⁻¹ E[λ_s] Ω⁻¹ X_s Cov(γ)`,
   `Cov(θ_s) = Λ_s⁻¹ + Cov(θ_s, γ) X_s' E[λ_s] Ω⁻¹ Λ_s⁻¹`, and
   `E[(θ_s − X_sγ)(θ_s − X_sγ)'] = (μ_s − X_sμ_γ)(·)' + Cov(θ_s) − Cov(θ_s,γ)X_s' − X_sCov(γ,θ_s) + X_sCov(γ)X_s'`.
   Dropping the `γ` terms gives the ML update, biased low by about `(S − q)/S`.
4. **`q(λ_s)` = Gamma((ν + d)/2, (ν + E[dist_s²])/2)**, with the joint
   expectation of step 3, as `_student_scales!` does.
5. **`τ_g²` = (Σ_s E[λ_s] tr(K_g⁻¹ E[…]_gg) + ν₀s₀²) / (S d_g + ν₀)**, the
   `_level_variance` update under the prior of §1.
6. Accelerate with SQUAREM and monitor the restricted marginal likelihood
   (with the same `τ` prior).

`info_scale` applies the calibration of §5. Everything is dense in `d` (tens
to a few hundred): milliseconds for 30 subjects. The low-rank,
prior-whitened form of resource §5 is needed only for the later frames with
`d` in the thousands (§11).

**Outputs** (`GroupPosterior`):

- `q(γ)` (mean, covariance) and contrasts on it;
- `τ_g` with profile-likelihood intervals; the ML estimate beside the REML
  one;
- `E[λ_s]` (atypical subjects) and each subject's posterior `(μ_s, Λ_s)`;
- **the refit prior**: a mean-field approximation to `p(θ_s | y₋ₛ)`,
  `N(X_s γ̂₋ₛ, Ω̂/E[λ_s] + X_s Cov(γ₋ₛ) X_s')`. `γ̂₋ₛ` and `Cov(γ₋ₛ)` come
  from `γ`'s GLS without subject `s`: its term `X_s' W_s X_s` has rank up to
  `d`, so refactor for each subject (`d`, `q` are small). It reuses `s` twice
  in small ways (`Ω̂` is fitted with `s`, and so is `E[λ_s]`); a refit under
  the full posterior would reuse `s`'s whole data;
- leave-one-out z-scores from the predictive with `λ_s` integrated under its
  prior (multivariate `t_ν`, scale `Ω̂ + X_s Cov(γ₋ₛ) X_s'`), so an outlier
  cannot widen its own predictive;
- the share of each subject's estimate that comes from the group, per
  component;
- the Laplace group evidence (for comparing group designs on fixed
  summaries).

## 5. Calibration

```
calibrate_summaries(halves_A, halves_B; groups) -> κ        # per coefficient group
```

Each subject is also summarised on two halves of its training trials. With
the data-only estimates `θ̂_h = I_h⁺ r_h` on the subspace where both halves are
well conditioned (never the VB means, which carry the subject's own `β`
prior), the whitened statistic
`(θ̂_A − θ̂_B)' (I_A⁺ + I_B⁺)⁻¹ (θ̂_A − θ̂_B)` per group gives `κ_g` (1 when the
summaries are calibrated). `fit_group(...; info_scale = κ)` scales both
natural parameters, `I_s → S I_s S`, `r_s → S r_s` with
`S = blockdiag(κ_g^{−½})`, which keeps each subject's implied estimate where
it was. It applies `κ < 1` as well as `κ > 1`. Half the data overstates the
full-data error from `Ĥ` and from non-quadratic likelihoods, so the per-trial
sandwich from `marginal_score(...; per_trial=true)` is reported beside it as a
cross-check.

## 6. Priors and state for a refit

- [ ] **A given prior on `θ = [m; β]`**, one dense block: a `d`-vector centre
  and `d × d` precision over `m` and the given coefficients jointly (the
  cavity's cross-terms couple them). Under it, `m` becomes coefficient 0 of a
  joint Gaussian `q(m, β)`: append the column `vec I` to the GLS system, with
  `g0`, `h0` and `g0β` (`stats/kernel_dynamics_prior.jl:425-427`) as its Gram
  row and right-hand side. `_mean_lambda!` and `_mean_groups!` skip given
  coefficients, and `_mean_bound` uses the joint density. Without a given
  block, the flat-prior MAP for `m` (`:436`) and the pooled groups are
  unchanged.
- [ ] **`seed!(kp, state)`**: restore the whole fitted state of the `A`
  prior, not only its weights. For `rows` and `cols`: `weights`,
  `weights_cov`, `initialized` and every tree field (`centre`, `sd`,
  `root_centre`, `root`, `node_mean`, `node_cov`, `sds`, `corr`, `psi`,
  `lambda`/`rate`/`loglambda`, `unit_structure`). Also `m`, the `MNMeanBasis`
  state (`mean`, `cov`, `mu`, `tau`, `rate`, `lambda`, `loglambda`,
  `started`) and `latent_ridge`. Setting `initialized = true` alone skips
  `_initialize_prior!`, which leaves the empirical centres NaN, and the tree
  update then gives NaN. Test: a seeded `fit!` with `max_iter = 0`
  reproduces the saved prior.
- [ ] **Public `transform_latents!(lds, T)`** over `_apply_latent_gauge!`, for
  the gauge-invariance tests (and the aligned frame of §11).

## 7. Tests

- [~] **V0** (`test/LinearDynamicalSystems/MarginalInformation.jl`; the NLL
  and score parts done with S1, the HVP parts wait for S2): a small
  generic dense reference for `J`, `h`, `c` (from `prototype/lds.jl`). NLL
  against `loglikelihood` and the reference; score and HVP for every block,
  mixed blocks included, against ForwardDiff of the reference; trials of
  different length, `B0`, stripping `Δ`.
- [ ] **V1** (`test/Group/FitGroup.jl`): `fit_group` on synthetic Gaussian
  summaries against the brute-force restricted likelihood: `Ω = 0`, a large
  `Ω`, one outlying subject, covariates, an indefinite `I_s`, interval
  coverage, REML against ML, the cavity against an explicit refit without
  `s`. Exactly quadratic subjects: re-expanding reproduces the first pool to
  rounding.
- [ ] **V2** (`test/Group/MeanSummary.jl`): the PCG summary against a dense
  `F'ΠF − F'Π(K + Π)⁻¹ΠF` at `k ≤ 8`, and against a dense Laplace that
  includes the log-determinant term; unchanged under a random `T` applied with
  `transform_latents!` (with `Λ_D` carried); unchanged when `MNMeanBasis`'s `sd`
  or `tau` change at a fixed point. The given-prior variant goes with §6's
  tests.
- [ ] **V3** (a script in `docs/dev/group-priors/`, not CI): at `k = 8–16`,
  compare the summary conditional on `Ĥ` with a Laplace over
  `(A, H, b, B, Q)` on a gauge slice: the moment-gauge constraint, or `Q`'s
  scale held as the prototype held `Q = I`. Without a slice the joint density
  has no mode along `T = cI` (the `H` prior is not pushed forward), so the
  Laplace does not exist. Report the slice used. This sizes the one
  approximation of §3 that is not checked elsewhere.
- [ ] **V4** (a benchmark script, not CI): at `k = 256` on recovery-sized
  data (560 trials × 200 bins, the user's target size), where V2's dense
  checks are impossible:
  wall time and PCG iterations of `mean_summary`, and its score against
  central differences of the re-polished Laplace objective along a few `θ`
  directions.
- [~] **V5** (`test/KernelPrior/WeightInformation.jl`; the complete-data
  tier done with S6): the complete-data tier of
  `weight_summary` against a dense type-II likelihood at small `r`, `k`; the
  observed tier against ForwardDiff of a dense reference with `H` integrated
  by Laplace on the moment-gauge slice; a script reports the gap between the
  tiers. Also the emission-direction HVP against ForwardDiff.
- [ ] **V6** (a script, not CI): the rounds (`fit_group`, re-expansion, the
  refit prior) against HMC on the exact likelihood at `k = 3–8` with 30
  subjects, `H` integrated or sampled on V3's gauge slice. The main small-`k`
  check of dynameg's rounds.

## 8. Files

- `src/lds/marginal_information.jl`; `src/numerics/block_tridiagonal.jl`
  (`block_tridiagonal_factor_tangent!`, `selected_inverse_tangent!`);
  `src/stats/sufficient_statistics.jl` (`_tangent_td_stats!`);
- `src/stats/mean_information.jl` (`mean_design`, `mean_summary`);
- `src/group/fit_group.jl`, `src/group/calibrate.jl`, `src/group/types.jl`;
- `src/stats/weight_information.jl` (`weight_summary`), `src/stats/kernel_prior.jl`
  (given priors on scale–correlation weights);
- `src/stats/kernel_dynamics_prior.jl` (the given block, `seed!`);
- `src/lds/fit_kernel_LDS.jl` (`transform_latents!`);
- tests as in §7; `docs/src/api.md`.

## 9. Known approximations

- **The summary is conditional on `Ĥ`.** In the prototype (`C = ΦH`, a
  zero-mean prior on `H`, `Q` held at `I`, so only rotations were gauge),
  holding `H` overstated the information for `vec A` on the six informed
  directions by up to 38× at SNR 22 and 1439× at SNR 2.2. Most of that lies
  on near-null shear directions, which are gauge directions in SSD's model
  (`Q` free). On the coordinates orthogonal to every commutator, which are
  gauge-invariant and include `vec I` (the `m` direction), the overstatement
  was 1.0–1.3× at SNR 22 and 1.05–1.8× at SNR 2.2, and `m`'s variance
  1.3–1.5×. This comes from a re-analysis of the same Hessians during the plan
  review. So some overconfidence in `θ` is likely. V3 sizes it, and §5
  corrects it on real fits.
- **The summary is conditional on `w_s`, `R`, `[d D]`, `Λ_D`.** A refit re-estimates
  them under the group prior (dynameg's plan holds them fixed between
  re-expansions for that reason).
- **`ψ` is profiled, not integrated**, and the log-determinant's dependence
  on `θ` is dropped (§3).
- **The refit prior is a mean-field cavity** (§4).
- **Covariance weights** (§10): one-sided likelihoods for weakly seen
  parcels; the complete-data tier ignores the latents' uncertainty until the
  sliced observed tier measures it.

## 10. Other priors: covariance weights such as `H`'s parcel scales

The same three pieces (a subject summary, `fit_group`, a given prior in the
refit) serve any parameter that:

1. **means the same thing in every subject**: it is defined on shared anatomy
   (parcels, networks, the whole cortex), it is identified within each
   subject, and it is either gauge-invariant or fixed by a gauge convention
   that every pooled subject shares;
2. **has a summary**: a score and an information matrix of the subject's
   likelihood for it, with the block it governs integrated out and the
   subject's other hyperparameters profiled;
3. **can take a given prior** in SSD.

| parameter | shared meaning | summary | in SSD's refit |
|---|---|---|---|
| `A`'s mean coefficients `[m; β]` | gauge-invariant | §3 (mean parameters, `E_s` integrated) | §6 |
| weights of `A`'s prior (`U`, `V` per parcel) | gauge-invariant (kernels carried); one overall scale moves freely between `U` and `V`, so pool the centred row and column log-profiles and the overall log-scale of `V ⊗ U` | below with `Σ = V(w) ⊗ U(w)` (two-sided; the complete-data diagonalisation to work out) | given prior on sc weights |
| weights of `H`'s prior (parcel scales, correlation logits, spectral ranges) | fixed by the moment gauge and `k`, after the depth offset below | below, with `H` integrated | given prior on sc weights |
| weights of `B`'s prior | through `H`, like `A`'s | below (`I ⊗ P K P'`) | given prior |
| weights of `Q`'s and `R`'s kernel priors | `Q`: through `H`; `R`: source-space kernels | to derive: inverse-Wishart covariances, not Gaussian blocks | given prior |
| `vec A`, `vec H`, entries of `Q` or `B` | none: the subject's own latent frame | needs alignment (§11) | — |
| entries of `R`, `[d D]` | none: the subject's own sensors and components | — | — |

**`H`'s parcel scales.** `vec H ~ N(0, I_k ⊗ Σ(w))` is invariant under
rotations of the latents but not under other changes of scale, because the
prior is not pushed forward. So `w_H` is defined by the moment gauge (unit
centred latent second moment): `Σ(w) ≈ E[HH']/k`. Subjects pooled together
must share the gauge and `k` (the caller's pool groups fix both). That is not
yet enough. A parcel scale multiplies the subject's own depth profile
(`s_i² = θ_{b(i)} v_i`, `stats/kernel_scale_correlation.jl:5`), which comes
from that subject's whitened gain at its head position. So
`exp(w_{s,u}) = source variance / v̄_{s,u}`, and a head shift changes `v̄`
parcel by parcel. Pool the physical log-variance
`ω_{s,u} = w_{s,u} + log v̄_{s,u}` instead: a known per-subject offset `o_s`,
applied by shifting the centre by `o_s` and `r` by `I o_s`. Alternatively,
`log v̄_{s,u}` enters `X_s` as a per-parcel column, as the tree's
`group_mean_depth` regressor does.

**The summary of a covariance weight** is the type-II likelihood with the
governed block integrated. If the block's likelihood is Gaussian with
precision `K` about its maximum `Ĥ_ml`, then `Ĥ_ml ~ N(0, I⊗Σ(w) + K⁻¹)`, so

```
P        = Π_H − Π_H (K + Π_H)⁻¹ Π_H,      Π_H = I ⊗ Σ(w)⁻¹     (K never inverted)
score_i  = ½ (Ĥ' Π_H ∂ᵢΣ Π_H Ĥ − tr(P ∂ᵢΣ))      Ĥ = (K + Π_H)⁻¹ K Ĥ_ml, the posterior mean
info_ij  = ½ tr(P ∂ᵢΣ P ∂ⱼΣ)                    expected information of the marginal
```

with `∂ᵢΣ` short for `I ⊗ ∂Σ/∂wᵢ`, and `P Ĥ_ml = Π_H Ĥ`, so `Ĥ_ml` is never
needed. The natural parameters `(r, I)` follow as in §3, and `fit_group` takes
them unchanged. Two tiers:

- **Complete-data tier** (`weight_summary(...; tier=:complete)`): `K` is the
  precision `q(H)` has with the offset profiled, `K_c = Sxx_c ⊗ Φ'R⁻¹Φ`. `H`
  is then integrated exactly given the latent moments. At the moment gauge
  `Sxx_c = n I_k`, so the tier is the likelihood of `k` draws from
  `N(0, Σ(w) + (n Φ'R⁻¹Φ)⁻¹)`: exact and cheap. It differs from today's
  `fit_kernel_weights!` curvature (`k` draws from `N(0, Σ(w))`, `H` treated
  as observed) only where `Σ(w)` is of order `1/n` in whitened units (about
  1e-5 at the recovery size). So for these weights the main gaps are
  elsewhere: the latents' uncertainty (the observed tier), the profiling of
  the other weights, and the shape of the likelihood (below).
- **Observed tier** (`tier=:observed`): `K` from the emission-direction HVP of
  §2, profiled over `A`, `b`, `B`, `Q` and the initial state, **on the
  moment-gauge slice**: the `H`-block directions and the profiled nuisance
  are constrained so that the centred latent second moment stays `I`
  (`k(k+1)/2` constraints, as V3). Without the slice the profiled likelihood
  is flat along `H → H T⁻¹` for every invertible `T`. When `r ≤ k` that is
  every direction of `vec H`, so `K Ĥ_ml = 0` and the tier is meaningless. On
  the slice only rotations stay null, and the prior is invariant along them.
  When `r ≤ k` the tier informs `w` only through the signal covariance `HH'`.
  The traces come from Hutchinson probes and block PCG preconditioned by the
  complete-data tier. At `k = 256` the `H` block has `r·k` unknowns, so this
  tier is for small `k`: to measure the gap to the complete-data tier, with
  §5's calibration covering it at full size.
- **Profile the other weights.** Only some types are pooled; the rest
  (nuisance, global spectral weight and range, correlation and unit-kernel
  logits) keep their trees. Parcel scales trade off against them, so a pooled
  type's summary is the Schur complement over the non-pooled weights:
  `I_p = I_pp − I_po (I_oo + Λ_o)⁻¹ I_op`, and the score likewise, with `Λ_o`
  those weights' tree precision. The summary records which types were
  profiled.
- **Shape.** For well-seen parcels with `k = 256` columns the type-II
  likelihood in `log θ` is close to quadratic. For weakly seen parcels it is
  one-sided: as `w_u → −∞` the parcel's contribution vanishes and the
  likelihood plateaus. A quadratic there either invents curvature or drops
  the upper bound. So these summaries are re-expanded like §3's, and for
  parcels whose information falls below a floor the exact per-parcel profile
  (on a grid, from the complete-data tier) goes to the group step, which
  integrates those coordinates numerically. At least, they are flagged.

**The group model for `w_H`**: `ω_{s,u} = w̄_u + δ_s + ε_{s,u}`, with `w̄_u`
the group's parcel map (`γ`), a subject offset `δ_s` for true overall source
amplitude (a uniform change of gain or noise cancels in the whitened data and
in `v`), and a parcel deviation `ε`. `ε` keeps the across-parcel correlation
the model's tree specifies: `Ω = τ_δ² 11' + τ_0² I + Σ_k τ_k² K_k`, with the
tree's unit kernels `K_k` (distance, contralateral, Matérn, field) from
`unit_kernels`, or `τ_ε² I` for models without them. With several components
`τ` is updated by EM with `δ_s` as a latent per subject (each step closed
form) or by Fisher scoring on the `log τ`, under the `sd_prior`; V1 tests it.
Student-t subjects as in §4. For the pooled types the group parcel means
replace the within-subject tree's levels (root and network nesting); network
structure, if wanted, enters the group model as a component.

**In the refit**: a given dense prior (centre, precision) on a type's
unconstrained weights in `KernelPrior` for scale–correlation types (today
`prior_mean`/`prior_sd` work for `:flat` types only,
`stats/kernel_prior.jl:398`). `_kernel_map!` uses it in place of the tree's
prior, and `_update_tree!` skips given types.

## 11. Later

- Profiling the overall scale of `Σ_E` inside the summary, instead of
  conditioning on `w_s`.
- Other frames for `F`: a group parcel × parcel matrix seen through each
  subject's loading; all of `A` in a template-aligned frame (only for
  `k ≲` parcels + inputs, because a parcel anchor has that rank). These need
  `MetricLowRank` (prior-whitened Lanczos, Hutchinson and stochastic Lanczos
  quadrature).
- The dense `r·k` information for `H` beyond the HVPs of §2 and §10.
- The expected-Fisher operator (resource appendix A) for preconditioning or
  input design.
- Pooling the entries of `Q` and `B` (needs an aligned frame); their kernel
  weights are §10's.

## 12. Milestones

The two first blocks, `A`'s mean coefficients and `H`'s parcel scales, are
developed together on one core (the user's choice). Two tracks share S4:

- [x] S1. Exact NLL and score with the plug-in cache; `transform_latents!`;
  V0 for them. (2026-12-19: `information_cache`, `marginal_nll`,
  `marginal_score` (default `blocks`: every block the model has),
  `transform_latents!` (refuses a masked loading); tests against ForwardDiff
  of a dense reference in `test/LinearDynamicalSystems/MarginalInformation.jl`.)
- [ ] S2. Joint HVP over `(A, b, B, Q, x0, B0, P0)`; V0 for it; HVP timing at
  `k = 64` and 256.
- [ ] S3. `mean_design`, `mean_summary` (polish, block PCG, the objective
  value and `laplace_objective`); V2; V3; V4.
- [ ] S4. `fit_group` (one or several variance components, Student-t,
  REML), `calibrate_summaries`; V1.
- [ ] S5. The given block on `[m; β]` and `seed!`; V6.
- [x] S6. Covariance weights, complete-data tier (§10), independent of S1–S3:
  `weight_summary` with the offset profiled, profiling of the non-pooled
  weights, the depth offset, exact profiles for weakly seen parcels, a given
  prior on scale–correlation weights; the complete-data part of V5. First
  instance: `H`'s parcel scales. (2026-12-19: `weight_summary` (prior or
  fitted LDS), `weight_loglik`, `weight_profile`, `offset_summary`,
  `set_given_prior!`/`clear_given_prior!` for any type alone in its tree;
  tests in `test/KernelPrior/WeightInformation.jl`. The caller computes the
  depth offset and chooses which weak parcels get exact profiles; the summary
  returns the information's diagonal to decide.)
- [ ] S7. The observed tier on the moment-gauge slice, after S2: the
  emission-direction HVP and the rest of V5, to measure what S6's tier misses
  at small `k`.

**Cross-block information.** When both blocks are pooled, each summary is
conditional on the other block's fitted values: the `θ` summary on `Ĥ`
(through which `H`'s prior acts), the weight summary on the latent moments
(through which `A` acts). The two group models are fitted separately, so the
information between `θ` and `w_H` is neglected. V3 and V5 at small `k` can
measure it.

dynameg can use these only after they reach SSD's `dynameg` branch and its
Manifest is updated (dynameg's plan, step P). If that update changes what an
existing dynameg fit holds or means, dynameg bumps `CONSTRAINED_VERSION`.

## 13. Decisions log

- 2026-12-19: first plan. SSD stays single-fit; curvature by central
  differences. Superseded the same day.
- 2026-12-19: revised after the user's decisions and the prototype. The group
  solver moves into SSD (statistics here, scheduling in dynameg). Exact
  tangent HVPs replace central differences: about the same cost, but exact
  and with no step size. First target is `A` of kernel-emission fits, pooled
  through its anatomical mean coefficients `θ = [m; β]`, which are
  gauge-invariant, so no alignment and the gauge step stays on. Summaries are
  profiled over `b`, `B`, `Q` and the initial state. In the prototype,
  profiling `B` and `Q` lowered the information by a median 1.4–1.7×, 5–23×
  in the worst direction, and adding `m1`, `P1` doubled that at SNR 0.7.
  Refits take a mean-field cavity prior.
- 2026-12-19: after an adversarial review of the plan: REML with the joint
  expectations; SSD's `sd_prior` form for `τ`; the given prior is one joint
  block over `[m; β]`; `seed!` restores the whole prior state including
  `latent_ridge`; calibration scales both natural parameters and acts in both
  directions; corrected prototype numbers; `V3` on a gauge slice.
- 2026-12-19: the user chose `k = 256` for the first study, a group mean only,
  and simulations from a ground-truth LDS. Dense checks therefore stay at
  small `k` in the tests, and `fit_group` is tested mainly with an intercept
  (it still takes any design). Asked whether other priors can be pooled, for
  example `H`'s parcel scales: yes, for any hyperparameter on shared anatomy
  (§10). `H`'s weights are covariance parameters, summarised by the type-II
  likelihood with `H` integrated, and defined by the moment gauge and `k`.
- 2026-12-19: after a second review, of the other-priors section: the
  criteria add identifiability within a subject; `H`'s parcel scales are
  pooled as physical log-variances (the subject's depth profile is a known
  offset); the observed tier needs the moment-gauge slice; the complete-data
  tier differs from today's curvature only where `Σ ~ 1/n`; non-pooled weights
  are profiled; one-sided likelihoods of weakly seen parcels; `Ω` keeps the
  tree's unit kernels; summaries for `Q`'s and `R`'s inverse-Wishart priors are
  still to derive; the latent ridge is written `Λ_D`.
- 2026-12-19: the user's answers: both blocks (`A`'s mean coefficients and
  `H`'s parcel scales) developed together on one core (S6, the complete-data
  weight tier, runs beside S1–S3; S7, the observed tier, after S2); the
  target size is the recovery size, 560 trials × 200 bins.
- 2026-12-19: S1 and S6 implemented. The one E-step both need is
  `_estep_once`. `marginal_score`'s default is every block the model has
  (the spec's tuple named both `x0` and `B0`, which never coexist).
  `transform_latents!` refuses a masked loading: `C T⁻¹` leaves the mask and
  the state's kernel priors there are in latent coordinates. A given prior
  lives in a new `KernelPrior` field and replaces the type's tree prior
  wherever the weights' Gaussian is formed; that tree is then held.
