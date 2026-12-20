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
observed_information_mul(cache, vs)            # several directions, on threads
observed_information(cache; blocks)            # dense, one product per coordinate (checks)
```

The complete-data precision that preconditions §3's solves is internal to
`src/stats/mean_information.jl` (`_complete_precision`).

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
held and no `b`) to 1e-15. With S2, V0 checks every block and mixed directions
(`B0`, ragged trials, `R` blocks, one trial, `k = 1`) against ForwardDiff of a
dense reference, to about 1e-15. `Q` is parameterised by its symmetric
entries.

**Cost.** Measured at the recovery size on one core (`bench_information.jl`,
560 trials × 200 bins): one HVP is 0.72 E-steps at `k = 64` (0.45 s) and
1.09 at `k = 256` (6.6 s), plus a factorization once per cache (0.27 s and
2.5 s). The flop counts had predicted 1.2–1.4. The `k³T` part is shared by
the trials of one length. Threads take one direction each, BLAS on one
thread. Each product allocates its temporaries afresh (about 25 `k²L` numbers
per trial length and 16 `kNL` per 64-trial chunk, about 6 GB per product at
`k = 256`); no GC time was measured on one thread (§11).

**Accuracy.** The `Q` and `P0` parts multiply expected scatters by up to three
factors of `Q⁻¹` (`P0⁻¹`). Along a direction where `Q` is small they are small
differences of large terms, so their relative error grows like `eps · cond³`:
about 1e-6 at a condition number of 1e4 and of order one at 1e6 (review of
S2, against a BigFloat reference; the score's `Q` and `P0` blocks degrade
more slowly). The error is in these formulas, not in the E-step.
`observed_information` returns the products' asymmetry and the condition
numbers, and it and `mean_summary` warn above 1e4. Fits from `fit!` reached
condition numbers of a few hundred in the review; held or prior-driven `Q`, warm
starts and gauge transforms can go further. The disturbance-smoother form
removes the inverses (§11).

**Pitfalls**: the batched mean pass is off with `B0`; the Gaussian smoother
has no missing-data mask; symmetrise `Σ̇` as `Σ` is.

## 3. Subject summaries

New file `src/stats/mean_information.jl`.

```
(; F, names) = mean_design(kp::KernelMNPrior)   # d columns, names ["m"; coefficient names]
summary = mean_summary(cache, F, U, V; centre=θ̃, nuisance=nothing, polish=50,
                       em=10, gtol=1e-6, rtol=1e-6, maxiter=200) -> MeanSummary
mean_summary(lds, y; ux, ...)                    # F, U, V, θ̃ from the fit's KernelMNPrior
laplace_objective(cache, F, U, V, θ; ...)        # the polished objective at another θ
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
  objective, because the `Δ` terms move the moments. The Hessian can be
  indefinite away from the mode: in the prototype at SNR 0.28 its smallest
  eigenvalue was −100 against a largest of 8.4e3. As built (S3): up to `em`
  ECM steps (closed-form updates under the exact posterior, monotone, robust
  far from the mode), then trust-region Newton (Steihaug–Toint CG with the
  HVP, preconditioned by the complete-data precision; an ECM step stands in
  for a rejected step), up to `polish` steps, a cap. It stops at an interior
  step whose Newton decrement `√(gᵀH⁻¹g)` is below `gtol`, or whose predicted
  decrease is at round-off. The fits in V4 took 16–17 E-steps and about 50
  products. `diagnostics.status` says how it ended and `converged` whether
  the summary can be used (the polish converged and every solve column
  reached `rtol` without a breakdown); `mean_summary` warns otherwise.
- **Which blocks are profiled.** `nuisance` names them; `b` and `B` always
  are. The default holds `P0` (its flat-prior maximiser is singular with fewer
  trials than its `k(k+1)/2` entries, which every realistic fit has) and
  profiles `Q` and `x0`/`B0`, except that `Q` is held when the emission's
  rank is below `k`. **A latent the emission does not see leaves the
  objective without a mode in `Q`**: under the flat prior, the polish drives
  `Q`'s part on it to zero (review of S3; every case with `k > r` tried, and
  full-rank emissions with a column the loading's prior shrank). The polish
  stops when a profiled `Q` or `P0` heads for singularity (`status =
  :boundary`), and naming `:Q` for an emission of rank below `k` is an
  error. This matters for the first study: at `k = 256` the recovery
  emissions have `r = 102`, so `C = ΦĤ` has rank 102 and `Q` is held, and the
  summaries are conditional on `Q̂`. Profiling `B` and `Q` lowered the
  information by a median 1.4–1.7× in the prototype (at `k ≤ r`). **Decided
  (the user, 2026-12-20): `Q` is held when `k` exceeds the emission's rank**,
  which is what the default does; the calibration (§5) measures what that
  leaves. The alternatives were a weak proper prior on `Q` (and `x0`)
  centred at the fit, profiling `Q` only where the likelihood has curvature,
  or `k ≤ r` for pooled studies. The first two were compared on dense
  references with `H` integrated (`q_prior_comparison.jl`, five cases at
  `k = 5, 6`, `r = 4`; `Λ_D` and `P0` held and `Q = I` in the reference).
  Holding `Q` overstates the information in every case: its largest
  eigenvalue against the reference is 1.02 to 1.32, and a coefficient's
  variance is understated by 0 to 23 %. An inverse-Wishart prior on `Q`
  centred at the fit, worth 1 % of the transitions, gives 1.00 to 1.13 at the
  top but as little as 0.74 at the bottom (`k = 6`: variances overstated by
  up to 24 %). At 10 % it is between the two, and at 100 % it is holding `Q`.
  So the prior trades a bounded bias of known sign for one whose size and
  sign depend on its strength.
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
  **Holding `R̂` is not safe** (2026-12-20, `rounds_expansion.jl`,
  `rounds_calibration.jl`; `k = 4`, fixed basis, 24 subjects, 3 to 4 seeds).
  The split between `R` on the emission's columns and `Q` is weakly
  identified: EM creeps along it for thousands of iterations, and the spread
  of that block of `R̂` between subjects grows from 0.03 at 40 iterations to
  0.09 at 2480 (truth 0.5). Summaries of fits run for 480 iterations instead
  of 40 give a pool with `τ` 10 to 40 % higher and subject estimates much
  further from the truth (RMSE 0.040 to 0.050 against 0.032 to 0.035), while
  summaries with `R` and `P0` at their true values are the best (0.030 to
  0.033). A summary's centre and its `U`, `V` matter little (`γ` moves by
  0.02 to 0.06 of a standard error). The split-half calibration sees it
  (`κ` about 1 at 40 iterations, 1.9 to 2.8 at 480) and brings `τ` back
  towards the truth, but cannot repair the subject estimates (0.042 to
  0.045). **Decided (the user, 2026-12-20): profile `R`.** Built the same
  day: `information_cache(...; noise=true)` makes `R` a block of the score
  and of the Hessian-vector product (its free entries under `R_diagonal` and
  `R_blocks`; tested against ForwardDiff), and `mean_summary` profiles it by
  default. What was found on the way:
  - Under a flat prior the objective often has no mode in `R`: as in factor
    analysis the likelihood gives all of a direction's variance to the
    states, and `R` goes singular (every small test case tried). `R`
    therefore has a prior of `noise_strength` pseudo-observations per
    observation with scatter `noise_centre` (default 1 %, centred at the
    cache's `R`); 1 % kept `R` interior in every case.
  - With the same inputs, the summaries of a 40-iteration and a 480-iteration
    fit agree to 1e-11: the summary no longer inherits the fit's `R̂`.
  - `rounds_noise.jl` (3 seeds): between 40 and 480 fit iterations `γ` moves
    by 0.7 to 1.4 standard errors with `R` held, 0.2 to 1.0 profiled under the
    default prior, and 0.1 to 0.2 with the prior centred at the true `R` at
    10 %. The dependence left under the default comes through the prior's
    centre, `P0` and the prior weights `U`, `V`, which still differ between
    the fits.
  - Profiling is honest, not more accurate: the information falls by about a
    third, and the subjects' own estimates get noisier, because the split is
    weakly identified. The group's posterior means are further from the truth
    than with `R` held at a short fit's value (0.041 to 0.045 against 0.032 to
    0.034), and about as far as with a long fit's. A noise covariance known
    from elsewhere restores it (0.033 to 0.037 at 10 %). So the caller should
    give a measured noise covariance as `noise_centre` (the identity for
    whitened data) with a strength that reflects how well it is known.
  - In `rounds_small.jl` the second pool now moves `γ` by 0.12 of a standard
    error (0.49 before). The best subject estimates there are the refits'
    posterior means (0.035), better than the group solver's own (0.042): a
    subject's estimate should be read from its refit.
  - Cost: about twice the Hessian products per summary (about 210 against
    120 at `k = 4`), and a `p × p` block per product.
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
- **Cost** (V4, `bench_mean_summary.jl`): at `k ≤ 64` (fixed basis, `x0` and
  `P0` held) a summary took 16–17 E-steps and 36–54 products in the polish,
  and 22–30 CG iterations per column in the solve. With the products'
  measured times at the recovery size, at `k = 256` and `d = 35`: the polish
  about 8 min (serial: one direction at a time), the solve 1.8 h on one core,
  about 7 min on 16 threads (one column per thread, assuming linear scaling).
  So about 15 min a subject on 16 threads. The counts come from small models
  and may differ at `k = 256` with a learned loading. Audvis-sized data
  (187 × 71) is about 5–7× cheaper.

## 4. The group solver

New folder `src/group/`:
`fit_group(summaries, X; components, df=4, sd_prior, reml=true, info_scale=nothing) -> GroupPosterior`.

As built (2026-12-20; `fit_group`'s docstring has every keyword): a summary
is a `MeanSummary`, a `WeightSummary` or a named tuple
`(; names, natural, information)`. With `Ω/λ_s = L_s L_s'` and
`θ_s = X_s γ + L_s z`, each subject's terms come from
`G_s = I + L_s' I_s L_s`, so neither `I_s` nor `Ω` is inverted: a singular
information and a variance at zero are both allowed. The objective is the
log of the restricted marginal likelihood of the summaries with the `τ`
prior; for finite `df` it is a lower bound (the posterior of `θ_s` and `λ_s`
is factorised; about 0.08 nats a subject below the exact value in a test at
`df = 3`, 0.12 at `df = 4` in the review). Each EM step updates the scales
first and then the variances at the new scales (updated together, the two
can lower the objective). EM moves a small variance by steps in proportion
to the variance itself, so near zero it neither leaves nor arrives: between
runs of EM, each variance is searched along its own axis (Brent, down to a
floor). `γ`'s covariance is conditional on the fitted variances and scales.
A review of the first version (2026-12-20) found and these fixed: the
calibration scaling moved every subject's estimate by `√κ`; variances stuck
at the floor with an interior optimum; `calibrate_summaries` biased when one
half alone misses a direction; refit priors lost to a covariate's units.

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
summaries are calibrated). `fit_group(...; info_scale = κ)` scales the
information, `I_s → S I_s S` with `S = blockdiag(κ_g^{−½})`, and sets
`r_s → S I_s S I_s⁺ r_s`, which keeps each subject's implied estimate where
it was. A direction that only one half misses is integrated out of the other
half's estimate (its marginal, `I⁺`), not set to zero. **Apply only a `κ` above 1**
(2026-12-20): the halves share the subject's `E_s`, which the summary
integrates, so their estimates agree by more than the information says
(`κ` of 0.1 to 0.5 on dynameg's simulated subjects) and a `κ` below 1 must
not sharpen the summaries. The sentence below, that it applies `κ < 1` too,
is withdrawn. It applies `κ < 1` as well as `κ > 1`. Half the data overstates the
full-data error from `Ĥ` and from non-quadratic likelihoods, so the per-trial
sandwich from `marginal_score(...; per_trial=true)` is reported beside it as a
cross-check.

## 6. Priors and state for a refit

- [x] **A given prior on `θ = [m; β]`**, one dense block: a `d`-vector centre
  and `d × d` precision over `m` and the given coefficients jointly (the
  cavity's cross-terms couple them). Under it, `m` becomes coefficient 0 of a
  joint Gaussian `q(m, β)`: append the column `vec I` to the GLS system, with
  `g0`, `h0` and `g0β` as its Gram row and right-hand side. Without a given
  block, the flat-prior MAP for `m` and the pooled groups are unchanged.
  (2026-12-20: `set_given_prior!(kp::KernelMNPrior, centre, precision; names)`
  and `clear_given_prior!`. The block covers all of `θ`, not a subset: the
  basis's own groups, `μ`, `τ` and scales are then unused. `m`'s variance and
  its covariance with `β` (`m_var`, `m_cov`) enter the row and column moments,
  the bound and the loading polish's gradient. Tests in
  `test/KernelPrior/GivenMeanPrior.jl`.)
- [x] **`seed!(kp, state)`** (2026-12-20, with `prior_state(kp)`; `q(A)` is
  and the smoother's excess are part of the state, so a seeded fit goes on
  bit for bit as the saved object would; a state that does not fit is
  refused and changes nothing. Reviewed: the first bound of a refit was
  `-Inf` while `m` was still a point, fixed. Not carried: the state of
  priors on `Q`, `B` or the loading, which the caller restores its own way): restore the whole fitted state of the `A`
  prior, not only its weights. For `rows` and `cols`: `weights`,
  `weights_cov`, `initialized` and every tree field (`centre`, `sd`,
  `root_centre`, `root`, `node_mean`, `node_cov`, `sds`, `corr`, `psi`,
  `lambda`/`rate`/`loglambda`, `unit_structure`). Also `m`, the `MNMeanBasis`
  state (`mean`, `cov`, `mu`, `tau`, `rate`, `lambda`, `loglambda`,
  `started`) and `latent_ridge`. Setting `initialized = true` alone skips
  `_initialize_prior!`, which leaves the empirical centres NaN, and the tree
  update then gives NaN. Test: a seeded `fit!` with `max_iter = 0`
  reproduces the saved prior.
- [x] **Public `transform_latents!(lds, T)`** (S1) over `_apply_latent_gauge!`, for
  the gauge-invariance tests (and the aligned frame of §11).

## 7. Tests

- [x] **V0** (`test/LinearDynamicalSystems/MarginalInformation.jl` for the
  NLL and score, with S1; `ObservedInformation.jl` for the HVP, with S2): a small
  generic dense reference for `J`, `h`, `c` (from `prototype/lds.jl`). NLL
  against `loglikelihood` and the reference; score and HVP for every block,
  mixed blocks included, against ForwardDiff of the reference; trials of
  different length, `B0`, stripping `Δ`. With S2's review: `Q` and `P0` at a
  condition number of 2e4 against the reference, with the warning.
- [x] **V1** (`test/Group/FitGroup.jl`): `fit_group` on synthetic Gaussian
  summaries against the brute-force restricted likelihood: `Ω = 0`, a large
  `Ω`, one outlying subject, covariates, an indefinite `I_s`, interval
  coverage, REML against ML, the cavity against an explicit refit without
  `s`. Exactly quadratic subjects: re-expanding reproduces the first pool to
  rounding.
- [~] **V2** (`test/LinearDynamicalSystems/MeanInformation.jl`): the PCG summary against a dense
  `F'ΠF − F'Π(K + Π)⁻¹ΠF` at `k ≤ 8`, and against a dense Laplace that
  includes the log-determinant term; unchanged under a random `T` applied with
  `transform_latents!` (with `Λ_D` carried); unchanged when `MNMeanBasis`'s `sd`
  or `tau` change at a fixed point. The given-prior variant goes with §6's
  tests. (2026-12-20: done at `k = 3` against ForwardDiff's Schur complement,
  every block profiled and with `x0`, `P0` held; the gauge test with a learned
  loading at `latent_scale = 0`; `sd` and `tau`; the trust ratio of
  `laplace_objective`; convergence, held blocks, ECM steps and latents the
  emission does not see. Open: the dense Laplace with the log-determinant
  term, and the gauge test with `Λ_D > 0` carried.)
- [x] **V3** (a script in `docs/dev/group-priors/`, not CI): at `k = 8–16`,
  compare the summary conditional on `Ĥ` with a Laplace over
  `(A, H, b, B, Q)` on a gauge slice: the moment-gauge constraint, or `Q`'s
  scale held as the prototype held `Q = I`. Without a slice the joint density
  has no mode along `T = cI` (the `H` prior is not pushed forward), so the
  Laplace does not exist. Report the slice used. This sizes the one
  approximation of §3 that is not checked elsewhere. (2026-12-20,
  `v3_conditional_H.jl`, at `k = 2, 3` with `r = 4` on the slice `Q = I`: see
  §9. `mean_summary` with `Q` held matches the dense conditional Laplace at
  `Ĥ` to 5e-10. The fit whose loading prior shrank a latent (k = 3, seed 2,
  SNR 1) has no mode and is skipped. Larger `k` needs the dense Newton over
  `H`, beyond what the script affords.)
- [~] **V4** (a benchmark script, not CI): at `k = 256` on recovery-sized
  data (560 trials × 200 bins, the user's target size), where V2's dense
  checks are impossible:
  wall time and PCG iterations of `mean_summary`, and its score against
  central differences of the re-polished Laplace objective along a few `θ`
  directions. (2026-12-20: `bench_mean_summary.jl` at `k ≤ 64` and 50 bins,
  extrapolated with the products' measured times (§3, Cost). Open: a run at
  `k = 256` on recovery-sized data, and the central differences there; the
  tests check the trust ratio at `k = 3`.)
- [~] **V5** (`test/KernelPrior/WeightInformation.jl`; the complete-data
  tier done with S6): the complete-data tier of
  `weight_summary` against a dense type-II likelihood at small `r`, `k`; the
  observed tier against ForwardDiff of a dense reference with `H` integrated
  by Laplace on the moment-gauge slice; a script reports the gap between the
  tiers. Also the emission-direction HVP against ForwardDiff.
- [ ] **V6** (a script, not CI): the rounds (`fit_group`, re-expansion, the
  refit prior) against HMC on the exact likelihood at `k = 3–8` with 30
  subjects, `H` integrated or sampled on V3's gauge slice. The main small-`k`
  check of dynameg's rounds. (2026-12-20: `rounds_small.jl` runs the rounds
  end to end without the HMC reference: 24 subjects from a ground-truth LDS
  at `k = 4`, fits, `mean_summary`, `fit_group`, refits under
  `set_given_prior!` from `seed!`, and a second pool. One seed
  (`rounds_small.txt`): `γ` within 2 standard errors of the truth on all five
  coefficients, both `τ` inside their intervals, the group's posterior means
  closer to the truth than the independent fits' (RMSE 0.034 against 0.037).
  The second pool moves `γ` by up to 0.5 of a standard error and lowers both
  `τ` by about 6 %, and its posterior means are no better (0.036): how much
  a summary depends on its expansion point is the open question for the
  rounds.)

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

- **The summary is conditional on `Ĥ`.** V3 (on the slice `Q = I`, `k = 2, 3`,
  `r = 4`): holding `H` overstates the information about `θ` by at most 1.03×
  (in the worst direction) at a signal-to-noise ratio per channel of 0.9–1.4,
  and by 1.12–1.13× at `k = 3` and 1.8× at `k = 2` at 0.17–0.4; the variance
  ratio per coefficient is at most 1.8×. Earlier, in the prototype (`C = ΦH`, a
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
- **`P0` is held, and `Q` too when `k` exceeds the emission's rank** (§3): the
  summary is then conditional on them, so more confident than a profiled one.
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
- The `Q` and `P0` parts of the score and the HVP in disturbance-smoother form
  (de Jong 1989; Koopman & Shephard 1992): `∇_Q ℓ = ½ Σ_t (r_t r_t' − N_t)`,
  `∇_P0 ℓ = ½ Σ_n (r_0 r_0' − N_0)`, with tangents from the backward
  information recursion, so no `Q⁻¹` or `P0⁻¹` multiplies a difference of
  second moments (§2, Accuracy).
- Per-task workspaces for the HVP (the products, symmetrising in place, chunk
  buffers reused across steps, buckets and directions), if a 16-thread
  profile of `mean_summary` shows GC time.

## 12. Milestones

The two first blocks, `A`'s mean coefficients and `H`'s parcel scales, are
developed together on one core (the user's choice). Two tracks share S4:

- [x] S1. Exact NLL and score with the plug-in cache; `transform_latents!`;
  V0 for them. (2026-12-19: `information_cache`, `marginal_nll`,
  `marginal_score` (default `blocks`: every block the model has),
  `transform_latents!` (refuses a masked loading); tests against ForwardDiff
  of a dense reference in `test/LinearDynamicalSystems/MarginalInformation.jl`.)
- [x] S2. Joint HVP over `(A, b, B, Q, x0, B0, P0)`; V0 for it; HVP timing at
  `k = 64` and 256. (2026-12-20: `observed_information_mul` (one direction,
  in place, or several on threads), `observed_information` (dense, with its
  asymmetry and the condition numbers of `Q` and `P0`); tests in
  `test/LinearDynamicalSystems/ObservedInformation.jl`; `bench_information.jl`.)
- [x] S7a. The emission's noise covariance as a parameter (2026-12-20):
  `information_cache(...; noise=true)`, the `R` block of `marginal_score`,
  `observed_information_mul` and `observed_information`, and `mean_summary`'s
  profiling of `R` under its prior (§3).
- [~] S3. `mean_design`, `mean_summary` (polish, block PCG, the objective
  value and `laplace_objective`); V2; V3; V4. (2026-12-20: built and tested;
  V3 done, V2 and V4 in part (§7). `Q` is held when `k` exceeds the
  emission's rank (§3).)
- [x] S4. `fit_group` (one or several variance components, Student-t,
  REML), `calibrate_summaries`; V1. (2026-12-20: `src/group/`, with
  `group_contrast`; tests in `test/Group/FitGroup.jl`. Not built: the
  per-trial sandwich beside the calibration, and the re-expansion check,
  which belongs to V6's rounds.)
- [~] S5. The given block on `[m; β]` and `seed!`; V6. (2026-12-20: the
  given block, `prior_state` and `seed!` built and tested; V6, the rounds,
  is open.)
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
- 2026-12-20: S2 and S3 implemented, then reviewed. The polish is ECM steps,
  then trust-region Newton, stopping on the Newton decrement, with a status
  and a `converged` flag; the information's solve flags breakdowns. `P0` is
  held by default (its flat-prior maximiser is singular with realistic trial
  counts). The review found that a latent the emission does not see leaves the
  objective without a mode in `Q`: `Q` is held by default when the emission's
  rank is below `k`, naming it then is an error, and the polish stops when a
  profiled `Q` or `P0` heads for singularity. At the first study's `k = 256`
  with `r = 102` this holds `Q`; left to the user (§3). The `Q` and `P0` blocks
  of the information lose accuracy as `eps · cond³`: warned above 1e4, the
  disturbance-smoother form later (§11). V3 measured holding `Ĥ` (§9).
- 2026-12-20: holding `Q` compared with a weak prior on `Q` at `k > r`
  (`q_prior_comparison.jl`, §3). Holding `Q` overstates the information by up
  to 1.32× on the worst direction; the prior's result depends on its
  strength and can understate it by as much. Recommended to the user: hold
  `Q` in the first study and let V5's calibration measure what is left. Not
  yet decided.
- 2026-12-20: the user chose to hold `Q` when `k` exceeds the emission's rank
  (the default as built).
- 2026-12-20: S4 built: `fit_group`, `group_contrast`, `calibrate_summaries`
  (§4, §5), tested against a brute-force restricted likelihood (V1).
- 2026-12-20: S5's given prior on `[m; β]` covers every coefficient jointly
  (not a subset), and replaces the basis's own priors while set.
- 2026-12-20: `fit_group` reviewed and fixed (§4); the rounds run end to end
  at small size (`rounds_small.jl`, §7 V6).
- 2026-12-20: the second pool of `rounds_small.jl` moved because the refits
  moved `R̂`, which the summaries hold; a summary's centre and prior weights
  matter little. Holding a subject's fitted `R` makes the pool depend on how
  long the fits ran (§3). Profiling `R` is recommended; not yet decided.
- 2026-12-20: the user chose to profile `R`. Built with a weak prior on `R`,
  which profiling needs to be well posed (§3). Open: the default strength and
  centre for real data; whether `Q` wants the same when it is profiled.
- 2026-12-20: the user chose a noise prior of 10 % of the observations
  (`noise_strength = 0.1`, now the default), centred by the caller at the
  measured noise covariance.
