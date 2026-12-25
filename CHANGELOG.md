# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **A changepoint LDS**: `changepoint_lds(emission, state_models; hazard, jump)`
  builds a `ChangepointLDS`. Every trial starts in regime 1 and changes at most
  once, to one of the other regimes, where it stays. The regimes share the emission
  and the initial state.
  - The likelihood is exact, at the cost of about `K` Kalman smoothers. `fit!` is
    EM without random draws or a variational bound: its objective never falls
    (except with `shrink`, or with kernel priors on both the loading and the dynamics),
    and its result does not depend on the number of threads. `smooth` returns the
    posterior of each trial's change.
  - The prior over the change is a logistic hazard per bin (`ChangepointHazard`), or
    the first passage of a diffusion to a bound (`ChangepointDiffusion`), whose time
    is inverse Gaussian. With several regimes the diffusions race. The probabilities of
    the bins sum to one also for diffusions that arrive within a small part of a bin.
    Either prior takes inputs `uz` that differ from trial to trial; a diffusion's inputs
    set its drift.
  - `branch` names the regime to which a trial can change, when it is known. `onset` is
    the first bin from which a trial can change and `until` the last, for each trial or
    one for all; `fit!` takes those of held-out trials as `onset_test` and `until_test`.
  - `fit!(...; shrink=(; within, inputs))` pulls the regimes' dynamics towards each
    other in every M-step, and their input weights more strongly, when the data do not
    determine each regime's own. With kernel priors on the dynamics, such a fit charges
    every regime's transitions for the parameters' uncertainty as one LDS's would be, so
    that a regime with few transitions does not die out for that reason. In the update of
    hyperparameters that the regimes share, each counts by its share of the transitions.
    A warning says when an M-step's common input weights did not converge.
  - The state is continuous at the change by default. With a `ChangepointJump` it is
    displaced (`:kick`) or drawn anew (`:reset`).
  - The shared emission may be a constrained or kernel-prior one, and the regimes'
    dynamics may then have the kernel priors of `shared_emission_slds`. That fit is
    variational EM with that model's M-step. The sum over the changes is still exact,
    `loglikelihood` is the exact likelihood at the posterior means, and
    `callback(model, iter)` runs at every scored iterate.

- **A mixture of LDSs**: `mixture_lds(emission, state_models; weights, tied_params)`
  builds a `MixtureLDS`. Every trial belongs to one of `K` states for its whole
  duration, and inputs `uz`, one vector per trial, can change the odds
  (`MixtureWeights`).
  - The likelihood is exact, a sum of `K` Kalman likelihoods. `fit!` is EM without
    random draws or a variational bound: its objective never falls (with the same
    exceptions, and that of the step after given `responsibilities`), and its result does
    not depend on the number of threads. `smooth` returns the posterior of every trial's
    state, and of its latents under each state and averaged over them.
  - The states can share any subset of `x0`, `P0`, `A`, `b`, `B`, `Q`, `C`, `d`, `D` and
    `R`. A tied parameter is equal in every state to the last bit, and its prior is
    counted once.
  - `fit!` takes `responsibilities` that replace the posterior of the states in the first
    M-step, and refuses states that start alike. `state` gives the states of trials where
    they are known.
  - Emissions can be constrained or kernel-prior ones, shared by the states or one for
    each, and the dynamics can have kernel priors. `shrink` pulls the states' dynamics
    towards each other as it does a changepoint model's.
  - `reorder_states!` renumbers the states.
- **Aliases in `tied_params`**: `:observation`, `:dynamics` and `:initial` stand for every
  parameter of a part of the model, and `:B0` for `:x0`, whose regression on the
  initial-state inputs it is.
- Tying `:B` alone across an SLDS's regimes, with a `Q` for each, no longer forms a system
  of all of `B`'s entries, so it is possible with hundreds of latents and inputs.

- **A switching LDS with a shared constrained or kernel-prior emission, and
  kernel priors on each regime's dynamics**: `shared_emission_slds(emission,
  state_models; A, πₖ)` builds an `SLDS` whose regimes hold one
  `ConstrainedGaussianObservationModel`, `KernelGaussianObservationModel` or
  `ConstrainedKernelGaussianObservationModel` (one loading, `q(H)`, set of
  weights and `R`); only the dynamics switch. Each regime's `GaussianStateModel`
  may carry a `KernelIWPrior` on `Q`, a `KernelMNPrior` on `A` (with its
  `MNMeanBasis`) and a `KernelInputPrior` on `B`, each with its own posterior.
  Regimes whose priors hold the same `KernelPrior` object share its weights and
  trees, fitted to their posterior moments pooled; distinct objects are
  independent (`regime_priors(prior, K; shared)` makes either; regimes sharing
  both of `A`'s kernel priors share its mean and one `q(β)`). `fit!` is the
  SLDS's variational Laplace EM with the kernel LDS's start (`start_rounds`),
  M-step, `callback(model, iter)` and one gauge step for every regime; each
  regime's log-density in the discrete update is its expectation under the
  parameters' posteriors (`q(A_k)`, `q(B_k)`, `q(Q_k)`, `q(H)`). `smooth`,
  `elbo` and held-out scoring work as for any `SLDS`; `loglikelihood` is the
  plug-in data-only bound at the posterior means. `kernel_weights`,
  `kernel_unit_steps`, `dynamics_posterior`, `input_posterior`,
  `mean_coefficients` and `emission_posterior` take the `SLDS`, and
  `kernel_priors(slds)` lists every distinct `KernelPrior` with the regimes
  holding it. With one regime the fit is the kernel LDS's. Not with
  `depends_on`, boundary factors, inverse-LQR states, a per-regime structured
  emission, the affine `gauge_*` options or `tied_params` that tie the
  dynamics.

- **A nuisance block's dynamics fitted under a prior**: `NuisanceDynamicsPrior`
  and `NuisanceLDS(...; noise_prior, dynamics_prior)`. The block's `A` and `b`
  are fitted with its `Q` under a matrix-normal inverse-Wishart prior centred
  on given values, the reference recording's regressor moment and a count
  making that recording pseudo-data. The joint posterior mode given `q(z)`;
  the bound gains the prior's log density and does not decrease.
- **A nuisance block's noise fitted under a prior**: `NuisanceNoisePrior`
  and `NuisanceLDS(...; noise_prior)`. The block's process noise, initial mean
  and initial covariance are fitted to the data under priors centred on given
  values (the estimates from the recording without the signal) with that
  recording's weight in pseudo-transitions and pseudo-trials; the loading, the
  dynamics and the offset stay held. Closed-form posterior modes given `q(z)`;
  the bound gains the priors' log densities and does not decrease.
- **A held nuisance block beside a Gaussian LDS**: `NuisanceBlock` (a loading,
  dynamics and process noise fitted beforehand, for example to an empty-room
  recording) and `NuisanceLDS(lds, block)`, the model `y = C x + C_n z + d + v`
  with block-diagonal dynamics. `fit!` runs the smoother of the joint model of
  `[x; z]` and `lds`'s own M-step on the sufficient statistics of `y − C_n z`,
  so a constrained or kernel-prior emission, priors on `Q`, `A` and `B`, held
  parameters and the gauge step work as they do without the block; the block is
  never written. `fit_scale` fits one scale on the block's process noise,
  `fit_cross` a cross block of the process-noise covariance (off by default),
  and `nuisance_cross` reports that block's score statistic. `smooth` returns
  the two blocks' latents and the nuisance's part of the observations;
  `joint_model` the Gaussian LDS of the stacked latents.
- **A block-diagonal observation noise**: `R_blocks` (index vectors
  partitioning the observations) on `GaussianObservationModel` and on the
  constrained and kernel-prior Gaussian emissions, beside `R_diagonal`. The `R`
  M-step keeps the within-block entries of the unconstrained update (or of the
  `IWPrior` MAP), the exact maximiser once the entries between blocks are
  zero, so EM stays monotone. It is the model of a `CompositeObservationModel`
  with one Gaussian member per block (the two take the same EM steps), with one
  loading for every block where the emission is constrained (`C = Φ H`). The
  starting `R` must be zero between blocks. Not with `R_diagonal`, a
  `KernelIWPrior` on `R` or `depends_on`; the spline emission has no
  `R_blocks`.
- **Gaussian emissions with a constrained loading, a kernel prior on it, or
  both.** `ConstrainedGaussianObservationModel` (`C = basis * H`, `H` free),
  `KernelGaussianObservationModel` (the columns of `C` drawn from a
  `KernelPrior`) and `ConstrainedKernelGaussianObservationModel` (the columns
  of `H`). A `KernelPrior` is a zero-mean Gaussian whose covariance is a
  weighted sum of `Kernel`s, optionally with a `ScaleCorrelation` structure
  (scales and stick-broken correlations), and a hyperprior on the weights by
  `type`: `:flat`, `:hierarchical` or `:nested`, with weakly informative
  hyperpriors on the fitted levels and optional correlation between types.

  `fit!` is variational Laplace EM: an exact Gaussian posterior of the loading,
  the existing smoother with the loading's uncertainty in the emission
  precision, the weights' MAP and Laplace covariance, and the hyperprior
  updated from it. The emission's `gauge` field chooses between the gauge that
  maximises the bound (a parameter-expansion step, the default), a unit second
  moment of the latents, and no step. `fit_kernel_weights!`, `kernel_weights`,
  `kernel_covariance` and `kernel_evidence` fit and inspect a `KernelPrior` on
  its own. Needs a `GaussianStateModel`; not available in an `SLDS`, a
  composite emission, or with `depends_on`.

  The weights' fit stops at a relative decrease of `f_reltol` (default `1e-8`,
  scipy's `ftol` as in dynameg) as well as at `g_tol`, computes each line-search
  point's value and gradient together, and builds a scale–correlation
  covariance and gradient from the kernels' images side by side (one `syrk` and
  one `gemm` rather than a call per kernel). With BLAS on one thread and Julia
  on several, those calls and the Laplace covariance are split over Julia's
  threads. A precompile workload (PrecompileTools, a new dependency) caches
  the kernel-prior fit's methods in the package image, so that a fresh Julia
  process does not compile them before its first fit.

  `KernelPrior(...; unit_structure)` adds group-level structure across the
  units of a fitted type (or correlated set): unit kernels on their covariance,
  `Cov = K_w ⊗ Ω` with `K_w = w₀ I + Σ_k w_k K_k` (softmax weights with a
  Gaussian prior on their logits, each kernel's width chosen from a grid), and
  covariates on their mean with fitted slopes. Units match by name. Without it
  the prior and its fits are unchanged.

- **Kernel priors on the noise covariances: `KernelIWPrior`.** An
  inverse-Wishart prior on `Q` (of a `GaussianStateModel`) or `R` (of a Gaussian
  or kernel-prior emission) whose mean is a `KernelPrior`'s covariance, with the
  weights fitted. The covariance becomes a latent variable with the variational
  posterior `IW(ν + N, Ψ + S)`; the model holds `E[Σ⁻¹]⁻¹`, so the smoother is
  unchanged, and the bound gains the expected log-determinant and the prior's
  terms. The weights' objective is a new inverse-Wishart target beside the
  Gaussian-draws one. `GaussianObservationModel(; C_fixed=true)` holds `C`
  while `d` and `D` are fitted, for latents in a fixed basis's coordinates
  (needed for an anatomical prior on `Q`). Not in an `SLDS`, a composite
  emission or with `depends_on`.

  With a learned loading (`ConstrainedGaussianObservationModel`, no prior on
  `H`), a `Q` prior's kernels are given in the basis's coordinates and projected
  onto the latents through `H`: `projection=:noise_weighted` (default,
  `(H'Z⁻¹H)⁻¹`) or `:euclidean` (`H⁺ZH⁺'`). The projection moves with the
  latents, so no choice of coordinates is needed; `H` takes its closed form and
  then up to `loading_iters` gradient steps on the bound with the prior's term.
  `dof` defaults to the covariance's dimension plus two.

- **A kernel prior on the transition matrix: `KernelMNPrior`.** A matrix-normal
  prior `A ~ MN(m I, U, V)` whose row (receiver) and column (sender) covariances
  are `KernelPrior` covariances, with `m` and the weights fitted: a coupling's
  spread factors into a receiver's and a sender's gain. `A` becomes a latent
  variable with an exact Gaussian `q(A)` (given `E[Q⁻¹]` and the point `b`, `B`);
  the smoother gets `E[A'Q⁻¹A]` (the uncertainty adds `Δ_A` to every state with a
  successor), `Q`'s scatter gets `A`'s spread, and the bound `E log p(A) + H[q(A)]`.
  With a fixed basis the kernels are in the latents' coordinates; with a
  learned loading they are projected through `H` (rows like `Q`, columns by the
  sandwich `H'ZH`) and the loading's polish includes them. Combines with the
  `Q` and `R` priors; not with an `AB_prior`, a kernel prior on `H` or a free
  `C`. `dynamics_posterior` returns `q(A)`.

  A `ScaleCorrelation` family can instead be one dense kernel shared by its
  units, each unit with its own stick-broken weight:
  `SSD.SharedCorrelationFamily(blocks; type, names, groups, units, label)` (not
  exported), for a kernel that crosses the units' borders, such as a surface
  Matérn kernel with a weight per parcel. A block is a `(cols, owner, M)` tuple
  (columns of the gain, the unit of each, their dense correlation `M`); a
  unit's part of the correlation matrix is `D^½ M D^½ − D` with
  `D = diag(ρ_unit)`. Units are nested among the other families like any
  kernel (earlier families enclose them, later kernels sit inside one unit),
  and their weights take the same trees, joint structure and unit kernels. The
  `n_h² r` product `M E` of each block is computed once for the covariance and
  the gradient at the same weights and split over Julia's threads.

  A family can also be a surface kernel from Laplace–Beltrami eigenmodes whose
  spectrum is fitted with the weights: `SSD.SpectralCorrelationFamily(blocks,
  spectrum; type, names, groups, units, start, free, per_unit, label, lower,
  upper)` (not
  exported). A block is `(cols, owner, U, lam)` (the modes at the columns'
  dipoles and their eigenvalues); the correlation is `D^(−½)(V V' + diag t)
  D^(−½)` with `V = U √s(λ)` and `t` Weyl's tail. `SSD.SurfaceSpectrum(kind;
  alpha, omega, weight, lam_max)` is the Whittle–Matérn spectrum at any `α`
  (`:matern`), the exact damped-wave neural field averaged over temporal
  frequencies (`:field`), or its Matérn approximation (`:field_matern`), with
  closed-form tails and analytic derivatives. The spectrum's parameters (log
  range, log γ) are weights of their own after the logits, of the type
  `Symbol(type, "_", parameter)` with the new link `:identity`: `free` ones
  once for the family (`:flat`), `per_unit` one per unit (a range per parcel,
  `:nested` or `:hierarchical`). An `:identity` weight needs its
  `prior_mean` by type. `KernelPrior` takes `type_sd_prior` and
  `type_root_sd`, the hyperpriors of chosen types (an informative prior on
  how far parcels' ranges spread). `lower`/`upper` bound each parameter: past
  a bound the spectrum is held there, with no slope, so the prior brings the
  search back.

  A tutorial, *Kernel priors on a parcellated cortex*, builds a full
  model comparison of sum-of-kernels and scale–correlation priors (parcel,
  network and global scales; network, parcel and geodesic coherences; nested,
  pooled and joint trees) on a synthetic surface parcellation.

- **A causal (closed-loop) mode for `LQRStateModel`: `causal_state_model`.** The
  finite-horizon feedback controller of the control problem, as a state model:
  sweeping each trial's stretch of the cost schedule backward gives `P_t`, `W_t`
  and the feedforward, the plant row is the closed loop
  `x_{t+1} = W_{t+1}(A x_t + c − S(g_{t+1} + ν_{t+1})) + ε_t` and the costate sits
  on the Riccati graph, `λ_{t+1} = P_{t+1} x_{t+1} + g_{t+1} + ν_{t+1}`. Plant noise
  `Σ` and costate noise `Ω` are independent, each dense or diagonal
  (`plant_noise`, `costate_noise`); their coupling is the one the theory implies,
  through `P_t` (and through `−W S ν` when `slack_drives_state`, the default — the
  agent acts on its perturbed costate; `false` makes `ν` a readout). With an
  isotropic `Ω` this is what `simulate_lqr` generates, so causal data are no
  longer fitted through the misspecified constant mixed-coordinate `Σ` of `:lqr`
  mode.

  The chain on `z = [x; λ]` is stable: no terminal factor, no normalizer, and
  `rand` samples it exactly. Its transition varies with the steps left, so the
  model caches one Riccati sweep per `(cost offset, trial length)` horizon. In the
  coordinates `(ε_t, ν_{t+1})` the noise is constant with unit Jacobian, so the
  M-step profiles `Σ` and `Ω` in closed form (dense, diagonal, with the
  block-marginal of a `Σ_prior`, or `Ω` pinned by `fixed_costate_sigma`), and the
  structural gradient is an exact reverse sweep through the Riccati and
  feedforward recursions. Schedules, `terminal_cost`/`terminal_regime`, per-trial
  cost offsets, ragged lengths, `h`/`Bu`/`Gref` with a `gref_gate` (inputs
  constant within a trial), initial inputs, `depends_on` grouping, priors,
  Gaussian/Poisson/composite emissions, held-out scoring and `rescale_costate!`
  are supported; schedule boundaries and switching models (`SLDS`) are refused for
  now.

- **Known epoch boundaries for `LQRStateModel`: bridges, entry priors and a
  per-regime reference gate.** A cost schedule is a switching model whose
  switches are known, and the two boundary factors `set_boundaries!` gives a
  switching model now attach to a schedule's switches with
  `set_schedule_boundaries!(lds; bridges=[pos => k], entries=[pos])` (or the
  constructor keywords of the same names). `pos` is the first schedule position
  of the next epoch. A **bridge** ends the epoch being left with a terminal factor
  `λ_pos = Qc[k] (x_pos − r_pos) + hf` against a cost of its own (the trial end's
  `Σf`, `hf`), conditioned on under `condition_terminal` exactly like the trial's
  end. An **entry** replaces the transition `pos → pos+1` with a fresh plan,
  `λ ~ N(μ + K (x − r), P)` and the model's own plant row, fitted by EM (the
  exact regression under the joint objective; against the exact normalizer
  under the conditional one), with the structural step guarded so the entries'
  plant row cannot lower the objective. The entry density is linear-Gaussian in
  `(z_pos, z_{pos+1})`, so it is held as one more forward transition and the
  smoother, the ELBO, the exact terminal normalizer and `rand` read it like any
  other. A trial applies a boundary only where it crosses it.

  `gref_gate` (`set_gref_gate!`) is a cost regime × input column mask: regime
  `k` reads the reference `Gref D_k u`, so one `Gref` holds a separate map per
  regime (or per group of regimes) without the inputs being zeroed per bin —
  which could not express a bridge, whose bin feeds two references at once.

  Models without switches or a gate are untouched: every kernel checks first and
  keeps its original path. `lqr_riccati_sequence` / `simulate_lqr` refuse a
  model with switches, and a switching model refuses members carrying them.

- **Per-trial cost-schedule offsets for `LQRStateModel`.** A cost schedule is one
  vector indexed by timestep, so it used to say the same thing about bin `t` of
  every trial — wrong whenever trials start at different times relative to the
  event the schedule is timed against (a window that opens at target onset, say).
  `fit!`, `elbo`, `smooth`, `loglikelihood`, `trial_elbos` and `rand` now take
  `cost_offset`: one non-negative integer per trial, the number of schedule bins
  before that trial's first bin, so trial `i`'s transition `t` is under
  `schedule[t + cost_offset[i]]`. `fit!` also takes `cost_offset_test` for its
  held-out monitor, and `terminal_normalizer` takes `cost_offset`. The schedule
  is written once on the shared axis and must cover `offset + length` for every
  trial; the fitted cost matrices are shared by all trials.

  It costs no extra work per step: the per-regime matrices are cached once per
  parameter set, and a lookup gains one integer add. It is supported by Poisson
  and composite emissions and by the terminal-conditioning normalizer, whose
  backward recursion reads the schedule from each trial's last bin (trials that
  end at one bin share it however ragged their starts). A Gaussian-only emission
  fits with one covariance shared across the trials of a length, so its `fit!` and
  grouped `elbo` / `loglikelihood` throw on non-zero offsets, while its `smooth`,
  `trial_elbos` and ungrouped `elbo` / `loglikelihood` accept them (trials are
  bucketed by length and offset);
  omitting `cost_offset` leaves every existing path bit-identical.

- **`SplineGaussianObservationModel`: manifold discovery by a monotonic
  normalizing flow.** A Gaussian emission composed with a learned, element-wise,
  strictly increasing warp,

  ```
  y_t = g⁻¹(z_t),   z_t | x_t ~ N(C x_t + d + D v_t, R)
  ```

  where each `g_j` is a monotonic rational-quadratic spline. With `C` of size
  `p × k` and `k < p`, `z` concentrates near a `k`-dimensional affine subspace
  and `y = g⁻¹(z)` traces a curved `k`-manifold in observation space. One layer
  of element-wise warps is exactly a Gaussian-copula (nonparanormal) LDS:
  arbitrary continuous per-channel marginals — rectification, saturation, skew,
  heavy tails — over linear-Gaussian latent dynamics. It does not mix channels,
  which is what keeps each `g_j` a directly interpretable per-channel
  nonlinearity.

  Fitting is *exact* Expectation Conditional Maximization, not a variational
  approximation. Hold `g` fixed and `z = g(y)` is data, so the model in `z` is an
  ordinary linear-Gaussian SSM and the smoother gives the true posterior; the
  log-Jacobian does not involve `x` at all. `[C d D]` and `R` then come from the
  usual closed-form updates. The warp's own step is a second conditional
  maximization: because
  `E_q‖g(y_t) - μ_t‖²_{R⁻¹} = ‖L⁻¹(g(y_t) - μ̂_t)‖² + tr(R⁻¹ C Σ_t C')` and the
  trace is constant in the spline parameters, its objective is exactly a
  normalizing-flow MLE against a Gaussian base centred on the smoothed
  prediction — only the smoothed *mean* enters. Both steps increase the same
  `Q(θ, q)` and the warp step is accepted only when it strictly improves, so the
  observed-data log-likelihood is non-decreasing.

  All spline parameters start at zero, which is *exactly* the identity map: a
  fresh spline emission is the corresponding linear-Gaussian emission, and
  `fit_bool = (spline = false,)` freezes it there — the natural baseline to
  compare a warped fit against. `elbo`, `loglikelihood` and `trial_elbos` all
  report on the observation scale (they include `Σ log g'`), so a spline fit's
  held-out score is directly comparable with a plain Gaussian LDS fit.

  Supported as a standalone emission, as a member of a
  `CompositeObservationModel` (alongside Gaussian *or* Poisson readouts), and in
  an `SLDS`, where the warp is shared across regimes — a per-channel distortion
  is a property of the measurement, not of the regime, and sharing it makes the
  change-of-variables term cancel out of the discrete posterior. Not supported
  with `depends_on` grouping or an `LQRStateModel`; both raise a clear error.

  The warp is also usable on its own as a parameter transformation, via
  `MonotonicWarp` and `warp_forward` / `warp_inverse` / `warp_apply!`. Its knot
  layout matches `MonotonicSplines.jl`'s `RQSpline`, so a fitted channel can be
  handed straight to that package, but no dependency is added: the M-step uses
  hand-derived analytic gradients (checked against `ForwardDiff` in the tests)
  rather than automatic differentiation.
- **`fit!` takes a `callback`** (the Gaussian LDS, and constrained or
  kernel-prior emissions; not with `depends_on` grouping or a warped composite).
  `callback(lds, iter)` runs at every scored iterate, after the E-step and the
  bound, before the M-step; returning `true` stops the fit there with those
  parameters. A caller that scores on its own schedule (a held-out plug-in
  likelihood, a tolerance of its own) runs one fit instead of many short ones,
  each of which rebuilt the workspaces and repeated an E-step.
- **`kernel_unit_steps(prior)`** counts a kernel prior's unit-kernel weight
  steps since it was built: the L-BFGS runs, those that reached their
  iteration cap (in the box, an inner run at its cap) and those whose result
  was not taken. It takes a `KernelPrior` or a wrapper (`KernelIWPrior`,
  `KernelMNPrior`, `KernelInputPrior`: the sum over its kernel priors).
  `fit_kernel_weights!`, and the M-steps that fit a wrapper's weights, warn
  once when a call adds to either failure count.

### Changed
- **`GaussianObservationModel` no longer has a `C_basis` field.** Use
  `ConstrainedGaussianObservationModel(; basis, C, R, ...)`, which fits the
  same model.

- **The spline-Gaussian warp step whitens a trial at a time.** Its objective
  solves each trial's residuals against `R` as one multi-column solve (a division
  when `R` is diagonal) instead of one timestep at a time. Same objective and
  gradient to round-off; the warp CM-step is about 2.5× faster on 302 channels.
- **Matrix-normal priors are normalized MNIW priors.** `mn_logprior_term` now
  includes the `-(q/2) log det Σ` of `W | Σ ~ MN(M₀, Σ, Λ⁻¹)`, and every
  covariance M-step that folds a coefficient prior in adds that prior's width `q`
  to its count: `Q`, `R` and `P0` (ungrouped, `depends_on`, switching, composite
  and spline emissions, the null models) are now the joint MAP of the normalized
  `MN × IW` pair — `(Ψ + S + WmΛWmᵀ)/(ν + N + q + d + 1)`, or `(S + WmΛWmᵀ)/(N + q)`
  without an IW half — instead of a covariance-weighted ridge. The inverse-LQR
  terminal-conditioned M-step's `P0` gradient carries the same term. A partial
  tie of a regression across `SLDS` states that share the covariance now prices the
  shared columns once in the covariance updates and the ELBO, as the regression
  already did, instead of once per state. Fits with an `AB_prior`, `CD_prior` (on a
  Gaussian emission) or `x0_prior` and a fitted covariance change by `O(q/N)`.
- **Every EM driver returns a scored iterate.** The last trace entry is now
  always the ELBO of the returned parameters: a fit stops right after scoring, on
  convergence or at `max_iter`, instead of taking one more, unscored M-step.
  `max_iter` therefore counts scored iterations, and a fit runs at most
  `max_iter − 1` M-steps (previously `max_iter` for Gaussian, Poisson, composite
  and spline LDS fits and for non-LQR `SLDS` fits; inverse-LQR fits already
  behaved this way, and the `align_final` keyword is gone). `FitTrace` gains
  `returned_iter`, the entry scoring the returned model — `best_iter` after an
  early stop that restored the best parameters.
- **Trials shorter than two timesteps are refused** by every LDS-family entry
  point with an `ArgumentError` (they used to reach the state kernels and fail
  with a `BoundsError`, or, for the Hessian, overwrite the prior block).
- **The inverse optimal control model now uses LQR naming throughout.** Use
  `LQRStateModel`, `LQRFitFlags`, and `lqr_matrix`; source files, internal
  helpers, tests, and tutorials follow the same convention. This is a complete
  API rename without compatibility aliases; model behavior is unchanged.
- **Smaller E-step storage.** `FilterSmooth.E_zz` / `E_zz_prev` are now
  `(0, 0, 0)` stubs until `sufficient_statistics!` materializes them (no fit
  path reads them; they were half of a fit's `4·latent_dim²·T` posterior
  storage). A Laplace fit of a plain `GaussianStateModel` (Poisson or composite
  emission, grouped or not) also keeps its posteriors compact: each `Pₜ` packed
  as its lower triangle in `p_packed`, and the lag-one covariances only as their
  sum `xcov_sum`, read through the new `smoothed_covariances`. Together that is
  `latent_dim(latent_dim+1)/2·T` numbers per trial instead of `4·latent_dim²·T`
  — at `latent_dim = 128` and 500 000 bins, 33 GB instead of 262 GB. Fits are
  unchanged (bit-identical on the test problems). Inverse-LQR and switching
  fits, whose M-steps read the lag-one covariances per step, keep the full
  layout; `smooth` still returns full covariances.
- **`simulate_lqr` adds plant noise causally.** The plant noise now lands after
  the closed-loop step, `x_{t+1} = W_{t+1}(A x_t + c_t − S g_{t+1}) + ε_t`, which
  is ordinary certainty-equivalent stochastic LQR (`Cov(x_{t+1} | x_t) = Σ_xx`).
  The old rollout passed `ε_t` through `W_{t+1}`, as if the control reacted to the
  realized noise (`W Σ_xx Wᵀ`); `noise_timing = :implicit` reproduces it.
  Simulations with `process_noise = true` change.
- **Inverse-LQR models refuse single-timestep trials** with an `ArgumentError` at
  every entry point, instead of an index error inside the state kernels.
- **Aliased cost matrices are refused.** `LQRStateModel(A, S, [Q, Q], Σ)` (the
  same array at two indices) is an error at construction and at every M-step;
  share a cost by pointing schedule entries at one index.
- **The switching `smooth` result carries `elbo_joint` and `log_prior`.** Under
  terminal conditioning `elbo` is a difference of two variational bounds and is
  neither a likelihood nor a bound; the docstrings of `loglikelihood(::SLDS)`,
  `smooth` and the normalizer now say so, and the joint bound is reported beside
  the normalizer so the two can be read separately.
- **`mn_logprior_term` documents its target.** It omits the `−(q/2) log det Σ`
  normalizer of a matrix-normal prior, consistently with the covariance
  updates; the fitted values are the MAP under an inverse-Wishart prior with
  `ν − q` degrees of freedom, not the stated `MN × IW` pair.

### Performance
- **Kernel-prior and constrained emissions, and kernel priors on `A` or `B`,
  use the batched (BLAS-3) mean pass.** Equal-length trials already shared
  one covariance pass. The mean pass then ran trial by trial (BLAS-2), because
  the batched gradient lacked the loading's `Δ x` and the transition's `Δ_A x`
  terms. `gradient_batched!` now has both (`ΔB` adds no state-dependent term),
  and `fit!` for these emissions builds its workspace with the batched
  buffers. The posterior is unchanged. On 560 trials × 200 steps (p = 102)
  one fit is about 2× faster at k = 128 and k = 256.
- **`loglikelihood` of a Gaussian LDS filters every trial of one length at
  once.** The covariance pass was already shared; the mean pass now stacks the
  trials as the columns of one matrix (`_filter_ll_batched`), the same filter
  summed in a different order. On 560 trials × 200 steps it is 4–5× faster at
  k = 128 and k = 256 (0.87 → 0.16 s and 1.16 → 0.32 s on Accelerate).
- **A `BlockTridiagonalWorkspace` builds its sparse Hessian on first use.**
  `H_sparse` and `nzval_map` (about 3 k²T integers, more than every dense
  block together) were built with every workspace and read only by
  `block_tridgm!`; `ws.H_sparse` and `ws.nzval_map` still return them. The
  banded `pbsv` scratch `Hb` is allocated only for blocks of at most
  `_PBSV_MAX_BLOCK_SIZE`. At k = 256 and T = 200 a workspace builds in 0.17 s
  instead of 0.8 s and holds 0.9 GB instead of 2.0 GB.
- **A kernel-prior or constrained fit with the batched mean pass builds one
  workspace,** not one per thread: the others serve only the per-trial
  fallback. With two Julia threads (four thread ids) a k = 256 recovery fit
  peaked at 8.2 GB and now peaks at 4.4 GB.
- **A `SpectralCorrelationFamily`'s derivatives are 2–19× faster.** In the
  Laplace step (`_spectral_derivatives!`), a per-unit parameter's slope rows
  were stacked by `reduce(vcat, generator)`, which copies pairwise (96% of the
  time), and a free parameter's products took a view by an index vector,
  which is not strided and so missed BLAS. Each block also evaluated the
  spectra of every unit of the family rather than its own. With 942 dipoles a
  hemisphere, 2000 modes, r = 128 and 200 parcels, `_derivatives!` takes
  0.26 s instead of 5.0 s with a range per parcel, and 0.10–0.16 s instead of
  0.24–0.43 s with global parameters.

### Fixed
- **The prior of a regression that is shared while its covariance is not.** With a
  matrix-normal prior on `[A b B]` or `[C d D]`, shared by the regimes of an SLDS
  (`tied_params`) or by the groups of `depends_on`, and a `Q` or `R` for each, the update of
  the regression counted the prior once, at the first unit's covariance. The objective
  and the updates of the covariances count it once per covariance. So the M-step missed the
  maximum, the fit depended on the order of the regimes or groups, and the objective could
  fall. The update now counts it as they do. When they share a part of the regression
  (`tied_params=:A` in an SLDS, `depends_on=(A=…, Q=…)` in an LDS, whose groups then share
  `b` and `B`), the objective and all updates counted the prior on that part once, under
  the first regime's or group's covariance, so this fit depended on their order too. They
  now count it once per covariance as well, and the prior's `Λ` may couple the shared
  columns to the others when each regime or group has a covariance of its own. Such fits
  change; every other fit is the same.
- **A prior that cannot be split is refused also when the regression is not fitted.** When a
  part of `[A b B]` or `[C d D]` is shared and its covariance too, a `Λ` that couples the
  shared columns to the others threw only in the update of the regression. With
  `fit_bool` false for it, the objective and the update of the covariance dropped the
  coupling for all but the first regime or group, and so depended on their order. `fit!`,
  `elbo` and `smooth` now throw.
- The switching smoother's gradient now includes `−Δ_A x_t`, the slope of the
  transition precision's excess under an uncertain `A`, which its log-density
  and Hessian already carried (reachable only through the shared-emission
  `SLDS` added above).
- **Spline-Gaussian fits are reproducible.** The warp CM-step chose between its
  two whitening paths with `isdiag` on the raw storage of `R`'s Cholesky factor,
  whose unused triangle is uninitialized memory, so the same diagonal `R` took
  either path from one call to the next. The paths agree to rounding, and
  L-BFGS amplified the difference: two fits from one start drifted apart by
  1e-2 in the ELBO within three iterations, on one thread as on several. This
  is what made `test_spline_rtol_stops_early` and
  `test_spline_three_dim_observations` fail at random. The check now reads the
  factor's own triangle (`_factor_isdiag`), and
  `test_spline_fit_is_reproducible` holds fits to bitwise agreement.
- **The unit-kernel weight step of a Student-t tree has the right gradient.**
  With unit kernels, `K_w = w₀ diag(nugget) + Σ_k w_k K_k`, the nugget
  `1/E[λ_u]` of a Student-t tree; the gradient in the logits took
  `∂K_w/∂w₀ = I`, right only for a Gaussian tree (nugget ones). Once the first
  sweep had set the nugget, every L-BFGS run of the step used its 200
  iterations, ended above its start and was discarded: the logits stayed at
  their first-sweep values and each sweep cost seconds rather than
  milliseconds. Gaussian trees are unchanged (to round-off); Student-t trees
  with unit kernels now reach a stationary point of the same objective, so
  their fits change. The step's runs are now counted (`kernel_unit_steps`,
  under Added), and a call whose steps reach their cap or are not taken
  warns.
- **A spectral parameter on its bound keeps its slope.** Past a bound the
  spectrum is held there with no slope, as before; on the bound the slope is
  now the one from inside (it was zero), as in dynameg, whose L-BFGS-B leaves
  a parameter exactly on a bound.
- **Shared-covariance aggregation is per bucket.** The sufficient-statistics
  aggregator took the shared-covariance shortcut for *every* trial whenever the
  first two trials shared storage, so a ragged dataset whose first two trials had
  the same length — or equal-length LQR trials at mixed cost offsets — was
  mis-weighted: the ELBO could exceed the exact likelihood (by 3.5 nats in a
  three-trial example) and fitted parameters changed with trial order. Trials are
  now grouped by the storage they actually alias, each group's covariance added
  once and scaled by its size.
- **The exact Poisson moment correction no longer returns `NaN`** for a finite
  expectation whose factors under- and overflow (`μ = −800, ρ = 800`): it is
  evaluated as `exp(μ + ρ)(1 − (1 + ρ)e^{−ρ})` for `ρ ≥ ½` and by series below.
- **Switching models score Poisson emissions with the exact lognormal
  moment.** The deterministic regime update and the reported ELBO used a
  second-order expansion, `y μ − exp(μ)(1 + v/2)`, which overstates
  `E_q[log p(y | x)] = y μ − exp(μ + v/2)` by `exp(μ)(e^{v/2} − 1 − v/2)` per unit
  and bin — and disagreed with the exact moment the Poisson observation M-step
  optimizes. A one-regime switching model now scores exactly what the
  non-switching model does. Held-out co-smoothing scores of switching Poisson
  models, a difference of two such ELBOs, were inflated by the excess on the
  held-out units.
- **Terminal-conditioned switching fits honour every state's freezes.** The
  conditioned M-step returned before the checks that inverse-LQR states agree on
  `fit_flags` and `fit_bool`, then read both off the first state — so a cost
  another state had frozen moved. The checks now run at `fit!` entry (before
  any parameter moves) and in every joint M-step, and under conditioning also
  cover the initial-state switches.
- **Inverse-LQR `loglikelihood` scores grouped models under their variants.** It
  ignored `depends_on` and evaluated the parent model; it now resolves the
  grouping as `elbo` does, accepts `depends_on`, and removes each distinct
  version's prior once.
- **A structural group frozen by `fit_bool[3] = false` is packed as frozen.** A
  known singular `S` or `Qc` was still packed through a Cholesky factor and
  refused as "fitted".
- **`refresh!` now rebuilds a grouped model's variant caches.** A
  `LQRStateModel` with `depends_on` builds one variant per cell, aliasing
  the parent's arrays for every group that does not vary — so a write to the
  parent *is* a write to theirs. But each variant carries its own derived cache,
  and a grouped model smooths through those, not through the parent's. A
  parameter assigned by hand therefore reached the fields and never the
  transitions actually used. Silent, and large: on a two-session stitched fit,
  `rescale_costate!` — which mutates `Qc` and `S` and then refreshes — moved the
  ELBO by tens of thousands of nats across an operation that is an exact
  symmetry. `refresh!` now refreshes any variants it has, one level deep.
- **`rescale_costate!` refuses a model whose structure is grouped.** Variants
  alias the parent for groups that do not vary, so rescaling the parent serves
  them all — but a model whose *structural* block varies by cell holds separate
  costs, and one global factor would rescale one cell and leave the rest on a
  different costate scale. It says so instead.
- **Composite emissions work with an inverse-LQR state.** Three sites indexed a
  member's sufficient statistics by key — the grouped emission M-step, the
  switching one, and the pooled initial-state update — but an LQR state's
  statistics *wrap* the per-member blocks rather than being them, so a fit
  combining an inverse-LQR state with several emissions threw a `MethodError`
  the moment it reached the M-step. They now unwrap through the accessors that
  already exist for it (`_obs_suf`, `_slds_init_suf`), which are the identity for
  every other state model.

- **The weighted LQR aggregator accepts input views.** It asserted
  `data.ux[trial]::Matrix`, which rejected the ordinary case of a `Data` built
  from an array the caller owns — where the per-trial inputs are views rather
  than copies. `ux` is only ever reached through `tview`, so nothing downstream
  could tell the difference.

### Added
- Latent-free `AffineNullModel` baselines (`:intercept`, `:inputs`, `:var`, and
  `:var_inputs`) with optional MN/IW priors. Use `fit!` on training data and
  `loglikelihood` to score training or held-out data (#126)
- StatsAPI model comparison for a fitted Gaussian LDS:
  `r2(lds, y, variant; null=:intercept, null_inputs=:ux)` with all three
  StatsBase pseudo-R² variants, plus `nullloglikelihood` and `nobs`. The baseline
  inherits the LDS observation-noise prior by default (#126)
- **Switching inverse LQR under `depends_on`.** The grouped switching M-step now
  handles LQR discrete states, so a switching inverse-LQR model can be
  *stitched*: one control problem per discrete state, read out through one
  emission per session. Previously this path aggregated with the base routine
  rather than the dispatched one and then looked for a conjugate update that an
  inverse-LQR state does not have.

  The units are the `K · ncells` (regime, cell) pairs, and each structural
  block's version at a unit is the pair of its version across regimes (from the
  tie) and across cells (from the grouping), mapped to a dense index by
  `_lqr_pair_slots`. With the state side ungrouped — only the emission stitched,
  which is the usual shape — every cell shares one structural version and this
  reduces exactly to the ungrouped switching M-step, so the stitched fit and the
  single-session one are the same estimator. A `K = 1` grouped switching fit
  reproduces the grouped single fit parameter for parameter, which is the
  anchor the ungrouped path already had.

- **Switching inverse LQR.** An `SLDS` can now switch between inverse-LQR
  dynamics, so the discrete state selects *which control problem* generated the
  behaviour — different plants, different costs, or both.

  ```julia
  slds = SLDS(; A=P, πₖ=π, LDSs=[LinearDynamicalSystem(LQRStateModel(A, S, Q₁, Σ), obs),
                                 LinearDynamicalSystem(LQRStateModel(A, S, Q₂, Σ), obs)])
  fit!(slds, y; tied_params=[:structure])     # one shared control problem
  ```

  * **The latent dimension is uniform, and cannot be otherwise.** The `SLDS`
    uses a structured variational approximation with a *single* continuous latent
    path — each timestep is the responsibility-weighted mixture
    `ℓₜ = Σₖ wₖₜ ℓₜ⁽ᵏ⁾(x)` — so every discrete state reads and writes the same
    `2n`-dimensional `z = [x; λ]`. Differently-sized states are not expressible,
    and would not be wanted even if they were: their per-timestep log densities
    are against different base measures, so the responsibilities would drift
    toward whichever state has more dimensions to spend.
  * **The discrete state replaces the cost schedule.** In a switching model the
    state *is* the cost epoch, inferred rather than specified, so a member with
    more than one `Qc` is rejected — that would be a second notion of regime
    nested inside the first. `terminal` and `observe_costate` describe the trial
    and the emission rather than the state, so they must agree across states.
  * **`:free` mode**, via `free_state_model(M, Σ)`: a state whose `2n × 2n`
    transition is unconstrained rather than symplectic, so a switching model can
    mix plain linear dynamics with LQR dynamics. `SLDS` stores one concrete
    state-model type per discrete state, which is why a "plain dynamics" state
    has to *be* an `LQRStateModel`; `mode` is a runtime field rather than
    a type parameter for the same reason. Its M-step is the ordinary conjugate
    regression, and it reproduces a `GaussianStateModel` to machine precision —
    matching log-likelihood, identical smoothed means, and EM that tracks
    iterate for iterate.
  * **The weighted generalized M-step** is the unweighted one fed
    responsibility-weighted statistics: `_LQRMStepCtx` reads only the statistics,
    and its Jacobian coefficient comes from `Σ nk`, which the weighted aggregator
    fills with the *effective* count `n̄ₖ = Σ γₖ(t)`. Scaling `−n̄ₖ log|det Aₖ|`
    by a raw timestep count instead would stay monotone under balanced
    responsibilities and break once they separate.
  * **Tying**, including partial. `:structure` shares the whole joint block
    `(A, S, Qc, h, Bu, Gref)` across discrete states and `:noise` shares `Σ`, but
    the individual blocks may also be named: `tied_params = [:A, :S]` is one
    plant with a cost per discrete state, which is what a switching inverse-LQR
    model is usually for. Tied states pool their statistics into one version, so
    a tie is fitted jointly rather than fitted once and copied — including a
    partial tie, which is one L-BFGS solve rather than an alternation, because
    the parameter vector is laid out block-major and a shared block simply has
    one copy instead of one per state. That is the difference between one
    objective sweep per L-BFGS iteration and two, and it is worth 1.8-2.1x of
    the wall clock spent in the structural M-step at plant dimension 16 and 24,
    at a higher ELBO at every equal-wall-clock checkpoint. A frozen block is
    never shared whatever the tie asks for, since freezing means "keep your own
    value", and the states sharing a layout must agree on `fit_flags` as they
    already must on `fit_bool`.
  * A `LQRStateModel(latent_dim)` constructor taking the **total**
    dimension — the spelling a switching model wants — throwing on an odd value,
    and `plant_dim` for the other half of the contract.

  A `K = 1` switching model reproduces the ungrouped inverse-LQR fit, and an
  all-`:free` one reproduces a Gaussian `SLDS`; both are tested, and the first is
  what caught the costate readout leaking back through the switching emission
  M-step.

- **`trial_elbos` covers LQR latents.** The per-trial ELBO
  split now accepts an `LQRStateModel` alongside the Gaussian ones, with
  the same contract — `sum(trial_elbos(m, y)) + log p(θ) == elbo(m, y)` — and
  the same support for Gaussian, Poisson and composite emissions, multi-regime
  cost schedules, the terminal factor, `observe_costate`, inputs and ragged
  trial lengths.

  This is what lets an LQR fit be scored per trial: a held-out likelihood
  quoted per trial, a paired bootstrap between models, or a co-smoothing
  conditional `log p(y_out | y_in)` taken as a difference of two ELBOs.

  An LQR `Q_state!` has no per-trial kernel — its transition term lives
  in mixed coordinates and carries the `N log|det A|` Jacobian — so the split
  re-aggregates each trial's statistics and calls the aggregated `Q_state!` on
  them. That is exact, not approximate: at fixed parameters the residual scatter
  is linear in the aggregated blocks and `N` / `N_f` are plain counts, so the
  objective is additive over trials. `_aggregate_lqr_stats!` takes an
  optional `trials` argument to make that reachable.

- **Inverse LQR through LQR latents.** A new state model,
  `LQRStateModel`, whose latent state is the LQR state-costate pair
  `z = [x; λ]` and whose transition is constrained to the symplectic form a
  linear-quadratic control problem implies — so fitting the state-space model
  *is* recovering the plant and the cost function the behaviour is optimal for.

  ```julia
  sm = LQRStateModel(A, S, Qc, Σ)          # S = B R⁻¹ Bᵀ, Qc the state cost
  lds = LinearDynamicalSystem(sm, GaussianObservationModel(C, R, d))
  fit!(lds, y)
  lqr_parameters(sm)                               # (A, S, Qc, schedule, terminal)
  ```

  The user-facing latent dimension doubles: `LQRStateModel(A, ...)` with
  an `n × n` plant gives a `2n`-dimensional latent. Everything else — Gaussian,
  Poisson and composite emissions, single- and multi-trial, ragged and
  equal-length fast paths, inputs, initial-state priors — works as it does for
  any other state model, and the ordinary linear-Gaussian path is unchanged.

  * **The M-step preserves the structure.** Estimation happens in the *mixed*
    coordinates `[x_{t+1}; λ_t] = 𝓔_t [x_t; λ_{t+1}]`, where
    `𝓔_t = [A −S; Q_t Aᵀ]` is linear in the free parameters — while the forward
    symplectic transition `M_t` is rational in them. The rearrangement is free:
    every moment of `(w, v)` is a block of the joint moment of `(z_t, z_{t+1})`
    the smoother already returns, so the E-step is untouched. The change of
    coordinates does carry a Jacobian, `log det Q^fwd = log det Σ − 2 log|det A|`,
    and the profiled objective `½ log det R(θ) − log|det A|` is optimized by
    L-BFGS with analytic gradients, accepted only when it improves — a
    generalized M-step, so the ELBO never decreases.
  * **Time-varying cost.** `Qc` holds `K` cost matrices and a per-timestep
    `schedule` says which each timestep uses; `cost_schedule(T; terminal, onset)`
    builds the common shapes (a running cost, a delay epoch, a terminal cost).
    Only `M_t` varies across regimes — the noise map does not — so the extra cost
    is `K` cached transitions.
  * **Terminal condition.** Optional, as a soft pseudo-observation
    `0 = λ_T − Q_{k_T} x_T − h_f + ε_f`. It is what removes the forward
    transition's unstable directions, since a symplectic matrix has reciprocal
    eigenvalue pairs.
  * **The costate needs process noise**, and this is structural rather than
    numerical: the forward covariance is `G Σ Gᵀ` with `G` invertible, so a
    singular `Σ` leaves the smoother's precision undefined. `Σ` lives in the
    mixed coordinates, which makes its blocks interpretable as plant process
    noise and costate slack.
  * **The emission does not read the costate** by default; `observe_costate=true`
    opts in. The constraint is applied inside the emission M-step (a decoupled
    Gram for a linear solve, a frozen block in the Poisson Newton system), not by
    projecting afterwards.
  * `simulate_lqr` rolls out the optimal trajectory via the backward Riccati
    sweep and the closed-loop map — the way to generate ground truth, since the
    model's own forward flow is unstable by construction.
  * **Reference / tracking control.** The tracking Lagrangian gives an affine
    term `[d_t; -Q_t r_t]`, so the costate half of the input coupling is *not*
    free: it is tied to the same cost matrix that sits in `𝓔_t`'s lower-left
    block, and it varies with the regime because `Q_t` does. A free,
    regime-shared `B_u` cannot represent that. `Gref` supplies it — writing
    `r_t = G_r u_t`, regime `k`'s input matrix is `B_u - [0; Q_k G_r]` and the
    terminal factor picks up `+Q_{k_T} G_r u_T`, so a reach is scored against
    where the target was. Pass the reference as the input and freeze `G_r` at
    `I`, or pass task regressors and estimate it.
  * **`depends_on` grouping.** The state side offers four groups matching the
    `fit_bool` slots: `:x0`, `:P0`, `:structure` (the whole joint block) and
    `:noise`. Observation-side grouping with a shared plant — stitching sessions
    — works too. Groups sharing a noise version pool into that version's
    residual scatter, so grouped fits are joint rather than group-by-group, and
    a single-group fit reproduces the ungrouped one exactly.
  * Utilities: `symplectic_matrix`, `lqr_matrix`, `symplectic_defect`,
    `riccati_solution`, `closed_loop_dynamics`, `lqr_parameters`,
    `lqr_riccati_sequence`, and `rescale_costate!` for the classical
    inverse-optimal-control scale invariance (the cost is identified only up to a
    nonzero scalar).

- Several observation models on one latent state. Hand `LinearDynamicalSystem` a
  `NamedTuple` of observation models instead of one and they all read out the
  same latent process, with observations supplied under the same keys:

  ```julia
  lds = LinearDynamicalSystem(state_model,
                              (kin = GaussianObservationModel(C, R, d),
                               spk = PoissonObservationModel(C, d)))
  fit!(lds, (kin = Ykin, spk = Yspk); uy = (kin = Vkin, spk = Vspk))
  ```

  The members are conditionally independent given the latent path, so every
  emission quantity — log-density, gradient, curvature, Q-term, prior — is a sum
  over them, and each member keeps its own channel count, priors, `depends_on`,
  `group_seeds` and `fit_bool` flags. Any number of members, all of one type or
  mixed. Works for `LinearDynamicalSystem` and `SLDS`.
  * A member is reached by its key and a member's parameter by the key-suffixed
    name — `obs.kin`, `obs.kin.C`, `obs.C_kin`. That suffixed spelling is what
    `depends_on` (`(C_kin = session, d_kin = session, R_kin = session)`),
    `tied_params` (`(:C_spk, :d_spk)`), `fit_bool` and `group_parameter` use,
    so one emission can be per-session, or frozen, or tied across SLDS regimes,
    while another is not
  * `fit_bool` becomes `[x0, P0, A&b&B, Q]` followed by one block per
    observation model (`[C&d&D, R]` for a Gaussian emission, `[C&d&D]` for a
    Poisson one). It also accepts a keyword form that lowers to that layout —
    `fit_bool = (x0=true, …, kin=(C=true, R=false), spk=(C=true,))` — which
    avoids counting positions by hand. Single-emission layouts (length 5 / 6)
    are unchanged
  * Which smoother runs follows from the members' types, at compile time: an
    all-Gaussian composite has an emission curvature that does not depend on the
    latent path, so it takes the single-Newton-step smoother with its
    equal-length shared-covariance fast path, while any non-Gaussian member
    routes to the iterative Laplace smoother. Verified against the equivalent
    stacked single-emission model (`C = [C₁; C₂]`, `R = blockdiag(R₁, R₂)`):
    identical smoothed means and covariances, ELBO and marginal log-likelihood,
    and identical parameters after one EM step
  * What the composite buys over that stacked form is a block-diagonal `R` that
    stays block-diagonal, per-member `obs_dim` (so one member can be stitched
    across sessions of differing channel counts while another is not), and
    members that need not be Gaussian at all
  * `rand` returns observations as a `NamedTuple`; `loglikelihood` is available
    for an all-Gaussian composite and errors for a mixed one, as it does for a
    Poisson LDS
  * Known gap: the BLAS-3 batched mean pass does not apply to a composite — it
    stacks one observation tensor against one `C`/`d`/`D`, which a composite does
    not have. The equal-length fast path still computes the covariance once and
    shares it, so this costs the promotion of the mean pass from BLAS-2 to
    BLAS-3, not the shared-covariance saving

- `fit!(slds, y; tied_params=...)`: share any parameter group across every
  regime instead of fitting one per regime. Takes a `Symbol` or a collection of
  them, named the way `depends_on` and `fit_bool` name parameters — `[A b B]` is
  fit as one regression so any of `:A`/`:b`/`:B` names the whole group, likewise
  `:C`/`:d`/`:D` for `[C d D]`, with `:Q` and `:R` groups of their own.
  `tied_params = (:C, :R)` is the usual reading for neural data, where the
  recording does not change when the dynamics do (and `K` times fewer emission
  parameters); `tied_params = (:A, :Q)` is the mirror image, one set of dynamics
  with switching emissions. `:x0`/`:P0` are accepted and ignored, since an SLDS
  ties its initial state across regimes unconditionally. Works with
  `depends_on`, where the tie is *within* a group — each session keeps its own
  version, shared by every regime — and leaves a frozen group (`fit_bool`)
  untouched. Tied groups are broadcast before the first E-step, so no regime
  ever infers `q(x)`/`q(z)` through a parameter the model does not have
  * Tying a regression alongside its noise covariance (`(:C, :d, :D, :R)`,
    `(:A, :b, :B, :Q)`) is the ordinary M-step on pooled statistics: the shared
    term does not depend on the regime and `Σₖ γₖ(t) = 1`, so the summed
    per-regime weighted objectives collapse to the unit-weight one. Tying only
    the noise is equally cheap — each regime contributes its own residual
    scatter and they are summed before the covariance is formed
  * Tying only the regression (`(:C, :d, :D)` without `:R`) is exact but costs
    more. The residual covariance no longer divides out of `∂/∂W`, so the output
    rows couple and the shared fit becomes a generalized least-squares solve of
    size `p·m` — `O((p·m)³)` against the pooled fit's `O(m³)`. The solver
    (`_tied_gls_regression`) is written against a flat list of units and reduces
    exactly to the pooled `mn_map` when the covariances agree, so it is
    available to any future caller with the same shape
  * Tying *part* of a regression (`:C` without `:d`) is exact too: each regime's
    free columns are projected out of its statistics, the shared block is solved
    by the same GLS over what remains, and the free columns come back by
    back-substitution (`_partial_tied_regression`, Frisch–Waugh–Lovell). Two
    cases have no such reduction and throw: a Poisson `[C d D]`, which is fitted
    by LBFGS rather than from sufficient statistics, and a partial tie alongside
    `depends_on`, which already splits the regression per group of trials. A
    matrix-normal prior is split between the shared and free blocks when its
    column precision `Λ` does not couple them (a diagonal `Λ` always qualifies),
    and throws when it does
- `smooth(slds, y; ux, uy, depends_on, smoothing_iters, tol, return_cov,
  progress)`: the variational posteriors of a fitted SLDS at fixed parameters,
  returned as one `NamedTuple` `(; x, γ, elbo, p)` — the continuous states
  `q(x)`, the discrete responsibilities `γₜ(k) = q(zₜ = k)`, the ELBO at those
  posteriors, and (opt-in via `return_cov`) the smoothed covariances. It
  alternates forward-backward over the switching chain with the Laplace/Kalman
  smoother over the continuous states (Ghahramani & Hinton, 1996) until `γ`
  converges (`tol`) or `smoothing_iters` alternations are spent. Unlike the
  single-Monte-Carlo-sample E-step `fit!` runs during learning, the coupling
  here is deterministic — the discrete layer is scored at the smoothed
  posterior mean — so the result is reproducible with no `rng` to pass. `fit!`
  runs the same alternation but keeps its forward-backward storage private, so
  this is the way to get `q(z)` (regime occupancy, a Viterbi-style `argmax`
  path, a rate averaged over regimes) out of a model, on training or held-out
  data
- `fit!(slds, y; smoothing_iters=n)`: run `n` discrete↔continuous alternations
  per E-step instead of one. The default of 1 is the standard vLEM update;
  larger values hand the M-step a better-converged posterior at proportional
  cost per iteration
- `fit!(slds, y; num_samples=n)`: average the discrete update over `n` draws
  from `q(x)` instead of one. It addresses a different quantity than
  `smoothing_iters`: `num_samples` shrinks the Monte-Carlo noise in the discrete
  update, while `smoothing_iters` gives the posterior more alternations to
  converge and does not average that noise away. Each extra draw costs one more
  scoring pass per alternation, not another smooth — the smoother writes every
  draw on its way out — and the draws are averaged as log-densities, not as
  trajectories. Reproducible under both `rng_mode`s, sample axis included (#161)
- Ancillary parameter dependencies: every
  `AbstractStateModel` and `AbstractObservationModel` now carries a
  `depends_on` field (default `nothing`). Setting it to a `NamedTuple` of
  per-trial label vectors — e.g. `obs_model.depends_on = (C = session, R =
  session)` — declares that those parameters are to be estimated separately for
  each group of trials, while everything else stays pooled. This is the
  "stitching" setup for combining recording sessions that observe different
  neurons in the same animal: shared latent dynamics, session-specific
  emissions
  * Keys are canonicalized to the same groups `fit_bool` uses, since those
    parameters are fit jointly as one regression — `:A`/`:b`/`:B` name one
    group and `:C`/`:d`/`:D` another. Labels may be `Symbol`s, integers or
    strings. Different parameters may use different label vectors; the trial
    partition is their common refinement
  * A malformed declaration (unknown parameter name, aliases of one group
    carrying different labels, label vectors of unequal length) is rejected by
    `validate_LDS` — so by the positional `LinearDynamicalSystem(state_model,
    obs_model)` constructor, not at the first `fit!`
  * Per-group values live in a new `variants` field holding one model object
    per parameter-group combination, with non-varying parameters shared **by
    reference** so a single M-step write covers all of them. They are read back
    with the new exported `group_labels(model, name)` and
    `group_parameter(model, name, label)`
  * `show` reports the declared groups for a model that has any
  * Supported for the **Gaussian LDS**, the **Poisson LDS** and the **SLDS**
    across `fit!`, `smooth`, `elbo`, `loglikelihood` and `rand`, each of which
    also accepts a `depends_on` keyword overriding the model's stored labels so
    a held-out set with a different trial count can be scored without mutating
    the model. All versions of a parameter share the model's prior; each
    version contributes its own log-prior term to the ELBO
  * The efficiency of same-length epochs is preserved *within* each group:
    trials sharing every parameter form a cell, and the smoothed covariance is
    computed once per cell and shared across it (parameters differ between
    cells, so their covariances genuinely differ). The `O(D²·T)` workspace
    storage is allocated once and reused across cells, so a grouped fit's
    memory tracks an ungrouped one's instead of scaling with the number of
    groups
  * For the Poisson emission there is no sufficient-statistic form, so the
    M-step runs one LBFGS solve per version of `[C d D]`, over the trials of
    every cell that shares that version
  * For an `SLDS` every regime must declare the same labels — the trial
    partition is a property of the data, not of a regime — and mismatched
    declarations raise an `ArgumentError`; `x0`/`P0` stay tied across regimes
    as they are for an ungrouped SLDS
  * With `depends_on` unset, every entry point takes its original code path
- Public allocating `elbo(model, y; ...)` for all three models (Gaussian LDS
  with `ux`/`uy` keywords, Poisson LDS with Newton-smoother keywords, SLDS
  with an `rng` keyword since its E-step consumes a posterior sample). Runs
  one E-step and evaluates the ELBO at the resulting posterior, the same
  quantity `fit!` reports per iteration,  without requiring the private
  workspace structs the `elbo!` variants take (#139)
- `loglikelihood(slds, y)` now throws an informative error (the marginal is
  intractable for a switching model; use `elbo`) instead of a raw
  `MethodError`, mirroring the Poisson LDS (#139)
- Composable Normal-Inverse-Wishart prior on the initial latent state via a new
  `GaussianStateModel` field `x0_prior::Union{Nothing,MNPrior}` (the mean half),
  paired with the existing `P0_prior::IWPrior` (the covariance half). The initial
  state `x₁ ~ N(x0, P0)` is an intercept-only regression, so its NIW prior is the
  same `MNPrior` + `IWPrior` composition used for `[A b]`/`Q` and `[C d]`/`R` —
  no bespoke prior type. Construct the mean half with the exported
  `x0_mean_prior(μ₀; κ₀)` helper; the M-step then does
  `x0 = (Σγ·x₁ + κ₀ μ₀) / (Σγ + κ₀)` and folds `κ₀(x0-μ₀)(x0-μ₀)'` into the IW
  scale. With `κ₀ → 0` (and no `P0_prior`) it reduces exactly to the previous MLE
  update

### Changed
- `AbstractStateModel` gained an intermediate supertype,
  `AbstractGaussianStateModel`, for state models with a linear-Gaussian
  transition. `GaussianStateModel` and `LQRStateModel` are its subtypes,
  and the drivers, emission kernels, workspaces and aggregators now dispatch on
  it rather than on `GaussianStateModel`. Existing behaviour is unchanged; a new
  state model plugs in by supplying the state half of the log-density, gradient,
  curvature, ELBO and M-step.
- The emission kernels `observation_loglikelihood!`, `observation_gradient!` and
  `observation_hessian!` take the observation model rather than the enclosing
  `LinearDynamicalSystem`, which is what lets a composite emission call them once
  per member. They are unexported internals; no public API changed.
- `ParameterGrouping.cell_obs` is now one variant-index vector per observation
  model rather than a single one. Also internal.
- **Breaking:** parameter names no longer stand in for the group they are fitted
  with. `depends_on = (C = session, R = session)` was shorthand for grouping the
  whole `[C d D]` regression; it is now an error, and the members must be named
  — `(C = session, d = session, D = session, R = session)`. `:A`/`:b`/`:B` the
  same. A model with no observation input has no `D` to fit, so `(C, d)` is the
  whole group there. The old spelling reads as a claim about `C` alone while
  quietly fitting `d` and `D` per group as well, which is exactly the kind of
  mistake the check now catches. `group_labels` / `group_parameter` /
  `set_group_seeds!` are unaffected: they look a parameter up rather than
  declaring anything, so an individual name is still what they want
- **Poisson emission M-step now solves each neuron's parameters separately by
  Newton**, replacing the single LBFGS over all `obs_dim × (latent_dim + 1 +
  uy_dim)` parameters at once. The Q-function separates over the rows of
  `[C d D]` — no term couples two neurons, the matrix-normal prior included —
  and each row's problem is strictly convex, so the two solvers maximise the
  same unique optimum. Newton gets there in a handful of exact-curvature steps
  from the previous M-step's warm start instead of 25-40 limited-memory ones,
  which on a 200-neuron, 16-latent, 100-bin fit is the difference between ~35
  and ~4 sweeps over the trials. Every row backtracks on its own objective, so
  a badly scaled neuron cannot hold up the rest, and a row whose full Newton
  step promises less than the tolerance stops being solved for — which is what
  keeps a unit some session never recorded (optimum at `d = -∞`) from charging
  the others for its iterations. The previous solver is kept as
  `_update_observation_model_lbfgs!`, and the two are checked against each
  other in the tests
  * Fits are not bit-identical to previous versions: the emission M-step
    reaches a slightly *better* iterate than LBFGS's stopping rule allowed,
    so the EM trajectory differs. The ELBO stays monotone
- The banded LAPACK `pbsv` path in `block_tridiagonal_solve_spd!` now covers
  block sizes up to 32 rather than 8. Measured on a 100-block system it is
  2.1× faster than the general block-Thomas solve at block size 4, 1.5× at 16
  and 1.1× at 32, only losing by 48 — the old cutoff left the whole useful
  latent-dimensionality range on the slower path

- **Breaking:** the previously exported (but unused) `Data` struct is now a
  private, validated container for multi-trial observations + `ux`/`uy` inputs.
  Public entry points (`fit!`, `smooth`, `loglikelihood`) accept plain arrays —
  a `(obs_dim, T)` matrix, a `(obs_dim, T, ntrials)` array, or a vector of
  per-trial matrices, with `ux`/`uy` in the same shape family — and construct
  a `Data` at the boundary, which is the single shape/dimension validation
  site (observation rows are now checked against `obs_dim` up front). The
  multi-trial backend (`estep!`, multi-trial `smooth!`, the sufficient-stats
  aggregators, `_fit_tridiag!`) consumes `Data` instead of threading
  `y`/`ux`/`uy` triples through every signature (#139)
- `fit!(slds, y)` now validates observations through `Data` like the other
  entry points (dimension mismatches throw a clean `DimensionMismatchError`
  upfront instead of failing deep in the smoother) and accepts the
  `(obs_dim, T, ntrials)` array form (#139)
- `smooth` (public, allocating) now accepts `ux`/`uy` keywords on the Gaussian
  path and all three observation shapes on both the Gaussian and Poisson
  paths; multi-trial input returns per-trial vectors, matrix input returns
  matrices as before (#139)
- **Breaking:** `elbo(slds, y)` is now deterministic. It infers `q(x)` and
  `q(z)` by the same coordinate ascent as `smooth(slds, y)` and returns that
  call's `elbo` field, rather than running one Monte-Carlo E-step off a joint
  draw from `q(x)`. It no longer takes an `rng`, and takes `smoothing_iters` /
  `tol` / `progress` instead; the value is a converged bound rather than one
  matching `fit!`'s first noisy trace entry
- **Breaking:** `loglikelihood(slds, y)` returns the ELBO instead of throwing.
  The exact marginal `log p(y)` is still intractable for a switching model
  (it needs a sum over all `K^T` regime sequences), so the returned value is a
  variational lower bound — comparable across models fit to the same data, but
  not a likelihood
- **Breaking:** renamed the control-input arguments `latent_inputs`/`obs_inputs`
  to `ux`/`uy` across the public API (keywords on `fit!`/`rand`, positional on
  `smooth!`/`estep!`) (#139)
- **Breaking:** renamed the `LinearDynamicalSystem` fields
  `state_input_dim`/`obs_input_dim` to `ux_dim`/`uy_dim` to match (#139)
- Multithreading now uses OhMyThreads.jl (`tforeach`/`tmapreduce`) instead of
  `Base.Threads` (`@threads`/`@spawn`); OhMyThreads is a new dependency (#143)
- Deduplicated the per-observation-model complete-data log-likelihood, gradient,
  and Hessian implementations (Gaussian / Poisson / SLDS-weighted) into shared
  kernels in `continuous_latents.jl`. The emission-specific pieces are now single
  dispatch points (`obsloglikelihood!`, `observationgradient!`, and the Hessian
  emission block), the affine transition residual is defined in exactly one
  place, and kernel signatures follow a uniform `f!(out, ws, model, x, y, ...)`
  convention — a new observation model plugs in with one method per kernel
  (#135, #136, #141)
- Reworked the monolithic ~90-field `SmoothedWorkspace` into modular components
  (`BlockTridiagonalWorkspace`, `SmoothConstants`, `NewtonBuffers`,
  `RegressionBuffers`, `ElboBuffers`, `TDAggBuffers`, `BatchedBuffers`) and
  unified the dev-facing function handles across the Gaussian, Poisson, and
  SLDS paths (#144)
- `loglikelihood(lds, y)` now computes the observation-independent half of the
  Kalman filter (innovation covariances and gains) once and shares it across
  trials, uses the positive-definite-by-construction information-form update
  (`info_update!`) from the retired Kalman path, supports ragged trial
  lengths, and accepts `ux`/`uy` input keywords. Models with input matrices
  (`B`/`D` with nonzero columns) now **require** the matching input
  sequences — previously inputs were silently ignored, giving a wrong
  likelihood

### Performance
- `block_tridiagonal_inverse_logdet!` replaces its second (UL) sweep and the
  per-block factorisation that followed with the Kalman-smoother covariance
  recursion `Σᵢ₋₁,ᵢ₋₁ = Mᵢ₋₁⁻¹ - Dᵢ Σᵢ,ᵢ₋₁` read off the forward sweep's
  cached Cholesky factors — one factorisation per block where there were
  three. ~1.65× on the kernel, which is `O(T · D³)` and runs once per trial
  per E-step, so it dominates a fit at larger latent dimensionality (8.9 ms →
  5.4 ms per trial at `latent_dim = 32`, `T = 100`)
- The Poisson emission kernels are batched over a whole trial instead of
  looping over timesteps:
  * `hessian!` forms `C' diag(λₜ) C` for every `t` as one `gemm` over the
    `D(D+1)/2` distinct entries of the symmetric block, which also halves the
    arithmetic (12.2 ms → 0.4 ms per trial at `obs_dim = 200`, `latent_dim =
    16`, `T = 100`)
  * `Q_obs!` forms the linear predictor and the variance correction
    `ρᵢₜ = ½ cᵢ' Pₜ cᵢ` the same way (3.1 ms → 0.5 ms at the same size), and
    short-circuits the `log Γ(y+1)` normaliser at counts of 0 and 1, which at
    typical bin widths is almost all of the data
  * A `PoissonBatchBuffers` field on `SmoothWorkspace` holds the scratch,
    allocated on first use so a Gaussian fit never pays for it
- The SLDS emission Hessian uses the same batched Poisson kernel as the single
  LDS. `hessian!` for an SLDS sums `-γₖ(t)·C' diag(λₜ) C` over regimes, which is
  `O(K · N · D² · T)` and runs on every Newton step of every trial's smooth, on
  every E-step — the dominant cost of a Poisson SLDS fit. The per-regime
  responsibilities fold into the rates before the `gemm`, so the weighted
  curvature costs what the unweighted one does: 12.0 ms → 0.63 ms per
  `hessian!` call at `K = 2`, `obs_dim = 200`, `latent_dim = 16`, `T = 100`, and
  1.26 s → 0.50 s per EM iteration on an 8-trial fit of that size. The
  Gaussian path keeps the per-timestep kernel, whose curvature is a cached
  `O(D²)` axpy per timestep and has nothing to batch
- Together with the Newton M-step, a Poisson EM iteration on a 60-trial,
  200-neuron, 16-latent, 100-bin problem went from 5.4 s to 0.97 s, and the
  fraction of the iteration that runs in parallel rose from about half to
  nearly all of it — the previous LBFGS objective was evaluated on a single
  thread while only its gradient was chunked across the workspace pool

### Removed
- Stale one-off profiling scripts under `benchmark/profiling/` (#144)
- The retired information-form Kalman/RTS smoother EM machinery
  (`src/stats/kalman.jl`: the `_fit_kalman!` driver with its E/M-step, ELBO,
  and sufficient-statistics code, plus the internal `KalmanWorkspace`). It had
  not been a selectable `fit!` backend since v0.4.0; the filter it contributed
  now lives behind `loglikelihood` (see Changed). `marginal_loglikelihood`
  remains as an internal alias of `loglikelihood`
- The internal `tol_PD` / `id_PD` eigen-floor helpers. The filter wraps the
  model covariances as strict `PDMat`s instead. — a genuinely non-PD `Q`/`R`/
  `P0` now fails.

### Fixed

- A noise version's `Σ⁻¹` in the inverse-LQR M-step was looked up by the
  *structural* version rather than by the model that uses it. Wherever the two
  groupings differ — `tied_params = [:structure]` with the noise left free, or a
  `depends_on` whose structural and noise groups are not the same partition —
  every noise version took the first model's `Σ`, so the objective was
  mis-specified while staying finite and letting EM keep moving. The assumption
  behind it holds for `depends_on`, where cells sharing a parameter alias one
  array, and fails for an `SLDS`, whose discrete states hold separate arrays.


- ELBO monotonicity assertions now scale their tolerance to the bound's own
  magnitude rather than using a fixed `1e-6`. The sufficient statistics are
  accumulated in parallel chunks, so summation order — and with it the last few
  digits of every M-step — depends on the thread count. The result stays
  deterministic for a given count (repeated fits agree bit for bit), but the
  Gaussian+Poisson composite fit was monotone on one thread and dipped by ~6e-4
  on two, purely from reassociation, which EM then amplified into a different
  local optimum tens of nats away. The threshold was tighter than parallel
  floating point can promise, not a symptom of a race. `SSDTest.elbo_monotone`
  is the shared predicate; `test_em_monotone` takes `rtol` in place of `tol`.

- A grouped (`depends_on`) SLDS with a **Poisson** emission threw
  `BoundsError` out of the first M-step, so no such fit could run at all. The
  grouped SLDS M-step read `cell_slot[_G_R]` before branching on the emission
  type, and `R` is a group only on the Gaussian side — `_group_names` gives a
  Poisson emission `(:C,)` alone, so its `cell_slot` is one entry shorter and
  that index is off the end. It is now read inside the Gaussian branch, which
  is the only place its value was ever used. Every grouped-SLDS test was
  Gaussian, which is what let it through; there is now a Poisson one covering
  the plain grouped fit and the `tied_params = (:C, :d)` tie
- A grouped (`depends_on`) fit that pooled a regression over units with
  *different* noise versions — e.g. `depends_on = (R = session,)` with one
  emission over all sessions — solved the ordinary pooled normal equations,
  which do not maximize the ELBO when the residual covariance is not shared.
  Those cases now go through the generalized-least-squares solve described
  under Added; a version whose units do share a covariance keeps the cheap
  pooled path, which is the same estimator
- The documentation build failed: `set_group_seeds!` is exported and carries a
  docstring but was not in any `@docs` block, so Documenter raised both
  `missing_docs` and the unresolved `@ref`s pointing at it
- Multi-trial `rand(lds, tsteps_per_trial)` threw
  `Attempted to capture and modify outer local variables` instead of sampling.
  The per-trial parameter vectors were assigned from two branches of an `if`
  and then captured by the `tforeach` sampling closure, so Julia boxed them and
  OhMyThreads rejected the closure outright. They are now built in a helper, so
  each name is assigned once
- `fit!(slds, y; tie_emissions=true)` fitted the shared Gaussian emission from an
  uninitialized workspace, usually throwing `PosDefException` from the Cholesky
  in `_aggregate_td_suff_stats!` and otherwise returning nonsense. The
  unit-weight aggregator seeds its buffers from the data-only constant blocks
  (`Σ y y'`, `Σ y`, the observation count, the `uy` blocks), which only the
  LDS/PLDS `fit!` entry points fill — the SLDS never reaches them, because its
  own M-step goes through the weighted aggregator, which needs no constants.
  Both the plain and the grouped tied-emission updates now fill them first
- SLDS `forward_backward` could produce `NaN`s when a regime received ~no
  responsibility at trial starts: its initial-state effective count `init_n`
  underflowed toward zero, so `x0 = init_xy/init_n` and `P0 = S0/init_n` blew up
  to `±Inf`/`NaN`, poisoning `dl.logL` and the whole chain posterior. Setting the
  new initial-state NIW prior (`x0_prior` + `P0_prior`) makes the update degrade
  to the prior (`x0 → μ₀`, `P0 →` its IW mode) instead of dividing by ~0
- SLDS ELBO computation (incorrect sign, among other errors); correctness is now
  tested via the K=1 SLDS ≡ LDS equivalence (#145)
- SLDS posterior sampling drew from the marginals of `q(x)` (a mean-field
  approximation) instead of the joint smoothed posterior (#145)
- SLDS complete-data log-likelihood was inconsistent with the LDS
  implementations; fixed by deduplicating into the shared kernels, with new
  tests against Distributions.jl (#135)
- Poisson LDS ELBO omitted the matrix-normal prior term on the stacked dynamics
  `[A b B]` (#146)
- PPCA M-step computed the `σ²` update from the stale `W` instead of the freshly
  updated one (#147)
- The backtracking line search's cubic interpolation always stepped to the local
  minimizer of the interpolant, even when maximizing (#147)
- `validate_probvec` used a tolerance that could give wrong results for
  lower-precision element types (e.g. `Float32`) (#147)
- `tol_PD` threw a method error when the `tol` keyword did not match the matrix
  element type (#147)
- The LDS model-selection docs example could select the wrong latent
  dimension (#148)

## [0.4.1] - 2026-07-07

### Added
- Add `tview` helper to fix JET errors
- LineSearches added as a new dep, since `Optim` no longer re-exposes `HagerZhang` (#89)

### Changed
- Tests and code now use `Optim` v2 API (#89)
- Updates `Optim` lower bound `2` (#89)
- `Optim` v2's `LBFGS`+`HagerZhang` line search converges to marginally different values for the Poisson observation M-step (~1e-5 magnitude) than v1 did (#89)
- `Symmetrize!` now returns a `Symmetric` matrix (#130)

### Fixed
- Re-enables JET testing after fixing false positives. (#124)
- Fixes lower bound of Julia to 1.10 (was 1.11) (#89)
- Enforced a stable A matrix in the SLDS tests to fix flakyness in CI testing. (#130)
- Enforces symmetry in certain SLDS statistics causing a non-PD issue. (#130)

## [0.4.0] - 2026-07-03

### Added

- CHANGELOG.md to track version history
- Benchmarking CI workflow to track performance over time
- Centralized exports in StateSpaceDynamics.jl main module
- Custom exception types with improved error messages:
  - `DimensionMismatchError` for dimension validation
  - `NotPositiveDefiniteError` for matrix validation
  - `NotSymmetricError` for symmetry checks
  - `InvalidProbabilityVectorError` for probability vector validation
  - `NumericalStabilityError` for numerical issues
- Matrix-normal priors (`MNPrior`) on the stacked dynamics `[A b B]` and
  emission `[C d D]` matrices, giving a full MNIW MAP when paired with `IWPrior`
- Support for exogenous inputs: a dynamics input matrix `B` (`B·u`) and an
  observation input matrix `D` (`D·v`), with explicit `b` / `d` bias vectors
- Hand-rolled Newton smoother (`newton_smooth!`) with a backtracking line
  search for the non-conjugate (Poisson) observation path
- QuickStart example/tutorial
- Auto-formatting CI workflows (`Format.yml`, `Format-PR.yml`)

### Changed

- Refactored model validation system with descriptive exceptions
- Improved error messages across validation functions
- Consolidated all package exports into main module file
- Refactored block tridiagonal inverse implementation
- Renamed the `PoissonObservationModel` field `log_d` to `d`, adopting the
  canonical log-link `λ = exp(C x + d)`
- Standardized `fit_bool` layout: length 6 for the Gaussian path
  (`[x0, P0, A&b&B, Q, C&d&D, R]`) and length 5 for the Poisson path
  (`[x0, P0, A&b, Q, C&d]`)
- Reorganized the LDS source tree, extracting shared emission-agnostic code out
  of `gaussian.jl` into `common.jl` (parameter extraction / FilterSmooth init),
  `simulate.jl` (sampling), `dynamics.jl` (state M-step and state ELBO term), and
  `suff_stats.jl` (sufficient-statistics aggregation); moved the block-tridiagonal
  kernel into `block_tridiagonal.jl`, control-input validation into the validation
  module, and `Base.show` methods into `show.jl`
- Substantially optimized the multi-trial EM hot path: sufficient-statistics
  aggregation that is O(1) in trial length `T` and trial count `N`, a shared
  smoothed-covariance cache for equal-length trials, and an allocation-minimal
  block-tridiagonal smoother
- Clarified the log-likelihood API: the complete-data `log p(x, y)` given a
  trajectory is now `joint_loglikelihood(x, lds, y)`, while `loglikelihood(lds, y)`
  is the marginal (observed-data) `log p(y); a method of `StatsAPI.loglikelihood`,
  consistent with `loglikelihood(ppca, X)`. The marginal throws for Poisson LDS
  (intractable). Replaces the former `filter_loglikelihood`.

### Removed

- **Refocused the package on Linear Dynamical Systems.** Removed the Hidden
  Markov Model, Mixture Model, and standalone emission/regression model families
  along with their tests, documentation, examples, and benchmarks. Specifically:
  - Hidden Markov Models and GLM-HMMs: `HiddenMarkovModel`, `viterbi`,
    `class_probabilities`, the switching Gaussian/Poisson/Bernoulli regression
    models, and AutoRegressive HMM (ARHMM) support
  - Mixture Models: `GaussianMixtureModel`, `PoissonMixtureModel`
  - Emission / regression models: `EmissionModel`, `GaussianEmission`,
    `RegressionEmission`, `GaussianRegressionEmission`,
    `BernoulliRegressionEmission`, `PoissonRegressionEmission`,
    `AutoRegressionEmission`
- The Kalman/RTS smoother as a selectable E-step backend for `fit!` (the
  `kalman_filter` flag on `LinearDynamicalSystem`). All Gaussian fitting now uses
  the block-tridiagonal MAP path. The Kalman filter implementation is retained
  internally for the marginal log-likelihood `loglikelihood(lds, y)`.

### Fixed

- Formatter issues in test suite
- Documentation consistency across modules
- Double-exponential bug in the Poisson observation rate (previously
  `exp(C x + exp(log_d))`, now `exp(C x + d)`)

## [0.3.0] - 2025-11-12

### Added

- Inverse-Wishart priors for covariance matrices (IWPrior)
- Support for MAP estimation with priors on Q, P0, and R matrices
- PoissonLDS prior functionality
- JET.jl static analysis integration in CI
- Comprehensive test suite for prior-based estimation

### Changed

- Refactored LDS code structure for better maintainability
- Split LDS implementations into separate files (gaussian.jl, poisson.jl, types.jl)
- Improved test organization with shared utilities

### Fixed

- Block tridiagonal inverse numerical stability
- Test runner organization

## [0.2.0] - 2024-06-18

### Added

- Documentation improvements
- Enhanced plotting capabilities in examples
- DOI badge and updated README

### Changed

- Updated documentation structure
- Improved badges and metadata

## [0.1.0] - 2024-04-10

### Added

- Initial release of StateSpaceDynamics.jl
- Core implementations:
  - Linear Dynamical Systems (Gaussian and Poisson observations)
  - Hidden Markov Models (Gaussian, Poisson, ARHMM)
  - Mixture Models (Gaussian, Poisson)
  - Switching Linear Dynamical Systems (SLDS)
  - HMM-GLMs (Gaussian, Poisson, Bernoulli)
- Inference algorithms:
  - Kalman filtering and RTS smoothing
  - Laplace approximation for non-conjugate models
  - EM algorithm for parameter estimation
  - Forward-backward algorithm for HMMs
  - Viterbi algorithm for state sequences
- Utilities:
  - K-means initialization
  - Block tridiagonal matrix operations
  - Covariance matrix stabilization
  - Probabilistic PCA preprocessing
- Validation framework
- Comprehensive test suite
- Documentation and examples
- Benchmarking suite

[Unreleased]: https://github.com/depasquale-lab/StateSpaceDynamics.jl/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/depasquale-lab/StateSpaceDynamics.jl/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/depasquale-lab/StateSpaceDynamics.jl/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/depasquale-lab/StateSpaceDynamics.jl/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/depasquale-lab/StateSpaceDynamics.jl/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/depasquale-lab/StateSpaceDynamics.jl/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/depasquale-lab/StateSpaceDynamics.jl/releases/tag/v0.1.0
