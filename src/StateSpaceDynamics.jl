module StateSpaceDynamics

import HiddenMarkovModels as HMMs

using Distributions
using LinearAlgebra
using PDMats
using Random
using SparseArrays

using Optim: Optim, optimize, BFGS, LBFGS
using LineSearches: BackTracking, HagerZhang, InitialStatic, LineSearchException
using ProgressMeter: Progress, next!, finish!
using SpecialFunctions: digamma, erfc, erfcx, loggamma
using Statistics: mean
using StatsAPI: StatsAPI
import StatsAPI: loglikelihood, fit!, nobs, nullloglikelihood, r2

using OhMyThreads: tforeach, tmapreduce
using PrecompileTools: @setup_workload, @compile_workload
using Base.Iterators: partition
using Base: show

# Model-agnostic numerical kernels (no package types — reusable primitives).
include("numerics/linalg.jl")
include("numerics/reduction.jl")           # trial chunking fixed by trial count
include("numerics/optimization.jl")        # line search + Newton
include("numerics/block_tridiagonal.jl")   # BTD workspace + solver/inverse
include("numerics/cov_update.jl")          # info_update! + CovUpdateCache
include("numerics/riccati.jl")             # LQR gain/affine sweeps + their adjoint
include("numerics/first_passage.jl")       # racing diffusions: a change's prior
include("numerics/changepoint.jl")         # exact changepoint E-step (two-filter)
include("numerics/mixture.jl")             # exact mixture E-step, on the changepoint's filter
include("numerics/rqspline.jl")            # monotonic rational-quadratic splines

# Conjugate priors — defined first because model structs reference IWPrior/MNPrior
# in their field type annotations.
include("stats/priors.jl")

# Kernel priors: weighted-kernel covariances with a multi-level hyperprior on
# the weights. Model-agnostic; the emissions that use them come later.
include("stats/kernel_hierarchy.jl")
include("stats/kernel_prior.jl")
include("stats/kernel_spectral.jl")                # eigenmode spectra (Matérn, neural field)
include("stats/kernel_scale_correlation.jl")
include("stats/kernel_covariance_prior.jl")      # kernel-mean inverse-Wishart priors on Q, R
include("stats/kernel_dynamics_prior.jl")       # kernel row/column matrix-normal prior on A

# Model definitions + inference-state containers.
include("lds/types.jl")                             # abstract types, model structs, SLDS
include("lds/workspaces.jl")                        # FilterSmooth / SufficientStatistics / workspaces
include("lds/lqr_hold.jl")                          # infinite-horizon (hold) DARE primitives
include("lds/lqr_types.jl")                         # inverse-LQR state model + derived cache
include("lds/lqr_causal.jl")                        # causal (closed-loop) inverse-LQR mode
include("lds/parameter_groups.jl")                  # `depends_on` -> per-group parameter variants
include("lds/fit_diagnostics.jl")                    # read-only checkpoint summaries
include("lds/holdout.jl")                           # held-out ELBO trace + early stopping
include("utils/show.jl")
include("utils/validation.jl")

# Shared latent inference machinery.
include("stats/preprocessing.jl")           # PPCA (standalone model)
include("stats/sufficient_statistics.jl")
include("stats/simulate.jl")
include("stats/null_models.jl")

# latents models (LDS, PLDS, SLDS) + inference machinery (E-step).
include("lds/continuous_latents.jl")                # state-model Q-term + state M-step
include("lds/lqr_latents.jl")                       # inverse-LQR E-step kernels

# Observation models + composite / standalone models.
include("lds/gaussian_observations.jl")
include("lds/kernel_observations.jl")               # C = Φ H, with or without a kernel prior on H
include("lds/spline_gaussian_observations.jl")  # Gaussian ∘ monotonic warp (manifold discovery)
include("lds/poisson_observations.jl")
include("lds/poisson_emission_mstep.jl")            # row-wise Newton emission M-step
include("lds/composite_observations.jl")            # several emissions on one latent state

# Grouped (`depends_on`) M-step + ELBO machinery, shared by LDS / PLDS / SLDS.
include("lds/grouped_em.jl")

# Fitting Functions
include("lds/fit_LDS.jl")
include("lds/fit_kernel_LDS.jl")        # start + gauge step for the kernel-prior emissions
include("lds/fit_spline_LDS.jl")        # ECM driver for the spline-Gaussian emission
include("lds/fit_spline_composite.jl")  # ... and for warped members of a composite
include("lds/fit_PLDS.jl")
include("lds/gaussian_variational.jl")
include("lds/affine_gauge.jl")
include("lds/nuisance_block.jl")      # a held nuisance block beside a Gaussian LDS
include("lds/fit_SLDS.jl")
include("lds/fit_slds_spline.jl")       # ... and for a warped emission in an SLDS
include("lds/fit_kernel_SLDS.jl")       # ... and for a constrained or kernel-prior emission shared by its regimes

# Inverse-LQR M-step + driver glue. After the drivers, since it specialises
# their `estep!` / `elbo!` / `mstep!` / `fit!` hooks.
include("lds/lqr_mstep.jl")
include("lds/lqr_switches.jl")   # known epoch boundaries: bridges, entries, gated references
include("lds/slds_lqr.jl")     # inverse-LQR discrete states in an SLDS
include("lds/fit_LQR.jl")
include("lds/lqr_terminal.jl")
include("lds/slds_lqr_terminal.jl")
include("lds/slds_boundaries.jl")   # exit bridges between discrete states
include("lds/slds_sample_boundaries.jl")   # `rand` with boundary factors

# ELBO split by trial. Last of the LDS files: it dispatches on every state model
# above, so its signatures need all of their types to exist.
include("lds/trial_elbo.jl")

# At most one change of dynamics per trial: exact EM.
include("lds/changepoint_timing.jl")
include("lds/changepoint_lds.jl")
# One of several LDSs for each whole trial: exact EM, on the changepoint's functions.
include("lds/mixture_lds.jl")

# Group priors across fits (docs/dev/group-priors/PLAN.md): the exact marginal
# curvature of one fit, and summaries of its kernel prior's weights.
include("lds/marginal_information.jl")
include("stats/weight_information.jl")
include("stats/mean_information.jl")
include("group/types.jl")
include("group/fit_group.jl")
include("group/calibrate.jl")

# Errors/Exceptions/Validations
export validate_SLDS, validate_LDS, validate_probvec
export DimensionMismatchError, NotPositiveDefiniteError, NotSymmetricError
export InvalidProbabilityVectorError, NumericalStabilityError

# Models and Types
export ProbabilisticPCA, SLDS, LinearDynamicalSystem
export set_boundaries!
export ChangepointLDS, ChangepointJump, changepoint_lds
export AbstractChangepointHazard, ChangepointHazard, ChangepointDiffusion
export MixtureLDS, mixture_lds, MixtureWeights, reorder_states!
export set_schedule_boundaries!, set_gref_gate!, LQRSwitch
export AbstractStateModel, AbstractGaussianStateModel, AbstractObservationModel
export GaussianStateModel, GaussianObservationModel, PoissonObservationModel
export SplineGaussianObservationModel
export CompositeObservationModel
export IWPrior, MNPrior, RidgePrior, x0_mean_prior, transition_prior
export banded_transition, banded_transition_prior, median_dwell_stay

# Kernel priors
export Kernel, KernelPrior, ScaleCorrelation, CorrelationFamily, KernelIWPrior
export KernelMNPrior, MNMeanBasis, dynamics_posterior, mean_coefficients
export KernelInputPrior, input_posterior
export fit_kernel_weights!, kernel_weights, kernel_covariance, kernel_evidence
export kernel_unit_steps
export ConstrainedGaussianObservationModel, KernelGaussianObservationModel
export ConstrainedKernelGaussianObservationModel, StructuredGaussianObservationModel
export LoadingPosterior, emission_posterior
export shared_emission_slds, regime_priors, kernel_priors
export NuisanceBlock,
    NuisanceLDS, NuisanceNoisePrior, NuisanceDynamicsPrior, joint_model, nuisance_cross

# Group priors across fits (docs/dev/group-priors/PLAN.md)
export information_cache, marginal_nll, marginal_score, transform_latents!
export weight_summary, weight_loglik, weight_profile, offset_summary
export set_given_prior!, clear_given_prior!
export observed_information_mul, observed_information_mul!, observed_information
export mean_design, mean_summary, laplace_objective
export fit_group, group_contrast, calibrate_summaries
export prior_state, seed!

# Monotonic rational-quadratic splines (the normalizing-flow layer of a
# `SplineGaussianObservationModel`; usable on their own).
export MonotonicWarp, refresh_knots!, copy_warp!
export warp_forward, warp_inverse, warp_apply!, warp_unapply!
export warp_bounds, warp_bins, warp_channels, warp_nparams, is_identity_warp
export CovUpdateCache
export FitTrace
export parameter_diagnostics

# Inverse LQR
export LQRStateModel, LQRFitFlags, cost_schedule, refresh!
export free_state_model, hold_state_model, causal_state_model, CausalOptions, plant_dim
export lqr_matrix, symplectic_matrix, symplectic_form, symplectic_defect
export lqr_parameters, riccati_solution, closed_loop_dynamics, rescale_costate!
export simulate_lqr, lqr_riccati_sequence, terminal_logz, terminal_normalizer

# Ancillary parameter dependencies (`depends_on`)
export group_labels, group_parameter, group_variant, set_group_seeds!, set_depends_on!

# Utilities
export block_tridgm
export valid_Σ, gaussian_entropy
export random_rotation_matrix
export print_full
export info_update!
export tview

# Common functions
export rand, smooth, fit!, loglikelihood, elbo, elbo!, trial_elbos

export AffineNullModel
export r2, nobs, nullloglikelihood

include("precompile.jl")

end
