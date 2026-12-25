using Aqua
using CSV
using DataFrames
using Distributions
using ForwardDiff
using JET
using JuliaFormatter
using LinearAlgebra
using MAT
using Optim
using PDMats
using Pkg
using Printf
using Random
using StableRNGs
using StateSpaceDynamics
const SSD = StateSpaceDynamics
using SparseArrays
using Statistics
using StatsFuns
using SpecialFunctions
using Test

# Run docs/examples headless (no display window).
ENV["GKSwstype"] = "100"

# In-repo sub-package of assertion helpers shared by `docs/examples/`
# tutorials. Pattern lifted from HiddenMarkovModels.jl's `HMMTest`.
Pkg.develop(; path=joinpath(dirname(@__DIR__), "libs", "SSDTest"))
using SSDTest

@testset verbose = true "StateSpaceDynamics.jl" begin
    # Package-wide quality tests
    @testset verbose = true "Package Quality" begin
        #=
        `test/Manifest.toml` is gitignored, so a Julia upgrade (or any fresh
        resolve) can silently re-point StateSpaceDynamics at a *registry*
        release instead of this working tree. Every API newer than that
        release then surfaces as an `UndefVarError`/`MethodError` deep in an
        unrelated testset, and the breakage reads as a code bug rather than
        an environment one. Fail once, here, with the actual cause instead.
        =#
        @testset "Testing this working tree" begin
            @test normpath(pkgdir(StateSpaceDynamics)) == normpath(dirname(@__DIR__))
        end

        @testset "Aqua.jl" begin
            Aqua.test_all(StateSpaceDynamics; ambiguities=false)
            @test isempty(Test.detect_ambiguities(StateSpaceDynamics))
        end

        @testset "Code Formatting" begin
            @test JuliaFormatter.format(StateSpaceDynamics; verbose=false, overwrite=false)
        end

        @testset "JET.jl Code Linting" begin
            # Skip pre-release versions of Julia, which JET does not yet support.
            if (v"1.11" <= VERSION) && isempty(VERSION.prerelease)
                JET.test_package(StateSpaceDynamics; target_modules=(StateSpaceDynamics,))
            end
        end
    end

    # Linear Dynamical Systems Tests
    @testset verbose = true "Linear Dynamical Systems" begin
        include("LinearDynamicalSystems/SLDS.jl")
        @testset "SLDS" begin
            @testset "Validation" begin
                test_valid_SLDS_happy_path()
                test_valid_SLDS_dimension_mismatches()
                test_valid_SLDS_nonstochastic_rows_and_invalid_Z0()
                test_valid_SLDS_mixed_observation_model_types()
                test_valid_SLDS_inconsistent_latent_or_obs_dims()
                test_SLDS_entry_points_validate()
                test_SLDS_sampling_gaussian()
                test_SLDS_sampling_poisson()
                test_SLDS_deterministic_transitions()
                test_SLDS_single_trial()
                test_SLDS_reproducibility()
                test_SLDS_single_state_edge_case()
                test_SLDS_minimal_dimensions()
                test_SLDS_rand_integer_overload()
                test_valid_SLDS_probability_helper_functions()
            end

            @testset "Gradient and Hessian" begin
                test_SLDS_gradient_numerical()
                test_SLDS_hessian_numerical()
                test_SLDS_gradient_single_timestep_gaussian()
                test_SLDS_gradient_single_timestep_poisson()
                test_SLDS_hessian_single_timestep_gaussian()
                test_SLDS_hessian_single_timestep_poisson()
                test_SLDS_gradient_reduces_to_single_LDS()
                test_SLDS_hessian_block_structure_gaussian()
                test_SLDS_gradient_weight_normalization()
            end

            @testset "Smoothing" begin
                test_SLDS_smooth_basic()
                test_SLDS_smooth_reduces_to_single_LDS()
                test_SLDS_smooth_with_realistic_weights()
                test_SLDS_smooth_consistency_with_gradients()
                test_SLDS_smooth_entropy_calculation()
                test_SLDS_smooth_covariance_symmetry()
                test_SLDS_smooth_different_weight_patterns()
            end

            @testset "Weighted M-step" begin
                test_weighted_update_initial_state_mean()
                test_weighted_update_A_b()
                test_weighted_update_Q()
                test_weighted_gradient_linearity()
                test_zero_weights_behavior()
            end

            @testset "EM Algorithm" begin
                test_SLDS_sample_posterior_basic()
                test_SLDS_estep_basic()
                test_SLDS_mstep_updates_parameters()
                test_SLDS_fit_runs_to_completion()
                test_SLDS_fit_elbo_generally_increases()
                test_SLDS_fit_multitrial()
                test_SLDS_fit_shapes_and_validation()
                test_SLDS_shared_initial_state()
                test_SLDS_estep_elbo_components()
                test_SLDS_elbo_matches_LDS_marginal_K1()
                test_SLDS_public_elbo()
                test_SLDS_smooth_infer_basic()
                test_SLDS_smooth_infer_shapes()
                test_SLDS_smooth_infer_deterministic_and_modes()
                test_SLDS_smooth_infer_K1()
                test_SLDS_smooth_infer_recovers_distinct_regimes()
                test_SLDS_smooth_infer_cov_and_elbo()
                test_SLDS_num_samples()
                test_SLDS_smooth_elbo_monotone()
                test_SLDS_cov_correction_matches_elbo_hessian()
                test_SLDS_smooth_given_w_validation()
                test_SLDS_loglikelihood_returns_elbo()
                test_SLDS_fit_smoothing_iters()
                test_SLDS_no_priors_zero_prior_logdensity()
                test_SLDS_x0_niw_prior()
                test_SLDS_joint_sample_reproduces_cross_covariance()
            end

            @testset "Poisson SLDS" begin
                test_SLDS_sampling_poisson_extended()
                test_SLDS_gradient_numerical_poisson()
                test_SLDS_hessian_block_structure_poisson()
                test_SLDS_smooth_basic_poisson()
                test_SLDS_estep_basic_poisson()
                test_SLDS_mstep_updates_parameters_poisson()
                test_SLDS_fit_runs_to_completion_poisson()
                test_SLDS_fit_elbo_generally_increases_poisson()
                test_SLDS_fit_multitrial_poisson()
                test_SLDS_poisson_count_validation()
                test_SLDS_poisson_d_interpretation()
                test_SLDS_gradient_weight_normalization_poisson()
                test_SLDS_smooth_infer_poisson()
                test_SLDS_batched_poisson_hessian()
            end

            @testset "Tied parameters and posteriors" begin
                test_SLDS_tied_params_canonicalization()
                test_SLDS_tied_params_poisson()
                test_SLDS_tied_params_gaussian()
                test_SLDS_tied_params_respects_fit_bool()
                test_SLDS_tied_params_each_group()
                test_SLDS_tied_params_elbo_monotone()
                test_SLDS_tied_params_gls_path()
                test_SLDS_tied_params_order_invariant()
                test_SLDS_tied_prior_counted_once()
                test_SLDS_tied_params_x0_P0_noop()
                test_SLDS_tied_params_frozen_group()
                test_SLDS_tied_params_partial_errors()
                test_SLDS_tied_params_partial_prior()
                test_SLDS_smooth_poisson()
                test_SLDS_smooth_recovers_regimes()
            end

            @testset "Control inputs (ux/uy)" begin
                test_SLDS_input_dim_validation()
                test_SLDS_sampling_with_inputs()
                test_SLDS_missing_input_throws()
                test_SLDS_gradient_numerical_with_inputs()
                test_SLDS_hessian_numerical_with_inputs_poisson()
                test_SLDS_fit_with_inputs_gaussian()
                test_SLDS_tied_input_weights()
                test_SLDS_fit_with_inputs_poisson()
                test_SLDS_poisson_cd_prior_with_inputs()
            end

            @testset "Discrete chain prior and warm-up" begin
                test_SLDS_transition_prior_helper()
                test_SLDS_chain_prior_map_closed_form()
                test_SLDS_chain_prior_flat_is_identity()
                test_SLDS_chain_prior_elbo_term()
                test_SLDS_chain_prior_sticky()
                test_SLDS_warmup_estep_mstep()
                test_SLDS_warmup_fit()
            end

            @testset "Banded (left-to-right) chains" begin
                test_SLDS_banded_helpers()
                test_SLDS_banded_mstep_keeps_band()
                test_SLDS_unvisited_row_kept()
                test_SLDS_banded_fit()
            end
        end

        include("LinearDynamicalSystems/GaussianLDS.jl")
        @testset "Gaussian LDS" begin
            @testset "Constructors" begin
                test_lds_with_params()
                test_gaussian_obs_constructor_type_preservation()
                test_gaussian_lds_constructor_type_preservation()
                test_gaussian_sample_type_preservation()
                test_gaussian_fit_type_preservation()
                test_gaussian_loglikelihood_type_preservation()
            end

            @testset "Smoothing" begin
                test_Gradient()
                test_Hessian()
                test_smooth()
            end

            @testset "Log-likelihood" begin
                test_joint_loglikelihood_matches_mvnormal()
                test_gaussian_gradient_nondiag()
                test_gaussian_hessian_nondiag()
            end

            @testset "EM Algorithm" begin
                test_estep()
                test_initial_observation_parameter_updates()
                test_state_model_parameter_updates()
                test_obs_model_parameter_updates()
                test_initial_observation_parameter_updates(3)
                test_state_model_parameter_updates(3)
                test_obs_model_parameter_updates(3)
                test_EM()
                test_EM(3)
                test_EM_callback()
                test_gaussian_public_elbo()
                test_gaussian_iw_priors_shape_map_and_R_sanity()
                test_x0_niw_prior_map_and_degradation()
                test_gaussian_update_R_matches_residual_cov()
                test_gaussian_weighting_equiv_to_duplication()
                test_td_mn_priors_shrink()
                test_td_with_uy()
                test_td_ragged_multi_trial()
                test_td_ragged_shared_cov_matches_per_trial()
                test_td_weighted_aggregator_matches_unweighted_with_inputs()
                test_mn_prior_type_decoupled_from_model_matrix()
            end
        end

        include("LinearDynamicalSystems/KalmanLDS.jl")
        @testset "LDS smoother + marginal LL" begin
            test_td_covariance_shared_across_trials()
            test_td_shared_cov_matches_per_trial_path()
            test_lds_with_B_input_equivalent_to_bias()
            test_td_fit_with_latent_input()
            test_td_sampling_zero_input_matches_no_input()
            test_multitrial_rand_is_per_trial()
            test_td_fit_missing_u_errors()
            test_marginal_loglikelihood()
            test_marginal_ll_matches_naive_filter()
            test_marginal_ll_with_inputs()
            test_marginal_ll_ragged_trials()
            test_marginal_ll_batched_matches_per_trial()
            test_marginal_loglikelihood_aliases()
        end

        include("LinearDynamicalSystems/PoissonLDS.jl")
        include("LinearDynamicalSystems/GaussianVariational.jl")
        test_gaussian_variational_and_gauge()
        @testset "Poisson LDS" begin
            @testset "Constructors" begin
                test_PoissonLDS_with_params()
                test_pobs_constructor_type_preservation()
                test_plds_constructor_type_preservation()
                test_poisson_sample_type_preservation()
                test_poisson_fit_type_preservation()
                test_poisson_loglikelihood_type_preservation()
            end

            @testset "Smoothing" begin
                test_Gradient()
                test_Hessian()
                test_smooth()
            end

            @testset "Log-likelihood" begin
                test_joint_loglikelihood_matches_distributions()
                test_joint_loglikelihood_multitrial()
                test_newton_objective_is_joint_loglikelihood()
                test_poisson_gradient_nondiag()
                test_poisson_hessian_nondiag()
            end

            @testset "Priors - Poisson LDS" begin
                test_poisson_map_step_improves_Q()
                test_poisson_batched_hessian_matches_kernel()
                test_poisson_qobs_batched_matches_reference()
                test_poisson_log_factorial()
                test_poisson_newton_mstep_matches_lbfgs()
                test_poisson_newton_mstep_zero_count_rows()
                test_poisson_gradient_shape_and_finiteness()
                test_poisson_cd_prior_shrink()
                test_poisson_ab_prior_shrink()
                test_poisson_unstable_init_no_blowup()
            end

            @testset "EM Algorithm" begin
                test_parameter_gradient()
                test_poisson_reductions_layout_independent()
                test_initial_observation_parameter_updates()
                test_state_model_parameter_updates()
                test_initial_observation_parameter_updates(3)
                test_state_model_parameter_updates(3)
                test_EM()
                test_EM(3)
                test_EM_matlab()
                test_poisson_public_elbo()
                test_poisson_latent_inputs()
                test_poisson_obs_inputs()
                test_poisson_map_step_improves_Q()
                test_poisson_gradient_shape_and_finiteness()
            end
        end

        include("LinearDynamicalSystems/ParameterDependencies.jl")
        @testset "Ancillary parameter dependencies" begin
            @testset "Validation" begin
                test_depends_on_validation()
                test_depends_on_validated_at_construction()
                test_override_key_validation()
                test_depends_on_trial_count_and_override()
            end

            @testset "Accessors and partition" begin
                test_group_accessors_and_aliasing()
                test_grouping_is_the_join_of_label_vectors()
                test_grouped_show()
            end

            @testset "Equivalences" begin
                test_single_group_matches_ungrouped()
                test_fully_grouped_matches_independent_fits()
                test_grouped_handles_ragged_trial_lengths()
            end

            @testset "Gaussian fitting" begin
                test_partial_dynamics_dependence()
                test_grouped_elbo_increases_and_recovers_noise()
                test_grouped_smooth_loglikelihood_and_heldout()
                test_grouped_integer_labels_and_priors()
                test_grouped_rand_needs_a_label_for_one_trial()
            end

            @testset "Poisson fitting" begin
                test_grouped_poisson_fit()
            end

            @testset "SLDS fitting" begin
                test_grouped_slds_fit()
                test_grouped_slds_tied_params()
                test_grouped_poisson_slds_fit()
                test_grouped_slds_smooth()
                test_tied_gls_regression()
                test_tied_gls_blocks()
                test_tied_regression_prior_counts_once_per_covariance()
                test_partial_dynamics_dependence_prior_counts_once_per_covariance()
                test_grouped_pooled_regression_under_grouped_noise()
                test_grouped_slds_requires_matching_labels()
            end

            @testset "Trial-parallel execution" begin
                test_SLDS_batched_poisson_loglikelihood()
                test_SLDS_batched_poisson_gradient()
                test_SLDS_smooth_npool_invariant()
                test_SLDS_fit_reproducibility()
                test_SLDS_rng_modes()
            end
        end

        include("LinearDynamicalSystems/SplineGaussianLDS.jl")
        @testset "Spline-Gaussian LDS (manifold discovery)" begin
            @testset "Monotonic RQ spline kernel" begin
                test_warp_identity_at_zero()
                test_warp_monotone_and_invertible()
                test_warp_gradient_matches_forwarddiff()
                test_warp_gradient_logjac_counted_once()
                test_spline_mixture_objective_gradient()
                test_warp_bounds_and_construction_errors()
                test_warp_pack_roundtrip()
                test_warp_copy_shape_mismatch()
                test_warp_bin_lookup()
                test_warp_apply_block()
            end

            @testset "Construction and printing" begin
                test_spline_construction_and_validation()
                test_spline_fit_bool_keyword_form()
                test_spline_show()
            end

            @testset "Reduction to the linear model" begin
                test_spline_frozen_warp_matches_gaussian()
                test_spline_identity_warp_scores_as_gaussian()
            end

            @testset "Log-density bookkeeping" begin
                test_spline_elbo_equals_loglikelihood()
                test_spline_trial_elbos_sum()
                test_spline_logprior_enters_elbo()
            end

            @testset "ECM" begin
                test_spline_elbo_monotone()
                test_spline_recovers_warp_and_beats_linear()
                test_spline_R_structure()
                test_spline_smooth_equals_gaussian_on_embedded()
                test_spline_partial_warp_maximization_still_monotone()
                test_spline_fit_bool_freezes()
                test_spline_inputs_and_ragged_trials()
                test_spline_single_trial_matrix_shapes()
                test_spline_sampling_roundtrip()
                test_spline_holdout_and_early_stopping()
                test_spline_rtol_stops_early()
                test_spline_fit_is_reproducible()
                test_spline_grouping_is_rejected()
                test_spline_lqr_state_model_rejected()
                test_spline_three_dim_observations()
                test_spline_float32()
            end

            @testset "Shadow emission, R structure and priors" begin
                test_spline_gaussian_shadow_shares_arrays()
                test_spline_diagonal_R_matches_iw_map()
                test_spline_R_floor_binds_and_warns()
                test_spline_priors_shift_the_fit()
            end

            @testset "Composite emissions" begin
                test_spline_composite_fit()
                test_spline_composite_trial_elbos()
                test_spline_composite_fit_bool()
                test_spline_composite_with_poisson()
            end

            @testset "SLDS" begin
                test_spline_slds_fit()
                test_spline_slds_collapses_distinct_warps()
                test_spline_slds_smooth_tied_params()
                test_spline_slds_entry_points_validate()
            end
        end

        include("LinearDynamicalSystems/MultiObservation.jl")
        @testset "Multiple observation models" begin
            @testset "Construction" begin
                test_multiobs_construction()
                test_multiobs_validation()
                test_multiobs_show()
            end

            @testset "Equivalences" begin
                test_multiobs_matches_stacked()
                test_multiobs_one_em_step_matches_stacked()
                test_multiobs_single_member_matches_bare()
            end

            @testset "Mixed emission types" begin
                test_multiobs_mixed_kernels()
                test_multiobs_mixed_fit()
            end

            @testset "Per-member fit_bool, priors and depends_on" begin
                test_multiobs_fit_bool_per_member()
                test_multiobs_priors_per_member()
                test_multiobs_depends_on()
                test_multiobs_stitching()
            end

            @testset "Inputs and sampling" begin
                test_multiobs_observation_inputs()
                test_multiobs_sampling()
                test_multiobs_sampling_with_inputs()
            end

            @testset "SLDS" begin
                test_multiobs_slds_validation()
                test_multiobs_slds_fit()
                test_multiobs_slds_tied_params()
                test_multiobs_slds_depends_on()
            end
        end

        include("LinearDynamicalSystems/LQRLDS.jl")
        @testset "LQR LDS" begin
            @testset "Structure" begin
                test_lqr_structure()
                test_lqr_regimes_and_schedule()
                test_lqr_construction_errors()
                test_lqr_refresh_and_utilities()
                test_lqr_rescale_costate()
                test_lqr_terminal_normalizer()
                test_lqr_terminal_normalizer_shared_horizons()
                test_lqr_terminal_normalizer_pinned_ragged()
                test_lqr_probe_aggregate_matches_weighted()
                test_lqr_probe_cache()
                test_lqr_ragged_smooth_pool_invariance()
                test_lqr_dimension_and_terminal_score()
                test_lqr_shaping_symmetry()
            end

            @testset "Free mode" begin
                test_lqr_free_construction()
                test_lqr_total_dim_constructor()
                test_lqr_free_matches_gaussian_lds()
                test_lqr_free_fit_flags()
                test_lqr_free_show()
            end

            @testset "E-step" begin
                test_lqr_reduces_to_gaussian_lds()
                test_lqr_multitrial_equivalence()
                test_lqr_ragged_shared_cov_matches_per_trial()
                test_lqr_batched_gradient_matches_per_trial()
                test_lqr_gradient_and_hessian()
                test_lqr_elbo_matches_exact_marginal()
                test_lqr_sufficient_statistics()
                test_lqr_weighted_stats()
            end

            @testset "M-step" begin
                test_lqr_mstep_objective_and_gradient()
                test_lqr_mstep_freezing()
                test_lqr_singular_fitted_psd_rejected()
                test_lqr_plant_only_inputs()
                test_lqr_mstep_preserves_structure()
                test_lqr_em_monotone()
                test_lqr_conditional_mstep_gradient()
                test_lqr_conditional_acceptance()
                test_lqr_rejectable_failures()
                test_lqr_noise_update_closed_form()
                test_lqr_fixed_costate_sigma()
                test_lqr_recovers_parameters()
            end

            @testset "Emissions, sampling and printing" begin
                test_lqr_costate_readout_mask()
                test_lqr_masked_fit_matches_reduced_model()
                test_lqr_poisson_emission()
                test_lqr_composite_emission()
                test_lqr_depends_on()
                test_lqr_qc_scale()
                test_lqr_tracking_control()
                test_lqr_tracking_mstep()
                test_lqr_gref_columns()
                test_lqr_ragged_with_schedule()
                test_lqr_ragged_riccati_terminal()
                test_lqr_terminal_regime_pin()
                test_lqr_terminal_regime_errors()
                test_lqr_sampling()
                test_lqr_simulate_lqr()
                test_lqr_show()
                test_lqr_priors_and_fit_bool()
                test_lqr_single_trial_and_edge_cases()
            end
        end

        include("LinearDynamicalSystems/LQRCostOffsets.jl")
        @testset "LQR per-trial cost schedules" begin
            test_cost_offset_lookup_and_validation()
            test_cost_offset_terminal_logz()
            test_cost_offset_matches_sliced_schedule()
            test_cost_offset_uniform_equals_slice_fit()
            test_cost_offset_ragged_fit()
            test_cost_offset_sampling()
            test_cost_offset_gaussian_emission()
            test_cost_offset_shared_suffix()
            test_cost_offset_shared_suffix_gradient()
        end

        include("LinearDynamicalSystems/GaussianEmissionOptions.jl")
        @testset "Gaussian emission options" begin
            test_r_diagonal_is_the_diagonal_of_the_full_update()
            test_r_diagonal_survives_grouping()
            test_composite_quadratic_keyword()
            test_laplace_composite_matches_exact_and_fits_offsets()
        end

        include("LinearDynamicalSystems/HoldLDS.jl")
        @testset "Hold (infinite-horizon LQR)" begin
            test_hold_dare()
            test_hold_cache()
            test_hold_construction()
            test_hold_gauge()
            test_hold_mstep_gradient()
            test_hold_joint_gradient()
            test_hold_em_recovery()
            test_hold_depends_on()
            test_hold_qc_scale()
            test_hold_slds()
        end

        include("LinearDynamicalSystems/CausalLQR.jl")
        @testset "Causal (closed-loop) LQR" begin
            test_causal_construction()
            test_causal_horizons()
            test_causal_exact_loglikelihood()
            test_causal_sampling()
            test_causal_mstep_gradient()
            test_causal_end_alignment()
            test_causal_noise_update()
            test_causal_em()
            test_causal_depends_on()
            test_causal_qc_scale()
            test_causal_invariances()
            test_causal_recovery()
            test_causal_a_prior()
            test_causal_rejections()
        end

        include("LinearDynamicalSystems/InitialInputs.jl")
        include("LinearDynamicalSystems/InitialPriors.jl")
        @testset "Initial inputs" begin
            test_initial_inputs()
            test_initial_mniw_priors()
            test_lqr_initial_inputs_terminal()
        end

        include("LinearDynamicalSystems/TrialELBO.jl")
        @testset "Per-trial ELBO" begin
            test_trial_elbos_sum_to_elbo()
            test_trial_elbos_ragged_and_inputs()
            test_trial_elbos_single_trial()
            test_trial_elbos_prior_excluded()
            test_trial_elbos_rejects_grouping()
            test_equal_lengths_share_covariance()
            @testset "LQR latents" begin
                test_trial_elbos_lqr()
                test_trial_elbos_lqr_inputs()
                test_trial_elbos_lqr_rejects_grouping()
            end
        end

        include("LinearDynamicalSystems/Holdout.jl")
        include("LinearDynamicalSystems/FitDiagnostics.jl")
        include("LinearDynamicalSystems/FixedObservationIntercept.jl")
        include("LinearDynamicalSystems/KernelEmissions.jl")
        include("LinearDynamicalSystems/RBlocks.jl")
        include("LinearDynamicalSystems/MarginalInformation.jl")
        include("LinearDynamicalSystems/ObservedInformation.jl")
        include("LinearDynamicalSystems/MeanInformation.jl")
        include("LinearDynamicalSystems/NuisanceBlock.jl")
        include("LinearDynamicalSystems/ChangepointLDS.jl")
        @testset "Changepoint LDS" begin
            test_changepoint_lds_without_a_change_is_the_lds()
            test_changepoint_em_never_falls()
            test_changepoint_statistics_give_the_likelihoods_gradient()
            test_changepoint_shrinkage()
            test_changepoint_recovers_the_change()
            test_changepoint_recovers_a_diffusion()
            test_changepoint_options()
            test_changepoint_does_not_depend_on_the_chunks()
        end
        include("LinearDynamicalSystems/KernelSLDS.jl")
        include("LinearDynamicalSystems/KernelChangepointLDS.jl")
        @testset "Changepoint LDS with a kernel-prior emission" begin
            test_kernel_changepoint_without_a_change_is_the_kernel_lds()
            test_kernel_changepoint_bound_is_the_integral()
            test_kernel_changepoint_from_a_fitted_lds()
            test_kernel_changepoint_em_never_falls()
            test_kernel_changepoint_gauge()
            test_kernel_changepoint_shrinkage()
            test_kernel_changepoint_shrinkage_is_one_lds()
            test_kernel_changepoint_shrinkage_charges_the_regimes_alike()
            test_kernel_changepoint_shrinkage_keeps_the_priors()
            test_kernel_changepoint_shrinkage_keeps_the_regimes()
            test_kernel_changepoint_recovers_the_change()
            test_kernel_changepoint_options()
        end
        include("LinearDynamicalSystems/MixtureLDS.jl")
        @testset "Mixture LDS" begin
            test_mixture_is_the_sum_over_its_states()
            test_mixture_is_a_changepoint_at_the_first_transition()
            test_mixture_with_everything_tied_is_the_lds()
            test_mixture_with_nothing_tied_is_separate_ldss()
            test_mixture_with_known_states_is_a_grouped_lds()
            test_mixture_em_never_falls()
            test_mixture_with_common_input_weights()
            test_mixture_statistics_give_the_likelihoods_gradient()
            test_mixture_logprior_counts_tied_parameters_once()
            test_mixture_weights_are_the_penalized_maximum()
            test_mixture_does_not_depend_on_its_coordinates()
            test_mixture_with_empty_states()
            test_mixture_refuses_a_symmetric_start()
            test_mixture_inputs()
            test_mixture_does_not_depend_on_the_chunks()
            test_mixture_recovers_the_states()
            test_mixture_recovers_a_difference_in_one_part()
            test_mixture_of_one_lds_predicts_no_better()
            test_mixture_fit_options()
            test_mixture_samples()
            test_mixture_construction()
            test_mixture_copies_shared_arrays()
            test_mixture_refusals()
        end
        include("LinearDynamicalSystems/KernelMixtureLDS.jl")
        @testset "Mixture LDS with a constrained or kernel-prior emission" begin
            test_kernel_mixture_is_a_changepoint_at_the_first_transition()
            test_kernel_mixture_states_are_kernel_ldss()
            test_kernel_mixture_with_everything_tied_is_the_kernel_lds()
            test_kernel_mixture_with_own_emissions_is_separate_ldss()
            test_kernel_mixture_em_never_falls()
            test_kernel_mixture_gauge()
            test_kernel_mixture_from_a_fitted_lds()
            test_kernel_mixture_with_few_trials()
            test_kernel_mixture_recovers_the_states()
            test_kernel_mixture_accessors_and_options()
            test_kernel_mixture_copies_shared_arrays()
            test_kernel_mixture_refuses_a_symmetric_start()
            test_kernel_mixture_refusals()
        end
        @testset "Held-out ELBO and early stopping" begin
            test_holdout_non_breaking()
            test_holdout_matches_standalone_elbo()
            test_holdout_determinism()
            test_holdout_test_every()
            test_holdout_early_stopping()
            test_holdout_restore_best()
            test_holdout_composite_emission()
            test_holdout_grouped()
            @testset "All model families" begin
                test_holdout_all_families()
            end
        end

        include("LinearDynamicalSystems/Convergence.jl")
        @testset "EM stopping rule" begin
            test_em_converged_rule()
            test_em_relative_tolerance()
        end

        include("LinearDynamicalSystems/LQRSLDS.jl")
        @testset "Switching inverse-LQR (LQR SLDS)" begin
            test_slds_lqr_matches_lds()
            test_slds_lqr_fixed_costate_sigma()
            test_slds_lqr_monotone()
            test_slds_free_matches_gaussian_slds()
            test_slds_mixed_free_and_lqr()
            test_slds_lqr_tied()
            test_slds_lqr_terminal()
            test_slds_lqr_terminal_conditioning()
            test_slds_lqr_terminal_chain_step()
            test_slds_lqr_probe_resmoothing()
            test_slds_lqr_probe_nonfinite_recovery()
            test_slds_lqr_conditional_score_gradient()
            test_slds_lqr_validation()
            test_slds_lqr_prior_vs_optimal_data()
            test_slds_lqr_rand()
            test_slds_lqr_state_order()
            test_slds_lqr_rand_schedules()
            test_slds_lqr_noise_version_lookup()
            test_slds_lqr_zero_count_noise_version()
            test_slds_lqr_grouped()
            test_slds_lqr_qc_scale()
            test_slds_lqr_grouped_conditional()
            test_slds_lqr_state_grouped_conditional()
            test_slds_lqr_state_grouped_initial_inputs()
            test_terminal_normalizer()
            test_slds_newton_convergence_reported()
            test_slds_lqr_grouped_free_state_pools()
            test_slds_lqr_tied_emission_mask()
            test_slds_lqr_tied_prior_counted_once()
            test_lqr_pair_slots()
            test_slds_lqr_banded_conditional_chain()
            test_slds_lqr_terminal_chain_prior()
            test_slds_lqr_terminal_warmup()
        end

        include("LinearDynamicalSystems/FittingReviewRegressions.jl")
        @testset "Fitting review regressions" begin
            test_r2_ragged_aggregation_order_invariant()
            test_r2_lqr_offset_aggregation()
            test_r2_lognormal_excess_stable()
            test_r2_short_trials_refused()
            test_r2_trace_scores_returned_model()
            test_r2_mn_logprior_normalized()
            test_r2_mniw_covariance_is_map()
            test_r2_null_model_mniw_map()
            test_r2_partial_tie_prior_counted_once()
        end

        include("LinearDynamicalSystems/LQRReviewRegressions.jl")
        @testset "Inverse-LQR review regressions" begin
            test_lqr_review_qc_alias_rejected()
            test_lqr_review_whole_freeze_singular()
            test_lqr_review_short_trials()
            test_lqr_review_grouped_loglikelihood()
            test_lqr_review_simulate_causal_noise()
            test_slds_lqr_review_layout_checked_before_conditioning()
            test_slds_review_poisson_exact_moment()
            test_slds_lqr_review_conditional_score_halves()
        end

        include("LinearDynamicalSystems/LQRScheduleBoundaries.jl")
        @testset "LQR schedule boundaries" begin
            test_lqr_switches_dense()
            test_lqr_gref_gate_cache()
            test_lqr_switches_em()
            test_lqr_switches_conditional_gradient()
            test_lqr_switches_grouped()
            test_lqr_switches_rand_forward()
            test_lqr_switches_conditional_sampler()
            test_lqr_switches_validation()
        end

        include("LinearDynamicalSystems/SLDSBoundaries.jl")
        @testset "SLDS boundaries (exit bridges, entry priors, conditioning)" begin
            test_bridge_forward_backward_exact()
            test_bridge_smoother_derivatives()
            test_bridge_aggregate_stats()
            test_bridge_validation()
            test_bridge_fit()
            test_bridge_grouped_and_sampled()
            test_entry_forward_backward_exact()
            test_entry_smoother_derivatives()
            test_entry_prior_mstep_exact()
            test_entry_guard_restores()
            test_entry_validation()
            test_entry_fit()
            test_entry_with_hold()
            test_conditional_probe_boundaries()
            test_entry_stats_trial_weight()
            test_conditional_entry_update_monotone()
            test_conditional_boundaries_fit()
            test_rand_entry_draw()
            test_btd_cholesky_sampler()
            test_rand_path_given_states()
            test_rand_conditional_exact()
            test_rand_boundary_defaults()
            test_transition_potential_clamp()
        end

        include("LinearDynamicalSystems/Stitching.jl")
        @testset "Stitching (per-session obs_dim)" begin
            @testset "Shapes and validation" begin
                test_stitching_variant_shapes()
                test_stitching_requires_grouped_R()
                test_stitching_rejects_mixed_widths_in_slot()
                test_stitching_data_validation()
            end

            @testset "Non-breaking" begin
                test_uniform_obs_dim_is_unchanged()
            end

            @testset "Group seeds" begin
                test_group_seeds_replace_slot_seeding()
                test_group_seeds_keep_slot_one_aliased()
                test_group_seeds_apply_at_uniform_width()
                test_group_seeds_validation()
                test_group_seeds_start_a_stitched_fit_higher()
            end

            @testset "Workspaces" begin
                test_cell_workspace_shares_big_buffers()
                test_grouped_pool_sized_at_widest_session()
            end

            @testset "Fitting" begin
                test_stitching_fit_runs_and_improves()
                test_stitching_smooth_shapes()
            end

            @testset "SLDS" begin
                test_stitching_slds_shapes()
                test_slds_cell_workspace_sharing()
                test_slds_trial_plan_partitions_by_cell()
                test_stitching_slds_fit()
            end

            @testset "Sampling" begin
                test_grouped_rand_sizes_trials_by_group()
                test_grouped_slds_rand_sizes_trials_by_group()
            end

            @testset "CD_prior" begin
                test_slot_prior_cycles_nonzero_mean()
                test_stitching_slot_priors_match_width()
                test_stitching_fit_with_cd_prior()
                test_stitching_poisson_slds_cd_prior()
            end
        end
    end

    # Optimization primitives (line search + Newton)
    @testset verbose = true "Optimization" begin
        include("Optimization/Optimization.jl")
        test_backtracking_min_sense_decreases()
        test_backtracking_max_sense_increases()
        test_cubic_step_root_selection()
        test_backtracking_returns_best_on_exhaustion()
        test_newton_smooth_no_linesearch_converges()
        test_newton_smooth_returns_false_on_linesearch_stall()
        test_newton_smooth_returns_false_on_max_iter()
        test_backtracking_nonfinite_direction_leaves_x()
        test_newton_smooth_nonfinite_gradient_stalls()
    end

    # Utilities Tests
    @testset verbose = true "Utilities" begin
        include("Utilities/Utilities.jl")
        test_block_tridgm()
        test_block_tridgm_workspace()
        test_gaussian_entropy()
        test_valid_Σ()

        @testset "Block Tridiagonal Inverse" begin
            test_block_tridiagonal_inverse_mutating()
            test_block_tridiagonal_inverse_logdet()
            test_block_tridiagonal_solve()
            test_block_tridiagonal_solve_spd()
        end

        @testset "Covariance info-form update" begin
            test_info_update()
        end

        include("Utilities/Riccati.jl")
        @testset "Riccati sweeps" begin
            test_riccati_simulate_lqr_matches_qp()
            test_riccati_matches_lqr_riccati_sequence()
            test_riccati_adjoint()
            test_riccati_adjoint_accumulates()
            test_riccati_preallocated()
            test_riccati_errors()
        end

        include("Utilities/Changepoint.jl")
        @testset "Changepoint E-step" begin
            test_changepoint_logprior()
            test_first_passage_logprior()
            test_first_passage_narrow()
            test_first_passage_derivatives()
            test_changepoint_window()
            test_diffusion_mstep()
            test_changepoint_chunk_is_exact()
        end
    end

    # Conjugate-prior helpers (IW / MN MAP + log-prior terms)
    @testset verbose = true "Kernel priors" begin
        include("KernelPrior/KernelPrior.jl")
        include("KernelPrior/KernelHierarchy.jl")
        include("KernelPrior/ScaleCorrelation.jl")
        include("KernelPrior/KernelCovariancePrior.jl")
        include("KernelPrior/KernelDynamicsPrior.jl")
        include("KernelPrior/GivenMeanPrior.jl")
        include("KernelPrior/WeightInformation.jl")
    end

    @testset verbose = true "Group models" begin
        include("Group/FitGroup.jl")
    end

    @testset verbose = true "Priors" begin
        include("Priors/Priors.jl")
        test_iw_prior_helpers()
        test_mn_prior_helpers()
    end

    @testset verbose = true "Null Models" begin
        include("NullModels/NullModels.jl")
        test_null_intercept_matches_mvnormal_loglik()
        test_null_heldout_ll_matches_plugin_gaussian()
        test_null_inputs_collapses_to_intercept_when_no_inputs()
        test_null_inputs_recovers_signal()
        test_null_var_recovers_true_F()
        test_null_capacity_ordering()
        test_null_input_shift_alignment()
        test_null_ragged_trials()
        test_null_single_trial_var_falls_back_to_R()
        test_null_R_prior_shifts_logmap_by_iw_term()
        test_null_mn_prior_shifts_logmap_by_mn_term()
        test_null_all_priors_active_returns_finite_lls()
        test_null_construction_validates_arguments()
        test_null_baseline_name_rejects_contradicting_keywords()
        test_null_structural_fields_are_immutable()
        test_null_observation_shape_mismatch_throws()
        test_null_input_shape_mismatch_throws()
        test_null_var_requires_tsteps_ge_2()
        test_null_rank_deficient_design_throws()
        test_nobs_counts_scalar_observations()
        test_nullloglikelihood_matches_intercept_baseline()
        test_r2_cox_snell_formula()
        test_r2_variants()
        test_r2_baseline_selection()
        test_r2_null_inputs_ux_vs_uy()
        test_r2_input_baselines_collapse_without_inputs()
        test_null_zero_input_dim_baselines()
        test_r2_forwards_R_prior()
        test_r2_ground_truth_beats_null_heldout()
        test_r2_rejects_plds_and_slds()
    end

    # Validation Tests
    @testset verbose = true "Validation" begin
        include("Validation/Valid.jl")

        @testset "Probability Vector Validation" begin
            test_validate_probvec()
        end

        @testset "LDS Validation" begin
            test_validate_LDS_gaussian()
            test_validate_LDS_poisson()
            test_validate_LDS_dimension_mismatch()
            test_validate_LDS_non_positive_definite()
            test_validate_LDS_wrong_fit_bool_length()
            test_validate_LDS_poisson_extreme_d()
            test_validate_LDS_asymmetric_covariance()
            test_validate_LDS_poisson_fit_bool_length()
        end

        @testset "Model Validators (per-field)" begin
            test_validate_state_model_fields()
            test_validate_obs_model_gaussian_fields()
            test_validate_obs_model_poisson_fields()
        end

        @testset "Validation Error Messages" begin
            test_validation_error_messages()
        end
    end

    # Preprocessing Tests
    @testset verbose = true "Preprocessing" begin
        include("Preprocessing/Preprocessing.jl")
        @testset verbose = true "PPCA" begin
            test_PPCA_with_params()
            test_PPCA_E_and_M_Step()
            test_PPCA_mstep_sigma_uses_new_W()
            test_PPCA_fit()
            test_PPCA_samples()
        end
    end

    # Pretty Printing Tests
    @testset verbose = true "Pretty Printing" begin
        include("PrettyPrinting/PrettyPrinting.jl")
        test_pretty_printing()
    end

    # Docs/examples tests. Pattern lifted from HiddenMarkovModels.jl.
    @testset verbose = true "Docs Examples" begin
        examples_src = joinpath(dirname(@__DIR__), "docs", "examples")
        for file in sort(readdir(examples_src))
            endswith(file, ".jl") || continue
            @testset "Example - $file" begin
                include(joinpath(examples_src, file))
            end
        end
    end
end
