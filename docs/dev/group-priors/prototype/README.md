# Prototype: exact curvature of the marginal likelihood for A

Small, standalone Julia scripts behind `../PLAN.md`. They do not use
StateSpaceDynamics.jl: SSD's `loglikelihood` cannot take `ForwardDiff.Dual`
parameters (the state model shares one matrix type, and `info_update!` is for
BLAS floats only), so the checks use a generic dense reference. Written on
2026-12-19. The code is unoptimised and allocates freely.

Run from this folder with `julia --project=. <script>` (ForwardDiff and
LinearAlgebra; no Manifest is committed).

| script | what it checks | time |
|---|---|---|
| `lds.jl` | shared code: Kalman-filter NLL (generic in element type), canonical block-tridiagonal NLL with LDLᵀ and selected inverse, Fisher-identity score for `A`, tangent-smoother HVP for `A`, complete-data information, helpers | — |
| `check_abcd.jl` | canonical NLL = Kalman NLL; score and HVP against ForwardDiff | ~1 min |
| `missing_info.jl` | complete-data ("frozen E-step") information for `A` against the observed information, at several signal-to-noise ratios | ~40 s |
| `gauge.jl [rscale]` | profile information for `A` with `C`, `Q`, `B`, `m1`, `P1` free; with `C` held; with `C = ΦH` under a zero-mean prior on `H`; profile against conditional with `C` held | 2–7 min |
| `bench_hvp.jl` | cost of one HVP against one smoother pass | ~1 min |
| `f3_decomp.jl [rscale] [qfree]` | splits `gauge.jl`'s "H held against H profiled" ratio into the part on gauge-invariant (spectral) coordinates, which include `vec I`, and the part on commutators. Added during the plan review | ~1 min |

`gauge_r1.txt`, `gauge_r10.txt`, `f3_decomp_r1.txt` and `f3_decomp_r10.txt`
are the recorded outputs at `rscale` 1 and 10. With `qfree` the objective has
no mode (the `H` prior is not pushed forward along `T = cI`), so Newton does
not converge; that variant is kept to show it.

## Results (latent n = 3–4, observations m = 6–8)

| check | result |
|---|---|
| canonical NLL against the Kalman NLL | relative difference ≤ 9e-15 |
| Fisher-identity score for `A` against ForwardDiff | relative error ≤ 7e-15 |
| tangent HVP for `A` against the ForwardDiff Hessian | relative error ≤ 1.7e-15, symmetric to 1e-15 |
| frozen-E-step information over observed information, generalised eigenvalues min / median / max, each the median over 5 seeds (at the truth, 100 trials × 60) | SNR 84: 1.01 / 1.07 / 1.56. SNR 8.4: 1.05 / 1.67 / 5.6 (worst seed's max 15). SNR 0.84: 1.17 / 7.8 / 47 (worst 188). SNR 0.28: 1.31 / 23 / 162 |
| profile information for `A`, every other block free | rank n: only the n directions of the spectrum of `A` are informed; the commutator directions `TA − AT` are null to rounding |
| the same with `C` held | full rank |
| `C = ΦH`, zero-mean Gaussian prior on `H`, `Q` held at `I` | null only along rotations (`T` skew); holding `H` overstates the six other directions by 1.0–38× (SNR 22) and up to 1439× (SNR 2.2) |
| the same, split (`f3_decomp.jl`) | on the three gauge-invariant (spectral) coordinates: 1.01 / 1.13 / 1.30 (SNR 22) and 1.05 / 1.42 / 1.77 (SNR 2.2); the variance of the `vec I` direction is 1.28× and 1.49× larger with `H` profiled. The large ratios sit on near-null shear directions |
| `C` held; profiling against holding, eigenvalue ratios min / median / max and the variance trace ratio | `B` and `Q`: SNR 7: 1.02 / 1.40 / 5.0, trace 2.3. SNR 0.7: 1.06 / 1.66 / 23, trace 5.8. `B`, `Q`, `m1`, `P1`: SNR 7: max 5.3, trace 2.4. SNR 0.7: max 44, trace 11.5. `m1`, `P1` alone: max 1.04–1.14, trace 1.01–1.08 |
| cost of one HVP (20 trials × 200 bins, one thread, unoptimised) | about 2 smoother passes; all n² HVPs: 7 s at n = 16, 18 min at 64, 4.9 h at 128 |

SNR is per channel, `tr(C Σₓ C') / tr(R)`. The profile checks use one data
set of 30 trials × 50 bins, at the maximum found by Newton from the truth.
