# Mixtures of Linear Dynamical Systems

```@meta
CurrentModule = StateSpaceDynamics
```

A **mixture of linear dynamical systems** has trials of several kinds. Every trial belongs
to one of ``K`` states for its whole duration, and each state is a linear dynamical system.
Which state a trial belongs to is hidden, and inputs to the trial, such as its condition, can
change the odds. The states can share any of their parameters, for example the emission.

Because a trial has one of only ``K`` states, the likelihood is a sum of ``K`` Kalman
likelihoods. It is computed exactly, without the variational approximation that an
[`SLDS`](@ref) needs.

```@docs
MixtureLDS
mixture_lds
```

## The model

```math
\begin{aligned}
P(z = k) &= \pi_k, \qquad \pi = \operatorname{softmax}\big([0;\; h_0 + W r]\big) \\
x_1 &\sim \mathcal{N}(x_{0,z}, P_{0,z}) \\
x_t &\sim \mathcal{N}(A_z x_{t-1} + b_z + B_z u_{t-1},\; Q_z) \\
y_t &\sim \mathcal{N}(C_z x_t + d_z + D_z v_t,\; R_z)
\end{aligned}
```

Here ``r`` is a trial's column of `uz`. With initial-state inputs `ux0`, ``x_{0,z}`` is their
regression ``B_{0,z} u_0``. Trials can have any lengths, one bin included.

```@docs
MixtureWeights
reorder_states!
```

### When to use it

| | A trial's dynamics | Likelihood |
|:--|:--|:--|
| `MixtureLDS` | one of ``K`` states from the first bin to the last | exact |
| [`ChangepointLDS`](@ref) | start in regime 1 and change once at most, at an unknown time | exact |
| [`SLDS`](@ref) | can switch at every bin, and back | variational |

Use the mixture when what differs between trials is there from their beginning, such as a
strategy or a level of attention. If you know each trial's kind, you do not need it: fit an
LDS whose parameters depend on the kind (`depends_on`), or give the kinds of some trials as
`state` and let the mixture find those of the rest.

## Tied parameters

`tied_params` names the parameters that are the same in every state. The names are those of
an SLDS's `tied_params`, and three aliases stand for a whole part of the model:

| Alias | Parameters | The states then differ in |
|:--|:--|:--|
| `:observation` | `C`, `d`, `D`, `R` | how the latents move |
| `:initial` | `x0` (with inputs `B0`), `P0` | not in where they start |
| `:dynamics` | `A`, `b`, `B`, `Q` | not in how they move |

Unlike an SLDS, a mixture ties nothing that you do not name, not even the initial state. In
most studies the measurement is the same in all trials, and `[:observation, :initial]` leaves
the states to differ in their dynamics alone. Latents that several states share have one
meaning, so their posterior means can be averaged (`smooth(...).x`) and compared.

A tied parameter is fitted to every state's trials and is equal in all states to the last bit.
Its prior counts once. A prior on a regression, `[A b B]` or `[C d D]`, is scaled by the
covariance ``Q`` or ``R``. When the regression is tied, wholly or in part, and the covariance
is not, the prior on the tied columns therefore counts once per state.

The updates and their costs are those of an SLDS ([Tying parameters across regimes](@ref)):

- Tie a regression together with its covariance where you can. This costs no more than one
  LDS's update.
- Tying `:B` alone, beside `A`, `b` and `Q` of each state's own, is made for inputs by the
  hundred: states that respond alike to the inputs and differ in what they do with the
  response. With two states the update is in closed form.
- Any other tie of a regression without its covariance, or of a part of a regression, solves
  one system for all its entries. A mixture refuses those with more than 10 000 unknowns
  (20 000 for a part of `[A b B]`), and says what to tie or free instead.

With a constrained or kernel-prior emission the observation is tied as a whole or not at all,
and so are dynamics that have kernel priors.

## How to start it

**The start decides the answer when there are many latents.** After one M-step, a trial's
likelihood under the state that it helped to fit is far higher than under the others, so few
trials move later. Therefore:

- Fit one LDS first, and build every state from it. States that start alike cannot separate,
  so also give `fit!` a matrix of `responsibilities`: for every trial, the probability of each
  state. They replace the posterior of the states in the first M-step only.
- Take the responsibilities from something that divides the trials: a clustering of their
  scores in the first principal components, or of each trial's innovations under the LDS.
  Scale the scores of every trial to the same norm if trials differ in amplitude.
- Fit from several such starts, and compare them by the log-likelihood of held-out trials, not
  by the objective of the training trials.

What to expect of the result:

- **Certain assignments are no evidence of kinds.** In simulations with one true LDS, a
  mixture with many latents still gave 96–100 % of its training trials a probability above
  0.99. The evidence is the held-out log-likelihood against that of one LDS fitted for as many
  iterations, and starts that agree on which trials belong together.
- A mixture can lose to one LDS on held-out trials even when the states are real, because
  each state has fewer trials to determine its parameters. `shrink` and more tied parameters
  help.
- States can differ in the amplitude of their latents alone. Compare `tr(Q)` of the states
  before you give them another meaning.
- To compare a mixture with a changepoint model, give both the same `shrink`, initial
  covariance, start, number of iterations and number of starts.
- Do not test whether the states differ between conditions when the condition is in `uz`.
  That test is circular: the model used the condition to assign the trials. Leave the
  condition out of `uz`, and compare the posteriors `smooth(...).γ` between conditions, or keep
  it in and compare the held-out likelihood of the models with and without it.

A state that ends with few trials says little, and `fit!` warns about it. A free `P0` without
a prior overfits a state's first bins when the state has few trials: tie `:initial`, or set a
`P0_prior`. The same holds for a state's own `Q` and `R`. A state that shrinks to a few trials
can fit them with less and less noise, and without a prior the likelihood has no bound there:
the objective jumps, or `fit!` stops with an error about a matrix that is not positive
definite. Give the states a `Q_prior` and an `R_prior` ([`IWPrior`](@ref)), or tie these
parameters.

## Fitting

`fit!` is EM. The E-step runs one Kalman filter per state over every trial, so an iteration
costs about ``K`` times one of an LDS. The posterior covariances of a state do not depend on
the data, only on a trial's length, and are computed once for all trials. Nothing is drawn at
random, and the result does not depend on the number of threads. The objective never falls,
with three exceptions:

- the step after given `responsibilities`, which is not one of EM;
- `shrink`, whose pull is not in the objective;
- a kernel prior on the loading together with kernel priors on the dynamics, which are then
  seen through the posterior mean of the loading
  ([Emissions with a kernel prior](@ref)). Such falls are small when every state has many
  trials.

```@docs
fit!(mix::MixtureLDS{T}, y) where {T<:Real}
smooth(mix::MixtureLDS{T}, y) where {T<:Real}
trial_elbos(mix::MixtureLDS, y)
loglikelihood(mix::MixtureLDS, y)
elbo(mix::MixtureLDS, y)
Random.rand(rng::AbstractRNG, mix::MixtureLDS{T}, tsteps::AbstractVector{<:Integer}) where {T<:Real}
```

### Known states

`state` holds each trial's state where it is known, and `0` where it is not. A known trial is
scored given its state, and informs that state's parameters with its full weight. It says
nothing about the states' probabilities: how you chose the trials whose states you know is
not part of the model.

### What is exact

With plain Gaussian emissions everything is: the likelihood, the posterior of the states, the
latents' posterior, and the M-step (at the present covariances when a regression is tied
without its covariance, or in part). With a constrained or kernel-prior emission
([`ConstrainedGaussianObservationModel`](@ref), [`KernelGaussianObservationModel`](@ref),
[`ConstrainedKernelGaussianObservationModel`](@ref)), or kernel priors on the dynamics, those
parameters have posteriors, and the fit is variational EM in the parameters only, as it is
for an LDS with such an emission. Given the parameters' posteriors the sum over the states is
still exact. [`elbo`](@ref) and [`trial_elbos`](@ref) then return the bound, and
[`loglikelihood`](@ref) the exact likelihood at the posterior means, which can be compared
with that of other models.

```julia
emission = ConstrainedKernelGaussianObservationModel(; basis=Φ, prior=H_prior, H=H0, R=R0)
for (sm, kq, ka) in zip(states, regime_priors(KernelIWPrior(Q_kernels), K),
                        regime_priors(KernelMNPrior(A_rows, A_cols), K))
    sm.Q_prior, sm.A_prior = kq, ka
end
model = mixture_lds(emission, states; tied_params=[:observation, :initial])
trace = fit!(model, y; responsibilities=γ0, shrink=(; within=0.0, inputs=0.0))
kernel_weights(model).regimes[k].A               # state k's weights
```

With kernel priors on the dynamics, use `shrink`, with strengths of zero at least. The bound
charges every transition for the uncertainty of its state's parameters, and a state with few
trials has uncertain ones. It then loses trials for that reason alone, and dies out. With
`shrink` all states' transitions are charged alike, as those of one LDS fitted to all trials.
The objective is then not a bound on the evidence. Positive strengths also pull the states'
dynamics towards each other, as they do in a
[changepoint model](@ref fit!(::ChangepointLDS, ::Any)).

Every state can also have an emission of its own. Give each its own prior objects then
(`regime_priors(prior, K; shared=false)`), and compare the states by what does not depend on
the coordinates of their latents, such as ``C_k B_k`` or the eigenvalues of ``A_k``.

## Example

Two kinds of trials share the measurement and the initial state. In one the latents rotate
slowly, in the other quickly. A covariate of each trial changes the odds.

```@example mixture
using StateSpaceDynamics, LinearAlgebra, Random, Statistics

rng = Xoshiro(1)
rotation(angle) = 0.95 .* [cos(angle) -sin(angle); sin(angle) cos(angle)]
state(A) = GaussianStateModel(;
    A=A, b=zeros(2), Q=Matrix(0.05I, 2, 2), x0=zeros(2), P0=Matrix(1.0I, 2, 2)
)
emission() = GaussianObservationModel(;
    C=randn(Xoshiro(2), 8, 2), d=zeros(8), R=Matrix(0.2I, 8, 8)
)
truth = mixture_lds(
    emission(),
    [state(rotation(0.1)), state(rotation(0.6))];
    weights=MixtureWeights(2, 1),
    tied_params=[:observation, :initial],
)
truth.weights.W .= 1.5                             # the covariate favours state 2

uz = randn(rng, 1, 200)                            # one column per trial
z, x, y = rand(rng, truth, fill(40, 200); uz=uz)
train, held = 1:150, 151:200
nothing # hide
```

First one LDS, for a start and for comparison. How well does its latent state at one bin
predict the next one in each trial? A single trial's own regression of the smoothed latents
on their past divides the trials roughly, which is all that the start needs:

```@example mixture
lds = LinearDynamicalSystem(state(rotation(0.3)), emission())
fit!(lds, y[train]; max_iter=50, progress=false)

latents, _ = smooth(lds, y[train])
own(x) = vec((x[:, 2:end] * x[:, 1:(end - 1)]') / (x[:, 1:(end - 1)] * x[:, 1:(end - 1)]' + I))
scores = reduce(hcat, own.(latents))
scores = scores .- mean(scores; dims=2)
side = vec(svd(scores).U[:, 1]' * scores) .> 0       # the sign of the first component
responsibilities = [0.8 .* side' .+ 0.1; 0.9 .- 0.8 .* side']

model = mixture_lds(
    lds.obs_model,
    [deepcopy(lds.state_model) for _ in 1:2];
    weights=MixtureWeights(2, 1),
    tied_params=[:observation, :initial],
)
trace = fit!(model, y[train]; uz=uz[:, train], responsibilities, max_iter=50, progress=false)
model
```

The states are found up to their order, which `reorder_states!` can change:

```@example mixture
speed(k) = maximum(angle.(complex(eigvals(model.LDSs[k].state_model.A))))
speed(1) < speed(2) || reorder_states!(model, [2, 1])
posterior = smooth(model, y[held]; uz=uz[:, held])
(
    speeds=(speed(1), speed(2)),
    effect=model.weights.W[1],
    correct=mean((posterior.γ[2, :] .> 0.5) .== (z[held] .== 2)),
    gain=loglikelihood(model, y[held]; uz=uz[:, held]) - loglikelihood(lds, y[held]),
)
```
