# Changepoint Linear Dynamical Systems

```@meta
CurrentModule = StateSpaceDynamics
```

A **changepoint linear dynamical system** is a switching LDS whose trials change
regime at most once. Every trial starts in regime 1. It may change to one of the
regimes ``2, \dots, K``, and then stays there until it ends. Use it when an event
inside each trial, such as a decision or the start of a movement, changes the dynamics
at a time that you do not observe.

Because a trial of ``T`` bins can change in only ``(T - 1)(K - 1)`` ways, or not at
all, the likelihood is a finite sum. It is computed exactly, without the
variational approximation that an [`SLDS`](@ref) needs.

```@docs
ChangepointLDS
changepoint_lds
```

## The model

```math
\begin{aligned}
x_1 &\sim \mathcal{N}(x_0, P_0) \\
x_t &\sim \mathcal{N}(A_1 x_{t-1} + b_1 + B_1 u_{t-1},\; Q_1) && t < \tau \\
x_t &\sim \mathcal{N}(A_j x_{t-1} + b_j + B_j u_{t-1},\; Q_j) && t \ge \tau \\
y_t &\sim \mathcal{N}(C x_t + d + D v_t,\; R)
\end{aligned}
```

The trial changes to regime ``j`` at the transition into bin ``\tau``. The regimes share
the emission and the initial state. The prior over ``(\tau, j)`` is one of the two that
follow, and either can depend on inputs `uz` that differ from trial to trial.

### A hazard at each bin

If a trial has not changed before bin ``t``, it changes to regime ``j`` at the
transition into bin ``t`` with the probability

```math
\frac{\exp \eta_{j}}{1 + \sum_i \exp \eta_{i}}, \qquad
\eta_{j} = h_{0j} + W_j\, z_{t-1},
```

where ``z`` is `uz`, which may vary within the trial.

```@docs
ChangepointHazard
```

### The first passage of a diffusion

An accumulator starts at zero at the trial's onset, with the drift
``v_j = v_{0j} + W_j z`` and unit variance per unit of time. The trial changes when the
accumulator first reaches the bound ``a_j``. With a positive drift, the time of the
change has an inverse Gaussian distribution with mean ``a_j / v_j`` and shape
``a_j^2``. When a trial can change to several regimes, each has its own accumulator, and
the first to arrive determines the regime. The probability of a change in each bin is
the integral of the density of the first arrival over that bin, which is computed by
Gauss–Legendre quadrature. The inputs must be constant within a trial.

```@docs
ChangepointDiffusion
AbstractChangepointHazard
```

### The state at the change

By default the state is continuous across the change, and only its dynamics are new.
With `jump = :kick` the change also displaces the state, and with `jump = :reset` it
draws a new state that does not depend on the old one.

```@docs
ChangepointJump
```

## Fitting

One Kalman filter under regime 1 gives the evidence of the bins before every possible
change, and one backward information filter under each other regime gives the evidence
of the bins after it. A Gaussian integral joins the two at the change. The exact
likelihood and the posterior over the change therefore cost about as much as ``K``
Kalman smoothers, and the cost grows linearly with the length of the trial. Because the
E-step is exact, EM draws nothing at random, its objective never falls, and its result
does not depend on the number of threads.

EM can still end in a local optimum. In particular, if a regime explains no trial at
the start, its probability shrinks at every iteration until no trial changes to it. To
avoid this, start each regime from dynamics that describe some part of the data. Fit
from several starts and keep the fit with the highest log-likelihood. Then check that
trials do change: `1 .- smooth(cp, y).no_change` is each trial's probability of a
change.

```@docs
fit!(cp::ChangepointLDS{T}, y) where {T<:Real}
smooth(cp::ChangepointLDS, y)
trial_elbos(cp::ChangepointLDS, y)
loglikelihood(cp::ChangepointLDS, y)
elbo(cp::ChangepointLDS, y)
Random.rand(rng::AbstractRNG, cp::ChangepointLDS{T}, tsteps::AbstractVector{<:Integer}) where {T<:Real}
```

## A constrained or kernel-prior emission

The shared emission can also be a [`ConstrainedGaussianObservationModel`](@ref)
(``C = \Phi H`` with a fixed basis ``\Phi``), or one with a [`KernelPrior`](@ref) on the
loading: a [`KernelGaussianObservationModel`](@ref) or a
[`ConstrainedKernelGaussianObservationModel`](@ref). Each regime's dynamics can then
have the kernel priors that an LDS can have on ``Q``, ``A`` and ``B``. As in a switching
LDS, the regimes either share the hyperparameters of these priors or fit their own
([`regime_priors`](@ref)):

```julia
emission = ConstrainedKernelGaussianObservationModel(; basis=Φ, prior=H_prior, H=H0, R=R0,
                                                     gauge=:moment)
for (sm, kq, ka) in zip(states, regime_priors(KernelIWPrior(Q_kernels), K),
                        regime_priors(KernelMNPrior(A_rows, A_cols), K))
    sm.Q_prior, sm.A_prior = kq, ka
end
model = changepoint_lds(emission, states; hazard=ChangepointHazard(K - 1, 1))
trace = fit!(model, y; uz=uz, callback=(model, iter) -> false)
emission_posterior(model)                        # q(H)
kernel_weights(model).regimes[k].A               # regime k's weights
```

A parameter with a kernel prior has a posterior rather than a point estimate, so this
fit is variational EM, with the M-step of the switching LDS. The only approximation is
that the posterior treats the parameters as independent of the latents. Given the
parameters' posteriors, the sum over the changes is still exact, and nothing is sampled.
[`elbo`](@ref) and [`trial_elbos`](@ref) return the bound. [`loglikelihood`](@ref)
returns the exact likelihood at the posterior means, which can be compared with that of
other models.

## Example

In this example the latent state rotates slowly, and then decays to a fixed point. The
time of the change is the first passage of a diffusion, and a covariate of each trial
sets the drift. Time is in seconds, with bins of 10 ms.

```@example changepoint
using StateSpaceDynamics, LinearAlgebra, Random, Statistics

rng = Xoshiro(1)
regime(A, b) = GaussianStateModel(;
    A=A, b=b, Q=Matrix(0.05I, 2, 2), x0=zeros(2), P0=Matrix(1.0I, 2, 2)
)
emission() = GaussianObservationModel(;
    C=randn(Xoshiro(2), 8, 2), d=zeros(8), R=Matrix(0.2I, 8, 8)
)
rotation = 0.98 .* [cos(0.1) -sin(0.1); sin(0.1) cos(0.1)]

timing = ChangepointDiffusion(1, 1; mean=0.25, cv=0.4, dt=0.01)
timing.W .= 2.0                                   # the covariate raises the drift
truth = changepoint_lds(
    emission(), [regime(rotation, zeros(2)), regime([0.8 0.0; 0.0 0.8], [0.4, 0.2])];
    hazard=timing,
)

covariate = rand(rng, [-1.0, 1.0], 100)
uz = [fill(c, 1, 60) for c in covariate]          # constant within each trial
z, x, y = rand(rng, truth, fill(60, 100); uz=uz)

model = changepoint_lds(
    emission(), [regime(0.95 .* rotation, zeros(2)), regime(Matrix(0.7I, 2, 2), [0.5, 0.5])];
    hazard=ChangepointDiffusion(1, 1; mean=0.3, dt=0.01),
)
trace = fit!(model, y; uz=uz, max_iter=50, progress=false)
(bound=model.hazard.a, drift=model.hazard.v0, effect=model.hazard.W)
```

The posterior of each trial's change follows from `smooth`:

```@example changepoint
posterior = smooth(model, y; uz=uz)
changed = 1 .- posterior.no_change
time = [0.01 * sum((1:59) .* w[:, 1]) / sum(w) for w in posterior.change]
likely = changed .> 0.5
(
    slow=mean(time[likely .& (covariate .< 0)]),
    fast=mean(time[likely .& (covariate .> 0)]),
)
```
