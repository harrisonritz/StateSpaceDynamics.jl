# What is a Linear Dynamical System?

```@meta
CollapsedDocStrings = true
```

A **Linear Dynamical System (LDS)** is a mathematical model used to describe how a system evolves over time. These systems are a subset of **state-space models**, where the hidden state dynamics are continuous. What makes these models *linear* is that the latent dynamics evolve according to a linear function of the previous state. The observations, however, can be related to the hidden state through a nonlinear link function.

At its core, an LDS defines:

- **A state transition function**: how the internal state evolves from one time step to the next.
- **An observation function**: how the internal state generates the observed data.

```@docs
LinearDynamicalSystem
```

## The Gaussian Linear Dynamical System

The **Gaussian Linear Dynamical System** — typically just referred to as an LDS — is a specific type of linear dynamical system where both the state transition and observation functions are linear, and all noise is Gaussian.

The generative model is given by:

```math
\begin{aligned}
    x_t &\sim \mathcal{N}(A x_{t-1} + B u_t + b, Q) \\
    y_t &\sim \mathcal{N}(C x_t + D v_t + d, R)
\end{aligned}
```

Where:

- ``x_t`` is the hidden state at time ``t``
- ``y_t`` is the observed data at time ``t`` 
- ``u_t`` is the dynamics input at time ``t``
- ``v_t`` is the observation input at time ``t``
- ``A`` is the state transition matrix
- ``C`` is the observation matrix
- ``Q`` is the process noise covariance
- ``R`` is the observation noise covariance
- ``B`` and ``D`` are input matrices
- ``b`` and ``d`` are bias terms

This can equivalently be written in equation form:

```math
\begin{aligned}
    x_t &= A x_{t-1} + b + \epsilon_t \\
    y_t &= C x_t + d + \eta_t
\end{aligned}
```

Where:

- ``\epsilon_t \sim \mathcal{N}(0, Q)`` is the process noise
- ``\eta_t \sim \mathcal{N}(0, R)`` is the observation noise

```@docs
GaussianStateModel
GaussianObservationModel
```

## The Poisson Linear Dynamical System

The **Poisson Linear Dynamical System** is a variant of the LDS where the observations are modeled as counts. This is useful in fields like neuroscience where we are often interested in modeling spike count data. To relate the spiking data to the Gaussian latent variable, we use a nonlinear link function, specifically the exponential function. 

The generative model is given by: 

```math
\begin{aligned}
    x_t &\sim \mathcal{N}(A x_{t-1} + b, Q) \\
    y_t &\sim \text{Poisson}(\exp(C x_t + d))
\end{aligned}
```

Where ``d`` is a bias term.

```@docs
PoissonObservationModel
```

## Manifold discovery: a monotonic normalizing flow on the emission

A linear-Gaussian emission assumes each channel is an affine readout of the
latent state. Neurons saturate, sensors rectify, kinematic variables are bounded
— so the latent manifold is rarely linear in the coordinates you measured.
[`SplineGaussianObservationModel`](@ref) keeps the dynamics linear and Gaussian
and puts a learned, element-wise, strictly increasing warp between the latent
readout and the observations:

```math
y_t = g^{-1}(z_t), \qquad z_t \mid x_t \sim \mathcal{N}(C x_t + d + D v_t,\ R)
```

Each ``g_j`` is a monotonic rational-quadratic spline (Gregory & Delbourgo 1982,
in the normalizing-flow parameterization of Durkan et al. 2019). Because ``g`` is
a diffeomorphism the emission density is exact, with a change-of-variables term:

```math
p(y_t \mid x_t) = \mathcal{N}\big(g(y_t);\, C x_t + d + D v_t,\ R\big)\,
                  \prod_j g_j'(y_{tj})
```

With ``C`` of size ``p \times k`` and ``k < p``, ``z`` concentrates near a
``k``-dimensional affine subspace and ``y = g^{-1}(z)`` traces a curved
``k``-manifold in observation space — which is the manifold the fit discovers.

```julia
om  = SplineGaussianObservationModel(C, R, d; y = Y, n_bins = 8)
lds = LinearDynamicalSystem(state_model, om)
elbos = fit!(lds, Y)

# channel j's learned tuning curve, on the observation scale
zs = [warp_forward(lds.obs_model.warp, j, y)[1] for y in ys]
```

### What it does and does not buy

One layer of element-wise warps is exactly a **Gaussian-copula (nonparanormal)
LDS**: arbitrary continuous per-channel marginals — rectification, saturation,
skew, heavy or light tails — over linear-Gaussian latent dynamics. It does *not*
mix channels, so it cannot rotate or bend a manifold sideways. That restriction
is the point: each ``g_j`` stays a directly interpretable per-channel
nonlinearity, and the latent state keeps the meaning it has in the linear model.

### How it is fitted

Hold ``g`` fixed and ``z = g(y)`` is data, so the model in ``z`` is an ordinary
linear-Gaussian SSM. Fitting is therefore *exact* Expectation Conditional
Maximization, not a variational approximation:

1. **E-step.** Embed ``z = g(y)`` and smooth. The posterior ``q(x) = p(x \mid z)``
   is exact — the Jacobian term does not involve ``x`` at all.
2. **CM-step 1.** The usual closed-form updates of ``x_0``, ``P_0``, ``[A\ b\ B]``,
   ``Q``, ``[C\ d\ D]`` and ``R`` from the sufficient statistics of ``z``. With
   ``g`` fixed the Jacobian is a constant and drops out.
3. **CM-step 2.** L-BFGS on the spline parameters ``\phi`` with everything else
   fixed. Write ``\hat\mu_t = C\hat x_t + d + D v_t`` for the smoothed emission
   mean and ``R = LL^\top``. The expectation over ``q`` then separates,

```math
\mathbb{E}_q\big\|g(y_t) - \mu_t\big\|^2_{R^{-1}}
   = \big\|L^{-1}\big(g(y_t) - \hat\mu_t\big)\big\|^2
   + \operatorname{tr}\!\big(R^{-1} C \Sigma_t C^\top\big)
```

   and the trace is constant in ``\phi``. So the warp objective

```math
\mathcal{Q}(\phi) = -\tfrac12 \sum_{n,t} \big\|L^{-1}\big(g_\phi(y_{nt}) -
   \hat\mu_{nt}\big)\big\|^2 + \sum_{n,t,j} \log g_{\phi_j}'(y_{ntj})
```

   is exactly a normalizing-flow maximum-likelihood fit against a per-timestep
   Gaussian base centred on the smoothed prediction. Only the smoothed *mean*
   enters.

Both conditional maximizations increase the same ``Q(\theta, q)``, and the warp
step is accepted only when it strictly improves, so the observed-data
log-likelihood is non-decreasing. `spline_iters` (default 25) caps the L-BFGS
budget per iteration; a partial maximization is still a valid generalized-EM
step.

All spline parameters start at zero, which is **exactly the identity map**. A
fresh spline emission is therefore the corresponding linear-Gaussian emission,
and `fit_bool = (spline = false,)` (or `spline_iters = 0`) freezes it there — the
natural baseline to compare a warped fit against.

### Reported log-densities

Because ``z`` moves between iterations, only a density on the ``y`` scale is
comparable across iterations or against another model. `elbo`, `loglikelihood`
and `trial_elbos` all include ``\sum_{t,j} \log g_j'(y_{tj})``, so a spline fit's
held-out ELBO can be compared directly with a plain Gaussian LDS fit to the same
data.

### Identifiability and the noise floor

Each ``g_j`` maps its interval ``[\mathrm{lo}_j, \mathrm{hi}_j]`` onto itself and
is the identity outside it, with the endpoints pinned to the diagonal. That is
not cosmetic: without it, ``g \mapsto \alpha \odot g + \beta`` is an exact
``2p``-dimensional flat direction of the likelihood (the ``\log\det R`` and
log-Jacobian terms cancel when the rescaling is absorbed into ``C``, ``d`` and
``R``). The interval is fixed at construction — from the data range (`y = Y`) or
explicitly (`bounds = (lo, hi)`) — and is never refitted.

Two further knobs matter in practice. `R_structure` defaults to `:diagonal`,
which is the identified, factor-analysis-style choice when ``k < p``: it forces
the latent state to carry all cross-channel structure. And, like any flow with a
free noise level, this model's likelihood is *unbounded above* — a warp that
interpolates the smoothed prediction on one channel drives that channel's
residual to zero. `R_floor` keeps `R` factorizable if a fit walks into that
direction and warns when it binds; the statistical remedy is an `R_prior`, fewer
`n_bins`, or a larger `spline_ridge`.

### Composite emissions and switching models

A spline emission can be a member of a composite, alongside Gaussian or Poisson
readouts of the same latent state; each warped member gets its own independent
warp CM-step. In an [`SLDS`](@ref) the warp is **shared across regimes** — a
per-channel distortion is a property of the measurement, not of which regime the
system is in — so the regimes differ in ``(A_k, Q_k, C_k, d_k, R_k)`` on a fixed
nonlinear manifold. The shared warp also makes the change-of-variables term
regime-independent, so it cancels out of the discrete posterior and the warp's
CM-step becomes a responsibility-weighted mixture fit.

Two combinations are refused rather than approximated. `depends_on` parameter
grouping would need a warp per group to be coherent with this package's session
stitching (groups may observe different channel sets), so fit each group
separately. And an [`LQRStateModel`](@ref) is fitted by its own *structural*
M-step, which the spline driver's generic state updates would discard.

The knot layout (`pX`, `pY`, `dYdX`, with identity tails and endpoints on the
diagonal) is the same one [MonotonicSplines.jl](https://github.com/bat/MonotonicSplines.jl)
uses, so a fitted channel can be handed straight to that package:

```julia
using MonotonicSplines
w = lds.obs_model.warp
f = RQSpline(w.pX[:, j], w.pY[:, j], w.dYdX[:, j])
```

```@docs
SplineGaussianObservationModel
fit!(lds::LinearDynamicalSystem{T,S,O}, y::StateSpaceDynamics.Observations{T}) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:SplineGaussianObservationModel{T}}
loglikelihood(lds::LinearDynamicalSystem{T,SM,OM}, y::StateSpaceDynamics.Observations{T}) where {T<:Real,SM<:GaussianStateModel{T},OM<:SplineGaussianObservationModel{T}}
MonotonicWarp
warp_forward
warp_inverse
warp_apply!
warp_unapply!
warp_bounds
warp_channels
warp_bins
warp_nparams
is_identity_warp
refresh_knots!
copy_warp!
```


## Emissions with a kernel prior

Three Gaussian emission classes constrain the loading ``C``, put a prior on it,
or both:

| class | loading | prior |
|---|---|---|
| [`ConstrainedGaussianObservationModel`](@ref) | ``C = \Phi H``, ``\Phi`` fixed | none |
| [`KernelGaussianObservationModel`](@ref) | ``C`` | on the columns of ``C`` |
| [`ConstrainedKernelGaussianObservationModel`](@ref) | ``C = \Phi H`` | on the columns of ``H`` |

``\Phi`` is an `obs_dim × r` basis of full column rank. The prior is a
[`KernelPrior`](@ref): each column of ``H`` is a draw from a zero-mean Gaussian
whose covariance is a weighted sum of kernels,

```math
\begin{aligned}
    y_t &\sim \mathcal{N}(\Phi H x_t + d, R) \\
    h_j &\sim \mathcal{N}(0, \Sigma(w)), \qquad \Sigma(w) = \sum_g e^{w_g} Z_g \\
    w &\sim \mathcal{N}(\mu, \Lambda^{-1})
\end{aligned}
```

and the weights ``w`` are fitted with the model. An example is source
reconstruction: with ``\Phi`` the leading singular vectors of a forward model
``L`` and kernels ``Z_g = \Phi^\top L K_g L^\top \Phi`` built from source
covariances ``K_g``, the model is ``C = L J`` with the columns of ``J`` drawn
from ``\mathcal{N}(0, \sum_g \theta_g K_g)``. The package takes ``\Phi`` and the
``Z_g`` as given; it does no projection.

```julia
kernels = [
    Kernel(Z_depth; name="depth", type=:cortex),
    Kernel(Z_smooth; name="smooth", type=:cortex),
    Kernel(Matrix(1.0I, r, r); name="noise", type=:nuisance),
]
prior = KernelPrior(kernels)
om = ConstrainedKernelGaussianObservationModel(; basis=Φ, prior, C=C0, R=R0)
lds = LinearDynamicalSystem(state_model, om)
trace = fit!(lds, y)
kernel_weights(om)        # one row per kernel: weight, value, posterior SD
emission_posterior(om)    # q(H)
```

### The hyperprior on the weights

Every kernel has a `type`, and `KernelPrior(kernels; levels=...)` gives each
type one of three models for its log weights:

- `:flat`: each weight has its own fixed Gaussian prior.
- `:hierarchical`: the weights of the type share a normal whose mean and
  standard deviation are fitted.
- `:nested`: each kernel also has a `group`; the weights of a group share a
  mean, and the groups' means share a normal. All of it is fitted.

The fitted means and standard deviations have weakly informative hyperpriors
by default (`root_sd`, `sd_prior`), which keep a level with few members from
collapsing. `correlated=[(:a, :b)]` lets the weights that two types give the
same `unit` covary across units, with an LKJ prior on the correlation.

A [`ScaleCorrelation`](@ref) structure replaces the sum of kernels by a
covariance ``G S C S G^\top`` factored into scales and correlations: one
variance weight per block of columns of ``G``, and correlation kernels whose
weights are stick-broken so that ``C`` stays a correlation matrix. Its weights
take the same hyperpriors, by type.

### A scale–correlation prior on a parcellation

With ``G = \Phi^\top L`` (`r × n`, `n` source columns), `w` the depth variance
of each column, `block` each column's parcel (`1 … P`, plus one block for the
columns in no parcel), and one correlation factor per network, per parcel, and
per parcel for a geodesic kernel (`n × m` each):

```julia
structure = ScaleCorrelation(G, w, block;
    names=[parcel_names; "none"], type=:parcel_scale,
    groups=[parcel_network; "none"],               # the node of each scale, for :nested
    families=[
        CorrelationFamily(network_factors; type=:network, names=network_names),
        CorrelationFamily(parcel_factors; type=:parcel, names=parcel_names,
                          groups=parcel_network),
        CorrelationFamily(geo_factors; type=:geo, names=parcel_names,
                          groups=parcel_network),
    ])
prior = KernelPrior([Kernel(Φ' * N * Φ; name="I", type=:nuisance)];
    structure,
    levels=(parcel_scale=:hierarchical, network=:hierarchical,
            parcel=:hierarchical, geo=:hierarchical),
    correlated=[(:parcel_scale, :parcel, :geo)])  # one joint tree, units matched by name
```

The families are ordered coarse to fine, and every kernel lies inside one
kernel of each earlier family (a parcel inside its network). A weight's
`unit` defaults to its name, so naming the parcel and geodesic kernels by
their parcel is what lets `correlated` pair them with that parcel's scale.
One scale per network (`block` = the network) or one for the whole cortex
(a single block, `:flat`, since one weight has no spread to fit) changes only
the first three arguments and `names`.

| to get | write |
|---|---|
| parcels about their network's mean, networks about a root | `levels=:nested` for that type, and a `group` per weight |
| all weights of a type about one fitted mean | `:hierarchical` |
| a fixed Gaussian on each weight | `:flat` (`prior_mean`, `prior_sd`) |
| a unit's weights of several types to covary | `correlated=[(:a, :b)]`, the types sharing `levels` |
| the weights held during a fit | `fit_bool=(weights=false,)`, the start given by `weights=` or by a fit with `fit_kernel_weights!` |
| the weights fitted to a starting loading only | `fit!(lds, y; max_iter=1)` (the start alone), then `lds.fit_bool[7] = false` |

The tutorial [Kernel priors on a parcellated cortex](@ref) builds a whole
model comparison of this kind, sum-of-kernels and scale–correlation priors
alike, on a synthetic cortex, and shows how to give a subspace of the
latents (a frequency band of the dynamics, say) a prior of its own after the
fit.

### How it is fitted

`fit!` runs variational Laplace EM. The loading has a Gaussian posterior
``q(H)``, exact given ``R``; the latents are smoothed with the emission
precision ``\mathbb{E}[C^\top R^{-1} C]``, which the uncertainty of ``H`` makes
larger than that of its mean; the weights go to their MAP given
``\mathbb{E}[H H^\top]``; and the hyperprior's means and standard deviations are
updated from the weights' Laplace posterior. The trace is the variational bound
at the weights' MAP. It never decreases while the hyperprior is held (`:flat`
types); an update of a fitted hyperprior uses the weights' posterior
covariance, which that bound leaves out, and can lower it slightly.

The likelihood does not change under ``x \to T x``, ``H \to H T^{-1}``, but the
prior on ``H`` does. The emission's `gauge` field says how a fit settles this:
`:bound` (the default) lets the bound choose and takes the exact step along the
gauge each iteration, `:moment` rescales the latents to a unit second moment
each iteration (a constraint, so the trace is not monotone), and `:none` takes
no step.

`loglikelihood` of these models is the Gaussian one at the mean loading: a
plug-in score that compares with a `GaussianObservationModel` fit. They need a
`GaussianStateModel`, and are not available in an `SLDS`, in a composite
emission, or with `depends_on`.

### Kernel priors on the noise covariances

A [`KernelIWPrior`](@ref) puts the same kind of prior on `Q` or `R`: an
inverse-Wishart whose mean is the covariance of a [`KernelPrior`](@ref),

```math
\Sigma \sim \mathcal{IW}\big(\nu, (\nu - d - 1) K(w)\big), \qquad
\mathbb{E}[\Sigma] = K(w) = \sum_g e^{w_g} Z_g \;(+\text{structure}),
```

with the weights fitted alongside the model. The covariance becomes a latent
variable: `fit!` keeps its variational posterior
``q(\Sigma) = \mathcal{IW}(\nu + N, \Psi + S)`` (``S`` the expected residual
scatter of the ``N`` transitions or bins), stores ``\mathbb{E}[\Sigma^{-1}]^{-1}``
in the model so that the smoother sees the posterior precision, and moves the
weights to their MAP given ``\mathbb{E}[\Sigma^{-1}]`` each iteration. `dof`
(``\nu > d + 1``, by default ``d + 2``) sets how hard ``\Sigma`` is pulled to ``K(w)``. The trace is
the variational bound; it never decreases while the hyperprior is held.

The two are independent; use either or both.

- **`R`** is in sensor space, so its kernels need no care about the latents:
  for example the sensor image of a cortical covariance (an unmodelled brain
  background) beside a nuisance kernel for the sensor noise. It works with any
  Gaussian emission, including the kernel-prior ones above.
- **`Q`** is anatomical only if its kernels are expressed in the latents'
  coordinates, which any invertible change of coordinates would otherwise
  scramble. Two ways:
  - a **fixed basis**: hold `C = Φ` (`C_fixed=true`); the latents are the
    basis's coordinates and `Q`'s kernels are given in them;
  - a **learned loading** in a basis (a
    [`ConstrainedGaussianObservationModel`](@ref), `C = Φ H` with `H` fitted):
    `Q`'s kernels are given in the basis's coordinates (`r × r`) and projected
    onto the latents through the current `H`. `projection=:noise_weighted`
    (the default) uses `K̃ = (H'Z⁻¹H)⁻¹`, the covariance of the least-squares
    latent image of noise distributed as `Z`; `projection=:euclidean` uses the
    orthogonal projection `H⁺ Z H⁺'`. The projection moves with the latents,
    so the fit needs no choice of coordinates. Because the prior now depends on
    `H`, each iteration takes the closed-form `H` and then up to
    `loading_iters` gradient steps on the bound with the prior's term in `H`,
    never ending below the current loading.

  A `Q` prior is refused with a kernel prior on the loading, and with a free
  `C`.

Together with the kernel prior on the loading, this gives a set of models that
put the anatomy in different places, each with `H` (or `C`) estimated:

| anatomy in | emission | `R_prior` | `Q_prior` |
|---|---|---|---|
| `R` | `ConstrainedGaussianObservationModel` | `KernelIWPrior` | — |
| `Q` | `ConstrainedGaussianObservationModel` | — | `KernelIWPrior` (projected) |
| `Q` and `R` | `ConstrainedGaussianObservationModel` | `KernelIWPrior` | `KernelIWPrior` (projected) |
| `H` (and optionally `R`) | `ConstrainedKernelGaussianObservationModel` | optional | — |
| `Q`, `R`, fixed basis | `GaussianObservationModel(; C=Φ, C_fixed=true)` | optional | `KernelIWPrior` |

A projected `Q` is `k × k`, so its prior has only `k(k + 1)/2` numbers to learn
its weights from: a few kernels, not a parcel-by-parcel structure.

```julia
# kernels in the basis's coordinates (r × r); Φ (p × r), the sources' gain L
Z(K) = Φ' * L * K * L' * Φ
Q_prior = KernelIWPrior(
    KernelPrior([Kernel(Z(K_geo); name="geo", type=:cortex),
                 Kernel(Matrix(1.0I, r, r); name="local", type=:nuisance)]),
)                                            # dof = k + 2, noise-weighted projection
R_prior = KernelIWPrior(
    KernelPrior([Kernel(L * K_depth * L'; name="brain", type=:cortex),
                 Kernel(N_sensor; name="sensor", type=:nuisance)]);
    dof=2p,
)
state_model = GaussianStateModel(; A, Q, b, x0, P0, Q_prior)
emission = ConstrainedGaussianObservationModel(; basis=Φ, H=H0, R, R_prior)
lds = LinearDynamicalSystem(state_model, emission)
fit!(lds, y)
kernel_weights(Q_prior), kernel_weights(R_prior)

# or a fixed basis: the latents are Φ's r coordinates, the kernels the same Z(K)
fixed = GaussianObservationModel(; C=Φ, C_fixed=true, R, d, R_prior)
```

`C_fixed=true` holds `C` while `d` and `D` are fitted. With a fixed basis, the
part of `d` inside the basis's span trades with the latents' mean (`b`,
`x0`); only the rest is identified. A `KernelIWPrior` needs a
`GaussianStateModel` and is not available in an `SLDS`, in a composite
emission, with `depends_on`, with the `gauge_*` options of `fit!` (on `Q`), or
with `R_diagonal` (on `R`).

### A kernel prior on the transitions

A [`KernelMNPrior`](@ref) puts a matrix-normal prior on `A` whose row and column
covariances are kernel covariances:

```math
A \sim \mathcal{MN}(m I, U, V), \qquad
\operatorname{Cov}(A_{ij}, A_{kl}) = U_{ik} V_{jl}, \qquad
\operatorname{Var}(A_{ij}) = U_{ii} V_{jj}.
```

Row ``i`` of `A` receives and column ``j`` sends, so `U` is a **receiver**
kernel and `V` a **sender** one: with a scale weight per region, the spread of a
coupling factors into the receiver's gain times the sender's, and the fitted
weights are receiver and sender profiles. It expresses separable structure only
("`j` is a strong sender", not "`j` drives `i`"), and one overall scale moves
freely between `U` and `V`, so the profiles are relative.

`A` becomes a latent variable with a Gaussian posterior ``q(A)``, exact given
``\mathbb{E}[Q^{-1}]`` and the point `b`, `B` (the same two-Kronecker solve as
the loading's). The smoother sees ``\mathbb{E}[A^\top Q^{-1} A]``, `Q`'s update
includes `A`'s uncertainty, and each iteration fits `m` and the weights of `U`
and `V` in turn. [`dynamics_posterior`](@ref) returns ``q(A)``;
`kernel_weights(prior)` the receiver (`rows`) and sender (`cols`) weights.

The kernels are a source-space transition seen in the latents' coordinates:
with ``J`` the map from latents to sources, ``U = J^{+} K_{\text{recv}} J^{+\top}``
and ``V = J^\top K_{\text{send}} J``. So the `rows` kernels are covariance-type
(``G K G^\top``, ``G = \Phi^\top L``, as for `Q`) and the `cols` kernels
reconstruction-type (``G^{+\top} K G^{+}``, with ``G^{+}`` a source estimate's
operator). With a fixed basis they are given in the latents' coordinates; with
a learned loading in the basis's, and projected through `H` (the rows as `Q`'s
are, the columns by ``H^\top Z H``), with the loading's polish taking the
prior's term too.

```julia
A_prior = KernelMNPrior(
    KernelPrior([Kernel(Z_recv(K); name=n, type=:receiver) for (n, K) in regions]),
    KernelPrior([Kernel(Z_send(K); name=n, type=:sender) for (n, K) in regions]),
)
state_model = GaussianStateModel(; A, Q, b, x0, P0, A_prior, Q_prior)
lds = LinearDynamicalSystem(state_model,
                            ConstrainedGaussianObservationModel(; basis=Φ, H=H0, R, R_prior))
fit!(lds, y)
kernel_weights(A_prior).cols      # the sender profile
```

The prior says how much couplings vary, not where they are. An
[`MNMeanBasis`](@ref) (`KernelMNPrior(...; mean_basis)`) says where:
``\mathbb{E}[A] = m I + \sum_c \beta_{p(c)} l_c r_c^\top``, rank-one terms in
the kernels' coordinates (for example a region receiving from the others of its
network), each coefficient in a group whose coefficients share a fitted
location and scale, Gaussian or Student t (`df`), or a fixed `N(0, sd²)`. The
fit keeps ``q(\beta)`` Gaussian and the t's scales ``q(\lambda)`` Gamma, and
updates them with `m`; with a learned loading the terms are seen through `H`
(``P l_c`` and ``H^\top r_c``, ``P = (H^\top H)^{-1} H^\top``), and the
loading's polish takes the mean's term. [`mean_coefficients`](@ref) returns
them.

A [`ConstrainedGaussianObservationModel`](@ref) with an `H_mask` holds `H` at
zero outside the mask (each latent on its own block of basis columns); priors
on `Q` and `A` then see its latents directly, in their own coordinates.

A [`KernelInputPrior`](@ref) (`B_prior`) puts kernel priors on the columns of
`B` by groups of inputs: each input of a group is a draw of its footprint on the
latents, ``B_{:,c} \sim N(0, U_g)``, with `U_g` in the receivers' coordinates
(as `A`'s rows), and `rows` links a group to some latents (zero elsewhere), with
latents in their own coordinates. `q(B)` is Gaussian over the free entries,
mean-field with `q(A)`, and [`input_posterior`](@ref) returns it.

Which priors combine, with `H` (or `C`) estimated in every case:

| | fixed basis (`C_fixed`) | learned loading, no `H` prior | `H` prior |
|---|---|---|---|
| `R` | ✓ | ✓ | ✓ |
| `Q` | ✓ | ✓ (projected) | ✓ (projected, plug-in) |
| `A` | ✓ | ✓ (projected) | ✓ (projected, plug-in) |
| `B` | ✓ | ✓ (projected) | ✓ (projected, plug-in) |
| any of `A`, `B`, `Q` with `R` | ✓ | ✓ | ✓ |

With a kernel prior on the loading the latent-side priors are seen through the
posterior mean of `H`: they shape `q(A)`, `q(B)` and `Q` but not `q(H)` (a
plug-in, so the bound may dip as `H` moves), and the emission's gauge step
carries their posteriors along. Without a prior on the loading its polish takes
their terms.

An `A` prior is refused with an `AB_prior` (two priors on `A`), a free `C`, the
`gauge_*` options, `depends_on`, an `SLDS` and a composite emission; so is a `B`
prior. `loglikelihood` is the plug-in one at the mean `A`, and
these fits use the per-trial mean pass (the batched one has no term for `A`'s
uncertainty).

## [A held nuisance block](@id nuisance-block)

Recordings often carry a second process that is not of interest but is as
autocorrelated as the signal: ambient interference in MEG, for example, which a
recording of the empty room measures on its own. A linear dynamical system has
no way to tell such a process from the signal (both are dynamics), so its
latents keep it. A [`NuisanceLDS`](@ref) adds it as a second block of latents
whose parameters are fitted beforehand and held:

```math
\begin{aligned}
y_t &= C x_t + C_n z_t + d + v_t, & v_t &\sim \mathcal N(0, R)\\
x_{t+1} &= A x_t + b + B u_t + L \nu_t + w_t, & w_t &\sim \mathcal N(0, Q)\\
z_{t+1} &= A_n z_t + b_n + \nu_t, & \nu_t &\sim \mathcal N(0, s\,Q_n)
\end{aligned}
```

```julia
room = LinearDynamicalSystem(room_state, room_emission)
fit!(room, y_room)                          # the recording without the signal
block = NuisanceBlock(room)                 # its C, A, b, Q; stationary start
model = NuisanceLDS(lds, block; fit_scale=true)
trace = fit!(model, y)                      # fits `lds` in place
out = smooth(model, y)                      # out.x, out.z, out.nuisance = C_n z
```

`lds` is any Gaussian LDS with a `GaussianObservationModel` or a constrained or
kernel-prior emission. The E-step is the smoother of the joint model of
``[x; z]``; the M-step is `lds`'s own, on the sufficient statistics of
``y - C_n z``, so its priors, held parameters and gauge apply as they do
without the block, and after the fit `lds` holds the signal's parameters with
the nuisance process taken out of its latents. The block's ``C_n`` is never
written, nor are ``A_n``, ``b_n`` and ``Q_n`` unless `fit_dynamics` is set.
Three things about it can be fitted:

- `fit_scale`: ``s``, one scale on the block's process noise and initial
  covariance, for a nuisance whose amplitude in the data differs from its
  amplitude in the recording the block came from;
- `fit_cross`: ``L``, a regression of the signal's process noise on the
  nuisance's, which is a cross block ``s L Q_n`` of the joint process-noise
  covariance (`lds`'s `Q` is then the conditional one).
- `fit_dynamics`: ``A_n``, ``b_n`` and ``Q_n`` (the loading stays held), by
  their MAP under a [`NuisancePrior`](@ref). Not with `fit_scale` or
  `fit_cross`.

The split between the two blocks is identified by the held parameters alone:
a signal model with enough latents can describe the nuisance itself, and then
the likelihood does not say which block holds it. So by default the scale is
held (the nuisance has the amplitude it had in the recording the block came
from) and the processes are independent (``L = 0``).
[`nuisance_cross`](@ref) reports the cross block a full process-noise M-step
would give, as covariances and canonical correlations between the two blocks'
innovations: at the generating parameters it is zero up to sampling error, so
it tests the independence without giving it up.

### A block from an empty room, and its dynamics under the room's prior

[`nuisance_room`](@ref) builds the block from a recording of the nuisance
alone, in the model's coordinates: its loading is the recording's `m` leading
spatial modes (in MEG, the signal-space projection vectors of the empty room),
its latents the recording projected on them, and its dynamics a VAR(1) fitted
to those latents by least squares. It also returns the transitions' sufficient
statistics as a conjugate (matrix-normal–inverse-Wishart) prior,
[`NuisancePrior`](@ref): fitting the block's dynamics under it is fitting them
to the task data and the recording together, the recording counted `weight`
times.

```julia
block, prior = nuisance_room(Y_room, 8; segments, weight=1.0)
model = NuisanceLDS(lds, block; fit_dynamics=true, prior)
fit!(model, y)                 # fits `lds`, and the block's A, b and Q
```

With the dynamics fitted, the block can follow interference whose spectrum in
the task differs from the empty room's, while the room's statistics keep it
from absorbing the signal: a large `weight` holds the room's dynamics, a small
one lets the task data decide. The bound `fit!` reports adds the prior's log
density.

## Several observation models at once

One latent process can be measured in more than one way — spike counts *and*
kinematics, say. Hand `LinearDynamicalSystem` a `NamedTuple` of observation
models instead of one and they all read out the same latent state, with the
observations supplied under the same keys:

```julia
lds = LinearDynamicalSystem(
    state_model,
    (kin = GaussianObservationModel(C_kin, R_kin, d_kin),
     spk = PoissonObservationModel(C_spk, d_spk)),
)

fit!(lds, (kin = Ykin, spk = Yspk); uy = (kin = Vkin, spk = Vspk))
```

The members are conditionally independent given the latent path, so
`log p(y | x) = Σₘ log p(yₘ | x)` and every emission term is a sum over them.
Each keeps its own channel count, priors, `depends_on`, `group_seeds` and
`fit_bool` flags; they may be all of one type or mixed.

A member is reached by its key, and a member's parameter by the key-suffixed
name:

```julia
lds.obs_model.kin      # the GaussianObservationModel
lds.obs_model.kin.C
lds.obs_model.C_kin    # the same array
```

That suffixed spelling is what the rest of the API uses, so one emission can be
estimated per session, or frozen, while another is not:

```julia
set_depends_on!(lds.obs_model, (C_kin = session, d_kin = session, R_kin = session))
group_parameter(lds.obs_model, :C_kin, :session_a)

LinearDynamicalSystem(state_model, obs; fit_bool = (spk = (C = false,),))
fit!(slds, y; tied_params = (:C_spk, :d_spk))    # share one readout across regimes
```

See [`CompositeObservationModel`](@ref) and the
[multiple observation models tutorial](tutorials/multi_observation_example.md).


## Sampling from Linear Dynamical Systems

You can generate synthetic data from fitted LDS models. Pass a scalar
`tsteps::Integer` for a single trial, or a vector of per-trial lengths
to sample a multi-trial dataset (trial lengths may differ):

```@docs
Random.rand(rng::AbstractRNG, lds::LinearDynamicalSystem{T,S,O}, tsteps::Integer) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:AbstractObservationModel{T}}
```

## Inference in Linear Dynamical Systems

In StateSpaceDynamics.jl, we directly maximize the complete-data log-likelihood function with respect to the latent states given the data and the parameters of the model. In other words, the **maximum a posteriori** (MAP) estimate of the latent state path is:

```math
\underset{x}{\text{argmax}}  \left[ \log p(x_1) + \sum_{t=2}^T \log p(x_t \mid x_{t-1}) + \sum_{t=1}^T \log p(y_t \mid x_t) \right]
```

This MAP estimation approach has the same computational complexity as traditional Kalman filtering and smoothing — ``\mathcal{O}(T)`` — but is significantly more flexible. Notably, it can handle **nonlinear observations** and **non-Gaussian noise** while still yielding **exact MAP estimates**, unlike approximate techniques such as the Extended Kalman Filter (EKF) or Unscented Kalman Filter (UKF).

## Newton's Method for Latent State Optimization

To find the MAP trajectory, we iteratively optimize the latent states using Newton's method. The update equation at each iteration is:

```math
x^{(i+1)} = x^{(i)} - \left[ \nabla^2 \mathcal{L}(x^{(i)}) \right]^{-1} \nabla \mathcal{L}(x^{(i)})
```

Where:

- ``\mathcal{L}(x)`` is the complete-data log-likelihood:

```math
\mathcal{L}(x) = \log p(x_1) + \sum_{t=2}^T \log p(x_t \mid x_{t-1}) + \sum_{t=1}^T \log p(y_t \mid x_t)
```

- ``\nabla \mathcal{L}(x)`` is the gradient of the full log-likelihood with respect to all latent states
- ``\nabla^2 \mathcal{L}(x)`` is the Hessian of the full log-likelihood

This update is performed over the entire latent state sequence ``x_{1:T}``, and repeated until convergence.

For **Gaussian models**, ``\mathcal{L}(x)`` is quadratic and Newton's method converges in a single step — recovering the exact Kalman smoother solution. For **non-Gaussian models**, the Hessian is not constant and the optimization is more complex. However, the MAP estimate can still be computed efficiently using the same approach as the optimization problem is still convex.

```@docs
smooth
```

## Laplace Approximation of Posterior for Non-Conjugate Observation Models

In the case of non-Gaussian observations, we can use a Laplace approximation to compute the posterior distribution of the latent states. For Gaussian observations (which are conjugate with the Gaussian state model), the posterior is also Gaussian and is the exact posterior. However, for non-Gaussian observations, we can approximate the posterior using a Gaussian distribution centered at the MAP estimate of the latent states. This approximation is given by:

```math  
p(x \mid y) \approx \mathcal{N}(x^{*}, -\left[ \nabla^2 \mathcal{L}(x^{*}) \right]^{-1})
```

Where:

- ``x^{*}`` is the MAP estimate of the latent states
- ``\nabla^2 \mathcal{L}(x^{*})`` is the Hessian of the log-likelihood at the MAP estimate

Despite the requirement of inverting a Hessian of dimension ``(d \times T) \times (d \times T)``, this is still computationally efficient, as the Markov structure of the model renders the Hessian block-tridiagonal, and thus the inversion is tractable.

## Learning in Linear Dynamical Systems

Given the latent structure of state-space models, we must rely on either the Expectation-Maximization (EM) or Variational Inference (VI) approaches to learn the parameters of the model. StateSpaceDynamics.jl supports both EM and VI. For LDS models, we can use Laplace EM, where we approximate the posterior of the latent state path using the Laplace approximation as outlined above. Using these approximate posteriors (or exact ones in the Gaussian case), we can apply closed-form updates for the model parameters.

!!! warning "Identifiability caveats in LDS"
    LDS parameters are **not uniquely identifiable**. For any invertible matrix ``S``,
    the reparameterization
    ```math
    \begin{aligned}
    x'_t &= S x_t,\\
    A' &= S A S^{-1},\\
    C' &= C S^{-1},\\
    Q' &= S Q S^\top,\\
    R' &= R
    \end{aligned}
    ```
    yields the **same likelihood**. Practical consequences:

    - **Scale/rotation ambiguity:** the latent space can be arbitrarily scaled/rotated.
    - **Sign & permutation flips:** columns of ``C`` (and corresponding rows/cols of ``A``) can swap or flip signs with no change in fit.
    
    **Common remedies**
    
    - Fix a convention for the latent scale, e.g. set ``Q = I`` or constrain ``\mathrm{diag}(Q)=1``.
    - Encourage a canonical orientation, e.g. enforce **orthonormal columns in ``C``** (up to sign) after each M-step. (Not yet implemented)
    - When comparing fits across runs, align parameters via a **Procrustes** or **Hungarian** matching step.
    
    These issues affect **parameter interpretability** but not **predictive performance**; be cautious when interpreting individual entries of ``A``, ``C``, or ``Q``.

```@docs
fit!(lds::LinearDynamicalSystem{T,S,O}, y::StateSpaceDynamics.CompositeObservations{T}; max_iter::Int=100, tol::Float64=1e-6, progress::Bool=true) where {T<:Real,S<:AbstractGaussianStateModel{T},O<:StateSpaceDynamics.QuadraticEmission{T}}
```

## Inverse-Wishart Priors on Covariances (MAP)

To encourage well-conditioned covariance estimates, StateSpaceDynamics.jl supports **Inverse-Wishart (IW)** priors on the covariance matrices of a Linear Dynamical System.  
These can be used to impose **shrinkage** toward a target scale, yielding **maximum a posteriori (MAP)** estimates instead of pure MLEs.

You can attach an IW prior to:

- The **process noise covariance** `Q_prior`
- The **initial state covariance** `P0_prior`
- The **observation noise covariance** `R_prior` (Gaussian models only)

```@docs
IWPrior
```

### Definition

For a covariance matrix ``\Sigma \in \mathbb{R}^{d\times d}``,

```math
\Sigma \sim \text{IW}(\Psi, \nu),
\qquad
p(\Sigma)\propto |\Sigma|^{-(\nu+d+1)/2}\exp\!\Big[-\tfrac12\operatorname{tr}(\Psi\,\Sigma^{-1})\Big].
```

- ``\Psi`` is the **scale matrix** (positive-definite).  
- ``\nu`` is the **degrees of freedom**.  
  A proper mode exists when ``\nu > d+1``.

Given ``n`` effective samples and sample statistic ``S``,
the posterior is

```math
\Sigma\mid\text{data}\sim\text{IW}(\Psi+S,\;\nu+n)
```

and the **MAP** (mode) update used internally is

```math
\widehat{\Sigma}_{\text{MAP}}
=\frac{\Psi+S}{\nu+n+d+1}.
```

### Example: Adding IW Priors to an LDS

```julia
using LinearAlgebra, Random, StateSpaceDynamics

rng = MersenneTwister(42)
D, P = 3, 4

# Proper SPD scale matrices (avoid UniformScaling)
ΨQ  = diagm(0 => fill(0.01, D))
ΨP0 = diagm(0 => fill(0.01, D))
ΨR  = diagm(0 => fill(0.01, P))

Qprior  = IWPrior(Ψ = ΨQ,  ν = D + 3.0)
P0prior = IWPrior(Ψ = ΨP0, ν = D + 3.0)
Rprior  = IWPrior(Ψ = ΨR,  ν = P + 3.0)

# Gaussian LDS
A = 0.9I + 0.05randn(rng, D, D)
Q = Matrix(I, D, D) .* 0.3
b = zeros(D); x0 = zeros(D); P0 = Matrix(I, D, D) .* 0.8

C = randn(rng, P, D)
R = Matrix(I, P, P) .* 0.25
d = 0.1 .* randn(rng, P)

gsm = GaussianStateModel(A=A, Q=Q, b=b, x0=x0, P0=P0,
                         Q_prior=Qprior, P0_prior=P0prior)
gom = GaussianObservationModel(C=C, R=R, d=d, R_prior=Rprior)
lds = LinearDynamicalSystem(gsm, gom)

X, Y = rand(rng, lds, fill(100, 5))   # 5 trials of 100 timesteps each
fit!(lds, Y; max_iter=20, progress=false)
```

### Effect on Learning

- When a prior is present, the M-step uses the MAP mode formula above.  
- The reported **ELBO** includes IW log-prior terms (up to constants), so convergence still tracks the true MAP objective.  
- With small datasets or high-dimensional states, the priors keep ``Q``, ``P_0``, and ``R`` **positive-definite and well-conditioned**.

### Choosing ``\Psi`` and ``\nu``

| Goal | Typical choice | Notes |
|------|----------------|-------|
| Mild shrinkage | ``\Psi = 0.01I``, ``\nu = d+3`` | Gentle pull toward small covariances |
| Strong regularization | Larger ``\nu`` | Acts like adding pseudo-samples |
| Data-scaled prior | ``\Psi`` ≈ empirical covariance | Centers shrinkage around realistic scale |

> **Tip:** In Julia, `I` is a `UniformScaling` (not a matrix).  
> Use `Matrix(I, d, d)` or `diagm(0 => fill(..., d))` to build ``Ψ``.

## Matrix-Normal Priors on Regression Coefficients (MAP)

The M-step updates for the dynamics and emission parameters are (multivariate) linear
regressions: the dynamics update fits the stacked coefficient matrix ``[A\; b]`` and the
emission update fits ``[C\; d]``. StateSpaceDynamics.jl supports a **matrix-normal (MN)**
prior on these coefficient matrices, turning each regression into a MAP update (a ridge
regression when ``M_0 = 0``):

```math
W_{\text{MAP}} = (XY^\top + M_0 \Lambda)(XX + \Lambda)^{-1}
```

where ``M_0`` is the prior mean and ``\Lambda`` the column precision. Setting
``M_0 = 0`` recovers ordinary ridge regression; ``\Lambda = 0`` recovers the unpenalized
least-squares update.

You can attach an MN prior to:

- The stacked dynamics matrix via `AB_prior` on a [`GaussianStateModel`](@ref)
- The stacked emission matrix via `CD_prior` on a [`GaussianObservationModel`](@ref) or
  [`PoissonObservationModel`](@ref)
- The initial state mean ``x_0`` via `x0_prior` on a [`GaussianStateModel`](@ref)
  (see below)

The MN prior is kept separate from the covariance priors on purpose: pairing an
`AB_prior`/`CD_prior` with the matching `Q_prior`/`R_prior` ([`IWPrior`](@ref)) recovers a
full matrix-normal-inverse-Wishart (MNIW) prior, but each half can also be used on its
own — e.g. the Poisson observation model has no noise covariance, so only the MN half
applies there.

```@docs; canonical = false
MNPrior
```

### Example: Adding MN priors to an LDS

All three coefficient matrices can carry an MN prior at once. The stacked matrices are
``[A\; b]`` (``D \times (D+1)``) and ``[C\; d]`` (``P \times (D+1)``), and ``x_0`` is a
length-``D`` intercept:

```julia
using LinearAlgebra, StateSpaceDynamics

D, P = 3, 4
λ = 1e-2

# Shrink [A b] toward a random walk (A → I, b → 0):
AB_prior = MNPrior(M₀ = hcat(Matrix(I, D, D), zeros(D)),
                   Λ  = Matrix(I, D + 1, D + 1) .* λ)
# Ridge on [C d] (shrink toward 0):
CD_prior = MNPrior(M₀ = zeros(P, D + 1),
                   Λ  = Matrix(I, D + 1, D + 1) .* λ)
# Pull the initial mean x0 toward 0 with κ₀ = 1 pseudo-observation:
x0_prior = x0_mean_prior(zeros(D); κ₀ = 1.0)

gsm = GaussianStateModel(A=A, Q=Q, b=b, x0=x0, P0=P0,
                         AB_prior=AB_prior, x0_prior=x0_prior)
gom = GaussianObservationModel(C=C, R=R, d=d, CD_prior=CD_prior)
```

## Composing Priors: Full MNIW + NIW

Because the mean and covariance halves attach independently, you can pair every MN prior
with its matching IW prior to place a full **matrix-normal-inverse-Wishart (MNIW)** prior
on each regression :``(AB, Q)`` and ``(CD, R)`` or 
an **NIW** prior on the initial state ``(x_0, P_0)``:

```julia
using LinearAlgebra, Random, StateSpaceDynamics

rng = MersenneTwister(42)
D, P = 3, 4
λ = 1e-2

# Model parameters
A = 0.9I + 0.05randn(rng, D, D)
Q = Matrix(I, D, D) .* 0.3
b = zeros(D); x0 = zeros(D); P0 = Matrix(I, D, D) .* 0.8
C = randn(rng, P, D)
R = Matrix(I, P, P) .* 0.25
d = 0.1 .* randn(rng, P)

# Covariance (IW) halves
Q_prior  = IWPrior(Ψ = diagm(0 => fill(0.01, D)), ν = D + 3.0)
R_prior  = IWPrior(Ψ = diagm(0 => fill(0.01, P)), ν = P + 3.0)
P0_prior = IWPrior(Ψ = diagm(0 => fill(0.01, D)), ν = D + 3.0)

# Mean (MN) halves
AB_prior = MNPrior(M₀ = hcat(Matrix(I, D, D), zeros(D)), Λ = Matrix(I, D + 1, D + 1) .* λ)
CD_prior = MNPrior(M₀ = zeros(P, D + 1),                 Λ = Matrix(I, D + 1, D + 1) .* λ)
x0_prior = x0_mean_prior(zeros(D); κ₀ = 1.0)

# AB_prior + Q_prior → MNIW on (AB, Q); CD_prior + R_prior → MNIW on (CD, R);
# x0_prior + P0_prior → NIW on (x0, P0).
gsm = GaussianStateModel(A=A, Q=Q, b=b, x0=x0, P0=P0,
                         AB_prior=AB_prior, Q_prior=Q_prior,
                         x0_prior=x0_prior, P0_prior=P0_prior)
gom = GaussianObservationModel(C=C, R=R, d=d,
                               CD_prior=CD_prior, R_prior=R_prior)
lds = LinearDynamicalSystem(gsm, gom)

X, Y = rand(rng, lds, fill(100, 5))   # 5 trials of 100 timesteps each
fit!(lds, Y; max_iter=20, progress=false)
```

Any subset works.

### What is being estimated

The matrix-normal halves are **normalized** priors, `W | Σ ~ MN(M₀, Σ, Λ⁻¹)`, whose
density carries a factor ``|Σ|^{-q/2}`` for a coefficient matrix with ``q`` columns. When
``Σ`` is fitted that factor matters, and the covariance updates are the joint MAP of the
full prior: under an MNIW pair

```math
\hat\Sigma = \frac{\Psi + S + (W - M_0)\,\Lambda\,(W - M_0)^\top}{\nu + N + q + d + 1},
```

with ``S`` the residual scatter over ``N`` observations, and
``(S + (W - M_0)\Lambda(W - M_0)^\top)/(N + q)`` with no inverse-Wishart half — the
``+1`` of the textbook normal–inverse-Wishart mode is the ``q = 1`` case of ``x_0``. The
coefficient update above does not involve ``\Sigma``, so it is unchanged. A covariance
shared by several coefficient versions (a `depends_on` group, or a covariance tied across
the states of an [`SLDS`](@ref)) adds each version's ``q``; under a partial tie of a
regression across discrete states the shared columns carry one prior factor, on the
first state, and each state's free columns one each.

The reported ELBO includes these log-priors up to constants that depend only on the
hyperparameters (``2\pi`` and ``\Lambda`` factors, the inverse-Wishart normalizer), so it is
the MAP objective the fit maximizes. Compare it across fits with the same prior; across
prior settings or dimensions, compare held-out scores.

## Parameters that depend on an ancillary variable

Both sub-models carry a `depends_on` field. Leaving it `nothing` (the default)
gives the usual behaviour: one parameter set shared by every trial. Setting it
to a `NamedTuple` of per-trial label vectors makes the named parameters be
**estimated separately for each group of trials**.

The motivating case is stitching several recording sessions from one animal.
The latent dynamics belong to the animal and should be pooled; the emissions
belong to the session, because each session records a different set of neurons:

```julia
using LinearAlgebra, Random, StateSpaceDynamics

session = vcat(fill(:day1, 20), fill(:day2, 15))   # one label per trial

gsm = GaussianStateModel(A = A, Q = Q, b = b, x0 = x0, P0 = P0)
gom = GaussianObservationModel(C = C, R = R, d = d)
gom.depends_on = (C = session, d = session, D = session, R = session)        # C, d, D and R per session

lds = LinearDynamicalSystem(gsm, gom)
fit!(lds, Y; max_iter = 50)

group_labels(gom, :C)                # [:day1, :day2]
group_parameter(gom, :C, :day1)      # that session's emission matrix
group_parameter(gom, :R, :day2)      # that session's observation noise
```

### Which names are valid

Keys are literal parameter names. They resolve to the groups `fit_bool` uses,
because those parameters are fit jointly as one regression:

| Name(s)          | Group                  | `fit_bool` index    |
|:-----------------|:-----------------------|:--------------------|
| `:x0`            | initial state mean     | 1                   |
| `:P0`            | initial state cov      | 2                   |
| `:A`, `:b`, `:B` | dynamics `[A b B]`     | 3                   |
| `:Q`             | process noise          | 4                   |
| `:C`, `:d`, `:D` | emission `[C d D]`     | 5                   |
| `:R`             | observation noise      | 6 (Gaussian only)   |

A name never stands in for its group. `depends_on = (C = session,)` is an
error, not shorthand for grouping `[C d D]`: "`C` depends on the session" reads
as a claim about `C` alone, and the regression can only be fitted whole. Name
every member of the group or none of them — and members given different label
vectors are an error too.

A model with no observation input has no `D` to fit, so `(C = session, d =
session)` is the whole group there; add `D = session` once the model carries a
`D` with columns.

Labels can be `Symbol`s, integers or strings — anything comparable. Groups are
ordered by first appearance in the vector set on the model.

Different groups may use different label vectors: `(Q = condition, C = session,
d = session, D = session)` fits one `Q` per condition and one `[C d D]` per
session.

### Held-out data

The label vectors live on the model and have one entry per fitted trial, so
scoring a held-out set with a different trial count needs its own labels.
`fit!`, `smooth`, `elbo`, `loglikelihood` and `rand` all take a `depends_on`
keyword that overrides the stored labels for that call:

```julia
ll = loglikelihood(
    lds, Y_test;
    depends_on = (C = session_test, d = session_test, D = session_test,
                  R = session_test),
)
```

An override re-assigns trials to groups the model already declares; it cannot
introduce a new parameter set.

### Priors, SLDS, and cost

All versions of a parameter share the model's prior (`Q_prior`, `R_prior`,
`CD_prior`, …), and each version contributes its own log-prior term to the
ELBO.

A Poisson LDS supports the same field on its emission — `(C = session,)` fits
one `[C d D]` per session. The Poisson emission is not conjugate, so its M-step
runs one LBFGS solve per version of `[C d D]`, over the trials of every group
that shares that version; the state side flows through the pooled sufficient
statistics exactly as in the Gaussian case.

An `SLDS` supports the same field on each regime's sub-models. The grouping of
trials is a property of the data, so every regime must declare the same labels;
only the fitted values differ per regime. `x0` and `P0` stay tied across
regimes, as they are for an ungrouped SLDS.

Grouping does not give up the efficiency of equal-length epochs. Trials that
share every parameter form a *cell*, and the smoother computes one covariance
per cell and shares it across that cell's trials, exactly as it does across all
trials of an ungrouped model. The expensive `O(D²·T)` workspace storage is
allocated once and reused across cells, so a grouped fit's memory tracks an
ungrouped one's rather than growing with the number of sessions.
