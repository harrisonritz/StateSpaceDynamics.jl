# Shared code for the marginal-curvature prototype.
#
# Model (no feedthrough D):
#   x_{t+1} = A x_t + B u_t + w_t,  w ~ N(0, Q)
#   y_t     = C x_t + v_t,          v ~ N(0, R)
#   x_1 ~ N(m1, P1)
# A trial is Y (m x T) and U (p x (T-1)); u_t drives the transition t -> t+1.

using LinearAlgebra, Random

# ---------------------------------------------------------------- simulation
function simulate(rng, A, B, C, Q, R, m1, P1, Us)
    n = size(A, 1); m = size(C, 1)
    LQ = cholesky(Symmetric(Q)).L; LR = cholesky(Symmetric(R)).L
    LP = cholesky(Symmetric(P1)).L
    Ys = Matrix{Float64}[]; Xs = Matrix{Float64}[]
    for U in Us
        T = size(U, 2) + 1
        X = zeros(n, T)
        X[:, 1] = m1 + LP * randn(rng, n)
        for t in 1:T-1
            X[:, t+1] = A * X[:, t] + B * U[:, t] + LQ * randn(rng, n)
        end
        push!(Xs, X); push!(Ys, C * X .+ LR * randn(rng, m, T))
    end
    Ys, Xs
end

# two inputs: a stimulus bump, assigned to one of two conditions per trial
function make_inputs(rng, ntr, T)
    bump = [exp(-0.5 * ((t - 12) / 3)^2) for t in 1:T-1]
    [begin
        U = zeros(2, T - 1); U[rand(rng, 1:2), :] .= 2 .* bump; U
     end for _ in 1:ntr]
end

function random_stable(rng, n; rho=0.9)
    A = randn(rng, n, n)
    A .* (rho / maximum(abs, eigvals(A)))
end

# ---------------------------------------------------- (a) Kalman filter NLL
# Innovations form, generic in element type (ForwardDiff duals pass through).
function kalman_nll(A, B, C, Q, R, m1, P1, Ys, Us)
    m = size(C, 1)
    Tt = promote_type(eltype(A), eltype(B), eltype(C), eltype(Q), eltype(R),
                      eltype(m1), eltype(P1))
    nll = zero(Tt)
    for (Y, U) in zip(Ys, Us)
        a = m1; P = P1
        T = size(Y, 2)
        for t in 1:T
            e = Y[:, t] - C * a
            CP = C * P
            S = CP * C' + R
            F = cholesky(Symmetric((S + S') / 2))
            nll += (logdet(F) + dot(e, F \ e) + m * log(2π)) / 2
            K = (F \ CP)'                  # P C' S^-1
            af = a + K * e
            Pf = P - K * CP
            if t < T
                a = A * af + B * U[:, t]
                P = A * Pf * A' + Q
                P = (P + P') / 2
            end
        end
    end
    nll
end

# ------------------------------------- (b) canonical block-tridiagonal NLL
# J block tridiagonal: diagonal Jd[t], lower E[t] = J_{t+1,t}.  J is the same
# for every trial of one length (data and inputs only enter h), so the
# factorisation and the selected inverse are shared.
struct Smooth
    Jd::Vector{Matrix{Float64}}
    E::Vector{Matrix{Float64}}
    D::Vector{Matrix{Float64}}      # block pivots
    Dinv::Vector{Matrix{Float64}}
    L::Vector{Matrix{Float64}}      # L_t = E_t D_t^-1
    Vd::Vector{Matrix{Float64}}     # V_tt
    Vo::Vector{Matrix{Float64}}     # V_{t+1,t}
    xs::Vector{Matrix{Float64}}     # smoothed means, n x T per trial
    nll::Float64
end

sym(X) = (X + X') / 2

function blocksolve(Dinv, L, h)
    T = length(h); n = length(h[1])
    z = similar(h); z[1] = h[1]
    for t in 1:T-1
        z[t+1] = h[t+1] - L[t] * z[t]
    end
    x = zeros(n, T)
    x[:, T] = Dinv[T] * z[T]
    for t in T-1:-1:1
        x[:, t] = Dinv[t] * z[t] - L[t]' * x[:, t+1]
    end
    x
end

function smooth(A, B, C, Q, R, m1, P1, Ys, Us)
    n = size(A, 1); m = size(C, 1); T = size(Ys[1], 2)
    @assert all(size(Y, 2) == T for Y in Ys)
    Ω = inv(Symmetric(Q)); F = inv(Symmetric(R)); P1i = inv(Symmetric(P1))
    CFC = C' * F * C; AΩA = A' * Ω * A
    Z = zeros(n, n)
    Jd = [sym(CFC + (t < T ? AΩA : Z) + (t > 1 ? Ω : Z) + (t == 1 ? P1i : Z)) for t in 1:T]
    E = [-Ω * A for _ in 1:T-1]
    D = similar(Jd); Dinv = similar(Jd); L = similar(E)
    D[1] = Jd[1]; Dinv[1] = inv(Symmetric(D[1]))
    for t in 1:T-1
        L[t] = E[t] * Dinv[t]
        D[t+1] = sym(Jd[t+1] - L[t] * E[t]')
        Dinv[t+1] = Matrix(inv(Symmetric(D[t+1])))
    end
    logdetJ = sum(logdet(Symmetric(Dk)) for Dk in D)
    Vd = similar(Jd); Vo = similar(E)
    Vd[T] = Dinv[T]
    for t in T-1:-1:1
        Vo[t] = -Vd[t+1] * L[t]
        Vd[t] = sym(Dinv[t] + L[t]' * Vd[t+1] * L[t])
    end
    nll = 0.0; xs = Matrix{Float64}[]
    for (Y, U) in zip(Ys, Us)
        h = [C' * (F * Y[:, t]) for t in 1:T]
        h[1] += P1i * m1
        cq = 0.5 * dot(m1, P1i * m1) + 0.5 * sum(dot(Y[:, t], F * Y[:, t]) for t in 1:T)
        for t in 1:T-1
            b = B * U[:, t]
            h[t] -= A' * (Ω * b); h[t+1] += Ω * b
            cq += 0.5 * dot(b, Ω * b)
        end
        x = blocksolve(Dinv, L, h)
        c = cq + 0.5 * logdet(P1) + T / 2 * logdet(R) + (T - 1) / 2 * logdet(Q) +
            (n + T * m + (T - 1) * n) / 2 * log(2π)
        nll += c - 0.5 * sum(dot(h[t], x[:, t]) for t in 1:T) + 0.5 * logdetJ -
               T * n / 2 * log(2π)
        push!(xs, x)
    end
    Smooth(Jd, E, D, Dinv, L, Vd, Vo, xs, nll)
end

# --------------------------------------------- (c) Fisher-identity score, A
# grad_A loglik = Ω M, M = Σ_t [V_{t+1,t} - A V_tt + ρ_t x̄_t'].  Returns the
# gradient of the NLL, -Ω M.
function score_A(A, B, Q, S::Smooth, Us)
    n = size(A, 1); T = length(S.Vd)
    Ω = inv(Symmetric(Q))
    Mcov = sum(S.Vo[t] - A * S.Vd[t] for t in 1:T-1)   # shared over trials
    M = length(Us) * Mcov
    for (x, U) in zip(S.xs, Us), t in 1:T-1
        ρ = x[:, t+1] - A * x[:, t] - B * U[:, t]
        M += ρ * x[:, t]'
    end
    -Ω * M
end

# ------------------------------------ (d) tangent-smoother HVP of NLL in A
# Q, B, C, R, m1, P1 held.  Returns the n x n matrix D_v grad_A NLL for v = dA.
function hvp_A(dA, A, B, Q, S::Smooth, Us)
    n = size(A, 1); T = length(S.Vd)
    Ω = inv(Symmetric(Q))
    dE = -Ω * dA                                  # J̇_{t+1,t}
    dJmid = dA' * Ω * A + A' * Ω * dA             # J̇_tt, t < T
    Z = zeros(n, n)
    dJd = [t < T ? dJmid : Z for t in 1:T]
    # covariance tangent: differentiated LDL' and selected inverse (shared)
    dD = similar(S.D); dL = similar(S.L)
    dD[1] = dJd[1]
    for t in 1:T-1
        dL[t] = (dE - S.L[t] * dD[t]) * S.Dinv[t]
        dD[t+1] = dJd[t+1] - dL[t] * S.E[t]' - S.L[t] * dE'
    end
    dVd = similar(S.Vd); dVo = similar(S.Vo)
    dVd[T] = -S.Dinv[T] * dD[T] * S.Dinv[T]
    for t in T-1:-1:1
        dVo[t] = -dVd[t+1] * S.L[t] - S.Vd[t+1] * dL[t]
        dVd[t] = -S.Dinv[t] * dD[t] * S.Dinv[t] + dL[t]' * S.Vd[t+1] * S.L[t] +
                 S.L[t]' * dVd[t+1] * S.L[t] + S.L[t]' * S.Vd[t+1] * dL[t]
    end
    dM = length(Us) * sum(dVo[t] - dA * S.Vd[t] - A * dVd[t] for t in 1:T-1)
    for (x, U) in zip(S.xs, Us)
        # mean tangent: x̄̇ = J^-1 (ḣ - J̇ x̄), ḣ_t = -dA' Ω b_t
        rhs = [begin
            r = -dJd[t] * x[:, t]
            if t < T
                r -= dE' * x[:, t+1]
                r -= dA' * (Ω * (B * U[:, t]))
            end
            t > 1 && (r -= dE * x[:, t-1])
            r
        end for t in 1:T]
        dx = blocksolve(S.Dinv, S.L, rhs)
        for t in 1:T-1
            ρ = x[:, t+1] - A * x[:, t] - B * U[:, t]
            dρ = dx[:, t+1] - dA * x[:, t] - A * dx[:, t]
            dM += dρ * x[:, t]' + ρ * dx[:, t]'
        end
    end
    -Ω * dM
end

# dense n^2 x n^2 observed information for vec(A) from n^2 HVPs
function hessian_A_tangent(A, B, Q, S, Us)
    n = size(A, 1)
    H = zeros(n^2, n^2)
    for k in 1:n^2
        dA = zeros(n, n); dA[k] = 1.0
        H[:, k] = vec(hvp_A(dA, A, B, Q, S, Us))
    end
    H
end

# complete-data ("frozen E-step") information for vec(A): Σ E[x_t x_t'] ⊗ Ω
function complete_info_A(Q, S::Smooth)
    T = length(S.Vd)
    Sxx = length(S.xs) * sum(S.Vd[t] for t in 1:T-1)
    for x in S.xs, t in 1:T-1
        Sxx += x[:, t] * x[:, t]'
    end
    kron(Sxx, inv(Symmetric(Q)))
end

# ------------------------------------------------ parameterisation helpers
function lchol(v, n)
    L = zeros(eltype(v), n, n); k = 0
    for j in 1:n, i in j:n
        k += 1; L[i, j] = i == j ? exp(v[k]) : v[k]
    end
    L * L'
end
function inv_lchol(Q)
    n = size(Q, 1); L = cholesky(Symmetric(Q)).L
    [i == j ? log(L[i, i]) : L[i, j] for j in 1:n for i in j:n]
end
ntri(n) = n * (n + 1) ÷ 2

# Newton with an eigen pseudo-inverse (the Hessian is singular along the gauge)
# and a backtracking line search.  Returns θ, the final gradient norm, iterations.
using ForwardDiff
function newton(f, θ0; iters=60, gtol=1e-8, verbose=false)
    θ = copy(θ0); fθ = f(θ); gn = Inf; it = 0
    for outer it in 1:iters
        g = ForwardDiff.gradient(f, θ)
        gn = norm(g)
        verbose && println("  it $it  f = $fθ  |g| = $gn")
        gn < gtol && break
        H = ForwardDiff.hessian(f, θ)
        ev = eigen(Symmetric(H))
        λmax = maximum(abs, ev.values)
        step = zeros(length(θ))
        for (λ, u) in zip(ev.values, eachcol(ev.vectors))
            abs(λ) > 1e-10 * λmax || continue
            step -= u * dot(u, g) / abs(λ)
        end
        α = 1.0
        while f(θ + α * step) > fθ + 1e-4 * α * dot(g, step) && α > 1e-10
            α /= 2
        end
        θ += α * step; fθ = f(θ)
    end
    θ, gn, it
end

# orthonormal basis of span{vec(W A - A W)} over a family of W
function commutator_basis(A, Ws)
    K = reduce(hcat, [vec(W * A - A * W) for W in Ws])
    F = svd(K; full=true)
    r = count(>(1e-10 * F.S[1]), F.S)
    F.U[:, 1:r], F.U[:, r+1:end]
end
unitmats(n) = [(E = zeros(n, n); E[i, j] = 1.0; E) for j in 1:n for i in 1:n]
skewmats(n) = [(W = zeros(n, n); W[i, j] = 1.0; W[j, i] = -1.0; W) for j in 1:n for i in 1:j-1]

function schur_onto(H, ia, ir; rtol=1e-9)
    Hrr = Symmetric(H[ir, ir])
    H[ia, ia] - H[ia, ir] * pinv(Matrix(Hrr); rtol=rtol) * H[ir, ia]
end

snr(C, Xs, R) = tr(C * cov(reduce(hcat, Xs); dims=2) * C') / tr(R)
cov(X; dims=2) = (Xc = X .- sum(X; dims=2) ./ size(X, 2); Xc * Xc' / (size(X, 2) - 1))

relerr(a, b) = norm(a - b) / norm(b)
