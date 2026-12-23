"""Floating-point and symbolic checks of Theorem 13 of the second version of the paper
(strategies with a spectral gap).
Not part of the proof.  The exact check of the algebra, with the standard library only,
is verify_gap_theorem.py.

Claim.  Let A1, A2, B1, B2 be projectors, Z_A = A1 + A2 - 1, Z_B = B1 + B2 - 1, and put
kappa = 3^(1/4)/2 = 0.6580...,  kappa0 = sqrt(sqrt(3)/2 - 1/4) = 0.7849...
  (a) If every eigenvalue of Z_A and of Z_B has absolute value at least kappa, then I3322 <= 1/4.
  (b) If every NONZERO eigenvalue of Z_A and of Z_B has absolute value at least kappa0, then
      I3322 <= 1/4.
  (c) If every eigenvalue of Z_B has absolute value at least kappa0, then I3322 <= 1/4 whatever
      A1, A2 are (and the same with the two parties exchanged).
All hold for every state, every A3, B3 and every finite dimension.

Proof idea: in Proposition 5 of the paper use, for the nonzero labels, the weights
    omega_A(u) = 5/8 - u^2/2 - u/2 + sgn(u) sqrt(3)/4,    omega_B(v) = omega_A(-v),
and the weight 1/2 for the label 0.  Then
    w(u, v) + omega_A(u) + omega_B(v) = 5/4 - (u - v)^2/2 + (sqrt(3)/4)(sgn u - sgn v),
    omega_A(a) omega_A(-a) - (1 - a^2)/4 = (a - sqrt(3)/2)^2 ((a + sqrt(3)/2)^2 - 1)/4,
    w(0, v) + 1/2 + omega_B(v) = 9/8 - v^2/2 - sgn(v) sqrt(3)/4,
    w(u, 0) + omega_A(u) + 1/2 = 9/8 - u^2/2 + sgn(u) sqrt(3)/4.

For (c) Alice's weights are bounded by
    alpha*(u) = min over |v| >= kappa0 of [5/4 - w(u, v) - omega_B(v)]
              = 5/8 - u/2 - u^2/2 + min over |v| >= kappa0 of [(v - u)^2/2 + sgn(v) sqrt(3)/4],
and the proof needs alpha*(0) >= 1/2 and alpha*(a) alpha*(-a) >= (1 - a^2)/4 for 0 < a < 1.

This script
  1. proves the identities symbolically (sympy, exact);
  2. evaluates the cells on a grid of labels (floating point);
  3. looks for counterexamples among explicit strategies with several Jordan angles
     (floating point: random labels above kappa, see-saw over A3, B3 and the state);
  4. for (c): proves the algebra (sympy), evaluates alpha* on a grid, and runs a see-saw in
     which only B1, B2 are fixed (random with |eigenvalues of Z_B| >= kappa0); as a control
     the same see-saw is run with B1, B2 taken from the known strategy of dimension 12
     (smallest |eigenvalue| of Z_B = 0.6335), where a value above 1/4 exists.

  5. (separate mode "chains") how far the constant kappa0 of (b) and (c) could be lowered:
     open chains of the family of Section 7.4 of the paper (m vertices, m even, c_0 = 1,
     c_m = 0; all indices of Bob are in pairs) whose labels of Bob's pairs are at least a
     given number.  For each m the largest such number with a value above 1/4 is found by
     bisection; the values are those of Eq. (1) for the explicit strategy.

Usage:  python gap_theorem_check.py [TRIALS=300] [SEED=1]
        python gap_theorem_check.py chains [M ...]        (default M = 12 20 30 60)
"""
import sys

import numpy as np

KAPPA = 3 ** 0.25 / 2


def symbolic():
    import sympy as sp
    u, v, a = sp.symbols('u v a', real=True)
    r3 = sp.sqrt(3)
    ok = True
    for su in (1, -1):
        for sv in (1, -1):
            oA = sp.Rational(5, 8) - u ** 2 / 2 - u / 2 + su * r3 / 4
            oB = sp.Rational(5, 8) - v ** 2 / 2 + v / 2 - sv * r3 / 4
            cell = u * v + (u - v) / 2 + oA + oB
            target = sp.Rational(5, 4) - (u - v) ** 2 / 2 + r3 / 4 * (su - sv)
            ok = ok and sp.simplify(cell - target) == 0
    P = sp.Rational(5, 8) - a ** 2 / 2 - a / 2 + r3 / 4          # omega_A(a), a > 0
    Q = sp.Rational(5, 8) - a ** 2 / 2 + a / 2 - r3 / 4          # omega_A(-a)
    diff = sp.expand(P * Q - (1 - a ** 2) / 4 - (a - r3 / 2) ** 2 * ((a + r3 / 2) ** 2 - 1) / 4)
    ok = ok and sp.simplify(diff) == 0
    for sg in (1, -1):                                             # cells with the label 0
        oB = sp.Rational(5, 8) - v ** 2 / 2 + v / 2 - sg * r3 / 4
        ok = ok and sp.simplify(-v / 2 + sp.Rational(1, 2) + oB - (sp.Rational(9, 8) - v ** 2 / 2 - sg * r3 / 4)) == 0
        oA = sp.Rational(5, 8) - u ** 2 / 2 - u / 2 + sg * r3 / 4
        ok = ok and sp.simplify(u / 2 + oA + sp.Rational(1, 2) - (sp.Rational(9, 8) - u ** 2 / 2 + sg * r3 / 4)) == 0
    k0sq = r3 / 2 - sp.Rational(1, 4)                              # kappa0^2: the two cells equal 5/4
    ok = ok and sp.simplify(sp.Rational(9, 8) - k0sq / 2 + r3 / 4 - sp.Rational(5, 4)) == 0
    # positivity of the weights on [0, 1]: P is decreasing with P(1) > 0, Q >= Q(0) = Q(1) > 0
    ok = ok and sp.simplify(P.subs(a, 1)) > 0 and sp.simplify(Q.subs(a, 0)) > 0 and sp.simplify(Q.subs(a, 1)) > 0
    return bool(ok)


def omega_A(u):
    return 5 / 8 - u * u / 2 - u / 2 + np.sign(u) * np.sqrt(3) / 4


def grid_cells(n=801):
    lab = np.concatenate([np.linspace(KAPPA, 1, n), -np.linspace(KAPPA, 1, n)])
    U, V = np.meshgrid(lab, lab, indexing='ij')
    cell = U * V + (U - V) / 2 + omega_A(U) + omega_A(-V)
    a = np.linspace(KAPPA, 1, n)
    prod = omega_A(a) * omega_A(-a) - (1 - a * a) / 4
    k0 = np.sqrt(np.sqrt(3) / 2 - 0.25)
    lab0 = np.concatenate([np.linspace(k0, 1, n), -np.linspace(k0, 1, n)])
    zero = max((-lab0 / 2 + 0.5 + omega_A(-lab0)).max(), (lab0 / 2 + omega_A(lab0) + 0.5).max(), 1.0)
    return cell.max() - 1.25, prod.min(), min(omega_A(a).min(), omega_A(-a).min()), zero - 1.25


def random_side(rng, pairs, ones, lo):
    """Z and X in a canonical basis: `pairs` pairs with parameters in [lo, 1], `ones` singletons +-1."""
    d = 2 * pairs + ones
    Z = np.zeros((d, d)); X = np.zeros((d, d))
    a = rng.uniform(lo, 1, pairs)
    if pairs and rng.random() < 0.5:
        a[0] = np.sqrt(3) / 2                       # make the optimal angle available
    for k in range(pairs):
        Z[2 * k, 2 * k] = a[k]; Z[2 * k + 1, 2 * k + 1] = -a[k]
        X[2 * k, 2 * k + 1] = X[2 * k + 1, 2 * k] = np.sqrt(1 - a[k] ** 2)
    for k in range(ones):
        Z[2 * pairs + k, 2 * pairs + k] = rng.choice([1.0, -1.0])
    U = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))[0]
    return U @ Z @ U.conj().T, U @ X @ U.conj().T, np.abs(np.linalg.eigvalsh(Z)).min()


def best_value(ZA, XA, ZB, XB, rng, restarts=6, iters=300):
    """Maximum over W_A, W_B and the state, for fixed Z and X: alternating optimisation."""
    dA, dB = len(ZA), len(ZB)
    H = np.kron(ZA, ZB) + np.kron(ZA, np.eye(dB)) / 2 - np.kron(np.eye(dA), ZB) / 2
    best = -np.inf
    for _ in range(restarts):
        Psi = rng.normal(size=(dA, dB)) + 1j * rng.normal(size=(dA, dB))
        Psi /= np.linalg.norm(Psi)
        val = -np.inf
        for it in range(iters):
            NB = (Psi.conj().T @ XA @ Psi).T                    # tr_A[(X_A x 1) psi psi^dag]
            NA = Psi @ XB.T @ Psi.conj().T
            w, V = np.linalg.eigh(NB); WB = (V * np.sign(w)) @ V.conj().T
            w, V = np.linalg.eigh(NA); WA = (V * np.sign(w)) @ V.conj().T
            w, V = np.linalg.eigh(H + np.kron(XA, WB) / 2 + np.kron(WA, XB) / 2)
            Psi = V[:, -1].reshape(dA, dB)
            if w[-1] - val < 1e-14 and it > 10:
                break
            val = w[-1]
        best = max(best, w[-1])
    return best - 1


def trace_norm_formula(rng, trials=200):
    """1 + I maximised over A3, B3 equals <H> + ||Psi^dag X_A Psi||_1/2 + ||Psi X_B^T Psi^dag||_1/2."""
    worst = 0.0
    for _ in range(trials):
        dA, dB = rng.integers(2, 6), rng.integers(2, 6)
        ZA, XA, _ = random_side(rng, dA // 2, dA % 2, 0.0)
        ZB, XB, _ = random_side(rng, dB // 2, dB % 2, 0.0)
        Psi = rng.normal(size=(dA, dB)) + 1j * rng.normal(size=(dA, dB)); Psi /= np.linalg.norm(Psi)
        psi = Psi.reshape(-1)
        H = np.kron(ZA, ZB) + np.kron(ZA, np.eye(dB)) / 2 - np.kron(np.eye(dA), ZB) / 2
        formula = (psi.conj() @ H @ psi).real + np.abs(np.linalg.eigvalsh(Psi.conj().T @ XA @ Psi)).sum() / 2 \
            + np.abs(np.linalg.eigvalsh(Psi @ XB.T @ Psi.conj().T)).sum() / 2
        w, V = np.linalg.eigh((Psi.conj().T @ XA @ Psi).T); WB = (V * np.sign(w)) @ V.conj().T
        w, V = np.linalg.eigh(Psi @ XB.T @ Psi.conj().T); WA = (V * np.sign(w)) @ V.conj().T
        direct = (psi.conj() @ (H + np.kron(XA, WB) / 2 + np.kron(WA, XB) / 2) @ psi).real
        worst = max(worst, abs(formula - direct))
    return worst


def symbolic_onesided():
    import sympy as sp
    u, v, a, nu = sp.symbols('u v a nu', real=True)
    r3 = sp.sqrt(3)
    ok = True
    for sg in (1, -1):                       # 5/4 - w(u, v) - omega_B(v) as a function of v
        oB = sp.Rational(5, 8) - v ** 2 / 2 + v / 2 - sg * r3 / 4
        lhs = sp.Rational(5, 4) - (u * v + (u - v) / 2) - oB
        ok = ok and sp.simplify(lhs - (sp.Rational(5, 8) - u / 2 - u ** 2 / 2 + (v - u) ** 2 / 2 + sg * r3 / 4)) == 0
    nu2 = r3 / 2 - sp.Rational(1, 4)         # kappa0^2
    half = sp.Rational(1, 2)
    # for 0 <= a < kappa0, with nu = kappa0 (so that 5/8 - sqrt(3)/4 + nu^2/2 = 1/2):
    minus = half - a * (nu - half)                       # alpha*(-a)
    plus1 = half + a * (nu - half)                       # alpha*(a), nearest label is -nu
    plus2 = half + r3 / 2 - a * (nu + half)              # alpha*(a), nearest label is +nu
    ok = ok and sp.simplify(sp.Rational(5, 8) - r3 / 4 + nu2 / 2 - half) == 0          # alpha*(0) = 1/2
    ok = ok and sp.expand(plus1 * minus - (1 - a ** 2) / 4 - a ** 2 * (sp.Rational(1, 4) - (nu - half) ** 2)) == 0
    quad = nu ** 2 * a ** 2 - (nu * (1 + r3 / 2) - r3 / 4) * a + r3 / 4
    ok = ok and sp.expand(plus2 * minus - (1 - a ** 2) / 4 - quad) == 0
    # discriminant of quad, with nu^2 = kappa0^2:  D = 7 sqrt(3)/8 - 1/4 - (sqrt(3)/2 + 3/4) nu
    disc = sp.expand((nu * (1 + r3 / 2) - r3 / 4) ** 2 - r3 * nu ** 2)
    ok = ok and sp.simplify(disc.subs(nu ** 2, nu2) - (7 * r3 / 8 - sp.Rational(1, 4) - (r3 / 2 + sp.Rational(3, 4)) * nu)) == 0
    # D < 0  iff  (sqrt(3)/2 + 3/4)^2 kappa0^2 > (7 sqrt(3)/8 - 1/4)^2  iff  29 sqrt(3) > 50  iff  29^2 * 3 > 50^2
    gap = sp.expand((r3 / 2 + sp.Rational(3, 4)) ** 2 * nu2 - (7 * r3 / 8 - sp.Rational(1, 4)) ** 2)
    ok = ok and sp.simplify(gap - (29 * r3 - 50) / 32) == 0 and 29 ** 2 * 3 > 50 ** 2 and 7 ** 2 * 3 * 4 > 8 ** 2
    return bool(ok)


def alpha_star(u, nu):
    dp = np.clip(nu - u, 0, None)                      # distance from u to [nu, 1]   (u <= 1)
    dm = np.clip(u + nu, 0, None)                      # distance from u to [-1, -nu] (u >= -1)
    return 5 / 8 - u / 2 - u * u / 2 + np.minimum(np.sqrt(3) / 4 + dp ** 2 / 2, -np.sqrt(3) / 4 + dm ** 2 / 2)


def onesided_grid(n=2001):
    nu = np.sqrt(np.sqrt(3) / 2 - 0.25)
    a = np.linspace(0, 1, n)
    prod = alpha_star(a, nu) * alpha_star(-a, nu) - (1 - a * a) / 4
    u = np.linspace(-1, 1, 801)
    v = np.concatenate([np.linspace(nu, 1, 401), -np.linspace(nu, 1, 401)])
    U, V = np.meshgrid(u, v, indexing='ij')
    cell = U * V + (U - V) / 2 + alpha_star(U, nu) + omega_A(-V)
    return prod.min(), min(alpha_star(a, nu).min(), alpha_star(-a, nu).min()), alpha_star(0.0, nu) - 0.5, cell.max() - 1.25


def pos_proj(K):
    w, V = np.linalg.eigh((K + K.conj().T) / 2)
    V = V[:, w > 0]
    return V @ V.conj().T


def onesided_seesaw(B1, B2, rng, dA, restarts=20, iters=600, start=None):
    """Maximum over A1, A2, A3, B3 and the state, for fixed projectors B1, B2 (alternating optimisation)."""
    d = len(B1); one = np.eye(d); best = -np.inf
    for _ in range(restarts):
        if start is None:
            Psi = rng.normal(size=(dA, d)) + 1j * rng.normal(size=(dA, d))
            B3 = pos_proj(rng.normal(size=(d, d)) + rng.normal(size=(d, d)).T)
        else:
            Psi = start[0] + 0.02 * (rng.normal(size=start[0].shape) + 1j * rng.normal(size=start[0].shape))
            B3 = start[1]
        Psi = Psi / np.linalg.norm(Psi); val = -np.inf
        for it in range(iters):
            F = [B1 + B2 - B3, B1 + B2 + B3 - one, B2 - B1]
            A = [pos_proj(Psi @ Fx.T @ Psi.conj().T) for Fx in F]
            B3 = pos_proj((Psi.conj().T @ (A[1] - A[0]) @ Psi).T)
            F = [B1 + B2 - B3, B1 + B2 + B3 - one, B2 - B1]
            op = sum(np.kron(A[x], F[x]) for x in range(3)) + np.kron(np.eye(dA), -B1 - 2 * B2)
            w, V = np.linalg.eigh(op)
            Psi = V[:, -1].reshape(dA, d)
            if w[-1] - val < 1e-15 and it > 20:
                break
            val = w[-1]
        best = max(best, w[-1])
    return best


def random_bob(rng, pairs, ones, lo):
    Z, X, _ = random_side(rng, pairs, ones, lo)
    one = np.eye(len(Z))
    return (one + Z - X) / 2, (one + Z + X) / 2


def d12_bob():
    import json
    import os
    from fractions import Fraction
    here = os.path.dirname(os.path.abspath(__file__))
    name = 'lower_bound_strategy_d12.json'
    # the certificate is in ../certs, or in the same folder as this file (arXiv ancillary files)
    path = next(q for q in (os.path.join(here, '..', 'certs', name), os.path.join(here, name)) if os.path.exists(q))
    data = json.load(open(path))

    def num(x):
        if isinstance(x, list):
            return float(Fraction(str(x[0]))) + float(Fraction(str(x[1]))) * np.sqrt(3)
        return float(Fraction(str(x)))

    def mat(M):
        return np.array([[num(e) for e in row] for row in M])
    return [mat(M) for M in data['B']], mat(data['psi'])


def gapped_chain(m, lo, rng, tries=4):
    """Best chain found with m vertices (m even), c_0 = 1, c_m = 0, labels of Bob's pairs in (lo, 1).

    Returns the value of Eq. (1) for the explicit strategy, the smallest |eigenvalue| of Z_B,
    the smallest nonzero |eigenvalue| of Z_A, and the labels."""
    from scipy.optimize import minimize
    from seesaw_dim import chain_T, chain_strategy, value
    bob = np.arange(1, m) % 2 == 1                 # the edges r = 1, 3, ... are pairs of Bob

    def labels(x):
        c = np.tanh(x)
        c[bob] = lo + (1 - lo) / (1 + np.exp(-x[bob]))
        return np.concatenate([[1.0], c, [0.0]])

    def f(x):
        return -np.linalg.eigvalsh(chain_T(labels(x)))[-1]

    best = None
    for _ in range(tries):
        x0 = 1.3 + 0.3 * rng.normal(size=m - 1)
        res = minimize(f, x0, method='BFGS', options={'gtol': 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    c = labels(best.x)
    w, V = np.linalg.eigh(chain_T(c))
    A, B, Psi = chain_strategy(c, np.abs(V[:, -1]))
    val = value(A[None], B[None], Psi[None])[0]
    zb = np.abs(np.linalg.eigvalsh((B[0] + B[1]).real - np.eye(m)))
    za = np.abs(np.linalg.eigvalsh((A[0] + A[1]).real - np.eye(m)))
    return val, zb.min(), za[za > 1e-9].min(), c


def chains_mode(ms):
    rng = np.random.default_rng(1)
    k0 = np.sqrt(np.sqrt(3) / 2 - 0.25)
    print("open chains with c_0 = 1, c_m = 0 and all labels of Bob's pairs >= lo (floating point)")
    print("   m   largest lo with I > 1/4   I - 1/4 at lo = 0.72   I - 1/4 at lo = kappa0   (gap of Z_B, smallest nonzero |eigenvalue| of Z_A at 0.72)")
    for m in ms:
        a, b = 0.55, k0                              # value above 1/4 at a (if at all), below at b
        if gapped_chain(m, a, rng)[0] <= 0.25:
            print(f"{m:4d}   no value above 1/4 with lo = {a}")
            continue
        for _ in range(11):
            mid = (a + b) / 2
            if gapped_chain(m, mid, rng)[0] > 0.25 + 1e-9:
                a = mid
            else:
                b = mid
        v72, gb, ga, _ = gapped_chain(m, 0.72, rng)
        vk0 = gapped_chain(m, k0, rng)[0]
        print(f"{m:4d}   {a:.4f}                    {v72 - 0.25:+.3e}              {vk0 - 0.25:+.3e}"
              f"                ({gb:.4f}, {ga:.4f})", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'chains':
        chains_mode([int(t) for t in sys.argv[2:]] or [12, 20, 30, 60])
        return
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    print("1. identities (sympy, exact):", "PROVED" if symbolic() else "FAILED")
    mx, pr, pos, zero = grid_cells()
    print(f"2. grid: max cell - 5/4 = {mx:+.2e}; min of omega(a) omega(-a) - (1-a^2)/4 = {pr:+.2e}; min weight = {pos:.4f};"
          f" cells with the label 0 and labels >= kappa0: max - 5/4 = {zero:+.2e}")
    print(f"   trace-norm formula (transposes): max deviation {trace_norm_formula(rng):.1e}")
    for lo, name in ((KAPPA, 'labels >= kappa (hypothesis of the claim)'), (0.0, 'labels in [0, 1] (control: the claim does not apply)')):
        best, count = -np.inf, 0
        for _ in range(trials):
            pA, pB = rng.integers(1, 4), rng.integers(1, 4)
            oA, oB = rng.integers(0, 2), rng.integers(0, 2)
            ZA, XA, gA = random_side(rng, pA, oA, lo)
            ZB, XB, gB = random_side(rng, pB, oB, lo)
            val = best_value(ZA, XA, ZB, XB, rng)
            best = max(best, val); count += val > 0.25 + 1e-9
        print(f"3. {name}: {trials} strategies with 1-3 pairs per party, best I - 1/4 = {best - 0.25:+.2e}, above 1/4: {count}")
    print("4. one-sided form (c): algebra (sympy, exact):", "PROVED" if symbolic_onesided() else "FAILED")
    pr, pos, zero, cell = onesided_grid()
    print(f"   grid: min of alpha*(a) alpha*(-a) - (1-a^2)/4 = {pr:+.2e}; min weight = {pos:.4f};"
          f" alpha*(0) - 1/2 = {zero:+.1e}; max cell - 5/4 = {cell:+.2e}")
    k0 = np.sqrt(np.sqrt(3) / 2 - 0.25)
    best, count, n4 = -np.inf, 0, max(1, trials // 5)
    for _ in range(n4):
        pairs = rng.integers(1, 4)
        B1, B2 = random_bob(rng, pairs, rng.integers(0, 2), k0)
        val = onesided_seesaw(B1, B2, rng, len(B1), restarts=8, iters=300)
        best = max(best, val); count += val > 0.25 + 1e-9
    print(f"   see-saw with only B1, B2 fixed, |eigenvalues of Z_B| >= kappa0: {n4} random choices of (B1, B2),"
          f" best I - 1/4 = {best - 0.25:+.2e}, above 1/4: {count}")
    (B1, B2, B3), Psi = d12_bob()
    val = onesided_seesaw(B1, B2, rng, 12, restarts=3, iters=4000, start=(Psi, B3))
    print(f"   control, B1 and B2 of the dimension-12 strategy (smallest |eigenvalue| of Z_B = 0.6335),"
          f" started near that strategy: best I - 1/4 = {val - 0.25:+.3e}")


if __name__ == '__main__':
    main()
