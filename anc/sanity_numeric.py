"""Floating-point sanity checks (NOT part of the proof).

 1. The operator identity  I3322 = Z_A Z_B + Z_A/2 - Z_B/2 + X_A W_B/2 + W_A X_B/2 - 1.
 2. "Bridge" test of the reduction used in the proof: for random qutrit strategies
    (random projector ranks, optimal third measurements) and the multipliers (t, r)
    read from the certificate,
        1 + I3322  <=  sum_ij p_ij ( w(u_i,v_j) + alpha_i + gamma_j )  <=  5/4 .
 3. See-saw optimisation (Pal-Vertesi style) in local dimension d = 2, 3, 4:
    the best value found must not exceed 1/4 (reproduces the control beta_2 = 1/4
    and the numerically known value 0.25 for qutrits).

 4. Lemma 6 of the paper: the identity
        ab + sqrt((s_a+s_b)^2 + (a-b)^2)/2 = 5/4 - (sin((A+B)/2) - 1/2)^2 - sin^2((A-B)/2)
    and the fact that the symmetric multiplier makes the cells (a,b), (-a,-b) equal to it.
 5. Open chains (Section 7 of the paper): the best values found by a local optimisation of
    the labels for 11 and 12 vertices with the ends (c_0, c_m) = (1, 0).
 6. Closed chains with 2 to 10 vertices: local optimisation from random starts; the best
    value found must not exceed 1/4.

Usage: python sanity_numeric.py upper_bound_d3.json
"""
import json, sys
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(2026)
CA = np.array([0.0, -1.0, 0.0]); CB = np.array([-1.0, -2.0, 0.0])
CJ = np.array([[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 0.0]])


def rand_proj(d, rank):
    q, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    v = q[:, :rank]
    return v @ v.conj().T


def pos_proj(H):
    """projector onto the positive part of the Hermitian part of H"""
    ev, U = np.linalg.eigh((H + H.conj().T) / 2)
    return U[:, ev > 0] @ U[:, ev > 0].conj().T


def bell_op(A, B):
    d = A[0].shape[0]
    I = np.eye(d)
    op = sum(CA[x] * np.kron(A[x], I) for x in range(3)) + sum(CB[y] * np.kron(I, B[y]) for y in range(3))
    return op + sum(CJ[x, y] * np.kron(A[x], B[y]) for x in range(3) for y in range(3))


def value(psi, A, B):
    return float(np.real(psi.conj() @ bell_op(A, B) @ psi))


def test_identity(n=200):
    worst, d = 0.0, 3
    for _ in range(n):
        A = [rand_proj(d, rng.integers(0, d + 1)) for _ in range(3)]
        B = [rand_proj(d, rng.integers(0, d + 1)) for _ in range(3)]
        I = np.eye(d)
        ZA, XA, WA = A[0] + A[1] - I, A[1] - A[0], 2 * A[2] - I
        ZB, XB, WB = B[0] + B[1] - I, B[1] - B[0], 2 * B[2] - I
        op2 = np.kron(ZA, ZB) + np.kron(ZA, I) / 2 - np.kron(I, ZB) / 2 + np.kron(XA, WB) / 2 + np.kron(WA, XB) / 2 - np.eye(d * d)
        rng.normal(size=d * d); rng.normal(size=d * d)     # unused draws: they keep the random stream of the documented run
        worst = max(worst, np.abs(bell_op(A, B) - op2).max())
    print(f"1. operator identity: max deviation {worst:.2e}")
    assert worst < 1e-12


def load_cert(path):
    with open(path) as f:
        c = json.load(f)
    return {(b[0], b[1], b[2]): b for b in c['boxes']}, c['t_denominator']


def multipliers(cert, tden, a, b):
    for lev in range(20):
        key = (lev, min(int(a * 2 ** lev), 2 ** lev - 1), min(int(b * 2 ** lev), 2 ** lev - 1))
        if key in cert:
            bx = cert[key]
            if bx[3] == 'C':
                return bx[4] / tden, bx[5] / tden
            z = (a - b) / (np.sqrt(1 - a * a) + np.sqrt(1 - b * b))
            t = np.sqrt(1 + z * z) - z
            return t, t
    raise RuntimeError("point not covered")


def jordan_basis(Z, X):
    """labels u_i (eigenvalues of Z), eigenvectors, and the pair (hi, lo, a) with
    u_hi = a = -u_lo in (0,1); a qutrit has at most one pair, (None, None, 0.0) if none."""
    u, V = np.linalg.eigh(Z)
    pair = (None, None, 0.0)
    for i, k in ((0, 1), (0, 2), (1, 2)):
        if pair[0] is None and abs(u[i] + u[k]) < 1e-9 and 1e-9 < abs(u[i]) < 1 - 1e-9:
            hi, lo = (i, k) if u[i] > 0 else (k, i)
            a = abs(u[i])
            assert abs(abs(V[:, hi].conj() @ X @ V[:, lo]) - np.sqrt(1 - a * a)) < 1e-8
            pair = (hi, lo, a)
    for i in range(3):
        if i not in pair[:2]:
            assert min(abs(u[i] - 1), abs(u[i] + 1), abs(u[i])) < 1e-9, u
    return u, V, pair


def weights(u, pair, mult):
    """the weights alpha_i of the proof for the multiplier mult"""
    hi, lo, a = pair
    alpha = np.array([(1 - abs(round(x))) / 2 for x in u])
    if hi is not None:
        s = np.sqrt(1 - a * a)
        alpha[hi], alpha[lo] = s * mult / 2, s / (2 * mult)
    return alpha


def test_bridge(cert, tden, n=3000):
    worst_gap, worst_top, best_I = np.inf, -np.inf, -np.inf
    for _ in range(n):
        A = [rand_proj(3, rng.integers(1, 3)) for _ in range(2)]
        B = [rand_proj(3, rng.integers(1, 3)) for _ in range(2)]
        I3 = np.eye(3)
        ZA, XA, ZB, XB = A[0] + A[1] - I3, A[1] - A[0], B[0] + B[1] - I3, B[1] - B[0]
        psi = rng.normal(size=9) + 1j * rng.normal(size=9); psi /= np.linalg.norm(psi)
        M = psi.reshape(3, 3)                                  # psi = sum M_ij |i>|j>
        # optimal third measurements: W_B = sign of Tr_A[(X_A x 1)|psi><psi|], etc.
        HB = M.T @ XA.T @ M.conj()                              # <psi| X_A x W |psi> = Tr(W HB)
        HA = M @ XB.T @ M.conj().T
        B3 = pos_proj(HB); A3 = pos_proj(HA)                    # <X_A x W> = Tr(W HB), <W x X_B> = Tr(W HA)
        val = value(psi, A + [A3], B + [B3])
        # compare with brute force over a few random third measurements
        for _ in range(3):
            v2 = value(psi, A + [rand_proj(3, rng.integers(0, 4))], B + [rand_proj(3, rng.integers(0, 4))])
            assert v2 <= val + 1e-10
        uA, VA, pairA = jordan_basis(ZA, XA)
        uB, VB, pairB = jordan_basis(ZB, XB)
        t, r = multipliers(cert, tden, pairA[2], pairB[2])
        alA, beB = weights(uA, pairA, t), weights(uB, pairB, r)
        p = np.abs(np.einsum('ia,jb,ij->ab', VA.conj(), VB.conj(), M)) ** 2
        cells = np.outer(uA, uB) + (uA[:, None] - uB[None, :]) / 2 + alA[:, None] + beB[None, :]
        mid = float((p * cells).sum())
        worst_gap = min(worst_gap, mid - (1 + val))
        worst_top = max(worst_top, cells.max())
        best_I = max(best_I, val)
    print(f"2. bridge test on {n} random qutrit strategies: min[(relaxed bound) - (1+I)] = {worst_gap:.3e} (>= 0), "
          f"max cell = {worst_top:.6f} (<= 1.25), best random I = {best_I:.4f}")
    assert worst_gap > -1e-9 and worst_top <= 1.25 + 1e-12


def seesaw(d, restarts, iters=400):
    best = -np.inf
    I = np.eye(d)
    for _ in range(restarts):
        A = [rand_proj(d, rng.integers(1, d)) for _ in range(3)]
        B = [rand_proj(d, rng.integers(1, d)) for _ in range(3)]
        psi = rng.normal(size=d * d) + 1j * rng.normal(size=d * d); psi /= np.linalg.norm(psi)
        val = -np.inf
        for it in range(iters):
            M = psi.reshape(d, d)
            for x in range(3):          # best projector A_x: positive part of Tr_B[(1 x (c + sum_y C_xy B_y)) psi]
                KB = CA[x] * I + sum(CJ[x, y] * B[y] for y in range(3))
                A[x] = pos_proj(M @ KB.T @ M.conj().T)
            for y in range(3):
                KA = CB[y] * I + sum(CJ[x, y] * A[x] for x in range(3))
                B[y] = pos_proj(M.T @ KA.T @ M.conj())
            ev, U = np.linalg.eigh(bell_op(A, B))
            psi = U[:, -1]
            old, val = val, ev[-1]
            if val - old < 1e-13 and it > 20:
                break
        best = max(best, val)
    return best


def test_lemma_v(n=200000):
    A = rng.uniform(0, np.pi / 2, n); B = rng.uniform(0, np.pi / 2, n)
    a, b, sa, sb = np.cos(A), np.cos(B), np.sin(A), np.sin(B)
    V = a * b + 0.5 * np.sqrt((sa + sb) ** 2 + (a - b) ** 2)
    rhs = 1.25 - (np.sin((A + B) / 2) - 0.5) ** 2 - np.sin((A - B) / 2) ** 2
    ok = sa + sb > 1e-3
    z = (a - b)[ok] / (sa + sb)[ok]
    t = np.sqrt(1 + z * z) - z
    c1 = (a * b + (a - b) / 2)[ok] + (sa + sb)[ok] * t / 2
    c2 = (a * b - (a - b) / 2)[ok] + (sa + sb)[ok] / (2 * t)
    dev = max(np.abs(V - rhs).max(), np.abs(c1 - V[ok]).max(), np.abs(c2 - V[ok]).max())
    print(f"4. Lemma 6 on {n} random points: max deviation of the identities = {dev:.2e}; max V = {V.max():.9f} <= 1.25")
    assert dev < 1e-12 and V.max() <= 1.25 + 1e-15


def chain_matrix(c):
    """open chain with the labels c = (c_0, ..., c_m): the tridiagonal matrix T of Section 7"""
    c = np.asarray(c, float)
    T = np.diag(c[:-1] * c[1:] + (c[:-1] - c[1:]) / 2 - 1)
    T[0, 0] += 0.5 * (c[0] == 0); T[-1, -1] += 0.5 * (c[-1] == 0)
    off = np.sqrt(1 - c[1:-1] ** 2) / 2
    return T + np.diag(off, 1) + np.diag(off, -1)


def ring_matrix(a, b):
    """closed chain: pairs of Alice on the vertices (2k, 2k+1), pairs of Bob on (2k+1, 2k+2 mod n)"""
    n = 2 * len(a); u = np.empty(n); v = np.empty(n)
    u[0::2], u[1::2] = a, -a
    v[1::2], v[(2 * np.arange(len(b)) + 2) % n] = b, -b
    T = np.diag(u * v + (u - v) / 2 - 1)
    for k in range(len(a)):
        for i, j, s in ((2 * k, 2 * k + 1, np.sqrt(1 - a[k] ** 2)), (2 * k + 1, (2 * k + 2) % n, np.sqrt(1 - b[k] ** 2))):
            T[i, j] += s / 2; T[j, i] += s / 2
    return T


def best_label_search(matrix, start):
    """local maximisation of the largest eigenvalue of matrix(labels) over labels in [-1, 1]"""
    res = minimize(lambda x: -np.linalg.eigvalsh(matrix(x))[-1], start, method='L-BFGS-B',
                   bounds=[(-1, 1)] * len(start), options=dict(ftol=1e-15, gtol=1e-10, maxiter=5000))
    return -res.fun


def test_chains(starts=60):
    for m in (11, 12):
        start = np.r_[np.full(m - 2, 0.89), 0.63]
        best = best_label_search(lambda x: chain_matrix(np.r_[1.0, x, 0.0]), start)
        print(f"5. open chain with {m} vertices, ends (1, 0): best value found - 1/4 = {best - 0.25:+.3e}")
        assert best < 0.25 - 1e-4 if m == 11 else best > 0.25 + 6e-5     # Theorem 10 (a) and (b)
    for half in range(1, 6):
        best = max(best_label_search(lambda x: ring_matrix(x[:half], x[half:]), rng.uniform(-1, 1, 2 * half))
                   for _ in range(starts))
        print(f"6. closed chain with {2 * half:2d} vertices: best of {starts} starts - 1/4 = {best - 0.25:+.2e}")
        assert best <= 0.25 + 1e-9


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit("usage: python sanity_numeric.py upper_bound_d3.json")
    test_lemma_v()
    test_identity()
    cert, tden = load_cert(sys.argv[1])
    test_bridge(cert, tden)
    for d, n in ((2, 300), (3, 600), (4, 300)):
        b = seesaw(d, n)
        print(f"3. see-saw, local dimension {d}: best of {n} restarts = {b:.12f}  (best - 1/4 = {b - 0.25:+.2e})")
        assert b <= 0.25 + 1e-9
    test_chains()
    print("all sanity checks passed")
