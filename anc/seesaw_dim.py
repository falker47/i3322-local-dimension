"""See-saw search for I3322 > 1/4 in C^d x C^d; the paper quotes runs with d = 4..13.

Floating point, not part of any proof.  Complex states and projectors.  One see-saw
round is: best projectors of Alice for the current state and Bob, best projectors of
Bob, then the top eigenvector of the Bell operator.  No step decreases the value.

Starts:
  random   random projectors of Bob and a random state;
  chain    an open chain with d vertices near its optimum (Section 7 of the paper), perturbed;
  qubits   direct sum of optimal two-qubit strategies with different angles, perturbed;
  cycle    the cycle strategies with value 1/4 (closed chains, Section 7), perturbed.

Usage:  python seesaw_dim.py D RESTARTS [--mode random] [--iters 400] [--polish 4000]
                             [--workers 8] [--seed 1] [--out file.jsonl] [--save best.npz] [--vals values.npy]
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np


def dag(M):
    return M.conj().swapaxes(-1, -2)


def proj_pos(K):
    """Projector onto the positive eigenspace of the Hermitian matrices K (stack)."""
    w, V = np.linalg.eigh((K + dag(K)) / 2)
    return (V * (w > 0)[..., None, :]) @ dag(V)


def bob_F(B, one):
    return np.stack([B[:, 0] + B[:, 1] - B[:, 2], B[:, 0] + B[:, 1] + B[:, 2] - one, B[:, 1] - B[:, 0]], axis=1)


def alice_E(A, one):
    return np.stack([A[:, 0] + A[:, 1] - A[:, 2] - one, A[:, 0] + A[:, 1] + A[:, 2] - 2 * one, A[:, 1] - A[:, 0]], axis=1)


def bell_operator(A, B):
    """I3322 of Eq. (1) of the paper as an operator on C^d x C^d (stack)."""
    n, _, d, _ = A.shape
    one = np.eye(d)
    F = bob_F(B, one)
    op = np.einsum('nxij,nxkl->nikjl', A, F).reshape(n, d * d, d * d)
    G = -B[:, 0] - 2 * B[:, 1]
    op += np.einsum('ij,nkl->nikjl', one, G).reshape(n, d * d, d * d)
    return op


def value(A, B, Psi):
    n, d, _ = Psi.shape
    psi = Psi.reshape(n, d * d)
    return np.einsum('ni,nij,nj->n', psi.conj(), bell_operator(A, B), psi).real


def seesaw(B, Psi, iters, tol=1e-14):
    """Runs the see-saw on a stack.  Returns A, B, Psi and the values."""
    n, d, _ = Psi.shape
    one = np.eye(d)
    val = np.full(n, -np.inf)
    A = None
    for it in range(iters):
        F = bob_F(B, one)
        K = np.einsum('nij,nxlj,nkl->nxik', Psi, F, Psi.conj())          # Psi F^T Psi^dag
        A = proj_pos(K)
        E = alice_E(A, one)
        L = np.einsum('nij,nxik,nkl->nxlj', Psi.conj(), E, Psi)          # (Psi^dag E Psi)^T
        B = proj_pos(L)
        w, V = np.linalg.eigh(bell_operator(A, B))
        new = w[:, -1]
        Psi = V[:, :, -1].reshape(n, d, d)
        if it > 20 and np.max(new - val) < tol:
            val = new
            break
        val = new
    return A, B, Psi, val


def random_unitary(rng, n, d):
    Z = rng.normal(size=(n, d, d)) + 1j * rng.normal(size=(n, d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.einsum('nii->ni', R)
    return Q * (ph / np.abs(ph))[:, None, :]


def start_random(rng, n, d):
    U = random_unitary(rng, n * 3, d).reshape(n, 3, d, d)
    ranks = rng.integers(1, d, size=(n, 3))
    mask = (np.arange(d)[None, None, :] < ranks[:, :, None]).astype(float)
    B = (U * mask[:, :, None, :]) @ dag(U)
    Psi = rng.normal(size=(n, d, d)) + 1j * rng.normal(size=(n, d, d))
    Psi /= np.linalg.norm(Psi, axis=(1, 2), keepdims=True)
    return B, Psi


# ---------------------------------------------------------------- structured starts

def chain_T(c):
    """The matrix T of Eq. (19) of the paper for the labels c_0, ..., c_m."""
    m = len(c) - 1
    T = np.zeros((m, m))
    for r in range(1, m + 1):
        T[r - 1, r - 1] = c[r - 1] * c[r] + (c[r - 1] - c[r]) / 2 - 1
        if r == 1 and c[0] == 0:
            T[0, 0] += 0.5
        if r == m and c[m] == 0:
            T[m - 1, m - 1] += 0.5
        if r < m:
            T[r - 1, r] = T[r, r - 1] = np.sqrt(max(0.0, 1 - c[r] ** 2)) / 2
    return T


def best_chain(m, c0, cm, rng, tries=20):
    from scipy.optimize import minimize

    def f(x):
        c = np.concatenate([[c0], np.tanh(x), [cm]])
        return -np.linalg.eigvalsh(chain_T(c))[-1]

    best = None
    for _ in range(tries):
        res = minimize(f, rng.normal(size=m - 1), method='BFGS', options={'gtol': 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    c = np.concatenate([[c0], np.tanh(best.x), [cm]])
    w, V = np.linalg.eigh(chain_T(c))
    y = np.abs(V[:, -1])
    return c, y, w[-1]


def chain_strategy(c, y):
    """Operators and state of the open chain with labels c and coefficients y (Section 7.4)."""
    m = len(y)
    ZA = np.zeros((m, m)); XA = np.zeros((m, m)); WA = np.eye(m)
    ZB = np.zeros((m, m)); XB = np.zeros((m, m)); WB = np.eye(m)
    ZA[0, 0] = c[0]; XA[0, 0] = 1 - abs(c[0])
    for r in range(1, m):                       # edge between the vertices r and r+1 (1-based)
        i, j = r - 1, r
        s = np.sqrt(max(0.0, 1 - c[r] ** 2))
        if r % 2 == 1:                          # pair of Bob
            ZB[i, i] = c[r]; ZB[j, j] = -c[r]; XB[i, j] = XB[j, i] = s
            WA[i, i] = WA[j, j] = 0; WA[i, j] = WA[j, i] = 1
        else:                                   # pair of Alice
            ZA[i, i] = -c[r]; ZA[j, j] = c[r]; XA[i, j] = XA[j, i] = s
            WB[i, i] = WB[j, j] = 0; WB[i, j] = WB[j, i] = 1
    if m % 2 == 0:                              # last edge of Bob: the last vertex is a singleton of Alice
        ZA[m - 1, m - 1] = -c[m]; XA[m - 1, m - 1] = 1 - abs(c[m])
    else:                                       # last edge of Alice (or m = 1): singleton of Bob
        ZB[m - 1, m - 1] = c[m]; XB[m - 1, m - 1] = 1 - abs(c[m])
    one = np.eye(m)
    A = np.stack([(one + ZA - XA) / 2, (one + ZA + XA) / 2, (one + WA) / 2])
    B = np.stack([(one + ZB - XB) / 2, (one + ZB + XB) / 2, (one + WB) / 2])
    return A.astype(complex), B.astype(complex), np.diag(y / np.linalg.norm(y)).astype(complex)


def qubit_strategy(theta):
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0 + 0j, -1])
    one = np.eye(2)
    a = np.sqrt(3) / 2
    P1 = (one + a * sz - sx / 2) / 2
    P2 = (one + a * sz + sx / 2) / 2
    P3 = (one + np.cos(theta) * sx + np.sin(theta) * sy) / 2
    Psi = np.diag([1, np.exp(1j * theta)]) / np.sqrt(2)
    return np.stack([P1, P2, P3]), Psi


def cycle_strategy(n):
    """The cycle strategy with value 1/4 on C^n x C^n, n even (closed chains, Section 7)."""
    a = np.sqrt(3) / 2
    ZA = np.zeros((n, n)); XA = np.zeros((n, n)); WA = np.zeros((n, n))
    ZB = np.zeros((n, n)); XB = np.zeros((n, n)); WB = np.zeros((n, n))
    for k in range(n):
        sgn = 1 if k % 2 == 0 else -1
        ZA[k, k] = sgn * a; ZB[k, k] = sgn * a
        l = (k + 1) % n
        if k % 2 == 0:                          # edge of Alice between k and k+1
            XA[k, l] = XA[l, k] = 0.5; WB[k, l] = WB[l, k] = 1
        else:                                   # edge of Bob
            XB[k, l] = XB[l, k] = 0.5; WA[k, l] = WA[l, k] = 1
    if n == 2:                                  # two vertices joined by two edges
        XB[0, 1] = XB[1, 0] = 0.5; WA[0, 1] = WA[1, 0] = 1
    one = np.eye(n)
    A = np.stack([(one + ZA - XA) / 2, (one + ZA + XA) / 2, (one + WA) / 2])
    B = np.stack([(one + ZB - XB) / 2, (one + ZB + XB) / 2, (one + WB) / 2])
    return A.astype(complex), B.astype(complex), (np.eye(n) / np.sqrt(n)).astype(complex)


def embed(B, Psi, d):
    """Puts a strategy of dimension m <= d into C^d x C^d (zero blocks)."""
    m = Psi.shape[0]
    Bd = np.zeros((3, d, d), complex); Pd = np.zeros((d, d), complex)
    Bd[:, :m, :m] = B; Pd[:m, :m] = Psi
    return Bd, Pd


def perturb(rng, B, Psi, n, eps):
    """n noisy copies: B -> U B U^dag with U = exp(i eps H), state plus eps times noise."""
    d = Psi.shape[0]
    H = rng.normal(size=(n, 3, d, d)) + 1j * rng.normal(size=(n, 3, d, d))
    H = (H + dag(H)) / 2
    w, V = np.linalg.eigh(H)
    U = (V * np.exp(1j * eps[:, None, None] * w)[..., None, :]) @ dag(V)
    Bn = U @ B[None] @ dag(U)
    N = rng.normal(size=(n, d, d)) + 1j * rng.normal(size=(n, d, d))
    Pn = Psi[None] + eps[:, None, None] * N / np.linalg.norm(N, axis=(1, 2), keepdims=True)
    Pn /= np.linalg.norm(Pn, axis=(1, 2), keepdims=True)
    return Bn, Pn


def start_structured(rng, n, d, mode):
    eps = rng.choice([1e-3, 1e-2, 3e-2, 0.1, 0.3], size=n)
    seeds = []
    if mode == 'chain':
        for c0, cm in ((1, 0), (1, -1), (0, 0), (1, 1), (0, -1), (-1, -1)):
            c, y, lam = best_chain(d, c0, cm, rng)
            A, B, Psi = chain_strategy(c, y)
            assert abs(value(A[None], B[None], Psi[None])[0] - lam) < 1e-9
            seeds.append((B, Psi))
    elif mode == 'qubits':
        for _ in range(8):
            Bd = np.zeros((3, d, d), complex); Pd = np.zeros((d, d), complex)
            k = d // 2
            wts = rng.dirichlet(np.ones(k))
            for b in range(k):
                P, Psi2 = qubit_strategy(rng.uniform(0, 2 * np.pi))
                Bd[:, 2 * b:2 * b + 2, 2 * b:2 * b + 2] = P
                Pd[2 * b:2 * b + 2, 2 * b:2 * b + 2] = np.sqrt(wts[b]) * Psi2
            seeds.append((Bd, Pd))
    elif mode == 'cycle':
        for m in range(2, d + 1, 2):
            A, B, Psi = cycle_strategy(m)
            assert abs(value(A[None], B[None], Psi[None])[0] - 0.25) < 1e-12
            seeds.append(embed(B, Psi, d))
    else:
        raise ValueError(mode)
    Bs, Ps = [], []
    for k in range(n):
        B, Psi = seeds[k % len(seeds)]
        Bn, Pn = perturb(rng, B, Psi, 1, eps[k:k + 1])
        Bs.append(Bn[0]); Ps.append(Pn[0])
    return np.stack(Bs), np.stack(Ps)


def work(args):
    d, n, mode, iters, polish, seed = args
    rng = np.random.default_rng(seed)
    if mode == 'random':
        B, Psi = start_random(rng, n, d)
    else:
        B, Psi = start_structured(rng, n, d, mode)
    A, B, Psi, val = seesaw(B, Psi, iters)
    k = int(np.argmax(val))
    top = np.argsort(val)[-max(1, n // 20):]                 # polish the best 5 per cent
    A2, B2, P2, v2 = seesaw(B[top], Psi[top], polish, tol=1e-15)
    val[top] = v2
    j = int(np.argmax(v2))
    return val, (A2[j], B2[j], P2[j], float(v2[j]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d', type=int)
    ap.add_argument('restarts', type=int)
    ap.add_argument('--mode', default='random', choices=['random', 'chain', 'qubits', 'cycle'])
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--polish', type=int, default=4000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--save', default=None)
    ap.add_argument('--vals', default=None, help='file for the final values of all restarts (.npy)')
    a = ap.parse_args()

    t0 = time.time()
    nb = max(1, a.restarts // a.batch)
    jobs = [(a.d, a.batch, a.mode, a.iters, a.polish, a.seed * 100003 + b) for b in range(nb)]
    vals, best = [], None
    with Pool(a.workers) as pool:
        for val, cand in pool.imap_unordered(work, jobs):
            vals.append(val)
            if best is None or cand[3] > best[3]:
                best = cand
    vals = np.concatenate(vals)
    rec = {
        'd': a.d, 'mode': a.mode, 'restarts': int(len(vals)), 'iters': a.iters, 'polish': a.polish,
        'best_minus_quarter': float(vals.max() - 0.25),
        'reached_quarter_1e-9': int(np.sum(np.abs(vals - 0.25) < 1e-9)),
        'above_quarter_1e-9': int(np.sum(vals > 0.25 + 1e-9)),
        'median': float(np.median(vals)),
        'seconds': round(time.time() - t0, 1), 'seed': a.seed,
    }
    print(json.dumps(rec))
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    if a.vals:
        np.save(a.vals, vals)
    if a.save:
        np.savez(a.save, A=best[0], B=best[1], Psi=best[2], value=best[3])


if __name__ == '__main__':
    main()
