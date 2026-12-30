"""Floating-point checks of the matrix weight of Section 10 of the paper.  They are no part of the proof.

The matrix weight is built from the numbers of the certificate, as in Sections 10.3 and 10.8; from there on only definitions are used, those of
K_b and F in Section 10.2 and that of I3322.  Neither of the two verifiers is imported.
 search   : Alice has five parameters that fit a family, and at most two singletons.  From random starts a local minimisation over W_A and
            over b, with z_1 <= b < 1 or b = 0, lowers the smallest eigenvalue of K_b.  Expected: it is never negative.
 control  : the same for the parameters of Alice in the strategy in dimension twelve, which fit only the family f32, and for 0 <= b < z_1;
            for 0 < b < b_0 = .74 nothing is claimed.  That strategy has a value above 1/4, so a negative eigenvalue has to exist.
 bell     : random strategies with six projectors, from the definition of I3322; no parameter of Bob is below z_1.  Expected:
            1/4 - I3322 >= F >= 0 as operators.  Only the first inequality tests that Lambda is a matrix weight; the search does not.
 diagonal : the projector A3 of Proposition 20.  Expected: K_0 or K_0.8683 has a negative eigenvalue with every diagonal matrix weight,
            also with the best one, and no K_b has one with the matrix weight of the certificate.
Usage:  python check_weights.py five_pairs.json [SEARCHES] [JOBS]        default 1000 searches, 4 processes.  Needs numpy and scipy.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from numpy.linalg import eigh, eigvalsh, inv
from scipy.optimize import minimize

UNIT, STAR = 1e8, np.sqrt(3) / 2
SINGLETONS = (0, 1), (0, -1), (1, 0), (-1, 0)                     # labels u and eigenvalues of X_A


def number(x):
    return STAR if x == 'a*' else x / UNIT


def adjoint(M):
    return M.conj().T


def geometric(V, S):
    """the solution X = S + V S V^+ + V^2 S (V^+)^2 + ... of X = S + V X V^+; each step doubles the number of terms"""
    for _ in range(60):
        if not V.any():                                           # the power of V is 0 in floating point
            break
        S, V = S + V @ S @ adjoint(V), V @ V
    return S


class Alice:
    """Alice's labels, X_A, and the numbers of a family at her parameters z.  Basis: the e_z with the active pairs first, the e_-z in the same
    order, the singletons"""
    def __init__(self, family, classes, z, singles=()):
        pairs = sorted(zip(classes, z), key=lambda p: p[0]['kind'])                       # active, passive
        z = np.array([x for _, x in pairs])
        n, s = len(z), np.sqrt(1 - z * z)
        self.n, self.m, self.gamma = n, sum(c['kind'] == 'active' for c, _ in pairs), number(family['beta'])
        self.labels = np.concatenate([z, -z, [u for u, _ in singles]])
        self.size = len(self.labels)
        self.X = np.diag(np.concatenate([np.zeros(2 * n), [x for _, x in singles]]))
        self.X[range(n), range(n, 2 * n)] = self.X[range(n, 2 * n), range(n)] = s
        at = lambda q: np.array([np.interp(x, [number(y) for y in c['z']], [number(y) for y in c[q]]) for c, x in pairs if q in c])
        za, self.s = z[:self.m], s[:self.m]
        self.f = 5 / 8 + np.sqrt(3) / 4 - za * za / 2 - za / 2 - at('phi')                # H_+(z) - phi_z
        self.a, self.root, w = at('a'), at('root'), at('w')
        self.passive = np.concatenate([0 * za, w, 0 * za, s[self.m:] ** 2 / (4 * w), [abs(x) / 2 for _, x in singles]])

    def weight(self, W):
        """the matrix weight Lambda for this W_A, with C, Xi, V and (f - C)^(-1)"""
        n, m = self.n, self.m
        V = self.root[:, None] * W[n:n + m, :m]
        Xi = geometric(V, np.diag(self.a).astype(complex))
        C = inv(self.gamma * np.eye(m) + Xi)
        T = inv(np.diag(self.f) - C)
        L = np.diag(self.passive).astype(complex)
        L[:m, :m], L[n:n + m, n:n + m] = np.diag(self.f) - C, self.s[:, None] * T * self.s / 4
        return L, C, Xi, V, T

    def K(self, L, W, b):
        """the operator K_b"""
        B, G, k = 1.25 * np.eye(self.size) - L - np.diag(self.labels) / 2, np.diag(self.labels - .5), np.sqrt(1 - b * b) / 2
        return np.block([[B - b * G, -k * W], [-k * W, B + b * G]])

    def lowest(self, W, b):
        return eigvalsh(self.K(self.weight(W)[0], W, b))[0]


def unitary(x, N):
    """E = exp(iH) for the Hermitian matrix H with the N^2 real parameters x, and the eigenvalues and eigenvectors of H"""
    A = x.reshape(N, N)
    h, U = eigh((A + A.T) / 2 + 1j * (A - A.T) / 2)
    return (U * np.exp(1j * h)) @ adjoint(U), h, U


def interval(x, low, high):
    """a number b in [low, high] and its derivative"""
    return low + (high - low) * np.sin(x) ** 2, (high - low) * np.sin(2 * x)


def smooth(x, A, W0, low, high, t):
    """-log(tr exp(-t K_b))/t, which tends to the smallest eigenvalue for large t, and its gradient; W_A = E W0 E^+"""
    N, n, m = A.size, A.n, A.m
    E, h, U = unitary(x[:-1], N)
    W, (b, db) = E @ W0 @ adjoint(E), interval(x[-1], low, high)
    L, C, Xi, V, T = A.weight(W)
    e, v = eigh(A.K(L, W, b))
    p = np.exp(-t * (e - e[0]))
    value, r = e[0] - np.log(p.sum()) / t, (v * (p / p.sum())) @ adjoint(v)               # the derivative is tr(r dK)
    r11, r22, r12 = r[:N, :N], r[N:, N:], r[:N, N:] + r[N:, :N]
    k, G = np.sqrt(1 - b * b) / 2, np.diag(A.labels - .5)
    slope = (np.trace(G @ (r22 - r11)) + b / (4 * k) * np.trace(r12 @ W)).real            # derivative in b
    # derivative in W:  tr(g dW), directly and through Lambda, C and Xi
    r11 = r11 + r22
    M = C @ (r11[:m, :m] - T @ (A.s[:, None] * r11[n:n + m, n:n + m] * A.s) @ T / 4) @ C
    g = -k * r12
    g[:m, n:n + m] -= 2 * Xi @ adjoint(V) @ geometric(adjoint(V), M) * A.root
    g = (g + adjoint(g)) / 2
    # derivative in H, by the formula for the derivative of a function of a matrix
    u, d = np.exp(1j * h), h[:, None] - h
    near = abs(d) < 1e-8
    quotient = np.where(near, 1j * u, (u[:, None] - u) / np.where(near, 1, d))
    g = 2 * U @ ((adjoint(U) @ W0 @ adjoint(E) @ g @ U) * quotient) @ adjoint(U)
    g = (g + adjoint(g)) / 2
    return value, np.append((g.real + g.imag).ravel(), slope * db)


def random_w(rng, A):
    """Hermitian and unitary: mostly an exchange of vectors e_z and e_-z', and of singletons, rotated a little; sometimes a random one"""
    N, n = A.size, A.n
    W, size = np.diag(rng.choice([-1., 1.], N)).astype(complex), 1.
    if rng.random() < .8:
        size = .1
        left, right = list(rng.permutation(n)), list(n + rng.permutation(n))
        for i in range(2 * n, N):
            (left if rng.random() < .5 else right).insert(int(rng.integers(n + 1)), i)
        for i, j in zip(left, right):
            if rng.random() < .85:
                W[i, i] = W[j, j] = 0
                W[i, j] = W[j, i] = 1
    E = unitary(size * rng.normal(size=N * N), N)[0]
    return E @ W @ adjoint(E)


def descend(rng, A, low, high):
    """the smallest eigenvalue of K_b that a local minimisation reaches from a random start, and its b"""
    W0, x = random_w(rng, A), np.zeros(A.size ** 2 + 1)
    x[-1] = rng.uniform(0, np.pi / 2)
    for t in (3e2, 3e3, 3e4, 3e5):
        x = minimize(smooth, x, (A, W0, low, high, t), jac=True, method='L-BFGS-B', options=dict(maxiter=150)).x
    E, b = unitary(x[:-1], A.size)[0], interval(x[-1], low, high)[0]
    return A.lowest(E @ W0 @ adjoint(E), b), b


def random_alice(rng, families):
    """five parameters that fit a random family, two times in three with a sum of the caps close to Sigma, and up to two singletons"""
    while True:
        family, sets = families[rng.integers(len(families))], []
        for _ in range(rng.choice([1, 30])):
            five = [family['classes'][i] for i in rng.integers(len(family['classes']), size=5)]
            rest = family['sigma'] - sum(c.get('cap', 0) for c in five)
            if rest >= 0:
                sets.append((rest, five))
        if sets:
            five = min(sets, key=lambda s: s[0])[1]
            z = [np.clip(rng.uniform(number(c['z'][0]), number(c['z'][-1])), 1e-3, .999) for c in five]
            return Alice(family, five, z, [SINGLETONS[i] for i in rng.integers(4, size=rng.integers(3))]), min(z)


def fit(family, z):
    """for each parameter the class of the family with the smallest cap that contains it; None if the parameters do not fit"""
    five = [min((c for c in family['classes'] if number(c['z'][0]) <= x <= number(c['z'][-1])), key=lambda c: c.get('cap', 0), default=None) for x in z]
    if None not in five and sum(c.get('cap', 0) for c in five) <= family['sigma'] and number(family['from']) <= min(z):
        return five


def search(families, seed):
    rng = np.random.default_rng([1, seed])
    A, first = random_alice(rng, families)
    zero = rng.random() < .15
    return descend(rng, A, 0 if zero else first, 0 if zero else 1 - 1e-9)[0]


def control(families, seed):
    rng, z = np.random.default_rng([2, seed]), [.833, .882, .886, .893, .908]
    family, five = [(f, c) for f in families if (c := fit(f, z))][0]
    return descend(rng, Alice(family, five, z, [(0, 1), (1, 0)]), 0, min(z))


def bell(families, seed):
    rng = np.random.default_rng([3, seed])
    A, first = random_alice(rng, families)
    W, k, I = random_w(rng, A), np.kron, np.eye(A.size)
    v = np.concatenate([[first], rng.uniform(first, 1, 2)])                               # Bob: three pairs and one or two singletons
    y, s = [SINGLETONS[i] for i in rng.integers(4, size=rng.integers(1, 3))], np.sqrt(1 - v * v)
    ZB, XB = np.diag(np.concatenate([v, -v, [u for u, _ in y]])), np.diag(np.concatenate([0 * v, 0 * v, [x for _, x in y]]))
    XB[range(3), range(3, 6)] = XB[range(3, 6), range(3)] = s
    J, ZA = np.eye(len(ZB)), np.diag(A.labels)
    M = rng.normal(size=(2, len(ZB), len(ZB)))
    l, U = eigh(M[0] + M[0].T + 1j * (M[1] - M[1].T))
    WB = (U * np.sign(l)) @ adjoint(U)
    A1, A2, A3, B1, B2, B3 = (I + ZA - A.X) / 2, (I + ZA + A.X) / 2, (I + W) / 2, (J + ZB - XB) / 2, (J + ZB + XB) / 2, (J + WB) / 2
    value = -k(A2, J) - k(I, B1) - 2 * k(I, B2) + k(A1, B1) + k(A1, B2) + k(A2, B1) + k(A2, B2) - k(A1, B3) + k(A2, B3) - k(A3, B1) + k(A3, B2)
    F = k(1.25 * I - A.weight(W)[0] - ZA / 2, J) - k(ZA - I / 2, ZB) - k(W, XB) / 2
    return eigvalsh(np.eye(len(F)) / 4 - value - F)[0], eigvalsh(F)[0]


def diagonal(families):
    """Proposition 20: the largest value, over the diagonal matrix weights, of the smallest eigenvalue of K_0 and K_0.8683, and the smallest
    eigenvalue of K_b for all b with the matrix weight of the certificate"""
    z, b = [.65157, .87338], .8683
    family, two = [(f, c) for f in families if f['from'] == 0 and (c := fit(f, z))][0]
    A = Alice(family, two, z)                                                             # basis +a1, +a2, -a1, -a2
    chi = np.sqrt([[0, .44588, 0, 0], [0, 0, .08565, .40016]])                            # the vectors chi_b and chi_-b
    d = np.subtract(*(chi / np.linalg.norm(chi, axis=1, keepdims=True)))
    W, s = np.eye(4) - np.outer(d, d), np.sqrt(1 - np.square(z))
    low = lambda t: min(eigvalsh(A.K(np.diag(np.concatenate([s * np.exp(t), s / np.exp(t)])) / 2, W, x))[0] for x in (0, b))
    best = max(-minimize(lambda t: -low(t), t0, method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-13, maxiter=4000)).fun for t0 in ([0, 0], [.1, .1], [-.1, .2]))
    L = A.weight(W)[0]
    return best, family['name'], min(eigvalsh(A.K(L, W, x))[0] for x in np.linspace(0, 1, 2001))


def main():
    begin, (count, jobs) = time.time(), [int(x) for x in sys.argv[2:]] + [1000, 4][len(sys.argv) - 2:]
    with open(sys.argv[1]) as file:
        families = json.load(file)['families']
    seeds = lambda n: [(families, i) for i in range(n)]
    with Pool(jobs) as pool:
        S = np.sort(pool.starmap(search, seeds(count), chunksize=1))
        C = min(pool.starmap(control, seeds(24), chunksize=1))
        B = np.array(pool.starmap(bell, seeds(count), chunksize=10))
    print(f'search   : {count} minimisations; smallest eigenvalue of K_b {S[0]:.2e}, median {np.median(S):.2e}')
    print(f'control  : smallest eigenvalue of K_b {C[0]:.2e}, for b = {C[1]:.4f}')
    print(f'bell     : {count} strategies; smallest eigenvalue of 1/4 - I3322 - F {B[:, 0].min():.2e}, of F {B[:, 1].min():.2e}')
    best, name, least = diagonal(families)
    print(f'diagonal : smallest eigenvalue of K_0 and K_0.8683 with the best diagonal matrix weight {best:.3e}, of all K_b with that of {name} {least:.3e}')
    print(f'time {time.time() - begin:.0f} s')


if __name__ == '__main__':
    main()
