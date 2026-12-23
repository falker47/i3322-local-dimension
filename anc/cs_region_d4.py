"""Where does the Cauchy-Schwarz bound of Proposition 5 already give I3322 <= 1/4
when a party has TWO different pair parameters (the case that Theorem 2 does not cover)?

Floating point, not part of any proof.  For label structures

    22: two pairs (a1, a2) for Alice, two pairs (b1, b2) for Bob             (local dimension 4)
    21: two pairs (a1, a2) for Alice, one pair b and singletons 1, 0, -1 for Bob
        (a superset of every structure "one pair and two singletons" of local dimension 4)

the script computes  z* = min over the multipliers of the largest cell of Proposition 5,
which equals the maximum of Phi over the probability matrices p (convex duality), on a grid.
z* <= 5/4 means that Proposition 5 proves I3322 <= 1/4 for every strategy with these labels.

Usage:  python cs_region_d4.py [N=16] [WORKERS=5]
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from universal_multipliers import zstar

A_STAR = np.sqrt(3) / 2
KAPPA = 3 ** 0.25 / 2


def job(args):
    kind, a, b = args
    a = np.clip(np.array(a), 0, 1 - 1e-9); b = np.clip(np.array(b), 0, 1 - 1e-9)
    sing = (1.0, 0.0, -1.0) if kind == '21' else ()
    best = np.inf
    for x0 in (None, np.full(len(a) + len(b), 0.3), np.full(len(a) + len(b), -0.3)):
        z, _, _ = zstar(a, b, (), sing, x0)
        best = min(best, z)
    return best - 1.25


def primal(a, b, tries=20, seed=0):
    """Lower bound on z*: direct maximisation of Phi(p) for two pairs per party."""
    rng = np.random.default_rng(seed)
    u = np.array([a[0], -a[0], a[1], -a[1]]); v = np.array([b[0], -b[0], b[1], -b[1]])
    W = np.outer(u, v) + (u[:, None] - v[None, :]) / 2
    sa, sb = np.sqrt(1 - np.array(a) ** 2), np.sqrt(1 - np.array(b) ** 2)

    def neg(q):
        p = np.exp(q - q.max()); p = (p / p.sum()).reshape(4, 4)
        R, C = p.sum(1), p.sum(0)
        return -((p * W).sum() + sa[0] * np.sqrt(R[0] * R[1]) + sa[1] * np.sqrt(R[2] * R[3])
                 + sb[0] * np.sqrt(C[0] * C[1]) + sb[1] * np.sqrt(C[2] * C[3]))
    return max(-minimize(neg, rng.normal(size=16), method='BFGS', options={'gtol': 1e-10}).fun
               for _ in range(tries))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    g = np.sort(np.append(np.linspace(0, 1, n + 1), [A_STAR, KAPPA]))
    pairs = [(g[i], g[j]) for i in range(len(g)) for j in range(i, len(g))]
    with Pool(workers) as pool:
        for kind in ('22', '21'):
            cols = pairs if kind == '22' else [(x,) for x in g]
            tasks = [(kind, a, b) for a in pairs for b in cols]
            exc = np.array(pool.map(job, tasks, chunksize=64))
            good = exc <= 1e-9
            k = int(exc.argmax())
            print(f"structure {kind}: {len(tasks)} grid points, {good.mean() * 100:.1f}% with z* <= 5/4 + 1e-9;"
                  f" largest z* - 5/4 = {exc[k]:+.3e} at a = {np.round(tasks[k][1], 4)}, b = {np.round(tasks[k][2], 4)}")
            if kind == '22':
                print(f"   primal check at that point: max Phi - 5/4 = {primal(tasks[k][1], tasks[k][2]) - 1.25:+.3e}")
            # the bound is good whenever the smallest pair parameter is at least ...
            mins = np.array([min(min(t[1]), min(t[2])) for t in tasks])
            print("   smallest label m   share of points with min label >= m that are good   worst excess there")
            for m in g[::max(1, len(g) // 9)]:
                sel = mins >= m - 1e-12
                if sel.any():
                    print(f"   {m:8.4f}          {good[sel].mean() * 100:6.1f}%                {exc[sel].max():+.2e}")
            # dependence on Alice's two parameters, maximised over Bob
            E = exc.reshape(len(pairs), len(cols)).max(1)
            print("   worst excess over Bob's labels, as a function of Alice's (a1 <= a2); '.' means <= 1e-9")
            print("   a1\\a2 " + "".join(f"{x:7.3f}" for x in g))
            it = iter(E)
            for i in range(len(g)):
                row = ["       "] * i + [("      ." if e <= 1e-9 else f"{e:7.0e}") for e in (next(it) for _ in range(i, len(g)))]
                print(f"   {g[i]:5.3f} " + "".join(row))
            sys.stdout.flush()


if __name__ == '__main__':
    main()
