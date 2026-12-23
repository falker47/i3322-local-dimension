"""Multipliers that depend only on a party's own Jordan angle.

Floating point, not part of any proof.

Lemma 7 of the paper gives, for ONE pair parameter a of Alice and ONE pair parameter b of
Bob, multipliers (t, r) that depend on both a and b.  Here we ask for which sets S_A, S_B of
pair parameters there are functions t(a) on S_A and r(b) on S_B such that every cell of the
table of Proposition 5 is at most 5/4.  If they exist, Proposition 5 gives I3322 <= 1/4 for
every strategy, in any dimension and for any state, whose pairs have parameters in S_A and
S_B (any number of different angles), together with the chosen singleton labels.

For sets given by grids the problem is convex in x = log t, y = log r:

    z*(S_A, S_B) = min_{x, y} max_cells  w(u, v) + omega_A(u) + omega_B(v),

and the sets are compatible if and only if z* <= 5/4.

Usage:  python universal_multipliers.py scan [N]      intervals [lo, hi] for both parties
        python universal_multipliers.py one LO_A HI_A LO_B HI_B [N] [singletons, e.g. 1,0,-1 or none]
                                            [singletons of Bob, if different from Alice's]

The numbers quoted in Section 8 of the second version of the paper (room beyond Theorem 13):
  part (a):  one 0.52 1 0.52 1 41 1,-1      (and 0.51, 0.50 for the first failures)
  part (b):  one 0.76 1 0.76 1 41 1,0,-1    (and 0.75)
  part (c):  one 0.76 1 0 1 41 1,-1 1,0,-1  (and 0.72; Alice has the gap, Bob is arbitrary)
"""
import sys

import numpy as np
from scipy.optimize import minimize

A_STAR = np.sqrt(3) / 2


def cells(x, y, a, b, sing_a, sing_b):
    """All cells that involve at least one pair.  Returns the values and their gradient."""
    na, nb = len(a), len(b)
    sa, sb = np.sqrt(1 - a * a), np.sqrt(1 - b * b)
    ep, em = sa * np.exp(x) / 2, sa * np.exp(-x) / 2          # weights of the labels +a, -a
    fp, fm = sb * np.exp(y) / 2, sb * np.exp(-y) / 2
    vals, rows = [], []

    def add(v, gx, gy):
        vals.append(v.ravel())
        g = np.zeros((v.size, na + nb))
        idx = np.arange(v.size)
        if gx is not None:
            ia, d = gx
            g[idx, ia.ravel()] = d.ravel()
        if gy is not None:
            ib, d = gy
            g[idx, na + ib.ravel()] = d.ravel()
        rows.append(g)

    IA, IB = np.meshgrid(np.arange(na), np.arange(nb), indexing='ij')
    A, B = a[IA], b[IB]
    for su, wa, da in ((1, ep, ep), (-1, em, -em)):
        for sv, wb, db in ((1, fp, fp), (-1, fm, -fm)):
            u, v = su * A, sv * B
            add(u * v + (u - v) / 2 + wa[IA] + wb[IB], (IA, da[IA]), (IB, db[IB]))
    ia = np.arange(na); ib = np.arange(nb)
    for v in sing_b:                                           # pair of Alice, singleton of Bob
        for su, wa, da in ((1, ep, ep), (-1, em, -em)):
            u = su * a
            add(u * v + (u - v) / 2 + wa + (1 - abs(v)) / 2, (ia, da), None)
    for u in sing_a:                                           # singleton of Alice, pair of Bob
        for sv, wb, db in ((1, fp, fp), (-1, fm, -fm)):
            v = sv * b
            add(u * v + (u - v) / 2 + (1 - abs(u)) / 2 + wb, None, (ib, db))
    return np.concatenate(vals), np.vstack(rows)


def zstar(a, b, sing_a=(), sing_b=(), x0=None):
    na, nb = len(a), len(b)
    n = na + nb

    def con(p):
        v, _ = cells(p[:na], p[na:n], a, b, sing_a, sing_b)
        return p[n] - v

    def jac(p):
        _, g = cells(p[:na], p[na:n], a, b, sing_a, sing_b)
        return np.hstack([-g, np.ones((g.shape[0], 1))])

    p0 = np.zeros(n + 1) if x0 is None else np.concatenate([x0, [0]])
    p0[n] = cells(p0[:na], p0[na:n], a, b, sing_a, sing_b)[0].max()
    res = minimize(lambda p: p[n], p0, jac=lambda p: np.eye(n + 1)[n], method='SLSQP',
                   constraints=[{'type': 'ineq', 'fun': con, 'jac': jac}],
                   options={'ftol': 1e-13, 'maxiter': 500})
    p = res.x
    z = cells(p[:na], p[na:n], a, b, sing_a, sing_b)[0].max()
    return z, p[:na], p[na:n]


def grid(lo, hi, n):
    g = np.linspace(lo, hi, n)
    if lo < A_STAR < hi:
        g = np.sort(np.append(g, A_STAR))
    return np.clip(g, 0, 1 - 1e-9)


def parse_sing(arg):
    return () if arg == 'none' else tuple(float(t) for t in arg.split(','))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'scan'
    if mode == 'one':
        la, ha, lb, hb = map(float, sys.argv[2:6])
        n = int(sys.argv[6]) if len(sys.argv) > 6 else 25
        sing = parse_sing(sys.argv[7]) if len(sys.argv) > 7 else ()
        sing_b = parse_sing(sys.argv[8]) if len(sys.argv) > 8 else sing
        a, b = grid(la, ha, n), grid(lb, hb, n)
        z, x, y = zstar(a, b, sing, sing_b)
        print(f"z* - 5/4 = {z - 1.25:+.3e}")
        print("a      :", np.round(a, 4)); print("t(a)   :", np.round(np.exp(x), 4))
        print("b      :", np.round(b, 4)); print("r(b)   :", np.round(np.exp(y), 4))
        return
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 17
    los = [0.0, 0.2, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.83, 0.85]
    his = [0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99, 1.0]
    for sing, name in (((), 'pairs only'), ((1.0, 0.0, -1.0), 'pairs and all singletons')):
        print(f"{name}: z* - 5/4 for S_A = S_B = [lo, hi]  ({n} grid points per interval)")
        print("  lo\\hi  " + "".join(f"{h:>10.2f}" for h in his))
        for lo in los:
            row = []
            for hi in his:
                z, _, _ = zstar(grid(lo, hi, n), grid(lo, hi, n), sing, sing)
                row.append(f"{z - 1.25:>+10.1e}")
            print(f"  {lo:5.2f}  " + "".join(row), flush=True)


if __name__ == '__main__':
    main()
