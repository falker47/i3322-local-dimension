"""Generator of the certificate of Lemma 21 of the paper (beta_4 = 1/4; floating point, UNTRUSTED).

Writes binary trees of boxes.  An inner node is [-1 - axis, left, right] (the box is
halved along the axis); a leaf is a list of integers, the multipliers of the box:

  plain2a, plain2b  (a1, a2)  in [0, 157/200] x [0, 21/25]  and  [0, 157/200] x [23/25, 1] ; leaf [t1, t2]
  plain1  a             in [0, 21/25] and [23/25, 1]                               ; leaf [t]
  star2   (a1, a2, eta) in [0, 51/100] x [21/25, 23/25] x [0, 1]                    ; leaf [t1, c]
  star1   (a2, eta)     in [21/25, 23/25] x [0, 1]                                  ; leaf [c]
  both    (a1, b1)      in [51/100, 157/200]^2                                      ; leaf [t, r]

Units: t, t1, t2, r in 1/1024, c in 1/4096.  The meaning of the boxes is in Lemma 21 and in
verify_d4_cert.py, which does not import this file.

Usage:  python gen_d4_cert.py OUT.json [WORKERS]
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

S3 = np.sqrt(3.0)
TU, CU = 1024, 4096
P1, STRIP, X = 157 / 200, (21 / 25, 23 / 25), 51 / 100
Hp = lambda b: 5 / 8 + S3 / 4 - b * b / 2 - b / 2
Hm = lambda b: 5 / 8 - S3 / 4 - b * b / 2 + b / 2
SING = [(0.0, 0.5), (1.0, 0.0), (-1.0, 0.0)]


def D(al, u, v):
    return 1.25 - al - u / 2 - v * (u - 0.5)


def pair(a, t):
    """(label, weight) of a pair with parameter in the interval a: both ends, largest weights"""
    s = np.sqrt(1 - a[0] ** 2)
    return [(u, s * t / 2) for u in a] + [(-u, s / (2 * t)) for u in a]


def halve(box, ax):
    p, q = box[ax]; m = (p + q) / 2
    L, R = list(box), list(box); L[ax] = (p, m); R[ax] = (m, q)
    return L, R


# ------------------------------------------------------------------ plain criterion
BP = np.unique(np.r_[np.linspace(0, 1, 401), S3 / 2 + np.linspace(-.02, .02, 21)])
KP = (1 - BP * BP) / 4


def plain_slack(box, ts):
    """box: the intervals of a1, a2, or of a2 alone (then the other labels are 0, 1, -1);
    ts: array (n, len(box)) -> slack (n,)"""
    labels = list(SING) if len(box) == 1 else []
    for a, t in zip(box, ts.T):
        labels += pair(a, t[:, None])
    mp = mm = np.inf
    for u, al in labels:
        mp = np.minimum(mp, D(al, u, BP)); mm = np.minimum(mm, D(al, u, -BP))
    return np.where((mp > 0) & (mm > 0), mp * mm - KP, -1.0).min(1)


def zoom(fun, c, w, rounds):
    """maximise fun over integer multiples of 1/TU, multiplicative zoom."""
    c = np.asarray(c, float); best = (-.999, np.rint(c * TU).astype(int))
    for _ in range(rounds):
        g = [np.exp(np.log(ci) + w * np.linspace(-1, 1, 9)) for ci in c]
        G = np.stack([m.ravel() for m in np.meshgrid(*g, indexing='ij')], 1)
        I = np.maximum(1, np.rint(G * TU)); v = fun(I / TU); k = v.argmax()
        if v[k] > best[0]:
            best = (v[k], I[k].astype(int)); c = I[k] / TU
        w *= .4
    return best


def grow(slack, eps, rounds, box, guess, depth=0):
    """tree of the box for the criterion slack(box, multipliers) > eps"""
    v, I = zoom(lambda t: slack(box, t), guess, .25 if depth else .8, rounds if depth else rounds + 3)
    if v > eps:
        return [int(i) for i in I]
    if depth > 40:
        raise RuntimeError((slack.__name__, box, v))
    ax = int(np.argmax([(q - p) * (1.0 + 2.0 * (q > .97)) for p, q in box]))
    return [-1 - ax] + [grow(slack, eps, rounds, B, I / TU, depth + 1) for B in halve(box, ax)]


# ------------------------------------------------------------------ refined criterion
T01 = np.linspace(0, 1, 65)


def star_slack(box, ts, cs):
    """box: the intervals of a1, a2, eta, or of a2, eta (then the other labels are 0, 1, -1);
    ts, cs arrays (n,) -> slack (n,)"""
    *a1, (p, q), (e1, e2) = box; ts = ts[:, None]; cs = cs[:, None]
    den = Hp(q) - cs * e2
    bad = den[:, 0] <= 1e-3
    rho = Hm(p) / np.maximum(den, 1e-3)
    oth = pair(a1[0], ts) if a1 else SING
    out = np.full(len(cs), np.inf)
    for near in (False, True):                  # b in [0, p], then b in [p, 1]
        b = p + (1 - p) * T01 if near else p * T01
        if near and p < S3 / 2:
            b = np.unique(np.r_[b, S3 / 2])
        k = (1 - b * b) / 4
        dl = 0. if near else (p - b) ** 2 / 2
        L3, L4 = Hm(b) + dl, Hp(b) + dl
        G = dl * (1.25 - b * b + dl) + (b - S3 / 2) ** 2 * ((b + S3 / 2) ** 2 - 1) / 4
        M = 1.25 - (Hm(p) + rho * cs * e2) + p / 2 + b * (.5 + p)
        N = 5 / 8 - S3 / 4 + p * p / 2 + b * (p - .5)
        for u, al in oth:
            M = np.minimum(M, D(al, u, b)); N = np.minimum(N, D(al, u, -b))
        J = M * N - k
        ok = (M > 0) & (N > 0)
        for e in (e1, e2):
            Q = (cs * L4 - rho * cs * L3 - rho * cs * cs * e) * J + k * (N - L4 + rho * cs * e) * (M - L3 - cs * e)
            out = np.minimum(out, np.where(ok, np.minimum(G * J + e2 * Q, J * .05) / e2, -1).min(1))
    return np.where(bad, -1, out)


def star_best(box, guess, wide):
    best = (-.999, guess); wt, wc = (.3, .06) if wide else (.05, .02)
    for _ in range(6 if wide else 5):
        t0, c0 = best[1]
        T = np.array([1.0]) if len(box) == 2 else np.rint(TU * t0 * np.exp(wt * np.linspace(-1, 1, 11))) / TU
        C = np.unique(np.maximum(0, np.rint(CU * (c0 + wc * np.linspace(-1, 1, 11))))) / CU
        TT, CC = [m.ravel() for m in np.meshgrid(T, C, indexing='ij')]
        v = star_slack(box, TT, CC); k = v.argmax()
        if v[k] > best[0]:
            best = (v[k], (TT[k], CC[k]))
        wt *= .45; wc *= .45
    return best


def star_tree(box, guess, depth=0):
    v, g = star_best(box, guess, depth < 3)
    if v > 1.5e-6:
        leaf = [int(round(g[0] * TU)), int(round(g[1] * CU))]
        return leaf if len(box) == 3 else leaf[1:]
    if depth > 45:
        raise RuntimeError(('star', box, v))
    best = None                                 # try every split, keep the most useful
    for ax in range(len(box)):
        L, R = halve(box, ax)
        r = [star_best(B, g, False) for B in (L, R)]
        sc = min(r[0][0], r[1][0]) + .25 * max(r[0][0], r[1][0])
        if best is None or sc > best[0]:
            best = (sc, ax, L, R, r)
    _, ax, L, R, r = best
    return [-1 - ax, star_tree(L, r[0][1], depth + 1), star_tree(R, r[1][1], depth + 1)]


# ------------------------------------------------------------------ both parties in the bad region
def both_slack(box, tr):
    (p, q), (x, y) = box; t, r = tr[:, 0], tr[:, 1]; l = STRIP[0]
    sa, sb = np.sqrt(1 - p * p), np.sqrt(1 - x * x)
    ap, am, gm, gp = sa * t / 2, sa / (2 * t), sb * r / 2, sb / (2 * r)     # gm: weight of -b1
    lim_p = lambda q, p: min(Hp(q) + (l - q) ** 2 / 2, Hp(q) + (p + l) ** 2 / 2 - S3 / 2)
    lim_m = lambda q, p: min(Hm(p), Hm(q)) + (l - q) ** 2 / 2
    w = lambda u, v: u * v + (u - v) / 2
    W = lambda us, vs: max(w(u, v) for u in us for v in vs)
    return np.minimum.reduce([lim_p(q, p) - ap, lim_m(q, p) - am, lim_p(y, x) - gm, lim_m(y, x) - gp,
                              1.25 - W((p, q), (x, y)) - ap - gp, 1.25 - W((p, q), (-x, -y)) - ap - gm,
                              1.25 - W((-p, -q), (x, y)) - am - gp, 1.25 - W((-p, -q), (-x, -y)) - am - gm])


def leaves(t):
    return 1 if t[0] >= 0 else leaves(t[1]) + leaves(t[2])


def presplit(box, axes):
    """full binary splitting along the listed axes; returns the list of boxes in tree order"""
    if not axes:
        return [box]
    L, R = halve(box, axes[0])
    return presplit(L, axes[1:]) + presplit(R, axes[1:])


def join(parts, axes):
    if not axes:
        return parts[0]
    h = len(parts) // 2
    return [-1 - axes[0], join(parts[:h], axes[1:]), join(parts[h:], axes[1:])]


def main():
    out = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 12; t0 = time.time()
    cert = {'statement': 'boxes for beta_4 = 1/4 (I3322); see verify_d4_cert.py', 'units': {'t': TU, 'c': CU}}
    lo, hi = STRIP
    plain = plain_slack, 6e-6, 4
    cert['plain1'] = [grow(*plain, [(0., lo)], [1.0]), grow(*plain, [(hi, 1.)], [.8])]
    cert['star1'] = star_tree([STRIP, (0., 1.)], (1.0, .05))
    print('one pair:', [leaves(t) for t in cert['plain1']], leaves(cert['star1']), round(time.time() - t0, 1), 's', flush=True)
    with Pool(nw) as pool:
        for name, builder, args, box, guess, axes in (
                ('both', grow, (both_slack, 2e-6, 5), [(X, P1)] * 2, [1.0, 1.0], [0, 1, 0, 1]),
                ('plain2a', grow, plain, [(0., P1), (0., lo)], [1.05, .9], [0, 1, 0, 1, 0, 1]),
                ('plain2b', grow, plain, [(0., P1), (hi, 1.)], [1.05, .9], [0, 0, 0, 1, 0]),
                ('star2', star_tree, (), [(0., X), STRIP, (0., 1.)], (1.12, .05), [0, 0, 0, 1, 1, 0, 1])):
            parts = pool.starmap(builder, [(*args, b, guess) for b in presplit(box, axes)], chunksize=1)
            cert[name] = join(parts, axes)
            print(name, leaves(cert[name]), round(time.time() - t0, 1), 's', flush=True)
    with open(out, 'w') as f:
        json.dump(cert, f, separators=(',', ':'))


if __name__ == '__main__':
    main()
