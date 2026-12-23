"""GENERATOR (floating point, untrusted) of the certificate of Lemma 7 of the paper
(the "statement" field of the certificate calls it Lemma D).

For every (a, b) in [0,1]^2 there are t, r > 0 such that, with
s_a = sqrt(1-a^2), s_b = sqrt(1-b^2) and the label/weight lists

  rows:  (a, s_a t/2), (-a, s_a/(2t)), (1, 0), (-1, 0), (0, 1/2)
  cols:  (b, s_b r/2), (-b, s_b/(2r)), (1, 0), (-1, 0), (0, 1/2)

every one of the 25 pairs ((u, alpha), (v, gamma)) satisfies

      u v + (u - v)/2 + alpha + gamma  <=  5/4 .

This script covers [0,1]^2 by dyadic boxes and attaches to each box either
  type "C": constant rational (t, r) valid on the whole box, or
  type "S": the symmetric choice t = r = sqrt(1+z^2) - z, z = (a-b)/(s_a+s_b),
            for which the two cells (a,b), (-a,-b) equal
            V(a,b) = ab + sqrt((s_a+s_b)^2 + (a-b)^2)/2 <= 5/4 identically
            (Lemma 6 of the paper); the other 23 cells are checked on the box.
Nothing here is trusted: verify_upper_cert.py re-checks every box in exact
rational arithmetic and re-checks that the boxes tile the unit square.

Usage:  python gen_upper_cert.py OUT.json
"""
import json
import math
import sys
from operator import itemgetter

from scipy.optimize import minimize

MARGIN = 1e-7           # float safety margin; the verifier needs only <= 0 in exact arithmetic
TDEN = 1 << 12          # denominators of the rational t, r
MAXLEVEL = 16

LABELS = [lambda x: x, lambda x: -x, lambda x: 1.0, lambda x: -1.0, lambda x: 0.0]   # of the rows (x = a) and columns (x = b)
SCALAR_WEIGHT = [0.0, 0.0, 0.5]                                                       # weights of the labels 1, -1, 0


def w(u, v):
    return u * v + (u - v) / 2


def s_of(x):
    return math.sqrt(max(0.0, 1 - x * x))


class Box:
    """The box [a0,a1] x [b0,b1] with the quantities that do not depend on the multipliers."""

    def __init__(self, lev, i, j):
        h = 1.0 / (1 << lev)
        self.a0, self.a1, self.b0, self.b1 = i * h, (i + 1) * h, j * h, (j + 1) * h
        # w(u, v) is affine in a and in b, so its maximum over the box is attained at a corner
        self.cmax = [[max(w(fu(a), fv(b)) for a in (self.a0, self.a1) for b in (self.b0, self.b1))
                      for fv in LABELS] for fu in LABELS]
        self.Sa, self.Sb = s_of(self.a0), s_of(self.b0)        # upper bounds of s_a, s_b on the box

    def slack(self, aP, aM, bP, bM, skip_diag=False):
        """max over cells of (upper bound of cell value) - 5/4, given upper bounds
        aP >= s_a t/2, aM >= s_a/(2t), bP >= s_b r/2, bM >= s_b/(2r) on the box."""
        alpha, gamma = [aP, aM] + SCALAR_WEIGHT, [bP, bM] + SCALAR_WEIGHT
        return max(self.cmax[i][j] + alpha[i] + gamma[j] - 1.25
                   for i in range(5) for j in range(5) if not (skip_diag and i == j < 2))

    def slack_C(self, t, r):
        return self.slack(self.Sa * t / 2, self.Sa / (2 * t), self.Sb * r / 2, self.Sb / (2 * r))

    def slack_S(self):
        S_hi = self.Sa + self.Sb
        S_lo = s_of(self.a1) + s_of(self.b1)
        if S_lo <= 1e-6:
            return math.inf
        d_lo, d_hi = self.a0 - self.b1, self.a1 - self.b0
        z_hi = d_hi / S_lo if d_hi >= 0 else d_hi / S_hi
        z_lo = d_lo / S_lo if d_lo <= 0 else d_lo / S_hi
        t_hi = math.sqrt(1 + z_lo * z_lo) - z_lo        # upper bound of t
        i_hi = math.sqrt(1 + z_hi * z_hi) + z_hi        # upper bound of 1/t
        return self.slack(self.Sa * t_hi / 2, self.Sa * i_hi / 2, self.Sb * t_hi / 2, self.Sb * i_hi / 2, skip_diag=True)

    def best_C(self):
        """(slack, (t_num, r_num)) of the best rational multipliers found for a type C box."""
        am, bm = (self.a0 + self.a1) / 2, (self.b0 + self.b1) / 2
        sa, sb = s_of(am), s_of(bm)
        cands = [(1.0, 1.0)]
        if sa + sb > 1e-9:
            z = (am - bm) / (sa + sb)
            ts = math.sqrt(1 + z * z) - z
            cands.append((ts, ts))

        def trial(t, r):                                 # round to the grid, then evaluate
            tn, rn = max(1, round(t * TDEN)), max(1, round(r * TDEN))
            return self.slack_C(tn / TDEN, rn / TDEN), (tn, rn)

        best = min((trial(t, r) for t, r in cands), key=itemgetter(0))
        if best[0] <= -MARGIN:
            return best
        f = lambda tau: self.slack_C(math.exp(tau[0]), math.exp(tau[1]))
        for t, r in cands + [(0.6, 1.6), (1.6, 0.6), (0.6, 0.6), (1.6, 1.6)]:
            res = minimize(f, [math.log(t), math.log(r)], method='Nelder-Mead',
                           options=dict(xatol=1e-7, fatol=1e-10, maxiter=400))
            best = min(best, trial(math.exp(res.x[0]), math.exp(res.x[1])), key=itemgetter(0))
            if best[0] <= -MARGIN:
                break
        return best


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python gen_upper_cert.py OUT.json")
    out = sys.argv[1]
    stack = [(0, 0, 0)]
    boxes = []
    while stack:
        lev, i, j = stack.pop()
        box = Box(lev, i, j)
        s, tr = box.best_C()
        if s <= -MARGIN:
            boxes.append([lev, i, j, 'C', tr[0], tr[1]])
        elif box.slack_S() <= -MARGIN:
            boxes.append([lev, i, j, 'S'])
        elif lev >= MAXLEVEL:
            raise SystemExit(f"FAILED: box level {lev} ({box.a0},{box.b0}) cannot be closed; slack C={s:.3e}, S={box.slack_S():.3e}")
        else:
            for di in (0, 1):
                for dj in (0, 1):
                    stack.append((lev + 1, 2 * i + di, 2 * j + dj))
    cert = dict(
        statement="Lemma D: for all (a,b) in [0,1]^2 there are t,r>0 with all 25 cells <= 5/4",
        bound="5/4", t_denominator=TDEN,
        box_format="[level, i, j, type, t_num, r_num]; box = [i/2^level,(i+1)/2^level] x [j/2^level,(j+1)/2^level]; "
                   "type C: t = t_num/t_denominator, r = r_num/t_denominator; type S: symmetric analytic choice",
        boxes=boxes)
    with open(out, 'w') as f:
        json.dump(cert, f)
    nS = sum(b[3] == 'S' for b in boxes)
    print(f"wrote {out}: {len(boxes)} boxes (C: {len(boxes) - nS}, S: {nS}), max level {max(b[0] for b in boxes)}")


if __name__ == '__main__':
    main()
