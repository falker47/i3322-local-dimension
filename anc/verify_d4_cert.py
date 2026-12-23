"""VERIFIER of the certificate of Lemma 21 of the paper (Section 9: beta_4 = 1/4 for I3322).

Exact arithmetic only (integers, fractions, numbers x + y*sqrt(3) with rational x, y);
Python standard library only; nothing is imported from the generator.  No floating-point
number takes part in a decision.  Exit code 0 and the line VERIFIED if every check passes.

Notation.  A label u of Alice with weight alpha gives the linear function of v

    D(v) = 5/4 - alpha - u/2 - v (u - 1/2).

A pair with parameter a has the labels +a, -a and weights with product (1 - a^2)/4;
the singletons 0, 1, -1 have the weights 1/2, 0, 0.  k(b) = (1 - b^2)/4.
H+(x) = 5/8 + sqrt3/4 - x^2/2 - x/2,   H-(x) = 5/8 - sqrt3/4 - x^2/2 + x/2.
The names eta, A3, A4, L3, L4, rho, d used here are epsilon, P, Q, P_0, Q_0, h, Delta in the paper.

What is checked, for every leaf of the trees (a tree halves its root box, so the leaves
cover the root box by construction):

 plain   (Lemma 21 (a), (b): the hypothesis of Lemma 18)
         for all labels i, j of Alice, all parameters in the box, all b in [0, 1]:
             D_i(b) D_j(-b) >= k(b)   and   D_i > 0 on [-1, 1].
         plain1: labels +-a, 0, 1, -1,   a in [0, 21/25] and [23/25, 1];
         plain2: labels +-a1, +-a2,      (a1, a2) in [0, 157/200] x ([0, 21/25] u [23/25, 1]).

 star    (Lemma 21 (c), (d): the hypotheses of Lemmas 19 and 20, reduced as in Section 9.3)
         a2 in [21/25, 23/25], eta in [0, 1]; weights H+(a2) - c eta for +a2 and
         (1 - a2^2)/(4 (H+(a2) - c eta)) for -a2.  With A3 = D_{+a2}(b), A4 = D_{-a2}(-b),
         M = min of D_i(b) over the labels other than +a2, N = min of D_j(-b) over the labels
         other than -a2, for all b in [0, 1]:   M, N > 0,   M N > k,   and
             (A3 A4 - k)(M N - k) + eta k (N - A4)(M - A3) > 0      for eta > 0.
         star1: other labels 0, 1, -1;   star2: other labels +-a1, a1 in [0, 51/100].

 both    (Lemma 21 (e))
         (a1, b1) in [51/100, 157/200]^2: weights of +-a1 and of +-b1 such that all cells
         w(u, v) + alpha(u) + gamma(v) with at least one of these labels are <= 5/4, when the
         second pairs have parameters in [21/25, 23/25] and weights at most H.

Usage:  python verify_d4_cert.py CERT.json [--selftest]
"""
import json
import sys
from fractions import Fraction as F
from math import isqrt

TU, CU = 1024, 4096
A_MAX, LO, HI, X0 = F(157, 200), F(21, 25), F(23, 25), F(51, 100)
SCALE = 1 << 60
R_LO = F(isqrt(3 * SCALE * SCALE), SCALE)              # R_LO < sqrt3 < R_HI
R_HI = R_LO + F(1, SCALE)
ONE4, HALF = F(1, 4), F(1, 2)


class Reject(Exception):
    pass


def need(cond, *info):
    if not cond:
        raise Reject(info)


def is_int(n):
    return type(n) is int


# ---------------------------------------------------------------- numbers x + y sqrt3
def positive(x, y):
    """exact test of x + y sqrt3 > 0"""
    if y == 0:
        return x > 0
    if x >= 0 and y > 0:
        return True
    if x <= 0 and y < 0:
        return False
    return x * x > 3 * y * y if x > 0 else 3 * y * y > x * x


def sqrt_up(x):
    """rational upper bound of sqrt(x), x >= 0"""
    n = x.numerator * SCALE * SCALE // x.denominator + 1
    r = F(isqrt(n) + 1, SCALE)
    assert r * r >= x
    return r


# polynomials in b with coefficients x + y sqrt3: pairs (X, Y) of lists of fractions
def padd(p, q):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]


def pmul(p, q):
    r = [F(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                r[i + j] += a * b
    return r


def add(p, q):
    return padd(p[0], q[0]), padd(p[1], q[1])


def scale(p, c):
    return [c * x for x in p[0]], [c * x for x in p[1]]


def mul(p, q):
    return padd(pmul(p[0], q[0]), [3 * x for x in pmul(p[1], q[1])]), padd(pmul(p[0], q[1]), pmul(p[1], q[0]))


def rat(*c):
    return [F(x) for x in c], [F(0)]


BINOM = [[1]]
for _n in range(1, 16):
    BINOM.append([1] + [BINOM[-1][i] + BINOM[-1][i + 1] for i in range(_n - 1)] + [1])


def bernstein(p, lo, hi, n):
    """Bernstein coefficients of the rational polynomial p on [lo, hi], degree n"""
    c = list(p) + [F(0)] * (n + 1 - len(p))
    for i in range(n):                                 # c(b) -> c(lo + x), Horner shifts
        for j in range(n - 1, i - 1, -1):
            c[j] += lo * c[j + 1]
    h = hi - lo; f = F(1)
    for i in range(n + 1):
        c[i] *= f; f *= h
    return [sum(c[i] * F(BINOM[j][i], BINOM[n][i]) for i in range(j + 1)) for j in range(n + 1)]


def halves(c):
    L, R, w = [], [], list(c)
    while w:
        L.append(w[0]); R.append(w[-1])
        w = [(w[i] + w[i + 1]) / 2 for i in range(len(w) - 1)]
    return L, R[::-1]


def poly_positive(p, lo, hi, *info):
    """proves p > 0 on [lo, hi] (closed), p = X + sqrt3 Y, by positive Bernstein coefficients"""
    n = max(len(p[0]), len(p[1])) - 1
    todo = [(bernstein(p[0], lo, hi, n), bernstein(p[1], lo, hi, n), 0)]
    while todo:
        x, y, d = todo.pop()
        if all(positive(a, b) for a, b in zip(x, y)):
            continue
        need(positive(x[0], y[0]) and positive(x[-1], y[-1]), 'not positive', *info)
        need(d < 24, 'subdivision limit', *info)
        xl, xr = halves(x); yl, yr = halves(y)
        todo += [(xl, yl, d + 1), (xr, yr, d + 1)]


# ---------------------------------------------------------------- linear functions of v
def forms_pair(p, q, t):
    """Lower bounds of D on a box: D is affine in the label u, so the two ends of the label
    interval suffice; weights are replaced by upper bounds (s <= sqrt(1 - p^2))."""
    s = sqrt_up(1 - p * p)
    out = []
    for al, sg in ((s * t / 2, 1), (s / (2 * t), -1)):
        for u in (sg * p, sg * q):
            out.append((F(5, 4) - al - u / 2, HALF - u))
    return out


SINGLE = [(F(5, 4) - al - u / 2, HALF - u) for u, al in ((F(0), HALF), (F(1), F(0)), (F(-1), F(0)))]


def quad_nonneg(c0, c1, c2):
    """c0 + c1 b + c2 b^2 >= 0 on [0, 1]"""
    if c0 < 0 or c0 + c1 + c2 < 0:
        return False
    if c2 > 0 and 0 < -c1 < 2 * c2:
        return 4 * c2 * c0 >= c1 * c1
    return True


def check_plain(forms, info):
    for f in forms:
        need(f[0] + f[1] > 0 and f[0] - f[1] > 0, 'plain: D not positive', info)
    for f in forms:
        for g in forms:
            need(quad_nonneg(f[0] * g[0] - ONE4, f[1] * g[0] - f[0] * g[1], ONE4 - f[1] * g[1]), 'plain: cell', info)


# ---------------------------------------------------------------- the refined criterion
def Hplus():
    return [F(5, 8), -HALF, -HALF], [ONE4]


def Hminus():
    return [F(5, 8), HALF, -HALF], [-ONE4]


def prune(forms, lo, hi):
    """drops a linear form that is >= another one on [lo, hi]; the minimum does not change"""
    keep = []
    for f in sorted(set(forms), key=lambda f: f[0] + f[1] * lo):
        if not any(g[0] + g[1] * lo <= f[0] + f[1] * lo and g[0] + g[1] * hi <= f[0] + f[1] * hi for g in keep):
            keep.append(f)
    return keep


def check_star(others, p, q, e1, e2, c, info):
    """others: forms (as functions of v) of the labels different from +-a2; a2 in [p, q]."""
    need(LO <= p < q <= HI and 0 <= e1 < e2 <= 1 and c >= 0, 'star: box', info)
    # H+ is decreasing on [0, 1], H- is decreasing on [1/2, 1]
    hp_q = F(5, 8) + R_LO / 4 - q * q / 2 - q / 2                 # <= H+(a2)
    hm_p = F(5, 8) - R_LO / 4 - p * p / 2 + p / 2                 # >= H-(a2)
    den = hp_q - c * e2
    need(den > 0, 'star: weight of +a2', info)
    rho = hm_p / den
    rho = F(-((-rho.numerator * (1 << 24)) // rho.denominator), 1 << 24)      # rounded up
    # weight of +a2 <= H+(a2);  weight of -a2 <= H-(a2) + rho c eta <= hm_p + rho c e2
    M = [(F(5, 4) - (hm_p + rho * c * e2) + p / 2, HALF + p)] + list(others)
    N = [(F(5, 8) - R_HI / 4 + p * p / 2, p - HALF)] + [(f[0], -f[1]) for f in others]
    k = rat(ONE4, 0, -ONE4)
    for lo, hi, near in ((F(0), p, False), (p, F(1), True)):
        d = rat(0) if near else rat(p * p / 2, -p, HALF)             # lower bound of (a2 - b)^2/2
        L3, L4 = add(Hminus(), d), add(Hplus(), d)
        G = add(mul(L3, L4), scale(k, -1))
        # G = d (5/4 - b^2 + d) + (b - sqrt3/2)^2 ((b + sqrt3/2)^2 - 1)/4 , used by hand for G >= 0
        lin = ([F(0), F(1)], [-HALF]); lin2 = ([F(0), F(1)], [HALF])
        g = scale(mul(mul(lin, lin), add(mul(lin2, lin2), rat(-1))), ONE4)
        Z = add(G, scale(add(mul(d, add(rat(F(5, 4), 0, -1), d)), g), -1))
        need(all(x == 0 for x in Z[0]) and all(x == 0 for x in Z[1]), 'identity for G', info)
        Ms, Ns = prune(M, lo, hi), prune(N, lo, hi)
        for f in Ms + Ns:
            need(f[0] + f[1] * lo > 0 and f[0] + f[1] * hi > 0, 'star: M or N not positive', info)
        for m in Ms:
            for n in Ns:
                m_, n_ = rat(*m), rat(*n)
                J = add(mul(m_, n_), scale(k, -1))
                poly_positive(J, lo, hi, 'MN > k', info)
                GJ = mul(G, J)
                for e in (e1, e2):
                    A = add(add(scale(L4, c), scale(L3, -rho * c)), rat(-rho * c * c * e))
                    B = mul(add(add(n_, scale(L4, -1)), rat(rho * c * e)), add(add(m_, scale(L3, -1)), rat(-c * e)))
                    Q = add(mul(A, J), mul(k, B))
                    poly_positive(add(GJ, scale(Q, e2)), lo, hi, 'determinant', info)


# ---------------------------------------------------------------- both parties in the bad region
def le_with_root(x, y0, y1):
    """x <= y0 + y1 sqrt3, exact"""
    return not positive(x - y0, -y1)


def check_both(p, q, x, y, t, r, info):
    w = lambda u, v: u * v + (u - v) / 2
    W = lambda us, vs: max(w(u, v) for u in us for v in vs)          # w is affine in u and in v
    sa, sb = sqrt_up(1 - p * p), sqrt_up(1 - x * x)
    ap, am = sa * t / 2, sa / (2 * t)                               # weights of +a1, -a1
    gm, gp = sb * r / 2, sb / (2 * r)                               # weights of -b1, +b1
    for lo, hi, big, small in ((p, q, ap, am), (x, y, gm, gp)):
        dd = (LO - hi) ** 2 / 2
        hp = F(5, 8) - hi * hi / 2 - hi / 2
        need(le_with_root(big, hp + dd, ONE4), 'both: limit 1', info)
        need(le_with_root(big, hp + (lo + LO) ** 2 / 2, ONE4 - HALF), 'both: limit 2', info)
        for z in (lo, hi):
            need(le_with_root(small, F(5, 8) - z * z / 2 + z / 2 + dd, -ONE4), 'both: limit 3', info)
    A, B = (p, q), (x, y); mA, mB = (-p, -q), (-x, -y)
    for us, vs, s in ((A, B, ap + gp), (A, mB, ap + gm), (mA, B, am + gp), (mA, mB, am + gm)):
        need(W(us, vs) + s <= F(5, 4), 'both: cell', info)


# ---------------------------------------------------------------- trees
def walk(tree, box, leaf):
    n = 0
    stack = [(tree, tuple(box))]
    while stack:
        t, b = stack.pop()
        need(type(t) is list and t and is_int(t[0]), 'malformed tree')
        if t[0] < 0:
            ax = -1 - t[0]
            need(len(t) == 3 and 0 <= ax < len(b), 'malformed node')
            p, q = b[ax]; m = (p + q) / 2
            stack.append((t[1], b[:ax] + ((p, m),) + b[ax + 1:]))
            stack.append((t[2], b[:ax] + ((m, q),) + b[ax + 1:]))
        else:
            need(all(is_int(v) for v in t), 'malformed leaf')
            leaf(t, b); n += 1
    return n


def mult(v, unit=TU):
    need(v > 0, 'multiplier must be positive')
    return F(v, unit)


def verify(cert, log=print):
    # constants used by hand in the proof
    need(A_MAX ** 2 + ONE4 > R_HI / 2, 'A_MAX must exceed the constant of Theorem 13 (c)')
    need((2 * LO) ** 2 > R_HI, 'cells (a2, -b2)')
    need(LO > 1 - R_LO / 2, 'g >= 0 on [21/25, 23/25]')
    need(R_LO ** 2 < 3 < R_HI ** 2, 'sqrt3')
    n = {}

    def l_plain1(t, b):
        need(len(t) == 1, 'leaf'); check_plain(forms_pair(*b[0], mult(t[0])) + SINGLE, b)

    def l_plain2(t, b):
        need(len(t) == 2, 'leaf'); check_plain(forms_pair(*b[0], mult(t[0])) + forms_pair(*b[1], mult(t[1])), b)

    def l_star1(t, b):
        need(len(t) == 1, 'leaf'); check_star(SINGLE, *b[0], *b[1], F(t[0], CU), b)

    def l_star2(t, b):
        need(len(t) == 2, 'leaf'); check_star(forms_pair(*b[0], mult(t[0])), *b[1], *b[2], F(t[1], CU), b)

    def l_both(t, b):
        need(len(t) == 2, 'leaf'); check_both(*b[0], *b[1], mult(t[0]), mult(t[1]), b)

    zero, one = F(0), F(1)
    for name, tree, box, leaf in (
            ('plain1, a <= 21/25', cert['plain1'][0], [(zero, LO)], l_plain1),
            ('plain1, a >= 23/25', cert['plain1'][1], [(HI, one)], l_plain1),
            ('star1', cert['star1'], [(LO, HI), (zero, one)], l_star1),
            ('star2', cert['star2'], [(zero, X0), (LO, HI), (zero, one)], l_star2),
            ('both', cert['both'], [(X0, A_MAX), (X0, A_MAX)], l_both),
            ('plain2, a2 >= 23/25', cert['plain2b'], [(zero, A_MAX), (HI, one)], l_plain2),
            ('plain2, a2 <= 21/25', cert['plain2a'], [(zero, A_MAX), (zero, LO)], l_plain2)):
        n[name] = walk(tree, box, leaf)
        log(f'  {name:22s} {n[name]:6d} boxes  ok')
    return n


def main():
    with open(sys.argv[1]) as f:
        cert = json.load(f)
    if '--selftest' in sys.argv:
        import copy
        import random
        rng = random.Random(1); bad = tot = 0

        def leaves(t):
            return [t] if t[0] >= 0 else leaves(t[1]) + leaves(t[2])
        for name in ('star1', 'star2', 'both', 'plain2a', 'plain2b'):
            for f in (1.25, 0.8, -1):
                c2 = copy.deepcopy(cert); L = rng.choice([t for t in leaves(c2[name]) if t[0]])      # not a number that is 0 already
                L[0] = int(L[0] * f) if f > 0 else 0
                if name.startswith('star') and f > 0:
                    L[-1] = int(L[-1] * f * f * f) + (400 if f > 1 else 0)
                tot += 1
                try:
                    verify(c2, lambda *a: None)
                    print('  accepted:', name, f, L)
                except Reject as e:
                    bad += 1
        print(f'selftest: {bad} of {tot} altered certificates rejected')
        sys.exit(0 if bad == tot else 1)
    try:
        verify(cert)
    except Reject as e:
        print('REJECTED', e); sys.exit(1)
    print('VERIFIED')


if __name__ == '__main__':
    main()
