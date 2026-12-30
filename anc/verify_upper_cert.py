"""VERIFIER (exact rational arithmetic, Python standard library only).

Independent of gen_upper_cert.py: imports nothing from it and uses no floats in
any decision.  It checks the certificate of Lemma 7 of the paper (the
"statement" field of the certificate file calls it Lemma D):

For every (a, b) in [0,1]^2 there are t, r > 0 such that, with
s_a = sqrt(1-a^2), s_b = sqrt(1-b^2),

  rows:  (a, s_a t/2), (-a, s_a/(2t)), (1, 0), (-1, 0), (0, 1/2)
  cols:  (b, s_b r/2), (-b, s_b/(2r)), (1, 0), (-1, 0), (0, 1/2)

every pair ((u, alpha), (v, gamma)) satisfies  u v + (u - v)/2 + alpha + gamma <= 5/4.
The program requires every bound it computes to be strictly below 5/4 (Proposition 8 uses this).

What is checked
 1. Tiling: the boxes are dyadic sub-squares of [0,1]^2, pairwise non-overlapping
    (no box equals or is contained in another), with total area exactly 1.
    Closed non-overlapping dyadic squares of total area 1 cover [0,1]^2.
 2. Per box [a0,a1] x [b0,b1], every cell value is bounded from above by
       max over the 4 corners of  w(u,v) = u v + (u - v)/2     (*)
       + rational upper bounds of alpha and gamma on the box,
    and the bound is compared with 5/4 as exact fractions.
    (*) is the exact maximum because u is one of a, -a, const and v one of
    b, -b, const, so w is affine in a for fixed b and affine in b for fixed a.
    Square roots are enclosed by integer square roots (isqrt), s_a <= sqrt(1-a0^2).
    type C boxes: t, r are the rational constants stored in the certificate.
    type S boxes: t = r = sqrt(1+z^2) - z with z = (a-b)/(s_a+s_b).  The two
       cells (a,b) and (-a,-b) then both equal
           V(a,b) = a b + sqrt((s_a+s_b)^2 + (a-b)^2)/2,
       and V <= 5/4 on [0,1]^2 by Lemma 6 of the paper (an identity,
       proved by hand; it is tight at a = b = sqrt(3)/2 and therefore cannot be
       closed by interval arithmetic).  The verifier checks the other 23 cells,
       with t <= sqrt(1+zlo^2) - zlo and 1/t <= sqrt(1+zhi^2) + zhi, where
       [zlo, zhi] encloses z on the box, and checks s_a + s_b > 0 on the box.

Exit code 0 and the line "VERIFIED" only if every check passes.

Usage:  python verify_upper_cert.py upper_bound_d3.json
"""
import json
import sys
from fractions import Fraction as Fr
from math import isqrt

BOUND = Fr(5, 4)
PREC = 10 ** 30


def sqrt_lo(q):
    """Fraction lo <= sqrt(q) for a Fraction q >= 0 (isqrt raises ValueError if q < 0)."""
    n, d = q.numerator, q.denominator
    return Fr(isqrt(n * d * PREC * PREC), d * PREC)          # sqrt(n/d) = sqrt(n*d)/d


def sqrt_hi(q):
    """Fraction hi >= sqrt(q) for a Fraction q >= 0."""
    lo = sqrt_lo(q)
    return lo if lo * lo == q else lo + Fr(1, q.denominator * PREC)


def w(u, v):
    return u * v + (u - v) / 2


# label of a row/column as a function of the box coordinate
LABELS = [('var', 1), ('var', -1), ('const', Fr(1)), ('const', Fr(-1)), ('const', Fr(0))]
SCALAR_WEIGHT = [Fr(0), Fr(0), Fr(1, 2)]


def label_value(lab, x):
    kind, c = lab
    return c * x if kind == 'var' else c


def check_box(a0, a1, b0, b1, alpha, gamma, skip):
    """alpha, gamma: 5 rational upper bounds each.  Returns the largest (bound - 5/4)."""
    worst = None
    for i, lu in enumerate(LABELS):
        for j, lv in enumerate(LABELS):
            if (i, j) in skip:
                continue
            cmax = max(w(label_value(lu, a), label_value(lv, b)) for a in (a0, a1) for b in (b0, b1))
            val = cmax + alpha[i] + gamma[j] - BOUND
            if worst is None or val > worst:
                worst = val
    return worst


def as_int(v):
    """Certificate entries must be JSON integers: nothing is coerced."""
    if type(v) is not int:
        raise ValueError(f"non-integer certificate entry {v!r}")
    return v


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python verify_upper_cert.py CERTIFICATE.json")
    with open(sys.argv[1]) as f:
        cert = json.load(f)
    tden = as_int(cert['t_denominator'])
    if tden <= 0:
        raise ValueError('non-positive denominator')
    boxes = cert['boxes']
    ok = True

    # ---- 1. tiling
    keys = set()
    area = Fr(0)
    for bx in boxes:
        lev, i, j = as_int(bx[0]), as_int(bx[1]), as_int(bx[2])
        if lev < 0 or not (0 <= i < (1 << lev)) or not (0 <= j < (1 << lev)):
            print("FAIL: box outside the unit square", bx); ok = False
        if (lev, i, j) in keys:
            print("FAIL: duplicate box", bx); ok = False
        keys.add((lev, i, j))
        area += Fr(1, 4 ** lev)
    for (lev, i, j) in keys:
        l, x, y = lev, i, j
        while l > 0:
            l, x, y = l - 1, x >> 1, y >> 1
            if (l, x, y) in keys:
                print("FAIL: overlapping boxes", (lev, i, j), (l, x, y)); ok = False
    if area != 1:
        print("FAIL: total area is", area); ok = False

    # ---- 2. inequalities
    count = {'C': 0, 'S': 0}
    worst = {}
    for bx in boxes:
        lev, i, j, typ = as_int(bx[0]), as_int(bx[1]), as_int(bx[2]), bx[3]
        h = Fr(1, 1 << lev)
        a0, a1, b0, b1 = i * h, (i + 1) * h, j * h, (j + 1) * h
        Sa = sqrt_hi(1 - a0 * a0)                # s_a <= Sa on the box (s decreasing on [0,1])
        Sb = sqrt_hi(1 - b0 * b0)
        if typ == 'C':
            t, r = Fr(as_int(bx[4]), tden), Fr(as_int(bx[5]), tden)
            if t <= 0 or r <= 0:
                print("FAIL: non-positive multiplier", bx); ok = False; continue
            alpha = [Sa * t / 2, Sa / (2 * t)] + SCALAR_WEIGHT
            gamma = [Sb * r / 2, Sb / (2 * r)] + SCALAR_WEIGHT
            skip = ()
        elif typ == 'S':
            S_lo = sqrt_lo(1 - a1 * a1) + sqrt_lo(1 - b1 * b1)
            S_hi = Sa + Sb
            if S_lo <= 0:
                print("FAIL: s_a + s_b not bounded away from 0 on S box", bx); ok = False; continue
            d_lo, d_hi = a0 - b1, a1 - b0
            z_hi = d_hi / S_lo if d_hi >= 0 else d_hi / S_hi
            z_lo = d_lo / S_lo if d_lo <= 0 else d_lo / S_hi
            t_hi = sqrt_hi(1 + z_lo * z_lo) - z_lo      # t = sqrt(1+z^2) - z is decreasing in z
            i_hi = sqrt_hi(1 + z_hi * z_hi) + z_hi      # 1/t = sqrt(1+z^2) + z is increasing in z
            alpha = [Sa * t_hi / 2, Sa * i_hi / 2] + SCALAR_WEIGHT
            gamma = [Sb * t_hi / 2, Sb * i_hi / 2] + SCALAR_WEIGHT
            skip = ((0, 0), (1, 1))                     # the cells (a,b) and (-a,-b): Lemma 6
        else:
            print("FAIL: unknown box type", bx); ok = False; continue
        val = check_box(a0, a1, b0, b1, alpha, gamma, skip)
        count[typ] += 1
        worst[typ] = max(worst.get(typ, val), val)
        if val >= 0:
            print("FAIL: inequality violated on box", bx, "excess", float(val)); ok = False

    print(f"boxes: {len(boxes)} (type C: {count['C']}, type S: {count['S']}); total area = {area}")
    if 'C' in worst:
        print(f"type C: largest (upper bound - 5/4) = {float(worst['C']):.3e}  (must be < 0)")
    if 'S' in worst:
        print(f"type S: largest (upper bound - 5/4) over the 23 checked cells = {float(worst['S']):.3e}  (must be < 0)")
    if ok:
        print("VERIFIED: Lemma 7 holds on [0,1]^2 (given Lemma 6 for the two diagonal cells of type S boxes).")
        sys.exit(0)
    print("NOT VERIFIED")
    sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except (KeyError, IndexError, TypeError, ValueError, OSError) as e:      # malformed certificate
        print(f"NOT VERIFIED: malformed certificate ({type(e).__name__}: {e})")
        sys.exit(1)
