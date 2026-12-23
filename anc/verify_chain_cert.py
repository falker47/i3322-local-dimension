"""VERIFIER of the certificate for open chains, in exact integer and rational arithmetic.

Standard library only; shares no code with the generator of the certificate.

CLAIM (Lemma 12 of the paper).  Let eta = 1/4 - 1/10000.  For every m <= 11, all end labels c_0, c_m in {1, 0, -1} and all
c_1, ..., c_{m-1} in [-1, 1], the symmetric tridiagonal m x m matrix T with

    T_rr     = c_{r-1} c_r + (c_{r-1} - c_r)/2 - 1   (+ 1/2 if r = 1 and c_0 = 0)   (+ 1/2 if r = m and c_m = 0),
    T_r,r+1  = sqrt(1 - c_r^2)/2

satisfies T <= eta (all eigenvalues at most eta).

METHOD.  Put delta_1 = eta - T_11 and delta_{r+1} = eta - T_{r+1,r+1} - (1 - c_r^2)/(4 delta_r).
If delta_1, ..., delta_{m-1} > 0 and delta_m >= 0 then T <= eta.  Write
    d(c, c') = c c' + (c - c')/2 - 1.
For each c_0 and each r = 1..10 the certificate gives integers L_r[k] > 0, k = 0..K; ell_r is the
piecewise linear function with ell_r(g_k) = L_r[k]/D at the grid points g_k = -1 + 2k/K.  Checks:
  (1) every L_r[k] is positive;
  (2) L_1[k]/D <= eta - d(c_0, g_k) - [c_0 = 0]/2 for every k
      (the right side is affine in the label, hence delta_1 >= ell_1(c_1) on [-1, 1]);
  (3) for r = 1..9, every k and every c in [-1, 1]:
          eta - d(c, g_k) - (1 - c^2)/(4 ell_r(c)) >= L_{r+1}[k]/D
      (the left side is affine in g_k, hence delta_r >= ell_r(c_r) implies delta_{r+1} >= ell_{r+1}(c_{r+1}));
  (4) for r = 1..10, every c' in {1, 0, -1} and every c in [-1, 1]:
          eta - d(c, c') - [c' = 0]/2 - (1 - c^2)/(4 ell_r(c)) >= 0
      (the last pivot of a chain with r + 1 vertices is non-negative);
  (5) chains with one vertex: d(c_0, c_1) + [c_0 = 0]/2 + [c_1 = 0]/2 <= eta for the nine pairs of ends.
On a grid interval c = (N + 2x)/K, 0 <= x <= 1, the inequalities in (3) and (4), multiplied by a
positive integer, read q0 + q1 x + q2 x^2 >= 0 with integer q0, q1, q2; this is decided exactly.

Usage: python verify_chain_cert.py chains_n11.json
"""
import json, sys
from fractions import Fraction as Fr

ETA = Fr(1, 4) - Fr(1, 10000)
LEVELS = 10                    # chains with up to LEVELS + 1 = 11 vertices
ENDS = (1, 0, -1)
GRID, DEN = 128, 2 ** 32       # K and the denominator, as stated in the paper


def nonneg_on_unit_interval(q0, q1, q2):
    """q0 + q1 x + q2 x^2 >= 0 for all x in [0, 1]."""
    if q0 < 0 or q0 + q1 + q2 < 0:
        return False
    if q2 > 0 and 0 < -q1 < 2 * q2:            # the minimum is at x = -q1/(2 q2), inside (0, 1)
        return 4 * q0 * q2 >= q1 * q1
    return True


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python verify_chain_cert.py CERTIFICATE.json")
    with open(sys.argv[1]) as f:
        doc = json.load(f)
    K, D = doc['K'], doc['denominator']
    if (type(K), type(D), K, D) != (int, int, GRID, DEN):
        sys.exit(f"NOT VERIFIED: the certificate must have K = {GRID} and denominator {DEN}")
    en, ed = ETA.numerator, ETA.denominator
    ok = Fr(doc['eta']) == ETA
    if not ok:
        print(f"FAIL: the certificate is for eta = {doc['eta']}, not for {ETA}")

    def holds_for_all_c(L, Np, lp):
        """eta - d(c, Np/K) - (1 - c^2)/(4 ell(c)) >= lp/D for all c in [-1, 1]; ell interpolates L/D.

        On the grid interval number j put N = 2j - K, c = (N + 2x)/K with 0 <= x <= 1, and
        ell(c) = (L[j] + x dL)/D with dL = L[j+1] - L[j].  The integers G and E below are such that
            eta - d(c, Np/K) - lp/D = (G - (N + 2x) E) / (2 K^2 D ed),        ed = denominator of eta.
        Multiplying the inequality by 4 ell(c) > 0 and then by 2 K^2 D^2 ed gives
            4 (L[j] + x dL) (G - (N + 2x) E) - 2 D^2 ed (K^2 - (N + 2x)^2) >= 0,
        a polynomial q0 + q1 x + q2 x^2 with integer coefficients.
        """
        G = 2 * K * K * D * (en + ed) - 2 * K * K * ed * lp + K * Np * D * ed
        E = (2 * Np + K) * D * ed
        for j in range(K):
            N = 2 * j - K
            l0 = L[j]; dL = L[j + 1] - l0
            base = G - N * E
            q0 = 4 * l0 * base - 2 * D * D * ed * (K * K - N * N)
            q1 = 4 * dL * base - 8 * l0 * E + 8 * D * D * ed * N
            q2 = -8 * dL * E + 8 * D * D * ed
            if not nonneg_on_unit_interval(q0, q1, q2):
                return False
        return True

    count = dict(positive=0, first=0, step=0, last=0, single=0)
    smallest = None
    for c0 in ENDS:
        levels = doc['bounds'][str(c0)]
        if len(levels) != LEVELS or any(len(L) != K + 1 or not all(type(x) is int for x in L) for L in levels):
            print(f"FAIL: wrong shape of the bounds for c_0 = {c0}"); ok = False; continue
        for r, L in enumerate(levels, start=1):
            if min(L) <= 0:                                                            # (1)
                print(f"FAIL: non-positive bound, c_0 = {c0}, level {r}"); ok = False; continue
            count['positive'] += K + 1
            smallest = min(L) if smallest is None else min(smallest, min(L))
            if r == 1:                                                                 # (2)
                for k in range(K + 1):
                    g = Fr(2 * k - K, K)
                    if not Fr(L[k], D) <= ETA - (c0 * g + (c0 - g) / 2 - 1) - Fr(c0 == 0, 2):
                        print(f"FAIL: first pivot, c_0 = {c0}, grid point {k}"); ok = False
                    count['first'] += 1
            if r < LEVELS:                                                             # (3)
                nxt = levels[r]
                for k in range(K + 1):
                    if not holds_for_all_c(L, 2 * k - K, nxt[k]):
                        print(f"FAIL: step {r} -> {r + 1}, c_0 = {c0}, grid point {k}"); ok = False
                    count['step'] += K
            for cm in ENDS:                                                            # (4)
                if not holds_for_all_c(L, cm * K, D // 2 if cm == 0 else 0):
                    print(f"FAIL: last pivot, c_0 = {c0}, {r + 1} vertices, c_m = {cm}"); ok = False
                count['last'] += K
        for c1 in ENDS:                                                                # (5)
            if not Fr(c0 * c1) + Fr(c0 - c1, 2) - 1 + Fr(c0 == 0, 2) + Fr(c1 == 0, 2) <= ETA:
                print(f"FAIL: single vertex, ends ({c0}, {c1})"); ok = False
            count['single'] += 1

    print(f"eta = {ETA} = 1/4 - {Fr(1, 4) - ETA}; grid of {K} intervals, denominator {D}")
    print(f"checks: {count['positive']} bounds positive, {count['first']} first pivots, "
          f"{count['step']} quadratic inequalities for the steps, {count['last']} for the last pivots, "
          f"{count['single']} chains with one vertex")
    if smallest is not None:
        print(f"smallest bound on a pivot: {smallest / D:.3e}")
    if ok:
        print(f"VERIFIED: Lemma 12 holds: T <= {ETA} = 1/4 - {Fr(1, 4) - ETA} for every open chain with at most {LEVELS + 1} vertices and end labels in {{1, 0, -1}}.")
        sys.exit(0)
    print("NOT VERIFIED"); sys.exit(1)


if __name__ == '__main__':
    main()
