"""GENERATOR of the certificate for open chains (floating point; nothing in the proof depends on it).

For each end label c_0 in {1, 0, -1} it computes lower bounds L_r on the pivots delta_r of eta - T
(notation of verify_chain_cert.py) as functions of the label c_r, on a grid of K intervals:
    L_1(c')     = eta - d(c_0, c') - [c_0 = 0]/2,
    L_{r+1}(c') = min over c in [-1, 1] of  eta - d(c, c') - (1 - c^2)/(4 ell_r(c)),
where ell_r is the piecewise linear interpolation of L_r.  The minimum is taken over SUB points
per grid interval; the result is lowered by EPS and rounded down to a multiple of 1/D.
Whether the numbers are good enough is decided by the verifier, not here.

Usage: python gen_chain_cert.py OUT.json
"""
import json, sys
import numpy as np

ETA_NUM, ETA_DEN = 2499, 10000          # eta = 1/4 - 1/10000
K, D = 128, 2 ** 32
LEVELS = 10                             # chains with up to 11 vertices
SUB, EPS = 256, 1e-6


def d(c, cp):
    return c * cp + (c - cp) / 2 - 1


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python gen_chain_cert.py OUT.json")
    eta = ETA_NUM / ETA_DEN
    grid = np.linspace(-1, 1, K + 1)
    fine = np.linspace(-1, 1, K * SUB + 1)
    round_down = lambda x: np.floor((x - EPS) * D)
    bounds = {}
    for c0 in (1, 0, -1):
        L = round_down(eta - d(c0, grid) - 0.5 * (c0 == 0))
        levels = []
        for r in range(1, LEVELS + 1):
            if L.min() <= 0:
                sys.exit(f"no certificate: non-positive pivot bound at level {r}, c_0 = {c0}")
            levels.append([int(x) for x in L])
            penalty = (1 - fine ** 2) / (4 * np.interp(fine, grid, L / D))
            last = min((eta - d(fine, g) - 0.5 * (g == 0) - penalty).min() for g in (1, 0, -1))
            print(f"c_0 = {c0:+d}, level {r:2d}: smallest pivot bound {L.min() / D:.3e}, "
                  f"smallest last pivot of a chain with {r + 1:2d} vertices {last:+.3e}")
            if last < EPS:
                sys.exit("no certificate: a last pivot is not positive")
            L = round_down(np.array([(eta - d(fine, g) - penalty).min() for g in grid]))
        bounds[str(c0)] = levels
    doc = dict(statement=f"Open chains with at most {LEVELS + 1} vertices: T <= eta for all labels; "
                         "bounds[c_0][r-1][k]/denominator is a lower bound on the pivot delta_r at the label "
                         "c_r = -1 + 2k/K (see verify_chain_cert.py)",
               eta=f"{ETA_NUM}/{ETA_DEN}", K=K, denominator=D, bounds=bounds)
    with open(sys.argv[1], 'w') as f:
        json.dump(doc, f, separators=(',', ':'))
    print("wrote", sys.argv[1])


if __name__ == '__main__':
    main()
