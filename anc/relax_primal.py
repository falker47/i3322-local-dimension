"""Exploration (floating point, NOT a certificate).

Maximises the Cauchy-Schwarz functional of the proof,

  Phi(p) = sum p_ij w_ij + sum over pairs s sqrt(R_+ R_-) + sum over singletons (1-|u|) R/2 + (same for Bob),

jointly over the probability matrix p and the parameters of the pairs, for
m pairs per party plus a chosen list of singleton labels.

Usage: python relax_primal.py m runs [seed] [singletons_A] [singletons_B]
  singleton lists are comma separated labels from {1,-1,0}, or "none";
  default "1,-1,0" for both parties (every singleton type available).

  python relax_primal.py 1 60               one angle per party: 5/4 (Lemma 7 of the paper)
  python relax_primal.py 2 300 0 none none  two pairs per party, local dimension 4 x 4: about 1.25048
  python relax_primal.py 2 300 0 0 none     the same plus one label-0 singleton for Alice (5 x 4): about 1.25085
The search is a multistart local optimisation: only a few per cent of the runs
reach the best value, so use some hundreds of runs.
"""
import sys
import numpy as np
from scipy.optimize import minimize


def labels(arg):
    return np.array([] if arg == 'none' else [float(x) for x in arg.split(',')])


def unpack(z, m, sA, sB):
    a = np.cos(z[:m]); b = np.cos(z[m:2*m])          # pair parameters (the sign only swaps the two rows)
    q = z[2*m:].reshape(2*m + len(sA), 2*m + len(sB))
    p = np.exp(q - q.max()); p /= p.sum()
    return a, b, p


def phi(z, m, sA, sB):
    a, b, p = unpack(z, m, sA, sB)
    u = np.concatenate([a, -a, sA]); v = np.concatenate([b, -b, sB])
    w = np.outer(u, v) + (u[:, None] - v[None, :]) / 2
    R = p.sum(1); C = p.sum(0)
    val = (p * w).sum()
    sa = np.sqrt(np.clip(1 - a*a, 0, None)); sb = np.sqrt(np.clip(1 - b*b, 0, None))
    for k in range(m):
        val += sa[k] * np.sqrt(R[k] * R[m+k]) + sb[k] * np.sqrt(C[k] * C[m+k])
    val += ((1 - np.abs(sA)) * R[2*m:]).sum() / 2 + ((1 - np.abs(sB)) * C[2*m:]).sum() / 2
    return val


if __name__ == '__main__':
    m, nrun = int(sys.argv[1]), int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    sA = labels(sys.argv[4] if len(sys.argv) > 4 else '1,-1,0')
    sB = labels(sys.argv[5] if len(sys.argv) > 5 else '1,-1,0')
    rng = np.random.default_rng(seed)
    nz = 2*m + (2*m + len(sA)) * (2*m + len(sB))
    best = (-1, None)
    vals = []
    for run in range(nrun):
        z0 = np.concatenate([rng.uniform(0, np.pi/2, 2*m), 3 * rng.normal(size=nz - 2*m)])
        r = minimize(lambda z: -phi(z, m, sA, sB), z0, method='L-BFGS-B',
                     options=dict(maxiter=20000, maxfun=2000000, ftol=1e-15, gtol=1e-10))
        vals.append(-r.fun)
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    vals = np.array(vals)
    a, b, p = unpack(best[1], m, sA, sB)
    np.set_printoptions(precision=5, suppress=True, linewidth=200)
    print(f"m={m} singletons A={sA.tolist()} B={sB.tolist()} runs={nrun}: best Phi = {best[0]:.10f}; "
          f"runs above 5/4 + 1e-7: {(vals > 1.25 + 1e-7).sum()}; quantiles(Phi): {np.quantile(vals, [0, .5, .9, 1])}")
    print("pair parameters (signed): a =", a, " b =", b)
    print("p (rows: a.., -a.., singletons of A; columns: b.., -b.., singletons of B):\n", p)
