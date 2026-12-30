"""Best open chains with m vertices (ends c0 = 1, cm = 0; Sections 7 and 11 of the paper) in floating point, polished with Newton's method:
value, parameters, vector.  Used by gen_u3.py and write_contact.py; not part of the proof.

Usage:  python chain.py        prints value and parameters for m = 11, 12, 13, and the vector for m = 12.  Needs numpy and scipy."""
import numpy as np
from scipy.optimize import minimize

def T(c, c0=1., cm=0.):
    m = len(c) + 1; g = np.concatenate(([c0], c, [cm])); M = np.zeros((m, m))
    for r in range(1, m + 1):
        M[r-1, r-1] = g[r-1]*g[r] + .5*(g[r-1]-g[r]) - 1 + .5*(r == 1 and c0 == 0) + .5*(r == m and cm == 0)
    for r in range(1, m):
        M[r-1, r] = M[r, r-1] = .5*np.sqrt(max(0, 1-g[r]**2))
    return M

def fg(x, c0=1., cm=0.):
    c = np.cos(x); s = np.sin(x); m = len(c)+1
    w, V = np.linalg.eigh(T(c, c0, cm)); y = V[:, -1]; g = np.concatenate(([c0], c, [cm]))
    grad = np.empty(m-1)
    for r in range(1, m):
        dc = y[r-1]**2*(g[r-1]-.5) + y[r]**2*(g[r+1]+.5)
        grad[r-1] = -s[r-1]*dc + y[r-1]*y[r]*np.sign(s[r-1])*c[r-1]
    return -w[-1], -grad

def best(m, tries=60, seed=12):
    rng = np.random.default_rng(seed); b = -9
    for k in range(tries):
        x0 = np.arccos(np.clip(.87 + .06*rng.standard_normal(m-1), -.99, .99))
        r = minimize(fg, x0, jac=True, method='L-BFGS-B', bounds=[(1e-6, np.pi-1e-6)]*(m-1), options=dict(maxiter=5000, ftol=1e-17, gtol=1e-13))
        if -r.fun > b: b, x = -r.fun, r.x
    for _ in range(6):                                          # Newton, with differences of the exact gradient
        g = fg(x)[1]; h = 1e-5; n = len(x)
        J = np.array([(fg(x + h*np.eye(n)[i])[1] - fg(x - h*np.eye(n)[i])[1]) / (2*h) for i in range(n)])
        x = x - np.linalg.solve((J + J.T)/2, g)
    w, V = np.linalg.eigh(T(np.cos(x))); y = V[:, -1]
    return w[-1], np.cos(x), y*np.sign(y[0]), np.linalg.eigvalsh((J + J.T)/2)

if __name__ == '__main__':
    np.set_printoptions(precision=9, suppress=True, linewidth=150)
    for m in (11, 12, 13):
        v, c, y, hess = best(m)
        print(m, f'{v - .25:+.12e}', c, 'gradient', abs(fg(np.arccos(c))[1]).max(), 'hessian', hess[[0, -1]])
        if m == 12: print('  y', y)
