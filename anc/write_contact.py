"""From the floating-point numbers of ipm.py to contact_family.json, the file of Lemma 40 of the paper (integers in units 1e-10; the chain in units 1e-40).

Usage:  python write_contact.py OUT.json uw_H.json        gives the numbers of contact_family.json.  Not part of the proof.  Needs numpy, scipy and mpmath."""
import json, sys
from mpmath import mp, mpf, sqrt, matrix, lu_solve
mp.dps = 60; UNIT, FINE = 10**10, 10**40
d = json.load(open(sys.argv[2]))
def chain():
    from chain import best
    v, c, y, _ = best(12, tries=25); x = matrix([mpf(float(t)) for t in (*c, *y, 1 + v)])
    def F(x):
        c, y, e = [mpf(1), *x[:11], mpf(0)], [mpf(0), *x[11:23], mpf(0)], x[23]; s = [mpf(0)] + [sqrt(1 - t*t) for t in c[1:12]] + [mpf(0)]
        out = [(e - c[r-1]*c[r] - (c[r-1] - c[r])/2 - (mpf(1)/2 if r == 12 else 0))*y[r] - (s[r-1]*y[r-1] + s[r]*y[r+1])/2 for r in range(1, 13)]
        out += [s[r]*(y[r]**2*(c[r-1] - mpf(1)/2) + y[r+1]**2*(c[r+1] + mpf(1)/2)) - y[r]*y[r+1]*c[r] for r in range(1, 12)]; return matrix(out + [sum(t*t for t in y) - 1])
    for _ in range(7):
        f = F(x); h = mpf(10)**-25; J = matrix(24, 24)
        for j in range(24):
            t = x.copy(); t[j] += h; g = F(t)
            for i in range(24): J[i, j] = (g[i] - f[i])/h
        x -= lu_solve(J, f)
    print('residual', mp.nstr(max(abs(t) for t in F(x)), 5), 'v - 1/4 =', mp.nstr(x[23] - 1.25, 30)); return [int(mp.nint(t*FINE)) for t in x]
x = chain(); c, y, e = x[:11], x[11:23], x[23]
zc, bc = {f'z{i}': c[2*i-1]/FINE for i in range(1, 6)}, {f'b{i}': c[2*i]/FINE for i in range(6)}
def name(t, reg):
    for q, w in (zc if reg in ('end', 'main') else bc).items():
        if abs(t - w) < 1e-9: return q
    return round(t*UNIT)
out = dict(chain=dict(c=[str(t) for t in c], y=[str(t) for t in y], e=str(e)), gamma=round(d['x']['ga']*UNIT), cap={'end': round(d['x']['ce']*UNIT), 'main': round(d['x']['cm']*UNIT)}, N=[round(d['x'][f'N{i}']*UNIT) for i in range(1, 6)], NB=round(d['x']['NB']*UNIT), XM=round(d['x']['XM']*UNIT))
FUN = {'end': 'f r a o', 'main': 'f r a o', 'plain': 'p l h', 'third': 'rho t1 t2', 'low': 'u'}
for reg, names in FUN.items():
    nodes = [name(t, reg) for t in d['nodes'][reg]]; tab = dict(nodes=nodes)
    for q in names.split():
        V, S = [round(t*UNIT) for t in d['x'][f'{reg}.{q}']], [round(t*UNIT) for t in d['x'][f"{reg}.{q}'"]]
        for j, node in enumerate(nodes):                                      # what the chain determines is not in the file
            if isinstance(node, str):
                i = int(node[1])
                if q in ('f', 'r', 'a'): V[j] = None
                if q == 'f' or q == 'a' and i < 5: S[j] = None
                if q == 'p': V[j] = S[j] = None
                if q in ('t1', 't2'): V[j] = None
        tab[q], tab[q + "'"] = V, S
    out[reg] = tab
json.dump(out, open(sys.argv[1], 'w'), indent=1); print('written', sys.argv[1])
