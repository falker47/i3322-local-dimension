"""GENERATOR of the numbers of contact_family.json: an interior point method for the problem of gen_u3.py, whose first lines describe it.  Not part of the proof.

The contact values are eliminated (x = X(u)), all iterates satisfy the conditions, and the Newton matrix is dense and small (one row for each unknown), so memory
is no problem.

Usage:  python ipm.py OUT.json START.json [ROUNDS]        with the nodes in the environment, see gen_u3.py.  Its result is uw_H.json.  Needs numpy, scipy and casadi."""
import json, sys, time
import numpy as np, casadi as ca, scipy.sparse as sp, scipy.linalg as sl
import gen_u3 as G
from gen_u3 import where, unit, lo, hi, n, NODES, E, zc, bc, Az, Bb, Y
T0 = time.time()
at = lambda reg, q, node: int(where[reg, q][int(np.argmin(abs(NODES[reg] - node)))]); com = lambda q: int(where[q][0])
def elimination():
    """casadi: full vector x -> the values of the dependent entries as functions of the free ones; index lists"""
    x = ca.SX.sym('x', n); dep, val = [], []; put = lambda i, w: (dep.append(i), val.append(w)); ga = x[com('ga')]; N = [0] + [x[com(f'N{i}')] for i in range(1, 6)]; Gm = [ga + N[i] for i in range(6)]; h = [Y[2*i+1]/Gm[i] for i in range(6)]
    l0, h0, dl0 = 1, x[at('plain', 'h', bc[0])], 0
    for q, a, b in (('l', 0, G.L1), ('h', *G.H1)):
        for j in np.nonzero((NODES['plain'] >= a - 1e-9) & (NODES['plain'] <= b + 1e-9))[0]: put(int(where['plain', q][j]), 1); put(int(where['plain', q + "'"][j]), 0)
    for i in range(1, 6):
        reg = 'end' if i == 5 else 'main'; f = Az[i] + 1/Gm[i]; r = h[i-1]/h[i]*(l0/h0 if i == 1 else 1); put(at(reg, 'f', zc[i]), f); put(at(reg, 'r', zc[i]), r); put(at(reg, 'a', zc[i]), N[i] - r*r*N[i-1]); dr = x[at(reg, "r'", zc[i])]
        if i < 5: put(at(reg, "a'", zc[i]), -2*r*dr*N[i-1]); put(at(reg, "f'", zc[i]), -.5 - bc[i])
        else: put(at(reg, "f'", zc[i]), -.5 - bc[5] - (x[at(reg, "a'", zc[5])] + 2*r*dr*N[4])/Gm[5]**2)
    for i in range(1, 5):
        for q, w in (('p', Bb[i] - 1/Gm[i]), ("p'", .5 - zc[i])): put(at('plain', q, bc[i]), w)
    put(at('plain', 'p', bc[0]), Bb[0] - l0**2/ga); put(at('plain', "p'", bc[0]), -.5 - 2*l0*dl0/ga); f5 = Az[5] + 1/Gm[5]; P5 = G.e - f5 - zc[5]/2 - bc[5]*(zc[5] - .5); put(at('third', 't1', bc[5]), P5 - x[at('third', 'rho', bc[5])]); put(at('third', 't2', bc[5]), 1/Gm[5])
    free = np.setdiff1d(np.arange(n), dep); u = x[free.tolist()]; w = ca.vertcat(*val); mult = ca.SX.sym('m', len(dep))
    return np.array(dep), free, ca.Function('d', [x], [w, ca.jacobian(w, u)]), ca.Function('dd', [x, mult], [ca.hessian(ca.dot(mult, w), u)[0]])
DEP, FREE, FD, FDD = elimination(); U_ = unit[FREE]
def full(x):
    """dependent entries recomputed; the matrix dX/du"""
    x = x.copy(); w, J = FD(x); x[DEP] = w.full().ravel(); J = J.full(); M = np.zeros((n, len(FREE))); M[FREE, np.arange(len(FREE))] = 1; M[DEP] = J; return x, M
class Box:
    """the bounds of all entries, as conditions"""
    def __init__(self): move = np.ones(n, bool); move[DEP] = np.abs(FD(np.where(np.isfinite(lo), (lo + hi)/2, 0.))[1].full()).max(1) > 0; self.i, self.j = np.nonzero(np.isfinite(lo) & move)[0], np.nonzero(np.isfinite(hi) & move)[0]
    def values(self, x): return np.r_[(x[self.i] - lo[self.i])/unit[self.i], (hi[self.j] - x[self.j])/unit[self.j]]
class Problem:
    def __init__(self, gs):
        self.parts = []
        for g in gs:
            idx = np.nonzero(g.chosen)[0]
            if len(idx): A = g.A[(idx[:, None]*g.m + np.arange(g.m)).ravel()].tocsr(); self.parts.append((g, A, g.par[idx].T, len(idx), g.m, len(g.fun[0])))
        self.box = Box(); self.maps = {}
    def fun(self, g, k, N):
        key = (g.reg, g.zone, k, N)
        if key not in self.maps: self.maps[key] = g.fun[k].map(N)
        return self.maps[key]
    def value(self, x): return np.concatenate([self.fun(g, 1, N)((A @ x).reshape(N, m).T, par).full().T.ravel() for g, A, par, N, m, k in self.parts] + [self.box.values(x)])
    def newton(self, x, lam, mu):
        """gradient of f - lam c and of the barrier function, and the matrix, in the full variables; J dx for a direction is given back as a function"""
        K = np.zeros((n, n)); gl, gb = np.zeros(n), np.zeros(n); js, i0 = [], 0
        for g, A, par, N, m, k in self.parts:
            loc = (A @ x).reshape(N, m).T; c, J = self.fun(g, 2, N)(loc, par); c = c.full().T; J = np.stack(np.split(J.full(), N, 1)); l = lam[i0:i0 + N*k].reshape(N, k); i0 += N*k
            H = np.stack(np.split(self.fun(g, 3, N)(loc, par, l.T).full(), N, 1)); w = l/c; Kl = np.einsum('nki,nk,nkj->nij', J, w, J) - H; B = sp.bsr_matrix((Kl, np.arange(N), np.arange(N + 1)), (N*m, N*m)); K += (A.T @ (B @ A)).toarray()
            gl -= A.T @ np.einsum('nki,nk->ni', J, l).ravel(); gb -= A.T @ np.einsum('nki,nk->ni', J, mu/c).ravel(); js.append((A, J, N, m))
        b = self.box; c = b.values(x); l = lam[i0:]; d = np.r_[1/unit[b.i], -1/unit[b.j]]; ix = np.r_[b.i, b.j]; np.add.at(K, (ix, ix), l/c*d*d); np.add.at(gl, ix, -l*d); np.add.at(gb, ix, -mu/c*d)
        move = lambda dx: np.concatenate([np.einsum('nki,ni->nk', J, (A @ dx).reshape(N, m)).ravel() for A, J, N, m in js] + [d*dx[ix]]); return K, gl, gb, move
def optimise(gs, x, seconds, mu=1e-3, mu_end=1e-8, out=print, stop=None):
    P = Problem(gs); f0 = np.zeros(n); f0[0] = -1000; BM = G.bends(); SM = E('SM', 1e-6)*2; QB = (BM.T @ BM).toarray()*SM; x, M = full(x); c = P.value(x); began = time.time(); target = lambda x: f0 @ x + .5*x @ (QB @ x)
    if c.min() <= 0:                                                       # the largest t for which all conditions hold, and a little less
        x0, x1 = x.copy(), x.copy(); x0[0], x1[0] = 0, 1; m = len(c) - len(P.box.values(x)); c0, c1 = P.value(x0)[:m], P.value(x1)[:m]; w = c0 - c1; on = w > 1e-14; x[0] = min((c0[on]/w[on]).min()*1.05 - 2e-5, x[0]); c = P.value(x)
    if c.min() <= 0: raise ValueError(f'not feasible at the start: {c.min()}')
    lam = mu/c; delta = 0.; it = 0; small = 0
    while True:
        K, gl, gb, move = P.newton(x, lam, mu); gf = f0 + QB @ x; gl, gb = gl + gf, gb + gf; K = K + QB; x_, M = full(x); Ku = M.T @ K @ M; Ku[...] += FDD(x, gl[DEP]).full(); gu, gbu = M.T @ gl, M.T @ gb; S = U_; Ks = Ku*S[:, None]*S[None]; rs = -gbu*S
        err = max(abs(gu*S).max()/max(1, abs(lam).mean()), abs(lam*c - mu).max())
        if err < E('KAP', 10)*mu:
            if mu <= mu_end*1.0001: break
            mu = max(mu_end, min(E('CUT', .2)*mu, mu**1.5)); small = 0; continue
        if small >= int(E('STUCK', 6)): mu = min(mu*30, 1e-2); lam = mu/c; small = -20; continue
        delta = 0. if delta < 1e-9 else delta/3
        while True:
            try: L = sl.cho_factor(Ks + delta*np.eye(len(S))); break
            except np.linalg.LinAlgError: delta = max(1e-6, delta*4)
        du = sl.cho_solve(L, rs)*S; dx = M @ du; dc = move(dx); dl = mu/c - lam - lam/c*dc; tau = max(.99, 1 - mu); slope = gbu @ du; phi0 = target(x) - mu*np.log(c).sum(); neg = dc < 0; a = min(1, tau*np.min(c[neg]/-dc[neg])) if neg.any() else 1.; ok = False
        while a > 1e-10:
            y = x.copy(); y[FREE] += a*du; y, _ = full(y); cn = P.value(y)
            if np.isfinite(cn).all() and (cn > (1 - tau)*c).all() and target(y) - mu*np.log(cn).sum() <= phi0 + 1e-4*a*slope + 1e-11*abs(phi0): ok = True; break
            a *= .5
        if not ok: small += 3; delta = max(1e-4, delta*10); lam = mu/c; it += 1; continue
        small = small + 1 if a < E('ASMALL', .02) else min(small, 0); neg = dl < 0; ad = min(1, tau*np.min(lam[neg]/-dl[neg])) if neg.any() else 1.; lam = lam + ad*dl; x, c = y, cn; lam = np.clip(lam, mu/c/1e4, mu/c*1e4); it += 1
        if it % int(E('EVERY', 10)) == 0: out(f'   {it:4d} mu {mu:.1e} t {x[0]:+.5e} err {err:.1e} step {a:.2g} {ad:.2g} delta {delta:.1e}  {time.time() - T0:.0f} s', flush=True)
        if time.time() - began > seconds or (stop is not None and x[0] > stop and mu < 1e-6): break
    if out:
        rows, i0 = [], 0; dc = move(np.eye(n)[0])
        for g, A, par, N, m, k in P.parts:
            l = lam[i0:i0 + N*k].reshape(N, k); w = l*np.abs(dc[i0:i0 + N*k].reshape(N, k)); i0 += N*k
            for i, j in zip(*np.nonzero(w > 5)): rows.append((w[i, j], g.reg, g.zone, g.fun[0][j], par[0, i], par[1, i], par[2, i]))
        bx = lam[i0:]; rows.sort(key=lambda r: -r[0]); print('  weights of the active conditions (sum 1000):', *[f'{r[0]:6.1f} {r[1]} {r[2]}: {r[3]} ({r[4]:.4f},{r[5]:.4f}) far {r[6]:.3f}' for r in rows[:int(E('SHOW', 30))]], sep='\n     ')
        nm = {int(j): f'{k if isinstance(k, str) else k[0] + "." + k[1]}[{a}]' for k, idx in where.items() for a, j in enumerate(idx)}; b = P.box; big = np.argsort(-bx)[:14]; print('  bounds:', *[f'{nm[int(np.r_[b.i, b.j][q])]}{"<>"[int(q < len(b.i))]} {bx[q]:.2g}' for q in big if bx[q] > 1e-3])
    return x, it, mu
def tame(x):
    """slopes of o, l, h cut back where the interpolant would leave the range of the two values of a cell (Fritsch-Carlson)"""
    for reg, names in G.TAB.items():
        H = np.diff(NODES[reg])
        for q in names:
            if q not in ('o', 'l', 'h'): continue
            v, i = x[where[reg, q]], where[reg, q + "'"]; sec = np.diff(v)/H; m = x[i].copy(); L = np.r_[sec[0], sec]; R = np.r_[sec, sec[-1]]
            m = np.where(L*R <= 0, 0, np.sign(L)*np.minimum(np.abs(m), 2.5*np.minimum(np.abs(L), np.abs(R)))); m = np.where(x[i]*L < 0, 0, m); x[i] = m
    return x
if __name__ == '__main__':
    d = json.load(open(sys.argv[2])); x = np.clip(G.start(d), lo + 1e-6*unit, hi - 1e-6*unit); x = tame(x) if 'Sig' in d['x'] else x; x, _ = full(x); gs = G.groups(8, int(E('FIRST', 2))); print('groups', len(gs), 'points', sum(len(g.par) for g in gs), 'free', len(FREE), flush=True); t = x.copy(); t[0] = 0; low = G.report(gs, t, 8); x[0] = low*1.3 - 1e-3 if 'Sig' in d['x'] or low < 0 else x[0] - 1e-4
    for turn in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3):
        x, it, mu = optimise(gs, x, E('SEC', 300), mu=E('MU', 1e-3) if turn == 0 else 1e-5); print(f'round {turn}: {it} steps, mu {mu:.0e}, {G.line(x)}  {time.time() - T0:.0f} s', flush=True); G.save(sys.argv[1], x); t = x.copy(); t[0] = 0; low = G.report(gs, t); new = 0
        for g in gs: bad = (g.values(x) < 1e-6).any(1) & ~g.chosen & ~g.exact; g.chosen |= bad; new += bad.sum()
        print(f'  {new} points more', flush=True)
        if not new: break
        x[0] = min(x[0], low)*1.0 - 1e-4 if low < 0 else x[0] - 1e-4
