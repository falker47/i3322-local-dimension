"""GENERATOR of the numbers of contact_family.json (Lemma 40 of the paper), with IPOPT.  Not part of the proof: the verifiers read only the file.

The family is for five pairs, one with parameter in [Z0, ZE] and four with parameters in [ZM, 1), for any b in [0,1), at the exact value beta_12.
The functions f, r = kappa^(1/2), a, o of the label are given separately on the two zones ('end' and 'main'); all functions are cubic Hermite interpolants, and the contacts with the chain (Lemma 38) are equalities.
In the conditions with a contact the slack t is multiplied by min(1, (distance from the contacts/R0)^2), in the others by 1, .01 or .001.  NB, the number for the labels other than the one of the end zone, is at least
kappa(2-kappa) N4 + (1-kappa)^2 XM + kappa a (at the label of the end zone), with XM >= a/(1-kappa) for all labels: the number B_0 of Lemma 39, which comes from Lemma 35(b).

Usage:  python gen_u3.py OUT.json START.json SECONDS [ROUNDS]        START.json has the format of uw_H.json.  Needs numpy, scipy and casadi.
Z0, ZE, ZM, the nodes and the options of IPOPT are read from the environment; R0 = .02 is fixed, and N4, NB, XM are unknowns.  The last step was made with ipm.py.  The nodes of its result, uw_H.json,
are those of ZM=.8622  NM=.8622,.8655,.8695,.8745,.8785,.883381,.889467,.9005,.9165,.93,.95,.975,1  BC=.7
BP=.7,.725,.755,.78,.81,.84,.86,.8781,.8863,.8938,.908,.918,.94,.955,.97,.985,1  BT=.46,.52,.58,.61,.66,.68,.7  and the default values of the others."""
import json, os, sys, time
import numpy as np, casadi as ca, scipy.sparse as sp
from chain import best
np.set_printoptions(precision=5, suppress=True, linewidth=190); E = lambda q, d: float(os.environ.get(q, d)); T0 = time.time()
L1, H1 = E('L1', .955), (E('H0', .86), E('H1', .908))                       # l = 1 for b <= L1, h = 1 for b in [H1[0], H1[1]]
R0, Z0, ZE, ZM, BL, BC = .02, E('Z0', .805), E('ZE', .857), E('ZM', .845), E('BL', .46), E('BC', .72)
v, c, y, _ = best(12, tries=25); e = 1 + v; s_ = np.r_[0, np.sqrt(1 - c**2), 0]; Y = np.r_[0, y]; zc = np.r_[1, c[1::2]]; bc = c[0::2]        # zc[0] = 1 (singleton), zc[1..5]; bc[0..5]
Az = np.r_[0, [s_[2*i]*Y[2*i]/(2*Y[2*i+1]) for i in range(1, 6)]]; Bb = np.array([s_[2*i+1]*Y[2*i+2]/(2*Y[2*i+1]) for i in range(5)])
num = lambda q, d: np.array([float(x) for x in os.environ.get(q, d).split(',')])
NODES = {'end': np.unique(np.r_[num('NE', f'{Z0},.8145,.823,.843,{ZE}'), zc[5]]),
         'main': np.unique(np.r_[num('NM', f'{ZM},.857,.866,.8745,.883381,.889467,.9005,.9165,.93,.95,.975,1'), zc[1:5]]),
         'plain': np.unique(np.r_[num('BP', f'{BC},.735,.755,.78,.81,.84,.86,.8781,.8863,.8938,.908,.918,.94,.955,.97,.985,1'), bc[:5]]),
         'third': np.unique(np.r_[num('BT', f'{BL},.52,.58,.61,.66,.69,{BC}'), bc[5]]), 'low': num('BLO', f'0,.1,.2,.3,.4,{BL}')}
OFZ = ('f', 'r', 'a', 'o'); TAB = {'end': OFZ, 'main': OFZ, 'plain': ('p', 'l', 'h'), 'third': ('rho', 't1', 't2'), 'low': ('u',)}
COM = ('t', 'ga', 'ce', 'cm', 'N1', 'N2', 'N3', 'N4', 'N5', 'NB', 'XM')
UNIT = dict(t=1e-2, ga=1, ce=1, cm=1, N1=1, N2=1, N3=1, N4=1, N5=1, NB=1, XM=20, f=.01, r=.03, a=.5, o=.03, p=.005, l=.02, h=.03, rho=.01, t1=.005, t2=.001, u=.01)
BOX = dict(t=(-1, 1), ga=(8, 40), ce=(.1, 60), cm=(.1, 60), N1=(1, 90), N2=(1, 90), N3=(1, 90), N4=(1, 90), N5=(1, 90), NB=(20, 200), XM=(20, 900), f=(.02, 1), r=(0, .9999), a=(0, 60), o=(1e-3, 1), p=(.02, .6), l=(.1, 1), h=(0, 1), rho=(.01, .6), t1=(1e-3, .6), t2=(1e-3, .1), u=(.1, 1))
where, n = {}, 0
for q in COM: where[q] = np.array([n]); n += 1
for reg, names in TAB.items():
    for q in names: m = len(NODES[reg]); where[reg, q], where[reg, q + "'"] = n + np.arange(m), n + m + np.arange(m); n += 2*m                 # values, slopes
unit, lo, hi = np.empty(n), np.full(n, -np.inf), np.full(n, np.inf)
for key in where:
    q = key if key in COM else key[1]; k = q.rstrip("'"); unit[where[key]] = UNIT[k]*(30 if q[-1] == "'" else 1)
    if q[-1] != "'": lo[where[key]], hi[where[key]] = BOX[k]

def hermite(x, nodes):
    """for each point: cell, and the weights of value_i, slope_i, value_i+1, slope_i+1"""
    i = np.clip(np.searchsorted(nodes, x, 'right') - 1, 0, len(nodes) - 2); H = nodes[i+1] - nodes[i]; t = (x - nodes[i])/H
    return i, np.stack([(1 + 2*t)*(1 - t)**2, H*t*(1 - t)**2, t*t*(3 - 2*t), H*t*t*(t - 1)], 1)

# ------------------------------------------------------------ the conditions at one point
D = lambda x, al, w: e - al - x/2 - w*(x - .5)
def conditions(reg, zone, C, Z, B, z, b, far):
    """reg: region of b, or 'z' for the conditions on the functions of the label alone; zone: 'end', 'main' or None (singletons)"""
    t, ga, ce, cm, N1, N2, N3, N4, N5, NB, XM = C; Sig = ce + 4*cm; cap = ce if zone == 'end' else cm; k = (1 - b*b)/4; F1 = e - .5 - b/2; g = []; con = lambda name, x, w=1: g.append((name, x - t*(far if w == 'c' else w)))
    if zone:
        f, r, a, o = Z; s2 = 1 - z*z; ka = r*r; tau = ca.sqrt(s2)/(2*f); d = ga + a - 1/f; x = a + o*(Sig - cap); ch = (1 - o)*(ga*(1 + o) + x)/(ga + x)**2
        P, Nn, q, m = D(z, f, b), D(z, f, -b) + ch, D(-z, s2/(4*f), -b), D(-z, s2/(4*f), b) - tau**2/d; ql = q - tau**2/d
    if reg == 'plain':
        p, l, h = B; la = l*l; rest = 1 - h*h; rr = p + la*rest/(ga*rest + Sig)
        if not zone: con('single3', F1 - p - la/ga, 'c'); con('single2', rr*F1 - k); con('l1', ca.if_else(b <= L1 + 1e-12, 1, 1 - l), .01); con('h1', ca.if_else(ca.fabs(b - (H1[0] + H1[1])/2) <= (H1[1] - H1[0])/2 + 1e-12, 1, 1 - h), .01)
        else: con('1', P - p, 'c'); con('2', rr*Nn - k); con('3', m - p - la/ga); B_ = d - h*h*ka*(ga + la/p); con('5B', B_/100, 1e-3); con('5', q - k/p - (h*ca.sqrt(k)*l*r/p - tau)**2/B_, 'c')
    if reg == 'third':
        rho, t1, t2 = B; r0 = k/F1; S = lambda A, N: 2*t1 - t1**2/(A - rho) + 2*t2 - t2**2*(ga + N) - r0 + rho
        if not zone: con('pos', F1 - 1/ga - rho); con('S', S(F1 - 1/ga, NB)); con('+1', rho*(e - .5 + b/2) - k); con('-1', rho*(e + .5 - 1.5*b) - k)
        else: con('N', rho*Nn - k); con('q', rho*ql - k); con('Ppos', P - rho); con('mpos', m - 1/ga - rho); con('Sm', S(m - 1/ga, NB)); con('SP', S(P, a + ka*N4 if zone == 'end' else NB), 'c')
    if reg == 'low':
        u, = B
        if not zone: con('single', F1 - u); con("single'", u*F1 - k); con("-1'", u*(e + .5 - 1.5*b) - k)
        else: con('P', P + ch - u); con('m', m - u); con('N', u*Nn - k); con('q', u*ql - k)
    if reg == 'z':
        con('om', o - ka, .01); con('o1', 1 - o, .01); con('cap', (o*cap - a)/10, .01); con('d', d/100, 1e-3); con('X', (XM*(1 - ka) - a)/1000, .01); con('a', a/100, .01)
        if zone == 'end': con('NB', (NB - ka*(2 - ka)*N4 - E('XF', 1)*(1 - ka)**2*XM - ka*a)/100, .01)
        else:
            for i, (N, M) in enumerate(((N1, 0), (N2, N1), (N3, N2), (N4, N3))): con(f'N{i+1}', (N - a - ka*M)/1000, ca.if_else(abs(z - zc[i+1]) < R0, ((z - zc[i+1])/R0)**2, 1))
    return g
def make(reg, zone):
    C, Z = ca.SX.sym('c', len(COM)), ca.SX.sym('z', 4 if zone else 0); B = ca.SX.sym('b', len(TAB[reg]) if reg != 'z' else 0); par = ca.SX.sym('p', 3)
    g = conditions(reg, zone, ca.vertsplit(C), ca.vertsplit(Z) if zone else None, ca.vertsplit(B) if reg != 'z' else None, *ca.vertsplit(par)); G = ca.vertcat(*(x for _, x in g)); X = ca.vertcat(C, Z, B); lam = ca.SX.sym('l', len(g))
    return [q for q, _ in g], ca.Function('g', [X, par], [G]), ca.Function('j', [X, par], [G, ca.jacobian(G, X)]), ca.Function('h', [X, par, lam], [ca.hessian(ca.dot(lam, G), X)[0]])
FUN = {(reg, zone): make(reg, zone) for reg in ('plain', 'third', 'low', 'z') for zone in ('end', 'main', None) if (reg, zone) != ('z', None)}
CON = {('plain', 'main'): [(zc[i], bc[i]) for i in range(1, 5)] + [(zc[i+1], bc[i]) for i in range(4)], ('plain', 'end'): [(zc[5], bc[4])], ('third', 'end'): [(zc[5], bc[5])]}

class Group:
    def __init__(self, reg, zone, z, b, chosen):
        self.reg, self.zone, self.z, self.b = reg, zone, z, b; self.fun = FUN[reg, zone]; N = len(z if zone else b); m = len(COM) + 4*bool(zone) + (len(TAB[reg]) if reg != 'z' else 0); R, Cc, V = [], [], []
        def put(col, idx, val): R.append(np.arange(N)*m + col); Cc.append(np.broadcast_to(idx, N)); V.append(np.broadcast_to(val, N))
        for j, q in enumerate(COM): put(j, where[q][0], 1.)
        j = len(COM)
        for x, tab in ((z, zone), (b, reg)):
            if x is None or tab == 'z': continue
            i, w = hermite(x, NODES[tab])
            for q in TAB[tab]:
                for l, idx in enumerate((where[tab, q][i], where[tab, q + "'"][i], where[tab, q][i+1], where[tab, q + "'"][i+1])): put(j, idx, w[:, l])
                j += 1
        self.m, self.A = m, sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), (N*m, n)); b_ = b if b is not None else np.zeros(N); z_ = z if zone else np.zeros(N)
        if reg == 'plain' and not zone: far = np.minimum(1, ((b - bc[0])/R0)**2)
        elif (reg, zone) in CON: far = np.minimum(1, np.min([np.hypot(z - p, b - q) for p, q in CON[reg, zone]], 0)**2/R0**2)
        else: far = np.ones(N)
        self.par = np.stack([z_, b_, far], 1); self.exact = far < 1e-10 if reg != 'z' else (abs(z_[:, None] - zc[None, 1:5]) < 1e-9).any(1)     # at the contacts themselves the conditions are equalities
        self.chosen = np.broadcast_to(chosen, N) & ~self.exact
    def values(self, x): return self.fun[1].map(len(self.par))((self.A @ x).reshape(-1, self.m).T, self.par.T).full().T
def cells(nodes, parts): return np.unique(np.concatenate([np.linspace(a, b, parts + 1) for a, b in zip(nodes, nodes[1:])]))
isin = lambda x, y: np.isclose(x[:, None], y[None], atol=1e-12).any(1)
def groups(fine, first):
    out = []; cut = lambda q: np.minimum(q, 1 - 1e-9)
    for reg in ('plain', 'third', 'low'):
        bf, b1 = cut(cells(NODES[reg], fine)), cut(cells(NODES[reg], first)); out.append(Group(reg, None, None, bf, isin(bf, b1)))
        for zone in ('end', 'main'):
            zf, z1 = cut(cells(NODES[zone], fine)), cut(cells(NODES[zone], first)); ZZ, BB = (q.ravel() for q in np.meshgrid(zf, bf, indexing='ij')); out.append(Group(reg, zone, ZZ, BB, isin(ZZ, z1) & isin(BB, b1)))
            for p, q in CON.get((reg, zone), []):
                for rad in (4e-4, .0015, .004): an = np.arange(24)*np.pi/12 + .01; out.append(Group(reg, zone, p + rad*np.cos(an), q + rad*np.sin(an), True))
        if reg == 'plain': out.append(Group(reg, None, None, bc[0] + np.array([-.004, -.001, -3e-4, 3e-4, .001, .004]), True))
    out.append(Group('z', 'end', cut(cells(NODES['end'], fine)), None, True)); out.append(Group('z', 'main', np.unique(np.r_[cut(cells(NODES['main'], fine)), [p + q for p in zc[1:5] for q in (-.004, -.001, -3e-4, 3e-4, .001, .004)]]), None, True)); return out

def contacts(x):
    """the equalities at the contacts; x: vector or casadi expression"""
    V = lambda q, node, reg: x[int(where[reg, q][int(np.argmin(abs(NODES[reg] - node)))])]; ga, N = x[int(where['ga'][0])], [0] + [x[int(where[f'N{i}'][0])] for i in range(1, 6)]; Gm = [ga + N[i] for i in range(6)]; h = [Y[2*i+1]/Gm[i] for i in range(6)]; out = []
    for i in range(1, 6):
        z = lambda q: V(q, zc[i], 'end' if i == 5 else 'main'); r, dr = z('r'), z("r'"); bend = z("a'") + 2*r*dr*N[i-1]
        ra = h[i-1]/h[i]*(V('l', bc[0], 'plain')/V('h', bc[0], 'plain') if i == 1 else 1)
        out += [z('f') - Az[i] - 1/Gm[i], r - ra, (z('a') - N[i] + r*r*N[i-1])/10, z("f'") + .5 + bc[i] + (bend/Gm[5]**2 if i == 5 else 0)] + ([bend/100] if i < 5 else [])
    for i in range(1, 5): p = lambda q: V(q, bc[i], 'plain'); out += [p('p') - Bb[i] + 1/Gm[i], p("p'") + zc[i] - .5, p('l') - 1, p('h') - 1, p("l'"), p("h'")]
    p = lambda q: V(q, bc[0], 'plain'); out += [p('p') + p('l')**2/ga - Bb[0], p("p'") + 2*p('l')*p("l'")/ga + .5]
    f5 = Az[5] + 1/Gm[5]; P5 = e - f5 - zc[5]/2 - bc[5]*(zc[5] - .5); q = lambda s: V(s, bc[5], 'third'); return out + [q('t1') - P5 + q('rho'), q('t2') - 1/Gm[5]]

def start(d):
    """a solution of this program, or of an earlier one with one table for all labels: Hermite interpolation of the old tables"""
    x = np.zeros(n); old = d['x']
    for q in COM: x[where[q]] = old[q] if q in old else old['Sig']/5
    if 'Sig' in old: x[where['NB']], x[where['XM']] = 185, 680
    for reg, names in TAB.items():
        src = reg if reg in d['nodes'] else 'z'; on = np.array(d['nodes'][src]); H = 1e-5; new = NODES[reg]; up, dn = np.clip(new + H, on[0], on[-1]), np.clip(new - H, on[0], on[-1])
        for q in names:
            get = lambda s: np.array(old[f'{reg}.{s}'] if f'{reg}.{s}' in old else old[s]); V, S = get(q), get(q + "'")
            def val(t): i, w = hermite(t, on); return w[:, 0]*V[i] + w[:, 1]*S[i] + w[:, 2]*V[i+1] + w[:, 3]*S[i+1]
            x[where[reg, q]], x[where[reg, q + "'"]] = val(np.clip(new, on[0], on[-1])), (val(up) - val(dn))/np.maximum(up - dn, 1e-9)
    return x

to_ca = lambda A: ca.DM(sp.csc_matrix(A).sorted_indices())
def solve(gs, first, seconds, mu=E('MU', 1e-4)):
    Y_ = ca.MX.sym('y', n); X = Y_*ca.DM(unit); cond, jac, H, mult = [], [], ca.MX(n, n), []
    for g in gs:
        idx = np.nonzero(g.chosen)[0]
        if not len(idx): continue
        _, _, fj, fh = g.fun; N, m = len(idx), g.m; A = to_ca(g.A[(idx[:, None]*m + np.arange(m)).ravel()] @ sp.diags(unit)); par = ca.DM(g.par[idx].T); loc = ca.reshape(A @ Y_, m, N); G, J = fj.map(N)(loc, par); lam = ca.MX.sym('l', G.numel())
        cond.append(ca.vec(G)); mult.append(lam); diag = lambda M, w: ca.diagcat(*ca.horzsplit(M, w)); jac.append(diag(J, m) @ A); H += ca.mtimes([A.T, diag(fh.map(N)(loc, par, ca.reshape(lam, G.shape[0], N)), m), A])
    eq = ca.vertcat(*contacts(X)); lq, fac = ca.MX.sym('lq', eq.numel()), ca.MX.sym('f'); bend = bends(); BM = to_ca(bend @ sp.diags(unit)); goal = -1000*X[int(where['t'][0])] + E('SM', 1e-6)*ca.sumsqr(BM @ Y_)
    H += ca.hessian(fac*goal + ca.dot(lq, eq), Y_)[0]; G = ca.vertcat(*cond, eq); J = ca.vertcat(*jac, ca.jacobian(eq, Y_)); p = ca.MX.sym('p', 0, 1)
    opt = {'print_time': False, 'ipopt.print_level': int(E('PL', 5)), 'ipopt.print_frequency_iter': 20, 'ipopt.sb': 'yes', 'ipopt.max_wall_time': float(seconds), 'ipopt.max_iter': int(E('IT', 600)), 'ipopt.mumps_mem_percent': 100, 'ipopt.mu_init': mu, 'ipopt.tol': 1e-7, 'ipopt.constr_viol_tol': 1e-10, 'ipopt.dual_inf_tol': 1e-3, 'ipopt.compl_inf_tol': 1e-6,
           'ipopt.acceptable_tol': 1e-5, 'ipopt.acceptable_constr_viol_tol': 1e-9, 'ipopt.bound_relax_factor': 0., 'ipopt.nlp_scaling_method': 'none', 'ipopt.bound_push': 1e-5, 'ipopt.bound_frac': 1e-5, 'ipopt.slack_bound_push': E('PUSH', 1e-5), 'ipopt.slack_bound_frac': E('PUSH', 1e-5),
           'jac_g': ca.Function('jac_g', [Y_, p], [G, J], ['x', 'p'], ['g', 'jac_g_x']), 'hess_lag': ca.Function('h', [Y_, p, fac, ca.vertcat(*mult, lq)], [ca.triu(H)], ['x', 'p', 'lam_f', 'lam_g'], ['triu_hess_gamma_x_x'])}
    S = ca.nlpsol('S', 'ipopt', {'x': Y_, 'f': goal, 'g': G}, opt); ng = G.numel() - eq.numel(); print(f'  {ng} conditions, {eq.numel()} equalities, {n} unknowns, built {time.time() - T0:.0f} s', flush=True)
    R = S(x0=first/unit, lbx=lo/unit, ubx=hi/unit, lbg=0, ubg=np.r_[np.full(ng, np.inf), np.zeros(eq.numel())]); st = S.stats(); lam = R['lam_g'].full().ravel()
    return R['x'].full().ravel()*unit, st, lam[:ng]
def bends():
    """jumps of the second derivative at the nodes, in units"""
    R, C, V, k = [], [], [], 0
    for reg, names in TAB.items():
        N = NODES[reg]; H = np.diff(N)
        for q in names:
            w0, w1 = where[reg, q], where[reg, q + "'"]
            for j in range(1, len(N) - 1):
                a, b = H[j-1], H[j]; u = UNIT[q]                              # y''(left end of the right cell) - y''(right end of the left cell)
                for idx, w in ((w0[j-1], -6/a**2), (w1[j-1], -2/a), (w0[j], 6/a**2 - 6/b**2), (w1[j], -4/a - 4/b), (w0[j+1], 6/b**2), (w1[j+1], -2/b)): R.append(k); C.append(idx); V.append(w*.01**2/u)
                k += 1
    return sp.csr_matrix((V, (R, C)), (k, n))
def report(gs, x, count=12):
    rows = []
    for g in gs:
        val = g.values(x)
        for j, name in enumerate(g.fun[0]): i = val[:, j].argmin(); rows.append((val[i, j], g.reg, g.zone, name, g.par[i, 0], g.par[i, 1], g.par[i, 2]))
    rows.sort(key=lambda r: r[0]); print('  least on all points:', *[f'{r[0]:+.1e} {r[1]} {r[2]}: {r[3]} ({r[4]:.4f},{r[5]:.4f})' for r in rows[:count]], sep='\n     '); return rows[0][0]
def save(path, x): json.dump(dict(v=v, nodes={q: w.tolist() for q, w in NODES.items()}, x={(q if q in COM else f'{q[0]}.{q[1]}'): (float(x[i[0]]) if q in COM else x[i].tolist()) for q, i in where.items()}), open(path, 'w'))
def line(x): return f"t {x[0]:+.4e} gamma {x[1]:.4f} caps {x[2]:.2f} {x[3]:.2f} N {x[4:9]} NB {x[9]:.2f} XM {x[10]:.1f}"
if __name__ == '__main__':
    d = json.load(open(sys.argv[2])); x = np.clip(start(d), lo + 1e-7, hi - 1e-7); gs = groups(8, int(E('FIRST', 2))); t = x.copy(); t[where['t']] = 0; report(gs, t); print('  equalities', np.abs(np.array(ca.DM(ca.vertcat(*contacts(ca.DM(x)))))).max()); print('groups', len(gs), 'points', sum(len(g.par) for g in gs), f'{time.time() - T0:.0f} s', flush=True)
    x[where['t']] = E('TS', -.05) if 'Sig' in d['x'] else min(-1e-4, d['x']['t'] - 1e-4)
    for turn in range(int(sys.argv[4]) if len(sys.argv) > 4 else 3):
        x, st, lam = solve(gs, x, sys.argv[3]); print(f"round {turn}: {st['return_status']} {st['iter_count']} steps {line(x)}  {time.time() - T0:.0f} s", flush=True)
        t = x.copy(); t[0] = 0; low = report(gs, t); save(sys.argv[1], x); new = 0
        for g in gs: bad = (g.values(x) < 1e-6).any(1) & ~g.chosen & ~g.exact; g.chosen |= bad; new += bad.sum()
        print(f'  {new} points more', flush=True)
        if not new: break
        x[0] = min(x[0], low) - 1e-4 if low < 0 else x[0] - 1e-4
