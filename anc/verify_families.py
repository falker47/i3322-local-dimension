"""VERIFIER of families.json: Lemma 37 of the paper.

The families of this file give I3322 <= 1/4 + 6.4e-5, which is below beta_12 (verify_contact.py checks this), in two cases.
  (T1) Theorem 33(a) but for one set: a party has five pairs (fewer need no case of their own, see the end of Section 11.4) and any
       singletons, but not with the smallest parameter in [.805, .857] and the other four in [.8622, 1) (LEFT).  This set, (83) in the
       paper, is left to verify_contact.py.
  (T2) Proposition 34: both parties have six pairs and no singletons.  The smallest of all the parameters, z0 <= .518 (LAST), is one of Alice's.
Two things are checked.
  Each family satisfies the conditions of Lemma 28 in the region low and of Lemma 27 in mid and high, for every label in its classes and every
  b in [b0, 1), where b0 is the first node of its tables of b.  The families with "singletons": 1 are for (T1): b0 = 0, and the conditions for
  singletons are checked too.  The others are for (T2), where no label of Bob is between -z0 and z0, so that b0 <= z0 is enough.
  Every five parameters that are not in LEFT fit a family for (T1).  Every six parameters, the smallest z0 <= LAST, fit one for (T2) with b0 <= z0.

Statements and equations have the numbers of the paper; 27(5) is condition (5) of Lemma 27.  Two things are different from Section 10.  The
bound: 5/4 + 6.4e-5 takes the place of 5/4 in D(x; alpha, v).  The nested number (Corollary 36): (82) takes the place of (55), with Sigma'
in the place of Sigma and 1 - kappa_z/u_z in that of eps_z, where kappa_z <= u_z <= 1 and Sigma' is not smaller than
a_1 + u_1 (a_2 + u_2 (a_3 + ...)) for any order of the active pairs.

Arithmetic: intervals whose ends are integers in units 2^-60, always rounded outwards.  Python standard library only; nothing is
imported from the generator.  Exit code 0 and the line VERIFIED only if every check passes; exit code 1 and the line REJECTED if
one fails or an exception occurs; a run that is stopped from outside prints neither.  REJECTED alone does not say that the
statement is false: the search over boxes may have stopped.

The file: integers in units 10^-8.  All functions of z and of b are given by their values at nodes and are affine between two nodes.
  a family:       singletons, beta, sigma, theta, nest;  caps, one for each group of active classes;  sets, lists with the number of active
                  pairs in each group (parameters fit the family if one of the lists allows them);  classes;  the numbers for b
  active class:   group, nodes z, and at the nodes phi, a, root, o, u:   f = H_+ - phi,  kappa = root^2,  eps = 1 - kappa/o
  passive class:  nodes z, and at the nodes the weight w of the label z; the weight of -z is (1 - z^2)/(4 w)
  low   [b0, b1]  Lemma 28:                  Ph, nu, l1, l2, p1, p2, g1, g2, o1, o2
  mid   [b1, b2]  Lemma 27 with delta > 0:   p, lambda, l, mu, delta, m, ot
  high  [b2, 1]   Lemma 27 with l = delta = eta_0 = eta_z = 0 and m = p + lambda/beta:   p, lambda, mu
Two groups of conditions are checked that the lemmas do not need: 27(1) also in the region mid, and those named 28(2) with a prime.

Names here and in the paper:  beta, sigma, theta, nest = gamma, Sigma, Theta_0, Sigma';  root, o, w = kappa^(1/2), omega, alpha;
u = omega with a tilde;  o_t (ot), o1, o2 = the three omega with a bar;  Ph, Nh and P~, N~ = P, N with a hat and with a tilde;  c^ = c with a hat;
e_0, e_z, h_z = eta_0, eta_z, mu_z.

Usage:  python verify_families.py CERT.json [--jobs N]
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations_with_replacement, product
from math import isqrt

U = 60
ONE = 1 << U
UNIT = 10 ** 8
INF = float('inf')                                                # "no bound" in RANGES
RAISE = 64, 1000000                                               # the bound proved is 1/4 + 6.4e-5 in place of 1/4
LEFT = ((80500000, 85700000),) + 4 * ((86220000, 100000000),)     # (T1): not covered if the five parameters, in increasing order, are in these intervals
LAST = 51800000                                                   # (T2): the largest z0; for larger ones there is Theorem 15(a)
MAX_BOXES = 20000                                                 # for one cell of z and one of b; it only limits the time


class Reject(Exception):
    """a check fails"""


def need(cond, *info):
    if not cond:
        raise Reject(*info)


# ---------------------------------------------------------------- intervals: pairs of integers in units 2^-U
def ratio(n, d=1):
    return n * ONE // d, -(-n * ONE // d)


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def neg(x):
    return None if x is None else (-x[1], -x[0])


def sub(x, y):
    return x[0] - y[1], x[1] - y[0]


def mul(x, y):
    (a, b), (c, d) = x, y
    if a >= 0 and c >= 0:
        return a * c >> U, -(-b * d >> U)
    p = (a * c, a * d, b * c, b * d)
    return min(p) >> U, -(-max(p) >> U)


def square(x):
    a, b = x
    if a < 0 < b:
        return 0, -(-max(a * a, b * b) >> U)
    p, q = a * a, b * b
    return min(p, q) >> U, -(-max(p, q) >> U)


def inverse(x):
    need(x[0] > 0, 'division by a number that may be 0')
    return ONE * ONE // x[1], -(-ONE * ONE // x[0])


STAR = isqrt(3 * ONE * ONE // 4), isqrt(3 * ONE * ONE // 4) + 1    # a* = sqrt(3)/2; isqrt rounds down


# ---------------------------------------------------------------- functions on a box
class Fn:
    """A function on the box [z0, z1] x [b0, b1]:  c contains its value at the centre, z and b all the values of its two partial derivatives,
    each times the half-width of the box (None: identically 0), v all its values: the given ones, cut by the mean value theorem."""
    __slots__ = 'c', 'v', 'z', 'b'

    def __init__(self, c, v, z=None, b=None):
        lo, hi = c
        for d in (z, b):
            if d:
                r = max(-d[0], d[1])
                lo, hi = lo - r, hi + r
        self.c, self.v, self.z, self.b = c, (max(lo, v[0]), min(hi, v[1])), z, b

    def __add__(self, o):
        if o.__class__ is not Fn:
            o = const(o)
        return Fn(add(self.c, o.c), add(self.v, o.v), plus(self.z, o.z), plus(self.b, o.b))

    def __neg__(self):
        return Fn(neg(self.c), neg(self.v), neg(self.z), neg(self.b))

    def __sub__(self, o):
        if o.__class__ is not Fn:
            o = const(o)
        return Fn(sub(self.c, o.c), sub(self.v, o.v), plus(self.z, neg(o.z)), plus(self.b, neg(o.b)))

    def __rsub__(self, o):
        return const(o) - self

    def __mul__(self, o):
        if o.__class__ is not Fn:
            o = const(o)
        return Fn(mul(self.c, o.c), mul(self.v, o.v), plus(times(self.z, o.v), times(self.v, o.z)), plus(times(self.b, o.v), times(self.v, o.b)))

    def sq(self):
        two = self.v[0] * 2, self.v[1] * 2
        return Fn(square(self.c), square(self.v), times(two, self.z), times(two, self.b))

    def inv(self):
        """1/self; a check that the function is positive"""
        w = inverse(self.v)
        d = neg(square(w))
        return Fn(inverse(self.c), w, times(d, self.z), times(d, self.b))


def plus(x, y):
    return y if x is None else x if y is None else add(x, y)


def times(x, y):
    return None if x is None or y is None else mul(x, y)


def fixed(x):
    """a number that lies in the interval x"""
    return Fn(x, x)


def const(x):
    """x: a tuple (n, d) for the number n/d, or an integer"""
    return fixed(ratio(*x) if isinstance(x, tuple) else ratio(x))


def variable(box, which):
    """the coordinate z (which = 0) or b (which = 1) on an interval"""
    c = (box[0] + box[1]) >> 1
    half = box[1] - c, box[1] - c                                 # c is rounded down: this is the larger half
    return Fn((c, c), box, *((half, None) if which == 0 else (None, half)))


def H(x, sign):
    """H_+ or H_- of the coordinate x: 5/8 - x^2/2 +- (a* - x)/2"""
    return (5, 8) - x.sq() * (1, 2) + (fixed(STAR) - x) * (sign, 2)


def element(x, w):
    """the function v -> D(x; w, v) = 5/4 + 6.4e-5 - w - x/2 - v (x - 1/2) of Section 10.5, for a label x and its weight w"""
    e, g = (5, 4) - w - x * (1, 2) + RAISE, x - (1, 2)
    return lambda v: e - v * g


# ---------------------------------------------------------------- the numbers of a family at a box
class Cell:
    """the functions of a table between the nodes i and i + 1: y0 + s (x - x0), with the value y0 at the node x0 and the slope s"""
    def __init__(self, nodes, table, i):
        self.x0, x1 = const((nodes[i], UNIT)), const((nodes[i + 1], UNIT))
        self.interval = self.x0.v[0], x1.v[1]                                             # outwards
        d = (x1 - self.x0).inv()
        self.f = {q: (const((y[i], UNIT)), d * (y[i + 1] - y[i], UNIT)) for q, y in table.items()}

    def at(self, x):
        """the functions on the box of the coordinate x"""
        return {q: y0 + s * (x - self.x0) for q, (y0, s) in self.f.items()}


class Label:
    """the quantities of an active label z that do not contain b:  kappa,  tau2 = tau_z^2,  hat = c^_z,  cx = 1/(beta + x_z),
    gz = 1/(beta + o_z Theta_0)^2,  eps = 1 - kappa_z/o_z,  eps_u = 1 - kappa_z/u_z,  f_z and d_z; f.inv() and d.inv() also check f_z > 0 and d_z > 0"""
    def __init__(self, fam, cls, cell, box):
        z = variable(box, 0)
        g = cell.at(z)
        beta, rest = fam.beta, fam.sigma - (cls.cap, UNIT)
        self.beta, self.nest = beta, fam.nest
        self.z, self.phi, self.o = z, g['phi'], g['o']
        s2 = (1 - z.sq()) * (1, 4)                                                       # s_z^2/4
        f = H(z, 1) - g['phi']
        i = f.inv()
        self.kappa = g['root'].sq()
        self.eps, self.eps_u = (g['o'] - self.kappa) * g['o'].inv(), (g['u'] - self.kappa) * g['u'].inv()
        self.tau2 = s2 * i.sq()
        self.d = beta + g['a'] - i
        x = beta + g['a'] + g['o'] * rest                                                # beta + x_z
        self.cx = x.inv()
        self.hat = (1 - g['o']) * (beta * g['o'] + x) * self.cx.sq()
        self.gz = (beta + g['o'] * fam.theta0).inv().sq()
        self.P = element(z, f)                                                           # P_z = P(b),  N_z = P(-b)
        self.Q = element(-z, s2 * i)                                                     # q_z = Q(-b)
        self.M = element(-z, s2 * i + self.tau2 * self.d.inv())                          # m_z = M(b),  q_z - tau_z^2/d_z = M(-b)


class Passive:
    """a passive pair z: D(v) at the labels z and -z, as functions of v"""
    def __init__(self, fam, cls, cell, box):
        z = variable(box, 0)
        w = cell.at(z)['w']
        self.D = {'z': element(z, w), '-z': element(-z, (1 - z.sq()) * (1, 4) * w.inv())}


class Bnumbers:
    """the numbers for b, and in nonneg the conditions that contain only b and have to be >= 0
    Lemma 28: s1 = p_1 + nu Ph,  s2 = p_2 + (1-nu) Nh,  k1 = (1-nu)^2 k,  k2 = nu^2 k,  e1 = g_1 + nu Ph,  e2 = g_2 + (1-nu) Nh,
              d1 = delta_1 = (1-nu) Ph - p_1,  d2 = delta_2 = nu Nh - p_2
    Lemma 27: share = g = mu^2 p^2/(k lambda),  rest = 1 - g, or 0 where e_0 = e_z = 0,  r = p + delta + lambda e_0,  gap = H_-(b) - p
    K, K1, K2: the factor of L_z that does not contain z, see loss"""
    def __init__(self, fam, region, cell, box):
        b = variable(box, 1)
        beta = fam.beta
        self.b, self.region = b, region
        self.g = g = cell.at(b)
        self.k = k = (1 - b.sq()) * (1, 4)
        self.nonneg = nonneg = {}

        def loss(l, delta, rho, ot):
            """the factor of (o_z - o_t)^2/(beta + o_z Theta_0)^2 in L_z; the three quotients exist only if 0 < delta < rho and h_0 < 1"""
            i, j = delta.inv(), (rho - delta).inv()
            gt = (beta + ot * fam.theta0).inv().sq()
            lm = l * (beta + fam.theta0)
            h0 = lm * ot.sq() * gt * rho * (i * j)                                        # 1/(delta (1 - delta/rho)) = rho/(delta (rho - delta))
            return lm * beta.sq() * gt * (1 - h0).inv()
        if region == 'low':
            Ph, nu, l1, l2, p1, p2, g1, g2, o1, o2 = (g[q] for q in ('Ph', 'nu', 'l1', 'l2', 'p1', 'p2', 'g1', 'g2', 'o1', 'o2'))
            self.Nh = Nh = k * Ph.inv()
            self.d1, self.d2 = (1 - nu) * Ph - p1, nu * Nh - p2
            self.K1, self.K2 = loss(l1, self.d1, g1 - p1, o1), loss(l2, self.d2, g2 - p2, o2)
            self.s1, self.s2 = p1 + nu * Ph, p2 + (1 - nu) * Nh
            self.k1, self.k2 = (1 - nu).sq() * k, nu.sq() * k
            self.e1, self.e2 = g1 + nu * Ph, g2 + (1 - nu) * Nh
        else:
            p, lam, mu = g['p'], g['lambda'], g['mu']
            self.p, self.lam, self.gap, self.mu2 = p, lam, H(b, -1) - p, mu.sq()
            # next to b = 1, where 1/k has no bound, the file has mu = 0, and so g = 0
            self.share = const(0) if mu.v == (0, 0) else (mu * p).sq() * (k * lam).inv()
            nonneg['k lambda - mu^2 p^2'] = k * lam - (mu * p).sq()
            if region == 'mid':
                self.delta, self.rest, self.m = g['delta'], 1 - self.share, g['m']
                self.K = loss(g['l'], g['delta'], g['m'] - p - lam * beta.inv(), g['ot'])     # rho = m - p - lambda/beta
            else:
                self.delta, self.rest, self.m = const(0), const(0), p + lam * beta.inv()      # 27(4): m >= p + lambda/beta
            self.r = p + self.delta + lam * self.rest * (beta * self.rest + fam.nest).inv()
        if fam.singletons:
            u = (3, 4) - b * (1, 2) + RAISE
            nonneg['D(b) on singletons'], nonneg['D(-b) on singletons'] = self.on_E0(u, u)

    def on_E0(self, d, e):
        """what has to be >= 0 for an element d of D(b) on E_0 and the element e of D(-b) at the same label"""
        if self.region == 'low':
            return d - self.e1, e - self.e2                                               # 28(4)
        return d - self.m, self.r * e - self.k                                            # 27(3) and 27(2)


def condition_5(L, B):
    """for 27(5):  q_z - k/p_z,  B_z  and  h_z^2, with part = lambda_z/lambda and i = 1/p_z"""
    e = B.rest * L.eps_u
    e = e * (L.beta * e + L.nest).inv()                                                   # e_z
    part, i = 1 - L.beta * e, (B.p + B.delta * L.eps + B.lam * e).inv()
    return (L.Q(-B.b) - B.k * i, L.d - L.kappa * (B.share * part * (L.beta + B.lam * part * i)),
            L.kappa * (B.mu2 * (B.p * part * i).sq()))


def active_conditions(L, B):
    """the conditions of an active label: name -> a function that has to be >= 0, or two functions, one of which has to be >= 0"""
    g, b = B.g, B.b
    Lz = lambda ot, K: K * (L.o - ot).sq() * L.gz                                         # L_z of (50)
    if B.region == 'low':
        Pt, Nt = L.P(b) + (1 - g['l1']) * L.hat, L.P(-b) + (1 - g['l2']) * L.hat          # P~_z, N~_z
        return {'28(2) P': Pt + g['l1'] * L.cx - Lz(g['o1'], B.K1) - g['Ph'],
                "28(2) P'": Pt - B.s1,
                '28(2) N': Nt + g['l2'] * L.cx - Lz(g['o2'], B.K2) - B.Nh,
                "28(2) N'": Nt - B.s2,
                '28(3) q': (g['p1'] + B.d1 * L.eps) * (L.M(-b) - g['g2']) - B.k1,
                '28(3) m': (g['p2'] + B.d2 * L.eps) * (L.M(b) - g['g1']) - B.k2}
    pi = (L.z - b).sq() * (1, 2) + L.phi + B.gap + RAISE                                  # P_z - p, because P_z - H_-(b) = (z - b)^2/2 + phi_z + 6.4e-5
    q, Bz, h2 = condition_5(L, B)
    E = q * Bz - h2 - L.tau2
    table = {'27(1)': pi,
             '27(2)': B.r * (L.P(-b) + L.hat) - B.k,
             '27(3)': L.M(b) - B.m,
             '27(5) q': q,
             '27(5) B': Bz,
             '27(5)': (E, h2 * L.tau2 * 4 - E.sq())}                                      # (69)
    if B.region == 'mid':
        table['27(4)'] = pi - g['delta'] + g['l'] * L.cx - Lz(g['ot'], B.K)               # (51)
    return table


def passive_conditions(L, B):
    out = {}
    for x, D in L.D.items():
        out['D(b) at ' + x], out['D(-b) at ' + x] = B.on_E0(D(B.b), D(-B.b))
    return out


# ---------------------------------------------------------------- a family
RANGES = {                                                                                # the numbers at the nodes in the file, in units 10^-8
    'active': {'phi': (-INF, INF), 'a': (0, INF), 'root': (0, UNIT), 'o': (1, UNIT), 'u': (1, UNIT)}, 'passive': {'w': (1, INF)},
    'low': {'Ph': (1, INF), 'nu': (1, UNIT - 1), 'l1': (0, UNIT), 'l2': (0, UNIT), 'p1': (1, INF), 'p2': (1, INF),
            'g1': (-INF, INF), 'g2': (-INF, INF), 'o1': (1, UNIT), 'o2': (1, UNIT)},
    'mid': {'p': (1, INF), 'lambda': (1, UNIT), 'l': (0, UNIT), 'mu': (0, INF), 'delta': (1, INF), 'm': (-INF, INF), 'ot': (1, UNIT)},
    'high': {'p': (1, INF), 'lambda': (1, UNIT), 'mu': (0, INF)}}


def cells(kind, data, axis, *other):
    """the cells of a table of the file with the nodes data[axis]; other: its entries that are not given at the nodes"""
    nodes, table = data[axis], {q: data[q] for q in RANGES[kind]}
    need(set(data) == {axis, *other, *table}, 'entries', kind)
    need(len(nodes) > 1 and all(x < y for x, y in zip(nodes, nodes[1:])), 'nodes', kind)
    for q, (lo, hi) in RANGES[kind].items():
        need(len(table[q]) == len(nodes) and all(lo <= x <= hi for x in table[q]), 'numbers at the nodes', kind, q)
    return [Cell(nodes, table, i) for i in range(len(nodes) - 1)]


def within(x, y):
    """the interval x lies in the interval y"""
    return y[0] <= x[0] and x[1] <= y[1]


class Class:
    def __init__(self, data, caps):
        self.active = data['kind'] == 'active'
        need(self.active or data['kind'] == 'passive', 'kind of a class')
        self.cells = cells(data['kind'], data, 'z', 'kind', *['group'] * self.active)
        self.ends, self.group = (data['z'][0], data['z'][-1]), data.get('group')
        need(within(self.ends, (0, UNIT)), 'interval of a class')
        if self.active:
            need(0 <= self.group < len(caps), 'group')
            self.cap = caps[self.group]
            # kappa <= o, kappa <= u, a <= o cap: root is affine on a cell and kappa its square, so the nodes are enough
            need(all(r * r <= min(o, u) * UNIT and a * UNIT <= o * self.cap for a, r, o, u in zip(data['a'], data['root'], data['o'], data['u'])), 'numbers of a class')


def nested(classes):
    """a function of the numbers of active pairs in the groups: not smaller than a_1 + u_1 (a_2 + u_2 (...)) for any order of such pairs.
    This is largest if every pair is at a node, because a and u are affine between two nodes.  classes: those of a family in the file"""
    @cache
    def largest(counts):
        most = 0
        for g, n in enumerate(counts):
            if n:                                                                         # the first pair is in the group g
                rest = largest(counts[:g] + (n - 1,) + counts[g + 1:])
                most = max([most] + [-(-(a * UNIT + u * rest) // UNIT) for c in classes if c.get('group') == g for a, u in zip(c['a'], c['u'])])
        return most
    return largest


class Family:
    def __init__(self, data):
        need(set(data) == {'name', 'singletons', 'beta', 'sigma', 'theta', 'nest', 'caps', 'sets', 'classes', 'low', 'mid', 'high'}, 'entries of a family')
        beta, sigma, theta, caps = (data[q] for q in ('beta', 'sigma', 'theta', 'caps'))
        need(beta > 0 and sigma > theta > 0 and data['nest'] > 0, 'beta, sigma, theta, nest')
        need(all(0 < cap <= sigma - theta for cap in caps), 'caps')
        self.data, self.beta, self.sigma, self.theta0, self.nest = data, *(const((data[q], UNIT)) for q in ('beta', 'sigma', 'theta', 'nest'))
        self.classes, self.sets, largest = [Class(c, caps) for c in data['classes']], {tuple(s) for s in data['sets']}, nested(data['classes'])
        for s in self.sets:
            need(len(s) == len(caps) and min(s) >= 0, 'a list of numbers of pairs')
            need(sum(n * cap for n, cap in zip(s, caps)) <= sigma, 'sum of the caps', s)
            need(largest(s) <= data['nest'], 'nested number', s)

        low, mid, high = data['low'], data['mid'], data['high']
        self.bcells = [(r, x) for r in ('low', 'mid', 'high') for x in cells(r, data[r], 'b')]                        # (region, cell) in the order of b
        self.b0, self.singletons = low['b'][0], data['singletons']
        need((low['b'][-1], mid['b'][-1], high['b'][-1]) == (mid['b'][0], high['b'][0], UNIT), 'low, mid and high do not cover [b0, 1]')
        need(self.b0 >= 0 and self.singletons in (0, 1) and not (self.b0 and self.singletons), 'b0, singletons')
        # the conditions on o_t and on lambda + l are affine too, so the nodes are enough
        need(all(x * (theta + 2 * beta) >= beta * UNIT for x in low['o1'] + low['o2'] + mid['ot']), 'o_t')
        need(all(x + y <= UNIT for x, y in zip(mid['lambda'], mid['l'])), 'lambda + l')
        self.zcells = [(None, 0)] + [(c, i) for c, k in enumerate(self.classes) for i in range(len(k.cells))]         # see search

    @cache                                                                                # every cell of z needs the same ones
    def numbers(self, j, box):
        """the numbers for b on a box of the cell j"""
        return possible(Bnumbers, self, *self.bcells[j], box)

    @cache
    def places(self, x):
        """where a parameter in the interval x can be: the groups with a class that contains x, and None for a passive class"""
        return {c.group for c in self.classes if within(x, c.ends)}

    def fits(self, pairs):
        """parameters in these intervals can be put into the classes such that one of the lists allows the active pairs among them"""
        return any(tuple(groups.count(g) for g in range(len(self.data['caps']))) in self.sets for groups in product(*map(self.places, pairs)))


# ---------------------------------------------------------------- the search over boxes
def halves(x):
    c = (x[0] + x[1]) >> 1
    return (x[0], c), (c, x[1])


def centre(x):
    return (x[0] + x[1]) / (2 * ONE)                                                      # for the messages, and the generator takes its new points from them


def possible(make, *args):
    """make(*args), or None if the box is too large for a quotient in it: then the box has to be cut"""
    try:
        return make(*args)
    except Reject:
        return None


def search(fam, c, i, js):
    """all the conditions for the labels in the cell i of the class c of a family, and for b in its cells js; the number of boxes.
    c = None: the conditions that contain only b; then the cell of z is a point"""
    if c is None:
        zall, label, conditions = (0, 0), lambda box: True, lambda L, B: B.nonneg
    else:
        cls = fam.classes[c]
        zcell = cls.cells[i]
        zall = zcell.interval
        make, conditions = (Label, active_conditions) if cls.active else (Passive, passive_conditions)
        label = cache(lambda box: possible(make, fam, cls, zcell, box))
    total = 0
    for j in js:
        region, bcell = fam.bcells[j]
        todo, count = [(zall, bcell.interval, None)], 0
        while todo:
            zbox, bbox, names = todo.pop()
            count += 1
            where = fam.data['name'], region, 'z', centre(zbox), 'b', centre(bbox)
            need(count < MAX_BOXES, *where, names)
            L, B = label(zbox), fam.numbers(j, bbox)
            if not (L and B):
                todo += [(zbox, x, names) for x in halves(bbox)] if L else [(x, bbox, names) for x in halves(zbox)]
                continue
            failed = {}                                                                   # name -> function that may be negative on the box
            for n, fs in conditions(L, B).items():
                if names and n not in names:                                              # proved on a larger box
                    continue
                fs = fs if isinstance(fs, tuple) else (fs,)
                f = max(fs, key=lambda f: f.v[0])
                if f.v[0] < 0:
                    best = max(f.c[1] for f in fs)                                        # < 0: false at the centre, no cut helps
                    need(best >= 0, *where, n, best / ONE)
                    failed[n] = f
            if failed:                                                                    # cut where the worst one varies more; every cut is correct
                f, names = min(failed.values(), key=lambda f: f.v[0]), list(failed)
                in_z, in_b = (max(-d[0], d[1]) if d else 0 for d in (f.z, f.b))
                todo += [(x, bbox, names) for x in halves(zbox)] if in_z >= in_b else [(zbox, x, names) for x in halves(bbox)]
        total += count
    return total


def check(name):
    """all the conditions of a family; the number of boxes"""
    fam = FAMILIES[name]
    return sum(search(fam, c, i, range(len(fam.bcells))) for c, i in fam.zcells)


def covered(families, start, first=(), left=()):
    """every five parameters in [start, 1), for (T2) with one more in the interval first, fit one of the families, but for those that lie, in
    increasing order, in the five intervals left.  The ends of the classes and of left cut [start, 1) into intervals; the number of sets of five"""
    cuts = sorted({x for y in (*(c.ends for f in families for c in f.classes), *left) for x in y} | {start, UNIT})
    parts, families = [p for p in zip(cuts, cuts[1:]) if p[0] >= start], list(families)
    for count, five in enumerate(combinations_with_replacement(parts, 5), 1):             # in increasing order
        if left and all(map(within, five, left)):
            continue
        j = next((j for j, f in enumerate(families) if f.fits(first + five)), None)
        need(j is not None, 'not covered', *first, *five)
        families.insert(0, families.pop(j))                                               # the next five are similar: this family is tried first
    return count


def coverage(families):
    """the second check for (T1), and for (T2) with z0 in each interval [x, y] between the numbers b0 of the families: the numbers of sets of five"""
    t1, t2 = ([f for f in families if f.singletons == x] for x in (1, 0))
    ends = sorted({min(f.b0, LAST) for f in t2} | {0, LAST})
    return covered(t1, 0, left=LEFT), [covered([f for f in t2 if f.b0 == x], x, first=((x, y),)) for x, y in zip(ends, ends[1:])]


FAMILIES = {}


TYPES = {'name': str, 'kind': str, 'families': dict, 'classes': dict, 'low': dict, 'mid': dict, 'high': dict}              # in the file; everything else is an integer


def entry(pairs):
    """an object of the file: no key twice, the families, the classes, the sets and the caps are lists, and every value has its type"""
    out = dict(pairs)
    need(len(out) == len(pairs), 'a key twice', *out)
    for q, v in pairs:
        need(type(v) is list or q not in ('families', 'classes', 'sets', 'caps'), 'not a list', q)
        for x in v if type(v) is list else [v]:
            for y in x if q == 'sets' else [x]:
                need(type(y) is TYPES.get(q, int), 'wrong value', q, y)
    return out


def load(raw):
    data = json.loads(raw, object_pairs_hook=entry)
    families = data['families']
    need(len(data) == 1, 'entries of the file')
    need(len({f['name'] for f in families}) == len(families), 'two families with one name')
    FAMILIES.update((f['name'], Family(f)) for f in families)


def main(argv):
    try:
        jobs = int(argv[argv.index('--jobs') + 1]) if '--jobs' in argv else 1
        with open(argv[1], 'rb') as file:
            raw = file.read()
        print('SHA-256', hashlib.sha256(raw).hexdigest())
        load(raw)
        t1, t2 = coverage(FAMILIES.values())
        print('(T1): sets of five intervals, all but LEFT fit a family:', t1)
        print('(T2): sets of five intervals for each interval of z0, all fit a family:', *t2)
        with ProcessPoolExecutor(jobs, initializer=load, initargs=(raw,)) as pool:        # all the processes get the bytes with this hash
            for name, boxes in zip(FAMILIES, pool.map(check, FAMILIES)):
                print('family', name, 'boxes', boxes, flush=True)
    except Exception as e:                                                                # whatever goes wrong, nothing is proved
        print('REJECTED', *(e.args if isinstance(e, Reject) else [repr(e)]))
        return 1
    print('VERIFIED')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
