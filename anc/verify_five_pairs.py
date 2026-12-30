"""VERIFIER of the certificate five_pairs.json: I3322 <= 1/4 if a party has at most four pairs, or at most five and the smallest parameter.

What is checked is Lemma 31 of the paper "The maximum of the I3322 Bell inequality up to local dimension eleven is 1/4".  Statements and
equations have the numbers of the paper; 27(5) is condition (5) of Lemma 27.  The file holds some families.  For each family the
conditions of Lemma 27 or of Lemma 28 hold for every z in its classes, for b = 0 and for every b in [from, 1); and every five numbers in
(0, 1) fit one of the families.  Theorem 17 follows from this, as said at the end of Section 10.7.

Arithmetic: intervals whose ends are integers in units 2^-60, always rounded outwards.  Python standard library only; nothing is
imported from the generator.  Exit code 0 and the line VERIFIED only if every check passes; exit code 1 and the line REJECTED if
one fails or an exception occurs; a run that is stopped from outside prints neither.  REJECTED alone does not say that Lemma 31 is
false: the search over boxes may have stopped.

The file: integers in units 10^-8.  A family has beta, sigma, theta, from, its classes and its numbers for b.  All functions of z and
of b are given by their values at nodes and are affine between two nodes; the node "a*" is sqrt(3)/2.
  active class:   cap, nodes z, and at the nodes phi, a, root, o:   f = H_+ - phi,  kappa = root^2,  eps = 1 - kappa/o.
  passive class:  nodes z, and at the nodes the weight w of the label z; the weight of -z is (1 - z^2)/(4 w).
  zero  b = 0       Lemma 28, one node (not in the file if from = 0):  Ph, nu, l1, l2, p1, p2, g1, g2, o1, o2
  low   [from, b1]  Lemma 28 (not in the file if mid starts at from):  the same numbers
  mid   [b1, b2]    Lemma 27 with delta > 0:  p, lambda, l, mu, delta, m, ot
  left  [b2, a*]    Lemma 27 with l = delta = 0, m = p + 1/beta and the other numbers (64), which are not in the file:
  right [a*, b3]    p = H_-(b), lambda = 1, and mu = 1 on the left, mu = k^(1/2)/p on the right
  high  [b3, 1]     Lemma 27 with l = delta = 0, m = p + lambda/beta:  p, lambda, mu
What eps and the part (1 - g) of lambda gain in Lemma 27 is used only in the region mid.  Two groups of conditions are checked that the
lemmas do not need: 27(1) also in the region mid, and those named 28(2) with a prime.

Names here and in the paper:  beta, sigma, theta, from = gamma, Sigma, Theta_0, b_0;  root, o, w = kappa^(1/2), omega, alpha;
o_t (ot), o1, o2 = the three omega with a bar;  Ph, Nh and P~, N~ = P, N with a hat and with a tilde;  c^ = c with a hat;
e_0, e_z, h_z = eta_0, eta_z, mu_z;  W1, mu1, A2, A1, A0 = tau_1, mu_1, Q_xx, Q_xy, Q_yy, and in near_star
sigma is the final sigma of Section 10.6, the slope of kappa_z^(1/2).

Usage:  python verify_five_pairs.py CERT.json [--jobs N]
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations_with_replacement
from math import isqrt

U = 60
ONE = 1 << U
UNIT = 10 ** 8
INF = float('inf')                                                # "no bound" in RANGES, "no class" in cheapest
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


def root(x):
    need(x[0] >= 0, 'root of a number that may be negative')
    return isqrt(x[0] << U), isqrt(x[1] << U) + 1                 # isqrt rounds down


STAR = root(ratio(3, 4))                                          # a* = sqrt(3)/2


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

    __radd__ = __add__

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

    __rmul__ = __mul__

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
    """the function v -> D(x; w, v) = 5/4 - w - x/2 - v (x - 1/2) of Section 10.5, for a label x and its weight w"""
    e, g = (5, 4) - w - x * (1, 2), x - (1, 2)
    return lambda v: e - v * g


# ---------------------------------------------------------------- the numbers of a family at a box
LEMMA_28 = 'zero', 'low'                                                                  # the regions of b with the numbers of Lemma 28


def node(x):
    return STAR if x == 'a*' else ratio(x, UNIT)


class Cell:
    """the functions of a table on the cell i of its nodes: y0 + s (x - x0), with the value y0 at the node x0 and the slope s"""
    def __init__(self, nodes, table, i):
        self.nodes, self.values = nodes[i:i + 2], {q: y[i:i + 2] for q, y in table.items()}
        x0, x1 = fixed(node(self.nodes[0])), fixed(node(self.nodes[-1]))
        self.x0, self.interval = x0, (x0.v[0], x1.v[1])                                   # outwards: the two cells next to a* overlap
        d = (x1 - x0).inv() if len(self.nodes) == 2 else const(0)                         # one node: a cell that is a point
        self.f = {q: (const((y[0], UNIT)), d * (y[-1] - y[0], UNIT)) for q, y in self.values.items()}

    def at(self, x):
        """the functions on the box of the coordinate x"""
        return {q: y0 + s * (x - self.x0) for q, (y0, s) in self.f.items()}


class Label:
    """the quantities of an active label z that do not contain b:  kappa,  tau2 = tau_z^2,  hat = c^_z,  cx = 1/(beta + x_z),
    gz = 1/(beta + o_z Theta_0)^2,  eps = 1 - kappa_z/o_z,  and f_z, d_z: f.inv() and d.inv() are also the checks of f_z > 0 and d_z > 0"""
    def __init__(self, fam, cls, cell, box):
        z = variable(box, 0)
        g = cell.at(z)
        beta, rest = fam.beta, fam.sigma - (cls.cap, UNIT)
        self.beta, self.sigma = beta, fam.sigma
        self.z, self.phi, self.o, self.root, self.slope = z, g['phi'], g['o'], g['root'], cell.f['root'][1]
        self.left = cell.interval[1] <= STAR[1]                                          # z <= a* on the whole cell
        self.central, self.phi_nonneg = 'a*' in cell.nodes, min(cell.values['phi']) >= 0
        s2 = (1 - z.sq()) * (1, 4)                                                       # s_z^2/4
        self.f = f = H(z, 1) - g['phi']
        i = f.inv()
        self.kappa = g['root'].sq()
        self.eps = (g['o'] - self.kappa) * g['o'].inv()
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
        beta, one = fam.beta, const(1)
        self.b, self.region = b, region
        self.g = g = cell.at(b)                                                           # empty on left and right
        self.k = k = (1 - b.sq()) * (1, 4)
        self.nonneg = nonneg = {}

        def loss(l, delta, rho, ot):
            """the factor of (o_z - o_t)^2/(beta + o_z Theta_0)^2 in L_z; the three quotients exist only if 0 < delta < rho and h_0 < 1"""
            i, j = delta.inv(), (rho - delta).inv()
            gt = (beta + ot * fam.theta0).inv().sq()
            lm = l * (beta + fam.theta0)
            h0 = lm * ot.sq() * gt * rho * (i * j)                                        # 1/(delta (1 - delta/rho)) = rho/(delta (rho - delta))
            return lm * beta.sq() * gt * (1 - h0).inv()
        if region in LEMMA_28:
            Ph, nu, l1, l2, p1, p2, g1, g2, o1, o2 = (g[q] for q in ('Ph', 'nu', 'l1', 'l2', 'p1', 'p2', 'g1', 'g2', 'o1', 'o2'))
            self.Nh = Nh = k * Ph.inv()
            self.d1, self.d2 = (1 - nu) * Ph - p1, nu * Nh - p2
            self.K1, self.K2 = loss(l1, self.d1, g1 - p1, o1), loss(l2, self.d2, g2 - p2, o2)
            self.s1, self.s2 = p1 + nu * Ph, p2 + (1 - nu) * Nh
            self.k1, self.k2 = (1 - nu).sq() * k, nu.sq() * k
            self.e1, self.e2 = g1 + nu * Ph, g2 + (1 - nu) * Nh
        else:
            self.delta = self.rest = const(0)                                             # only mid has others
            if region in ('left', 'right'):                                               # (64): mu = 1, or mu = k^(1/2)/p; g <= 1 is proved there
                p, lam, self.gap = H(b, -1), one, const(0)
                self.mu2, self.share = (one, p.sq() * k.inv()) if region == 'left' else (k * p.inv().sq(), one)
            else:
                p, lam, mu = g['p'], g['lambda'], g['mu']
                self.gap, self.mu2 = H(b, -1) - p, mu.sq()
                # next to b = 1, where 1/k has no bound, the file has mu = 0, and so g = 0
                self.share = const(0) if mu.v == (0, 0) else (mu * p).sq() * (k * lam).inv()
                nonneg['k lambda - mu^2 p^2'] = k * lam - (mu * p).sq()
            self.p, self.lam, self.m = p, lam, p + lam * beta.inv()                       # 27(4): m >= p + lambda/beta
            if region == 'mid':
                self.delta, self.rest, self.m = g['delta'], 1 - self.share, g['m']
                self.K = loss(g['l'], g['delta'], g['m'] - p - lam * beta.inv(), g['ot']) # rho = m - p - lambda/beta
            self.r = p + self.delta + lam * self.rest * (beta * self.rest + fam.sigma).inv()
        u = (3, 4) - b * (1, 2)
        nonneg['D(b) on singletons'], nonneg['D(-b) on singletons'] = self.on_E0(u, u)

    def on_E0(self, d, e):
        """what has to be >= 0 for an element d of D(b) on E_0 and the element e of D(-b) at the same label"""
        if self.region in LEMMA_28:
            return d - self.e1, e - self.e2                                               # 28(4)
        return d - self.m, self.r * e - self.k                                            # 27(3) and 27(2)


def condition_5(L, B):
    """for 27(5):  q_z - k/p_z,  B_z  and  h_z^2, with part = lambda_z/lambda and i = 1/p_z"""
    e = B.rest * L.eps
    e = e * (L.beta * e + L.sigma).inv()                                                  # e_z
    part, i = 1 - L.beta * e, (B.p + B.delta * L.eps + B.lam * e).inv()
    return (L.Q(-B.b) - B.k * i, L.d - L.kappa * (B.share * part * (L.beta + B.lam * part * i)),
            L.kappa * (B.mu2 * (B.p * part * i).sq()))


def active_conditions(L, B):
    """the conditions of an active label: name -> a function that has to be >= 0, or two functions, one of which has to be >= 0"""
    g, b = B.g, B.b
    Lz = lambda ot, K: K * (L.o - ot).sq() * L.gz                                         # L_z of (50)
    if B.region in LEMMA_28:
        Pt, Nt = L.P(b) + (1 - g['l1']) * L.hat, L.P(-b) + (1 - g['l2']) * L.hat          # P~_z, N~_z
        return {'28(2) P': Pt + g['l1'] * L.cx - Lz(g['o1'], B.K1) - g['Ph'],
                "28(2) P'": Pt - B.s1,
                '28(2) N': Nt + g['l2'] * L.cx - Lz(g['o2'], B.K2) - B.Nh,
                "28(2) N'": Nt - B.s2,
                '28(3) q': (g['p1'] + B.d1 * L.eps) * (L.M(-b) - g['g2']) - B.k1,
                '28(3) m': (g['p2'] + B.d2 * L.eps) * (L.M(b) - g['g1']) - B.k2}
    pi = (L.z - b).sq() * (1, 2) + L.phi + B.gap                                          # P_z - p, by (63)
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
    if B.region in ('left', 'right'):                                                     # what Section 10.6 proves
        if L.phi_nonneg:
            del table['27(1)']                                                            # by (63): pi = (z - b)^2/2 + phi_z
        if L.central:
            del table['27(5) q']                                                          # by (65)
            if near_star(L, B, Bz):
                del table['27(5)']                                                        # by (68)
    return table


def passive_conditions(L, B):
    out = {}
    for x, D in L.D.items():
        out['D(b) at ' + x], out['D(-b) at ' + x] = B.on_E0(D(B.b), D(-B.b))
    return out


def near_star(L, B, Bz):
    """the last inequality of 27(5) in the form (68), on a box in one of the four quadrants around (a*, a*); there phi = 0.
    False: (68) does not give it on this box"""
    z, b, f, p, Bz, kr = (fixed(g.v) for g in (L.z, B.b, L.f, B.p, Bz, L.root))         # kr = kappa^(1/2)
    star, sigma = fixed(STAR), L.slope                                                    # kr = 1 + sigma x
    G = lambda t: ((t + star).sq() - 1) * (1, 4)
    s = lambda t: fixed(root((1 - t.sq()).v))
    W1 = (z + star + 1 - (z + star) * (s(z) + (1, 2)).inv()) * (2 * f).inv()
    mu1 = const(0) if B.region == 'left' else (b + star - 1 - (b + star) * (s(b) + (1, 2)).inv()) * (2 * p).inv()
    A2 = ((1, 2) + G(z) * f.inv()) * Bz - (sigma - W1).sq()
    A0 = ((1, 2) + G(b) * p.inv()) * Bz - (mu1 * kr).sq()
    A1 = -Bz * (1, 2) - (sigma - W1) * mu1 * kr
    if min(A2.v[0], A0.v[0], Bz.v[0]) < 0:
        return False
    if L.left != (B.region == 'left'):                                                    # x y <= 0 in this quadrant
        A1 = -A1
    return A1.v[0] >= 0 or A1.sq().v[1] <= (A2 * A0).v[0]


# ---------------------------------------------------------------- a family
LOW = {'Ph': (1, INF), 'nu': (1, UNIT - 1), 'l1': (0, UNIT), 'l2': (0, UNIT), 'p1': (1, INF), 'p2': (1, INF),
       'g1': (-INF, INF), 'g2': (-INF, INF), 'o1': (1, UNIT), 'o2': (1, UNIT)}
RANGES = {                                                                                # the numbers at the nodes in the file, in units 10^-8
    'active': {'phi': (-INF, INF), 'a': (0, INF), 'root': (0, UNIT), 'o': (1, UNIT)}, 'passive': {'w': (1, INF)}, 'zero': LOW, 'low': LOW,
    'mid': {'p': (1, INF), 'lambda': (1, UNIT), 'l': (0, UNIT), 'mu': (0, INF), 'delta': (1, INF), 'm': (-INF, INF), 'ot': (1, UNIT)},
    'high': {'p': (1, INF), 'lambda': (1, UNIT), 'mu': (0, INF)}}


def cells(kind, data, axis, *other):
    """the cells of a table of the file with the nodes data[axis]; other: its entries that are not given at the nodes"""
    nodes, table = data[axis], {q: data[q] for q in RANGES[kind]}
    need(set(data) == {axis, *other, *table}, 'entries', kind)
    need(len(nodes) > (kind != 'zero') and all(node(x)[1] < node(y)[0] for x, y in zip(nodes, nodes[1:])), 'nodes', kind)
    for q, (lo, hi) in RANGES[kind].items():
        need(len(table[q]) == len(nodes) and all(lo <= x <= hi for x in table[q]), 'numbers at the nodes', kind, q)
    return [Cell(nodes, table, i) for i in range(max(1, len(nodes) - 1))]


class Family:
    def __init__(self, data):
        regions = [r for r in ('zero', 'low', 'mid', 'high') if r in data]
        need(set(data) == {'name', 'beta', 'sigma', 'theta', 'from', 'classes', *regions}, 'entries of a family')
        beta, sigma, theta = (data[q] for q in ('beta', 'sigma', 'theta'))
        need(beta > 0 and sigma > theta > 0, 'beta, sigma, theta')
        need(data['from'] >= 0 and ('zero' in data) == (data['from'] > 0), 'from, zero')
        self.data, self.beta, self.sigma, self.theta0 = data, const((beta, UNIT)), const((sigma, UNIT)), const((theta, UNIT))
        self.classes = [Class(c) for c in data['classes']]
        need(all(0 < c.cap <= sigma - theta for c in self.classes if c.active), 'caps')
        b2, b3 = data['mid']['b'][-1], data['high']['b'][0]
        need(UNIT <= 2 * b2 and node(b2)[1] < STAR[0] and STAR[1] < node(b3)[0], 'a* between mid and high')
        self.bcells = []                                                                  # (region, cell) in the order of b
        for region in regions:
            t = data[region]
            if region == 'high':
                self.bcells += ('left', Cell([b2, 'a*'], {}, 0)), ('right', Cell(['a*', b3], {}, 0))
            self.bcells += [(region, x) for x in cells(region, t, 'b')]
            # the conditions on o_t and on lambda + l are affine too, so the nodes are enough
            need(all(x * (theta + 2 * beta) >= beta * UNIT for q in ('o1', 'o2', 'ot') if q in t for x in t[q]), 'o_t', region)
            need(region != 'mid' or all(x + y <= UNIT for x, y in zip(t['lambda'], t['l'])), 'lambda + l')
        ends = [(x.nodes[0], x.nodes[-1]) for _, x in self.bcells]
        gaps = [(x, y) for (_, x), (y, _) in zip(ends, ends[1:]) if x != y]
        need(ends[0][0] == 0 and gaps == [(0, data['from'])] * (data['from'] > 0) and ends[-1][1] == UNIT, 'the cells do not cover b = 0 and [from, 1]')
        self.zcells = [(None, 0)] + [(c, i) for c, k in enumerate(self.classes) for i in range(len(k.cells))]         # see search

    @cache                                                                                # every cell of z needs the same ones
    def numbers(self, j, box):
        """the numbers for b on a box of the cell j"""
        return possible(Bnumbers, self, *self.bcells[j], box)


class Class:
    def __init__(self, data):
        self.active, nodes = data['kind'] == 'active', data['z']
        need(self.active or data['kind'] == 'passive' and 'a*' not in nodes, 'kind of a class')
        self.cells = cells(data['kind'], data, 'z', *(('kind', 'cap') if self.active else ('kind',)))
        self.first, self.last, self.cap = nodes[0], nodes[-1], data.get('cap', 0)         # the cap of a passive class is 0
        need(0 <= self.first and self.last <= UNIT, 'interval of a class')
        if self.active:
            # kappa <= o, a <= o cap: root is affine on a cell and kappa its square, so the nodes are enough
            need(all(r * r <= o * UNIT and a * UNIT <= o * self.cap for a, r, o in zip(data['a'], data['root'], data['o'])), 'numbers of a class')
            if 'a*' in nodes:                                                             # what (65) to (68) need on the two cells next to a*
                j = nodes.index('a*')
                need(data['phi'][j - 1:j + 2] == [0, 0, 0] and data['root'][j] == UNIT and 2 * nodes[j - 1] >= UNIT, 'numbers at a*')


# ---------------------------------------------------------------- the search over boxes
def halves(x):
    c = (x[0] + x[1]) >> 1
    return (x[0], c), (c, x[1])


def centre(x):
    return (x[0] + x[1]) / (2 * ONE)                                                      # for the messages, and the generator takes its new points from them


def possible(make, *args):
    """make(*args), or None if the box is too large for a quotient or a root in it: then the box has to be cut"""
    try:
        return make(*args)
    except Reject:
        return None


def search(fam, c, i, js):
    """all the conditions for the labels in the cell i of the class c of a family, and for b in its cells js; the number of boxes.
    c = None: the conditions that contain only b; then the cell of z is a point"""
    if c is None:
        zcell, label, conditions = Cell([0], {}, 0), lambda box: True, lambda L, B: B.nonneg
    else:
        cls = fam.classes[c]
        zcell = cls.cells[i]
        make, conditions = (Label, active_conditions) if cls.active else (Passive, passive_conditions)
        label = cache(lambda box: possible(make, fam, cls, zcell, box))
    total = 0
    for j in js:
        region, bcell = fam.bcells[j]
        todo, count = [(zcell.interval, bcell.interval, None)], 0
        while todo:
            zbox, bbox, names = todo.pop()
            count += 1
            where = fam.data['name'], region, 'z', centre(zbox), 'b', centre(bbox)
            need(count < MAX_BOXES, *where, names)
            L, B = label(zbox), fam.numbers(j, bbox)
            if not (L and B):
                todo += [(zbox, x, names) for x in halves(bbox)] if L else [(x, bbox, names) for x in halves(zbox)]
                continue
            failed = []                                                                   # failed: (lower bound, name, function)
            for n, fs in conditions(L, B).items():
                if names and n not in names:                                              # proved on a larger box
                    continue
                fs = fs if isinstance(fs, tuple) else (fs,)
                low, f = max(((f.v[0], f) for f in fs), key=lambda x: x[0])
                if low < 0:
                    best = max(f.c[1] for f in fs)                                        # < 0: false at the centre, no cut helps
                    need(best >= 0, *where, n, best / ONE)
                    failed.append((low, n, f))
            if failed:                                                                    # cut where the worst one varies more; every cut is correct
                f, names = min(failed, key=lambda x: x[0])[2], [n for _, n, _ in failed]
                in_z, in_b = (max(-d[0], d[1]) if d else 0 for d in (f.z, f.b))
                todo += [(x, bbox, names) for x in halves(zbox)] if in_z >= in_b else [(zbox, x, names) for x in halves(bbox)]
        total += count
    return total


def check(name):
    """all the conditions of a family; the number of boxes"""
    fam = FAMILIES[name]
    return sum(search(fam, c, i, range(len(fam.bcells))) for c, i in fam.zcells)


def covered(families):
    """every five parameters in (0, 1) fit a family; the ends of all the classes cut (0, 1) into intervals.  They fit if "from" is not
    larger than the smallest one, each is in a class, and the sum of the caps of these classes (0 for a passive one) is at most sigma"""
    cuts = sorted({x for f in families for c in f.classes for x in (c.first, c.last)} | {0, UNIT})
    parts = list(zip(cuts, cuts[1:]))
    price = [(f.data['from'], f.data['sigma'], [cheapest(f, *p) for p in parts]) for f in families]
    count = 0
    for five in combinations_with_replacement(range(len(parts)), 5):                      # in increasing order
        count += 1
        need(any(start <= parts[five[0]][0] and sum(caps[i] for i in five) <= sigma for start, sigma, caps in price),
             'not covered', *(parts[i] for i in five))
    return count


def cheapest(fam, x, y):
    """the least cap among the classes that contain the interval [x, y]"""
    return min((c.cap for c in fam.classes if c.first <= x and y <= c.last), default=INF)


FAMILIES = {}


def entry(pairs):
    """an object of the file: no key twice, the families and the classes are lists, names are strings, and every number is an integer"""
    out = dict(pairs)
    need(len(out) == len(pairs), 'a key twice', *out)
    for q, v in pairs:
        need(type(v) is list or q not in ('families', 'classes'), 'not a list', q)
        for x in v if isinstance(v, list) else [v]:
            need(type(x) is str if q in ('name', 'kind') else type(x) in (int, dict) or (q, x) == ('z', 'a*'), 'wrong value', q, x)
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
        print('sets of five intervals, all fit a family:', covered(FAMILIES.values()))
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
