"""VERIFIER of contact_family.json: Lemmas 32 and 40 of the paper.

They give I3322 <= beta_12 if a party has five pairs, one with its parameter in [.805, .857] and four with parameters in [.8622, 1), and any
singletons; the other party is arbitrary.  This is the case that verify_families.py leaves out.  Its bound for the other cases is
1/4 + 6.4e-5, and here it is also checked that beta_12 is above it.

beta_12 = e - 1, where (c_1 ... c_11, y_1 ... y_12, e) is the zero of the system (70), (71) near the numbers of the file; its existence is
proved here with Krawczyk's operator.  z_i = c_2i (i = 1..5), b_i = c_{2i+1} (i = 0..5), z_0 = 1.

The family has numbers gamma, cap of the two zones, N_1 ... N_5, NB, XM and functions of z on the two zones 'end' and 'main' (f, r, a, o;
kappa = r^2) and of b on 'plain' = [.7, 1] (p, l, h; lambda = l^2, g = h^2), 'third' = [.46, .7] (rho, t1, t2), 'low' = [0, .46] (u).
On a cell between two nodes a function is the cubic polynomial with the given values and slopes at the ends.  z_1 ... z_5, b_0 ... b_5 are
nodes; the entries that the chain determines are null in the file and are computed here (Family.dependent).
Names here and in the paper:  N_i, NB, XM = n_{2i+1}, n_0, X;  'end', 'main' = J_1, J_2;  r, o = kappa^(1/2), omega;  rho = varrho;  u = the h of (87).

At the points (z_i, b_i), (z_{i+1}, b_i) and b_0, z_i one of the conditions is an equality and its gradient is 0 (Lemma 38; here it is
only checked that the enclosures contain 0).  On a small box with such a point at a corner the condition follows from its second
derivatives, everywhere else from the value at the centre of the box and bounds for the first derivatives.

Arithmetic: intervals whose ends are integers in units 2^-128, rounded outwards.  Python standard library only.
Usage:  python verify_contact.py FILE.json [--jobs N]
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import isqrt

U = 128
ONE = 1 << U
UNIT, FINE = 10 ** 10, 10 ** 40                                   # units of the numbers of the family and of the chain
MAX_BOXES = 60000                                                 # for one cell of z and one of b; it only limits the time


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
    return -x[1], -x[0]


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


def scale(x, n):
    return (x[0] * n, x[1] * n) if n >= 0 else (x[1] * n, x[0] * n)


def half(x):
    return x[0] >> 1, -(-x[1] >> 1)


def size(x):
    return max(-x[0], x[1])


def total(xs):
    xs = list(xs)
    return sum(x[0] for x in xs), sum(x[1] for x in xs)


ZERO, UNITY, HALF = (0, 0), (ONE, ONE), (ONE >> 1, ONE >> 1)


# ---------------------------------------------------------------- the chain
class Chain:
    """encloses a zero of the 24 equations of an open chain with 12 vertices, c_0 = 1, c_12 = 0:
    D_r y_r = (s_{r-1} y_{r-1} + s_r y_{r+1})/2,   D_r = e - c_{r-1} c_r - (c_{r-1} - c_r)/2 - [r = 12]/2,   r = 1 ... 12
    s_r (y_r^2 (c_{r-1} - 1/2) + y_{r+1}^2 (c_{r+1} + 1/2)) = y_r y_{r+1} c_r,   r = 1 ... 11,     sum y_r^2 = 1"""
    RADIUS = ONE // 10 ** 30

    def __init__(self, data):
        mid = [ratio(int(t), FINE) for t in (*data['c'], *data['y'], data['e'])]
        need(len(mid) == 24, 'numbers of the chain')
        box = [(x[0] - self.RADIUS, x[1] + self.RADIUS) for x in mid]
        F, J = self.system(mid)[0], self.system(box)[1]           # J: intervals for the derivatives on the box
        C = self.approximate_inverse([[(q[0] + q[1]) / (2 * ONE) for q in row] for row in J])
        new = []
        for i in range(24):                                       # Krawczyk: m - C F(m) + (1 - C J)(X - m)
            t = sub(mid[i], total(mul(C[i][j], F[j]) for j in range(24)))
            for j in range(24):
                w = sub(UNITY if i == j else ZERO, total(mul(C[i][l], J[l][j]) for l in range(24)))
                r = size(sub(box[j], mid[j]))
                t = add(t, mul(w, (-r, r)))
            new.append(t)
        need(all(x[0] < t[0] and t[1] < x[1] for x, t in zip(box, new)), 'no zero of the chain system proved')
        self.c, self.y, self.e = [UNITY, *new[:11], ZERO], [ZERO, *new[11:23], ZERO], new[23]
        self.s = [ZERO, *(root(sub(UNITY, square(t))) for t in self.c[1:12]), ZERO]
        need(all(t[0] > 0 for t in self.y[1:13]) and all(0 < t[0] and t[1] < ONE for t in self.c[1:12]), 'signs of the chain')

    @staticmethod
    def system(x):
        """the 24 functions and their derivatives; variables 0..10: c_1..c_11, 11..22: y_1..y_12, 23: e"""
        c, y, e = [UNITY, *x[:11], ZERO], [ZERO, *x[11:23], ZERO], x[23]
        s = [ZERO, *(root(sub(UNITY, square(t))) for t in c[1:12]), ZERO]
        ds = [ZERO, *(neg(mul(c[r], inverse(s[r]))) for r in range(1, 12)), ZERO]
        F, J = [], [[ZERO] * 24 for _ in range(24)]

        def put(i, kind, r, value):
            if kind == 'e' or 1 <= r <= (11 if kind == 'c' else 12):
                j = {'c': r - 1, 'y': 10 + r, 'e': 23}[kind]
                J[i][j] = add(J[i][j], value)
        for r in range(1, 13):
            i = r - 1
            D = sub(sub(sub(e, mul(c[r - 1], c[r])), half(sub(c[r - 1], c[r]))), HALF if r == 12 else ZERO)
            F.append(sub(mul(D, y[r]), half(add(mul(s[r - 1], y[r - 1]), mul(s[r], y[r + 1])))))
            put(i, 'e', 0, y[r])
            put(i, 'y', r, D)
            put(i, 'y', r - 1, neg(half(s[r - 1])))
            put(i, 'y', r + 1, neg(half(s[r])))
            put(i, 'c', r - 1, sub(neg(mul(add(c[r], HALF), y[r])), half(mul(ds[r - 1], y[r - 1]))))
            put(i, 'c', r, sub(neg(mul(sub(c[r - 1], HALF), y[r])), half(mul(ds[r], y[r + 1]))))
        for r in range(1, 12):
            i = 11 + r
            A, B = sub(c[r - 1], HALF), add(c[r + 1], HALF)
            S = add(mul(square(y[r]), A), mul(square(y[r + 1]), B))
            F.append(sub(mul(s[r], S), mul(mul(y[r], y[r + 1]), c[r])))
            put(i, 'c', r - 1, mul(s[r], square(y[r])))
            put(i, 'c', r + 1, mul(s[r], square(y[r + 1])))
            put(i, 'c', r, sub(mul(ds[r], S), mul(y[r], y[r + 1])))
            put(i, 'y', r, sub(scale(mul(s[r], mul(y[r], A)), 2), mul(y[r + 1], c[r])))
            put(i, 'y', r + 1, sub(scale(mul(s[r], mul(y[r + 1], B)), 2), mul(y[r], c[r])))
        F.append(sub(total(square(t) for t in y[1:13]), UNITY))
        for r in range(1, 13):
            put(23, 'y', r, scale(y[r], 2))
        return F, J

    @staticmethod
    def approximate_inverse(A):
        """in floating point (any matrix is allowed in Krawczyk's operator), as exact intervals"""
        n = len(A)
        M = [row[:] + [float(i == j) for j in range(n)] for i, row in enumerate(A)]
        for i in range(n):
            p = max(range(i, n), key=lambda k: abs(M[k][i]))
            M[i], M[p] = M[p], M[i]
            M[i] = [t / M[i][i] for t in M[i]]
            for k in range(n):
                if k != i and M[k][i]:
                    q = M[k][i]
                    M[k] = [t - q * w for t, w in zip(M[k], M[i])]
        return [[(int(t * 2 ** 60) << U - 60,) * 2 for t in row[n:]] for row in M]


# ---------------------------------------------------------------- functions on a box
def plus(x, y):
    return y if x is None else x if y is None else add(x, y)


def minus(x, y):
    return x if y is None else neg(y) if x is None else sub(x, y)


def times(x, y):
    return None if x is None or y is None else mul(x, y)


class Fn:
    """A function on the box: c contains its value at the centre, v all its values, z and b all the values of its two partial derivatives,
    each times the half-width of the box (None: identically 0)."""
    __slots__ = 'c', 'v', 'z', 'b'

    def __init__(self, c, v, z=None, b=None):
        r = (size(z) if z else 0) + (size(b) if b else 0)
        self.c, self.v, self.z, self.b = c, (max(c[0] - r, v[0]), min(c[1] + r, v[1])), z, b

    def __add__(self, o):
        return Fn(add(self.c, o.c), add(self.v, o.v), plus(self.z, o.z), plus(self.b, o.b))

    def __sub__(self, o):
        return Fn(sub(self.c, o.c), sub(self.v, o.v), minus(self.z, o.z), minus(self.b, o.b))

    def __mul__(self, o):
        return Fn(mul(self.c, o.c), mul(self.v, o.v), plus(times(self.z, o.v), times(self.v, o.z)), plus(times(self.b, o.v), times(self.v, o.b)))

    def sq(self):
        two = scale(self.v, 2)
        return Fn(square(self.c), square(self.v), times(two, self.z), times(two, self.b))

    def inv(self):
        """1/self; a check that the function is positive"""
        w = inverse(self.v)
        d = neg(square(w))
        return Fn(inverse(self.c), w, times(d, self.z), times(d, self.b))

    @classmethod
    def fixed(cls, x):
        return cls(x, x)

    @classmethod
    def cubic(cls, poly, base, box, which):
        """v + s u + p u^2 + q u^3 with u = x - base on the interval box of the coordinate x (which = 0: z, 1: b)"""
        m = (box[0] + box[1]) >> 1
        h = box[1] - m                                            # m is rounded down: this is the larger half
        u, every = sub((m, m), base), sub(box, base)
        v, s, p, q = poly
        value = add(v, mul(u, add(s, mul(u, add(p, mul(u, q))))))
        slope = add(s, mul(u, add(scale(p, 2), scale(mul(u, q), 3))))
        r = mul((h, h), (0, size(add(scale(p, 2), scale(mul(every, q), 6)))))[1]
        d = mul((slope[0] - r, slope[1] + r), (h, h))
        r = size(d)
        return cls(value, (value[0] - r, value[1] + r), *((d, None) if which == 0 else (None, d)))


class Jet:
    """A function on the box: v contains all its values, z, b, zz, zb, bb all the values of its derivatives of first and second order (None: 0)."""
    __slots__ = 'v', 'z', 'b', 'zz', 'zb', 'bb'

    def __init__(self, v, z=None, b=None, zz=None, zb=None, bb=None):
        self.v, self.z, self.b, self.zz, self.zb, self.bb = v, z, b, zz, zb, bb

    def __add__(self, o):
        return Jet(add(self.v, o.v), *(plus(getattr(self, q), getattr(o, q)) for q in ('z', 'b', 'zz', 'zb', 'bb')))

    def __sub__(self, o):
        return Jet(sub(self.v, o.v), *(minus(getattr(self, q), getattr(o, q)) for q in ('z', 'b', 'zz', 'zb', 'bb')))

    def __mul__(self, o):
        linear = lambda q: plus(times(getattr(self, q), o.v), times(self.v, getattr(o, q)))
        mixed = lambda x, y: plus(times(getattr(self, x), getattr(o, y)), times(getattr(self, y), getattr(o, x)))
        return Jet(mul(self.v, o.v), linear('z'), linear('b'), plus(linear('zz'), mixed('z', 'z')), plus(linear('zb'), mixed('z', 'b')), plus(linear('bb'), mixed('b', 'b')))

    def compose(self, v, d, dd):
        """w(self), where v, d, dd contain the values of w, w', w''"""
        z, b = self.z, self.b
        return Jet(v, times(d, z), times(d, b), plus(times(d, self.zz), times(dd, z and square(z))), plus(times(d, self.zb), times(dd, times(z, b))),
                   plus(times(d, self.bb), times(dd, b and square(b))))

    def sq(self):
        return self.compose(square(self.v), scale(self.v, 2), scale(UNITY, 2))

    def inv(self):
        w = inverse(self.v)
        return self.compose(w, neg(square(w)), scale(mul(w, square(w)), 2))

    @classmethod
    def fixed(cls, x):
        return cls(x)

    @classmethod
    def cubic(cls, poly, base, box, which):
        u = sub(box, base)
        v, s, p, q = poly
        value = add(v, mul(u, add(s, mul(u, add(p, mul(u, q))))))
        d = add(s, mul(u, add(scale(p, 2), scale(mul(u, q), 3))))
        dd = add(scale(p, 2), scale(mul(u, q), 6))
        return cls(value, d, None, dd) if which == 0 else cls(value, None, d, None, None, dd)


# ---------------------------------------------------------------- the family
ZONES = {'end': (8050000000, 8570000000), 'main': (8622000000, 10000000000)}
REGIONS = {'low': (0, 4600000000), 'third': (4600000000, 7000000000), 'plain': (7000000000, 10000000000)}
OF_LABEL = 'f', 'r', 'a', 'o'
FUNCTIONS = {'end': OF_LABEL, 'main': OF_LABEL, 'plain': ('p', 'l', 'h'), 'third': ('rho', 't1', 't2'), 'low': ('u',)}


class Cell:
    """The functions of a table between two neighbouring nodes, as polynomials in x - base; base is the end that is a contact, or the left one."""
    def __init__(self, places, names, ends, which):
        x0, x1 = places
        self.interval, self.which = (x0[0], x1[1]), which         # outwards: neighbouring cells overlap
        contacts = [q for q in names if isinstance(q, str)]
        need(len(contacts) < 2, 'two contacts at a cell', *names)
        self.contact = contacts[0] if contacts else None
        self.side = -1 if contacts and names[1] == contacts[0] else 1                      # the cell is on this side of its base
        self.base = x0 if self.side == 1 else x1
        H = sub(x1, x0)
        i = scale(inverse(H), self.side)                          # 1/(signed length)
        third = scale(mul(H, ratio(1, 3)), self.side)
        self.poly, self.bezier = {}, {}
        for q, (left, right) in ends.items():
            (v0, s0), (v1, s1) = (left, right) if self.side == 1 else (right, left)
            rise = mul(sub(v1, v0), i)
            self.poly[q] = v0, s0, mul(sub(scale(rise, 3), add(scale(s0, 2), s1)), i), mul(sub(add(s0, s1), scale(rise, 2)), square(i))
            self.bezier[q] = v0, add(v0, mul(s0, third)), sub(v1, mul(s1, third)), v1      # the values lie between the least and the largest of these

    def at(self, K, box):
        out = {q: K.cubic(poly, self.base, box, self.which) for q, poly in self.poly.items()}
        out['x'] = K.cubic((self.base, UNITY, ZERO, ZERO), self.base, box, self.which)
        return out


class Family:
    def __init__(self, data):
        num = lambda t: ratio(t, UNIT)
        self.chain = ch = Chain(data['chain'])
        self.e, self.gamma, self.NB, self.XM = ch.e, num(data['gamma']), num(data['NB']), num(data['XM'])
        self.N, self.cap = [ZERO] + [num(t) for t in data['N']], {q: num(data['cap'][q]) for q in ZONES}
        need(min(data['gamma'], data['NB'], data['XM'], *data['cap'].values(), *data['N']) > 0 and len(self.N) == 6, 'numbers of the family')
        self.sigma = add(self.cap['end'], scale(self.cap['main'], 4))
        self.values = {}                                          # table -> function or slope (with a prime) -> its numbers at the nodes
        for which, tables in enumerate((ZONES, REGIONS)):
            for reg, ends in tables.items():
                t = data[reg]
                need((t['nodes'][0], t['nodes'][-1]) == ends and set(t) == {'nodes'} | {q + p for q in FUNCTIONS[reg] for p in ("", "'")}, 'table', reg)
                need(all(len(w) == len(t['nodes']) for w in t.values()), 'length of the table', reg)
                self.values[reg] = {q: [None if w is None else num(w) for w in t[q]] for q in t if q != 'nodes'}
        self.dependent({reg: data[reg]['nodes'] for reg in self.values}, data)
        place = {f'z{i}': ch.c[2 * i] for i in range(1, 6)} | {f'b{i}': ch.c[2 * i + 1] for i in range(6)}
        self.table = {}
        for which, tables in enumerate((ZONES, REGIONS)):
            for reg in tables:
                nodes, V = data[reg]['nodes'], self.values[reg]
                x = [place[t] if isinstance(t, str) else num(t) for t in nodes]
                need(all(s[1] < t[0] for s, t in zip(x, x[1:])), 'order of the nodes', reg)
                need(all(w is not None for col in V.values() for w in col), 'a number is missing', reg)
                self.table[reg] = [Cell(x[j:j+2], nodes[j:j+2], {q: [(V[q][n], V[q + "'"][n]) for n in (j, j+1)] for q in FUNCTIONS[reg]}, which) for j in range(len(nodes) - 1)]
        self.ranges()

    def dependent(self, nodes, data):
        """the entries that the chain determines (Lemma 38); they have to be null in the file"""
        c, s, y, N, V = self.chain.c, self.chain.s, self.chain.y, self.N, self.values
        z, b = c[::2], c[1::2]                                    # z[0] = 1, z[1..5]; b[0..5]
        A = [None] + [mul(mul(s[2*i], y[2*i]), inverse(scale(y[2*i+1], 2))) for i in range(1, 6)]
        B = [mul(mul(s[2*i+1], y[2*i+2]), inverse(scale(y[2*i+1], 2))) for i in range(6)]
        G = [add(self.gamma, t) for t in N]
        h = [mul(y[2*i+1], inverse(G[i])) for i in range(6)]
        need([sorted(q for q in nodes[reg] if isinstance(q, str)) for reg in ('main', 'end', 'plain', 'third', 'low')]
             == [['z1', 'z2', 'z3', 'z4'], ['z5'], ['b0', 'b1', 'b2', 'b3', 'b4'], ['b5'], []], 'the contacts are not the right nodes')

        def put(reg, q, node, value):
            j = nodes[reg].index(node)
            need(V[reg][q][j] is None, 'not null', reg, q, node)
            V[reg][q][j] = value
        get = lambda reg, q, node: V[reg][q][nodes[reg].index(node)]
        for i in range(1, 5):
            j = nodes['plain'].index(f'b{i}')
            need([data['plain'][q][j] for q in ('l', "l'", 'h', "h'")] == [UNIT, 0, UNIT, 0], 'l = h = 1 at', i)
        l0, dl0, h0, ig = get('plain', 'l', 'b0'), get('plain', "l'", 'b0'), get('plain', 'h', 'b0'), inverse(self.gamma)
        put('plain', 'p', 'b0', sub(B[0], mul(square(l0), ig)))
        put('plain', "p'", 'b0', sub(neg(HALF), scale(mul(mul(l0, dl0), ig), 2)))
        for i in range(1, 5):
            put('plain', 'p', f'b{i}', sub(B[i], inverse(G[i])))
            put('plain', "p'", f'b{i}', sub(HALF, z[i]))
        for i in range(1, 6):
            reg, node = 'end' if i == 5 else 'main', f'z{i}'
            r = mul(h[i-1], inverse(h[i]))
            if i == 1:
                r = mul(r, mul(l0, inverse(h0)))                  # kappa(z_1) = lambda_0 (h_0/h_1)^2/g_0
            f, turn = add(A[i], inverse(G[i])), scale(mul(mul(r, get(reg, "r'", node)), N[i-1]), 2)              # turn = kappa' N_{i-1}
            put(reg, 'r', node, r)
            put(reg, 'f', node, f)
            put(reg, 'a', node, sub(N[i], mul(square(r), N[i-1])))
            if i < 5:
                put(reg, "a'", node, neg(turn))
                put(reg, "f'", node, neg(add(HALF, b[i])))
            else:
                put(reg, "f'", node, sub(neg(add(HALF, b[5])), mul(add(get(reg, "a'", node), turn), square(inverse(G[5])))))
                P5 = sub(sub(sub(self.e, f), half(z[5])), mul(b[5], sub(z[5], HALF)))
                put('third', 't1', 'b5', sub(P5, get('third', 'rho', 'b5')))
                put('third', 't2', 'b5', inverse(G[5]))

    def ranges(self):
        """0 < r < 1, 0 <= a, 0 < o <= 1, 0 < l <= 1, 0 <= h <= 1 and p, rho, u > 0, by the four numbers between which the values on a cell lie"""
        for reg, cells in self.table.items():
            for cell in cells:
                for q, w in cell.bezier.items():
                    low, high = min(x[0] for x in w), max(x[1] for x in w)
                    need(q in ('f', 't1', 't2') or (low >= 0 if q in ('a', 'h') else low > 0), 'sign', reg, q)
                    need(q not in ('r', 'o', 'l', 'h') or (high < ONE if q == 'r' else high <= ONE), 'above 1', reg, q)


# ---------------------------------------------------------------- the conditions.  K = Fn or Jet
class Constants:
    def __init__(self, fam, K):
        self.K, self.half, self.one = K, K.fixed(HALF), K.fixed(UNITY)
        self.gamma, self.igamma = K.fixed(fam.gamma), K.fixed(inverse(fam.gamma))
        self.sigma, self.e, self.NB, self.XM = K.fixed(fam.sigma), K.fixed(fam.e), K.fixed(fam.NB), K.fixed(fam.XM)
        self.N, self.cap = [K.fixed(t) for t in fam.N], {q: K.fixed(t) for q, t in fam.cap.items()}


class Label:
    """the quantities of an active label z that do not contain b; f.inv(), d.inv() are also the checks of f > 0, d > 0.
    D(x; w, v) = e - w - x/2 - v (x - 1/2);  P = D(z; f, b) = P0 - b P1,  N + c^ = N0 + b P1,  q = q0 - b q1,  m = m0 + b q1,
    q - tau^2/d = m0 - b q1"""
    def __init__(self, C, zone, cell, box):
        g = cell.at(C.K, box)
        one, gamma, f, a, o = C.one, C.gamma, g['f'], g['a'], g['o']
        self.zone, self.z, self.a, self.o, self.kappa = zone, g['x'], a, o, g['r'].sq()
        i = f.inv()
        w = (one - self.z.sq()) * C.half * C.half * i             # (1 - z^2)/(4 f), the weight of the label -z
        self.tau2 = w * i                                         # tau^2 = (1 - z^2)/(4 f^2)
        self.d = gamma + a - i
        x = a + o * (C.sigma - C.cap[zone])
        hat = (one - o) * (gamma * (one + o) + x) * (gamma + x).inv().sq()
        self.P0, self.P1 = C.e - f - self.z * C.half, self.z - C.half
        self.q0, self.q1 = C.e - w + self.z * C.half, self.z + C.half
        self.N0, self.m0 = self.P0 + hat, self.q0 - self.tau2 * self.d.inv()
        self.nest = a + self.kappa * C.N[4]                       # for the third criterion on the end zone


class Bnumbers:
    def __init__(self, C, region, cell, box):
        g = cell.at(C.K, box)
        self.region, self.g, self.b = region, g, g['x']
        self.k = (C.one - self.b.sq()) * C.half * C.half
        self.F1 = C.e - C.half - self.b * C.half                  # D(-b) at a singleton with the label 0, D(b) at one with the label 1
        if region == 'plain':
            p, lam, share = g['p'], g['l'].sq(), g['h'].sq()
            i, rest = p.inv(), C.one - share
            self.r = p + lam * rest * (C.gamma * rest + C.sigma).inv()
            self.m = p + lam * C.igamma
            self.kp = self.k * i
            self.mu2 = share * self.kp * lam * i                  # mu_z^2 = mu2 kappa_z
            self.turn = share * (C.gamma + lam * i)               # B_z = d_z - turn kappa_z
        if region == 'third':
            self.rest = self.k * self.F1.inv() - g['rho']         # r_0 - rho

    def S(self, C, A, N):
        """S(A + rho, N) of (84), with r_0 = k/F_b:  2 t1 - t1^2/A + 2 t2 - t2^2 (gamma + N) - (r_0 - rho)"""
        t1, t2 = self.g['t1'], self.g['t2']
        return t1 + t1 - t1.sq() * A.inv() + t2 + t2 - t2.sq() * (C.gamma + N) - self.rest


def singletons(C, B):
    """name -> function that has to be >= 0"""
    b, g, k, F1 = B.b, B.g, B.k, B.F1
    if B.region == 'plain':
        return {'F': F1 - B.m, '2': B.r * F1 - k}
    minus_one = C.e + C.half - b - b * C.half                     # D(-b) at a singleton with the label -1
    if B.region == 'third':
        A = F1 - C.igamma - g['rho']
        return {'r_0': B.rest, 'A': A, 'S': B.S(C, A, C.NB), '+1': g['rho'] * (C.e - C.half + b * C.half) - k, '-1': g['rho'] * minus_one - k}
    return {'F': F1 - g['u'], '0': g['u'] * F1 - k, '-1': g['u'] * minus_one - k}


def active(C, L, B):
    """name -> function that has to be >= 0, or two functions, one of which has to be >= 0"""
    g, k, bP, bq = B.g, B.k, B.b * L.P1, B.b * L.q1
    N, m, ql = L.N0 + bP, L.m0 + bq, L.m0 - bq
    if B.region == 'plain':
        Bz, h2 = L.d - L.kappa * B.turn, B.mu2 * L.kappa
        E, t = (L.q0 - bq - B.kp) * Bz - h2 - L.tau2, h2 * L.tau2
        return {'1': L.P0 - bP - g['p'], '2': B.r * N - k, '3': m - B.m, 'B': Bz, '5': (t + t + t + t - E.sq(), E)}
    if B.region == 'third':
        rho = g['rho']
        A, Am = L.P0 - bP - rho, m - C.igamma - rho
        return {'A': A, 'Am': Am, 'S': B.S(C, A, L.nest if L.zone == 'end' else C.NB), 'Sm': B.S(C, Am, C.NB), 'N': rho * N - k, 'q': rho * ql - k}
    u = g['u']
    return {'P': L.N0 - bP - u, 'm': m - u, 'N': u * N - k, 'q': u * ql - k}


def label_alone(C, L):
    """the conditions that do not contain b"""
    rest = C.one - L.kappa
    out = {'kappa <= omega': L.o - L.kappa, 'cap': L.o * C.cap[L.zone] - L.a, 'X': C.XM * rest - L.a, 'd': L.d}
    if L.zone == 'end':
        out['NB'] = C.NB - L.kappa * (C.one + rest) * C.N[4] - rest.sq() * C.XM - L.kappa * L.a
    else:
        out |= {f'N{i}': C.N[i] - L.a - L.kappa * C.N[i-1] for i in range(1, 5)}
    return out


CONTACT = {('plain', '1', f'z{i}', f'b{i}') for i in range(1, 5)} | {('plain', '5', f'z{i+1}', f'b{i}') for i in range(5)} \
    | {('third', 'S', 'z5', 'b5'), ('plain', 'F', None, 'b0')} | {(None, f'N{i}', f'z{i}', None) for i in range(1, 5)}
POSITIVE = {'B', 'A', 'Am', 'd', 'r_0'}                           # these have to be > 0


# ---------------------------------------------------------------- the search over boxes
def halves(x):
    c = (x[0] + x[1]) >> 1
    return (x[0], c), (c, x[1])


def centre(x):
    return x and (x[0] + x[1]) / (2 * ONE)


FAM, CON = None, {}


@lru_cache(2000)
def label(zone, i, box, K):
    """None if the box is too large for a quotient in it: then it has to be cut"""
    try:
        return Label(CON[K], zone, FAM.table[zone][i], box)
    except Reject:
        return None


@lru_cache(5000)
def numbers(region, j, box, K):
    try:
        return Bnumbers(CON[K], region, FAM.table[region][j], box)
    except Reject:
        return None


def conditions(zone, i, region, j, zbox, bbox, K):
    """the conditions on a box, or 'z' or 'b': the side that has to be cut because of a quotient"""
    L, B = zone and label(zone, i, zbox, K), region and numbers(region, j, bbox, K)
    if zone and not L:
        return 'z'
    if region and not B:
        return 'b'
    try:
        return active(CON[K], L, B) if L and B else label_alone(CON[K], L) if L else singletons(CON[K], B)
    except Reject:
        return 'z' if zbox and (not bbox or zbox[1] - zbox[0] > bbox[1] - bbox[0]) else 'b'


def first(f):
    return f[0] if isinstance(f, tuple) else f


def convex(f, zcell, bcell):
    """the second derivatives give f >= 0 on this side (quadrant) of the contact, if f and its gradient are 0 there"""
    A, B, C = f.zz or ZERO, f.zb or ZERO, f.bb or ZERO
    if A[0] < 0 or C[0] < 0:
        return False
    if zcell and bcell and (B[0] < 0 if zcell.side == bcell.side else B[1] > 0):
        return square(B)[1] <= mul(A, C)[0]
    return True


def search(task):
    """all the conditions for z in the cell i of a zone and b in the cell j of a region (None: no z, no b); the numbers of boxes and of
    conditions proved with second derivatives"""
    zone, i, region, j = task
    zcell, bcell = zone and FAM.table[zone][i], region and FAM.table[region][j]
    pair = zcell and zcell.contact, bcell and bcell.contact
    contact = {n for reg, n, z, b in CONTACT if (reg, z, b) == (region, *pair) and (z is None) == (zone is None)}
    if contact:
        table = conditions(zone, i, region, j, zcell and zcell.base, bcell and bcell.base, Jet)
        for n in contact:
            f = first(table[n])
            for x in (f.v, f.z or ZERO, f.b or ZERO):             # not needed for the proof: the enclosures contain 0 and are narrow
                need(x[0] <= 0 <= x[1] and x[1] - x[0] < ONE >> 60, 'not a contact', *task, n, x[0] / ONE, x[1] / ONE)
    corner = lambda box, cell: cell is None or box[0] <= cell.base[0] and cell.base[1] <= box[1]
    todo, count, near = [(zcell and zcell.interval, bcell and bcell.interval, None)], 0, 0
    while todo:
        zbox, bbox, names = todo.pop()
        count += 1
        where = 'z', centre(zbox), 'b', centre(bbox)
        need(count < MAX_BOXES, 'too many boxes', *where, names)
        table = conditions(zone, i, region, j, zbox, bbox, Fn)
        if isinstance(table, str):
            todo += [(x, bbox, names) for x in halves(zbox)] if table == 'z' else [(zbox, x, names) for x in halves(bbox)]
            continue
        failed, second = [], None
        for n, fs in table.items():
            if names and n not in names:                          # proved on a larger box
                continue
            fs = fs if isinstance(fs, tuple) else (fs,)
            low, f = max(((f.v[0], f) for f in fs), key=lambda x: x[0])
            if low >= (n in POSITIVE):
                continue
            if n in contact and corner(zbox, zcell) and corner(bbox, bcell):
                second = second or conditions(zone, i, region, j, zbox, bbox, Jet)
                if not isinstance(second, str) and convex(first(second[n]), zcell, bcell):
                    near += 1
                    continue
            best = max(f.c[1] for f in fs)                        # < 0: false at the centre, no cut helps
            need(best >= 0, 'false', *where, n, best / ONE)
            failed.append((low, n, f))
        if failed:
            f, names = min(failed, key=lambda x: x[0])[2], [n for _, n, _ in failed]
            in_z, in_b = (size(d) if d else 0 for d in (f.z, f.b))
            todo += [(x, bbox, names) for x in halves(zbox)] if in_z >= in_b else [(zbox, x, names) for x in halves(bbox)]
    return count, near


def start(raw):
    global FAM
    FAM = Family(json.loads(raw))
    CON.update({K: Constants(FAM, K) for K in (Fn, Jet)})


def guarded(task):
    try:
        return task, search(task), None
    except Reject as e:
        return task, (0, 0), e.args


def main(argv):
    jobs = int(argv[argv.index('--jobs') + 1]) if '--jobs' in argv else 1
    with open(argv[1], 'rb') as file:
        raw = file.read()
    print('SHA-256', hashlib.sha256(raw).hexdigest())
    try:
        start(raw)
        need(FAM.e[0] > ratio(1250064, 10 ** 6)[1], 'beta_12 is not above 1/4 + 6.4e-5, the bound of verify_families.py')
    except Reject as e:
        print('REJECTED', *e.args)
        return 1
    print('beta_12 - 1/4 in', [(t - ONE - ONE // 4) / ONE for t in FAM.e], 'width', (FAM.e[1] - FAM.e[0]) / ONE)
    sides = [[(None, 0)] + [(q, i) for q in part for i in range(len(FAM.table[q]))] for part in (ZONES, REGIONS)]
    tasks = [(*x, *y) for x in sides[0] for y in sides[1] if x[0] or y[0]]
    boxes, near, bad = {}, 0, []
    with ProcessPoolExecutor(jobs, initializer=start, initargs=(raw,)) as pool:
        for task, (count, corner), error in pool.map(guarded, tasks, chunksize=4):
            key = task[0], task[2]
            boxes[key], near = boxes.get(key, 0) + count, near + corner
            if error:
                bad.append((task, error))
                print('  rejected', task, *error, flush=True)
    print('boxes', sum(boxes.values()), boxes, 'conditions at contacts', near)
    print('REJECTED' if bad else 'VERIFIED')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
