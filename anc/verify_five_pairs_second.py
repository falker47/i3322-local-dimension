#!/usr/bin/env python3
"""Second verifier for Lemma 31 of the paper "The maximum of the I3322 Bell inequality up to local dimension eleven is 1/4".

    python verify_five_pairs_second.py five_pairs.json [--jobs N]

The last line is VERIFIED and the exit code is 0 only if every condition of Lemma 31 is proved for the file. A refusal,
also of a malformed file, ends with a line REJECTED and exit code 1; wrong options end with exit code 2.
Statements and equations have the numbers of the paper; 27(5) is condition (5) of Lemma 27. The names are those of the file.
Python standard library only. No floating-point number takes part in a decision (decimals occur in messages only).

Method (proofs: verify_five_pairs_second.md). A cell is a box between neighbouring nodes of z and of b. There all
functions of the file are affine. Multiplied by denominators that are positive on the cell, each condition of Lemmas 27
and 28 says that a polynomial in z and b is >= 0, or a polynomial J plus C sqrt(1-z^2), or plus C sqrt(1-z^2) sqrt(1-b^2),
with C >= 0. The polynomials are formed exactly, with coefficients u + v sqrt(3), in the Bernstein form; if no
coefficient is negative, the polynomial is >= 0 on the cell, otherwise the cell is halved. The roots are replaced by
their chords, which are lower bounds. At z = b = a* = sqrt(3)/2 the two sides of the first and of the last inequality of
27(5) are equal, and their difference vanishes to second order. On the cells next to this point the roots are replaced by
Taylor polynomials; the zero is checked exactly, and the square of the distance is divided out.
"""
import argparse
import hashlib
import json
import sys
import time
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, gcd, isqrt
from multiprocessing import Pool
from types import SimpleNamespace as Record

UNIT = 10**8                    # the integers of the file are in units 1/UNIT
STAR = (0, UNIT // 2)           # a* = sqrt(3)/2 in these units; a pair (u, v) of integers stands for u + v sqrt(3)
BITS = 192                      # fractional bits of the lower bounds
R3 = isqrt(3 << 2 * BITS)       # R3 <= 2^BITS sqrt(3) < R3 + 1
MAX_HALVINGS = 80               # of one cell; beyond it a condition counts as not proved
HALF = Fraction(1, 2)


class Rejected(Exception):
    """A condition is false or was not proved, or the file is malformed. The message contains the place."""


# ------------------------------------------------------------------------------------ exact polynomials on a cell
def product(A, B):
    """The convolution of two arrays of integers."""
    out = [[0] * (len(A[0]) + len(B[0]) - 1) for _ in range(len(A) + len(B) - 1)]
    for i, row_a in enumerate(A):
        for k, row_b in enumerate(B):
            row = out[i + k]
            for j, x in enumerate(row_a):
                if x:
                    for l, y in enumerate(row_b, j):
                        row[l] += x * y
    return out


def mixed(A, x, B, y):
    return [[x * a + y * b for a, b in zip(r, s)] for r, s in zip(A, B)]


def elevated(A, n, m):
    """The same polynomial with the degrees n, m: multiplication with 1 = (1-t) + t and with 1 = (1-s) + s."""
    while len(A) <= n:
        A = [A[0]] + [[x + y for x, y in zip(r, s)] for r, s in zip(A[1:], A)] + [A[-1]]
    while len(A[0]) <= m:
        A = [[r[0]] + [x + y for x, y in zip(r[1:], r)] + [r[-1]] for r in A]
    return A


class Poly:
    """(1/den) sum_ij (u_ij + v_ij sqrt(3)) (1-t)^(n-i) t^i (1-s)^(m-j) s^j   with integers u_ij, v_ij and den > 0:

    a polynomial in z = z_0 (1-t) + z_1 t and b = b_0 (1-s) + b_1 s on the cell with the ends z_0, z_1 and b_0, b_1,
    0 <= t, s <= 1. Its Bernstein coefficients are (u_ij + v_ij sqrt(3)) / (den C(n,i) C(m,j)). v = None means v = 0.
    All operations are exact."""
    __slots__ = ("u", "v", "den")

    def __init__(self, u, v=None, den=1):
        self.u, self.v, self.den = u, v, den

    def degrees(self):
        return len(self.u) - 1, len(self.u[0]) - 1

    def scaled(self, number):
        c = Fraction(number)
        u, v = ([[c.numerator * x for x in r] for r in A] if A else None for A in (self.u, self.v))
        return Poly(u, v, self.den * c.denominator)

    def __mul__(self, other):
        if not isinstance(other, Poly):
            return self.scaled(other)
        u, v = product(self.u, other.u), None
        if self.v and other.v:
            u = mixed(u, 1, product(self.v, other.v), 3)
        if other.v:
            v = product(self.u, other.v)
        if self.v:
            w = product(self.v, other.u)
            v = mixed(v, 1, w, 1) if v else w
        return Poly(u, v, self.den * other.den)

    def __add__(self, other):
        if not isinstance(other, Poly):
            c = Fraction(other)
            other = Poly([[c.numerator]], None, c.denominator)
        n, m = map(max, self.degrees(), other.degrees())
        g = gcd(self.den, other.den)
        x, y, zero = other.den // g, self.den // g, None
        A, B = ([elevated(M, n, m) if M else None for M in (f.u, f.v)] for f in (self, other))
        if A[1] or B[1]:
            zero = [[0] * (m + 1)] * (n + 1)
        return Poly(mixed(A[0], x, B[0], y), mixed(A[1] or zero, x, B[1] or zero, y) if zero else None, self.den * x)

    def __neg__(self):
        return self.scaled(-1)

    def __sub__(self, other):
        return self + (other.scaled(-1) if isinstance(other, Poly) else -other)

    def __rsub__(self, other):
        return self.scaled(-1) + other

    def __truediv__(self, number):
        return self.scaled(1 / Fraction(number))

    def __pow__(self, e):
        return self if e == 1 else self * self**(e - 1)

    __rmul__, __radd__ = __mul__, __add__

    def reduced(self):
        """The same polynomial with smaller integers."""
        g = self.den
        for A in (self.u, self.v or []):
            for r in A:
                g = gcd(g, *r)
        return Poly(*([[x // g for x in r] for r in A] if A else None for A in (self.u, self.v)), self.den // g)

    def is_zero(self):
        return not any(map(any, self.u)) and not any(map(any, self.v or []))


def constant(number):
    return Poly([[1]]).scaled(number)


ONE, SQRT3 = Poly([[1]]), Poly([[0]], [[1]])


def affine(v0, v1, in_z):
    """The function with the values v0, v1 (pairs, in units 1/UNIT) at the two ends of the cell, affine in z or in b."""
    u, v = ([[x], [y]] if in_z else [[x, y]] for x, y in zip(v0, v1))
    return Poly(u, v if v0[1] or v1[1] else None, UNIT).reduced()


def H(sign, x):
    """H_+ (sign = 1) and H_- (sign = -1) of (29)."""
    return Fraction(5, 8) + SQRT3 * Fraction(sign, 4) - x * x / 2 - x * Fraction(sign, 2)


# ------------------------------------------------------------------------------------ proof that a polynomial is >= 0
def low3(u, v):
    """An integer <= 2^BITS (u + v sqrt(3)) for integers u, v; exact if v = 0."""
    return (u << BITS) + v * (R3 if v >= 0 else R3 + 1)


def decimal(pair):
    return (pair[0] + pair[1] * 3**0.5) / UNIT                                   # for messages only


class Cell:
    """The ends z_0, z_1 and b_0, b_1 of a cell (None if the condition does not contain the variable) and its name."""
    def __init__(self, name, z=None, b=None):
        self.name, self.z, self.b = name, z, b

    def point(self, t, s):
        out = [f"{letter} = {decimal(e[0]) * (1 - t) + decimal(e[1]) * t:.9g}"
               for letter, e, t in (("z", self.z, float(t)), ("b", self.b, float(s))) if e]
        return " near " + ", ".join(out) if out else ""


def lower_bernstein(polys):
    """Arrays of integers that are <= c * (Bernstein coefficients), with one number c > 0 for all polynomials given."""
    den, arrays = 1, []
    for f in polys:
        den = den * f.den // gcd(den, f.den)
    for f in polys:
        (n, m), e = f.degrees(), den // f.den
        rows = []
        for i, r in enumerate(f.u):
            w = f.v[i] if f.v else [0] * (m + 1)
            rows.append([low3(e * x, e * y) // (comb(n, i) * comb(m, j)) for j, (x, y) in enumerate(zip(r, w))])
        arrays.append(rows)
    shift = max(0, max(abs(x) for a in arrays for r in a for x in r).bit_length() - BITS)
    return [[[x >> shift for x in r] for r in a] for a in arrays]                 # // and >> round down


def halves(a):
    """de Casteljau: the Bernstein coefficients on t <= 1/2 and on t >= 1/2. Each mean is rounded down; as a mean
    increases with its arguments, lower bounds of the coefficients give lower bounds."""
    left, right = [a[0]], [a[-1]]
    while len(a) > 1:
        a = [[(x + y) >> 1 for x, y in zip(r, s)] for r, s in zip(a, a[1:])]
        left.append(a[0])
        right.append(a[-1])
    return left, right[::-1]


def transposed(a):
    return [list(r) for r in zip(*a)]


def low_root(ends, i, g):
    """An integer R >= 0 with R <= 2^BITS sqrt(1 - y^2) at the point y = e_0 + (e_1 - e_0) i/2^g of [0, 1]."""
    size = UNIT << g
    u, v = (x * ((1 << g) - i) + y * i for x, y in zip(*ends))                   # y = (u + v sqrt(3)) / size
    return isqrt(max(low3(size * size - u * u - 3 * v * v, -2 * u * v), 0) << BITS) // size


def times_chord(a, s0, s1):
    """n times the coefficients (degree n) of the polynomial with the coefficients a (degree n-1) times s0 (1-t) + s1 t."""
    n = len(a)
    first, last = [[n * s0 * x for x in a[0]]], [[n * s1 * x for x in a[-1]]]
    return first + [[(n - i) * s0 * x + i * s1 * y for x, y in zip(a[i], a[i - 1])] for i in range(1, n)] + last


COUNT = {"conditions": 0, "pieces": 0}


def prove(what, cell, J, C=None, roots="", strict=False):
    """Proves J >= 0 on the cell (J > 0 if strict). With roots = "z": J + C s_z >= 0, with roots = "zb": J + C s_z s_b >= 0,
    where s_y = sqrt(1-y^2) and C >= 0 is known from the signs of its factors. Raises Rejected if it does not succeed."""
    n, m = J.degrees()
    polys = [J]
    if C:                                                     # degrees such that C times the chords has the degrees n, m
        in_b = len(roots) - 1
        n, m = max(n, C.degrees()[0] + 1), max(m, C.degrees()[1] + in_b)
        polys = [Poly(elevated(f.u, *d), elevated(f.v, *d) if f.v else None, f.den) for f, d in ((J, (n, m)), (C, (n - 1, m - in_b)))]
    COUNT["conditions"] += 1
    stack = [(lower_bernstein(polys), 0, 0, 0, 0)]
    while stack:
        arrays, i, g, j, h = stack.pop()                      # the box i/2^g <= t <= (i+1)/2^g, j/2^h <= s <= (j+1)/2^h
        a = arrays[0]
        if C:                                                 # the roots are replaced by their chords on the box
            c = times_chord(arrays[1], low_root(cell.z, i, g), low_root(cell.z, i + 1, g))
            if in_b:
                c = transposed(times_chord(transposed(c), low_root(cell.b, j, h), low_root(cell.b, j + 1, h)))
            a = mixed(a, (n << BITS) * (m << BITS if in_b else 1), c, 1)
        least = min(map(min, a))
        if least > 0 or least == 0 and not strict:
            COUNT["pieces"] += 1
            continue
        for r, s in ((0, 0), (0, 1), (1, 0), (1, 1)):         # up to rounding, the coefficient at a corner is the value
            x = a[-r][-s]
            if x < 0 or strict and x == 0:
                raise Rejected(f"{what}: fails{cell.point((i + r) / 2**g, (j + s) / 2**h)} [{cell.name}]")
        if g + h >= MAX_HALVINGS:
            raise Rejected(f"{what}: not proved{cell.point((i + 0.5) / 2**g, (j + 0.5) / 2**h)} [{cell.name}]")
        if m == 0 or n > 0 and g <= h:
            parts = [halves(x) for x in arrays]
            stack += [([p[e] for p in parts], 2 * i + e, g + 1, j, h) for e in (1, 0)]
        else:
            parts = [halves(transposed(x)) for x in arrays]
            stack += [([transposed(p[e]) for p in parts], i, g, 2 * j + e, h + 1) for e in (1, 0)]


def positive(what, cell, J):
    prove(what, cell, J, strict=True)


# ------------------------------------------------------------------------------------ the point (a*, a*)
def change_basis(A, coefficient):
    """Applies the triangular matrix coefficient(n, i, k), k <= i, to both indices of the array."""
    for _ in (0, 1):
        n = len(A) - 1
        A = transposed([[sum(coefficient(n, i, k) * A[k][j] for k in range(i + 1)) for j in range(len(A[0]))]
                        for i in range(n + 1)])
    return A


def prove_tight(what, cell, Q):
    """Proves Q >= 0 on a cell with the corner t = s = 0 at (a*, a*), where Q has to vanish to second order.

    Let Q = sum q_kl t^k s^l. If q_00 = q_10 = q_01 = 0, then Q = t^2 R(t, s/t) for s <= t and Q = s^2 R'(s, t/s) for t <= s
    with R(t, y) = sum q_kl t^(k+l-2) y^l and R'(s, y) = sum q_kl s^(k+l-2) y^k. R >= 0 and R' >= 0 on the unit square is enough."""
    n, m = Q.degrees()
    parts = [change_basis(A, lambda n, i, k: (-1)**(i - k) * comb(n - k, i - k))                            # the q_kl
             for A in (Q.u, Q.v or [[0] * (m + 1)] * (n + 1))]
    if any(A[0][0] or A[1][0] or A[0][1] for A in parts):
        raise Rejected(f"{what}: fails at or near z = b = a*, there is no zero of second order [{cell.name}]")
    for name, degree, second in (("|b - a*| <= |z - a*|", m, True), ("|z - a*| <= |b - a*|", n, False)):
        arrays = []
        for A in parts:
            R = [[0] * (degree + 1) for _ in range(n + m - 1)]
            for k, row in enumerate(A):
                for l, x in enumerate(row):
                    if k + l >= 2:
                        R[k + l - 2][l if second else k] += x
            arrays.append(change_basis(R, lambda n, i, k: comb(n - k, i - k)))           # t^k = t^k ((1-t) + t)^(n-k)
        prove(f"{what}, close to z = b = a*, for {name} in units of the cell", Cell(cell.name), Poly(*arrays, Q.den))


def taylor_bound(ends, y):
    """For an interval with the first end a* and the coordinate y: a polynomial L <= sqrt(1-y^2) on it.

    By Taylor's formula sqrt(1-y^2) = 1/2 - sqrt(3) x - 4 x^2 - x^3 c/(2 (1-c^2)^(5/2)) with x = y - a* and c between a* and y.
    So L = 1/2 - sqrt(3) x - 4 x^2 - g x^3 with g = 0 for x <= 0, and g >= y_1/(2 (1-y_1^2)^(5/2)) for 0 <= x <= y_1 - a*."""
    x, g = y - SQRT3 / 2, 0
    if below(STAR, ends[1]):
        root = Fraction(low_root(ends, 1, 0) >> BITS - 40, 1 << 40)                       # <= sqrt(1 - y_1^2)
        if root <= 0:
            raise Rejected("the interval next to a* is too long")
        g = Fraction(ends[1][0], UNIT) / (2 * root**5)
        g = Fraction(-(-g.numerator * 2**20 // g.denominator), 2**20)                     # rounded up
    return HALF - SQRT3 * x - x * x * 4 - x**3 * g


# ------------------------------------------------------------------------------------ the file
OF_28 = ("Ph", "nu", "l1", "l2", "p1", "p2", "g1", "g2", "o1", "o2")
TABLES = {"zero": OF_28, "low": OF_28, "mid": ("p", "lambda", "l", "mu", "delta", "m", "ot"), "high": ("p", "lambda", "mu")}
CLASSES = {"active": ("phi", "a", "root", "o"), "passive": ("w",)}


def demand(condition, message):
    if not condition:
        raise Rejected(f"malformed file: {message}")


def below(x, y):
    """x < y for two nodes, which are integers >= 0 or a*; n < a* means 4 n^2 < 3 UNIT^2."""
    if STAR in (x, y):
        return x != y and (4 * x[0]**2 < 3 * UNIT**2 if y == STAR else 4 * y[0]**2 > 3 * UNIT**2)
    return x[0] < y[0]


def is_integer(x):
    return type(x) is int                                                                 # false for true and false


def read_table(table, nodes, names, extra, where):
    """Functions given by their values at common nodes in [0, 1]. The numbers become pairs (u, v)."""
    demand(isinstance(table, dict) and set(table) == {nodes, *names, *extra}, f"{where}: wrong entries")
    for key in (nodes, *names):
        demand(isinstance(table[key], list) and len(table[key]) == len(table[nodes]) > 0, f"{where}: {key} is no list of the right length")
        for x in table[key]:
            demand(is_integer(x) or x == "a*" and key == "z" and "phi" in names, f"{where}: {key} contains {x!r}")
    out = {key: [STAR if x == "a*" else (x, 0) for x in table[key]] for key in (nodes, *names)}
    xs = out[nodes]
    demand(min(xs)[0] >= 0 and xs[-1][0] <= UNIT and all(map(below, xs, xs[1:])), f"{where}: the nodes do not increase in [0, 1]")
    demand(STAR not in (xs[0], xs[-1]), f"{where}: an end is a*")
    return out


def read_class(c, where):
    kind = c.get("kind") if isinstance(c, dict) else None
    demand(kind in ("active", "passive"), f"{where}: wrong kind")
    table = read_table(c, "z", CLASSES[kind], ("kind", "cap") if kind == "active" else ("kind",), where)
    z = table["z"]
    demand(len(z) >= 2, f"{where}: only one node")
    if kind == "active":
        demand(is_integer(c["cap"]), f"{where}: cap is no integer")
        if below(z[0], STAR) and below(STAR, z[-1]):
            demand(STAR in z, f"{where}: a* is inside and not a node")
            i = z.index(STAR)
            demand(table["root"][i] == (UNIT, 0) and all(x == (0, 0) for x in table["phi"][i - 1:i + 2]) and 2 * z[i - 1][0] >= UNIT,
                   f"{where}: at a* root has to be 1, phi has to be 0 there and at the neighbours, and the node before it at least 1/2")
    return Record(kind=kind, cap=c.get("cap", 0), name=f"{where}, {kind} on [{z[0][0] / UNIT}, {z[-1][0] / UNIT}]", **table)


def read_family(data, number):
    keys = {"name", "beta", "sigma", "theta", "from", "classes", "mid", "high"}
    demand(isinstance(data, dict) and keys <= set(data) <= keys | {"zero", "low"}, f"family {number}: wrong entries")
    demand(isinstance(data["name"], str), f"family {number}: the name is no string")
    name = f"family {number} ({data['name']})"
    demand(all(is_integer(data[key]) for key in ("beta", "sigma", "theta", "from")), f"{name}: beta, sigma, theta, from have to be integers")
    demand(isinstance(data["classes"], list), f"{name}: classes is no list")
    F = Record(name=name, number=number, start=data["from"], beta=data["beta"], Sigma=data["sigma"], Theta0=data["theta"],
               classes=[read_class(c, f"{name}, class {i}") for i, c in enumerate(data["classes"], 1)], tables={})
    for region, names in TABLES.items():
        if region in data:
            F.tables[region] = read_table(data[region], "b", names, (), f"{name}, {region}")
    nodes = {region: table["b"] for region, table in F.tables.items()}
    demand(F.start >= 0 and ("zero" in nodes) == (F.start > 0), f"{name}: zero has to be there exactly if from > 0")
    demand(nodes.get("zero", [(0, 0)]) == [(0, 0)], f"{name}: the only node of zero has to be 0")
    demand(all(len(nodes[region]) >= 2 for region in nodes if region != "zero"), f"{name}: a region with only one node")
    first = nodes.get("low", nodes["mid"])
    demand(first[0] == (F.start, 0) and first[-1] == nodes["mid"][0 if "low" in nodes else -1], f"{name}: from, low, mid leave a gap or overlap")
    demand(2 * nodes["mid"][-1][0] >= UNIT and below(nodes["mid"][-1], STAR) and below(STAR, nodes["high"][0]),
           f"{name}: 1/2 <= b_2 < a* < b_3 is wrong")
    demand(nodes["high"][-1] == (UNIT, 0), f"{name}: high does not end at 1")
    return F


def read_file(raw):
    def no_repetition(pairs):
        demand(len(dict(pairs)) == len(pairs), "an entry occurs twice")
        return dict(pairs)

    def refuse(text):
        demand(False, f"{text} is not an integer")
    try:
        data = json.loads(raw, object_pairs_hook=no_repetition, parse_float=refuse, parse_constant=refuse)
    except (ValueError, RecursionError) as error:
        raise Rejected(f"malformed file: no JSON: {error}") from None
    demand(isinstance(data, dict) and set(data) == {"families"} and isinstance(data["families"], list), "no object with a list families")
    return [read_family(f, i) for i, f in enumerate(data["families"], 1)]


# ------------------------------------------------------------------------------------ cells
def intervals(nodes):
    """The pairs of indices of neighbouring nodes. If one of the two nodes is a*, it comes first."""
    return [(i + 1, i) if nodes[i + 1] == STAR else (i, i + 1) for i in range(len(nodes) - 1)]


def between(letter, ends):
    return f"{letter} between " + " and ".join("a*" if e == STAR else str(e[0] / UNIT) for e in ends)


def z_cells(F):
    """The functions of z on every cell of every class. Names as in Section 2 of the companion text."""
    out = []
    beta, Sigma, Theta0 = (Fraction(x, UNIT) for x in (F.beta, F.Sigma, F.Theta0))
    for c in F.classes:
        for i, j in intervals(c.z):
            ends = c.z[i], c.z[j]
            Z = Record(kind=c.kind, name=f"{c.name}, {between('z', ends)}", ends=ends, tight=ends[0] == STAR, z=affine(*ends, True))
            z, Z.s2 = Z.z, 1 - Z.z * Z.z
            if c.kind == "passive":
                Z.w = affine(c.w[i], c.w[j], True)
                out.append(Z)
                continue
            Z.phi, Z.a, Z.root, Z.o = (affine(x[i], x[j], True) for x in (c.phi, c.a, c.root, c.o))
            Z.phi_ok = c.phi[i][0] >= 0 and c.phi[j][0] >= 0                              # then phi_z >= 0 on the cell
            Z.cap = Fraction(c.cap, UNIT)
            o, kappa = Z.o, Z.root**2
            Z.kappa, Z.e = kappa, o - kappa                                               # e = o eps
            Z.f, Z.A = (H(1, z) - Z.phi).reduced(), beta + Z.a
            Z.D = (Z.A * Z.f - 1).reduced()                                               # D = f d
            Z.S = Z.A + o * (Sigma - Z.cap)                                               # S = beta + x_z
            Z.S2, Z.T2 = Z.S**2, (beta + o * Theta0)**2
            Z.hat = (1 - o) * (Z.S + o * beta)                                            # S^2 c^_z
            Z.PN = Fraction(5, 4) - Z.f - z / 2, z - HALF                                 # P = PN0 - b PN1, N = PN0 + b PN1
            Z.D4, Z.fo, Z.fk, Z.oe = Z.D * 4, Z.f * o, Z.f * kappa, o * Z.e
            Z.q4 = Z.f * 4 * (Fraction(5, 4) + z / 2) - Z.s2, Z.f * 4 * (z + HALF)        # 4 f q = q4_0 - b q4_1
            Z.m4 = Z.D4 * (Fraction(5, 4) + z / 2) - Z.s2 * Z.A, Z.D4 * (z + HALF)        # 4 D m = m4_0 + b m4_1
            Z.fok, Z.fo2r, Z.fo3k, Z.fr = Z.fo * kappa, Z.fo * o * Z.root, Z.fo * o * o * kappa, Z.f * Z.root
            out.append(Z)
    return out


def check_z(F):
    """The hypotheses that contain only z or no variable (Sections 10.3 and 10.4)."""
    if not (F.beta > 0 and F.Sigma > F.Theta0 > 0):
        raise Rejected(f"beta > 0 and Sigma > Theta_0 > 0: fails [{F.name}]")
    for c in F.classes:
        if c.kind == "active" and not (c.cap > 0 and c.cap + F.Theta0 <= F.Sigma):
            raise Rejected(f"cap > 0 and cap + Theta_0 <= Sigma: fails [{c.name}]")
    for Z in z_cells(F):
        cell = Cell(Z.name, Z.ends)
        if Z.kind == "passive":
            positive("w_z > 0", cell, Z.w)
            continue
        positive("f_z > 0", cell, Z.f)
        positive("d_z > 0", cell, Z.D)
        prove("a_z >= 0", cell, Z.a)
        prove("a_z <= o_z cap", cell, Z.o * Z.cap - Z.a)
        prove("root_z >= 0", cell, Z.root)
        prove("kappa_z <= o_z", cell, Z.e)
        positive("o_z > 0", cell, Z.o)
        prove("o_z <= 1", cell, 1 - Z.o)


def b_cells(F, region):
    """The cells of b of one region with the free numbers. left = [b_2, a*] and right = [a*, b_3] have the numbers (64)."""
    if region in ("left", "right"):
        ends = STAR, F.tables["mid"]["b"][-1] if region == "left" else F.tables["high"]["b"][0]
        return [Record(region=region, ends=ends, b=affine(*ends, False))]
    table, names = F.tables[region], TABLES[region]
    if region == "zero":
        return [Record(region=region, ends=((0, 0), (0, 0)), b=constant(0), **{key: constant(Fraction(table[key][0][0], UNIT)) for key in names})]
    return [Record(region=region, ends=(table["b"][i], table["b"][j]), b=affine(table["b"][i], table["b"][j], False),
                   **{key: affine(table[key][i], table[key][j], False) for key in names}) for i, j in intervals(table["b"])]


# ------------------------------------------------------------------------------------ Lemma 28
def loss(F, cell, l, o, D, R, e, tag):
    """The hypotheses on l, o_t, delta = D/e, rho = R/e (e > 0) for (50) and (51). Returns polynomials U > 0 and V with
        1 - h_0 = U / (D (R - D) (beta + o_t Theta_0)^2),      L_z = V (o_z - o_t)^2 / ((beta + o_z Theta_0)^2 U)."""
    beta, Theta0 = Fraction(F.beta, UNIT), Fraction(F.Theta0, UNIT)
    DR = D * (R - D)
    U = DR * (beta + o * Theta0)**2 - l * o**2 * R * e * (beta + Theta0)
    prove(f"{tag}: l >= 0", cell, l)
    positive(f"{tag}: o_t > 0", cell, o)
    prove(f"{tag}: o_t <= 1", cell, 1 - o)
    prove(f"{tag}: o_t (Theta_0 + 2 beta) >= beta", cell, o * (Theta0 + 2 * beta) - beta)
    positive(f"{tag}: delta > 0", cell, D)
    positive(f"{tag}: delta < rho", cell, R - D)
    positive(f"{tag}: h_0 < 1", cell, U)
    return U, l * DR * ((beta + Theta0) * beta**2)


def numbers_28(F, B, cell):
    """Conditions of Lemma 28 that contain only b. With Nh = k/Ph: delta_2 = D2/Ph and rho_2 = R2/Ph."""
    B.k = (1 - B.b * B.b) / 4
    k, Ph, nu, p1, p2 = B.k, B.Ph, B.nu, B.p1, B.p2
    positive("Lemma 28: Ph > 0", cell, Ph)
    positive("Lemma 28: nu > 0", cell, nu)
    positive("Lemma 28: nu < 1", cell, 1 - nu)
    for i, l, p in ((1, B.l1, p1), (2, B.l2, p2)):
        prove(f"Lemma 28: l_{i} <= 1", cell, 1 - l)
        positive(f"Lemma 28: p_{i} > 0", cell, p)
    B.D1, B.D2 = (1 - nu) * Ph - p1, nu * k - p2 * Ph
    B.U1, B.V1 = loss(F, cell, B.l1, B.o1, B.D1, B.g1 - p1, ONE, "28(1), i = 1")
    B.U2, B.V2 = loss(F, cell, B.l2, B.o2, B.D2, (B.g2 - p2) * Ph, Ph, "28(1), i = 2")
    B.PhV2 = Ph * B.V2
    B.p2Ph, B.nu1k, B.nu2kPh = p2 * Ph, (1 - nu)**2 * k, nu**2 * k * Ph
    B.right1, B.right2 = B.g1 + nu * Ph, B.g2 * Ph + (1 - nu) * k                          # 28(4); the second one times Ph
    B.low1, B.low2 = p1 + nu * Ph, B.p2Ph + (1 - nu) * k                                  # 28(2) with a prime; the second one times Ph


def rest_28(B, cell, V, plus, minus, label):
    """28(4) at a label of E_0 with D(b) = plus/V and D(-b) = minus/V, V > 0."""
    prove(f"28(4): D(b) >= g_1 + nu Ph, {label}", cell, plus - V * B.right1)
    prove(f"28(4): D(-b) >= g_2 + (1-nu) Nh, {label}", cell, minus * B.Ph - V * B.right2)


def active_28(F, B, Z, cell):
    """28(2) and 28(3), multiplied by S^2 T^2 U_1, S^2, Ph S^2 T^2 U_2, Ph S^2, 4 D o, 4 D o Ph. The two that are named
    28(2) with a prime are not needed."""
    b, k, Ph, S2 = B.b, B.k, B.Ph, Z.S2
    P, N = Z.PN[0] - b * Z.PN[1], Z.PN[0] + b * Z.PN[1]
    PS, NS = P * S2 + (1 - B.l1) * Z.hat, N * S2 + (1 - B.l2) * Z.hat                     # S^2 P~ and S^2 N~
    prove("28(2): P~_z + l_1/(beta+x_z) - L^1_z >= Ph", cell,
          (PS + B.l1 * Z.S - Ph * S2) * Z.T2 * B.U1 - S2 * (Z.o - B.o1)**2 * B.V1)
    prove("28(2)': P~_z >= p_1 + nu Ph", cell, PS - B.low1 * S2)
    prove("28(2): N~_z + l_2/(beta+x_z) - L^2_z >= Nh", cell,
          ((NS + B.l2 * Z.S) * Ph - k * S2) * Z.T2 * B.U2 - S2 * (Z.o - B.o2)**2 * B.PhV2)
    prove("28(2)': N~_z >= p_2 + (1-nu) Nh", cell, NS * Ph - B.low2 * S2)
    side, Do = b * Z.m4[1], Z.D4 * Z.o
    prove("28(3): (p_1 + delta_1 eps_z)(q_z - tau_z^2/d_z - g_2) >= (1-nu)^2 k", cell,
          (B.p1 * Z.o + B.D1 * Z.e) * (Z.m4[0] - side - B.g2 * Z.D4) - Do * B.nu1k)
    prove("28(3): (p_2 + delta_2 eps_z)(m_z - g_1) >= nu^2 k", cell,
          (B.p2Ph * Z.o + B.D2 * Z.e) * (Z.m4[0] + side - B.g1 * Z.D4) - Do * B.nu2kPh)


# ------------------------------------------------------------------------------------ Lemma 27
def numbers_27(F, B, cell):
    """Conditions of Lemma 27 that contain only b, and r = Rn/Rd, m."""
    B.beta = beta = Fraction(F.beta, UNIT)
    B.k = k = (1 - B.b * B.b) / 4
    if B.region in ("left", "right"):                         # p = H_-(b), lambda = 1, l = delta = 0; mu = 1 or mu = k^(1/2)/p
        B.p, B.lam, B.mu = H(-1, B.b), ONE, ONE if B.region == "left" else None
    else:
        B.lam = getattr(B, "lambda")
    p, lam, mu = B.p, B.lam, B.mu
    positive("Lemma 27: p > 0", cell, p)
    if B.region not in ("left", "right"):
        positive("Lemma 27: lambda > 0", cell, lam)
        prove("Lemma 27: mu >= 0", cell, mu)
        prove("Lemma 27: lambda + l <= 1", cell, 1 - lam - B.l if B.region == "mid" else 1 - lam)
    if B.region == "right":                                   # mu^2 p^2 = k lambda, so g = 1
        B.Rn, B.Rd, B.m = p, ONE, p + 1 / beta
        return
    B.K, B.M2 = k * lam, (mu * p)**2
    E = B.K - B.M2
    prove("Lemma 27: g <= 1", cell, E)
    if B.region != "mid":                                     # delta = l = 0, e_0 = e_z = 0, m = p + lambda/beta
        B.Rn, B.Rd, B.m = p, ONE, p + lam / beta
        B.betaM2, B.lmp, B.pK, B.C = B.M2 * beta, lam * mu * mu * p, p * B.K, p * B.K * mu * 4
        return
    Sigma = Fraction(F.Sigma, UNIT)
    B.betaE, B.SigmaK, B.lamE = E * beta, B.K * Sigma, lam * E
    B.Rd = B.betaE + B.SigmaK
    B.Rn = (p + B.delta) * B.Rd + B.lamE
    B.bSM2, B.S2klM2, B.C = B.M2 * (beta * Sigma), B.K * lam * B.M2 * Sigma**2, B.SigmaK * mu * p * 4
    B.U, B.V = loss(F, cell, B.l, B.ot, B.delta, B.m - p - lam / beta, ONE, "27(4)")


def rest_27(B, cell, V, plus, minus, label):
    """27(2) and 27(3) at a label of E_0 with D(b) = plus/V and D(-b) = minus/V, V > 0."""
    prove(f"27(2): r D(-b) >= k, {label}", cell, B.Rn * minus - V * (B.k * B.Rd))
    prove(f"27(3): D(b) >= m, {label}", cell, plus - V * B.m)


def active_27(F, B, Z, cell):
    """27(1) to 27(4) at the pair z; multiplied by 1, S^2 Rd, 4 D, S T^2 U. On mid, where delta > 0, 27(1) is not needed."""
    b, k, p = B.b, B.k, B.p
    P, N = Z.PN[0] - b * Z.PN[1], Z.PN[0] + b * Z.PN[1]
    if B.region in ("left", "right") and Z.phi_ok:            # (63): P_z - H_-(b) = phi_z + (z-b)^2/2
        if not (P - p - Z.phi - (Z.z - b)**2 / 2).is_zero():
            raise Rejected(f"identity (63) is wrong [{cell.name}]")
    else:
        prove("27(1): P_z >= p", cell, P - p)
    prove("27(2): r (N_z + c^_z) >= k", cell, B.Rn * (N * Z.S2 + Z.hat) - k * B.Rd * Z.S2)
    prove("27(3): m_z >= m", cell, Z.m4[0] + b * Z.m4[1] - B.m * Z.D4)
    if B.region == "mid":
        prove("27(4): (51)", cell, ((P - p - B.delta) * Z.S + B.l) * Z.T2 * B.U - Z.S * (Z.o - B.ot)**2 * B.V)
    (five_mid if B.region == "mid" else five_right if B.region == "right" else five_plain)(B, Z, cell)


FIRST, SECOND, LAST = "27(5): q_z - k/p_z >= 0", "27(5): B_z >= 0", "27(5): the last inequality"


def five_mid(B, Z, cell):
    """27(5) with the largest e_z. W = beta E e + Sigma K o, p_z = Pn/(o W), f W d' = Dp, f W Pn B_z = Bp."""
    W = B.betaE * Z.e + B.SigmaK * Z.o
    Pn = (B.p * Z.o + B.delta * Z.e) * W + B.lamE * Z.oe
    Dp = Z.D * W - B.bSM2 * Z.fok
    Bp = Pn * Dp - B.S2klM2 * Z.fo3k
    q4, kfo = Z.q4[0] - B.b * Z.q4[1], (B.k * 4) * Z.fo
    prove(FIRST, cell, q4 * Pn - kfo * W)
    prove(SECOND, cell, Bp)
    prove(LAST, cell, q4 * Bp - W * (kfo * Dp + Z.s2 * Pn), B.C * Z.fo2r * W, "z")


def five_plain(B, Z, cell):
    """27(5) with e_z = delta = 0 (high, left): p_z = p, f K d' = Dp, f K B_z = Bp."""
    Dp = Z.D * B.K - B.betaM2 * Z.fk
    Bp = Dp - B.lmp * Z.fk
    q4, kf = Z.q4[0] - B.b * Z.q4[1], (B.k * 4) * Z.f
    finish(B, Z, cell, B.p * q4 - kf, Bp, B.p * q4 * Bp - B.pK * Z.s2 - kf * Dp, B.C * Z.fr, "z")


def five_right(B, Z, cell):
    """27(5) with e_z = delta = 0, lambda = 1, mu = k^(1/2)/p: f d' = Dp, f p B_z = Bp."""
    Dp = Z.D - Z.fk * B.beta
    Bp = B.p * Dp - Z.fk
    q4, kf = Z.q4[0] - B.b * Z.q4[1], (B.k * 4) * Z.f
    finish(B, Z, cell, B.p * q4 - kf, Bp, q4 * Bp - kf * Dp - B.p * Z.s2, Z.fr * 2, "zb")


def finish(B, Z, cell, Qp, Bp, J, C, roots):
    prove(SECOND, cell, Bp)
    if not (B.region in ("left", "right") and Z.tight):
        prove(FIRST, cell, Qp)
        prove(LAST, cell, J, C, roots)
        return
    prove_tight(FIRST, cell, Qp)                              # both sides of a*: the roots are replaced by taylor_bound
    C = C * taylor_bound(Z.ends, Z.z)
    if roots == "zb":
        L = taylor_bound(B.ends, B.b)
        prove("the lower bound of sqrt(1-b^2) is >= 0", Cell(cell.name, None, B.ends), L)
        C = C * L
    prove_tight(LAST, cell, J + C)


# ------------------------------------------------------------------------------------ Lemma 31
def check_part(F, region, first, last):
    """All conditions of Lemma 31(a) for one family and the cells first..last-1 of b of one region."""
    if region == "z":
        return check_z(F)
    lemma_28 = region in ("zero", "low")
    zs = z_cells(F)
    for B in b_cells(F, region)[first:last]:
        name = f"{F.name}, {region}, " + ("b = 0" if region == "zero" else between("b", B.ends))
        cell, rest = Cell(name, None, B.ends), rest_28 if lemma_28 else rest_27
        (numbers_28 if lemma_28 else numbers_27)(F, B, cell)
        u = Fraction(3, 4) - B.b / 2                          # D(b) >= u and D(-b) >= u on the singletons
        rest(B, cell, ONE, u, u, "singletons")
        for Z in zs:
            cell = Cell(f"{name}; {Z.name}", Z.ends, B.ends)
            if Z.kind == "active":
                (active_28 if lemma_28 else active_27)(F, B, Z, cell)
                continue
            z, base, side = Z.z, Fraction(5, 4) - Z.w - Z.z / 2, B.b * (Z.z - HALF)
            rest(B, cell, ONE, base - side, base + side, "passive pair, label z")
            V, side = Z.w * 4, B.b * (z + HALF)               # D(-z; (1-z^2)/(4w), +-b) = (4 w (5/4 + z/2 +- b (z+1/2)) - (1-z^2)) / (4 w)
            base = (Fraction(5, 4) + z / 2) * V - Z.s2
            rest(B, cell, V, base + V * side, base - V * side, "passive pair, label -z")


def run(task):
    F, region, first, last = task
    COUNT.update(conditions=0, pieces=0)
    try:
        check_part(F, region, first, last)
    except Rejected as error:
        return F.number, dict(COUNT), str(error)
    return F.number, dict(COUNT), None


def tasks_of(F, size=6):
    """The parts of the work for one family: region z, then all regions of b in portions of at most size cells."""
    out = [(F, "z", 0, 0)]
    for region in ("left", "right", "zero", "low", "mid", "high"):
        n = 1 if region in ("left", "right", "zero") else len(F.tables[region]["b"]) - 1 if region in F.tables else 0
        if region != "zero" or region in F.tables:
            out += [(F, region, i, min(i + size, n)) for i in range(0, n, size)]
    return out


def check_fit(families):
    """Lemma 31(b). The ends of all classes and all numbers from cut [0, 1] into closed intervals. A class contains such an
    interval or no inner point of it. So it is enough that every multiset of five intervals fits, each interval as a whole."""
    cuts = sorted({0, UNIT} | {F.start for F in families} | {c.z[i][0] for F in families for c in F.classes for i in (0, -1)})
    pieces = list(zip(cuts, cuts[1:]))
    least = []                                                # for each family and interval the smallest cap of a class that contains it
    for F in families:
        caps = [min((c.cap for c in F.classes if c.z[0][0] <= x and y <= c.z[-1][0]), default=None) for x, y in pieces]
        least.append((F.Sigma, [cap if F.start <= x else None for cap, (x, y) in zip(caps, pieces)]))
    count = 0
    for five in combinations_with_replacement(range(len(pieces)), 5):
        count += 1
        for Sigma, caps in least:                             # F.start <= the smallest number holds if all five entries are there
            chosen = [caps[i] for i in five]
            if None not in chosen and sum(chosen) <= Sigma:
                break
        else:
            raise Rejected("(b): no family fits five numbers in the intervals " + ", ".join(f"({pieces[i][0] / UNIT}, {pieces[i][1] / UNIT})" for i in five))
    return len(pieces), count


def verify(path, jobs):
    start = time.time()
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError as error:
        raise Rejected(f"malformed file: {error}") from None
    print(f"file {path}\nSHA-256 {hashlib.sha256(raw).hexdigest()}", flush=True)
    families = read_file(raw)
    pieces, count = check_fit(families)
    print(f"(b) {count} sets of five of {pieces} intervals of z: each one fits one of the {len(families)} families", flush=True)
    tasks = [task for F in families for task in tasks_of(F)]
    done = {F.number: {"conditions": 0, "pieces": 0} for F in families}
    pool = Pool(jobs) if jobs > 1 else None
    try:
        for number, counts, failure in (pool.imap(run, tasks) if pool else map(run, tasks)):
            if failure:
                raise Rejected(failure)
            for key in counts:
                done[number][key] += counts[key]
    finally:
        if pool:
            pool.terminate()
            pool.join()
    for F in families:
        print(f"(a) {F.name}: {done[F.number]['conditions']} conditions on cells, {done[F.number]['pieces']} pieces checked")
    print(f"(a) all families: {sum(d['conditions'] for d in done.values())} conditions on cells, {sum(d['pieces'] for d in done.values())} pieces checked, "
          f"{len(tasks)} parts, {time.time() - start:.0f} s with {jobs} process{'es' if jobs > 1 else ''}")


def main():
    parser = argparse.ArgumentParser(description="Second verifier for Lemma 31 (at most five pairs)")
    parser.add_argument("certificate")
    parser.add_argument("--jobs", type=int, default=1, help="number of processes")
    options = parser.parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")
    try:
        verify(options.certificate, max(1, options.jobs))
    except Rejected as error:
        print(f"REJECTED: {error}")
        return 1
    except Exception as error:                                # not foreseen, so nothing is proved
        print(f"REJECTED: unexpected error {type(error).__name__}: {error}")
        return 1
    print("VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
