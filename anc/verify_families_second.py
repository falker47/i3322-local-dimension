#!/usr/bin/env python3
"""Second, independent verifier for families.json: Lemma 37 of the paper.

The 84 families give the bound 1/4 + 6.4e-5 for (T1), which is Theorem 33(a) except for one set of parameters, and for (T2), which is
Proposition 34 if the smallest of the twelve parameters is at most .518 (if it is larger, Theorem 15(a) gives the bound 1/4).  The set left
out in (T1), (83) in the paper, and beta_12 > 1/4 + 6.4e-5 are left to contact_family.json (verify_contact_second.py).

    python verify_families_second.py families.json [--jobs N]

Written from a text of the proof and from a description of the file, without the first verifier and the generator; shortened later, with the same
conditions.  Lemmas and equations have the numbers of the paper; 27(5) is condition (5) of Lemma 27.  Standard library only; no floating-point
number takes part in a decision (decimals occur in messages only).

WHAT IS PROVED if the last line is VERIFIED and the exit code 0.  (A refusal, also of a malformed file, ends with REJECTED and exit code 1.)
v = 1/4 + 6.4e-5 is the bound and e = 1 + v takes the place of 5/4.
 (a) For each family, with the numbers read as in Section 1: the hypotheses of Sections 10.3 and 10.4 of the paper and of Lemma 35(a) hold for
     all labels z in the classes and for each list of the family; and for every b in [b_0, 1), b_0 the first node of low, the conditions of
     Lemma 28 (low) or of Lemma 27 with the numbers eta of (82) (mid, high) hold for all z in the active classes and, on E_0, for all z
     in the passive classes at both labels z, -z and, if the family has singletons = 1, for singletons.
 (b) (T2) Every six numbers in (0, 1) whose smallest z_0 is at most .518 fit a family with singletons = 0 and b_0 <= z_0.
 (c) (T1) Every five numbers in (0, 1) fit a family with singletons = 1 and b_0 = 0, except possibly those whose smallest is in
     [.805, .857] while the other four are in [.8622, 1).
"Fit": each number can be put into a class that contains it, so that one of the lists says how many are in the active classes of each group.

WHY THIS GIVES (T1) without the exceptional set, and (T2).  It is enough to consider a projector A_3 with a regular W = W_A (Lemma 22).  Each
pair of Alice takes the numbers of its class at its parameter; no lemma asks that parameters are different.  The matrix weight (41) is made of
these numbers and does not depend on b.  By (a) K_b >= 0 for b in [b_0, 1), and for b = 1 by continuity, so Lemma 19 with e in place of 5/4
gives I <= v if every b of Bob is in [b_0, 1].
 * (T1): Alice has five pairs, which may be assumed (end of Section 11.4 of the paper), and b_0 = 0, so nothing is asked of Bob.
 * (T2): both parties have six pairs and no singletons, and no parameter of Bob is smaller than z_0, so only b in [z_0, 1), a part of [b_0, 1),
   is needed (b = 0 and b = 1 would belong to singletons of Bob), and there are no conditions for singletons of Alice.

1. THE FILE.  An integer n means n/10^8.  A function of z or b is affine between neighbouring nodes.  A cell is an interval between neighbouring
nodes of z times one of b, with coordinates 0 <= t, s <= 1.  gamma = beta, Sigma = sigma, Theta_0 = theta, N = nest (Sigma' in the paper).  Active class:
f_z = 1.0580127 - z/2 - z^2/2 - phi, a, kappa = root^2, omega = o, u, cap = caps[group].  (This f_z is H_+(z) - phi up to 2e-9; the lemmas
allow any numbers f_z, so sqrt(3) is not needed.)  Passive class: weight w at z and (1-z^2)/(4w) at -z.  The three tables low, mid, high have to
join without a gap, and high has to end at 1.

2. HYPOTHESES WITHOUT b.  gamma > 0, Sigma > Theta_0 > 0, N > 0; cap > 0, cap + Theta_0 <= Sigma; sum of n_c cap_c <= Sigma for each list n (these are (48)).
On each cell of z: f > 0, d = gamma + a - 1/f > 0, a >= 0, a <= o cap, root >= 0, kappa <= o <= 1, o > 0, kappa <= u <= 1, u > 0; w > 0.
N >= a_1 + u_1(a_2 + u_2(...)) for all pairs that a list allows and any order: N(n) = max (a_z + u_z N(n - 1_c)) over groups c with n_c > 0 and
z in an active class of the group, N(0) = 0; the function is affine in z between nodes, so the nodes are enough.

3. CONDITIONS WITH b, AS POLYNOMIALS.  k = (1-b^2)/4, s2 = 1-z^2 = s_z^2.  Put
     A = gamma + a,  D = A f - 1 = f d,  S = A + o (Sigma - cap) = gamma + x_z,  T = gamma + o Theta_0,  eo = o - kappa = o eps_z,  eu = u - kappa = u eps^u_z,
     hat = (1-o)(S + gamma o) = S^2 c^_z.
   s2/(4f) + tau^2/d = s2 A/(4D), because tau = s_z/(2f) and f d + 1 = f A.  So, with D(x; alpha, v) = e - alpha - x/2 - v (x - 1/2),
     P_z, N_z = D(z; f, +-b),   m_z = D(-z; s2 A/(4D), b),   q_z - tau^2/d = D(-z; s2 A/(4D), -b),   q_z = q' - s2/(4f) with q' = D(-z; 0, -b).
   (50), (51) with delta = X/c, rho = Y/c, c > 0:  1 - h_0 = U/(X (Y-X) (gamma + ot Theta_0)^2),  L_z = V (o - ot)^2/(T^2 U),
     U = X (Y-X) (gamma + ot Theta_0)^2 - l (gamma + Theta_0) ot^2 Y c,   V = l (gamma + Theta_0) gamma^2 X (Y-X).
   LEMMA 28: N^ = k/Ph, delta_1 = (1-nu) Ph - p1, delta_2 = (nu k - p2 Ph)/Ph.  28(2) is multiplied by S^2 T^2 U_1 and Ph S^2 T^2 U_2, 28(3) by 4 D o and
     4 D o Ph, 28(4) by the denominator of the element of D(+-b) and by Ph.
   LEMMA 27 on mid, with the largest eta_0 = (1-g)/(gamma (1-g) + N) and eta_z = (1-g) eps^u/(gamma (1-g) eps^u + N).  K = k lambda, M = mu^2 p^2, E = K - M = K(1-g):
     eta_0 = E/Rd,  r = Rn/Rd,  Rd = gamma E + N K,  Rn = (p + delta) Rd + lambda E;   eta_z = E eu/w,  w = gamma E eu + K v,  v = N u,  lambda_z/lambda = K v/w > 0,
     p_z = Q/(o w),  Q = R w + lambda E eu o,  R = p o + delta eo,   mu_z = K v mu p o root/Q,
     d_z - gamma g kappa lambda_z/lambda = D'/w - 1/f,  D' = A w - gamma M v kappa,
     B_z = B'/Q - 1/f,  B' = A Q - M v kappa (gamma R + lambda o),  because gamma Q + lambda K v o = w (gamma R + lambda o).
     27(5): 4 f Q (q_z - k/p_z) = f G - s2 Q >= 0,  G = 4 (q' Q - k o w);   f Q B_z = f B' - Q >= 0;   and 4 f Q times the last inequality is J + C s_z >= 0,
     J = 4 f (q' B' - k o D') - G - s2 B',  C = 4 K v mu p o root >= 0,  because k o (Q D' - w B') = (K v mu p o root)^2.
     27(2) is multiplied by S^2 Rd (E_0: Rd and the denominator), 27(3) by 4 D, (51) by S T^2 U.  27(1) is needed for delta = 0 only.
   LEMMA 27 on high, l = delta = eta = 0, m = p + lambda/gamma, so rho = 0 and 27(4) is true:  p_z = p, lambda_z = lambda, mu_z = mu root, and 27(5) is
     the same as above with w = K, R = p, Q = p K, v = 1 and 1 in the place of o.
   E_0: the elements of D(+-b) are D(z; w, +-b) and D(-z; s2/(4w), +-b) for a passive pair, and e - 1/2 +- b/2, e - 1/2 -+ b/2, e + 1/2 +- 3b/2 for
     singletons with the labels 0, 1, -1; none of these is below e - 1/2 - b/2, and both D(b) and D(-b) reach it.
   All multipliers are positive for b < 1 by hypotheses that are proved separately.  All inequalities are proved on closed cells.

4. A POLYNOMIAL IS >= 0 ON A CELL.  Polynomials are exact: sum c_ij (1-t)^(n-i) t^i (1-s)^(m-j) s^j with rational c_ij.  If no c_ij is negative (if
   all are positive), the polynomial is >= 0 (> 0); otherwise the cell is halved.  In J + C s_z >= 0 the root is replaced by its chord with ends
   rounded down: sqrt(1-z^2) is concave and C >= 0; the chord is taken again on each half.  A negative value at a corner of a box, or 80
   halvings without success, is a refusal.

5. THE COVERING.  The ends of the classes (and b_0, .518) cut [0, 1] into closed intervals.  A class contains such an interval or no inner point of
   it.  For each multiset of intervals one family has to take all of them, each interval as a whole.  Intervals that lie in classes of the same
   groups, for all families that are considered, are treated once.  (T1): the exceptional set is one more family, (U), with one place in
   [.805, .857] and four in [.8622, 1].  (T2): for each interval of z_0, only families with b_0 <= its lower end, and the other five numbers in this
   interval or in higher ones.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement
from math import comb, gcd, isqrt
from multiprocessing import Pool
from types import SimpleNamespace as Record

UNIT = 10**8                                  # the integers of the file are in units 1/UNIT
ROOT_UNIT = 10**20                            # the lower bounds of s_z are in units 1/ROOT_UNIT
MAX_HALVINGS = 80
HALF = Fraction(1, 2)
e = Fraction(5, 4) + Fraction(64, 10**6)      # e = 1 + v
H0 = Fraction(105801270, UNIT)                # 5/8 + sqrt(3)/4, rounded
Z0_MAX = 51800000                             # (T2): the smallest number is at most this
# (T1): the family (U) of contact_family.json takes the sets with the smallest number in [.805, .857] and the other four in [.8622, 1)
FAMILY_U = Record(b0=0, sets=[(1, 4)], classes=[Record(kind="active", group=0, z=(80500000, 85700000)), Record(kind="active", group=1, z=(86220000, UNIT))])

REGIONS = {"low": ("Ph", "nu", "l1", "l2", "p1", "p2", "g1", "g2", "o1", "o2"),
           "mid": ("p", "lambda", "l", "mu", "delta", "m", "ot"),
           "high": ("p", "lambda", "mu")}
KINDS = {"active": ("phi", "a", "root", "o", "u"), "passive": ("w",)}


class Rejected(Exception):
    """A condition is false or was not proved, or the file is malformed.  The message contains the place."""


# ------------------------------------------------------------------------------------ exact polynomials on a cell
def convolution(A, B):
    out = [[0] * (len(A[0]) + len(B[0]) - 1) for _ in range(len(A) + len(B) - 1)]
    for i, row_a in enumerate(A):
        for j, row_b in enumerate(B, i):
            row = out[j]
            for k, x in enumerate(row_a):
                if x:
                    for l, y in enumerate(row_b, k):
                        row[l] += x * y
    return out


def elevated(A, n, m):
    """The same polynomial with the degrees n, m: products with 1 = (1-t) + t and 1 = (1-s) + s."""
    while len(A) <= n:
        A = [A[0]] + [[x + y for x, y in zip(r, s)] for r, s in zip(A[1:], A)] + [A[-1]]
    while len(A[0]) <= m:
        A = [[r[0]] + [x + y for x, y in zip(r[1:], r)] + [r[-1]] for r in A]
    return A


class Poly:
    """(1/den) sum_ij c_ij (1-t)^(n-i) t^i (1-s)^(m-j) s^j with integers c_ij and den > 0."""
    __slots__ = ("c", "den")

    def __init__(self, c, den=1):
        self.c, self.den = c, den

    def degrees(self):
        return len(self.c) - 1, len(self.c[0]) - 1

    def __mul__(self, other):
        other = as_poly(other)
        return Poly(convolution(self.c, other.c), self.den * other.den)

    def __add__(self, other):
        other = as_poly(other)
        n, m = map(max, self.degrees(), other.degrees())
        g = gcd(self.den, other.den)
        p, q = other.den // g, self.den // g
        return Poly([[p * x + q * y for x, y in zip(r, s)] for r, s in zip(elevated(self.c, n, m), elevated(other.c, n, m))], self.den * p)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, number):
        return self * (1 / Fraction(number))

    def __pow__(self, n):
        return self if n == 1 else self * self**(n - 1)

    __rmul__, __radd__ = __mul__, __add__

    def reduced(self):
        """The same polynomial with smaller integers."""
        g = gcd(self.den, *(x for r in self.c for x in r))
        return Poly([[x // g for x in r] for r in self.c], self.den // g)


def as_poly(x):
    if isinstance(x, Poly):
        return x
    x = Fraction(x)
    return Poly([[x.numerator]], x.denominator)


ONE = as_poly(1)


def affine(v0, v1, in_z):
    """The function with the values v0, v1 (integers in units 1/UNIT) at the two ends of the cell, affine in z or in b."""
    return Poly([[v0], [v1]] if in_z else [[v0, v1]], UNIT).reduced()


# ------------------------------------------------------------------------------------ proof that a polynomial is >= 0
class Cell:
    """Name of a cell and its ends (None if the condition does not contain the variable)."""
    def __init__(self, name, z=None, b=None):
        self.name = name
        self.z, self.b = ([Fraction(x, UNIT) for x in ends] if ends else None for ends in (z, b))


def transposed(a):
    return [list(r) for r in zip(*a)]


def halves(f, in_z):
    """f on the two halves of the cell: t = u/2 and 1-t = (2(1-u) + u)/2, and the same from the other end."""
    c = f.c if in_z else transposed(f.c)
    n, out = len(c) - 1, []
    for a in (c, c[::-1]):
        out.append([[sum(comb(n - l, i - l) * x for l, x in enumerate(column[:i + 1])) << n - i for column in zip(*a)] for i in range(n + 1)])
    return [Poly(a if in_z else transposed(a), f.den << n) for a in (out[0], out[1][::-1])]


def chord(z):
    """The chord of s_z between the ends of a cell, with values rounded down; it is not above s_z, because sqrt(1-z^2) is concave."""
    return Poly([[isqrt(int((1 - x * x) * ROOT_UNIT**2))] for x in z], ROOT_UNIT)


COUNT = {"conditions": 0, "boxes": 0}


def prove(what, cell, J, C=None, strict=False):
    """Proves J >= 0 on the cell (J > 0 if strict), or J + C s_z >= 0, where C >= 0 is known from the signs of its factors."""
    COUNT["conditions"] += 1
    stack = [(J, C, cell.z, cell.b, 0, 0)]                    # g, h: how often z and b were halved
    while stack:
        J, C, z, b, g, h = stack.pop()
        f = J if C is None else J + C * chord(z)
        least = min(map(min, f.c))
        if least > 0 or least == 0 and not strict:
            COUNT["boxes"] += 1
            continue
        corners = f.c[0][0], f.c[0][-1], f.c[-1][0], f.c[-1][-1]                  # values of f there, times den
        if min(corners) < 0 or g + h == MAX_HALVINGS:
            place = ", ".join(f"{x} in [{float(ends[0]):.12g}, {float(ends[1]):.12g}]" for x, ends in (("z", z), ("b", b)) if ends)
            raise Rejected(f"{what}: false or not proved for {place} [{cell.name}]")
        n, m = f.degrees()
        in_z = m == 0 or n > 0 and g <= h
        lo, hi = z if in_z else b
        J, C = halves(J, in_z), (None, None) if C is None else halves(C, in_z)
        for i, half in enumerate(((lo, (lo + hi) / 2), ((lo + hi) / 2, hi))):
            stack.append((J[i], C[i], half, b, g + 1, h) if in_z else (J[i], C[i], z, half, g, h + 1))


def positive(what, cell, J):
    prove(what, cell, J, strict=True)


# ------------------------------------------------------------------------------------ the file
def demand(condition, message):
    if not condition:
        raise Rejected(f"malformed file: {message}")


def is_integer(x):
    return type(x) is int                                                         # false for true and false


def read_table(table, nodes, names, extra, where):
    """Functions given by their values at common nodes, which increase strictly in [0, 1]."""
    demand(isinstance(table, dict) and set(table) == {nodes, *names, *extra}, f"{where}: wrong entries")
    for key in (nodes, *names):
        demand(isinstance(table[key], list) and len(table[key]) == len(table[nodes]) >= 2, f"{where}: {key} is no list of the right length")
        demand(all(map(is_integer, table[key])), f"{where}: {key} contains something that is no integer")
    x = table[nodes]
    demand(x[0] >= 0 and x[-1] <= UNIT and all(p < q for p, q in zip(x, x[1:])), f"{where}: the nodes do not increase in [0, 1]")
    return {key: tuple(table[key]) for key in (nodes, *names)}


def read_family(data, number):
    keys = {"name", "singletons", "beta", "sigma", "theta", "nest", "caps", "sets", "classes", "low", "mid", "high"}
    demand(isinstance(data, dict) and set(data) == keys, f"family {number}: wrong entries")
    demand(isinstance(data["name"], str), f"family {number}: the name is no string")
    name = f"family {number} ({data['name']})"
    demand(is_integer(data["singletons"]) and data["singletons"] in (0, 1), f"{name}: singletons is not 0 or 1")
    demand(all(is_integer(data[key]) for key in ("beta", "sigma", "theta", "nest")), f"{name}: beta, sigma, theta, nest have to be integers")
    caps, sets = data["caps"], data["sets"]
    demand(isinstance(caps, list) and all(map(is_integer, caps)), f"{name}: caps is no list of integers")
    demand(isinstance(sets, list) and all(isinstance(n, list) and len(n) == len(caps) and all(is_integer(x) and x >= 0 for x in n) for n in sets),
           f"{name}: sets is no list of lists with one number >= 0 for each group")
    demand(isinstance(data["classes"], list), f"{name}: classes is no list")
    classes = []
    for i, c in enumerate(data["classes"], 1):
        kind, where = c.get("kind") if isinstance(c, dict) else None, f"{name}, class {i}"
        demand(kind in ("active", "passive"), f"{where}: wrong kind")
        table = read_table(c, "z", KINDS[kind], ("kind", "group") if kind == "active" else ("kind",), where)
        if kind == "active":
            demand(is_integer(c["group"]) and 0 <= c["group"] < len(caps), f"{where}: there is no such group")
        classes.append(Record(kind=kind, group=c.get("group"), name=f"{where}, {kind} on [{table['z'][0] / UNIT}, {table['z'][-1] / UNIT}]", **table))
    tables = {region: read_table(data[region], "b", names, (), f"{name}, {region}") for region, names in REGIONS.items()}
    demand(tables["low"]["b"][-1] == tables["mid"]["b"][0] and tables["mid"]["b"][-1] == tables["high"]["b"][0], f"{name}: low, mid, high leave a gap or overlap")
    demand(tables["high"]["b"][-1] == UNIT, f"{name}: high does not end at 1")
    gamma, Sigma, Theta0, nest = (Fraction(data[key], UNIT) for key in ("beta", "sigma", "theta", "nest"))
    return Record(name=name, singletons=data["singletons"], gamma=gamma, Sigma=Sigma, Theta0=Theta0, nest=nest, caps=[Fraction(x, UNIT) for x in caps],
                  sets=[tuple(n) for n in sets], classes=classes, tables=tables, b0=tables["low"]["b"][0])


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


# ------------------------------------------------------------------------------------ hypotheses without b
def check_numbers(F):
    """Hypotheses that contain neither z nor b, the sums of the caps, and the number N for every list (exact)."""
    def ask(condition, what):
        COUNT["conditions"] += 1
        if not condition:
            raise Rejected(f"{what} [{F.name}]")
    ask(F.gamma > 0, "gamma > 0: fails")
    ask(F.Sigma > F.Theta0 > 0, "Sigma > Theta_0 > 0: fails")
    ask(F.nest > 0, "N > 0: fails")
    for c, cap in enumerate(F.caps):
        ask(cap > 0, f"cap > 0: fails for group {c}")
        ask(cap + F.Theta0 <= F.Sigma, f"cap + Theta_0 <= Sigma: fails for group {c}")
    points = [{(Fraction(a, UNIT), Fraction(u, UNIT)) for C in F.classes if C.kind == "active" and C.group == c for a, u in zip(C.a, C.u)}
              for c in range(len(F.caps))]

    @cache
    def nested(n):
        """The largest a_1 + u_1(a_2 + u_2(...)) for the list n."""
        return max([0] + [a + u * nested(n[:c] + (n[c] - 1,) + n[c + 1:]) for c in range(len(n)) if n[c] for a, u in points[c]])
    for n in F.sets:
        ask(sum(x * cap for x, cap in zip(n, F.caps)) <= F.Sigma, f"sum of the caps <= Sigma: fails for the list {list(n)}")
        ask(nested(n) <= F.nest, f"N is not a bound for the list {list(n)}: a_1 + u_1(a_2 + ...) reaches {float(nested(n)):.12g} > {float(F.nest)}")


def z_cells(F):
    """The functions of z on every cell of every class, with the names of Section 3 of the text above."""
    out = []
    for c in F.classes:
        for i in range(len(c.z) - 1):
            ends = c.z[i], c.z[i + 1]
            z = affine(*ends, True)
            Z = Record(kind=c.kind, ends=ends, name=f"{c.name}, z between {ends[0] / UNIT} and {ends[1] / UNIT}", z=z, s2=1 - z * z)
            out.append(Z)
            if c.kind == "passive":
                Z.w = affine(c.w[i], c.w[i + 1], True)
                continue
            phi, a, root, o, u = (affine(x[i], x[i + 1], True) for x in (c.phi, c.a, c.root, c.o, c.u))
            kappa, cap = root**2, F.caps[c.group]
            f = (H0 - z * z / 2 - z / 2 - phi).reduced()
            A = F.gamma + a
            D, S = (A * f - 1).reduced(), A + o * (F.Sigma - cap)
            vars(Z).update(a=a, root=root, o=o, u=u, kappa=kappa, cap=cap, eo=o - kappa, eu=u - kappa, f=f, A=A, D=D, S=S, T=F.gamma + o * F.Theta0,
                           hat=(1 - o) * (S + o * F.gamma))
    return out


def check_z(zs):
    """The hypotheses that contain only z (Sections 10.3 and 10.4 and Lemma 35(a) of the paper)."""
    for Z in zs:
        cell = Cell(Z.name, Z.ends)
        if Z.kind == "passive":
            positive("w_z > 0", cell, Z.w)
            continue
        positive("f_z > 0", cell, Z.f)
        positive("d_z > 0", cell, Z.D)
        prove("a_z >= 0", cell, Z.a)
        prove("a_z <= o_z cap", cell, Z.o * Z.cap - Z.a)
        prove("root_z >= 0", cell, Z.root)
        prove("kappa_z <= o_z", cell, Z.eo)
        prove("kappa_z <= u_z", cell, Z.eu)
        for letter, x in (("o", Z.o), ("u", Z.u)):
            positive(f"{letter}_z > 0", cell, x)
            prove(f"{letter}_z <= 1", cell, 1 - x)


# ------------------------------------------------------------------------------------ hypotheses with b only
def numbers_L(F, cell, tag, l, ot, X, Y, c):
    """The hypotheses on l, omega-bar, delta = X/c, rho = Y/c and h_0; returns U and V."""
    gamma, Theta0 = F.gamma, F.Theta0
    XY = X * (Y - X)
    U = XY * (gamma + ot * Theta0)**2 - l * ot**2 * Y * c * (gamma + Theta0)
    prove(f"{tag}: l >= 0", cell, l)
    positive(f"{tag}: omega-bar > 0", cell, ot)
    prove(f"{tag}: omega-bar <= 1", cell, 1 - ot)
    prove(f"{tag}: omega-bar (Theta_0 + 2 gamma) >= gamma", cell, ot * (Theta0 + 2 * gamma) - gamma)
    positive(f"{tag}: delta > 0", cell, X)
    positive(f"{tag}: delta < rho", cell, Y - X)
    positive(f"{tag}: h_0 < 1", cell, U)
    return U, l * XY * ((gamma + Theta0) * gamma**2)


def numbers_28(F, B, cell):
    k, Ph, nu, p1, p2 = B.k, B.Ph, B.nu, B.p1, B.p2
    positive("Lemma 28: Ph > 0", cell, Ph)
    positive("Lemma 28: nu > 0", cell, nu)
    positive("Lemma 28: nu < 1", cell, 1 - nu)
    for i, l, p in ((1, B.l1, p1), (2, B.l2, p2)):
        prove(f"Lemma 28: l_{i} <= 1", cell, 1 - l)
        positive(f"Lemma 28: p_{i} > 0", cell, p)
    B.X1, B.X2 = (1 - nu) * Ph - p1, nu * k - p2 * Ph                                  # delta_1, and delta_2 times Ph
    B.U1, B.V1 = numbers_L(F, cell, "28(1), i = 1", B.l1, B.o1, B.X1, B.g1 - p1, ONE)
    B.U2, B.V2 = numbers_L(F, cell, "28(1), i = 2", B.l2, B.o2, B.X2, (B.g2 - p2) * Ph, Ph)


def numbers_27(F, B, cell):
    gamma, k, p, lam, mu = F.gamma, B.k, B.p, getattr(B, "lambda"), B.mu
    positive("Lemma 27: p > 0", cell, p)
    positive("Lemma 27: lambda > 0", cell, lam)
    prove("Lemma 27: mu >= 0", cell, mu)
    prove("Lemma 27: lambda + l <= 1", cell, 1 - lam - B.l if B.region == "mid" else 1 - lam)
    K, M = k * lam, (mu * p)**2
    E = K - M
    prove("Lemma 27: g <= 1", cell, E)
    B.lam, B.K, B.M, B.E = lam, K, M, E
    if B.region == "high":
        B.Rn, B.Rd, B.m = p, ONE, p + lam / gamma
        return
    B.Rd = gamma * E + F.nest * K
    B.Rn = (p + B.delta) * B.Rd + lam * E
    B.U, B.V = numbers_L(F, cell, "27(4)", B.l, B.ot, B.delta, B.m - p - lam / gamma, ONE)


# ------------------------------------------------------------------------------------ conditions at a label
def element(x, alpha, v, V=ONE):
    """V D(x; alpha/V, v)"""
    return V * (e - x / 2 - v * (x - HALF)) - alpha


def rest_28(B, cell, V, plus, minus, label):
    """28(4) at a label of E_0 with D(b) = plus/V, D(-b) = minus/V, V > 0."""
    prove(f"28(4): D(b) >= g_1 + nu Ph, {label}", cell, plus - V * (B.g1 + B.nu * B.Ph))
    prove(f"28(4): D(-b) >= g_2 + (1-nu) Nh, {label}", cell, minus * B.Ph - V * (B.g2 * B.Ph + (1 - B.nu) * B.k))


def rest_27(B, cell, V, plus, minus, label):
    """27(2), 27(3) at a label of E_0."""
    prove(f"27(2): r D(-b) >= k, {label}", cell, B.Rn * minus - V * (B.k * B.Rd))
    prove(f"27(3): D(b) >= m, {label}", cell, plus - V * B.m)


def active_28(F, B, Z, cell):
    b, k, Ph, nu, z, o, D4, S2, T2 = B.b, B.k, B.Ph, B.nu, Z.z, Z.o, 4 * Z.D, Z.S**2, Z.T**2
    P, N, m4, qd4 = element(z, Z.f, b), element(z, Z.f, -b), element(-z, Z.s2 * Z.A, b, D4), element(-z, Z.s2 * Z.A, -b, D4)
    prove("28(2): P~_z + l_1/(gamma+x_z) - L^1_z >= Ph", cell,
          ((P - Ph) * S2 + (1 - B.l1) * Z.hat + B.l1 * Z.S) * T2 * B.U1 - S2 * (o - B.o1)**2 * B.V1)
    prove("28(2): N~_z + l_2/(gamma+x_z) - L^2_z >= Nh", cell,
          ((N * Ph - k) * S2 + ((1 - B.l2) * Z.hat + B.l2 * Z.S) * Ph) * T2 * B.U2 - S2 * (o - B.o2)**2 * Ph * B.V2)
    prove("28(3): (p_1 + delta_1 eps_z)(q_z - tau_z^2/d_z - g_2) >= (1-nu)^2 k", cell,
          (B.p1 * o + B.X1 * Z.eo) * (qd4 - D4 * B.g2) - D4 * o * (1 - nu)**2 * k)
    prove("28(3): (p_2 + delta_2 eps_z)(m_z - g_1) >= nu^2 k", cell,
          (B.p2 * Ph * o + B.X2 * Z.eo) * (m4 - D4 * B.g1) - D4 * o * nu**2 * k * Ph)


def active_27(F, B, Z, cell):
    gamma, b, k, p, lam, K, M, z, f, A, S, s2 = F.gamma, B.b, B.k, B.p, B.lam, B.K, B.M, Z.z, Z.f, Z.A, Z.S, Z.s2
    P, N, m4, q = element(z, f, b), element(z, f, -b), element(-z, s2 * A, b, 4 * Z.D), element(-z, 0, -b)               # q = q'
    prove("27(2): r (N_z + c^_z) >= k", cell, B.Rn * (N * S**2 + Z.hat) - k * B.Rd * S**2)
    prove("27(3): m_z >= m", cell, m4 - 4 * Z.D * B.m)
    if B.region == "mid":
        prove("27(4): (51)", cell, ((P - p - B.delta) * S + B.l) * Z.T**2 * B.U - S * (Z.o - B.ot)**2 * B.V)
        o, v, R = Z.o, F.nest * Z.u, p * Z.o + B.delta * Z.eo
        w = gamma * B.E * Z.eu + K * v
        Q = R * w + lam * B.E * (Z.eu * o)
    else:
        prove("27(1): P_z >= p", cell, P - p)
        o, v, R, w, Q = ONE, ONE, p, K, p * K
    D1, B1, G = A * w - gamma * M * (v * Z.kappa), A * Q - M * (v * Z.kappa) * (gamma * R + lam * o), 4 * (q * Q - k * o * w)
    prove("27(5): q_z - k/p_z >= 0", cell, f * G - s2 * Q)
    prove("27(5): B_z >= 0", cell, f * B1 - Q)
    prove("27(5): (q_z - k/p_z) B_z >= (mu_z - tau_z)^2", cell, 4 * f * (q * B1 - k * o * D1) - G - s2 * B1, 4 * K * B.mu * p * (v * o * Z.root))


# ------------------------------------------------------------------------------------ all conditions of a family
def check_family(F):
    """Part (a) for one family; returns the numbers of conditions and of boxes."""
    COUNT.update(conditions=0, boxes=0)
    zs = z_cells(F)
    check_numbers(F)
    check_z(zs)
    for region, names in REGIONS.items():
        table = F.tables[region]
        numbers, rest, active = (numbers_28, rest_28, active_28) if region == "low" else (numbers_27, rest_27, active_27)
        for i in range(len(table["b"]) - 1):
            ends = table["b"][i], table["b"][i + 1]
            b = affine(*ends, False)
            B = Record(region=region, b=b, k=(1 - b * b) / 4, **{key: affine(table[key][i], table[key][i + 1], False) for key in names})
            name = f"{F.name}, {region}, b between {ends[0] / UNIT} and {ends[1] / UNIT}"
            cell = Cell(name, None, ends)
            numbers(F, B, cell)
            if F.singletons:
                u = e - HALF - b / 2                          # the least value of D(b) and of D(-b) at singletons
                rest(B, cell, ONE, u, u, "singletons")
            for Z in zs:
                cell = Cell(f"{name}; {Z.name}", Z.ends, ends)
                if Z.kind == "active":
                    active(F, B, Z, cell)
                    continue
                for label, x, alpha, V in (("z", Z.z, Z.w, ONE), ("-z", -Z.z, Z.s2, 4 * Z.w)):
                    rest(B, cell, V, element(x, alpha, b, V), element(x, alpha, -b, V), f"passive pair, label {label}")
    return dict(COUNT)


# ------------------------------------------------------------------------------------ the covering
def places(F, lower, upper):
    """The groups of the active classes of F that contain [lower, upper], and -1 if a passive class does."""
    return frozenset(c.group if c.kind == "active" else -1 for c in F.classes if c.z[0] <= lower and upper <= c.z[-1])


def assignable(options, n):
    """Can each number get one of its places so that n[c] of them are in the group c, for every c?"""
    if not options:
        return not any(n)
    return any(assignable(options[1:], n) if c < 0 else n[c] > 0 and assignable(options[1:], n[:c] + (n[c] - 1,) + n[c + 1:]) for c in options[0])


def intervals(families, *cuts):
    """[0, 1], cut at the ends of the classes, at the numbers b_0 and at the given points."""
    cuts = sorted({0, UNIT, *cuts} | {F.b0 for F in families} | {c.z[i] for F in families for c in F.classes for i in (0, -1)})
    return list(zip(cuts, cuts[1:]))


def cover(statement, families, first, others):
    """Any five of the intervals others, together with those of the list first, fit a family.  Intervals with the same places are treated once."""
    def options(interval):
        return tuple(places(F, *interval) for F in families)
    types = {options(x): x for x in others}
    for five in combinations_with_replacement(types, 5):
        numbers = [*map(options, first), *five]
        if not any(assignable([x[j] for x in numbers], n) for j, F in enumerate(families) for n in F.sets):
            where = ", ".join(f"[{x / UNIT}, {y / UNIT}]" for x, y in first + [types[t] for t in five])
            raise Rejected(f"{statement}: no family fits numbers in the intervals {where}")


def check_covering(families):
    """Parts (b) and (c), see Section 5 of the text above."""
    chosen = [F for F in families if F.singletons == 1 and F.b0 == 0] + [FAMILY_U]
    pieces = intervals(chosen)
    cover("(T1)", chosen, [], pieces)
    print(f"(T1) {len(pieces)} intervals: each of the {comb(len(pieces) + 4, 5)} sets of five fits one of {len(chosen) - 1} families or (U)", flush=True)
    chosen, total = [F for F in families if F.singletons == 0], 0
    pieces = intervals(chosen, Z0_MAX)
    for i, (x, y) in enumerate(pieces):
        if y <= Z0_MAX:
            cover("(T2)", [F for F in chosen if F.b0 <= x], [(x, y)], pieces[i:])
            total += comb(len(pieces) - i + 4, 5)
    print(f"(T2) {len(pieces)} intervals: each of the {total} sets of six with the lowest one below .518 fits one of {len(chosen)} families", flush=True)


# ------------------------------------------------------------------------------------ the whole
def verify(path, jobs):
    start = time.time()
    with open(path, "rb") as handle:
        raw = handle.read()
    print(f"file {path}\n{len(raw)} bytes, SHA-256 {hashlib.sha256(raw).hexdigest()}", flush=True)
    families = read_file(raw)
    print(f"{len(families)} families; bound {e - 1} = {float(e - 1)}", flush=True)
    check_covering(families)
    total = Counter()
    with Pool(jobs) as pool:
        for F, counts in zip(families, pool.imap(check_family, families), strict=True):
            print(f"(a) {F.name}: {counts['conditions']} conditions, {counts['boxes']} boxes", flush=True)
            total.update(counts)
    print(f"(a) in all {total['conditions']} conditions, {total['boxes']} boxes, {time.time() - start:.0f} s")


def main():
    parser = argparse.ArgumentParser(description="Second verifier for families.json: (T1) and (T2) with the bound 1/4 + 6.4e-5")
    parser.add_argument("certificate")
    parser.add_argument("--jobs", type=int, default=1, help="number of processes")
    options = parser.parse_args()
    try:
        verify(options.certificate, options.jobs)
    except Exception as error:                                # Rejected, or not foreseen: nothing is proved
        print("REJECTED:", error if isinstance(error, Rejected) else repr(error))
        return 1
    print("VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
