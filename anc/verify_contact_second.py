#!/usr/bin/env python3
r"""Second, independent verifier for contact_family.json: Lemmas 32 and 40 of the paper.
It treats the case that verify_families_second.py leaves out.

Usage:  python verify_contact_second.py FILE            the proof
        python verify_contact_second.py FILE --selftest  compare the polynomials with the definitions
        python verify_contact_second.py FILE --tamper    altered files must be rejected
Only the Python standard library is used, and only integers: no floating point number enters
a proof (the approximate inverse in step 1 is computed with floats, which is harmless).

WHAT IS PROVED.  Alice has five pairs, the smallest parameter in [.805,.857] (zone "end") and the
other four in [.8622,1) (zone "main"), and any singletons; Bob is arbitrary.  e = 1 + v belongs to
the exact zero of the equations of the chain near the numbers of the file.  The program proves all
the hypotheses under which K_b >= 0 for every b in [0,1), hence I <= v = e - 1 = beta_12, and it checks that v is
above 1/4 + 6.4e-5, the bound of verify_families_second.py for the other cases.  Lemmas and equations have the
numbers of the paper; N_i, N_B, X_M, u are its n_{2i+1}, n_0, X and the h of (87).  Notation:
  k = (1-b^2)/4, s_t = sqrt(1-t^2), D(x;alpha,v) = e - alpha - x v - (x-v)/2,
  kappa = r^2, tau = s_z/(2f), d = gamma + a - 1/f, Sigma = cap_end + 4 cap_main,
  x_z = a + o (Sigma - cap), chat = (1-o)(gamma(1+o)+x_z)/(gamma+x_z)^2,
  P = D(z;f,b), N = D(z;f,-b), q = D(-z;s_z^2/(4f),-b), m = D(-z;s_z^2/(4f),b) - tau^2/d,
  F1 = e - 1/2 - b/2.
Singletons: with the label 0 the elements of D(b), D(-b) are e-1/2+b/2, F1; with the label 1 they are
F1, e-1/2+b/2; with the label -1 they are e+1/2+3b/2, e+1/2-3b/2.  For 0 <= b <= 1 none is below F1.

LIST OF CONDITIONS (derived from Lemma 27 with delta = l = eta_z = 0, from Lemma 39 and from
Lemma 35(b)).
 z   f > 0, r > 0, d > 0, kappa <= o <= 1, 0 < a <= o cap, a <= X_M (1-kappa) (so kappa < 1);
     main: N_i >= a + kappa N_{i-1}, i = 1..4, N_0 = 0;
     end:  N_B >= kappa (2-kappa) N_4 + (1-kappa)^2 X_M + kappa a.
 b in [.7,1]:  p > 0, 0 < l <= 1, 0 <= h <= 1 (lambda = l^2, g = h^2, mu = h l sqrt(k)/p),
     eta_0 = (1-g)/(gamma(1-g)+Sigma), the largest value that is allowed,
     (1) P >= p   (2) (p+lambda eta_0)(N+chat) >= k and (p+lambda eta_0) F1 >= k
     (3) m >= p + lambda/gamma and F1 >= p + lambda/gamma
     (5) q - k/p >= 0, B := d - kappa g (gamma + lambda/p) >= 0, (q-k/p) B >= (mu r - tau)^2.
 b in [.46,.7]: r_0 = k/F1, 0 < rho < r_0;  A > rho for A = P, m - 1/gamma, F1 - 1/gamma;
     S(A,M) = 2t1 - t1^2/(A-rho) + 2t2 - t2^2 (gamma+M) - r_0 + rho >= 0 for (P, a+kappa N_4) on
     "end", (P, N_B) on "main", (m-1/gamma, N_B) on both and (F1-1/gamma, N_B);
     rho (N+chat) >= k, rho (q-tau^2/d) >= k, rho (e-1/2+b/2) >= k, rho (e+1/2-3b/2) >= k.
 b in [0,.46]: u > 0; P + chat >= u, m >= u, F1 >= u; u (N+chat) >= k, u (q-tau^2/d) >= k, u F1 >= k.
In the third criterion A > rho is needed, because the proof uses the inverse of the positive operator A - rho
(S >= 0 is trivial for A < rho).  With eta_0 = 0 condition (2) would be false at b = .7.  Everything is proved
strictly, except l <= 1 and h <= 1, which are equalities on whole cells, and the 15 contacts.

METHOD.
 1. The chain.  Krawczyk's operator for the 24 equations (70), (71) on the box of radius 1e-36 around
    the numbers of the file proves that there is exactly one zero in it, and encloses it.  The entries
    "null" of the tables are computed from the enclosure.  All numbers are balls: an integer and a
    radius in units of 1e-60.
 2. Polynomials.  On a cell (an interval between two nodes of z times one of b) every function is a
    cubic polynomial in x or y in [0,1].  Each condition is multiplied by its denominators, which are
    positive by other conditions of the list, and becomes P(x,y) >= 0 for a polynomial with known
    integer coefficients, up to an error whose l1 norm (sum of the absolute values of the errors of
    the coefficients) is bounded by an integer R.  This error changes no Bernstein coefficient by more
    than R.  The cell is halved until all the Bernstein coefficients exceed the error.
 3. Square roots.  Only the last inequality in (5) contains them.  Multiplied by 4 f^2 p^2 it is
    E + 2 (f r)(p h l) s_z s_b >= 0 with a polynomial E.  On a box s_z >= chord + (m/2)(z-z0)(z1-z)
    with m = min |s''| = s(z0)^-3, and the same for s_b: the left side is at least a polynomial.
 4. Contacts.  At 15 points a condition is an equality and its gradient is zero (proof below).  Such a
    point is a corner of its cells.  With the corner at x = y = 0 the coefficients c_00, c_10, c_01 of
    P are exactly 0 (the program checks that their enclosures contain 0) and are deleted.  On the
    triangle y <= x we put y = x t: then P = x^2 M(x,t) with a polynomial M, which is proved positive
    on the whole square as in 2; on the triangle x <= y we put x = y t.  So no small neighbourhood is
    treated apart.  For the square roots at a contact z_c we use s(z_c+X) = s_c - (z_c/s_c) X +
    sigma(X) X^2, sigma(X) = -(z_c(2z_c+X)/(s+s_c) + s_c)/(s_c(s+s_c)), which decreases with X
    because s''' < 0.  In one variable: c_0 = c_1 = 0, and P/x^2 is treated.

WHY VALUE AND GRADIENT VANISH AT THE CONTACTS (Lemma 38).  Put G_i = gamma + N_i, h_0 = y_1/gamma,
h_i = y_{2i+1}/G_i, and call (I_r) the equations (70) and (II_r) those of (71).
 * (1) at (z_i,b_i), i = 1..4: f + p = e - z_i b_i - (z_i-b_i)/2, the bracket of (70), by (I_{2i+1});
   f' = -(1/2+b_i), p' = -(z_i-1/2).
 * F1 >= p + lambda/gamma at b_0: (I_1); p' = -1/2 - lambda'/gamma.
 * N_i >= a + kappa N_{i-1} at z_i: a = N_i - kappa N_{i-1}, a' = -kappa' N_{i-1}.
 * (5) at (z_{i+1},b_i), i = 0..4.  p times the difference of the two sides is det M for the 3x3 matrix
   M = [[p, -sqrt k, l h r], [-sqrt k, q, -tau], [l h r, -tau, d - gamma g kappa]].  M n = 0 for
   n = (y_{2i+1}, y_{2i+2}, h_{i+1}): the first row gives kappa(z_{i+1}), the second one f(z_{i+1}) by
   (I_{2i+2}), the third one a(z_{i+1}).  M has rank 2, so the gradient of det M is a multiple of
   n^T (dM) n.  The derivative in b vanishes by (II_{2i+1}), the one in z by (II_{2i+2}) and the
   formula for f'(z_{i+1}).
 * S(P, a+kappa N_4) at (z_5,b_5): with t1 = P - rho and t2 = 1/G_5, S = P + 1/G_5 - r_0 = 0 by (I_11)
   and (I_12); dS = dP - G_5^-2 d(a+kappa N_4) - dr_0 is 0 by the formula for f'(z_5) and by (II_11).
"""
import hashlib
import json
import sys
import time
from fractions import Fraction
from math import comb, isqrt, lcm

DIG = 60
ONE = 10 ** DIG


class Reject(Exception):
    pass


# ------------------------------------------------------------------ balls
def cdiv(a, b):
    return -(-a // b)


class Ball:
    """All real numbers t with |t*ONE - m| <= r."""
    __slots__ = ("m", "r")

    def __init__(self, m, r=0):
        self.m, self.r = m, r

    def __add__(self, o):
        if isinstance(o, Poly):
            return NotImplemented
        o = ball(o)
        return Ball(self.m + o.m, self.r + o.r)

    __radd__ = __add__

    def __neg__(self):
        return Ball(-self.m, self.r)

    def __sub__(self, o):
        if isinstance(o, Poly):
            return NotImplemented
        o = ball(o)
        return Ball(self.m - o.m, self.r + o.r)

    def __rsub__(self, o):
        return ball(o) - self

    def __mul__(self, o):
        if isinstance(o, Poly):
            return NotImplemented
        if isinstance(o, int):
            return Ball(self.m * o, self.r * abs(o))
        t, q = divmod(self.m * o.m, ONE)
        err = abs(self.m) * o.r + abs(o.m) * self.r + self.r * o.r
        return Ball(t, cdiv(err, ONE) + (q != 0))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = ball(o)
        low = abs(o.m) - o.r
        if low <= 0:
            raise Reject("division by a number that may be 0")
        t, q = divmod(self.m * ONE, o.m)
        err = (self.r * abs(o.m) + abs(self.m) * o.r) * ONE
        return Ball(t, cdiv(err, low * abs(o.m)) + (q != 0))

    def __rtruediv__(self, o):
        return ball(o) / self

    def sqrt(self):
        if self.m - self.r <= 0:
            raise Reject("square root of a number that may be <= 0")
        t = isqrt(self.m * ONE)
        return Ball(t, cdiv(self.r * ONE, t) + 1)

    def lo(self):
        return self.m - self.r

    def hi(self):
        return self.m + self.r

    def __str__(self):
        return show(self.m)


def ball(o):
    return o if isinstance(o, Ball) else Ball(o * ONE)


HALF = Ball(ONE // 2)


def show(m, digits=25):
    """decimal form of m/ONE"""
    sg = "-" if m < 0 else ""
    m = abs(m)
    if m == 0:
        return "0"
    if m >= ONE // 1000:
        t = str(m % ONE).rjust(DIG, "0")
        return f"{sg}{m // ONE}.{t[:digits]}"
    t = str(m)
    return f"{sg}{t[0]}.{t[1:12]}e{len(t) - 1 - DIG}"


# ------------------------------------------------------------------ polynomials in one variable
class Poly:
    """sum c[i] x^i / ONE; the l1 distance of c from the true coefficients (times ONE) is <= r."""
    __slots__ = ("c", "r")

    def __init__(self, c, r=0):
        self.c, self.r = c, r

    def __add__(self, o):
        o = poly(o)
        a, b = self.c, o.c
        if len(a) < len(b):
            a, b = b, a
        return Poly([u + v for u, v in zip(a, b)] + a[len(b):], self.r + o.r)

    __radd__ = __add__

    def __neg__(self):
        return Poly([-u for u in self.c], self.r)

    def __sub__(self, o):
        return self + (-poly(o))

    def __rsub__(self, o):
        return poly(o) + (-self)

    def __mul__(self, o):
        if isinstance(o, int):
            return Poly([u * o for u in self.c], self.r * abs(o))
        o = poly(o)
        a, b = self.c, o.c
        t = [0] * (len(a) + len(b) - 1)
        for i, u in enumerate(a):
            if u:
                for j, v in enumerate(b):
                    t[i + j] += u * v
        n1, n2 = sum(map(abs, a)), sum(map(abs, b))
        err = cdiv(n1 * o.r + n2 * self.r + self.r * o.r, ONE)
        c = []
        for v in t:
            v, q = divmod(v, ONE)
            c.append(v)
            err += (q != 0)
        return Poly(c, err)

    __rmul__ = __mul__

    def over(self, n):
        c, err = [], cdiv(self.r, n)
        for v in self.c:
            v, q = divmod(v, n)
            c.append(v)
            err += (q != 0)
        return Poly(c, err)


def poly(o):
    if isinstance(o, Poly):
        return o
    o = ball(o)
    return Poly([o.m], o.r)


def from_balls(bs):
    return Poly([t.m for t in bs], sum(t.r for t in bs))


UNIT = Poly([ONE])


# ------------------------------------------------------------------ sums of products U(x) V(y)
def times(T1, T2):
    return [(a * c, b * d) for a, b in T1 for c, d in T2]


def expand(terms):
    """coefficients C[i][j] of sum U(x)V(y), and the l1 bound of their error"""
    m = max(len(u.c) for u, v in terms)
    n = max(len(v.c) for u, v in terms)
    C = [[0] * n for _ in range(m)]
    R = 0
    for u, v in terms:
        n1, n2 = sum(map(abs, u.c)), sum(map(abs, v.c))
        R += n1 * v.r + n2 * u.r + u.r * v.r
        for i, t in enumerate(u.c):
            if t:
                row = C[i]
                for j, w in enumerate(v.c):
                    row[j] += t * w
    R = cdiv(R, ONE)
    for i in range(m):
        row = C[i]
        for j in range(n):
            row[j], q = divmod(row[j], ONE)
            R += (q != 0)
    return C, R


_bm = {}


def bmat(m):
    if m not in _bm:
        L = 1
        for j in range(m + 1):
            L = lcm(L, comb(m, j))
        _bm[m] = (L, [[comb(i, j) * (L // comb(m, j)) for j in range(i + 1)] for i in range(m + 1)])
    return _bm[m]


def bernstein(C):
    """exact numerators of the Bernstein coefficients on [0,1]^2, and their common denominator"""
    m, n = len(C) - 1, len(C[0]) - 1
    Lm, Mx = bmat(m)
    Ln, My = bmat(n)
    out = []
    for i in range(m + 1):
        acc = [0] * (n + 1)
        for q, row in zip(Mx[i], C):
            acc = [a + q * c for a, c in zip(acc, row)]
        out.append([sum(q * c for q, c in zip(M, acc)) for M in My])
    return out, Lm * Ln


def split_list(r):
    """de Casteljau at 1/2, rounded down; each result is wrong by at most (degree)/2 units"""
    left, right = [r[0]], [r[-1]]
    while len(r) > 1:
        r = [(a + b) >> 1 for a, b in zip(r, r[1:])]
        left.append(r[0])
        right.append(r[-1])
    right.reverse()
    return left, right


def split_x(B):
    left, right = [B[0]], [B[-1]]
    r = B
    while len(r) > 1:
        r = [[(a + b) >> 1 for a, b in zip(u, v)] for u, v in zip(r, r[1:])]
        left.append(r[0])
        right.append(r[-1])
    right.reverse()
    return left, right


def split_y(B):
    t = [split_list(row) for row in B]
    return [u for u, v in t], [v for u, v in t]


def direction(B):
    """the variable in which the Bernstein coefficients are farther from an affine function"""
    m, n = len(B) - 1, len(B[0]) - 1
    gx = gy = 0
    if m > 1:
        for j in {0, n // 2, n}:
            col = [row[j] for row in B]
            gx = max(gx, max(abs(col[i - 1] - 2 * col[i] + col[i + 1]) for i in range(1, m)))
    if n > 1:
        for i in {0, m // 2, m}:
            row = B[i]
            gy = max(gy, max(abs(row[j - 1] - 2 * row[j] + row[j + 1]) for j in range(1, n)))
    gx *= m
    gy *= n
    if gx == gy == 0:
        gx = abs(B[m][0] - B[0][0]) + abs(B[m][n] - B[0][n])
        gy = abs(B[0][n] - B[0][0]) + abs(B[m][n] - B[m][0])
    return gx >= gy


MAXDEPTH = 44
NOT_STRICT = {"b: l<=1", "b: h<=1"}      # here equality holds on whole cells, with exact numbers of the file


class Counter:
    def __init__(self):
        self.d = {}

    def add(self, name, boxes):
        t = self.d.setdefault(name, [0, 0])
        t[0] += 1
        t[1] += boxes


def prove(name, C, R, where, count, direct, point):
    """P(x,y) > 0 on [0,1]^2 (>= 0 for the names in NOT_STRICT).
    point(x,y) gives the labels of a point, direct(...) the value of the condition there; both serve only
    to describe a failure."""
    num, L = bernstein(C)
    low = min(map(min, num))
    if low > R * L or (low == R * L and name in NOT_STRICT):
        count.add(name, 1)
        return
    B = [[v // L for v in row] for row in num]
    m, n = len(B) - 1, len(B[0]) - 1
    stack = [(B, R + 1, 0, 0, 0, 0)]
    boxes = 0
    while stack:
        B, err, ix, kx, iy, ky = stack.pop()
        boxes += 1
        if min(map(min, B)) > err:
            continue
        for cx, cy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            if B[m * cx][n * cy] < -err or kx + ky >= MAXDEPTH:
                fail(name, where, point, direct, Fraction(ix + cx, 1 << kx), Fraction(iy + cy, 1 << ky))
        if direction(B):
            u, v = split_x(B)
            stack.append((u, err + m, 2 * ix, kx + 1, iy, ky))
            stack.append((v, err + m, 2 * ix + 1, kx + 1, iy, ky))
        else:
            u, v = split_y(B)
            stack.append((u, err + n, ix, kx, 2 * iy, ky + 1))
            stack.append((v, err + n, ix, kx, 2 * iy + 1, ky + 1))
    count.add(name, boxes)


def fail(name, where, point, direct, x, y, cone=False):
    """The condition is not proved near the point with the coordinates x, y.  Look for a point of the cell
    where the condition itself, evaluated from its definition, is negative, and report the worst one.
    cone: the corner x = y = 0 is a contact, so look also on many rays that end there."""
    tries = [(x, y)] + [(x / 2 ** k if x else Fraction(1, 2 ** k), y) for k in range(1, 24)]
    tries += [(Fraction(i, 24), Fraction(j, 24)) for i in range(25) for j in range(25)]
    if cone:
        rays = [Fraction(i, 200) for i in range(201)] + [Fraction(100, i) for i in range(101, 1000, 5)]
        for k in range(0, 14, 2):
            tries += [(Fraction(1, 2 ** k) * u, Fraction(1, 2 ** k) * v) for t in rays for u, v in ((1, t), (t, 1))]
    best = None
    for u, v in tries:
        lab = point(u, v)
        try:
            val = direct(*[t for _, t in lab])
        except Reject:
            continue
        if val.hi() < 0 and (best is None or val.m < best[0].m):
            best = (val, lab)
    if best is None:
        raise Reject(f"condition {name} is not proved, cell {where}; no point with a negative value was found")
    raise Reject(f"condition {name} fails, cell {where}: at ("
                 + ", ".join(f"{k} = {show(t.m)}" for k, t in best[1]) + f") the value is {show(best[0].m)}")


def blowup(C, first):
    """P = sum C[j][k] x^j y^k without the terms 1, x, y.  first: y = x t, P = x^2 M(x,t);
    otherwise x = y t, P = y^2 M(y,t).  Returns the coefficients of M."""
    m, n = len(C) - 1, len(C[0]) - 1
    M = [[0] * ((n if first else m) + 1) for _ in range(m + n - 1)]
    for j in range(m + 1):
        for k in range(n + 1):
            if j + k >= 2:
                M[j + k - 2][k if first else j] = C[j][k]
    return M


def clean_contact(name, C, R, where, point):
    """value and gradient at the corner are 0 by the identities; check the enclosures"""
    for j, k in ((0, 0), (1, 0), (0, 1)):
        if j < len(C) and k < len(C[0]):
            if abs(C[j][k]) > R or R > 10 ** (DIG - 25):
                lab = ", ".join(f"{q} = {show(t.m)}" for q, t in point(Fraction(0), Fraction(0)))
                raise Reject(f"condition {name}, cell {where}: value or gradient at the contact ({lab}) is not 0: "
                             f"the coefficient of x^{j} y^{k} is {show(C[j][k])}, error {show(R)}")
            C[j][k] = 0


# ------------------------------------------------------------------ the chain
def chain_functions(X, need_jac):
    """the 24 equations (70), (71) at the balls X = (c_1..c_11, y_1..y_12, e), and their derivatives"""
    c = [ball(1)] + X[:11] + [ball(0)]
    y = [ball(0)] + X[11:23] + [ball(0)]
    e = X[23]
    s = [ball(0)] + [(1 - c[r] * c[r]).sqrt() for r in range(1, 12)] + [ball(0)]
    ci = lambda r: r - 1
    yi = lambda r: 10 + r
    F, J = [], []
    for r in range(1, 13):
        D = e - c[r - 1] * c[r] - (c[r - 1] - c[r]) * HALF - (HALF if r == 12 else 0)
        F.append(D * y[r] - (s[r - 1] * y[r - 1] + s[r] * y[r + 1]) * HALF)
        if need_jac:
            row = [ball(0)] * 24
            row[23] = y[r]
            row[yi(r)] = D
            if r > 1:
                row[yi(r - 1)] = -(s[r - 1] * HALF)
                row[ci(r - 1)] = (c[r] + HALF) * y[r] * (-1) + c[r - 1] / s[r - 1] * y[r - 1] * HALF
            if r < 12:
                row[yi(r + 1)] = -(s[r] * HALF)
                row[ci(r)] = (HALF - c[r - 1]) * y[r] + c[r] / s[r] * y[r + 1] * HALF
            J.append(row)
    for r in range(1, 12):
        t = c[r] / s[r]
        F.append(y[r] * y[r] * (c[r - 1] - HALF) + y[r + 1] * y[r + 1] * (c[r + 1] + HALF) - y[r] * y[r + 1] * t)
        if need_jac:
            row = [ball(0)] * 24
            if r > 1:
                row[ci(r - 1)] = y[r] * y[r]
            if r < 11:
                row[ci(r + 1)] = y[r + 1] * y[r + 1]
            row[ci(r)] = -(y[r] * y[r + 1] / (s[r] * s[r] * s[r]))
            row[yi(r)] = y[r] * (c[r - 1] - HALF) * 2 - y[r + 1] * t
            row[yi(r + 1)] = y[r + 1] * (c[r + 1] + HALF) * 2 - y[r] * t
            J.append(row)
    F.append(sum((t * t for t in y[1:13]), ball(0)) - 1)
    if need_jac:
        J.append([ball(0)] * 11 + [t * 2 for t in y[1:13]] + [ball(0)])
    return F, J


def approx_inverse(A):
    n = len(A)
    A = [list(map(float, row)) + [float(i == j) for j in range(n)] for i, row in enumerate(A)]
    for i in range(n):
        k = max(range(i, n), key=lambda t: abs(A[t][i]))
        A[i], A[k] = A[k], A[i]
        piv = A[i][i]
        if piv == 0:
            raise Reject("the Jacobian of the chain is singular")
        A[i] = [t / piv for t in A[i]]
        for k in range(n):
            if k != i and A[k][i] != 0.0:
                q = A[k][i]
                A[k] = [u - q * v for u, v in zip(A[k], A[i])]
    return [row[n:] for row in A]


def enclose_chain(ch, log):
    if len(ch["c"]) != 11 or len(ch["y"]) != 12:
        raise Reject("chain: wrong number of entries")
    X0 = [Ball(int(t) * 10 ** (DIG - 40)) for t in ch["c"] + ch["y"] + [ch["e"]]]
    rad = 10 ** (DIG - 36)
    F, _ = chain_functions(X0, False)
    XX = [Ball(t.m, rad) for t in X0]
    _, J = chain_functions(XX, True)
    Y = approx_inverse([[t.m / ONE for t in row] for row in J])
    Y = [[Ball(int(Fraction(t) * ONE)) for t in row] for row in Y]
    enc = []
    for i in range(24):
        shift = sum((Y[i][j] * F[j] for j in range(24)), ball(0))
        spread = 0
        for j in range(24):
            t = (1 if i == j else 0) - sum((Y[i][k] * J[k][j] for k in range(24)), ball(0))
            spread += cdiv((abs(t.m) + t.r) * rad, ONE)
        size = abs(shift.m) + shift.r + spread
        if size >= rad:
            raise Reject("no zero of the equations of the chain within 1e-36 of the numbers of the file: "
                         f"component {i} of Krawczyk's operator moves by {show(size)}")
        enc.append(Ball(X0[i].m - shift.m, shift.r + spread))
    log(f"chain: one zero within 1e-36 of the file; radius of its enclosure {show(max(t.r for t in enc))}")
    return enc


# ------------------------------------------------------------------ the data
class Data:
    """numbers and tables; the entries null are filled in from the chain"""

    def __init__(self, F, log, trust_chain=False):
        U = 10 ** (DIG - 10)

        def num(t):
            if type(t) is not int:
                raise Reject(f"not an integer: {t!r}")
            return Ball(t * U)

        if trust_chain:      # only for the test with a lowered e: the numbers of the file are taken as they are
            X = [Ball(int(t) * 10 ** (DIG - 40)) for t in F["chain"]["c"] + F["chain"]["y"] + [F["chain"]["e"]]]
        else:
            X = enclose_chain(F["chain"], log)
        c = [ball(1)] + X[:11] + [ball(0)]
        y = [None] + X[11:23]
        self.e = e = X[23]
        s = [None] + [(1 - c[r] * c[r]).sqrt() for r in range(1, 12)]
        if e.lo() <= 5 * ONE // 4 + 64 * ONE // 10 ** 6:  # this also gives F1 >= e - 1 > 0
            raise Reject("v is not above 1/4 + 6.4e-5, the bound of verify_families_second.py")
        for t in y[1:]:
            if t.lo() <= 0:
                raise Reject("chain: an amplitude is not positive")
        self.ga = ga = num(F["gamma"])
        self.cap = {q: num(F["cap"][q]) for q in ("end", "main")}
        self.Sig = self.cap["end"] + self.cap["main"] * 4
        self.N = N = [ball(0)] + [num(t) for t in F["N"]]
        self.NB, self.XM = num(F["NB"]), num(F["XM"])
        if len(N) != 6 or min(t.m for t in N[1:]) <= 0 or min(ga.m, self.NB.m, self.XM.m) <= 0:
            raise Reject("gamma, N_i, N_B, X_M must be positive")
        if min(self.cap[q].m for q in self.cap) <= 0:
            raise Reject("the caps must be positive")
        # Theta = min x_z/omega_z >= Sigma - max cap > 0 holds, because Sigma is the sum of five positive caps
        zz = {f"z{i}": c[2 * i] for i in range(1, 6)}
        bb = {f"b{i}": c[2 * i + 1] for i in range(6)}
        self.named = dict(zz, **bb)
        keys = {"end": "frao", "main": "frao", "plain": "plh", "third": ("rho", "t1", "t2"), "low": "u"}
        ends = {"end": ("0.805", "0.857"), "main": ("0.8622", "1"), "plain": ("0.7", "1"),
                "third": ("0.46", "0.7"), "low": ("0", "0.46")}
        T = {}
        for name, qs in keys.items():
            src = F[name]
            if set(src) != {"nodes"} | set(qs) | {q + "'" for q in qs}:
                raise Reject(f"table {name}: wrong entries")
            t = {"names": src["nodes"], "nodes": [self.named[n] if isinstance(n, str) else num(n) for n in src["nodes"]]}
            for q in src:
                if q != "nodes":
                    if len(src[q]) != len(src["nodes"]):
                        raise Reject(f"table {name}: wrong length of {q}")
                    t[q] = [None if v is None else num(v) for v in src[q]]
            for u, v in zip(t["nodes"], t["nodes"][1:]):
                if (v - u).lo() <= 0:
                    raise Reject(f"table {name}: the nodes do not increase")
            lo, hi = (int(Fraction(v) * ONE) for v in ends[name])
            if (t["nodes"][0].m, t["nodes"][0].r, t["nodes"][-1].m, t["nodes"][-1].r) != (lo, 0, hi, 0):
                raise Reject(f"table {name}: wrong ends")
            T[name] = t
        want = {"end": ["z5"], "main": ["z4", "z3", "z2", "z1"], "plain": ["b4", "b3", "b2", "b1", "b0"], "third": ["b5"], "low": []}
        for name in T:
            if [n for n in T[name]["names"] if isinstance(n, str)] != want[name]:
                raise Reject(f"table {name}: wrong named nodes")
        self.T = T
        # ---- the entries that Lemma 38 determines
        G = [ga + N[i] for i in range(6)]
        hh = [y[2 * i + 1] / G[i] for i in range(6)]

        def put(name, q, j, val):
            if T[name][q][j] is not None:
                raise Reject(f"table {name}: {q} at {T[name]['names'][j]} must be null")
            T[name][q][j] = val

        pl = T["plain"]
        j0 = pl["names"].index("b0")
        l0, h0 = pl["l"][j0], pl["h"][j0]
        for i in range(1, 6):
            name = "end" if i == 5 else "main"
            t = T[name]
            j = t["names"].index(f"z{i}")
            r = hh[i - 1] / hh[i]
            if i == 1:
                r = r * l0 / h0
            kap, dkap = r * r, r * t["r'"][j] * 2
            put(name, "r", j, r)
            put(name, "f", j, s[2 * i] * y[2 * i] / (y[2 * i + 1] * 2) + 1 / G[i])
            put(name, "a", j, N[i] - kap * N[i - 1])
            if i < 5:
                put(name, "a'", j, -(dkap * N[i - 1]))
                put(name, "f'", j, -(HALF + c[2 * i + 1]))
            else:
                put(name, "f'", j, -(HALF + c[11]) - (t["a'"][j] + dkap * N[4]) / (G[5] * G[5]))
        put("plain", "p", j0, s[1] * y[2] / (y[1] * 2) - l0 * l0 / ga)
        put("plain", "p'", j0, -HALF - l0 * pl["l'"][j0] * 2 / ga)
        for i in range(1, 5):
            j = pl["names"].index(f"b{i}")
            put("plain", "p", j, s[2 * i + 1] * y[2 * i + 2] / (y[2 * i + 1] * 2) - 1 / G[i])
            put("plain", "p'", j, HALF - c[2 * i])
        th = T["third"]
        j = th["names"].index("b5")
        z5, b5 = c[10], c[11]
        f5 = T["end"]["f"][T["end"]["names"].index("z5")]
        put("third", "t1", j, e - f5 - z5 * HALF - b5 * (z5 - HALF) - th["rho"][j])
        put("third", "t2", j, 1 / G[5])
        for name in T:
            for q in T[name]:
                if None in T[name][q]:
                    raise Reject(f"table {name}: {q} has an entry null that is not determined")


# ------------------------------------------------------------------ cells
class Cell:
    """An interval between neighbouring nodes with the coordinate t = start + w x, x in [0,1], and all
    functions as polynomials in x.  A named node, if there is one, is the start; then w may be < 0."""

    def __init__(self, D, table, i):
        T = D.T[table]
        n0, n1 = T["names"][i], T["names"][i + 1]
        if isinstance(n0, str) and isinstance(n1, str):
            raise Reject(f"table {table}: two neighbouring named nodes")
        i0, i1 = (i + 1, i) if isinstance(n1, str) else (i, i + 1)
        self.table, self.name = table, T["names"][i0] if isinstance(T["names"][i0], str) else None
        self.t0, self.w = T["nodes"][i0], T["nodes"][i1] - T["nodes"][i0]
        self.where = f"{table}[{n0}..{n1}]"
        self.t = from_balls([self.t0, self.w])
        for q in T:
            if q in ("names", "nodes") or q.endswith("'"):
                continue
            v0, v1 = T[q][i0], T[q][i1]
            d0, d1 = T[q + "'"][i0] * self.w, T[q + "'"][i1] * self.w
            setattr(self, q, from_balls([v0, d0, (v1 - v0) * 3 - d0 * 2 - d1, (v0 - v1) * 2 + d0 + d1]))

    def at(self, x):
        """the label that belongs to the rational number x"""
        return self.t0 + self.w * x.numerator / x.denominator


def zcell(D, table, i):
    c = Cell(D, table, i)
    e, ga, Z = D.e, D.ga, c.t
    c.K = c.r * c.r
    c.u1 = 1 - Z * Z
    c.G = c.a + ga
    c.phi = c.f * c.G - 1                                # f d
    c.X = c.G + c.o * (D.Sig - D.cap[table])             # gamma + x_z
    c.X2 = c.X * c.X
    c.C1 = (1 - c.o) * (c.o * ga + c.X)                  # chat X^2
    c.Pz = e - c.f - Z * HALF                            # P = Pz - b Zm,  N = Pz + b Zm
    c.Zm, c.Zp, c.ez = Z - HALF, Z + HALF, Z * HALF + e
    c.NX = c.Pz * c.X2 + c.C1
    c.ZX = c.Zm * c.X2
    c.phi4 = c.phi * 4
    c.M0 = c.phi4 * c.ez - c.u1 * c.G                    # 4 phi m = M0 + 4 phi Zp b
    c.MZ = c.phi4 * c.Zp
    return c


def bcell(D, table, i):
    c = Cell(D, table, i)
    b = c.t
    c.b = b
    c.k4 = 1 - b * b                                     # 4k
    c.F1 = D.e - HALF - b * HALF
    if table == "plain":
        ga = D.ga
        c.lam, c.g = c.l * c.l, c.h * c.h
        c.H = (1 - c.g) * ga + D.Sig                     # denominator of eta_0
        c.R = c.p * c.H + c.lam * (1 - c.g)              # (p + lambda eta_0) H
        c.pl = c.p + c.lam * (1 / ga)                    # p + lambda/gamma
    return c


# ------------------------------------------------------------------ the conditions from the definitions (balls)
def hermite(D, table, q, t):
    """value of a function of the file at the ball t, from the definition"""
    T = D.T[table]
    nd = T["nodes"]
    for i in range(len(nd) - 1):
        if i == len(nd) - 2 or (nd[i + 1] - t).m >= 0:
            break
    w = nd[i + 1] - nd[i]
    x = (t - nd[i]) / w
    v0, v1, d0, d1 = T[q][i], T[q][i + 1], T[q + "'"][i], T[q + "'"][i + 1]
    x1 = 1 - x
    return (v0 * (1 + x * 2) + d0 * w * x) * x1 * x1 + (v1 * (1 + x1 * 2) - d1 * w * x1) * x * x


def Dd(D, x, alpha, v):
    return D.e - alpha - x * v - (x - v) * HALF


def label(D, table, z):
    f, r, a, o = (hermite(D, table, q, z) for q in "frao")
    ga = D.ga
    q = {"z": z, "f": f, "r": r, "a": a, "o": o, "kap": r * r, "alm": (1 - z * z) / (f * 4)}
    u = 1 - z * z
    q["s"] = u.sqrt() if u.lo() > 0 else ball(0)
    q["tau"] = q["s"] / (f * 2)
    q["d"] = ga + a - 1 / f
    x = a + o * (D.Sig - D.cap[table])
    q["chat"] = (1 - o) * (ga * (1 + o) + x) / ((ga + x) * (ga + x))
    return q


def direct_value(D, name, ztab, btab, z, b):
    """the condition `name` as it stands in the list of the docstring: left side minus right side"""
    e, ga, N, NB, XM = D.e, D.ga, D.N, D.NB, D.XM
    if b is not None:
        k = (1 - b * b) / 4
        F1 = Dd(D, ball(0), HALF, -b)
    if z is not None:
        q = label(D, ztab, z)
        f, r, a, o, kap, d, tau = (q[t] for t in ("f", "r", "a", "o", "kap", "d", "tau"))
        if b is not None:
            P, Nz = Dd(D, z, f, b), Dd(D, z, f, -b)
            qz, m = Dd(D, -z, q["alm"], -b), Dd(D, -z, q["alm"], b) - tau * tau / d
            NC, qd = Nz + q["chat"], qz - tau * tau / d
    if btab == "plain" and b is not None:
        p, l, h = (hermite(D, btab, t, b) for t in "plh")
        lam, g = l * l, h * h
        eta0 = (1 - g) / (ga * (1 - g) + D.Sig)
        r2 = p + lam * eta0
        sk = k.sqrt() if k.lo() > 0 else ball(0)
        mu = h * l * sk / p
    elif btab == "third" and b is not None:
        rho, t1, t2 = (hermite(D, btab, t, b) for t in ("rho", "t1", "t2"))
        S = lambda A, M: t1 * 2 - t1 * t1 / (A - rho) + t2 * 2 - t2 * t2 * (ga + M) - k / F1 + rho
    elif btab == "low" and b is not None:
        u = hermite(D, btab, "u", b)
    V = {
        "z: f>0": lambda: f, "z: r>0": lambda: r, "z: d>0": lambda: d, "z: o<=1": lambda: 1 - o,
        "z: kappa<=o": lambda: o - kap, "z: a>0": lambda: a, "z: a<=o cap": lambda: o * D.cap[ztab] - a,
        "z: a<=X_M(1-kappa)": lambda: XM * (1 - kap) - a,
        "z: N_B": lambda: NB - kap * (2 - kap) * N[4] - (1 - kap) * (1 - kap) * XM - kap * a,
        "z: N_1": lambda: N[1] - a, "z: N_2": lambda: N[2] - a - kap * N[1],
        "z: N_3": lambda: N[3] - a - kap * N[2], "z: N_4": lambda: N[4] - a - kap * N[3],
        "b: p>0": lambda: p, "b: l>0": lambda: l, "b: l<=1": lambda: 1 - l, "b: h>=0": lambda: h,
        "b: h<=1": lambda: 1 - h, "(2) singletons": lambda: r2 * F1 - k,
        "(3) singletons": lambda: F1 - p - lam / ga,
        "(1)": lambda: P - p, "(2)": lambda: r2 * NC - k, "(3)": lambda: m - p - lam / ga,
        "(5) q-k/p>=0": lambda: qz - k / p, "(5) B>=0": lambda: d - kap * g * (ga + lam / p),
        "(5)": lambda: (qz - k / p) * (d - kap * g * (ga + lam / p)) - (mu * r - tau) * (mu * r - tau),
        "third: rho>0": lambda: rho, "third: rho<r_0": lambda: k / F1 - rho,
        "third: F1-1/gamma>rho": lambda: F1 - 1 / ga - rho, "third: S(F1-1/gamma,N_B)": lambda: S(F1 - 1 / ga, NB),
        "third: rho D(-b)>=k at 1": lambda: rho * Dd(D, ball(1), ball(0), -b) - k,
        "third: rho D(-b)>=k at -1": lambda: rho * Dd(D, ball(-1), ball(0), -b) - k,
        "third: P>rho": lambda: P - rho, "third: m-1/gamma>rho": lambda: m - 1 / ga - rho,
        "third: S(P,.)": lambda: S(P, a + kap * N[4] if ztab == "end" else NB),
        "third: S(m-1/gamma,N_B)": lambda: S(m - 1 / ga, NB),
        "third: rho(N+chat)>=k": lambda: rho * NC - k, "third: rho(q-tau^2/d)>=k": lambda: rho * qd - k,
        "low: u>0": lambda: u, "low: F1>=u": lambda: F1 - u, "low: u F1>=k": lambda: u * F1 - k,
        "low: P+chat>=u": lambda: P + q["chat"] - u, "low: m>=u": lambda: m - u,
        "low: u(N+chat)>=k": lambda: u * NC - k, "low: u(q-tau^2/d)>=k": lambda: u * qd - k,
    }
    # the positive factor by which the condition is multiplied in the program
    one = ball(1)
    if z is not None:
        phi4 = (f * (ga + a) - 1) * 4
        X = ga + a + o * (D.Sig - D.cap[ztab])
    M = {
        "z: d>0": lambda: f, "(2) singletons": lambda: ga * (1 - g) + D.Sig, "(2)": lambda: (ga * (1 - g) + D.Sig) * X * X,
        "(3)": lambda: phi4, "(5) q-k/p>=0": lambda: f * p * 4, "(5) B>=0": lambda: f * p, "(5)": lambda: f * f * p * p * 4,
        "third: rho<r_0": lambda: F1, "third: S(F1-1/gamma,N_B)": lambda: (F1 - 1 / ga - rho) * F1,
        "third: m-1/gamma>rho": lambda: phi4, "third: S(P,.)": lambda: (P - rho) * F1,
        "third: S(m-1/gamma,N_B)": lambda: (m - 1 / ga - rho) * phi4 * F1,
        "third: rho(N+chat)>=k": lambda: X * X, "third: rho(q-tau^2/d)>=k": lambda: phi4,
        "low: P+chat>=u": lambda: X * X, "low: m>=u": lambda: phi4, "low: u(N+chat)>=k": lambda: X * X,
        "low: u(q-tau^2/d)>=k": lambda: phi4,
    }
    return V[name](), M.get(name, lambda: one)()


# ------------------------------------------------------------------ the conditions as polynomials
def z_conditions(D, c):
    """name -> (polynomial, contact) for the functions of the label"""
    N = D.N
    K1 = 1 - c.K
    out = {"z: f>0": c.f, "z: r>0": c.r, "z: d>0": c.phi, "z: o<=1": 1 - c.o, "z: kappa<=o": c.o - c.K, "z: a>0": c.a,
           "z: a<=o cap": c.o * D.cap[c.table] - c.a, "z: a<=X_M(1-kappa)": K1 * D.XM - c.a}
    if c.table == "end":
        out["z: N_B"] = D.NB - c.K * (2 - c.K) * N[4] - K1 * K1 * D.XM - c.K * c.a
    else:
        for i in range(1, 5):
            out[f"z: N_{i}"] = N[i] - c.a - c.K * N[i - 1] if i > 1 else N[1] - c.a
    return {q: (v, c.name is not None and q == "z: N_" + c.name[1]) for q, v in out.items()}


def b_conditions(D, c):
    ga = D.ga
    if c.table == "plain":
        out = {"b: p>0": c.p, "b: l>0": c.l, "b: l<=1": 1 - c.l, "b: h>=0": c.h, "b: h<=1": 1 - c.h,
               "(2) singletons": c.R * c.F1 - (c.k4 * c.H).over(4), "(3) singletons": c.F1 - c.pl}
        return {q: (v, c.name == "b0" and q == "(3) singletons") for q, v in out.items()}
    if c.table == "third":
        k = c.k4.over(4)
        c.J = (c.t1 * 2 + c.t2 * 2 + c.rho) * c.F1 - k   # S (A-rho) F1 = (A-rho)(J - (gamma+M) L2) - t1^2 F1
        c.L2 = c.t2 * c.t2 * c.F1
        c.J0 = c.J - c.L2 * (ga + D.NB)
        c.tF = c.t1 * c.t1 * c.F1
        A = c.F1 - 1 / ga - c.rho
        out = {"third: rho>0": c.rho, "third: rho<r_0": k - c.rho * c.F1, "third: F1-1/gamma>rho": A,
               "third: S(F1-1/gamma,N_B)": A * c.J0 - c.tF,
               "third: rho D(-b)>=k at 1": c.rho * (c.b * HALF + D.e - HALF) - k,
               "third: rho D(-b)>=k at -1": c.rho * (D.e + HALF - c.b * HALF * 3) - k}
    else:
        out = {"low: u>0": c.u, "low: F1>=u": c.F1 - c.u, "low: u F1>=k": c.u * c.F1 - c.k4.over(4)}
    return {q: (v, False) for q, v in out.items()}


def pair_conditions(D, z, c):
    """name -> list of products U(x) V(y); (5) is treated apart"""
    ga, b = D.ga, c.b
    if c.table == "plain":
        k = c.k4.over(4)
        Q = [(z.f * z.ez * 4 - z.u1, c.p), (z.f * z.Zp * (-4), b * c.p), (-z.f, c.k4)]
        BB = [(z.phi, c.p), (-(z.f * z.K), c.g * (c.p * ga + c.lam))]
        fr, phl = z.f * z.r, c.p * c.h * c.l
        E = times(Q, BB) + [(-(fr * fr), c.g * c.lam * c.k4), (-z.u1, c.p * c.p)]
        return {"(1)": [(z.Pz, UNIT), (-z.Zm, b), (-UNIT, c.p)],
                "(2)": [(z.NX, c.R), (z.ZX, b * c.R), (-z.X2, k * c.H)],
                "(3)": [(z.M0, UNIT), (z.MZ, b), (-z.phi4, c.pl)],
                "(5) q-k/p>=0": Q, "(5) B>=0": BB}, (E, fr, phl)
    if c.table == "third":
        k = c.k4.over(4)
        n = z.a + z.K * D.N[4] + ga if z.table == "end" else poly(ga + D.NB)
        PR = [(z.Pz, UNIT), (-z.Zm, b), (-UNIT, c.rho)]
        MR = [(z.M0, UNIT), (z.MZ, b), (-z.phi4, c.rho + 1 / ga)]
        return {"third: P>rho": PR, "third: m-1/gamma>rho": MR,
                "third: S(P,.)": times(PR, [(UNIT, c.J), (-n, c.L2)]) + [(-UNIT, c.tF)],
                "third: S(m-1/gamma,N_B)": times(MR, [(UNIT, c.J0)]) + [(-z.phi4, c.tF)],
                "third: rho(N+chat)>=k": [(z.NX, c.rho), (z.ZX, b * c.rho), (-z.X2, k)],
                "third: rho(q-tau^2/d)>=k": [(z.M0, c.rho), (-z.MZ, b * c.rho), (-z.phi, c.k4)]}, None
    k = c.k4.over(4)
    return {"low: P+chat>=u": [(z.NX, UNIT), (-z.ZX, b), (-z.X2, c.u)],
            "low: m>=u": [(z.M0, UNIT), (z.MZ, b), (-z.phi4, c.u)],
            "low: u(N+chat)>=k": [(z.NX, c.u), (z.ZX, b * c.u), (-z.X2, k)],
            "low: u(q-tau^2/d)>=k": [(z.M0, c.u), (-z.MZ, b * c.u), (-z.phi, c.k4)]}, None


# ------------------------------------------------------------------ condition (5): square roots
def root_lo(t):
    """lower bound of sqrt(1-t^2)"""
    v = (1 - t * t).lo()
    return isqrt(v * ONE) if v > 0 else 0


def root_hi(t):
    v = (1 - t * t).hi()
    return isqrt(max(v, 0) * ONE) + 1


class RootFactor:
    """For a cell and a polynomial A(x) >= 0: Bernstein coefficients, of a given degree, of the lower
    bound A(x) (chord + (m/2)(z-z0)(z1-z)) of A(x) sqrt(1-z^2) on the dyadic parts of the cell."""

    def __init__(self, cell, A, degree):
        num, L = bernstein([[t] for t in A.c])
        self.cell, self.deg, self.m = cell, degree, len(A.c) - 1
        self.A = {(0, 0): ([v[0] // L for v in num], A.r + 1)}
        self.S = {}
        up = degree - self.m - 2
        self.up = [comb(up, i) for i in range(up + 1)]

    def coeffs(self, i, k):
        if (i, k) not in self.A:
            c, err = self.coeffs(i >> 1, k - 1)
            u, v = split_list(c)
            j = i & ~1
            self.A[(j, k)] = (u, err + self.m)
            self.A[(j + 1, k)] = (v, err + self.m)
        return self.A[(i, k)]

    def get(self, i, k):
        """(coefficients rounded down, bound of their error in the sense of a lower bound)"""
        if (i, k) in self.S:
            return self.S[(i, k)]
        t0, t1 = self.cell.at(Fraction(i, 1 << k)), self.cell.at(Fraction(i + 1, 1 << k))
        s0, s2 = root_lo(t0), root_lo(t1)
        smax = max(root_hi(t0), root_hi(t1))
        w = abs((t1 - t0).m) - (t1 - t0).r
        bump = (w * w * ONE // smax * ONE // smax) // (4 * smax)       # rounded down: m w^2/4
        S = [s0, s0 + s2 + 2 * bump, s2]                               # times binomials: S1 = (s0+s2)/2 + bump
        a, err = self.coeffs(i, k)
        m = self.m
        t = [0] * (m + 3)
        for p, u in enumerate(a):
            u *= comb(m, p)
            for q in range(3):
                t[p + q] += u * S[q]
        v = [0] * (self.deg + 1)
        for p, u in enumerate(t):
            for q, w2 in enumerate(self.up):
                v[p + q] += u * w2
        v = [u // (ONE * comb(self.deg, p)) for p, u in enumerate(v)]
        # |sum| of the weights of one coefficient is 1 and 0 <= S <= about 1.01, so the error of A counts once
        res = (v, 2 * err + 2)
        self.S[(i, k)] = res
        return res


def prove5(name, E, fr, phl, zc, bc, count, direct, point):
    """E(x,y) + 2 fr(x) phl(y) s_z s_b > 0 on a cell without contact"""
    C, R = expand(E)
    num, L = bernstein(C)
    m, n = len(C) - 1, len(C[0]) - 1
    B = [[v // L for v in row] for row in num]
    fx, fy = RootFactor(zc, fr, m), RootFactor(bc, phl, n)
    stack = [(B, R + 1, 0, 0, 0, 0)]
    boxes = 0
    while stack:
        B, err, ix, kx, iy, ky = stack.pop()
        boxes += 1
        if min(map(min, B)) > err:
            continue
        u, eu = fx.get(ix, kx)
        v, ev = fy.get(iy, ky)
        mu, mv = max(map(abs, u)), max(map(abs, v))
        err2 = err + cdiv(2 * (mu * ev + mv * eu + eu * ev), ONE) + 2
        T = []
        for row, t in zip(B, u):
            t *= 2
            T.append([a + t * w // ONE for a, w in zip(row, v)])
        if min(map(min, T)) > err2:
            continue
        for cx, cy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            if T[m * cx][n * cy] < -err2 or kx + ky >= MAXDEPTH:
                fail(name, zc.where + " x " + bc.where, point, direct, Fraction(ix + cx, 1 << kx), Fraction(iy + cy, 1 << ky))
        if direction(T):
            p, q = split_x(B)
            stack.append((p, err + m, 2 * ix, kx + 1, iy, ky))
            stack.append((q, err + m, 2 * ix + 1, kx + 1, iy, ky))
        else:
            p, q = split_y(B)
            stack.append((p, err + n, ix, kx, 2 * iy, ky + 1))
            stack.append((q, err + n, ix, kx, 2 * iy + 1, ky + 1))
    count.add(name, boxes)


class RootTaylor:
    """sqrt(1-t^2) at t = t0 + w x:  s0 + s1 x + sigma(x) x^2"""

    def __init__(self, cell):
        self.t0, self.w = cell.t0, cell.w
        self.s0 = (1 - self.t0 * self.t0).sqrt()
        self.s1 = -(self.t0 * self.w / self.s0)
        self.memo = {}

    def lower(self, xa, xb):
        """a number that is <= sigma(x) for xa <= x <= xb (sigma decreases with the label t)"""
        x = xb if self.w.m > 0 else xa
        if x not in self.memo:
            X = self.w * x.numerator / x.denominator
            t = self.t0 + X
            s = (1 - t * t).sqrt()
            q = s + self.s0
            sig = -((self.t0 * (self.t0 * 2 + X) / q + self.s0) / (self.s0 * q)) * self.w * self.w
            self.memo[x] = sig.lo()
        return self.memo[x]

    def positive(self, sig, xb):
        """s0 + s1 x + sig x^2 >= 0 for 0 <= x <= xb (sig <= 0: a concave function)"""
        end = self.s0 + self.s1 * xb.numerator / xb.denominator + Ball(sig) * (xb * xb).numerator / (xb * xb).denominator
        return sig <= 0 and self.s0.lo() > 0 and end.lo() > 0


def prove5contact(name, E, fr, phl, zc, bc, count, direct, point):
    """the same on a cell with a contact at x = y = 0"""
    where = zc.where + " x " + bc.where
    rz, rb = RootTaylor(zc), RootTaylor(bc)
    lin = lambda s: from_balls([s.s0, s.s1])
    sq = Poly([0, 0, ONE])
    fr2 = fr * 2
    base = expand(E + [(fr2 * lin(rz), phl * lin(rb))])
    clean_contact(name, *base, where, point)
    parts = [base, expand([(fr2 * sq, phl * lin(rb))]), expand([(fr2 * lin(rz), phl * sq)]), expand([(fr2 * sq, phl * sq)])]
    m, n = len(base[0]) - 1, len(base[0][0]) - 1
    for t in parts[1:]:                     # pad with zeros to the same degrees
        for row in t[0]:
            row.extend([0] * (n + 1 - len(row)))
        t[0].extend([[0] * (n + 1) for _ in range(m + 1 - len(t[0]))])
    boxes = 0
    for first in (True, False):
        arrs, errs = [], []
        for C, R in parts:
            num, L = bernstein(blowup(C, first))
            arrs.append([[v // L for v in row] for row in num])
            errs.append(R + 1)
        mm, nn = len(arrs[0]) - 1, len(arrs[0][0]) - 1
        stack = [(arrs, errs, 0, 0, 0, 0)]
        while stack:
            A, er, ix, kx, iy, ky = stack.pop()
            boxes += 1
            xa, xb = Fraction(ix, 1 << kx), Fraction(ix + 1, 1 << kx)
            ta, tb = Fraction(iy, 1 << ky), Fraction(iy + 1, 1 << ky)
            if first:
                rx, ry = (xa, xb), (xa * ta, xb * tb)
            else:
                rx, ry = (xa * ta, xb * tb), (xa, xb)
            sg, ta2 = rz.lower(*rx), rb.lower(*ry)
            good = rz.positive(sg, rx[1]) and rb.positive(ta2, ry[1])
            st = sg * ta2 // ONE            # rounded down: again a smaller coefficient of a term >= 0
            T = [[p + (sg * q + ta2 * r + st * s) // ONE for p, q, r, s in zip(*rows)] for rows in zip(*A)]
            err = er[0] + cdiv(abs(sg) * er[1] + abs(ta2) * er[2] + abs(st) * er[3], ONE) + 2
            if good and min(map(min, T)) > err:
                continue
            for u, t in ((xb, ta), (xb, tb), (xa, ta), (xa, tb)):
                if u and T[mm if u is xb else 0][nn if t is tb else 0] < -err or kx + ky >= MAXDEPTH:
                    X, Y = (u, u * t) if first else (u * t, u)
                    if kx + ky >= MAXDEPTH or direct(*[v for _, v in point(X, Y)]).hi() < 0:
                        fail(name, where, point, direct, X, Y, True)
            if direction(T):
                pq = [split_x(t) for t in A]
                er = [t + mm for t in er]
                stack.append(([t[0] for t in pq], er, 2 * ix, kx + 1, iy, ky))
                stack.append(([t[1] for t in pq], er, 2 * ix + 1, kx + 1, iy, ky))
            else:
                pq = [split_y(t) for t in A]
                er = [t + nn for t in er]
                stack.append(([t[0] for t in pq], er, ix, kx, 2 * iy, ky + 1))
                stack.append(([t[1] for t in pq], er, ix, kx, 2 * iy + 1, ky + 1))
    count.add(name, boxes)


# ------------------------------------------------------------------ the proof
def prove_one(D, name, P, contact, cell, count, isz):
    """a condition in one variable"""
    tab = (cell.table, None) if isz else (None, cell.table)
    point = lambda x, y: [("z" if isz else "b", cell.at(x))]
    direct = lambda t: direct_value(D, name, *tab, t if isz else None, None if isz else t)[0]
    C = [[t] for t in P.c]
    if contact:
        clean_contact(name, C, P.r, cell.where, point)
        C = C[2:]
    prove(name, C, P.r, cell.where, count, direct, point)


CONTACT = {("(1)", f"z{i}", f"b{i}") for i in range(1, 5)} | {("(5)", f"z{i + 1}", f"b{i}") for i in range(5)} \
    | {("third: S(P,.)", "z5", "b5")}


def verify(F, log=print, trust_chain=False):
    """raises Reject if a condition is not proved; returns the counters"""
    D = Data(F, log, trust_chain)
    count = Counter()
    touched = set()
    zcells = [zcell(D, t, i) for t in ("end", "main") for i in range(len(D.T[t]["nodes"]) - 1)]
    bcells = [bcell(D, t, i) for t in ("plain", "third", "low") for i in range(len(D.T[t]["nodes"]) - 1)]
    for c in zcells:
        for q, (P, con) in z_conditions(D, c).items():
            prove_one(D, q, P, con, c, count, True)
            if con:
                touched.add((q, c.name))
    for c in bcells:
        for q, (P, con) in b_conditions(D, c).items():
            prove_one(D, q, P, con, c, count, False)
            if con:
                touched.add((q, c.name))
    log(f"functions of one label: {sum(t[0] for t in count.d.values())} polynomials, "
        f"{sum(t[1] for t in count.d.values())} intervals")
    cells = [(z, b) for z in zcells for b in bcells]
    cells.sort(key=lambda t: not (t[0].name and t[1].name))          # the cells at the contacts first
    for z, b in cells:
        conds, five = pair_conditions(D, z, b)
        where = z.where + " x " + b.where
        point = lambda x, y: [("z", z.at(x)), ("b", b.at(y))]
        for q, terms in conds.items():
            direct = lambda s, t, q=q: direct_value(D, q, z.table, b.table, s, t)[0]
            C, R = expand(terms)
            if (q, z.name, b.name) in CONTACT:
                touched.add((q, z.name, b.name))
                clean_contact(q, C, R, where, point)
                for first in (True, False):
                    pt = (lambda x, t: point(x, x * t)) if first else (lambda y, t: point(y * t, y))
                    prove(q, blowup(C, first), R, where, count, direct, pt)
            else:
                prove(q, C, R, where, count, direct, point)
        if five:
            q = "(5)"
            direct = lambda s, t: direct_value(D, "(5)", z.table, b.table, s, t)[0]
            if (q, z.name, b.name) in CONTACT:
                touched.add((q, z.name, b.name))
                prove5contact(q, *five, z, b, count, direct, point)
            else:
                prove5(q, *five, z, b, count, direct, point)
    if len(touched) != 15:
        raise Reject(f"{len(touched)} contacts instead of 15")
    return D, count


def selftest(F, log=print, points=6):
    """polynomials against definitions at random points"""
    import random
    rnd = random.Random(1)
    D = Data(F, log)
    zcells = [zcell(D, t, i) for t in ("end", "main") for i in range(len(D.T[t]["nodes"]) - 1)]
    bcells = [bcell(D, t, i) for t in ("plain", "third", "low") for i in range(len(D.T[t]["nodes"]) - 1)]
    worst, number = 0, 0
    # the Jacobian of step 1 against symmetric differences with the step 1e-20
    X = [Ball(int(t) * 10 ** (DIG - 40)) for t in F["chain"]["c"] + F["chain"]["y"] + [F["chain"]["e"]]]
    J, step, off = chain_functions(X, True)[1], 10 ** (DIG - 20), 0
    for j in range(24):
        up, dn = list(X), list(X)
        up[j], dn[j] = Ball(X[j].m + step), Ball(X[j].m - step)
        for i, (u, v) in enumerate(zip(chain_functions(up, False)[0], chain_functions(dn, False)[0])):
            off = max(off, abs(((u - v) / Ball(2 * step) - J[i][j]).m))
    if off > 10 ** (DIG - 30):
        raise Reject("selftest: wrong Jacobian")
    log(f"selftest: the Jacobian of the chain agrees with difference quotients, largest difference {show(off)}")

    def ev(P, x):
        v = Ball(0)
        for t in reversed(P.c):
            v = v * x + Ball(t)
        return Ball(v.m, v.r + P.r)

    def compare(q, val, ztab, btab, z, b):
        nonlocal worst, number
        V, M = direct_value(D, q, ztab, btab, z, b)
        t = val - V * M
        if abs(t.m) > t.r:
            raise Reject(f"selftest: {q} differs from its definition by {show(t.m)}")
        worst = max(worst, abs(t.m) + t.r)
        number += 1

    rat = lambda: Fraction(rnd.randrange(1, 10 ** 6), 10 ** 6)
    fr = lambda x: Ball(x.numerator * ONE // x.denominator)
    for c in zcells:
        for q, (P, _) in z_conditions(D, c).items():
            x = rat()
            compare(q, ev(P, fr(x)), c.table, None, c.at(x), None)
    for c in bcells:
        for q, (P, _) in b_conditions(D, c).items():
            x = rat()
            compare(q, ev(P, fr(x)), None, c.table, None, c.at(x))
    for z in zcells:
        for b in bcells:
            conds, five = pair_conditions(D, z, b)
            for _ in range(points if five else 2):
                x, y = rat(), rat()
                zz, bb = z.at(x), b.at(y)
                for q, terms in conds.items():
                    val = sum((ev(U, fr(x)) * ev(V, fr(y)) for U, V in terms), ball(0))
                    compare(q, val, z.table, b.table, zz, bb)
                if five:
                    E, A, B = five
                    val = sum((ev(U, fr(x)) * ev(V, fr(y)) for U, V in E), ball(0))
                    val = val + ev(A, fr(x)) * ev(B, fr(y)) * (1 - zz * zz).sqrt() * (1 - bb * bb).sqrt() * 2
                    compare("(5)", val, z.table, b.table, zz, bb)
    log(f"selftest: {number} values of the polynomials agree with the definitions; largest difference with its error bound {show(worst)}")


def tampered(F):
    """altered copies of the file: (description, copy, trust_chain)"""
    def make(text, change, trust=False):
        G = json.loads(json.dumps(F))
        change(G)
        return text, G, trust

    def add(table, q, j, delta):
        def g(G):
            G[table][q][j] += delta
        return g

    def low_e(G):
        G["chain"]["e"] = str(int(G["chain"]["e"]) - 10 ** 33)

    def top(*key):
        def g(G):
            for q in key[:-2]:
                G = G[q]
            G[key[-2]] += key[-1]
        return g

    nm = {t: F[t]["nodes"] for t in ("end", "main", "plain", "third", "low")}
    yield make("e lowered by 1e-7", low_e)
    yield make("e lowered by 1e-7, step 1 left out", low_e, True)
    yield make("c_1 changed by 1e-20", lambda G: G["chain"]["c"].__setitem__(0, str(int(G["chain"]["c"][0]) + 10 ** 20)))
    yield make("gamma lowered by 1e-4", top("gamma", -10 ** 6))
    yield make("gamma raised by 5e-3", top("gamma", 5 * 10 ** 7))
    yield make("cap of main lowered by 0.5", top("cap", "main", -5 * 10 ** 9))
    yield make("cap of end lowered by 0.06", top("cap", "end", -6 * 10 ** 8))
    yield make("N_1 raised by 2e-3", top("N", 0, 2 * 10 ** 7))
    yield make("N_4 raised by 1e-6", top("N", 3, 10 ** 4))
    yield make("N_B lowered by 1e-5", top("NB", -10 ** 5))
    yield make("N_B raised by 0.14", top("NB", 14 * 10 ** 8))
    yield make("X_M lowered by 3e-3", top("XM", -3 * 10 ** 7))
    yield make("f at .823 raised by 1e-4", add("end", "f", nm["end"].index(8230000000), 10 ** 6))
    yield make("f at .823 lowered by 2e-5", add("end", "f", nm["end"].index(8230000000), -2 * 10 ** 5))
    yield make("r at .883381 lowered by 2e-3", add("main", "r", nm["main"].index(8833810000), -2 * 10 ** 7))
    yield make("r' at z_3 raised by 0.3", add("main", "r'", nm["main"].index("z3"), 3 * 10 ** 9))
    yield make("a at .8655 raised by 0.2", add("main", "a", nm["main"].index(8655000000), 2 * 10 ** 9))
    yield make("o at 1 raised by 0.1", add("main", "o", len(nm["main"]) - 1, 10 ** 9))
    yield make("p at .8781 raised by 1e-4", add("plain", "p", nm["plain"].index(8781000000), 10 ** 6))
    yield make("p' at .8863 raised by 0.05", add("plain", "p'", nm["plain"].index(8863000000), 5 * 10 ** 8))
    yield make("l at .97 raised by 5e-3", add("plain", "l", nm["plain"].index(9700000000), 5 * 10 ** 7))
    yield make("h at .94 raised by 0.06", add("plain", "h", nm["plain"].index(9400000000), 6 * 10 ** 8))
    yield make("rho at b_5 lowered by 6e-5", add("third", "rho", nm["third"].index("b5"), -6 * 10 ** 5))
    yield make("t_1 at .58 raised by 5e-3", add("third", "t1", nm["third"].index(5800000000), 5 * 10 ** 7))
    yield make("t_2 at .61 lowered by 1e-3", add("third", "t2", nm["third"].index(6100000000), -10 ** 7))
    yield make("t_2' at b_5 raised by 0.05", add("third", "t2'", nm["third"].index("b5"), 5 * 10 ** 8))
    yield make("u at .46 lowered by 1e-3", add("low", "u", nm["low"].index(4600000000), -10 ** 7))
    yield make("the entry null of p at b_2 replaced by its value", lambda G: G["plain"]["p"].__setitem__(nm["plain"].index("b2"), 2396793495))


def main():
    args = [t for t in sys.argv[1:] if not t.startswith("--")]
    raw = open(args[0], "rb").read()
    print("file", args[0])
    print("SHA-256", hashlib.sha256(raw).hexdigest(), f"({len(raw)} bytes)")
    F = json.loads(raw)
    if "--selftest" in sys.argv:
        selftest(F)
        return
    if "--tamper" in sys.argv:
        bad = 0
        for text, G, trust in tampered(F):
            t0 = time.time()
            try:
                verify(G, log=lambda *_: None, trust_chain=trust)
                res = "ACCEPTED"
                bad += 1
            except Reject as exc:
                res = f"rejected: {exc}"
            print(f"[{time.time() - t0:6.1f} s] {text}: {res}", flush=True)
        print("altered files that were accepted:", bad)
        sys.exit(1 if bad else 0)
    t0 = time.time()
    try:
        D, count = verify(F)
    except Reject as exc:
        print("REJECTED:", exc)
        sys.exit(1)
    print(f"e = {show(D.e.m, 45)} with an error of at most {show(D.e.r)}; v - 1/4 = {show(D.e.m - 5 * ONE // 4)}")
    for q, (a, b) in count.d.items():
        print(f"  {q:32s} {a:5d} polynomials {b:8d} boxes")
    print(f"total: {sum(t[0] for t in count.d.values())} polynomials, {sum(t[1] for t in count.d.values())} boxes, 15 contacts, "
          f"{time.time() - t0:.1f} s")
    print("VERIFIED")


if __name__ == "__main__":
    main()
