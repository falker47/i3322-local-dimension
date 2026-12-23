"""VERIFIER of the algebra in the proof of Theorem 13 (strategies with a spectral gap).

Standard library only, exact arithmetic; shares no code with any other program.

Theorem 13 is proved by hand in the paper.  Its proof uses polynomial identities with
coefficients in Q(sqrt 3) and in Q(sqrt 3, nu), nu = kappa0 = sqrt(sqrt(3)/2 - 1/4), and the
signs of a few numbers of these fields.  This program recomputes all of them.
Names: kappa0 is cos(theta_0) of the paper (written nu in the proof of part (c)), and
kappa = 3^(1/4)/2 is cos(theta_1).

  H(u) = 5/8 - u^2/2 - u/2 + sgn(u) sqrt(3)/4,      w(u, v) = uv + (u - v)/2,

  (I1)  w(u, v) + H(u) + H(-v) = 5/4 - (u - v)^2/2 + (sqrt(3)/4)(sgn u - sgn v),
  (I2)  H(a) H(-a) - (1 - a^2)/4 = (a - sqrt(3)/2)^2 ((a + sqrt(3)/2)^2 - 1)/4,
  the cells with a label 0 (part (b)), the weights alpha* of part (c) and the two products
  that part (c) needs, the sign of the discriminant of the quadratic q, the positivity of
  all weights, and the decimal values printed in the paper.

What the program does NOT do: it does not read the proof.  That the listed facts imply the
theorem is the hand argument of Section 8.

With a strategy file as argument (lower_bound_strategy_d12.json) it also computes, exactly,
the spectra of Z_A = A1 + A2 - 1 and Z_B = B1 + B2 - 1 of that strategy, for the remark on
how far the constants of Theorem 13 can be improved.  With a second file
(lower_bound_strategy_d30.json) it does the same for the chain with 30 vertices.  That the
two strategies have value above 1/4 is checked by verify_strategy.py, not here.

Usage:  python verify_gap_theorem.py [lower_bound_strategy_d12.json [lower_bound_strategy_d30.json]]
        python verify_gap_theorem.py --selftest      (the checks must fail for wrong constants)
"""
import json
import sys
from fractions import Fraction as Fr


class Q3:
    """p + q*sqrt(3), p and q rational."""
    __slots__ = ('p', 'q')

    def __init__(self, p=0, q=0):
        self.p, self.q = Fr(p), Fr(q)

    def __add__(self, o): return Q3(self.p + o.p, self.q + o.q)
    def __sub__(self, o): return Q3(self.p - o.p, self.q - o.q)
    def __mul__(self, o): return Q3(self.p * o.p + 3 * self.q * o.q, self.p * o.q + self.q * o.p)
    def __eq__(self, o): return self.p == o.p and self.q == o.q
    def __repr__(self): return f"({self.p} + {self.q}*sqrt(3))"

    def sign(self):
        p, q = self.p, self.q
        sp, sq = (p > 0) - (p < 0), (q > 0) - (q < 0)
        if sp == sq or sq == 0:
            return sp
        if sp == 0:
            return sq
        d = p * p - 3 * q * q                      # signs differ: compare p^2 with 3 q^2
        return sp * ((d > 0) - (d < 0))


class K:
    """x + y*nu with x, y in Q(sqrt 3) and nu = +sqrt(NU2), NU2 a positive element of Q(sqrt 3)."""
    NU2 = None
    __slots__ = ('x', 'y')

    def __init__(self, x=None, y=None):
        self.x = x if x is not None else Q3()
        self.y = y if y is not None else Q3()

    def __add__(self, o): return K(self.x + o.x, self.y + o.y)
    def __sub__(self, o): return K(self.x - o.x, self.y - o.y)
    def __mul__(self, o): return K(self.x * o.x + self.y * o.y * K.NU2, self.x * o.y + self.y * o.x)
    def __eq__(self, o): return self.x == o.x and self.y == o.y
    def __repr__(self): return f"[{self.x} + {self.y}*nu]"

    def sign(self):
        sx, sy = self.x.sign(), self.y.sign()
        if sx == sy or sy == 0:
            return sx
        if sx == 0:
            return sy
        return sx * (self.x * self.x - self.y * self.y * K.NU2).sign()     # compare x^2 with y^2 nu^2


def num(p=0, q=0):
    """The number p + q*sqrt(3) as an element of K."""
    return K(Q3(p, q), Q3())


class Poly:
    """Polynomial in two variables with coefficients in K: {(i, j): coefficient of x^i y^j}."""

    def __init__(self, terms=None):
        self.t = {e: c for e, c in (terms or {}).items() if not c == K()}

    def __add__(self, o):
        t = dict(self.t)
        for e, c in o.t.items():
            t[e] = t[e] + c if e in t else c
        return Poly(t)

    def __sub__(self, o): return self + o.times(num(-1))

    def __mul__(self, o):
        t = {}
        for (i, j), c in self.t.items():
            for (k, l), d in o.t.items():
                e = (i + k, j + l)
                t[e] = t[e] + c * d if e in t else c * d
        return Poly(t)

    def times(self, c): return Poly({e: d * c for e, d in self.t.items()})
    def is_zero(self): return not self.t

    def at(self, value):
        """Value at x = value of a polynomial in x alone."""
        out, power = K(), num(1)
        deg = max((i for i, _ in self.t), default=0)
        for i in range(deg + 1):
            if (i, 0) in self.t:
                out = out + self.t[(i, 0)] * power
            power = power * value
        assert all(j == 0 for _, j in self.t)
        return out

    def coeff(self, i): return self.t.get((i, 0), K())


def const(c): return Poly({(0, 0): c})


X = Poly({(1, 0): num(1)})         # the first variable: u, or the pair parameter a
Y = Poly({(0, 1): num(1)})         # the second variable: v
HALF, QUARTER = num(Fr(1, 2)), num(Fr(1, 4))


def checks(S, NU2):
    """All facts used by the proof, for the constants S (= sqrt(3)/4) and NU2 (= kappa0^2).

    Returns a list of (description, True/False)."""
    K.NU2 = NU2
    out = []

    def fact(text, ok):
        out.append((text, bool(ok)))

    s, nu = K(S, Q3()), K(Q3(), Q3(1))
    r3 = num(0, 1)
    astar = num(0, Fr(1, 2))                                   # sqrt(3)/2
    c = const
    u, v, a = X, Y, X
    w = u * v + (u - v).times(HALF)

    def H(z, sg):                                              # H(z) where sgn(z) = sg
        return c(num(Fr(5, 8))) - (z * z).times(HALF) - z.times(HALF) + c(s.__mul__(num(sg)))

    def Hneg(z, sg):                                           # H(-z) where sgn(z) = sg
        return c(num(Fr(5, 8))) - (z * z).times(HALF) + z.times(HALF) - c(s * num(sg))

    # --- the constants ---------------------------------------------------------------------
    fact("kappa0^2 = sqrt(3)/2 - 1/4 lies in (1/4, 1), so 1/2 < kappa0 < 1",
         (K(NU2) - QUARTER).sign() > 0 and (num(1) - K(NU2)).sign() > 0)
    fact("kappa0^2 > sqrt(3)/4 = kappa^2, so kappa0 > kappa and (2 kappa0)^2 > sqrt(3)",
         (K(NU2) - num(0, Fr(1, 4))).sign() > 0)
    fact("3^(1/4) - 1 > 1 - sqrt(3)/2, i.e. sqrt(3) > (2 - sqrt(3)/2)^2   [part (a): (I2) applies to every pair]",
         (r3 - (num(2) - astar) * (num(2) - astar)).sign() > 0 and (num(2) - astar).sign() > 0)

    # --- the function H --------------------------------------------------------------------
    Hp, Hm = H(a, 1), Hneg(a, 1)                               # H(a) and H(-a) for a > 0
    fact("H(a) - H(1) = (1 - a)(a + 2)/2 and H(1) = sqrt(3)/4 - 3/8 > 0   [H > 0 on [0, 1]]",
         (Hp - c(Hp.at(num(1))) - ((c(num(1)) - a) * (a + c(num(2)))).times(HALF)).is_zero()
         and Hp.at(num(1)) == s - num(Fr(3, 8)) and Hp.at(num(1)).sign() > 0)
    fact("H(-a) = (5/8 - sqrt(3)/4) + a(1 - a)/2 and 5/8 - sqrt(3)/4 > 0   [H(-a) > 0 on [0, 1]]",
         (Hm - c(num(Fr(5, 8)) - s) - (a * (c(num(1)) - a)).times(HALF)).is_zero()
         and (num(Fr(5, 8)) - s).sign() > 0)
    for su in (1, -1):
        for sv in (1, -1):
            lhs = w + H(u, su) + Hneg(v, sv)
            rhs = c(num(Fr(5, 4))) - ((u - v) * (u - v)).times(HALF) + c(s * num(su - sv))
            fact(f"(I1) for sgn u = {su:+d}, sgn v = {sv:+d}", (lhs - rhs).is_zero())
    one_minus_a2 = c(num(1)) - a * a
    lhs = Hp * Hm - one_minus_a2.times(QUARTER)
    am, ap = a - c(astar), a + c(astar)
    fact("(I2): H(a) H(-a) - (1 - a^2)/4 = (a - sqrt(3)/2)^2 ((a + sqrt(3)/2)^2 - 1)/4",
         (lhs - (am * am * (ap * ap - c(num(1)))).times(QUARTER)).is_zero())
    fact("(a + sqrt(3)/2)^2 - 1 = (a - (1 - sqrt(3)/2)) (a + 1 + sqrt(3)/2)   [>= 0 for a >= 1 - sqrt(3)/2]",
         (ap * ap - c(num(1)) - (a - c(num(1) - astar)) * (a + c(num(1) + astar))).is_zero())

    # --- part (b): cells with a label 0 ----------------------------------------------------
    for sg in (1, -1):
        cell = (c(K()) - v).times(HALF) + c(HALF) + Hneg(v, sg)            # w(0, v) + 1/2 + H(-v)
        fact(f"w(0, v) + 1/2 + H(-v) = 9/8 - v^2/2 - sgn(v) sqrt(3)/4 for sgn v = {sg:+d}",
             (cell - (c(num(Fr(9, 8)) - s * num(sg)) - (v * v).times(HALF))).is_zero())
        cell = u.times(HALF) + H(u, sg) + c(HALF)                          # w(u, 0) + H(u) + 1/2
        fact(f"w(u, 0) + H(u) + 1/2 = 9/8 - u^2/2 + sgn(u) sqrt(3)/4 for sgn u = {sg:+d}",
             (cell - (c(num(Fr(9, 8)) + s * num(sg)) - (u * u).times(HALF))).is_zero())
    fact("9/8 - kappa0^2/2 + sqrt(3)/4 <= 5/4   [the two cells are <= 5/4 when the label has modulus >= kappa0]",
         (num(Fr(5, 4)) - (num(Fr(9, 8)) - K(NU2) * HALF + s)).sign() >= 0)

    # --- part (c): the weights alpha* ------------------------------------------------------
    for sg in (1, -1):
        lhs = c(num(Fr(5, 4))) - w - Hneg(v, sg)
        rhs = c(num(Fr(5, 8))) - u.times(HALF) - (u * u).times(HALF) + ((v - u) * (v - u)).times(HALF) + c(s * num(sg))
        fact(f"5/4 - w(u, v) - H(-v) = 5/8 - u/2 - u^2/2 + (v - u)^2/2 + sgn(v) sqrt(3)/4 for sgn v = {sg:+d}",
             (lhs - rhs).is_zero())
    base_minus = c(num(Fr(5, 8))) + a.times(HALF) - (a * a).times(HALF)          # 5/8 - u/2 - u^2/2 at u = -a
    base_plus = c(num(Fr(5, 8))) - a.times(HALF) - (a * a).times(HALF)           # the same at u = +a
    nu_minus_a, a_plus_nu = c(nu) - a, a + c(nu)
    m = base_minus + (nu_minus_a * nu_minus_a).times(HALF) - c(s)                # alpha*(-a): nearest label -nu
    p1 = base_plus + (a_plus_nu * a_plus_nu).times(HALF) - c(s)                  # candidate for alpha*(a): label -nu
    p2 = base_plus + (nu_minus_a * nu_minus_a).times(HALF) + c(s)                # candidate for alpha*(a): label +nu
    delta = nu - HALF
    fact("for 0 <= a < kappa0:  alpha*(-a) = 1/2 - a (kappa0 - 1/2)",
         (m - (c(HALF) - a.times(delta))).is_zero())
    fact("for 0 <= a < kappa0:  the candidate with the label -kappa0 is 1/2 + a (kappa0 - 1/2)",
         (p1 - (c(HALF) + a.times(delta))).is_zero())
    fact("for 0 <= a < kappa0:  the candidate with the label +kappa0 is 1/2 + sqrt(3)/2 - a (kappa0 + 1/2)",
         (p2 - (c(HALF + astar) - a.times(nu + HALF))).is_zero())
    fact("alpha*(0) = 1/2: both candidates at a = 0 are >= 1/2 and the first equals 1/2",
         p1.at(K()) == HALF and (p2.at(K()) - HALF).sign() >= 0 and m.at(K()) == HALF)
    fact("first product:  (1/2 + a delta)(1/2 - a delta) - (1 - a^2)/4 = a^2 (1/4 - delta^2), delta = kappa0 - 1/2",
         (p1 * m - one_minus_a2.times(QUARTER) - (a * a).times(QUARTER - delta * delta)).is_zero())
    fact("1/4 - (kappa0 - 1/2)^2 > 0", (QUARTER - delta * delta).sign() > 0)
    q = p2 * m - one_minus_a2.times(QUARTER)
    B = nu * (num(1) + astar) - s
    fact("second product is q(a) = kappa0^2 a^2 - [kappa0 (1 + sqrt(3)/2) - sqrt(3)/4] a + sqrt(3)/4",
         (q - ((a * a).times(K(NU2)) - a.times(B) + c(s))).is_zero())
    disc = q.coeff(1) * q.coeff(1) - num(4) * q.coeff(2) * q.coeff(0)
    fact("q has a positive leading coefficient and a negative discriminant, so q > 0 on the real line",
         q.coeff(2).sign() > 0 and disc.sign() < 0)
    fact("the discriminant equals 7 sqrt(3)/8 - 1/4 - (sqrt(3)/2 + 3/4) kappa0",
         disc == num(Fr(-1, 4), Fr(7, 8)) - (astar + num(Fr(3, 4))) * nu)
    lead, rest, closed = astar + num(Fr(3, 4)), num(Fr(-1, 4), Fr(7, 8)), num(Fr(-50, 32), Fr(29, 32))
    fact("(sqrt(3)/2 + 3/4)^2 kappa0^2 - (7 sqrt(3)/8 - 1/4)^2 = (29 sqrt(3) - 50)/32 > 0 and 7 sqrt(3)/8 - 1/4 > 0"
         "   [the sign of the discriminant, as written in the paper]",
         lead * lead * K(NU2) - rest * rest == closed and closed.sign() > 0 and rest.sign() > 0)
    other = base_minus + (a_plus_nu * a_plus_nu).times(HALF) + c(s)             # u = -a with the label +nu
    fact("for u = -a the label +kappa0 gives more than the label -kappa0, by sqrt(3)/2 + 2 a kappa0",
         (other - m - (c(s + s) + a.times(nu + nu))).is_zero() and (s + s) == astar)
    fact("positivity on [0, kappa0]:  1/2 - kappa0 (kappa0 - 1/2) > 0  and  1/2 + sqrt(3)/2 - kappa0 (kappa0 + 1/2) > 0",
         m.at(nu).sign() > 0 and p2.at(nu).sign() > 0)
    fact("continuity at a = kappa0:  the formulas give H(kappa0) and H(-kappa0)",
         p2.at(nu) == Hp.at(nu) and m.at(nu) == Hm.at(nu))
    return out


def decimals(NU2):
    """The decimal values printed in the paper, as exact enclosures."""
    K.NU2 = NU2
    out = []

    def between(text, value, lo, hi):
        """lo < sqrt(value) < hi for rational lo, hi >= 0 and value in Q(sqrt 3)."""
        ok = (value - Q3(Fr(lo) ** 2)).sign() > 0 and (Q3(Fr(hi) ** 2) - value).sign() > 0
        out.append((f"{lo} < {text} < {hi}", ok))

    between("kappa0 = sqrt(sqrt(3)/2 - 1/4)", NU2, '0.78487', '0.78488')
    between("kappa = 3^(1/4)/2 = sqrt(sqrt(3)/4)", Q3(0, Fr(1, 4)), '0.65803', '0.65804')
    between("sqrt(1 - kappa0^2) = sqrt(5/4 - sqrt(3)/2)", Q3(1) - NU2, '0.61965', '0.61966')
    between("sqrt(1 - kappa^2) = sqrt(1 - sqrt(3)/4)", Q3(1, Fr(-1, 4)), '0.75298', '0.75299')
    between("3^(1/4) = sqrt(sqrt(3))", Q3(0, 1), '1.3160', '1.3161')
    small = Q3(1, Fr(-1, 2))                                                    # 1 - sqrt(3)/2
    out.append(("0.1339 < 1 - sqrt(3)/2 < 0.134",
                (small - Q3(Fr('0.1339'))).sign() > 0 and (Q3(Fr('0.134')) - small).sign() > 0))

    # The angles, in degrees.  cos is decreasing on [0, pi/2]; for 0 < x < 1 the partial sums of
    # its series with an odd number of terms after the 1 are lower bounds, the next ones upper bounds.
    PI_LO, PI_HI = Fr('3.14159265'), Fr('3.14159266')

    def cos_bounds(x):
        term, total, sums = Fr(1), Fr(1), []
        for k in range(1, 10):
            term = -term * x * x / ((2 * k - 1) * (2 * k))
            total += term
            sums.append(total)
        return sums[6], sums[7]                                                 # lower (k = 7), upper (k = 8)

    def angle(text, value, lo_deg, hi_deg):
        """lo_deg < arccos(sqrt(value)) < hi_deg, given PI_LO < pi < PI_HI."""
        upper_of_cos_hi = cos_bounds(Fr(hi_deg) * PI_LO / 180)[1]               # >= cos(hi_deg degrees)
        lower_of_cos_lo = cos_bounds(Fr(lo_deg) * PI_HI / 180)[0]               # <= cos(lo_deg degrees)
        ok = ((value - Q3(upper_of_cos_hi ** 2)).sign() > 0 and upper_of_cos_hi > 0
              and (Q3(lower_of_cos_lo ** 2) - value).sign() > 0 and Fr(hi_deg) * PI_HI / 180 < 1)
        out.append((f"{lo_deg} < {text} in degrees < {hi_deg}   (uses 3.14159265 < pi < 3.14159266)", ok))

    angle("theta_0 = arccos(kappa0)", NU2, '38.285', '38.295')
    angle("theta_1 = arccos(kappa)", Q3(0, Fr(1, 4)), '48.845', '48.855')
    return out


def spectra(path):
    """Exact spectra of Z_A and Z_B for a strategy file whose Z operators are diagonal."""
    with open(path) as f:
        doc = json.load(f)
    d = doc['local_dimension']
    out, info = [], {}
    for name in ('A', 'B'):
        P = [[[Q3(*e) for e in row] for row in mat] for mat in doc[name][:2]]
        Z = [[P[0][i][j] + P[1][i][j] - (Q3(1) if i == j else Q3()) for j in range(d)] for i in range(d)]
        diagonal = all(Z[i][j] == Q3() for i in range(d) for j in range(d) if i != j)
        rational = all(Z[i][i].q == 0 for i in range(d))
        out.append((f"Z_{name} of the strategy is diagonal with rational entries", diagonal and rational))
        info[name] = sorted(Z[i][i].p for i in range(d))
    return out, info


def report(results):
    for text, ok in results:
        print(("ok    " if ok else "FAIL  ") + text)
    return all(ok for _, ok in results)


def main():
    S, NU2 = Q3(0, Fr(1, 4)), Q3(Fr(-1, 4), Fr(1, 2))
    if len(sys.argv) == 2 and sys.argv[1] == '--selftest':
        wrong = [("sqrt(3)/4 replaced by 433/1000", Q3(Fr(433, 1000)), NU2),
                 ("sqrt(3)/4 replaced by sqrt(3)/4 + 1/1000", S + Q3(Fr(1, 1000)), NU2),
                 ("kappa0^2 lowered by 1/1000", S, NU2 - Q3(Fr(1, 1000))),
                 ("kappa0^2 raised by 1/1000", S, NU2 + Q3(Fr(1, 1000))),
                 ("kappa0^2 replaced by kappa^2 = sqrt(3)/4", S, Q3(0, Fr(1, 4)))]
        good = all(ok for _, ok in checks(S, NU2))
        print(f"correct constants: {'all checks pass' if good else 'A CHECK FAILS'}")
        for text, s_, n_ in wrong:
            failed = [t for t, ok in checks(s_, n_) if not ok]
            print(f"{text}: {len(failed)} checks fail" + ("" if failed else "   <-- NOT DETECTED"))
            good = good and bool(failed)
        print("SELFTEST PASSED: wrong constants are rejected" if good else "SELFTEST FAILED")
        sys.exit(0 if good else 1)

    if len(sys.argv) > 3:
        sys.exit(__doc__)
    ok = report(checks(S, NU2))
    ok = report(decimals(NU2)) and ok

    def read(path):
        results, info = spectra(path)
        good = report(results)
        for name in ('A', 'B'):
            ev = info[name]
            nonzero = [abs(e) for e in ev if e != 0]
            print(f"      Z_{name}: {sum(1 for e in ev if e == 0)} eigenvalue(s) 0; smallest nonzero modulus "
                  f"{min(nonzero)} = {float(min(nonzero)):.6f}; eigenvalues {', '.join(str(e) for e in ev)}")
        return good, info, min(abs(e) for e in info['B']), min(abs(e) for e in info['A'] if e != 0)

    if len(sys.argv) >= 2:
        good, info, mu_b, a_nonzero = read(sys.argv[1])
        ok = good and ok
        norm_b = Fr(171, 221)
        extra = [("Z_A has an eigenvalue 0 and Z_B has none", 0 in info['A'] and 0 not in info['B']),
                 ("smallest modulus for Z_B is 140/221, in (0.63348, 0.63349); smallest nonzero modulus for Z_A"
                  " is 2553/3065, in (0.83295, 0.83296)",
                  mu_b == Fr(140, 221) and Fr('0.63348') < mu_b < Fr('0.63349')
                  and a_nonzero == Fr(2553, 3065) and Fr('0.83295') < a_nonzero < Fr('0.83296')),
                 ("||B1 - B2|| = sqrt(1 - (140/221)^2) = 171/221, in (0.77375, 0.77376)",
                  norm_b ** 2 == 1 - mu_b ** 2 and Fr('0.77375') < norm_b < Fr('0.77376')),
                 (f"smallest modulus of an eigenvalue of Z_B, {mu_b}, is below kappa = 3^(1/4)/2",
                  (Q3(0, Fr(1, 4)) - Q3(mu_b * mu_b)).sign() > 0),
                 (f"smallest nonzero modulus of an eigenvalue of Z_A, {a_nonzero}, is above kappa0",
                  (Q3(a_nonzero * a_nonzero) - NU2).sign() > 0)]
        ok = report(extra) and ok
    if len(sys.argv) == 3:
        print("      second strategy file (chain with 30 vertices):")
        good, info, mu_b, a_nonzero = read(sys.argv[2])
        ok = good and ok
        norm_b = Fr(20, 29)
        extra = [("Z_A has an eigenvalue 0 and Z_B has none", 0 in info['A'] and 0 not in info['B']),
                 ("smallest modulus for Z_B is 21/29, in (0.72413, 0.72414); smallest nonzero modulus for Z_A"
                  " is 440/521, in (0.84452, 0.84454)",
                  mu_b == Fr(21, 29) and Fr('0.72413') < mu_b < Fr('0.72414')
                  and a_nonzero == Fr(440, 521) and Fr('0.84452') < a_nonzero < Fr('0.84454')),
                 ("||B1 - B2|| = sqrt(1 - (21/29)^2) = 20/29, in (0.68965, 0.68966)",
                  norm_b ** 2 == 1 - mu_b ** 2 and Fr('0.68965') < norm_b < Fr('0.68966')),
                 ("21/29 is larger than 140/221 and below kappa0",
                  mu_b > Fr(140, 221) and (NU2 - Q3(mu_b * mu_b)).sign() > 0),
                 (f"smallest nonzero modulus of an eigenvalue of Z_A, {a_nonzero}, is above kappa0",
                  (Q3(a_nonzero * a_nonzero) - NU2).sign() > 0)]
        ok = report(extra) and ok
    if not ok:
        sys.exit("NOT VERIFIED")
    print("VERIFIED: the identities and sign conditions used in the proof of Theorem 13 hold.")


if __name__ == '__main__':
    main()
