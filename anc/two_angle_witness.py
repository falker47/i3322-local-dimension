"""Why the bound of Proposition 5 does not extend to two arbitrary angles (exact arithmetic, standard library).

The proof of beta_3 = 1/4 bounds 1 + I3322 by the functional

  Phi(p) = sum_ij p_ij w(u_i, v_j)
           + sum over pairs of Alice   s * sqrt(R_+ R_-)  + sum over her singletons (1 - |u|) R / 2
           + sum over pairs of Bob     s * sqrt(C_+ C_-)  + sum over his singletons (1 - |v|) C / 2,

w(u, v) = u v + (u - v)/2, R and C the marginals of the probability matrix p.
With one pair per party Phi <= 5/4 (Lemma 7 of the paper).  This script evaluates a rational
LOWER bound of Phi at one explicit point with label sets that fit local
dimension 4 x 3,

  Alice: two pairs, labels (a1, -a1, a2, -a2);  Bob: one pair and one singleton, labels (b, -b, 0),

and finds Phi > 5/4.  Hence no choice of multipliers can bring all cells below
5/4 for these labels: the estimate fails as soon as one party has two angles.
This says nothing about the Bell value: every strategy on C^4 x C^3 has
I3322 <= 1/4 by the Schmidt-number corollary, and the point p need not come
from a state.

The point was found by the floating-point search of relax_primal.py
(1.25048 for 4 x 4 label sets, 1.25085 for 5 x 4).

Usage: python two_angle_witness.py
"""
from fractions import Fraction as Fr
from math import isqrt

PREC = 10 ** 30


def sqrt_lo(q):
    """Fraction lo <= sqrt(q) for a Fraction q >= 0."""
    return Fr(isqrt(q.numerator * q.denominator * PREC * PREC), q.denominator * PREC)


def w(u, v):
    return u * v + (u - v) / 2


a1, a2, b = Fr(87338, 100000), Fr(65157, 100000), Fr(8683, 10000)
U = [a1, -a1, a2, -a2]                    # Alice: pairs (0,1) and (2,3)
V = [b, -b, Fr(0)]                        # Bob: pair (0,1), singleton 2 with label 0
RAW = {(0, 0): 44588, (1, 1): 40016, (3, 1): 8565, (2, 2): 6832}
TOT = sum(RAW.values())
P = {k: Fr(v, TOT) for k, v in RAW.items()}

R = [sum(P.get((i, j), 0) for j in range(3)) for i in range(4)]
C = [sum(P.get((i, j), 0) for i in range(4)) for j in range(3)]
phi = sum(p * w(U[i], V[j]) for (i, j), p in P.items())
phi += sqrt_lo(1 - a1 * a1) * sqrt_lo(R[0] * R[1])     # Alice, pair a1
phi += sqrt_lo(1 - a2 * a2) * sqrt_lo(R[2] * R[3])     # Alice, pair a2
phi += sqrt_lo(1 - b * b) * sqrt_lo(C[0] * C[1])       # Bob, pair b
phi += C[2] / 2                                        # Bob, singleton with label 0

print(f"labels: a1 = {float(a1)}, a2 = {float(a2)}, b = {float(b)}; sum of p = {sum(P.values())}")
print(f"rational lower bound of Phi = {float(phi):.10f}; Phi - 5/4 >= {float(phi - Fr(5, 4)):.3e}")
print("Phi > 5/4:", phi > Fr(5, 4))
