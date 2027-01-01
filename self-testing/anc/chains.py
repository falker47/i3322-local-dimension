"""The best finite chains (Table 1, Figure 2) and the distance 0.35 in Section 2.4. Floating point; no proof uses
this program. Needs numpy and scipy.

A chain with k vertices has the labels c_0 = 1, c_1, ..., c_{k-1}, c_k, where the last label is 0 or -1. The program
computes in turn the best amplitudes y for the labels, by the largest eigenvalue of J(c) (Section 3.2), with 1/2 added
to its last diagonal element if the last label is 0 (Section 2.2), and the best labels for the amplitudes. Up to a
term that does not contain c_r the value is c_r p_r + (1-c_r^2)^(1/2) y_r y_{r+1} with
p_r = (c_{r-1}-1/2) y_r^2 + (c_{r+1}+1/2) y_{r+1}^2, so the best label is p_r/hypot(p_r, y_r y_{r+1}). It finds a
local maximum. For the last label -1 the start has the sign change of the labels in the middle. For the last label 0
all labels before it are positive at the start. There are also chains with the last label 0 and negative labels before
it, but they are not better than chains of the other two forms, and the other pairs of end labels did not give better
chains either (these trials are not in this program).
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

IS = 0.25087538451397653  # Section 2.3
C = 0.87827294518081245
RHO = 0.92756457971840883
CONSTANT = {1: 0.0026466059576378, 0: 0.0026540913936556}  # c_odd and c_even; check_rate.py encloses them


def best_chain(k, end):
    """the largest value, the labels and the weights y_j^2 for k vertices and the last label end = 0 or -1"""
    centre = k if end == 0 else k // 2 + 0.5
    c = np.concatenate([[1.0], 0.878 * np.tanh(0.9 * (centre - np.arange(1, k))), [end]])
    for _ in range(100000):
        d = c[:-1] * c[1:] + (c[:-1] - c[1:]) / 2
        if end == 0:
            d[-1] += 0.5
        value, y = eigh_tridiagonal(d, np.sqrt(1 - c[1:-1] ** 2) / 2, select="i", select_range=(k - 1, k - 1))
        y2 = y[:, 0] ** 2
        p = (c[:-2] - 0.5) * y2[:-1] + (c[2:] + 0.5) * y2[1:]
        new = p / np.hypot(p, np.sqrt(y2[:-1] * y2[1:]))
        change = np.abs(new - c[1:-1]).max()
        c[1:-1] = new
        if change < 1e-9:
            break
    else:
        raise RuntimeError("no convergence")
    return value[0] - 1, c, y2


def leading_term(k):
    """the leading term c rho^k of I* - beta_k in Theorem 1"""
    return CONSTANT[k % 2] * RHO**k


def distance(y2):
    """a lower bound for the distance of the state of a chain with the weights y2 from psi* x xi, for every auxiliary
    state xi (Section 2.4). In place of psi* the program takes the best chain with 301 vertices; the distance of the
    two is less than 2e-5.

    Let s and m be the ordered Schmidt coefficients of the two states without xi, and s_i, m_i their elements. For the
    ordered Schmidt coefficients p_i of psi* x xi the sum of p_1^2, ..., p_n^2 is at most that of m_1^2, ..., m_n^2,
    for all n, and the distance is at least (2 - 2 sum s_i p_i)^(1/2). The program puts neighbouring indices into
    blocks. Let S and M be the sums of s_i^2 and of m_i^2 over a block. The blocks are such that q = (S/M)^(1/2)
    decreases from block to block. Then sum s_i p_i <= sum (s_i^2/q + q p_i^2)/2 <= sum (s_i^2/q + q m_i^2)/2, and the
    last sum is the sum of (S M)^(1/2) over the blocks."""
    s2 = np.sort(y2)[::-1]
    m2 = np.sort(best_chain(301, -1)[2])[::-1]
    blocks = []
    for pair in zip(s2, m2):
        blocks.append(pair)
        while len(blocks) > 1 and blocks[-1][0] * blocks[-2][1] > blocks[-2][0] * blocks[-1][1]:
            (a, b), (c, d) = blocks.pop(), blocks.pop()
            blocks.append((a + c, b + d))
    return np.sqrt(2 - 2 * sum(np.sqrt(a * b) for a, b in blocks))


if __name__ == "__main__":
    print("  k  ends  v_k           I*-v_k    quotient")
    for k in (12, 20, 30, 40, 60, 79, 80, 81, 90, 100, 120, 130):
        v, end = max((best_chain(k, end)[0], end) for end in (0, -1))
        print("%3d  1,%2d  %.10f  %.2e  %.3f" % (k, end, v, IS - v, (IS - v) / leading_term(k)))
    k = 200
    v, _, y2 = best_chain(k, 0)
    loss, d = IS - v, distance(y2)
    print("ends 1, 0, k = %d: loss %.3e, distance from the optimal strategy >= %.3f" % (k, loss, d))
    print("so the constant of Theorem 4 is at least %d" % (d / np.sqrt(loss)))
