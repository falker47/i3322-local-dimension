"""The numbers of the optimal strategy (Table 2, Corollary 5, Appendix A): I*, the labels c_j, the weights y_j^2, the
correlation and the numbers pi_j. Floating point with 90 digits; no proof uses this program. Needs mpmath.

The orbit starts on the unstable direction of the fixed point, m steps before the centre. I* and the start value solve
c_1 = -c_0 and D(c_0,c_1) = 2 w(c_0)/g(c_0).
"""

import mpmath as mp

mp.mp.dps = 90
h = mp.mpf(1) / 2
w = lambda t: (1 - t * t) / 4
b = lambda t: mp.sqrt(w(t))
D = lambda I, x, u: 1 + I - x * u - (x - u) / 2


def constants(I):
    """C, rho, g_0 and the eigenvalue lambda of Lemma 12"""
    C = mp.sqrt((5 + 4 * I + mp.sqrt((4 * I - 1) * (4 * I + 7))) / 8)
    rho = (2 * C + 1) / (2 * C - 1) * mp.sqrt((1 - C) / (1 + C))
    g0 = b(C) / rho
    tau = 1 / (2 * g0) + C * (C - h) / g0**2 - 2 * (C - h) ** 2 * rho**2 / g0
    return C, rho, g0, (tau + mp.sqrt(tau**2 - 4 * rho**2)) / 2


def orbit(I, eta, m):
    """labels c_{-m-1},...,c_1 and the values g(c_{-m}),...,g(c_1)"""
    C, _, g0, lam = constants(I)
    c = [C - eta / lam, C - eta]
    g = [g0 + (C - h) * eta - eta**2 / lam / 2]  # (32) with xi = eta/lambda
    while len(c) < m + 3:
        x, u, ga = c[-2], c[-1], g[-1]  # the map (26)
        v = ((h - x) * w(u) / ga + u / 2) / ga - h
        c.append(v)
        g.append(D(I, u, v) - w(u) / ga)
    return c, g


def solve(m=40):
    def centre(I, le):
        c, g = orbit(I, mp.exp(le), m)
        return [c[-1] + c[-2], D(I, c[-2], c[-1]) - 2 * w(c[-2]) / g[-2]]

    I0 = mp.mpf("0.25087538451397653561733661")
    le = -m * mp.log(constants(I0)[3]) - mp.mpf("0.39")  # then c_0 is about 0.377
    I, le = mp.findroot(centre, (I0, le), tol=mp.mpf(10) ** -60)
    return I, *orbit(I, mp.exp(le), m)


if __name__ == "__main__":
    I, c, g = solve()
    C, rho, _, lam = constants(I)
    m = len(c) - 3
    n = lambda x, k=20: mp.nstr(x, k)
    c = {j - m - 1: v for j, v in enumerate(c)}
    g = {j - m: v for j, v in enumerate(g)}
    print("I*  =", n(I, 50))
    print("C   =", n(C, 40))
    print("rho =", n(rho, 40), "  1/ln(1/rho) =", n(1 / mp.log(1 / rho), 30))
    y = {1: mp.mpf(1)}
    for j in range(0, -m, -1):
        y[j] = b(c[j]) / g[j] * y[j + 1]  # y_j = R(c_j) y_{j+1}, R = b/g at the labels of the orbit
    last = min(y)
    far = y[last] ** 2 / (1 - rho**2)  # the sum of y_j^2 over j <= last; there y_{j-1} = rho y_j to all printed digits
    S = 1 + 2 * (sum(y[j] ** 2 for j in range(0, last, -1)) + far)
    W = lambda j: y[j] ** 2 / S
    print("labels c_0, c_-1, ...:", *[n(c[-j], 25) for j in range(8)], sep="\n  ")
    print("weights y_1^2, y_0^2 = y_2^2, ...:", *[n(W(1 - j), 20) for j in range(8)], sep="\n  ")
    # the vertices j and 2-j give together (c_{j-1}-c_j) y_j^2 in <Z_A> and 2 c_{j-1} c_j y_j^2 in <Z_A Z_B>
    z = c[0] * W(1) + sum((c[j - 1] - c[j]) * W(j) for j in range(0, last, -1))
    q = -(c[0] ** 2) * W(1) + 2 * sum(c[j - 1] * c[j] * W(j) for j in range(0, last, -1)) + 2 * C * C * far / S
    r = 4 * (sum(b(c[j]) * y[j] * y[j + 1] for j in range(0, last - 1, -1)) + b(C) * rho * far) / S
    print("<Z_A> = -<Z_B> =", n(z))
    print("<Z_A Z_B>       =", n(q))
    print("<X_A W_B> = <W_A X_B> =", n(r))
    print("z + q + r - 1 - I* =", n(z + q + r - 1 - I, 5))
    pi = {-m: 1 / lam}  # the numbers pi_j; the start is on the unstable direction
    for j in range(-m, 2):  # (31) and (27)
        a = h - c[j - 1]
        tau = 1 / (2 * g[j]) - a * c[j] / g[j] ** 2 - 2 * a**2 * w(c[j]) / g[j] ** 3
        pi[j + 1] = 1 / (tau - w(c[j]) / g[j] ** 2 * pi[j])
    print("pi_1 =", n(pi[1], 8), "  pi_1^2 =", n(pi[1] ** 2, 8), "  pi_0 pi_2 =", n(pi[0] * pi[2], 8))
