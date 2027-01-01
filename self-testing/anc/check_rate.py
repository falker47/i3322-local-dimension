"""The third computation of the paper (Section 13): digits of the constants in Theorem 1. In the paper only the
numbers in Corollary 2 use them. Exact arithmetic, with the intervals of check_critical.py. Data: rate.json,
written by gen_rate.py.

    python check_rate.py                the last line is VERIFIED; otherwise the program stops with an error

If I* is in [0.2508753845139765,0.2508753845139766], as its value in Ref. [KrohnGrimberghe] is (Section 13), then
      0.3769893703 < c_0 < 0.3769893705,
      0.01723042603 < l_* < 0.01723042605,    0.00264660595 < c_odd  = 2 rho l_* Y^2     < 0.00264660596,
      0.08279786109 < Y^2 < 0.08279786113,    0.00265409139 < c_even = (1+rho^2) l_* Y^2 < 0.00265409140.

Notation of Sections 10 and 11: D(x,u) = 1+I* - x u - (x-u)/2, w(t) = (1-t^2)/4, b = w^(1/2), a = 1-C, and for
0 <= t <= a pbar(t) = p0-(C+1/2)t, gbar(t) = g0-(C-1/2)t. So D(C+t,C+t') = pbar(t)+gbar(t')-t t' and
pbar gbar-w(C+t) = C^2 t^2. The number l_* is the limit of rho^(-2(n+1)) l_n, where l_n is the infimum of the loss
      L_n(t,z) = sum_{r=1}^n [D(C+t_{r-1},C+t_r) z_r^2 - 2 b(C+t_r) z_r z_{r+1}] + pbar(t_n)
over the ends with n vertices: t_0 = a, t_1, ..., t_n in [0,a], z_1, ..., z_n >= 0 and z_{n+1} = 1. (The number n is N
in the paper; here N = 10^30.) The c_j are the labels of the optimal chain, the y_j are its amplitudes, and
Y^2 = lim rho^(-2j) y_{1+j}^2. The proofs are in the comments. The printed intervals are rounded outwards.
"""

import json
from pathlib import Path
from check_critical import F, HALF, I, N, fixed_points, need, q, w
from check_unique import constants, near_C, start_values, step

UNIT = 10**15  # the labels in the file are multiples of 1/UNIT
SHORT = q(F("0.2508753845139765")).hull(q(F("0.2508753845139766")))  # the interval for I*


def smallest_loss(x, labels):
    """an interval for l_*, from the labels t_1, ..., t_{n+1} of the file. Every number in this function is an
    interval that contains the value for each I* in x. The first label t_0 = a = 1-C and the functions below depend on
    I*."""
    # The functions alpha_1 and alpha_2. Let T be the function on [0,a] with T(0) = 0 and T(t_{r-1}) = t_r for
    # 1 <= r <= n+1 that is linear between these points. It is continuous and strictly increasing. Let S be its
    # inverse function on [0,t_1] and S = a on [t_1,a]; so S has no jump. Put alpha_1(t) = int_0^t T and alpha_2(t) =
    # int_0^t S. Both are nondecreasing with the Lipschitz constant a, because 0 <= T, S <= a. Young's inequality is
    # alpha_1(t)+alpha_2(t') >= t t', with equality for t' = T(t) and for t = t' = a. So the pair (alpha_1,alpha_2) is
    # in the set of pairs of Section 11, and the equality gives alpha_2(a) and alpha_2(t_r).
    n = len(labels) - 1
    need(n > 0 and all(type(v) is int for v in labels), "form of the labels")
    need(all(u > v for u, v in zip(labels, labels[1:] + [0])), "the labels must be positive and decrease")
    C, s, rho = fixed_points(x)[0]
    p0, g0, rho2, a = rho * s * HALF, s * HALF * rho.inv(), rho * rho, 1 - C
    t = [a] + [q(v, UNIT) for v in labels]
    need(t[1] < a, "t_1 < a")
    alpha_1 = [t[n] * t[n + 1] * HALF]
    for r in range(n, 0, -1):
        alpha_1.insert(0, alpha_1[0] + (t[r - 1] - t[r]) * (t[r] + t[r + 1]) * HALF)
    alpha_2 = [a * a - alpha_1[0]] + [t[r - 1] * t[r] - alpha_1[r - 1] for r in range(1, n + 1)]
    # Let p = pbar-alpha_1 and q = gbar-alpha_2, that is, p(t) = phi(C+t) and q(t) = phi(-C-t) in (43).
    pt = [p0 - (C + HALF) * t[r] - alpha_1[r] for r in range(n + 1)]  # p(t_r)
    qt = [g0 - (C - HALF) * t[r] - alpha_2[r] for r in range(n + 1)]  # q(t_r)

    # Convexity. For 0 <= nu <= p(a) and m >= 0 let f(t) = (p(t)-m)(q(t)+nu)-w(C+t) on [0,a]. Then
    #   f'  = 2C^2 t+(C+1/2)(alpha_2-nu)+(C-1/2)(alpha_1+m)-T(q+nu)-S(p-m).
    # This function is continuous, and between the labels
    #   f'' = 2C^2+2(C+1/2)S+2(C-1/2)T+2TS-T'(q+nu)-S'(p-m) >= k := 2C^2-(max T')(g0+p(a))-(max S')p0.
    # The values of T' are the slopes below, and S' is 0 or the inverse of one of them. If k > 0, then for all t, y
    #   f(t) >= f(y)+f'(y)(t-y)+k(t-y)^2/2 >= f(y)-f'(y)^2/(2k).
    slopes = [(t[r] - t[r + 1]) * (t[r - 1] - t[r]).inv() for r in range(1, n + 1)] + [t[n + 1] * t[n].inv()]
    slope = I(min(v.l for v in slopes), max(v.r for v in slopes))
    k = 2 * C * C - slope * (g0 + pt[0]) - slope.inv() * p0
    need(k > 0 and pt[0] > 0 and qt[0] > 0, "k, p(a), q(a) > 0")

    # Lower bound. Let nu_1 = p(a), nu_2, ... be the costs of the pair, see (47): nu_{r+1} is the minimum over all t
    # in [0,a] of p-w/(q+nu) for nu = nu_r. If they are positive, then l_* >= lim rho^(-2r) nu_r by Lemma 19(ii). The
    # minimum is at most p(a), because w(1) = 0, and it does not decrease if nu increases. So nu may be a lower bound
    # of nu_r, and then nu <= p(a). Let m be the value of p-w/(q+nu) at the label y = t_r. Then f(y) = 0, and q+nu >=
    # q(a) because q decreases, so p-w/(q+nu) = m+f/(q+nu) is at least m-f'(y)^2/(2k q(a)) on [0,a]. The program
    # checks that this number is positive; so m > 0.
    # Upper bound. By (41) l_* <= rho^(-2(n+1)) L_n(t,z) for every end; we take the labels t_0, ..., t_n. By the
    # equality above D(C+t_{r-1},C+t_r) = p(t_{r-1})+q(t_r). We minimise over z_1, then over z_2, ..., z_n. The result
    # is m_{n+1}+alpha_1(t_n), where m_1 = p(a) and m_{r+1} is the value of p-w/(q+nu) at t_r for nu = m_r. The
    # minimisers z_r = b(C+t_r) z_{r+1}/(q(t_r)+m_r) are not negative, because m_r is in the interval nu > 0. This is
    # the recursion of the lower bound without the term f'^2. So one interval nu can contain both numbers, the lower
    # bound of nu_r and m_r. We use p-w/(q+nu) = (pq-w+nu p)/(q+nu) with pq-w = C^2 t^2-alpha_1 q-alpha_2 pbar; the
    # difference of p and w/(q+nu) would lose the digits of small numbers.
    nu = pt[0]
    for r in range(1, n + 1):
        pq_w = C * C * t[r] * t[r] - alpha_1[r] * qt[r] - alpha_2[r] * (pt[r] + alpha_1[r])
        m = (pq_w + nu * pt[r]) * (qt[r] + nu).inv()
        df = 2 * C * C * t[r] + (C + HALF) * (alpha_2[r] - nu) + (C - HALF) * (alpha_1[r] + m)  # f'(t_r)
        df = df - t[r + 1] * (qt[r] + nu) - t[r - 1] * (pt[r] - m)
        nu = m - I(0, (df * df * (2 * k * qt[0]).inv()).r)
        need(nu > 0, "nu_%d > 0" % (r + 1))

    # The tail of the lower bound. For y = 0 we have f(0) = p0 nu-m(g0+nu) and f'(0) = -(C+1/2)nu+(C-1/2)m, so
    # f >= p0 nu-m(g0+nu)-(C+1/2)^2 nu^2/(2k) if 0 <= m <= nu. This is not negative for m = rho^2 nu(1-K nu) with
    # K = 1/g0+(C+1/2)^2/(2k p0), if K nu <= 1. So rho^2 nu(1-K nu) is a lower bound of nu_{r+1} if nu is one of nu_r.
    # The sum of these bounds for r > n is at most the last nu divided by 1-rho^2, and the product of the factors 1-K
    # nu is at least 1 minus K times this sum.
    K = g0.inv() + (C + HALF) * (C + HALF) * (2 * k * p0).inv()
    tail = 1 - K * nu * (1 - rho2).inv()
    need(tail > 0, "tail")
    loss = I((nu * tail).l, (nu + alpha_1[n]).r)
    for _ in range(n + 1):
        loss = loss * rho2.inv()
    return loss


def orbit(x):
    """intervals for c_0 and Y^2, if I* is in x"""
    # The orbit. We follow the curve Gamma of Section 7 as check_unique.py does, but for 20 steps, from its first
    # point with C-c' = e. For e = C-c_{-19} the last two labels are c_0 and c_1. After 12 steps C-c' is between the
    # numbers eta_1 and eta_2 of Section 7, and it increases with e. So the sum t-Q(t) of the last two labels
    # decreases if e increases, and it is 0 only for the orbit. The program finds lo and hi such that the sum is
    # positive for e = lo/N and negative for e = hi/N. So the start value of the orbit is between them, and we follow
    # the whole interval.
    K = constants(x)
    C, u0, _, k, rho2 = K

    def follow(e):
        """C-c' and theta/g0 after 0, ..., 20 steps. The start values are those of orbits() in check_unique.py"""
        xi = near_C(K, e)[0] * e
        points = [(e, I(0, (xi * e * u0).r))]
        for _ in range(20):
            eta, th = points[-1]
            points.append(step(K, xi, eta, th))
            xi = eta
        return points

    def last_sum(e):
        points = follow(I(e, e))
        return 2 * C - points[-2][0] - points[-1][0]

    def bisection(e, end, proved):
        """moves e towards end as far as proved(last_sum(e)) allows"""
        need(proved(last_sum(e)), "start values")
        for _ in range(45):
            m = (e + end) // 2
            e, end = (m, end) if proved(last_sum(m)) else (e, m)
        return e

    lo = bisection(N // 10**15, 3 * N // 10**15, lambda v: v > 0)
    hi = bisection(3 * N // 10**15, N // 10**15, lambda v: v < 0)
    e = I(lo, hi)
    points = follow(e)
    starts = start_values()
    need(starts[0] < points[12][0] < starts[-1], "one period")

    # The amplitudes. We have y_{1-j} = y_{1+j}, y_{j-1} = R(c_{j-1}) y_j and R(c)^2 = g(-c)/g(c) = w(c)/g(c)^2 at the
    # labels of the orbit. By (32) g(c')/g0 = 1+(C-1/2)(C-c')/g0-theta/g0; and rho^2 = w(C)/g0^2.
    weight = total = Y2 = q(1)  # y_{1-j}^2/y_1^2, the sum of these numbers over all vertices, and rho^(-2j) weight
    for eta, th in points[-2::-1]:  # the labels c_0, c_{-1}, ..., c_{-19}
        g = 1 + k * eta - th
        f = w(C - eta) * (w(C) * g * g).inv()  # R^2/rho^2
        weight, Y2 = weight * f * rho2, Y2 * f
        total = total + 2 * weight
    # The tail. For c = c_j, j <= -20, we have R(c) >= rho by Lemma 10(ii), g(c) >= g0 by (32) because
    # C-c_{j-1} < C-1/2, and g(-c) <= p0+(C+1/2)(C-c) because g is concave. So 1 <= R(c)^2/rho^2 <= 1+(C+1/2)(C-c)/p0.
    # The numbers C-c_j decrease by more than the factor 5.8 at each step, so their sum over j <= -20 is less than e,
    # and the product of any of these quotients is in the interval f.
    f = I(N, (1 - (C + HALF) * u0 * rho2.inv() * e).inv().r)
    total = total + 2 * weight * f * rho2 * (1 - rho2).inv()
    return C - points[-2][0], Y2 * f * total.inv()


def decimals(v):
    """the interval v, 0 < v < 1, with 13 decimals"""
    return "[0.%013d,0.%013d]" % (v.l * 10**13 // N, -(-v.r * 10**13 // N))


def main():
    loss = smallest_loss(SHORT, json.loads(Path(__file__).with_name("rate.json").read_text())["labels"])
    c0, Y2 = orbit(SHORT)
    rho = fixed_points(SHORT)[0][2]
    for k, v, lower, upper in (
        ("c_0", c0, "0.3769893703", "0.3769893705"),
        ("l_*", loss, "0.01723042603", "0.01723042605"),
        ("Y^2", Y2, "0.08279786109", "0.08279786113"),
        ("c_odd", 2 * rho * loss * Y2, "0.00264660595", "0.00264660596"),
        ("c_even", (1 + rho * rho) * loss * Y2, "0.00265409139", "0.00265409140"),
    ):
        line = "%s in %s" % (k, decimals(v))
        need(F(lower) < v < F(upper), line)
        print(line)
    print("VERIFIED")


if __name__ == "__main__":
    main()
