# Why `verify_five_pairs_second.py` proves Lemma 31

The program was written from a text of the proof in Section 10 of the paper and from the description of the file `five_pairs.json` ("the file"). The first verifier was not read. The arithmetic of polynomials, the halving and the division by the squared distance come from an earlier program of the same kind, which is not in the package. The numbers of statements and equations are those of the paper, and 27(5) is condition (5) of Lemma 27; "Section" without "of the paper" is a section of this text.

**Names.** Those of the file and of the program. In the paper `beta, Sigma, Theta_0, from` are `gamma, Sigma, Theta_0, b_0`; `root_z, o_z, w_z` are `kappa_z^(1/2), omega_z, alpha_z`; `o_t, o_1, o_2` are the three `omega` with a bar; `Ph, Nh` and `P~, N~` are `P, N` with a hat and with a tilde; `c^` is `c` with a hat; `e_0, e_z, h_z` are `eta_0, eta_z, mu_z`; `l` is the letter ell. `A, D, S, T, e, W, ...` of Section 2 are those of the program.

**Statement.** If the program ends with exit code 0 and `VERIFIED`, then Lemma 31(a) and (b) are true for the file, read as in Section 1. It says nothing about the rest of Section 10 of the paper.

**What is used from Section 10.6 of the paper.** Definitions, because they belong to the statement: `f_z = H_+(z) - phi_z`, with `a* = sqrt(3)/2` and the `H_+` of (29), and on `[b_2, b_3]` the numbers (64), that is, `p = H_-(b)`, `lambda = 1`, `l = delta = e_0 = e_z = 0`, `m = p + 1/beta`, `mu = 1` or `mu = k^(1/2)/p`. Of the facts that are *proved* there:

* **(63)** is used in one place (`active_27`): 27(1) on `[b_2, b_3]` where `phi_z >= 0`. The program does not take it from the paper; it forms the polynomial `P_z - H_-(b) - phi_z - (z-b)^2/2` on the cell and finds that it is 0.
* `H_-(b) > 0`, and `mu^2 p^2 <= k lambda` on `[b_2, a*]`, are proved by the program as polynomial inequalities (`numbers_27`). On `[a*, b_3]` `mu^2 p^2 = k lambda` is the definition of `mu`.
* (65) to (68), the form (69) of Section 10.8 and the signs of `G` are not used. That two inequalities vanish to second order at `(a*, a*)` is not assumed but seen in the exact coefficients (Section 5).

## 1. Reading of the file

An integer `n` is the number `n/10^8`, the node `"a*"` is `sqrt(3)/2`. A **cell** is an interval between neighbouring nodes of `z` times one of `b`, with the coordinates `0 <= t, s <= 1`: `z = z_0 (1-t) + z_1 t`, `b = b_0 (1-s) + b_1 s`. A function of the file with the values `v_0, v_1` at the ends is `v_0 (1-t) + v_1 t` (or with `s`). If an end is `a*`, it is the end `t = 0` or `s = 0`. The regions of `b` are `zero` (the point 0), `low = [from, b_1]`, `mid = [b_1, b_2]`, `left = [b_2, a*]`, `right = [a*, b_3]`, `high = [b_3, 1]`, all closed; `x_z` has the `cap` of the class (Lemma 30).

## 2. From the conditions to polynomials

On a cell `H_+, H_-` are polynomials with coefficients in `Q(sqrt 3)`. Put `s2 = 1 - z^2 = s_z^2`, `s_b = sqrt(1-b^2)` and

    A = beta + a_z,   D = A f_z - 1 = f_z d_z,   S = beta + x_z = A + o_z (Sigma - cap),   T = beta + o_z Theta_0,   e = o_z - kappa_z = o_z eps_z,
    hat = (1 - o_z)(S + beta o_z) = S^2 c^_z.

**(a)** `s2/(4 f_z) + tau_z^2/d_z = (s2/(4 f)) (1 + 1/(f d)) = s2 A/(4 D)`, because `f d + 1 = f A`. So these are polynomials:
`4 f q_z = 4 f (5/4 + z/2 - b (z+1/2)) - s2`, `4 D m_z = 4 D (5/4 + z/2 + b (z+1/2)) - s2 A`, `4 D (q_z - tau_z^2/d_z) = 4 D (5/4 + z/2 - b (z+1/2)) - s2 A`.

**(b)** If `delta = D'/c`, `rho = R/c` with `c > 0`, then `delta (1 - delta/rho) = D' (R - D')/(c R)`, and (50) becomes

    1 - h_0 = U / (D' (R-D') (beta + o_t Theta_0)^2),   U = D' (R-D') (beta + o_t Theta_0)^2 - l (beta + Theta_0) o_t^2 R c,
    L_z = V (o_z - o_t)^2 / (T^2 U),                    V = l (beta + Theta_0) beta^2 D' (R-D').

`c = 1` for Lemma 27 and for `i = 1` in Lemma 28. For `i = 2`: `c = Ph`, `D' = nu k - p_2 Ph`, `R = (g_2 - p_2) Ph`, because `Nh = k/Ph`.

**(c) 27(5) on `mid`**, with the largest `e_0, e_z`. Put `K = k lambda` and `E = K - mu^2 p^2 = K (1 - g)`. Then `e_0 = E/Rd`, `r = Rn/Rd` with `Rd = beta E + Sigma K`, `Rn = (p + delta) Rd + lambda E`, and, with `W = beta E e + Sigma K o_z`,

    e_z = E e/W,   lambda_z/lambda = 1 - beta e_z = Sigma K o_z/W,   p_z = Pn/(o_z W),   Pn = (p o_z + delta e) W + lambda E e o_z.

Let `d'` be the last diagonal element of the matrix (61), `d' = d_z - beta lambda_z sigma^2 kappa_z` with `sigma^2 = mu^2 p^2/(lambda^2 k)`. From `lambda_z sigma^2 = Sigma o_z mu^2 p^2/W` and `B_z = d' - (lambda_z sigma)^2 kappa_z/p_z`

    Dp := f W d' = D W - beta Sigma mu^2 p^2 f o_z kappa_z,        Bp := f W Pn B_z = Pn Dp - Sigma^2 K lambda mu^2 p^2 f o_z^3 kappa_z,
    4 f Pn (q_z - k/p_z) = (4 f q_z) Pn - 4 k f o_z W,             h_z = eta/Pn   with   eta = Sigma K mu p o_z^2 root_z.

The last inequality, times `4 f^2 W Pn^2`, is `((4 f q_z) Pn - 4 k f o_z W) Bp - W (2 f eta - s_z Pn)^2`. The two terms `4 f^2 W eta^2` without `Pn` cancel because `K = k lambda`, so after division by `Pn` it says

    J + C s_z >= 0,    J = (4 f q_z) Bp - W (4 k f o_z Dp + s2 Pn),    C = 4 f eta W.

**(d) The same on `high` and `left`**, where `e_z = delta = 0`, `p_z = p`, `lambda_z = lambda`:

    Dp := f K d' = D K - beta mu^2 p^2 f kappa_z,   Bp := f K B_z = Dp - lambda mu^2 p f kappa_z,   4 f p (q_z - k/p) = p (4 f q_z) - 4 k f,
    J = p (4 f q_z) Bp - p K s2 - 4 k f Dp,   C = 4 p K mu f root_z      (the last inequality times 4 f^2 p K).

**(e) On `right`**, `mu = s_b/(2 p)`, `mu^2 p^2 = k`, `lambda = 1`:

    Dp := f d' = D - beta f kappa_z,   Bp := f p B_z = p Dp - f kappa_z,   J + C s_z s_b >= 0,   J = (4 f q_z) Bp - 4 k f Dp - p s2,   C = 2 f root_z

(the last inequality times `4 f^2 p`; the two terms `4 k f^2 kappa_z/p` cancel because `mu^2 p^2 = k`).

**(f)** On `E_0` every value is `Y/V` with polynomials: `V = 1` for the singletons (`Y = u`) and for the label `z` of a passive pair, and `V = 4 w_z`, `Y = 4 w_z (5/4 + z/2 ± b (z+1/2)) - s2` for `D(-z; (1-z^2)/(4 w_z), ±b)`.

The program proves the following polynomial inequalities. Each multiplier is positive on the cell for `b < 1` because of hypotheses that are proved separately; `S, T > 0` because `beta, Theta_0 > 0`, `a_z, o_z >= 0` and `cap + Theta_0 <= Sigma`; the `V` of (f) is positive because `w_z > 0`, and `W` because `beta, Sigma, K, o_z > 0` and `E, e >= 0`.

| condition | multiplied by | positive because of |
|---|---|---|
| `d_z > 0` | `f_z` | `f_z > 0` |
| 28(1): `delta_2 > 0`, `delta_2 < rho_2`; `h_0 < 1` | `Ph`; `D' (R-D') (beta + o_i Theta_0)^2` | `Ph, delta_i, rho_i - delta_i > 0` |
| 28(2), with the two that are not needed | `S^2 T^2 U_1`, `S^2`, `Ph S^2 T^2 U_2`, `Ph S^2` | `beta, Ph, U_i > 0`, `a_z, o_z >= 0` |
| 28(3), the two parts | `4 D o_z`, `4 D o_z Ph` | `f_z, d_z, o_z, Ph > 0` |
| 28(4): `D(b)`, `D(-b)` | `V`, `V Ph` | `w_z, Ph > 0` |
| Lemma 27: `g <= 1` | `K` | `lambda > 0`, `k > 0` |
| 27(2): active pairs, `E_0` | `S^2 Rd`, `V Rd` (`Rd = 1` except on `mid`) | `g <= 1`, `K > 0` |
| 27(3): active pairs, `E_0` | `4 D`, `V` | `f_z, d_z, w_z > 0` |
| 27(4): `h_0 < 1`, (51) | as above, `S T^2 U` | `delta, rho - delta, U > 0` |
| 27(5): first, second, last inequality | `mid`: `4 f Pn`, `f W Pn`, `4 f^2 W Pn`; `high`, `left`: `4 f p`, `f K`, `4 f^2 p K`; `right`: `4 f p`, `f p`, `4 f^2 p` | `f_z, o_z, p, K > 0`, `delta, E, e >= 0` |

## 3. Non-negativity on a cell (`lower_bernstein`, `halves`, `prove`)

Polynomials are stored exactly as `sum c_ij (1-t)^(n-i) t^i (1-s)^(m-j) s^j` with `c_ij = (u_ij + v_ij sqrt 3)/den` (class `Poly`). A product is a convolution of the coefficients; a higher degree is reached by multiplication with `1 = (1-t) + t`. The Bernstein coefficients are `c_ij/(C(n,i) C(m,j))`. One variable is enough for the proofs: `f(t) = sum_i C(n,i) (1-t)^(n-i) t^i c_i`.

**Lemma A.** *If `L_i <= c_i` and all `L_i >= 0`, then `f >= 0` on `[0,1]`; if all `L_i > 0`, then `f > 0`.* The basis functions are `>= 0` and have the sum 1. ∎

**Lemma B.** *With `(M c)_i = (c_i + c_{i+1})/2` the coefficients of `f` on `[0,1/2]` are `(M^i c)_0`, those on `[1/2,1]` are `(M^(n-i) c)_i`.* Let `(E c)_i = c_{i+1}`; then `f(t) = (((1-t) + t E)^n c)_0`, `M = (1+E)/2`, and `(1-t) + t E` is `(1-u) + u M` for `t = u/2` and `(1-u) M + u E` for `t = (1+u)/2`. ∎

`M` is monotone. So one can start with integers that are lower bounds of a common positive multiple of the coefficients and round every mean down. The first ones come from `R3 <= 2^192 sqrt 3 < R3 + 1`, `R3 = isqrt(3 * 2^384)`; all divisions and shifts round down. A coefficient that is exactly 0 stays 0. A cell is halved until all lower bounds are `>= 0` (`> 0` for a strict inequality). The program refuses if the lower bound at a corner is negative (for a strict inequality: not positive), because there the coefficient is the value up to rounding, or after 80 halvings.

## 4. The square roots (`low_root`, `times_chord`)

In `J + C s_z >= 0` and `J + C s_z s_b >= 0` the polynomial `C` is `>= 0`, because all its factors are. `s_y = sqrt(1-y^2)` is concave on `[0,1]`, so on a box it is at least the affine function whose values at the two ends are lower bounds `>= 0` of `s_y`; the same holds for the product of the two roots. A polynomial with the coefficients `c_i` of degree `n-1` times `s_0 (1-t) + s_1 t` has the coefficients `((n-i) s_0 c_i + i s_1 c_{i-1})/n`, which increase with `c_i` because `s_0, s_1 >= 0`; so lower bounds give lower bounds. The chords are taken again on every half.

## 5. The point `(a*, a*)` (`taylor_bound`, `prove_tight`)

This concerns `left` and `right` with the two cells of `z` that have the end `a*`. In the first and in the last inequality of 27(5) the two sides are equal at the corner `(a*, a*)`; no halving would end.

**Lemma C.** *Let `y` be between `a*` and `y_1`, `x = y - a*`. Then `s_y >= L(y) := 1/2 - sqrt(3) x - 4 x^2 - g x^3` with `g = 0` if `y_1 < a*`, and with any `g >= y_1/(2 (1-y_1^2)^(5/2))` if `y_1 > a*`.* Taylor's formula at `a*`: `s = 1/2`, `s' = -y/s_y = -sqrt 3`, `s'' = -(1-y^2)^(-3/2) = -8`, `s''' = -3 y (1-y^2)^(-5/2)`, so `s_y = 1/2 - sqrt(3) x - 4 x^2 - x^3 c/(2 (1-c^2)^(5/2))` with `c` between `a*` and `y`. The last term is `>= 0` for `x <= 0`, and `c (1-c^2)^(-5/2)` increases with `c`. ∎

As `C >= 0`, `s_z >= 0`, and `L(b) >= 0` on `right` (proved), `J + C s_z >= Q := J + C L(z)` on `left` and `J + C s_z s_b >= Q := J + C L(z) L(b)` on `right`. `Q` is an exact polynomial.

**Lemma D.** *Let `Q(t,s) = sum q_kl t^k s^l` with `q_00 = q_10 = q_01 = 0`. If `R(t,y) = sum q_kl t^(k+l-2) y^l` and `R'(s,y) = sum q_kl s^(k+l-2) y^k` are `>= 0` on the unit square, then `Q >= 0` there.* `Q(t,s) = t^2 R(t, s/t)` for `s <= t`, `t > 0`; `Q(t,s) = s^2 R'(s, t/s)` for `t <= s`, `s > 0`; `Q(0,0) = 0`. ∎

`prove_tight` computes the `q_kl` exactly, demands that the three are exactly 0 (`u + v sqrt 3 = 0` with integers only if `u = v = 0`), and gives `R`, `R'` to `prove`. It is used for `4 f p (q_z - k/p)` and for `Q`.

## 6. Part (b) (`check_fit`)

Let `0 = c_0 < c_1 < ... < c_r = 1` be 0, 1, the ends of all classes and the numbers `from` of all families. A class is a closed interval with ends among the `c_i`, so it contains `[c_{i-1}, c_i]` or no inner point of it. Five numbers `z_1 <= ... <= z_5` lie in five of these intervals, the first one in the lowest. If for each of the five intervals a family has a class that contains the whole interval, if the smallest caps of such classes (0 for passive ones) have a sum `<= Sigma`, and if `from` is at most the lower end of the lowest interval, then the five numbers fit this family. So it is enough to try all multisets of five intervals; for inner points this is also necessary. Here `r = 29`, which gives `C(33,5) = 237,336` multisets.

## 7. Every hypothesis and the function that checks it

| hypothesis | function |
|---|---|
| Section 10.8 of the paper: form of the file, integers only, nodes increase in `[0,1]`, no gap between the regions, `1/2 <= b_2 < a* < b_3`, the demands at `a*` | `read_table`, `read_class`, `read_family`, `read_file` |
| Sections 10.3 and 10.4 of the paper: `beta > 0`, `Sigma > Theta_0 > 0`, `cap > 0`, `cap + Theta_0 <= Sigma`, `f_z, d_z, o_z, w_z > 0`, `0 <= a_z <= o_z cap`, `root_z >= 0`, `kappa_z <= o_z <= 1` | `check_z` |
| (50), (51): `l >= 0`, `0 < o_t <= 1`, `o_t (Theta_0 + 2 beta) >= beta`, `0 < delta < rho`, `h_0 < 1` | `loss` (for `mid` and twice for Lemma 28) |
| Lemma 27: `p, lambda > 0`, `mu >= 0`, `lambda + l <= 1`, `g <= 1`; (55) | `numbers_27`; (55) holds because the largest numbers (`mid`) or 0 are taken, and `lambda_z > 0` by (c) |
| 27(1) / 27(2) / 27(3) | `active_27`; on `E_0` `rest_27` |
| 27(4) | `mid`: `loss`, `active_27`; elsewhere `delta = l = 0` and `rho = 0` by the choice of `m` |
| 27(5) | `five_mid`, `five_plain` (`high`, `left`), `five_right`, `finish`; at `a*` `prove_tight` |
| Lemma 28: `Ph > 0`, `0 < nu < 1`, `0 <= l_i <= 1`, `p_i > 0`, and 28(1) | `numbers_28`, `loss` |
| 28(2) and 28(3) / 28(4) | `active_28` / `rest_28` |
| singletons, all classes, all cells, all regions, all families | `check_part`, `tasks_of`, `verify` |
| Lemma 31(b) | `check_fit` |

`verify` returns only if every task came back without a failure, so `VERIFIED` and exit code 0 mean that every condition is proved. A refusal ends with `REJECTED` and exit code 1; wrong options end with exit code 2.

## 8. What the program demands beyond the paper

27(1) also on `mid`, and the two conditions of 28(2) with a prime, `P~_z >= p_1 + nu Ph` and `N~_z >= p_2 + (1-nu) Nh`. Each region except `zero` has at least two nodes; no repeated entry. The strict inequalities are proved on the closed cells, so also at `z = 0`, `z = 1` and `b = 1`, and at `b_1` both criteria are proved.

The program can also refuse a file for which Lemma 31 is true. On the cells at `(a*, a*)` it proves only the sufficient condition `Q >= 0` of Section 5; if that is false at a corner of a box, the message says `fails`, although 27(5) may hold. A class whose node after `a*` is 1 is always refused, because the lower bound of the root is 0 there. A weak inequality with an exact zero at a point inside a cell is in general refused too, by the rounding at a corner or after 80 halvings.

## 9. Results and tests

**Run.** `python verify_five_pairs_second.py five_pairs.json --jobs 2`: `VERIFIED`, exit code 0, 55 s (108 s with one process; Python 3.12 and 3.14 give the same numbers).

* File: 169,823 bytes, SHA-256 `0f19fdeecb1de687e0ae87cff54ccae433dedcafea929f40a38781984d71cb9c`.
* (b): 237,336 sets of five of 29 intervals. (a): 275,835 conditions on cells, 277,557 pieces. The number of conditions of each family is the one counted from the file alone, so no cell is left out.

**Tests.** They are no part of the proof, and the test programs are not in the package. Those that decide whether a condition is true evaluate it as it stands in the proof and share no code with the program. After the tests only names and texts of the program were changed, to the numbers of the paper.

| test | result |
|---|---|
| polynomials of the program against condition times multiplier, 50 digits | 78,822 comparisons, relative difference at most 1.2e-52 |
| `prove`, `prove_tight`, bounds of the roots, on random inequalities with a known answer | 1,000 + 600 + 400, no wrong answer |
| copies with one number changed, every kind of number, both signs | 350: 84 true and accepted, 266 false and refused |
| the largest accepted change `A` of 80 numbers of (a) | the statement is true at `A` and false at `A + 1` (one unit of the file), for all 80; in one case (f28) the two least values are +2.1e-13 and -3.3e-14 (50 digits) |
| (b): largest change of `sigma` and of a `cap`; ends and `from` moved by one unit | 126 + 498 copies, `check_fit` always agrees with the definition of "fit" |
| copies with another structure or form | 151: 27 true and accepted, 54 false and refused, 70 not of the form of Section 10.8 of the paper and refused |
| whole program from the command line | 13 runs, last line and exit code right |
| the conclusion itself: least eigenvalue of `K_b`, minimised over `W`, `b` and five parameters that fit, with 0 to 2 singletons, from (40), (41) and the numbers of the file only | 318 minimisations, none negative, least value 2.1e-9 next to `a*`. As a control the same search for `b < z_1`, where nothing is claimed, finds -4.4e-3 at `b = 0.6335` for Alice's parameters in the strategy of dimension twelve |

So no copy was accepted for which Lemma 31 is false, and none was refused for which it is true.

**What rests on other grounds.** Sections 10.1 to 10.7 of the paper; the integers, `json` and `multiprocessing` of CPython; the machine.
