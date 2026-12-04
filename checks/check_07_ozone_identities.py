"""Check 07 - the explicit identities of Section 11 (ozone groups).

Every displayed relation, normal element and conjugation of Section 11 is
tested in the PBW normal form over F_P at random admissible parameters (the
statements are identities in the parameters, so random points over large
primes test them; see README), and the central elements used for the upper
bounds are tested at PI parameters (roots of unity of the stated orders).

Conventions: for a normal element n, its conjugation Ad_n is determined by
n v = Ad_n(v) n; "(a, b)" is a I_{V_x} + b I_{V_y}; matrices are in the row
convention of the paper.
"""

from __future__ import annotations

import sys

from math import gcd

import numpy as np

from _common import Report, parse_args, rng_for, selected_families

from zz14641 import quadratic
from zz14641.algebra import PBWAlgebra, gens_el
from zz14641.bigraded import BigradedFp
from zz14641.coeffs import FpCoeffs
from zz14641.families import FAMILIES, f, g, h, p, q
from zz14641.fields import LARGE_PRIMES, PrimeField


def lcm3(a, b, c):
    l = a * b // gcd(a, b)
    return l * c // gcd(l, c)


class Ctx:
    def __init__(self, name, pt, F):
        self.F, self.P = F, F.P
        self.fam = FAMILIES[name]
        self.pt = pt
        self.A = PBWAlgebra(self.fam, FpCoeffs(F.P, pt))
        self.bg = BigradedFp(self.A)
        self.x1, self.x2, self.y1, self.y2 = gens_el(self.A)

    def inv(self, a):
        return self.F.inv(a % self.P)

    def conj(self, el):
        return self.bg.conjugation_of(self.bg.to_vec(el.d))

    def conj_is(self, el, alpha, beta):
        res = self.conj(el)
        if res is None:
            return False
        P = self.P
        return (np.array_equal(res[0] % P, np.asarray(alpha, dtype=object).astype(np.int64) % P)
                and np.array_equal(res[1] % P, np.asarray(beta, dtype=object).astype(np.int64) % P))

    def scalar(self, a, b):
        return [[a % self.P, 0], [0, a % self.P]], [[b % self.P, 0], [0, b % self.P]]

    def central(self, el):
        return self.bg.is_central(self.bg.to_vec(el.d))


def uv_matrix(c, a, sgn, P):
    """Matrix (row convention) of u+ -> a u+, u- -> sgn*a u-, with
    u+- = z1 +- z2, in the basis z1, z2."""
    half = pow(2, P - 2, P)
    return [[a * half * (1 + sgn) % P, a * half * (1 - sgn) % P],
            [a * half * (1 - sgn) % P, a * half * (1 + sgn) % P]]


# ------------------------------------------------------------------ families

def fam_S(rep, F, rng, pi_orders):
    P = F.P
    c = Ctx("S", FAMILIES["S"].fp_point(F, rng), F)
    hv = c.pt[h]
    eps, zeta = 2 * hv % P, 4 * hv * hv % P
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    up, um, vp, vm = x1 + x2, x1 - x2, y1 + y2, y1 - y2
    ok = (up**2 == um**2 and vp**2 == vm**2 and vp * up == eps * (up * vp)
          and vp * um == (-eps) * (um * vp) and vm * up == (-eps) * (up * vm)
          and vm * um == (-eps) * (um * vm))
    rep.check("S: presentation (11.2) in the basis u+-, v+-", ok)
    zi = c.inv(zeta)
    table = [(x1**2 + x2**2, (1, 1, zi, 1)), (x1**2 - x2**2, (1, 1, -zi, -1)),
             (x1 * x2, (-1, 1, -zi, -1)), (y1**2 + y2**2, (zeta, 1, 1, 1)),
             (y1**2 - y2**2, (-zeta, -1, 1, 1)), (y1 * y2, (-zeta, -1, -1, 1))]
    ok = all(c.conj_is(el, uv_matrix(c, a % P, al, P), uv_matrix(c, b % P, be, P))
             for el, (a, al, b, be) in table)
    rep.check("S: Prop 11.11, the six normal elements w,M,N (x and y) and their characters", ok)
    for n in pi_orders:
        z = F.root_of_unity(n)
        hh = F.sqrt(z) * F.inv(2) % P            # 4h^2 = zeta of order n
        cc = Ctx("S", {h: hh}, F)
        x1, x2, y1, y2 = cc.x1, cc.x2, cc.y1, cc.y2
        wx, wy = x1**2 + x2**2, y1**2 + y2**2
        ok = cc.central(wx**n) and cc.central(wy**n)
        if n % 2 == 0:
            z_ = wx**(n // 2) * (y1 * y2) * (y1**2 - y2**2) * wy**(n - 2)
            ok &= cc.central(z_)
        rep.check(f"S: Prop 11.11, the central elements of the proof (ord 4h^2 = {n})", ok)


def fam_Q(rep, F, rng, pi_orders):
    P = F.P
    c = Ctx("Q", FAMILIES["Q"].fp_point(F, rng), F)
    hv = c.pt[h]
    hi = c.inv(hv)
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    w, M, N = y1**2 + y2**2, y1**2 - y2**2, y1 * y2
    h2 = hv * hv % P
    ok = all(w * xs == h2 * (xs * w) and N * xs == h2 * (xs * N) for xs in (x1, x2))
    ok &= M * x1 == (-h2) * (x1 * M) and M * x2 == h2 * (x2 * M) + h2 * (x1 * (2 * w - 4 * N))
    rep.check("Q: identities (11.5)", ok)
    ok = c.conj_is(x1, [[1, 0], [0, P - 1]], [[0, -hi], [hi, 0]])
    ok &= c.conj_is(w, *c.scalar(h2, 1)) and c.conj_is(N, *c.scalar(h2, -1))
    Om = x1 * (w - 2 * N) + x2 * M
    ok &= c.conj_is(Om, *c.scalar(h2, hi))
    rep.check("Q: Prop 11.12, conjugations by x1, w, N and Omega", ok)
    for l in pi_orders:
        hh = F.root_of_unity(l)
        cc = Ctx("Q", {h: hh}, F)
        x1, x2, y1, y2 = cc.x1, cc.x2, cc.y1, cc.y2
        w, M, N = y1**2 + y2**2, y1**2 - y2**2, y1 * y2
        Om = x1 * (w - 2 * N) + x2 * M
        n = F.order(hh * hh % P)
        ok = cc.central(w**n)
        ok &= cc.central(Om**l) if l % 2 else cc.central(Om**n * w**(n - 1) * N)
        rep.check(f"Q: Prop 11.12, the central elements of the proof (ord h = {l})", ok)


def fam_R(rep, F, rng, pi_orders):
    P = F.P
    c = Ctx("R", FAMILIES["R"].fp_point(F, rng), F)
    hv = c.pt[h]
    hi = c.inv(hv)
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    Om = x1 * (y1 + y2) + x2 * (y1 - y2)
    Th = x2 * y1 + x1 * y2
    wx = x1**2 + x2**2
    ok = c.conj_is(Om, *c.scalar(hv, hi)) and c.conj_is(Th, [[0, hv], [-hv, 0]], [[0, -hi], [hi, 0]])
    ok &= c.conj_is(wx, *c.scalar(1, hi * hi))
    rep.check("R: Prop 11.13(i), conjugations by Omega, Theta_R, w_x", ok)
    for l in pi_orders:
        hh = F.root_of_unity(l)
        cc = Ctx("R", {h: hh}, F)
        x1, x2, y1, y2 = cc.x1, cc.x2, cc.y1, cc.y2
        Om = x1 * (y1 + y2) + x2 * (y1 - y2)
        Th = x2 * y1 + x1 * y2
        n = F.order(hh * hh % P)
        ok = cc.central((x1**2 + x2**2)**n)
        ok &= cc.central(Om**l) if l % 2 else cc.central(Om**n * Th**2 * Om**(2 * n - 2))
        rep.check(f"R: Prop 11.13(i), the central elements of the proof (ord h = {l})", ok)


def fam_V(rep, F, rng, pi_orders):
    P = F.P
    c = Ctx("V", FAMILIES["V"].fp_point(F, rng), F)
    hv = c.pt[h]
    hi, h2 = c.inv(hv), hv * hv % P
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    w, N = y1**2 + y2**2, y1 * y2
    Th = x1 * (y1**2 - y2**2) - x2 * (y1**2 + y1 * y2)
    ok = c.conj_is(x2, *c.scalar(1, hi)) and c.conj_is(w, *c.scalar(h2, 1)) and c.conj_is(N, *c.scalar(h2, -1))
    ok &= c.conj_is(Th, [[-h2, h2], [0, h2]], [[0, -hi], [hi, 0]])
    rep.check("V: Prop 11.13(ii), conjugations by x2, w, N, Theta_V", ok)
    for l in pi_orders:
        hh = F.root_of_unity(l)
        cc = Ctx("V", {h: hh}, F)
        x1, x2, y1, y2 = cc.x1, cc.x2, cc.y1, cc.y2
        w, N = y1**2 + y2**2, y1 * y2
        n = F.order(hh * hh % P)
        ok = cc.central(w**n)
        ok &= cc.central(x2**l) if l % 2 else cc.central(x2**n * N * w**(n - 1))
        rep.check(f"V: Prop 11.13(ii), the central elements of the proof (ord h = {l})", ok)


def e_elements(c):
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    W, Fx, N = x1**2 + x2**2, x1**2 - x2**2, x1 * x2
    Pp, Pm = W + 2 * N, W - 2 * N
    f2, f3, f4 = y1**4 + y2**4, y1**4 - y2**4, (y1 * y2)**2
    Om = Pp * y2**2 + Pm * y1**2
    return dict(F=Fx, Pp=Pp, Pm=Pm, f2=f2, f3=f3, f4=f4, Om=Om, f1=Fx, f6=Om)


def fam_E(rep, F, rng, pi_orders):
    P = F.P
    c = Ctx("E", FAMILIES["E"].fp_point(F, rng), F)
    hv, pv = c.pt[h], c.pt[p]
    s = 2 * hv * hv % P
    si = c.inv(s)
    e = e_elements(c)
    y1, y2 = c.y1, c.y2
    ok = (y1 * e["F"] == (-s) * (e["F"] * y1) and y2 * e["F"] == (-s) * (e["F"] * y2)
          and y1 * e["Pp"] == s * (e["Pp"] * y1) and y1 * e["Pm"] == (-s) * (e["Pm"] * y1)
          and y2 * e["Pp"] == (-s) * (e["Pp"] * y2) and y2 * e["Pm"] == s * (e["Pm"] * y2))
    rep.check("E: identities (11.9)", ok)
    ok = (c.conj_is(e["F"], *c.scalar(1, -si)) and c.conj_is(e["f2"], *c.scalar(s * s, 1))
          and c.conj_is(e["f3"], *c.scalar(-s * s, 1)) and c.conj_is(e["f4"], *c.scalar(s * s, -1))
          and c.conj_is(e["Om"], *c.scalar(s, -si))
          and c.conj_is(y1 * y2, [[0, -s * pv], [s * pv, 0]], [[pv, 0], [0, c.inv(pv)]]))
    rep.check("E: Prop 11.14, the normal elements and their conjugations (c by y1y2)", ok)
    for k in pi_orders:
        sv = F.root_of_unity(k)
        pv = c.pt[p]
        hh = F.sqrt(sv * F.inv(2) % P)
        if hh is None:
            continue
        cc = Ctx("E", {h: hh, p: pv}, F)
        e = e_elements(cc)
        f1, f2, f3, f4, f6 = e["f1"], e["f2"], e["f3"], e["f4"], e["f6"]
        if k % 2:
            els = [f1**(2 * k), f2**k, f1**k * f6**k, f1**k * f4 * f2**(k - 1)]
        else:
            els = [f1**k, f2**(k // 2)]
            if (k // 2) % 2:
                els += [f1**(k // 2), f6**(k // 2) * f3 * f2**(k // 2 - 1)]
            else:
                els += [f1**(k // 2) * f4 * f2**(k // 2 - 1), f6**(k // 2) * f3 * f4 * f2**(k - 2)]
        rep.check(f"E: Prop 11.14, the central elements of the proof (ord 2h^2 = {k})",
                  all(cc.central(z) for z in els))


def opposite_swap_iso(src, tgt, pt_src, pt_tgt, P):
    """Is x_s -> y_s, y_i -> x_i an isomorphism B(src)^op -> B(tgt)?"""
    from zz14641.fields import rank_mod
    R1 = quadratic.relation_matrix_fp(FAMILIES[src], pt_src, P)
    R2 = quadratic.relation_matrix_fp(FAMILIES[tgt], pt_tgt, P)
    perm = [2, 3, 0, 1]
    R1op = np.zeros_like(R1)
    for r in range(6):
        for a in range(4):
            for b in range(4):
                R1op[r, 4 * perm[b] + perm[a]] = R1[r, 4 * a + b]     # reverse, swap letters
    return rank_mod(np.vstack([R2, R1op]) % P, P) == 6


def fam_T(rep, F, rng, pi_orders):
    P = F.P
    c = Ctx("T", FAMILIES["T"].fp_point(F, rng), F)
    hv = c.pt[h]
    eps, zeta = 2 * hv % P, 4 * hv * hv % P
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    up, um, vp, vm = x1 + x2, x1 - x2, y1 + y2, y1 - y2
    ok = (vp * up == eps * (up * vp) and vm * up == (-eps) * (up * vm)
          and vp * um == (-eps) * (um * vm) and vm * um == (-eps) * (um * vp))
    rep.check("T: relations (11.10) in the basis u+-, v+-", ok)
    W, G = x1**2 + x2**2, x1**4 - 6 * (x1**2 * x2**2) + x2**4
    w, Ny, My = y1**2 + y2**2, y1 * y2, y1**2 - y2**2
    zi = c.inv(zeta)
    ok = (c.conj_is(W, *c.scalar(1, zi)) and c.conj_is(G, *c.scalar(1, -zi * zi))
          and c.conj_is(w, *c.scalar(zeta, 1)) and c.conj_is(Ny, *c.scalar(-zeta, -1))
          and c.conj_is(My, uv_matrix(c, (-zeta) % P, -1, P), [[1, 0], [0, 1]]))
    rep.check("T: Prop 11.15, normal elements W, G, w, N_y and the conjugation c by M_y", ok)
    for k in pi_orders:
        z = F.root_of_unity(k)
        hh = F.sqrt(z) * F.inv(2) % P
        cc = Ctx("T", {h: hh}, F)
        x1, x2, y1, y2 = cc.x1, cc.x2, cc.y1, cc.y2
        W, G = x1**2 + x2**2, x1**4 - 6 * (x1**2 * x2**2) + x2**4
        w, Ny = y1**2 + y2**2, y1 * y2
        if k % 2:
            els = [W**k, w**k]
        elif k == 2:
            els = [W * G, W**2, W * Ny]
        else:
            els = [W**(k // 2 - 2) * G, W**(k // 2) * Ny * w**(k // 2 - 1)]
        rep.check(f"T: Prop 11.15, the central elements of the proof (ord 4h^2 = {k})",
                  all(cc.central(z_) for z_ in els))


def fam_F(rep, F, rng, pi_orders):
    P = F.P
    c = Ctx("F", FAMILIES["F"].fp_point(F, rng), F)
    hv, pv = c.pt[h], c.pt[p]
    s = 2 * hv * hv % P
    sig = pv * s % P
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    W = x1**2 + x2**2
    ok = (y1**2 * x1 == (-s) * (x2 * y2**2) and y1**2 * x2 == s * (x1 * y2**2)
          and y2**2 * x1 == s * (x2 * y1**2) and y2**2 * x2 == (-s) * (x1 * y1**2))
    ok &= all(yj * (x1 * x2) == (-sig) * (x1 * x2 * yj) and yj * W == (-sig) * (W * yj) for yj in (y1, y2))
    rep.check("F: identities (11.11)", ok)
    hs = s * F.inv(2) % P
    pp, pm = (pv + 1) % P, (pv - 1) % P
    ok = (y1 * y2 * x1 == hs * (pp * (x1 * y1**2) + pm * (x2 * y1**2) - 2 * pv * (x1 * y1 * y2)
                                + pp * (x1 * y2**2) - pm * (x2 * y2**2)))
    ok &= (y1 * y2 * x2 == hs * (pm * (x1 * y1**2) - pp * (x2 * y1**2) - 2 * pv * (x2 * y1 * y2)
                                 - pm * (x1 * y2**2) - pp * (x2 * y2**2)))
    ok &= (y1 * x1**2 == hs * ((-pm) * (x1**2 * y1) - pp * (x2**2 * y1) + pm * (x1**2 * y2)
                               + 2 * pp * (x1 * x2 * y2) + pm * (x2**2 * y2)))
    ok &= (y2 * x1**2 == hs * (pp * (x1**2 * y1) + pp * (x2**2 * y1) + 2 * pm * (x1 * x2 * y1)
                               - pp * (x1**2 * y2) - pm * (x2**2 * y2)))
    ok &= all(yj * x2**2 == (-sig) * (W * yj) - yj * x1**2 for yj in (y1, y2))
    rep.check("F: the displayed products y1y2x_s, y_j x1^2, y_j x2^2", ok)
    sigi = c.inv(sig)
    Om = x1**2 * (y1**2 + y2**2 - (1 + pv) * (y1 * y2)) + x2**2 * (y1**2 + y2**2 + (1 + pv) * (y1 * y2)) \
        + 2 * pv * (x1 * x2 * (y1**2 - y2**2))
    table = [(x1 * x2, (-1, -sigi)), (W, (1, -sigi)), ((y1 * y2)**2, (-sig * sig, -1)),
             (y1**4 - y2**4, (-sig * sig, 1)), (y1**4 + y2**4, (sig * sig, 1)), (Om, (-sig, -sigi))]
    rep.check("F: Prop 11.16, the normal elements f1..f6 and their conjugations",
              all(c.conj_is(el, *c.scalar(a, b)) for el, (a, b) in table))
    for k in pi_orders:
        sg = F.root_of_unity(k)
        s_ = sg * F.inv(pv) % P
        hh = F.sqrt(s_ * F.inv(2) % P)
        if hh is None:
            continue
        cc = Ctx("F", {h: hh, p: pv}, F)
        x1, x2, y1, y2 = cc.x1, cc.x2, cc.y1, cc.y2
        f1, f2, f3, f5 = x1 * x2, x1**2 + x2**2, (y1 * y2)**2, y1**4 + y2**4
        f6 = x1**2 * (y1**2 + y2**2 - (1 + pv) * (y1 * y2)) + x2**2 * (y1**2 + y2**2 + (1 + pv) * (y1 * y2)) \
            + 2 * pv * (x1 * x2 * (y1**2 - y2**2))
        if k % 2:
            els = [f2**(2 * k), f5**k, f1**k * f6**k, f6**k * f3 * f5**(k - 1)]
        elif k % 4 == 2:
            els = [f2**(k // 2), f6**(k // 2)]
        else:
            els = [f1**(k // 2) * f3 * f5**(k // 4 - 1), f6**(k // 2) * f1 * f2**(k // 2 - 1)]
        rep.check(f"F: Prop 11.16, the central elements of the proof (ord sigma = {k})",
                  all(cc.central(z) for z in els))


def fam_I(rep, F, rng):
    P = F.P
    c = Ctx("I", FAMILIES["I"].fp_point(F, rng), F)
    hv, qv = c.pt[h], c.pt[q]
    s = 2 * hv * hv % P
    qs = qv * s % P
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    ok = (y1 * x1**2 == (-s) * (x2**2 * y2) and y1 * x2**2 == s * (x1**2 * y2)
          and y2 * x1**2 == s * (x2**2 * y1) and y2 * x2**2 == (-s) * (x1**2 * y1))
    ok &= all(y1 * y2 * xs == (-qs) * (xs * y1 * y2) and (y1**2 + y2**2) * xs == (-qs) * (xs * (y1**2 + y2**2))
              for xs in (x1, x2))
    hs = s * F.inv(2) % P
    qp, qm = (qv + 1) % P, (qv - 1) % P
    ok &= y1**2 * x1 == (-hs) * (qp * (x1 * y1**2) + qp * (x2 * y1**2) + 2 * qm * (x2 * y1 * y2)
                                 + qm * (x1 * y2**2) + qp * (x2 * y2**2))
    ok &= y1**2 * x2 == (-hs) * (qm * (x1 * y1**2) + qm * (x2 * y1**2) + 2 * qp * (x1 * y1 * y2)
                                 + qm * (x1 * y2**2) + qp * (x2 * y2**2))
    ok &= y1 * x1 * x2 == hs * ((-qp) * (x1**2 * y1) - qp * (x2**2 * y1) - 2 * qv * (x1 * x2 * y1)
                                - qm * (x1**2 * y2) + qm * (x2**2 * y2))
    ok &= y2 * x1 * x2 == hs * ((-qm) * (x1**2 * y1) + qm * (x2**2 * y1) + qp * (x1**2 * y2)
                                - 2 * qv * (x1 * x2 * y2) + qp * (x2**2 * y2))
    ok &= all(y2**2 * xs == (-qs) * (xs * (y1**2 + y2**2)) - y1**2 * xs for xs in (x1, x2))
    rep.check("I: the identities listed after (11.11)", ok)
    sig = c.inv(qs)
    sigi = qs
    Om = x1**2 * (y1**2 + y2**2 - 2 * qv * (y1 * y2)) + x2**2 * (y1**2 + y2**2 + 2 * qv * (y1 * y2)) \
        + (1 + qv) * (x1 * x2 * (y1**2 - y2**2))
    table = [(y1 * y2, (-sigi, -1)), (y1**2 + y2**2, (-sigi, 1)), ((x1 * x2)**2, (-1, -sig * sig)),
             (x1**4 - x2**4, (1, -sig * sig)), (x1**4 + x2**4, (1, sig * sig)), (Om, (-sigi, -sig))]
    rep.check("I: Prop 11.16, the six normal elements (conjugations of F with a, b exchanged)",
              all(c.conj_is(el, *c.scalar(a, b)) for el, (a, b) in table))


def fam_C(rep, F, rng):
    P = F.P
    c = Ctx("C", FAMILIES["C"].fp_point(F, rng), F)
    hv, pv = c.pt[h], c.pt[p]
    h0 = (2 * pv + 1) * F.inv(3) % P
    lam = hv * F.inv(h0) % P
    li = c.inv(lam)
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    U, V, W = y1**2 * y2**3, y1**3 * y2**2, y1**4 * y2
    bx, by, n = x1**3 - x2**3, y1**3 - y2**3, y1**2 * y2
    z = x1**2 * (pv * U + pv * V + W) + x1 * x2 * (U - 2 * V - 2 * pv * pv * W) + x2**2 * (pv * U - 2 * pv * V + W)
    l3 = pow(lam, 3, P)
    table = [(by, (l3, 1)), (bx, (1, pow(li, 3, P))), (n, (pv * pv * l3, pv)), (z, (pow(lam, 5, P), li * li))]
    rep.check("C: table (11.12), commutation scalars of b_y, b_x, n, z",
              all(c.conj_is(el, *c.scalar(a, b)) for el, (a, b) in table))
    a_ = x1 * y1 * (x1 * y2)
    b_ = x1 * y2 * (x1 * y1)
    ok = a_ == hv * ((-1) * (x1**2 * y1 * y2) + pv * pv * (x1 * x2 * y1 * y2) + x1**2 * y2**2
                     - pv * (x1 * x2 * y2**2))
    ok &= b_ == hv * ((-pv) * (x1**2 * y1**2) - 2 * pv * pv * (x1 * x2 * y1**2) + pv * pv * (x1**2 * y1 * y2)
                      - pv * pv * (x1 * x2 * y1 * y2))
    rep.check("C: Cor 11.18, the products x1y1*x1y2 and x1y2*x1y1", ok)


def fam_DG(rep, F, rng):
    P = F.P
    for name in ("D", "G"):
        c = Ctx(name, FAMILIES[name].fp_point(F, rng), F)
        hv, pv = c.pt[h], c.pt[p]
        hi, pi2 = c.inv(hv), c.inv(pv * pv)
        x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
        if name == "D":
            X2 = x2
            ok = y1 * x1 == (-hv * pv) * (x1 * y1) and y2 * x1 == (hv * pv) * (x1 * y2)
            sig = (P - 1, -hi * pi2, hi)
            dl = (pi2 * (x1 * y2), (-1) * (x1 * y1))
        else:
            fv = c.pt[f]
            X2 = x2 + c.inv(pv - 1) * x1
            ok = y1 * x1 == (hv * pv) * (x1 * y1) and y2 * x1 == (hv * pv) * (x1 * y2)
            sig = (1, hi * pi2, hi)
            dl = ((-pi2) * (x1 * y2), (-fv) * (x1 * y1))
        ok &= y2 * y1 == pv * (y1 * y2)
        ok &= X2 * x1 == sig[0] * (x1 * X2)
        ok &= X2 * y1 == sig[1] * (y1 * X2) + dl[0]
        ok &= X2 * y2 == sig[2] * (y2 * X2) + dl[1]
        rep.check(f"{name}: (11.13), B = S[X2; sigma, delta] with the stated sigma and delta", ok)


def fam_M(rep, F, rng):
    P = F.P
    fam = FAMILIES["M"]
    i_ = F.sqrt(P - 1)
    for _ in range(100):
        pt = fam.fp_point(F, rng)
        r = F.sqrt(pt[f])
        if r:
            break
    c = Ctx("M", pt, F)
    hv = pt[h]
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    ir = i_ * c.inv(r) % P
    up, um, vp, vm = x1 + ir * x2, x1 - ir * x2, y1 + i_ * y2, y1 - i_ * y2
    r1, r2 = hv * (1 + r) % P, hv * (1 - r) % P
    kap = r1 * r2 % P
    ok = up**2 == um**2 and vp**2 == vm**2
    ok &= vp * up == (i_ * r1) * (um * vm) and vp * um == (i_ * r2) * (up * vm)
    ok &= vm * up == (-i_ * r2) * (um * vp) and vm * um == (-i_ * r1) * (up * vp)
    rep.check("M: relations (11.16) in the basis u+-, v+-", ok)
    U, V = up**2, vp**2
    px, pxp, py, pyp = up * um, um * up, vp * vm, vm * vp
    ok = all(v * U == kap * (U * v) for v in (vp, vm)) and all(V * u == (-kap) * (u * V) for u in (up, um))
    ok &= vp * px == (r1 * r1) * (pxp * vp) and py * up == (r2 * r2) * (up * pyp)
    ok &= pyp * up == (r1 * r1) * (up * py) and pyp * um == (r2 * r2) * (um * py)
    rep.check("M: identities (11.17)", ok)


def fam_NPWZ(rep, F, rng):
    P = F.P
    i_ = F.sqrt(P - 1)
    for name in ("P", "Z", "N", "W"):
        fam = FAMILIES[name]
        for _ in range(100):
            pt = fam.fp_point(F, rng)
            r = F.sqrt(pt[f])
            if r:
                break
        c = Ctx(name, pt, F)
        x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
        if name == "P":
            hv = pt[h]
            ap, am, bp, bm = x1 + r * x2, x1 - r * x2, y1, y2
            c1, c2 = hv * (1 + r) % P, hv * (1 - r) % P
            ok = (bp * ap == c1 * (ap * bm) and bp * am == c2 * (am * bm)
                  and bm * ap == c2 * (ap * bp) and bm * am == c1 * (am * bp))
        elif name == "Z":
            hv = pt[h]
            ir = i_ * c.inv(r) % P
            ap, am, bp, bm = x1 + x2, x1 - x2, y1 + ir * y2, y1 - ir * y2
            s1, s2 = hv * (1 + i_ * r) % P, hv * (1 - i_ * r) % P
            ok = (bp * ap == s1 * (ap * bm) and bp * am == s2 * (am * bm)
                  and bm * ap == s2 * (ap * bp) and bm * am == s1 * (am * bp))
        elif name == "N":
            al, be = (pt[f] - pt[g]) % P, (pt[f] + pt[g]) % P
            ap, am, bp, bm = y1 + y2, y1 - y2, x1, x2
            ok = (ap * bp == al * (bm * ap) and ap * bm == be * (bp * ap)
                  and am * bp == (-be) * (bm * am) and am * bm == (-al) * (bp * am))
        else:
            hv = pt[h]
            ap, am, bp, bm = y1 + y2, y1 - y2, x1 + i_ * r * x2, x1 - i_ * r * x2
            s1, s2 = hv * (1 + i_ * r) % P, hv * (1 - i_ * r) % P
            ok = (ap * bp == s1 * (bm * ap) and ap * bm == s2 * (bp * ap)
                  and am * bp == (-s2) * (bm * am) and am * bm == (-s1) * (bp * am))
        ok &= ap**2 == am**2
        rep.check(f"{name}: relations (11.19) in the bases a+-, b+-", ok)


def fam_O(rep, F, rng):
    P = F.P
    i_ = F.sqrt(P - 1)
    fam = FAMILIES["O"]
    for _ in range(100):
        pt = fam.fp_point(F, rng)
        r = F.sqrt(pt[f])
        if r:
            break
    c = Ctx("O", pt, F)
    hv = pt[h]
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    up, um, vp, vm = x1 + i_ * r * x2, x1 - i_ * r * x2, y1 + i_ * y2, y1 - i_ * y2
    r1, r2 = hv * (1 + r) % P, hv * (1 - r) % P
    ok = up**2 == um**2 and vp**2 == vm**2
    ok &= vp * up == r2 * (um * vm) and vp * um == r1 * (up * vm)
    ok &= vm * up == r1 * (um * vp) and vm * um == r2 * (up * vp)
    rep.check("O: relations (11.20) in the basis u+-, v+-", ok)



def centrality_grid(A, gens, ranges, claim, rng, P, nsample=12):
    """Commutation scalars of Laurent monomials form a bicharacter.  Compute the
    matrix Q[i][j] (u_i u_j = Q[i][j] u_j u_i) exactly, check on random monomials
    that comm(prod u_i^w_i, u_j) = prod Q[i][j]^w_i, and compare the centrality
    criterion ``claim`` with the bicharacter on the whole grid ``ranges``."""
    import itertools
    k = len(gens)
    Q = [[A.comm_scalar(u, v) for v in gens] for u in gens]

    def bichar(w, j):
        out = 1
        for i in range(k):
            out = out * pow(Q[i][j], w[i] % (P - 1), P) % P
        return out
    ok = True
    for _ in range(nsample):
        w = [rng.randint(-5, 5) for _ in range(k)]
        mon = A.one()
        for i in range(k):
            mon = mon * gens[i] ** w[i]
        ok &= all(A.comm_scalar(mon, gens[j]) == bichar(w, j) for j in range(k))
    for w in itertools.product(*ranges):
        central = all(bichar(w, j) == 1 for j in range(k))
        ok &= central == claim(*w)
    return ok


def fam_B(rep, F, rng, pi_orders):
    """Proof of Prop 11.29.  Polynomial identities in the PBW normal form, and
    the identities with inverses (theta = x1^-1 x2, phi = y1^-1 y2) exactly in
    the group of Laurent monomials (zz14641.laurent)."""
    from zz14641.laurent import MonomialAlgebra
    P = F.P
    pt = FAMILIES["B"].fp_point(F, rng)
    c = Ctx("B", pt, F)
    hv, pv = pt[h], pt[p]
    h2 = hv * hv % P
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    X, Y = x1**2, y1**2
    ok = all(Y * xs == h2 * (xs * y2**2) and y2**2 * xs == (-h2) * (xs * Y) for xs in (x1, x2))
    rep.check("B: proof of Prop 11.29, x_s^-1 Y x_s = h^2 y2^2 and x_s^-1 y2^2 x_s = -h^2 Y", ok)
    ok = all(yj * X == (-h2) * (x2**2 * yj) and yj * x2**2 == h2 * (X * yj) for yj in (y1, y2))
    rep.check("B: proof of Prop 11.29, y_j X y_j^-1 = -h^2 x2^2 and y_j x2^2 y_j^-1 = h^2 X", ok)
    A = MonomialAlgebra(FAMILIES["B"], pt, P)
    u1, u2, v1, v2 = A.gens()
    Xm, Ym = u1 * u1, v1 * v1
    th, ph = u1.inv() * u2, v1.inv() * v2
    pi_ = F.inv(pv)
    ok = (A.conj(u1, th) == pi_ * th and A.conj(v1, ph) == pi_ * ph
          and A.conj(u1, ph) == -ph.inv() and A.conj(v1, th) == -th.inv())
    ok &= u1.inv() * v1 * u1 == hv * (th * v2) and u1.inv() * v2 * u1 == (-hv) * (th * v1)
    rep.check("B: proof of Prop 11.29, x1 theta x1^-1 = p^-1 theta, y1 phi y1^-1 = p^-1 phi, "
              "x1 phi x1^-1 = -phi^-1, y1 theta y1^-1 = -theta^-1, x1^-1 y_j x1 = +-h theta y_(3-j)", ok)
    cs = A.comm_scalar
    ok = (cs(th, Xm) == P - 1 and cs(ph, Ym) == P - 1 and cs(th, ph) == P - 1
          and cs(Ym, Xm) == (-pow(hv, 4, P)) % P and cs(th, Ym) == 1 and cs(ph, Xm) == 1)
    rep.check("B: proof of Prop 11.29, theta X = -X theta, phi Y = -Y phi, theta phi = -phi theta, "
              "YX = -h^4 XY, theta Y = Y theta, phi X = X phi (exact, Laurent monomials)", ok)
    for l in pi_orders:
        hh = F.root_of_unity(l)
        A = MonomialAlgebra(FAMILIES["B"], {p: pv, h: hh}, P)
        u1, u2, v1, v2 = A.gens()
        Xm, Ym, th, ph = u1 * u1, v1 * v1, u1.inv() * u2, v1.inv() * v2
        n4 = F.order(pow(hh, 4, P))
        claim = lambda a, b, cc, d: (pow(hh, 4 * a % (P - 1), P) == 1 and pow(hh, 4 * cc % (P - 1), P) == 1
                                     and (b - cc) % 2 == 0 and (d - a) % 2 == 0)
        R4 = range(-2 * n4, 2 * n4 + 1)
        ok = centrality_grid(A, [Xm, th, Ym, ph], (R4, range(-3, 4), R4, range(-3, 4)), claim, rng, P)
        th2, ph2 = th * th, ph * ph
        ok &= (A.conj(u1, th2) == -th2 and A.conj(u1, ph2) == ph2.inv()
               and A.conj(v1, th2) == th2.inv() and A.conj(v1, ph2) == -ph2)
        rep.check(f"B: proof of Prop 11.29 (ord h = {l}), X^a theta^b Y^c phi^d is central in C iff "
                  f"h^4a = h^4c = 1, b = c, d = a mod 2; x1 acts on (theta^2, phi^2) by "
                  f"(-theta^2, phi^-2), y1 by (theta^-2, -phi^2)", ok)


def fam_N_f0(rep, F, rng, orders):
    """Remark 11.31(iii): N with f = 0, g != 0 (monomial relations)."""
    from zz14641.laurent import MonomialAlgebra
    P = F.P
    gv = F.random_nonzero(rng)
    A = MonomialAlgebra(FAMILIES["N"], {f: 0, g: gv}, P)
    x1, x2, y1, y2 = A.gens()
    Y, phi = y1 * y1, y1.inv() * y2
    cs = A.comm_scalar
    g2 = gv * gv % P
    ok = all(cs(phi, v) == 1 for v in (x1, x2, Y))
    ok &= all(cs(Y, xs) == (-g2) % P for xs in (x1, x2))
    ok &= (A.conj(y1, x1) == (-gv) * x2 and A.conj(y1, x2) == gv * x1 and A.conj(y1, phi) == -phi)
    # Ad_{y1}^-1 o (x2, -x1 | y1, -y2) multiplies x1, x2, Y, phi by -g^-1, -g^-1, 1, 1
    gi = F.inv(gv)
    img = {"x1": x2, "x2": -x1, "y1": y1, "y2": -y2}
    adinv = lambda v: y1.inv() * v * y1
    ok &= (adinv(img["x1"]) == (-gi) * x1 and adinv(img["x2"]) == (-gi) * x2
           and adinv(img["y1"] * img["y1"]) == Y and adinv(img["y1"].inv() * img["y2"]) == phi)
    # the classes (x1, x2 | y2, y1) and (x2, -x1 | y2, -y1) send phi^2 to phi^-2
    ok &= (y2.inv() * y1) ** 2 == (phi * phi).inv() and ((-y2).inv() * y1) ** 2 == (phi * phi).inv()
    rep.check("N(f=0): Remark 11.31(iii), phi commutes with x1, x2, Y; Y x_s = -g^2 x_s Y; y1 acts by "
              "x1 -> -g x2, x2 -> g x1, phi -> -phi; Ad(y1)^-1 o (x2,-x1|y1,-y2) = (-g^-1,-g^-1,1,1); "
              "the other two classes send phi^2 to phi^-2", ok)
    for n in orders:
        gg = F.root_of_unity(n)
        A = MonomialAlgebra(FAMILIES["N"], {f: 0, g: gg}, P)
        x1, x2, y1, y2 = A.gens()
        Y, phi = y1 * y1, y1.inv() * y2
        mg2 = (-gg * gg) % P
        e = lambda x, k: pow(x, k % (P - 1), P)
        claim = lambda a, b, c, d: (e(P - 1, a) == e(P - 1, b) == e(mg2, c) and e(mg2, a + b) == 1)
        Rn = range(-2 * n, 2 * n + 1)
        ok = centrality_grid(A, [x1, x2, Y, phi], (Rn, Rn, Rn, range(-2, 3)), claim, rng, P)
        rep.check(f"N(f=0): Remark 11.31(iii) (ord g = {n}), x1^a x2^b Y^c phi^d is central in C iff "
                  f"(-1)^a = (-1)^b = (-g^2)^c and (-g^2)^(a+b) = 1", ok)


def fam_KL_laurent(rep, F, rng, pi_orders):
    """Proof of Prop 11.30: the identities with inverses and the centrality
    criteria, exactly in the group of Laurent monomials."""
    from zz14641.laurent import MonomialAlgebra
    P = F.P
    # (i) K
    pt = FAMILIES["K"].fp_point(F, rng)
    qv, fv, hv = pt[q], pt[f], pt[h]
    A = MonomialAlgebra(FAMILIES["K"], pt, P)
    x1, x2, y1, y2 = A.gens()
    X2 = x2 * x2
    phi = y1.inv() * y2
    inv = F.inv
    ok = all(A.comm_scalar(yj, x1) == hv and A.comm_scalar(yj, X2) == hv * hv * fv % P for yj in (y1, y2))
    ok &= A.comm_scalar(X2, x1) == qv * qv % P
    ok &= (A.conj(x2, x1) == qv * x1 and A.conj(x2, y1) == inv(hv * fv) * y2 and A.conj(x2, y2) == inv(hv) * y1)
    ok &= A.conj(x2, phi * phi) == (fv * fv % P) * (phi * phi).inv()
    # g = (x1, x2 | y2, f y1) acts on phi = y1^-1 y2 by f phi^-1;  Ad_{x2}^-1 o g multiplies
    # x1, X2, y1, y2 by q^-1, 1, hf, hf
    g_img = {"x1": x1, "x2": x2, "y1": y2, "y2": fv * y1}
    g_phi = g_img["y1"].inv() * g_img["y2"]
    ok &= g_phi == fv * phi.inv()
    adinv = lambda v: x2.inv() * v * x2
    ok &= (adinv(g_img["x1"]) == inv(qv) * x1 and adinv(g_img["x2"] * g_img["x2"]) == X2
           and adinv(g_img["y1"]) == (hv * fv % P) * y1 and adinv(g_img["y2"]) == (hv * fv % P) * y2)
    rep.check("K: proof of Prop 11.30(i), y_j x1 = h x1 y_j, y_j X2 = h^2 f X2 y_j, X2 x1 = q^2 x1 X2, the "
              "action of x2, phi^2 -> f^2 phi^-2, and Ad(x2)^-1 o g = (q^-1, 1, hf, hf)", ok)
    for (lq, lf, lh) in pi_orders:
        qq, ff, hh = F.root_of_unity(lq), F.root_of_unity(lf), F.root_of_unity(lh)
        A = MonomialAlgebra(FAMILIES["K"], {q: qq, f: ff, h: hh}, P)
        x1, x2, y1, y2 = A.gens()
        X2 = x2 * x2
        h2f = hh * hh * ff % P
        Lp = 2 * lcm3(lq, lf, lh)
        claim = lambda a, b, cc, d: (pow(qq, 2 * b % (P - 1), P) * pow(hh, (cc + d) % (P - 1), P) % P == 1
                                     and pow(qq, 2 * a % (P - 1), P) == pow(h2f, (cc + d) % (P - 1), P)
                                     and pow(hh, a % (P - 1), P) * pow(h2f, b % (P - 1), P) % P
                                     == pow(P - 1, d % 2, P) == pow(P - 1, cc % 2, P))
        RL = range(-Lp, Lp + 1)
        ok = centrality_grid(A, [x1, X2, y1, y2], (RL, RL, range(-3, 4), range(-3, 4)), claim, rng, P)
        rep.check(f"K: proof of Prop 11.30(i) (ord q,f,h = {lq},{lf},{lh}), x1^a X2^b y1^c y2^d is central "
                  f"in C iff q^2b h^(c+d) = 1, q^2a = (h^2f)^(c+d), h^a (h^2f)^b = (-1)^d = (-1)^c", ok)
    # (ii) L
    pt = FAMILIES["L"].fp_point(F, rng)
    qv, fv, hv = pt[q], pt[f], pt[h]
    A = MonomialAlgebra(FAMILIES["L"], pt, P)
    x1, x2, y1, y2 = A.gens()
    X1, th, phi = x1 * x1, x1.inv() * x2, y1.inv() * y2
    hf = hv * fv % P
    ok = all(A.comm_scalar(th, yj) == fv and A.comm_scalar(X1, yj) == inv(hf * hf) for yj in (y1, y2))
    ok &= A.comm_scalar(th, X1) == qv * qv % P
    ok &= (A.conj(x1, th) == inv(qv) * th and A.conj(x1, y1) == inv(hf) * y2 and A.conj(x1, y2) == inv(hf) * y1)
    ok &= A.conj(x1, phi * phi) == (phi * phi).inv()
    g_img = {"x1": x1, "x2": x2, "y1": y2, "y2": y1}
    ok &= g_img["y1"].inv() * g_img["y2"] == phi.inv()
    adinv = lambda v: x1.inv() * v * x1
    g_th = g_img["x1"].inv() * g_img["x2"]
    ok &= (adinv(g_img["x1"] * g_img["x1"]) == X1 and adinv(g_th) == qv * th
           and adinv(g_img["y1"]) == hf * y1 and adinv(g_img["y2"]) == hf * y2)
    rep.check("L: proof of Prop 11.30(ii), theta y_j = f y_j theta, X1 y_j = (hf)^-2 y_j X1, "
              "theta X1 = q^2 X1 theta, the action of x1, phi^2 -> phi^-2, and Ad(x1)^-1 o g = (1, q, hf, hf)", ok)
    for (lq, lf, lh) in pi_orders:
        qq, ff, hh = F.root_of_unity(lq), F.root_of_unity(lf), F.root_of_unity(lh)
        A = MonomialAlgebra(FAMILIES["L"], {q: qq, f: ff, h: hh}, P)
        x1, x2, y1, y2 = A.gens()
        X1, th = x1 * x1, x1.inv() * x2
        hf = hh * ff % P
        Lp = 2 * lcm3(lq, lf, lh)
        e = lambda x, n: pow(x, n % (P - 1), P)
        # the criterion with the sign: theta^b X1^a commutes with y_j iff (hf)^2a f^-b = (-1)^c = (-1)^d
        claim = lambda a, b, cc, d: ((cc + d) % 2 == 0
                                     and e(qq, 2 * b) * e(hf, 2 * (cc + d)) % P == 1
                                     and e(qq, 2 * a) * e(ff, cc + d) % P == 1
                                     and e(hf, 2 * a) * e(ff, -b) % P == e(P - 1, cc) == e(P - 1, d))
        RL = range(-Lp, Lp + 1)
        ok = centrality_grid(A, [X1, th, y1, y2], (RL, RL, range(-3, 4), range(-3, 4)), claim, rng, P)
        rep.check(f"L: proof of Prop 11.30(ii) (ord q,f,h = {lq},{lf},{lh}), X1^a theta^b y1^c y2^d is "
                  f"central in C iff c+d = 2l, q^2b (hf)^4l = 1, q^2a f^2l = 1 and (hf)^2a f^-b = (-1)^c", ok)
        # the degrees (2a-b, b, 2l) of central monomials are exactly those allowed by the three
        # conditions as printed: the sign is adjusted by phi = y1^-1 y2, of degree zero
        printed = lambda a, b, l2: (e(qq, 2 * b) * e(hf, 2 * l2) % P == 1 and e(qq, 2 * a) * e(ff, l2) % P == 1
                                    and e(hf, 4 * a) * e(ff, -2 * b) % P == 1)
        ok = True
        for a in RL:
            for b in RL:
                for l2 in range(-4, 5, 2):
                    real = any(claim(a, b, cc, l2 - cc) for cc in range(-3, 4))
                    ok &= real == printed(a, b, l2)
        rep.check(f"L: proof of Prop 11.30(ii) (ord q,f,h = {lq},{lf},{lh}), the degrees of the central "
                  f"monomials, hence Lambda_C, are the (2a-b, b, 2l) with q^2b (hf)^4l = q^2a f^2l = (hf)^4a f^-2b = 1", ok)


def fam_KL(rep, F, rng):
    P = F.P
    c = Ctx("K", FAMILIES["K"].fp_point(F, rng), F)
    qv, fv, hv = c.pt[q], c.pt[f], c.pt[h]
    qi, fi, hi = c.inv(qv), c.inv(fv), c.inv(hv)
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    D = lambda a1, a2, b: ([[a1 % P, 0], [0, a2 % P]], [[b % P, 0], [0, b % P]])
    h2f = hv * hv * fv % P
    ok = (c.conj_is(x1, *D(1, qi, hi)) and c.conj_is(x2**2, *D(qv * qv, 1, c.inv(h2f)))
          and c.conj_is(y1**2 + fi * y2**2, *D(hv * hv, h2f, 1))
          and c.conj_is(y1**2 - fi * y2**2, *D(hv * hv, -h2f, 1))
          and c.conj_is(y1 * y2, *D(hv * hv, -h2f, -1)))
    ok &= c.conj_is(x2, [[qv, 0], [0, 1]], [[0, c.inv(hv * fv)], [hi, 0]])
    rep.check("K: Prop 11.30(i), normal elements x1, x2^2, y1^2 +- f^-1 y2^2, y1y2, and Ad(x2)", ok)
    c = Ctx("L", FAMILIES["L"].fp_point(F, rng), F)
    qv, fv, hv = c.pt[q], c.pt[f], c.pt[h]
    qi, hi = c.inv(qv), c.inv(hv)
    hf = hv * fv % P
    x1, x2, y1, y2 = c.x1, c.x2, c.y1, c.y2
    ok = (c.conj_is(x1**2, *D(1, qi * qi, c.inv(hf * hf))) and c.conj_is(x1 * x2, *D(qv, qi, c.inv(hv * hf)))
          and c.conj_is(x2**2, *D(qv * qv, 1, hi * hi))
          and c.conj_is(y1**2 + y2**2, *D(hf * hf, hv * hv, 1))
          and c.conj_is(y1**2 - y2**2, *D(-hf * hf, -hv * hv, 1))
          and c.conj_is(y1 * y2, *D(-hf * hf, -hv * hv, -1)))
    ok &= c.conj_is(x1, [[1, 0], [0, qi]], [[0, c.inv(hf)], [c.inv(hf), 0]])
    rep.check("L: Prop 11.30(ii), normal elements x1^2, x1x2, x2^2, y1^2 +- y2^2, y1y2, and Ad(x1)", ok)


def main(argv=None):
    args = parse_args(__doc__, argv)
    rep = Report("Check 07: identities of Section 11 (normal elements, conjugations)",
                 verbose=not args.quiet)
    fams = set(selected_families(args))
    pi_orders = (3, 4) if args.quick else (3, 4, 5, 6, 8)
    for P in (LARGE_PRIMES[:1] if args.quick else LARGE_PRIMES[:2]):
        F = PrimeField(P)
        rng = rng_for(args, f"oz{P}")
        if "S" in fams:
            fam_S(rep, F, rng, pi_orders)
        if "Q" in fams:
            fam_Q(rep, F, rng, pi_orders)
        if "R" in fams:
            fam_R(rep, F, rng, pi_orders)
        if "V" in fams:
            fam_V(rep, F, rng, pi_orders)
        if "E" in fams:
            fam_E(rep, F, rng, pi_orders)
        if "E" in fams and "J" in fams:
            for _ in range(2):
                pt = FAMILIES["E"].fp_point(F, rng)
                rep.check("J: E(p)^op = J(-p) via x_s <-> y_s (relation spaces, F_P)",
                          opposite_swap_iso("E", "J", pt, {q: (-pt[p]) % P, h: pt[h]}, P))
        if "T" in fams:
            fam_T(rep, F, rng, pi_orders)
        if "T" in fams and "U" in fams:
            for _ in range(2):
                pt = FAMILIES["T"].fp_point(F, rng)
                rep.check("U: T(h)^op = U(h) via x_s <-> y_s (relation spaces, F_P)",
                          opposite_swap_iso("T", "U", pt, pt, P))
        if "F" in fams:
            fam_F(rep, F, rng, pi_orders)
        if "I" in fams:
            fam_I(rep, F, rng)
        if "C" in fams:
            fam_C(rep, F, rng)
        if {"D", "G"} <= fams:
            fam_DG(rep, F, rng)
        if "M" in fams:
            fam_M(rep, F, rng)
        if {"N", "P", "W", "Z"} <= fams:
            fam_NPWZ(rep, F, rng)
        if "O" in fams:
            fam_O(rep, F, rng)
        if "B" in fams:
            fam_B(rep, F, rng, (1, 4, 8) if args.quick else (1, 2, 3, 4, 6, 8))
        if "N" in fams:
            fam_N_f0(rep, F, rng, (3, 4) if args.quick else (1, 2, 3, 4, 6, 8))
        if {"K", "L"} <= fams:
            fam_KL(rep, F, rng)
            fam_KL_laurent(rep, F, rng, ((3, 2, 4),) if args.quick
                           else ((3, 2, 4), (4, 3, 2), (2, 4, 3), (1, 3, 1), (6, 4, 8)))
    return rep.summary()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
