#!/usr/bin/env python3
"""Properties of one PI algebra of type (14641) at chosen parameters.

    python explore.py G "p=z4, h=p^-1, f=1"
    python explore.py K "q=1, f=z3, h=1"
    python explore.py L "special=q=f=1, h=z4"
    python explore.py G                       # parameter names and examples for G

The parameters of each family are those of Section 11 (the points of
checks/check_08_ozone_groups.py): for instance M, O and P are given by
(rho1, rho2) and N by (alpha, beta).  A value is written

    zN      a primitive N-th root of unity zeta_N (N must divide 20160)
    zN^k    zeta_N^k;   i = z4
    2, -1/3, -z3, 2*z8^3   scalars, roots of unity and their multiples

and h in D and G may also be 1, p, p^-1 or -p^-1.  All the roots of unity are
powers of one generator of F_P^*, so z8^2 = z4.

At that point the script computes, over F_P (P = 10100161): the relations of
B; the center Z(B) in the bidegrees (a, b) with a, b <= box, with the algebra
generators of Z(B) found there; the ozone group Oz(B) from its definition (an
upper bound from the center and a lower bound from normal elements, as in
check 08), with its order, isomorphism type, torus part and a generating set;
and the Nakayama automorphism of Table 2.  Then it compares them with Table 7
and the propositions of Section 11.

Everything is computed again at a second prime.  An element of F_P is printed
as a fraction, a root of unity zeta_N, a short combination of them, or an
element of Q(zeta_N) with small coefficients (found by lattice reduction) only
when the same expression gives the corresponding element at the second prime;
otherwise it is printed as [n], its value in F_P.

The PI degree is the one given by the formulas of the PI manuscript (J. Gómez
and H. Venegas, Polynomial identities and primitivity in double extension
regular algebras of type (14641)).  For C that manuscript leaves it open among
n, 3n and 9n, n = lcm(3, ord λ³); the paper determines it, PIdeg = 9·ord(λ³)
(Corollary 11.18), and the report says which of the three values this is.  For
D and G it is also computed here, as sqrt([Z^4 : Λ]) for the lattice of the
quantum torus of Lemma 11.19, and the two are compared.  At every point the
report checks |Oz(B)| <= PIdeg^2 = rank of B over its center.

From Python: compute(name, params) returns a Result (print_report writes it,
explore_panel renders it in a notebook), and point(name, params) gives the
algebra at that point for computations of your own.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
from itertools import islice
from math import gcd

ROOT = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.join(ROOT, "checks"), ROOT):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402

import check_08_ozone_groups as c8  # noqa: E402
from zz14641 import ozone as oz  # noqa: E402
from zz14641 import paper_data as PD  # noqa: E402
from zz14641.families import FAMILIES, fp_eval  # noqa: E402
from zz14641.fields import LARGE_PRIMES, PrimeField, rank_mod  # noqa: E402

try:                                    # lattice reduction (SymPy >= 1.12)
    from sympy import ZZ
    from sympy.polys.matrices import DomainMatrix
    if not hasattr(DomainMatrix, "lll"):
        raise ImportError

    def lll(rows):
        dm = DomainMatrix([[ZZ(x) for x in r] for r in rows], (len(rows), len(rows[0])), ZZ)
        return [[int(x) for x in r] for r in dm.lll().to_Matrix().tolist()]
except ImportError:
    lll = None

SAMPLES = {}
for _name, _spec, _ in c8.SAMPLES:
    SAMPLES.setdefault(_name, []).append(_spec)
SPECIALS = {n: sorted({s["special"] for s in v if "special" in s}, key=len, reverse=True)
            for n, v in SAMPLES.items()}
KEYS = {n: list(dict.fromkeys(k for s in v for k in s)) for n, v in SAMPLES.items()}
DG_H = ("1", "p", "p^-1", "-p^-1")
MAX_BOX = 20
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


# ------------------------------------------------------------------ names of values

def join_terms(terms):
    out = " + ".join(t for t in terms if t != "0") or "0"
    return out.replace("+ -", "- ")


def coef_word(coef, word):
    return word if coef == "1" else ("-" + word if coef == "-1" else f"{coef}·{word}")


def _rt(n, d):
    return str(n) if d == 1 else f"{n}/{d}"


def _zt(n, k):
    return f"ζ{n}" if k == 1 else f"ζ{n}^{k}"


def cyc_text(M, d, e):
    """(e_0 + e_1 zeta_M + ...)/d."""
    terms = [(j, x) for j, x in enumerate(e) if x]
    if len(terms) == 1:
        j, x = terms[0]
        g = gcd(x, d)
        coef = _rt(x // g, d // g)
        return coef if j == 0 else coef_word(coef, _zt(M, j))
    inner = join_terms([str(x) if j == 0 else coef_word(str(x), _zt(M, j)) for j, x in terms])
    return f"({inner})" if d == 1 else f"1/{d}·({inner})"


def label_text(lab):
    kind = lab[0]
    if kind == "cyc":
        return cyc_text(*lab[1:])
    if kind == "rat":
        return _rt(lab[1], lab[2])
    if kind == "root":
        return _zt(lab[1], lab[2])
    if kind == "ratroot":
        return coef_word(_rt(lab[1], lab[2]), _zt(lab[3], lab[4]))
    if kind == "quad":
        return "(" + join_terms([_rt(lab[1], lab[2]), coef_word(_rt(lab[3], lab[4]), f"ζ{lab[5]}")]) + ")"
    n, k, an, ad, bn, bd, zn = lab[1:]
    return _zt(n, k) + "·(" + join_terms([_rt(an, ad), coef_word(_rt(bn, bd), f"ζ{zn}")]) + ")"


def eval_label(lab, F):
    P = F.P

    def r(n, d):
        return n * F.inv(d) % P

    def z(n, k=1):
        return F.root_of_unity(n, k)

    kind = lab[0]
    if kind == "cyc":
        M, d, e = lab[1:]
        zM = F.root_of_unity(M)
        return sum(x * pow(zM, j, P) for j, x in enumerate(e)) * F.inv(d) % P
    if kind == "rat":
        return r(lab[1], lab[2])
    if kind == "root":
        return z(lab[1], lab[2])
    if kind == "ratroot":
        return r(lab[1], lab[2]) * z(lab[3], lab[4]) % P
    if kind == "quad":
        return (r(lab[1], lab[2]) + r(lab[3], lab[4]) * z(lab[5])) % P
    n, k, an, ad, bn, bd, zn = lab[1:]
    return z(n, k) * (r(an, ad) + r(bn, bd) * z(zn)) % P


class Namer:
    """Candidate names of an element c of F_P: fractions, roots of unity zeta_N (N <= 24),
    fractions times roots of unity, a + b zeta with zeta = zeta_3 or zeta_4, and roots of
    unity times those, simplest first.  Small numbers have many names that happen to fit
    in F_P, so a candidate is only a guess until it is checked at a second prime (Names)."""

    def __init__(self, F):
        P = self.P = F.P
        self.rat = {}
        for den in range(1, 13):
            for num in range(-120, 121):
                if num and gcd(num, den) == 1:
                    self.rat.setdefault(num * F.inv(den) % P, (num, den))
        self.root = {}
        for n in range(3, 25):
            if 20160 % n:
                continue
            for k in range(1, n):
                if gcd(k, n) == 1:
                    self.root.setdefault(F.root_of_unity(n, k), (n, k))
        self.inv_roots = [(F.inv(v), nk) for v, nk in self.root.items()]
        small = sorted(((num, den) for den in range(1, 13) for num in range(-60, 61)
                        if num and gcd(num, den) == 1), key=lambda t: (abs(t[0]) + t[1], t))
        self.small_b = [(num * F.inv(den) % P, (num, den)) for num, den in small]
        self.tiny_b = [(v, nd) for v, nd in self.small_b if abs(nd[0]) <= 12 and nd[1] <= 6]
        self.quad = [(F.root_of_unity(n), n) for n in (4, 3)]

    def candidates(self, c):
        P, rat = self.P, self.rat
        c %= P
        if c == 0:
            yield ("rat", 0, 1)
            return
        if c in rat:
            yield ("rat",) + rat[c]
        if c in self.root:
            yield ("root",) + self.root[c]
        for vinv, nk in self.inv_roots:
            r = rat.get(c * vinv % P)
            if r is not None:
                yield ("ratroot",) + r + nk
        for z, zn in self.quad:
            for b, bnd in self.small_b:
                a = rat.get((c - b * z) % P)
                if a is not None:
                    yield ("quad",) + a + bnd + (zn,)
        for vinv, nk in self.inv_roots:
            cc = c * vinv % P
            for z, zn in self.quad:
                for b, bnd in self.tiny_b:
                    a = rat.get((cc - b * z) % P)
                    if a is not None:
                        yield ("rootquad",) + nk + a + bnd + (zn,)


def euler_phi(n):
    out, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            out -= out // p
        p += 1
    return out - out // m if m > 1 else out


class Cyclotomic:
    """Elements of Q(zeta_M) from their values at two primes.  The integer relation
    d c = e_0 + e_1 zeta_M + ... + e_{m-1} zeta_M^{m-1} (m = phi(M)) modulo P1 P2 with the
    smallest coefficients is found by lattice reduction.  It is accepted only when it is
    so short that a lattice built from random values would contain one that short with
    probability below fp_rate."""

    def __init__(self, M, F1, F2, fp_rate=1e-7):
        self.M, self.m = M, euler_phi(M)
        self.P1, self.P2 = F1.P, F2.P
        self.N = F1.P * F2.P
        z1, z2 = F1.root_of_unity(M), F2.root_of_unity(M)
        self.basis = [self.crt(pow(z1, j, F1.P), pow(z2, j, F2.P)) for j in range(self.m)]
        k = self.m + 1
        ball = math.pi ** (k / 2) / math.gamma(k / 2 + 1)
        self.radius = (fp_rate * self.N / ball) ** (1 / k)
        self.ok = lll is not None and self.m <= 8

    def crt(self, a1, a2):
        P1, P2 = self.P1, self.P2
        return (a1 + P1 * ((a2 - a1) * pow(P1, -1, P2) % P2)) % (P1 * P2)

    def label(self, c1, c2):
        if not self.ok:
            return None
        N = self.N
        w = [self.crt(c1 % self.P1, c2 % self.P2)] + [(-b) % N for b in self.basis]
        k = len(w)
        rows = [[int(i == j) for j in range(k)] + [N * w[i]] for i in range(k)]
        rows.append([0] * k + [N * N])
        best = None
        for row in lll(rows):
            if row[k] or not row[0]:
                continue
            norm = math.sqrt(sum(x * x for x in row[:k]))
            if norm <= self.radius and (best is None or norm < best[0]):
                best = (norm, row[:k])
        if best is None:
            return None
        v = best[1] if best[1][0] > 0 else [-x for x in best[1]]
        g = 0
        for x in v:
            g = gcd(g, x)
        v = [x // g for x in v]
        return ("cyc", self.M, v[0], tuple(v[1:]))


def field_order(name, spec, F):
    """M such that the coefficients at this point lie in Q(zeta_M): the parameters given
    are roots of unity, and h is a square root in E, F, I, J (of s/2, with s/2 = s (z8 +
    z8^-1)^-2) and in T, U (of zeta/4)."""
    M = 1
    for k, v in spec.items():
        if k == "special" or isinstance(v, str):
            continue
        o = F.order(F.root_of_unity(*v) if isinstance(v, tuple) else v % F.P)
        if o <= 24:
            M = M * o // gcd(M, o)
    if name in ("E", "F", "I", "J"):
        M = 2 * M * 8 // gcd(2 * M, 8)
    elif name in ("T", "U"):
        M = 2 * M
    return M


PI_SOURCE = ("J. Gómez and H. Venegas, Polynomial identities and primitivity in double "
             "extension regular algebras of type (14641), in preparation (Table of PI degrees), "
             "as implemented in github.com/helbertvenegas/Primitivity- (version 0.3.0)")

# The PI degrees of the PI manuscript, written in the parameters of the explorer.
PI_FORMULAS = {
    "B": "8·ord(h⁴)",
    "C": "9·ord(λ³), by Corollary 11.18 (the PI manuscript leaves n, 3n or 9n, "
         "n = lcm(3, ord λ³))",
    "D": "N²/gcd(N, 2r(r+w)), where p = ζ_N^r, h = ζ_N^w, N = lcm(2, ord p, ord h)",
    "G": "N²/gcd(N, 2r(r+w)), where p = ζ_N^r, h = ζ_N^w, N = lcm(ord p, ord h)",
    "E": "8·ord(s²)",
    "J": "8·ord(s²)",
    "F": "8·ord(σ²)",
    "I": "8·ord(σ²)",
    "K": "2n, n = lcm(2, ord q, ord f, ord h)",
    "L": "2n if n/n₀ is odd, n if it is even; n = lcm(2, ord q, ord f, ord h), "
         "n₀ = lcm(2, ord q, ord f)",
    "M": "4·ord(ρ1²/ρ2²)·ord(ρ1²ρ2²)",
    "O": "c·ord(ρ1²/ρ2²)·ord(ρ1²ρ2²), c = 2 if ord(ρ1/ρ2) and ord(ρ1ρ2) are odd, c = 4 otherwise",
    "P": "4·ord(ρ1²/ρ2²)·ord(ρ1²ρ2²)",
    "N": "4·ord(α²/β²)·ord(α²β²)",
    "Q": "4·ord(h²)",
    "R": "4·ord(h²)",
    "V": "4·ord(h²)",
    "S": "8·ord(ε⁴)",
    "T": "8·ord(ζ²)",
    "U": "8·ord(ζ²)",
    "W": "c·ord(σ2²/σ1²)·ord(σ1²σ2²), c = 2 if ord(−σ2/σ1) and ord(σ1σ2) are odd, c = 4 otherwise",
    "Z": "c·ord(σ2²/σ1²)·ord(σ1²σ2²), c = 2 if ord(σ2/σ1) and ord(σ1σ2) are odd, c = 4 otherwise",
}


def _lcm(*xs):
    out = 1
    for x in xs:
        out = out * x // gcd(out, x)
    return out


def manuscript_pi_degree(name, point, spec, C):
    """The PI degree given by the PI manuscript at this point, or for C the list of its
    possible values (the exact one is open there; see paper_pi_degree_C).  point: the
    parameters of B over F_P; spec: the parameters of the explorer.  All the quantities
    are roots of unity, and the order of an element of F_P is its order as a root of
    unity."""
    F, P = C.F, C.P
    v = {str(s): x % P for s, x in point.items()}
    o = lambda x: F.order(x % P)  # noqa: E731
    h, p, q, f, g = (v.get(k) for k in "hpqfg")
    if name == "B":
        return 8 * o(pow(h, 4, P))
    if name in ("E", "J"):
        return 8 * o(4 * pow(h, 4, P))
    if name == "F":
        return 8 * o(pow(h * (1 - p), 4, P))
    if name == "I":
        return 8 * o(pow(h * (1 - q), 4, P))
    if name in ("S", "T", "U"):
        return 8 * o(pow(2 * h, 4, P))
    if name in ("Q", "R", "V"):
        return 4 * o(h * h)
    if name in ("K", "L"):
        n, n0 = _lcm(2, o(q), o(f), o(h)), _lcm(2, o(q), o(f))
        return 2 * n if name == "K" or (n // n0) % 2 else n
    if name in ("M", "N", "O", "P", "W", "Z"):
        if name == "N":                         # alpha = f - g, beta = f + g
            a, b = (f - g) % P, (f + g) % P
        elif name in ("M", "O", "P"):           # h(s+1), h(s-1) = rho1, -rho2; h(1+s), h(1-s) = rho1, rho2
            r1, r2 = C.val(spec["rho1"]), C.val(spec["rho2"])
            a, b = (r1, (-r2) % P) if name == "M" else (r1, r2)
        else:                                   # h(s-i), h(s+i) = -i sig2, i sig1
            s1, s2 = C.val(spec["sig1"]), C.val(spec["sig2"])
            a, b = (-C.i * s2) % P, C.i * s1 % P
        u = a * F.inv(b) % P
        if name == "Z":
            u = (-u) % P
        w = a * b % P
        c = 2 if name in ("O", "W", "Z") and o(u) % 2 and o(w) % 2 else 4
        return c * o(u * u) * o(w * w)
    if name in ("D", "G"):
        N = _lcm(o(p), o(h), 2 if name == "D" else 1)
        z = F.root_of_unity(N)
        powers = {pow(z, k, P): k for k in range(N)}
        r, w = powers[p], powers[h]
        return N * N // gcd(N, 2 * r * (r + w))
    if name == "C":                             # 3(2p+1)h^3 = lambda^3
        n = _lcm(3, o(3 * (2 * p + 1) * pow(h, 3, P)))
        return [n, 3 * n, 9 * n]
    raise KeyError(name)


def paper_pi_degree_C(point, C):
    """(k, PIdeg) for C at this point: PIdeg C(p, h) = 9k with k = ord(λ³), where
    λ = h/h0, h0 = (2p+1)/3, so that λ³ = 3(2p+1)h³ (Corollary 11.18)."""
    F, P = C.F, C.P
    v = {str(s): x % P for s, x in point.items()}
    p, h = v["p"], v["h"]
    k = F.order(3 * (2 * p + 1) * pow(h, 3, P) % P)
    return k, 9 * k


class MatchedField(PrimeField):
    """F_P whose square roots agree at the two primes.  Some points of Section 11 take a
    square root (h from s = 2h^2 in E and J, for instance).  At the first prime the names
    that fit each root are recorded; at the second prime the root given by one of these
    names is taken, so that both primes compute with the same algebraic number."""

    def __init__(self, P, recorded=None):
        super().__init__(P)
        self.recorded, self.log, self.namer = recorded, [], None

    def sqrt(self, a):
        r = super().sqrt(a)
        k = len(self.log)
        if r and self.recorded is not None and k < len(self.recorded):
            for lab in self.recorded[k]:
                try:
                    c = eval_label(lab, self)
                except ValueError:
                    continue
                if c * c % self.P == a % self.P:
                    r = c
                    break
        if r and self.namer is not None:
            self.log.append(list(islice(self.namer.candidates(r), 200)))
        else:
            self.log.append([])
        return r


class Names:
    """Names checked at a second prime: c1 in F_P1 gets a name only when the same name
    gives c2, the same quantity computed in F_P2; otherwise it is printed as [c1]."""

    def __init__(self, F1, F2, M=1):
        self.F1, self.F2, self.namer = F1, F2, Namer(F1)
        self.cyclo = Cyclotomic(M, F1, F2)
        self.cache, self.first = {}, {}

    def _value2(self, lab):
        try:
            return eval_label(lab, self.F2)
        except ValueError:
            return None

    def label(self, c1, c2):
        key = (c1 % self.F1.P, c2 % self.F2.P)
        if key not in self.cache:
            lab = next((lab for lab in self.namer.candidates(key[0])
                        if self._value2(lab) == key[1]), None)
            if lab is None:
                lab = self.cyclo.label(*key)
            self.cache[key] = lab
        return self.cache[key]

    def __call__(self, c1, c2):
        c1 %= self.F1.P
        if c1 == 0:
            return "0"
        if c2 is None:                      # nothing to check against
            return {1: "1", self.F1.P - 1: "-1"}.get(c1, f"[{c1}]")
        lab = self.label(c1, c2)
        return label_text(lab) if lab is not None else f"[{c1}]"

    def times(self, c1, c2, word):
        name = self(c1, c2)
        return "0" if name == "0" else coef_word(name, word)

    def group_element(self, g1, keys2):
        """Names of the entries of g1 = (alpha, beta), or None.  The element of the group
        at the second prime that corresponds to g1 is not known, so the names are accepted
        when the simplest names of the entries give an element of that group."""
        P1 = self.F1.P
        flat = [int(x) % P1 for m in g1 for x in np.asarray(m).reshape(-1)]
        labs = []
        for x in flat:
            if x not in self.first:
                self.first[x] = next(self.namer.candidates(x), None)
            labs.append(self.first[x])
        if any(lab is None for lab in labs):
            return None
        vals = [self._value2(lab) for lab in labs]
        if None in vals:
            return None
        g2 = (np.array(vals[:4], dtype=np.int64).reshape(2, 2),
              np.array(vals[4:], dtype=np.int64).reshape(2, 2))
        return [label_text(lab) for lab in labs] if oz.key_bd(g2) in keys2 else None

    def match_element(self, g1, gi, S2):
        """Names of the entries of g1 found through the element of the group at the second
        prime that corresponds to it: one in the same class of Gamma whose entries,
        paired with those of g1, all have names (Names.label, so possibly in Q(zeta_M))."""
        P1, P2 = self.F1.P, self.F2.P
        x = [int(v) % P1 for m in g1 for v in np.asarray(m).reshape(-1)]
        exact = {}
        for xi in x:
            if xi in self.namer.rat or xi in self.namer.root:
                exact[xi] = self._value2(next(self.namer.candidates(xi)))
        for a2, b2, gi2 in S2 or ():
            if gi2 != gi:
                continue
            y = [int(v) % P2 for m in (a2, b2) for v in np.asarray(m).reshape(-1)]
            if any((xi == 0) != (yi == 0) or (xi in exact and exact[xi] != yi)
                   for xi, yi in zip(x, y)):
                continue
            labs = [("rat", 0, 1) if xi == 0 else self.label(xi, yi) for xi, yi in zip(x, y)]
            if None not in labs:
                return [label_text(lab) for lab in labs]
        return None

    def group_element_text(self, g1, keys2, gi=None, S2=None):
        texts = self.group_element(g1, keys2)
        if texts is None and gi is not None:
            texts = self.match_element(g1, gi, S2)
        if texts is None:
            P1 = self.F1.P
            texts = [{0: "0", 1: "1", P1 - 1: "-1"}.get(int(x) % P1, f"[{int(x) % P1}]")
                     for m in g1 for x in np.asarray(m).reshape(-1)]
        return bd_string(texts)


def bd_string(texts):
    """texts: the 8 entries of (alpha, beta), row by row (u(x_s) = sum_t U_st x_t)."""
    def img(tx, row, names):
        return join_terms([coef_word(tx[2 * row + t], names[t]) for t in range(2)
                           if tx[2 * row + t] != "0"])
    a, b = texts[:4], texts[4:]
    xs, ys = ("x1", "x2"), ("y1", "y2")
    return f"({img(a, 0, xs)}, {img(a, 1, xs)} | {img(b, 0, ys)}, {img(b, 1, ys)})"


def monomial(e):
    names = ("x1", "x2", "y1", "y2")
    return "".join(n + (str(k).translate(SUP) if k > 1 else "") for n, k in zip(names, e) if k)


def element(names, elem1, elem2, maxterms=6):
    """An element given as {exponent: coefficient} at the first prime, with the same
    element at the second prime (or None), as a sum of at most maxterms terms."""
    items = sorted(elem1.items(), reverse=True)
    terms = [names.times(c, None if elem2 is None else elem2.get(e, 0), monomial(e))
             for e, c in items[:maxterms]]
    s = join_terms(terms)
    return s + (f" + … ({len(items)} terms)" if len(items) > maxterms else "")


# ------------------------------------------------------------------ parameters

VALUE = re.compile(r"^([+-])?(?:(\d+)(?:/(\d+))?\*?)?(?:z(\d+)(?:\^(-?\d+))?|(i))?$")


def parse_value(text, F):
    t = text.replace(" ", "").replace("ζ", "z")
    m = VALUE.match(t)
    if not m or not t or not (m.group(2) or m.group(4) or m.group(6)):
        raise ValueError(f"cannot read the value {text!r} (use zN, zN^k, i, or fractions)")
    sign, num, den, n, k, iflag = m.groups()
    P = F.P
    v = int(num) if num else 1
    if den:
        if int(den) % P == 0:
            raise ValueError(f"division by zero in {text!r}")
        v = v * F.inv(int(den)) % P
    if iflag:
        n, k = "4", "1"
    if n:
        n, kk = int(n), int(k) if k else 1
        if 20160 % n:
            raise ValueError(f"zeta_{n} is not available: use N dividing 20160")
        v = v * F.root_of_unity(n, kk % n) % P
    return (-v) % P if sign == "-" else v % P


def parse_params(name, text, F):
    """'p=z4, h=p^-1, f=1' -> spec for check_08.build."""
    spec, rest = {}, text
    m = re.search(r"special\s*=\s*", rest)
    if m:
        tail = rest[m.end():].replace(" ", "")
        for s in SPECIALS.get(name, []):
            if tail.startswith(s.replace(" ", "")):
                spec["special"] = s
                rest = rest[:m.start()] + tail[len(s.replace(" ", "")):]
                break
        else:
            raise ValueError(f"{name}: the special members are {SPECIALS.get(name) or 'none'}")
    for tok in re.split(r"[,;\s]+", rest.strip()):
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"expected name=value, got {tok!r}")
        key, val = (s.strip() for s in tok.split("=", 1))
        if key not in KEYS[name]:
            raise ValueError(f"{name} has no parameter {key!r}")
        if name in ("D", "G") and key == "h" and val in DG_H:
            spec[key] = val
        else:
            spec[key] = parse_value(val, F)
    return spec


def check_values(name, spec, F, max_order=12):
    """The parameters of Section 11 are roots of unity at the PI points (f in G is free)."""
    for k, v in spec.items():
        if k == "special" or isinstance(v, str):
            continue
        val = F.root_of_unity(*v) if isinstance(v, tuple) else v % F.P
        if val == 0:
            raise ValueError(f"{k} must be nonzero")
        if name == "G" and k == "f":
            continue
        o = F.order(val)
        if o > max_order:
            raise ValueError(f"{k} is not a root of unity of order <= {max_order}; this tool "
                             f"works at the PI points of Section 11, where these parameters "
                             f"are roots of unity")


def spec_text(spec):
    parts = []
    for k, v in spec.items():
        if isinstance(v, tuple):
            n, kk = v
            v = "1" if n == 1 else ("-1" if n == 2 else (f"z{n}" if kk == 1 else f"z{n}^{kk}"))
        parts.append(f"{k}={v}")
    return ", ".join(parts)


def usage_text(name):
    lines = [f"parameters of {name}: {', '.join(KEYS[name])}",
             "examples (the sample points of check 08):"]
    return "\n".join(lines + [f"    {spec_text(s)}" for s in SAMPLES[name]])


def usage(name):
    print(usage_text(name))


def type_text(factors):
    """mu_2 x mu_6 x mu_6 for the invariant factors [2, 6, 6]."""
    return " × ".join(f"μ{k}" for k in factors) if factors else "trivial"


# ------------------------------------------------------------------ groups and centers

def invariant_factors(orders):
    """Invariant factors of a finite abelian group from the orders of its elements."""
    n = len(orders)
    primes, m, d = [], n, 2
    while d * d <= m:
        if m % d == 0:
            primes.append(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        primes.append(m)
    parts = {}
    for pr in primes:
        full = 1
        while n % (full * pr) == 0:
            full *= pr
        logs, k = [0], 1
        while True:
            cnt = sum(1 for o in orders if pr ** k % o == 0)
            e = 0
            while cnt % pr == 0 and cnt > 1:
                cnt //= pr
                e += 1
            logs.append(e)
            if pr ** e == full:
                break
            k += 1
        ge = [logs[j] - logs[j - 1] for j in range(1, len(logs))]
        exps = []
        for j, cnt_ge in enumerate(ge):
            exps += [j + 1] * (cnt_ge - (ge[j + 1] if j + 1 < len(ge) else 0))
        parts[pr] = sorted(exps, reverse=True)
    width = max((len(v) for v in parts.values()), default=0)
    out = []
    for j in range(width):
        f = 1
        for pr, ex in parts.items():
            if j < len(ex):
                f *= pr ** ex[j]
        out.append(f)
    return sorted(out)


def center_generators(ob):
    """Algebra generators of Z(B) in the bidegrees of the box, taken among the rows of
    the reduced bases of the components (so the choice is canonical)."""
    bg, P = ob.bg, ob.P
    span = {(0, 0): [np.array([1], dtype=np.int64)]}
    gens = []
    for (a, b) in sorted(ob.center, key=lambda ab: (ab[0] + ab[1], ab)):
        basis = []
        for ga, gb, gv in gens:
            rest = (a - ga, b - gb)
            for s in span.get(rest, []):
                basis.append(bg.mul((ga, gb, gv), (rest[0], rest[1], s))[2] % P)
        r = rank_mod(np.array(basis), P) if basis else 0
        for row in ob.center[(a, b)]:
            r2 = rank_mod(np.array(basis + [row]), P)
            if r2 > r:
                basis, r = basis + [row], r2
                gens.append((a, b, row % P))
        span[(a, b)] = list(ob.center[(a, b)])
    return gens


def named_generators(elems, P, nm, keys2):
    """A small generating set, greedy as oz.generating_set, but taking first the elements
    whose entries have names (see Names.group_element), then those of larger order."""
    key = oz.key_bd
    named = {key(g): nm.group_element(g, keys2) is not None for g in elems}
    order = {key(g): oz.order_of(g, P) for g in elems}
    gens, sub = [], {key((np.eye(2, dtype=np.int64),) * 2)}
    for g in sorted(elems, key=lambda g: (not named[key(g)], -order[key(g)])):
        if key(g) in sub:
            continue
        gens.append(g)
        sub = {key(x) for x in oz.generate(gens, P)}
        if len(sub) == len(elems):
            break
    return gens


def ozone_box(name, pt, E, C, box0, max_box=MAX_BOX, lower=True):
    """The loop of check 08: enlarge the box until the two bounds meet.  With
    lower=False only the center and the upper bound are computed, in the box box0."""
    reps = C.gamma_reps(E["gens"], pt)
    box = box0
    while True:
        ob = oz.OzoneBox(FAMILIES[name], pt, C.F, E["weights"], reps, box)
        ob.compute_center()
        try:
            S = ob.upper_bound()
        except ValueError:
            S = None
        H = None
        if not lower:
            return ob, S, H
        if S is not None and len(S) <= 20000:
            found, H = ob.realize(S, 2 * box, nbox=box)
            if H == {oz.key_bd((a, b)) for a, b, _ in S}:
                return ob, S, H
        if box + 4 > max_box:
            return ob, S, H
        box += 4


# ------------------------------------------------------------------ one point

def _one_of(values):
    """[9, 27] -> '9 or 27'; [3, 9, 27] -> '3, 9 or 27'."""
    values = [str(v) for v in values]
    return " or ".join([", ".join(values[:-1]), values[-1]]) if len(values) > 1 else "".join(values)


class Result:
    """What compute() finds at one point.  print_report() writes it as text and
    explore_panel.report_html() as a page."""

    def __init__(self, family, params):
        self.family, self.params = family, params
        self.ok, self.error, self.messages, self.usage = False, None, [], None
        self.title, self.given, self.point, self.relations = "", [], [], []
        self.primes = ()
        self.box, self.center_dims, self.center_gens, self.center_gens_total = None, {}, [], 0
        self.oz = {}
        self.generators, self.elements = [], None
        self.nakayama, self.nak_in_oz, self.calabi_yau = None, None, None
        self.pi_degree, self.rank, self.pi = None, None, {}
        self.paper_ref, self.paper = "", []
        self.seconds = 0.0

    @property
    def agrees(self):
        return bool(self.paper) and all(ok for *_, ok in self.paper)

    def summary(self):
        """One row of a comparison table."""
        oz_ = self.oz
        return {
            "family": self.family,
            "parameters": self.params.strip() or "(first sample)",
            "|Oz(B)|": oz_.get("order", "—"),
            "Oz(B)": type_text(oz_["type"]) if "type" in oz_ else "—",
            "|Oz ∩ T|": oz_.get("torus", "—"),
            "exact": {True: "yes", False: "no"}.get(oz_.get("exact"), "—"),
            "Table 7": oz_.get("paper_order", "—"),
            "agrees": ("yes" if self.agrees else "NO") if self.paper else "—",
            "Calabi–Yau": {True: "yes", False: "no"}.get(self.calabi_yau, "—"),
            "PI degree": (self.pi_degree if self.pi_degree is not None else
                          _one_of(self.pi.get("possible", [])) or "—"),
            "box": self.box if self.box is not None else "—",
            "seconds": round(self.seconds, 1),
            "error": self.error or "",
        }


def compute(name, params="", primes=LARGE_PRIMES[:2], show_center=True, list_elements=16):
    """Compute the algebra of the family `name` at `params` (see the module docstring).
    Nothing is printed; the result says what was found, or res.error what went wrong."""
    start = time.time()
    name = name.strip().upper()
    res = Result(name, params)
    if name not in SAMPLES:
        res.error = (f"{name or '?'} is not one of the 22 PI families of Section 11 "
                     f"({', '.join(sorted(SAMPLES))})")
        return res
    res.usage = usage_text(name)
    F1, F2 = MatchedField(primes[0]), MatchedField(primes[1])
    C1, C2 = c8.Ctx(F1), c8.Ctx(F2)
    res.primes = (F1.P, F2.P)
    if not params.strip():
        spec1 = spec2 = dict(SAMPLES[name][0])
        res.messages.append(f"No parameters given: the first sample point of {name} is used "
                            f"({spec_text(spec1)}).")
    else:
        try:
            spec1 = parse_params(name, params, F1)
            spec2 = parse_params(name, params, F2)
            check_values(name, spec1, F1)
        except ValueError as exc:
            res.error = str(exc)
            return res
    nm = Names(F1, F2, field_order(name, spec1, F1))
    F1.namer = nm.namer
    try:
        pt1, E1 = c8.build(name, spec1, C1)
        F2.recorded = list(F1.log)
        pt2, E2 = c8.build(name, spec2, C2)
    except KeyError as exc:
        res.error = f"missing parameter {exc}"
        return res
    fam = FAMILIES[name]
    P1, P2 = F1.P, F2.P

    # ---- the point and the relations ----------------------------------------------------
    res.given = [(k, v if isinstance(v, str) else nm(C1.val(v), C2.val(spec2[k])))
                 for k, v in spec1.items()]
    res.title = f"Family {name} at " + ", ".join(f"{k} = {v}" for k, v in res.given)
    res.point = [(str(s), nm(v, pt2[s])) for s, v in pt1.items()]
    bad = [f"{mp} = 0" for s, mp in fam.minpoly.items() if fp_eval(mp, pt1, P1)] + \
          [f"{e} ≠ 0" for e in fam.nonzero if not fp_eval(e, pt1, P1)]
    if bad:
        res.error = ("this point is not in the family: it violates "
                     + "; ".join(b.replace("**", "^") for b in bad))
        return res

    def coef(expr, word):
        return nm.times(fp_eval(expr, pt1, P1), fp_eval(expr, pt2, P2), word)

    res.relations = [("x2x1", join_terms([coef(fam.Q[0], "x1x2"), coef(fam.Q[1], "x1²")])),
                     ("y2y1", join_terms([coef(fam.P[0], "y1y2"), coef(fam.P[1], "y1²")]))]
    for i in (1, 2):
        for s in (1, 2):
            terms = [coef(fam.a(i, j, s, t), f"x{t}y{j}") for j in (1, 2) for t in (1, 2)]
            res.relations.append((f"y{i}x{s}", join_terms(terms)))
    # ---- PI degree: the formula of the PI manuscript; for D and G also the lattice of
    # the quantum torus of Lemma 11.19 (computed here) ---------------------------------
    formula = manuscript_pi_degree(name, pt1, spec1, C1)
    res.pi = {"formula": PI_FORMULAS[name], "source": "PI manuscript"}
    if name == "C":                 # open in the PI manuscript, given by Corollary 11.18
        k, degree = paper_pi_degree_C(pt1, C1)
        res.pi_degree = degree
        res.pi.update(source="Corollary 11.18", k=k, candidates=formula,
                      in_candidates=degree in formula)
    elif isinstance(formula, list):
        res.pi.update(candidates=formula, possible=formula)
    else:
        res.pi_degree = formula
        res.pi["manuscript"] = formula
    if name in ("D", "G") and E1.get("lattice_index"):
        idx = E1["lattice_index"]
        root = math.isqrt(idx)
        res.pi.update(lattice_index=idx, lattice=root if root * root == idx else None,
                      agrees=root * root == idx and root == formula, source="Lemma 11.19")
    if res.pi_degree is not None:
        res.rank = res.pi_degree ** 2

    # ---- center and ozone group (as in check 08), at both primes -------------------------
    if E1.get("box", 0) > MAX_BOX:
        res.error = (f"the roots of unity at this point have large order (box {E1['box']} > "
                     f"{MAX_BOX}); choose orders <= 12")
        return res
    ob, S, H = ozone_box(name, pt1, E1, C1, max(E1["box"], 6))
    ob2, S2, _ = ozone_box(name, pt2, E2, C2, ob.box, lower=False)
    res.box = ob.box
    res.center_dims = {ab: int(Z.shape[0]) for ab, Z in sorted(ob.center.items())}
    if show_center and ob.center:
        cg1, cg2 = center_generators(ob), center_generators(ob2)
        aligned = [(a, b) for a, b, _ in cg1] == [(a, b) for a, b, _ in cg2]
        res.center_gens_total = len(cg1)
        for idx_, (a, b, v) in enumerate(cg1):
            e1 = ob.bg.from_vec(a, b, v)
            e2 = ob2.bg.from_vec(a, b, cg2[idx_][2]) if aligned else None
            res.center_gens.append((a, b, element(nm, e1, e2), len(e1)))
    if S is None or len(S) > 20000:
        res.error = ("the center found in this box does not cut out a finite group of graded "
                     "automorphisms: the point may not be PI, or a larger box is needed")
        return res
    keys1 = {oz.key_bd((a, b)) for a, b, _ in S}
    keys2 = {oz.key_bd((a, b)) for a, b, _ in S2} if S2 is not None else set()
    elems = [(a, b) for a, b, _ in S]
    inv = invariant_factors([oz.order_of(g, P1) for g in elems])
    tor = [g for g, (_, _, gi) in zip(elems, S) if gi == 0]
    res.oz = dict(order=len(S), exact=H == keys1, lower=len(H or ()), upper=len(S),
                  second_prime_order=len(keys2), type=inv if len(S) > 1 else [],
                  torus=len(tor), torus_index=ob.torus_index(),
                  gamma_classes=len({gi for *_, gi in S}), paper_order=E1["order"])
    if res.pi_degree is not None:
        res.pi["oz_bound"] = len(S) <= res.pi_degree ** 2
        if name == "C":             # (PIdeg B)^2 / |Oz(B)| = [Q0 : Z0] = 27 (Corollary 11.18)
            q, r = divmod(res.pi_degree ** 2, len(S))
            res.pi["ratio"] = q if r == 0 else res.pi_degree ** 2 / len(S)
    elif res.pi.get("candidates"):
        res.pi["possible"] = [d for d in res.pi["candidates"] if d * d >= len(S)]
    cls = {oz.key_bd((a, b)): gi for a, b, gi in S}
    if len(S) > 1:
        for g in named_generators(elems, P1, nm, keys2):
            res.generators.append((nm.group_element_text(g, keys2, cls[oz.key_bd(g)], S2),
                                   oz.order_of(g, P1)))
    if len(S) <= list_elements:
        res.elements = [(nm.group_element_text(g, keys2, cls[oz.key_bd(g)], S2), oz.order_of(g, P1))
                        for g in sorted(elems, key=lambda g: oz.order_of(g, P1))]
    if not E1.get("restricted"):
        Nx, Ny = PD.NAKAYAMA[name][2], PD.NAKAYAMA[name][3]

        def nak(pt, P):
            return (np.array([[fp_eval(Nx[i, j], pt, P) for j in range(2)] for i in range(2)], dtype=np.int64),
                    np.array([[fp_eval(Ny[i, j], pt, P) for j in range(2)] for i in range(2)], dtype=np.int64))

        nu1, nu2 = nak(pt1, P1), nak(pt2, P2)
        res.nakayama = bd_string([nm(int(x), int(y)) for m1, m2 in zip(nu1, nu2)
                                  for x, y in zip(m1.reshape(-1), m2.reshape(-1))])
        res.nak_in_oz = oz.key_bd(nu1) in keys1
        res.calabi_yau = oz.key_bd(nu1) == oz.key_bd((np.eye(2, dtype=np.int64),) * 2)

    # ---- comparison with the paper --------------------------------------------------------
    res.paper_ref = E1["ref"] + (", " + E1["label"] if E1.get("label") else "")
    res.paper.append(("|Oz(B)| (Table 7)", E1["order"], len(S), len(S) == E1["order"]))
    if E1.get("type"):
        res.paper.append(("isomorphism type", type_text(E1["type"]), type_text(inv),
                          oz.same_abelian_type(elems, P1, E1["type"])))
    if E1.get("remark_K") is not None:
        res.paper.append(("|Oz(K(1,f,1))| (after Prop 11.30)", E1["remark_K"], len(S),
                          len(S) == E1["remark_K"]))
    if E1.get("remark_DG") is not None:
        res.paper.append(("|Oz(B)| (Remark 11.21)", E1["remark_DG"], len(S),
                          len(S) == E1["remark_DG"]))
    if not res.oz["exact"]:
        res.messages.append(f"the bounds did not meet up to box {ob.box}: "
                            f"{res.oz['lower']} <= |Oz(B)| <= {res.oz['upper']}")
    res.ok = res.oz["exact"]
    res.seconds = time.time() - start
    return res


def pi_text(res):
    """The PI degree lines of the text report."""
    pi, lines = res.pi, []
    if res.pi_degree is not None:
        if pi.get("lattice") is not None:
            lines.append(f"PI degree: sqrt([Z^4 : Λ]) = {pi['lattice']} (quantum torus of "
                         f"Lemma 11.19); the formula of the PI manuscript gives "
                         f"{pi['manuscript']}: {'agrees' if pi['agrees'] else 'DIFFERS'}")
        elif pi.get("source") == "Corollary 11.18":
            lines.append(f"PI degree: 9·ord(λ³) = 9·{pi['k']} = {res.pi_degree} (Corollary 11.18)")
            lines.append(f"  the PI manuscript leaves {_one_of(pi['candidates'])} (n = lcm(3, ord λ³)); "
                         f"{res.pi_degree} is {'one of them' if pi['in_candidates'] else 'NOT one of them'}")
        else:
            lines.append(f"PI degree: {res.pi_degree} (formula of the PI manuscript: "
                         f"{pi['formula']})")
        lines.append(f"  rank of B over Z(B) = PIdeg² = {res.rank}")
        if "oz_bound" in pi:
            lines.append(f"  |Oz(B)| <= PIdeg²: {'yes' if pi['oz_bound'] else 'NO'}")
        if "ratio" in pi:
            lines.append(f"  PIdeg²/|Oz(B)| = {pi['ratio']}; Corollary 11.18: [Q0 : Z0] = 27: "
                         f"{'agrees' if pi['ratio'] == 27 else 'DIFFERS'}")
    elif pi.get("candidates"):
        lines.append(f"PI degree: open in the PI manuscript, one of "
                     f"{', '.join(map(str, pi['candidates']))} ({pi['formula']})")
        if pi.get("possible") != pi["candidates"]:
            lines.append(f"  of these, PIdeg² >= |Oz(B)| leaves {', '.join(map(str, pi['possible']))}")
    return "\n".join(lines)


def print_report(res, out=None):
    """The result of compute() as text."""
    def w(line=""):
        print(line, file=out)

    for m in res.messages:
        w(m)
    if res.title:
        P1, P2 = res.primes
        w(res.title)
        w(f"(over F_{P1}, checked at F_{P2}; ζN is a fixed primitive N-th root of unity, all of "
          f"them powers of one generator, so ζ8² = ζ4; [n] is an element of F_{P1} without a "
          f"short name)")
        w("  parameters of B: " + ", ".join(f"{s} = {v}" for s, v in res.point))
    if res.relations:
        w("Relations:")
        for lhs, rhs in res.relations:
            w(f"  {lhs} = {rhs}")
    if res.pi:
        w(pi_text(res))
    if res.box is not None:
        w(f"\nCenter Z(B) in the bidegrees (a, b) with a, b <= {res.box}:")
        w("  nonzero in " + ", ".join(f"{ab}:{d}" for ab, d in res.center_dims.items())
          if res.center_dims else "  only the scalars")
        if res.center_gens:
            w(f"  algebra generators found there ({res.center_gens_total}):")
            for a, b, text, _ in res.center_gens[:12]:
                w(f"    ({a},{b})  {text}")
            if res.center_gens_total > 12:
                w(f"    … and {res.center_gens_total - 12} more")
    if res.oz:
        o = res.oz
        w("\nOzone group Oz(B):")
        if o["exact"]:
            w(f"  |Oz(B)| = {o['order']}  (upper bound from the center = group generated by "
              f"conjugations by normal elements, box {res.box})")
        else:
            w(f"  {o['lower']} <= |Oz(B)| <= {o['upper']}: the bounds did not meet up to box {res.box}")
        w(f"  at the second prime the upper bound has {o['second_prime_order']} "
          f"element{'s' * (o['second_prime_order'] != 1)}")
        w(f"  Oz(B) ≅ {type_text(o['type'])}")
        w(f"  Oz ∩ T: {o['torus']} element{'s' * (o['torus'] > 1)} (Lemma 11.2: [Z^r : Λ_Z] = "
          f"{o['torus_index']}), classes of Γ met: {o['gamma_classes']}")
        if res.generators:
            w("  generators:")
            for text, order in res.generators:
                w(f"    {text}   (order {order})")
    if res.nakayama is not None:
        w(f"\nNakayama automorphism (Table 2): {res.nakayama}")
        w(f"  in Oz(B) (Prop 11.7): {'yes' if res.nak_in_oz else 'NO'};  "
          f"B is {'' if res.calabi_yau else 'not '}Calabi-Yau at this point")
    if res.paper:
        w(f"\nThe paper at this point ({res.paper_ref}):")
        for label, expected, _, ok in res.paper:
            w(f"  {label} = {expected}: {'agrees' if ok else 'DIFFERS'}")
    if res.error:
        w(f"Error: {res.error}.")
        if res.usage and not res.relations:
            w(res.usage)


def explore(name, params="", primes=LARGE_PRIMES[:2], show_center=True):
    """compute() and print_report(); returns a short summary dict, or None on an error."""
    res = compute(name, params, primes=primes, show_center=show_center)
    print_report(res)
    if not res.oz:
        return None
    return {"order": res.oz["order"], "type": res.oz["type"], "exact": res.oz["exact"],
            "paper_order": res.oz["paper_order"],
            "second_prime_order": res.oz["second_prime_order"]}


# ------------------------------------------------------------------ own computations

class Scalar:
    """A scalar given at the two primes (Point.value)."""

    def __init__(self, c1, c2):
        self.c1, self.c2 = c1, c2


class PairEl:
    """An element of B at the chosen point, computed at the two primes at once:
    u = x1*y2 - 3*y2*x1, u**2, pt.value("z3")*u, ...  print(u) names the coefficients."""

    __slots__ = ("pt", "e1", "e2")

    def __init__(self, pt, e1, e2):
        self.pt, self.e1, self.e2 = pt, e1, e2

    def _pair(self, o):
        if isinstance(o, PairEl):
            return o.e1, o.e2
        if isinstance(o, Scalar):
            return self.e1 * 0 + o.c1, self.e2 * 0 + o.c2
        return self.e1 * 0 + o, self.e2 * 0 + o

    def __add__(self, o):
        a, b = self._pair(o)
        return PairEl(self.pt, self.e1 + a, self.e2 + b)

    __radd__ = __add__

    def __sub__(self, o):
        a, b = self._pair(o)
        return PairEl(self.pt, self.e1 - a, self.e2 - b)

    def __rsub__(self, o):
        a, b = self._pair(o)
        return PairEl(self.pt, a - self.e1, b - self.e2)

    def __neg__(self):
        return PairEl(self.pt, -self.e1, -self.e2)

    def __mul__(self, o):
        if isinstance(o, PairEl):
            return PairEl(self.pt, self.e1 * o.e1, self.e2 * o.e2)
        if isinstance(o, Scalar):
            return PairEl(self.pt, self.e1 * o.c1, self.e2 * o.c2)
        return PairEl(self.pt, self.e1 * o, self.e2 * o)

    def __rmul__(self, o):
        if isinstance(o, Scalar):
            return PairEl(self.pt, o.c1 * self.e1, o.c2 * self.e2)
        return PairEl(self.pt, o * self.e1, o * self.e2)

    def __pow__(self, n):
        return PairEl(self.pt, self.e1 ** n, self.e2 ** n)

    def __eq__(self, o):
        a, b = self._pair(o)
        return (self.e1 - a).is_zero() and (self.e2 - b).is_zero()

    __hash__ = None

    def is_zero(self):
        return self.e1.is_zero() and self.e2.is_zero()

    def __repr__(self):
        return self.pt.text(self)


class Point:
    """The algebra B of a family at chosen parameters, in its PBW basis over F_P and over
    F_P' at once, for computations of your own (see point())."""

    def __init__(self, name, params="", primes=LARGE_PRIMES[:2]):
        from zz14641.algebra import fp_algebra, gens_el
        name = name.strip().upper()
        if name not in SAMPLES:
            raise ValueError(f"{name} is not one of the 22 PI families of Section 11")
        self.name = name
        F1, F2 = MatchedField(primes[0]), MatchedField(primes[1])
        C1, C2 = c8.Ctx(F1), c8.Ctx(F2)
        if params.strip():
            spec1, spec2 = parse_params(name, params, F1), parse_params(name, params, F2)
        else:
            spec1 = spec2 = dict(SAMPLES[name][0])
        self.names = Names(F1, F2, field_order(name, spec1, F1))
        F1.namer = self.names.namer
        self.pt1, _ = c8.build(name, spec1, C1)
        F2.recorded = list(F1.log)
        self.pt2, _ = c8.build(name, spec2, C2)
        self.F1, self.F2 = F1, F2
        self.A1 = fp_algebra(FAMILIES[name], F1, self.pt1)
        self.A2 = fp_algebra(FAMILIES[name], F2, self.pt2)
        self.gens = tuple(PairEl(self, a, b) for a, b in zip(gens_el(self.A1), gens_el(self.A2)))
        self.x1, self.x2, self.y1, self.y2 = self.gens
        self.parameters = {str(s): self.names(v, self.pt2[s]) for s, v in self.pt1.items()}

    def value(self, text):
        """A scalar such as "z3", "-1/2" or "2*z8^3", at both primes."""
        return Scalar(parse_value(text, self.F1), parse_value(text, self.F2))

    def text(self, u, maxterms=None):
        items = sorted(u.e1.d.items(), reverse=True)
        if maxterms is not None:
            items = items[:maxterms]
        terms = [self.names.times(c, u.e2.d.get(e, 0), monomial(e)) if any(e)
                 else self.names(c, u.e2.d.get(e, 0)) for e, c in items]
        return join_terms(terms)

    def is_central(self, u):
        return all((u * g - g * u).is_zero() for g in self.gens)

    def commutator(self, u, v):
        return u * v - v * u


def point(name, params=""):
    """Point(name, params): the algebra at that point, for computations of your own."""
    return Point(name, params)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        print("families:", ", ".join(sorted(SAMPLES)))
        return 0
    name = argv[0]
    params = " ".join(argv[1:])
    if not params and name.strip().upper() in SAMPLES:
        usage(name.strip().upper())
        return 0
    res = compute(name, params)
    print_report(res)
    return 0 if res.ok and res.agrees else 1


if __name__ == "__main__":
    sys.exit(main())
