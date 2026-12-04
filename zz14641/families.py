"""The 26 families of Zhang--Zhang, as listed in Table 8 of the paper (P, Q and S0).

Each family B has generators x1, x2, y1, y2 and relations

    x2 x1 = q12 x1 x2 + q11 x1^2,      y2 y1 = p12 y1 y2 + p11 y1^2,
    y_i x_s = sum_{j,t} a_{ijst} x_t y_j      (i, s = 1, 2),

with Q = (q12, q11), P = (p12, p11) and Sigma = h * S0 (Sigma = S0 in N).
Row r = (i, s) of Sigma, ordered (1,1),(1,2),(2,1),(2,2), gives the
coefficients of y_i x_s in the basis x1y1, x2y1, x1y2, x2y2, i.e. the
column (j, t) is ordered (1,1),(1,2),(2,1),(2,2) as well.

Blocks:  Sigma_ij = (a_{ijst})_{s,t}  and  M_st = (a_{ijst})_{i,j}.
"""

from __future__ import annotations

import random

import sympy as sp

h, p, q, f, g = sp.symbols("h p q f g")
SYMBOLS = {"h": h, "p": p, "q": q, "f": f, "g": g}

OMEGA = sp.Rational(-1, 2) + sp.sqrt(3) * sp.I / 2      # primitive cube root of 1


class Family:
    """Data of one family (one row of Table 8)."""

    def __init__(self, name, P, Q, S0, params, minpoly=None, nonzero=(),
                 twist=True, remark=""):
        self.name = name
        self.P = tuple(sp.sympify(v) for v in P)          # (p12, p11)
        self.Q = tuple(sp.sympify(v) for v in Q)          # (q12, q11)
        self.S0 = sp.Matrix(S0)
        self.params = tuple(params)                       # free symbols, in order
        self.minpoly = dict(minpoly or {})                # symbol -> polynomial
        self.nonzero = tuple(sp.sympify(e) for e in nonzero)
        self.twist = twist                                # Sigma = h*S0 ?
        self.remark = remark

    def __repr__(self):
        return f"Family({self.name})"

    # ---- matrices -------------------------------------------------------
    @property
    def Sigma(self):
        return h * self.S0 if self.twist else self.S0

    def a(self, i, j, s, t, Sigma=None):
        """a_{ijst} with 1-based indices."""
        Sig = self.Sigma if Sigma is None else Sigma
        return Sig[2 * (i - 1) + (s - 1), 2 * (j - 1) + (t - 1)]

    def Sigma_block(self, i, j, Sigma=None):
        Sig = self.Sigma if Sigma is None else Sigma
        return sp.Matrix(2, 2, lambda s, t: self.a(i, j, s + 1, t + 1, Sig))

    def M_block(self, s, t, Sigma=None):
        Sig = self.Sigma if Sigma is None else Sigma
        return sp.Matrix(2, 2, lambda i, j: self.a(i + 1, j + 1, s, t, Sig))

    # ---- exact specializations of the constrained parameters ------------
    def algebraic_values(self):
        """List of substitutions for the parameters subject to a minimal
        polynomial (both admissible values), e.g. [{p: I}, {p: -I}]."""
        subs = [{}]
        for sym, mp in self.minpoly.items():
            roots = sp.roots(sp.Poly(mp, sym), multiple=True)
            subs = [{**s, sym: r} for s in subs for r in roots]
        return subs

    def is_zero(self, expr) -> bool:
        """Exact test: does expr vanish identically in the free parameters,
        for every admissible value of the constrained ones?"""
        expr = sp.sympify(expr)
        for sub in self.algebraic_values():
            e = sp.together(sp.expand(expr.subs(sub)))
            num = sp.expand(sp.numer(e))
            if num != 0:
                num = sp.nsimplify(sp.expand(sp.simplify(num)))
                if sp.expand(num) != 0:
                    return False
        return True

    def free_params(self):
        """Parameters not fixed by a minimal polynomial."""
        return tuple(s for s in self.params if s not in self.minpoly)

    # ---- points over F_P ------------------------------------------------
    def fp_point(self, F, rng: random.Random, fixed=None):
        """A random admissible point with values in F_P (dict symbol -> int).

        ``fixed`` may prescribe some values.  Constrained parameters are
        chosen among the roots of their minimal polynomial in F_P."""
        fixed = dict(fixed or {})
        for _ in range(1000):
            pt = {}
            for sym in self.params:
                if sym in fixed:
                    pt[sym] = fixed[sym] % F.P
                elif sym in self.minpoly:
                    rts = roots_mod(self.minpoly[sym], sym, F)
                    if not rts:
                        raise ValueError(f"{self.name}: no root of {self.minpoly[sym]} in {F}")
                    pt[sym] = rng.choice(rts)
                else:
                    pt[sym] = F.random_nonzero(rng)
            if all(fp_eval(e, pt, F.P) != 0 for e in self.nonzero):
                return pt
        raise RuntimeError("could not find an admissible point")


def roots_mod(poly, sym, F):
    """Roots in F_P of a univariate integer polynomial (brute force is not
    needed: the minimal polynomials here are x^2+1 and x^2+x+1)."""
    P = F.P
    co = [int(c) for c in sp.Poly(poly, sym).all_coeffs()]
    if len(co) == 3:
        a, b, c = co
        disc = (b * b - 4 * a * c) % P
        r = F.sqrt(disc)
        if r is None:
            return []
        inv2a = F.inv(2 * a)
        return sorted({(-b + r) * inv2a % P, (-b - r) * inv2a % P})
    raise NotImplementedError


def fp_eval(expr, point, P: int) -> int:
    """Evaluate a rational expression with integer coefficients at a point of
    F_P^n (dict symbol -> int)."""
    e = sp.together(sp.sympify(expr))
    num, den = sp.fraction(e)
    syms = sorted(e.free_symbols, key=lambda s: s.name)
    vals = [point[s] % P for s in syms]

    def ev(poly_expr):
        if not syms:
            r = sp.Rational(poly_expr)
            return int(r.p) * pow(int(r.q), P - 2, P) % P
        pol = sp.Poly(poly_expr, *syms)
        tot = 0
        for monom, coeff in pol.terms():
            c = sp.Rational(coeff)
            term = int(c.p) * pow(int(c.q), P - 2, P) % P
            for v, k in zip(vals, monom):
                term = term * pow(v, k, P) % P
            tot = (tot + term) % P
        return tot

    n, d = ev(num), ev(den)
    if d == 0:
        raise ZeroDivisionError(f"denominator of {expr} vanishes at {point}")
    return n * pow(d, P - 2, P) % P


def fp_matrix(M, point, P):
    import numpy as np
    M = sp.Matrix(M)
    return np.array([[fp_eval(M[i, j], point, P) for j in range(M.cols)]
                     for i in range(M.rows)], dtype=np.int64)


# --------------------------------------------------------------------------
# Table 8
# --------------------------------------------------------------------------

FAMILIES = {}


def _add(name, P, Q, S0, params, **kw):
    FAMILIES[name] = Family(name, P, Q, S0, params, **kw)


_add("A", (1, 1), (1, 0),
     [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, -2, -1, 1]], (h,), nonzero=(h,))
_add("B", (p, 0), (p, 0),
     [[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0]], (p, h),
     minpoly={p: p**2 + 1}, nonzero=(h,))
_add("C", (p, 0), (p, 0),
     [[-1, p**2, 1, -p], [-p, 1, 1, -p], [-p, -2 * p**2, p, -p], [-p, p**2, 1, -1]], (p, h),
     minpoly={p: p**2 + p + 1}, nonzero=(h,))
_add("D", (p, 0), (-1, 0),
     [[-p, 0, 0, 0], [0, -p**2, 1, 0], [0, 0, p, 0], [1, 0, 0, 1]], (p, h),
     nonzero=(p, h))
_add("E", (p, 0), (-1, 0),
     [[0, 0, 1, 1], [0, 0, 1, -1], [-1, 1, 0, 0], [1, 1, 0, 0]], (p, h),
     minpoly={p: p**2 + 1}, nonzero=(h,))
_add("F", (p, 0), (-1, 0),
     [[-1, -p, 1, -1], [-p, 1, 1, 1], [-p, p, p, 1], [-p, -p, 1, -p]], (p, h),
     minpoly={p: p**2 + 1}, nonzero=(h,))
_add("G", (p, 0), (1, 0),
     [[p, 0, 0, 0], [p, p**2, 1, 0], [0, 0, p, 0], [f, 0, -1, 1]], (p, f, h),
     nonzero=(p, p - 1, p + 1, f, h))
_add("H", (-1, 0), (1, 1),
     [[0, 0, 1, 0], [0, 0, f, 1], [1, 0, 0, 0], [f, 1, 0, 0]], (f, h), nonzero=(h,))
_add("I", (-1, 0), (q, 0),
     [[-q, -q, 1, -q], [1, 1, 1, -q], [1, q, q, -q], [-1, -q, 1, -1]], (q, h),
     minpoly={q: q**2 + 1}, nonzero=(h,))
_add("J", (-1, 0), (q, 0),
     [[0, 1, 0, 1], [-1, 0, 1, 0], [0, 1, 0, -1], [1, 0, 1, 0]], (q, h),
     minpoly={q: q**2 + 1}, nonzero=(h,))
_add("K", (-1, 0), (q, 0),
     [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, f, 0, 0]], (q, f, h),
     nonzero=(q, f, h))
_add("L", (-1, 0), (q, 0),
     [[0, 0, f, 0], [0, 0, 0, 1], [f, 0, 0, 0], [0, 1, 0, 0]], (q, f, h),
     nonzero=(q, f, h))
_add("M", (-1, 0), (-1, 0),
     [[0, 1, 1, 0], [f, 0, 0, -1], [1, 0, 0, -1], [0, -1, -f, 0]], (f, h),
     nonzero=(f - 1, h))
_add("N", (-1, 0), (-1, 0),
     [[0, -g, 0, f], [g, 0, f, 0], [0, f, 0, -g], [f, 0, g, 0]], (f, g),
     nonzero=(f**2 - g**2,), twist=False)
_add("O", (-1, 0), (-1, 0),
     [[1, 0, 0, f], [0, -1, 1, 0], [0, f, -1, 0], [1, 0, 0, 1]], (f, h),
     nonzero=(f - 1, h))
_add("P", (-1, 0), (-1, 0),
     [[0, 0, 1, f], [0, 0, 1, 1], [1, -f, 0, 0], [-1, 1, 0, 0]], (f, h),
     nonzero=(f - 1, h))
_add("Q", (-1, 0), (-1, 0),
     [[0, 0, 1, 0], [1, 1, 1, 0], [-1, 0, 0, 0], [1, 0, -1, 1]], (h,), nonzero=(h,))
_add("R", (-1, 0), (-1, 0),
     [[1, 1, 1, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, -1, -1, 1]], (h,), nonzero=(h,))
_add("S", (-1, 0), (-1, 0),
     [[-1, 1, 1, 1], [1, -1, 1, 1], [1, 1, -1, 1], [1, 1, 1, -1]], (h,), nonzero=(h,))
_add("T", (-1, 0), (-1, 0),
     [[-1, 1, 1, 1], [1, -1, 1, 1], [1, 1, 1, -1], [1, 1, -1, 1]], (h,), nonzero=(h,))
_add("U", (-1, 0), (-1, 0),
     [[-1, 1, 1, 1], [1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1]], (h,), nonzero=(h,))
_add("V", (-1, 0), (1, 0),
     [[0, 1, 1, 0], [0, 1, 0, 0], [-1, 1, 0, 0], [0, 0, 0, 1]], (h,), nonzero=(h,))
_add("W", (-1, 0), (1, 0),
     [[0, f, 1, 0], [1, 0, 0, -1], [1, 0, 0, f], [0, -1, 1, 0]], (f, h),
     nonzero=(f + 1, h))
_add("X", (-1, 0), (1, 0),
     [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 0, 0], [1, 1, 0, 0]], (h,), nonzero=(h,))
_add("Y", (-1, 0), (1, 0),
     [[1, 0, 0, 0], [f, -1, 1, 0], [0, 0, 1, 0], [1, 0, f, -1]], (f, h), nonzero=(h,))
_add("Z", (1, 0), (-1, 0),
     [[1, 0, 0, 1], [0, 1, 1, 0], [0, f, -1, 0], [f, 0, 0, -1]], (f, h),
     nonzero=(f, f + 1, h))

NAMES = tuple(sorted(FAMILIES))
assert len(NAMES) == 26


def family(name: str) -> Family:
    return FAMILIES[name]


def specialize(fam: Family, values: dict) -> dict:
    """Helper: exact values for constrained symbols merged with ``values``."""
    out = dict(values)
    return out
