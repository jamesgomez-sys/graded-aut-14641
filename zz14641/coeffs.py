"""Coefficient fields used by the PBW engine.

* ``FpCoeffs``  - the prime field F_P at a given parameter point;
* ``ExactCoeffs`` - the exact field  Q(free parameters)[t]/(m(t)), where t is
  the parameter subject to a quadratic minimal polynomial m (p^2+1, p^2+p+1
  or q^2+1), or simply Q(free parameters) when there is none.  An identity
  that holds in this field holds for *both* admissible values of t, and for
  all values of the free parameters at which the denominators do not vanish.
"""

from __future__ import annotations

import sympy as sp
from sympy import QQ
from sympy.polys.fields import field as sp_field

from .families import fp_eval


class FpCoeffs:
    """F_P with the family parameters specialised at ``point``."""

    exact = False

    def __init__(self, P: int, point: dict):
        self.P = P
        self.point = dict(point)
        self.zero = 0
        self.one = 1

    def add(self, a, b):
        return (a + b) % self.P

    def sub(self, a, b):
        return (a - b) % self.P

    def mul(self, a, b):
        return a * b % self.P

    def neg(self, a):
        return (-a) % self.P

    def inv(self, a):
        return pow(a % self.P, self.P - 2, self.P)

    def is_zero(self, a):
        return a % self.P == 0

    def from_int(self, n):
        return n % self.P

    def from_expr(self, expr):
        return fp_eval(expr, self.point, self.P)

    def __repr__(self):
        return f"FpCoeffs(P={self.P}, point={self.point})"


class ExactCoeffs:
    """Q(free params)[t]/(t^2 + m1 t + m0), elements stored as pairs (a0, a1)."""

    exact = True

    def __init__(self, fam, subs=None):
        """``subs`` optionally fixes some free parameters to exact rational
        values (e.g. {f: 0} for a special member)."""
        subs = dict(subs or {})
        self.subs = subs
        self.t = None
        mp = None
        for sym, poly in fam.minpoly.items():
            if self.t is not None:
                raise NotImplementedError("one constrained parameter at most")
            self.t, mp = sym, sp.Poly(poly, sym)
        self.free = [s for s in fam.params if s not in fam.minpoly and s not in subs]
        names = ",".join(s.name for s in self.free) or "dummy_"
        self.K, *gens = sp_field(names, QQ)
        self.gens = dict(zip(self.free, gens)) if self.free else {}
        if mp is not None:
            c = mp.all_coeffs()                 # [1, m1, m0]
            assert len(c) == 3 and c[0] == 1
            self.m1 = self.K.from_expr(sp.sympify(c[1])) if c[1] != 0 else self.K.zero
            self.m0 = self.K.from_expr(sp.sympify(c[2]))
        else:
            self.m1 = self.m0 = None
        self.zero = (self.K.zero, self.K.zero)
        self.one = (self.K.one, self.K.zero)

    # ---- field operations ------------------------------------------------
    def add(self, a, b):
        return (a[0] + b[0], a[1] + b[1])

    def sub(self, a, b):
        return (a[0] - b[0], a[1] - b[1])

    def neg(self, a):
        return (-a[0], -a[1])

    def mul(self, a, b):
        if self.t is None:
            return (a[0] * b[0], self.K.zero)
        a0, a1 = a
        b0, b1 = b
        c2 = a1 * b1
        return (a0 * b0 - self.m0 * c2, a0 * b1 + a1 * b0 - self.m1 * c2)

    def inv(self, a):
        a0, a1 = a
        if self.t is None:
            return (1 / a0, self.K.zero)
        N = a0 * a0 - self.m1 * a0 * a1 + self.m0 * a1 * a1
        return ((a0 - self.m1 * a1) / N, -a1 / N)

    def is_zero(self, a):
        return a[0] == 0 and a[1] == 0

    def from_int(self, n):
        return (self.K(n), self.K.zero)

    # ---- conversion from SymPy expressions --------------------------------
    def from_expr(self, expr):
        e = sp.sympify(expr).subs(self.subs)
        e = sp.together(e)
        num, den = sp.fraction(e)
        return self.mul(self._poly(num), self.inv(self._poly(den)))

    def _poly(self, expr):
        expr = sp.expand(expr)
        if self.t is None:
            return (self.K.from_expr(expr), self.K.zero)
        # reduce modulo the minimal polynomial in t
        pol = sp.Poly(expr, self.t)
        res = self.zero
        tpow = self.one
        tt = (self.K.zero, self.K.one)
        coeffs = pol.all_coeffs()[::-1]          # constant term first
        for k, c in enumerate(coeffs):
            if c != 0:
                res = self.add(res, self.mul((self.K.from_expr(c), self.K.zero), tpow))
            tpow = self.mul(tpow, tt)
        return res

    def to_expr(self, a):
        e0, e1 = a[0].as_expr(), a[1].as_expr()
        if self.t is None:
            return sp.simplify(e0)
        return sp.simplify(e0 + e1 * self.t)

    def __repr__(self):
        return f"ExactCoeffs(free={self.free}, t={self.t}, subs={self.subs})"
