"""Exact comparison of parameter loci with Groebner bases (SymPy).

A locus is the zero set, inside the admissible parameter range, of a list of
polynomials.  The admissible range of a family is cut out by its minimal
polynomial (if any) and the conditions  nonzero != 0  (Rabinowitsch trick).
"""

from __future__ import annotations

from functools import reduce

import sympy as sp

_T, _S = sp.symbols("_rab_t _rab_s")


def numerators(exprs):
    out = []
    for e in exprs:
        num = sp.expand(sp.numer(sp.together(sp.sympify(e))))
        if num != 0:
            out.append(num)
    return out


def _context(fam):
    gens = list(fam.params)
    base = [sp.expand(mp) for mp in fam.minpoly.values()]
    N = reduce(lambda a, b: a * b, fam.nonzero, sp.Integer(1))
    return gens, base, sp.expand(N)


def is_empty(fam, polys, extra_nonzero=()):
    """Is V(polys) empty in the admissible range?"""
    gens, base, N = _context(fam)
    for e in extra_nonzero:
        N = sp.expand(N * e)
    G = sp.groebner(numerators(polys) + base + [1 - _T * N], *gens, _T, order="grevlex")
    return list(G.exprs) == [1]


def vanishes_on(fam, poly, polys, extra_nonzero=()):
    """Does ``poly`` vanish on V(polys) in the admissible range?"""
    gens, base, N = _context(fam)
    for e in extra_nonzero:
        N = sp.expand(N * e)
    pnum = numerators([poly])
    if not pnum:
        return True
    G = sp.groebner(numerators(polys) + base + [1 - _T * N, 1 - _S * pnum[0]],
                    *gens, _T, _S, order="grevlex")
    return list(G.exprs) == [1]


def same_zero_set(fam, polys1, polys2):
    """V(polys1) = V(polys2) in the admissible range (conjunctions)."""
    return (all(vanishes_on(fam, a, polys2) for a in numerators(polys1))
            and all(vanishes_on(fam, b, polys1) for b in numerators(polys2)))


def union_poly(polys):
    """The product of the polynomials (a union of hypersurfaces)."""
    return reduce(lambda a, b: a * b, numerators(polys), sp.Integer(1))
