"""Check 01 - the presentations of Table 8.

* Diamond lemma (exact): the four degree-3 ambiguities y2 y1 x_s and
  y_i x2 x1 resolve for every family, identically in the parameters and for
  both admissible values of p (resp. q) when p^2+1, p^2+p+1 or q^2+1 = 0.
  By Bergman's diamond lemma the ordered monomials x1^a x2^b y1^c y2^d are a
  basis, so B has Hilbert series (1-t)^{-4} (Section 2 of the paper).
* Over F_P at random admissible points: dim B_n = C(n+3,3) for n <= 4 (5 in
  the full run) and dim W_i = 1,4,6,4,1 (Lemma 4.1).
* The mixed relations displayed in the text of the paper (Sections 2, 9, 10,
  11) agree with Table 8.
"""

from __future__ import annotations

import sys
from math import comb

from _common import Report, parse_args, rng_for, selected_families

from zz14641 import algebra, coeffs, quadratic
from zz14641.families import FAMILIES, f, g, h, p
from zz14641.fields import LARGE_PRIMES, PrimeField


OVERLAPS = [(3, 2, 0), (3, 2, 1), (2, 1, 0), (3, 1, 0)]   # y2y1x1, y2y1x2, y1x2x1, y2x2x1
LNAME = ("x1", "x2", "y1", "y2")

# Relations displayed in the text:  (family, substitutions, {(i, s): rhs}),
# rhs as a list of (coefficient, x-letter, y-letter) meaning sum c x_t y_j.
DISPLAYED = [
    ("Z", {}, {(1, 1): [(h, 1, 1), (h, 2, 2)], (2, 2): [(h * f, 1, 1), (-h, 2, 2)]}),
    ("Q", {}, {(1, 1): [(h, 1, 2)], (1, 2): [(h, 1, 1), (h, 2, 1), (h, 1, 2)],
               (2, 1): [(-h, 1, 1)], (2, 2): [(h, 1, 1), (-h, 1, 2), (h, 2, 2)]}),
    ("R", {}, {(1, 1): [(h, 1, 1), (h, 2, 1), (h, 1, 2)], (1, 2): [(h, 1, 2)],
               (2, 1): [(h, 2, 1)], (2, 2): [(-h, 2, 1), (-h, 1, 2), (h, 2, 2)]}),
    ("V", {}, {(1, 1): [(h, 2, 1), (h, 1, 2)], (1, 2): [(h, 2, 1)],
               (2, 1): [(-h, 1, 1), (h, 2, 1)], (2, 2): [(h, 2, 2)]}),
    ("E", {}, {(1, 1): [(h, 1, 2), (h, 2, 2)], (1, 2): [(h, 1, 2), (-h, 2, 2)],
               (2, 1): [(-h, 1, 1), (h, 2, 1)], (2, 2): [(h, 1, 1), (h, 2, 1)]}),
    ("K", {}, {(1, 1): [(h, 1, 1)], (2, 1): [(h, 1, 2)], (1, 2): [(h, 2, 2)],
               (2, 2): [(h * f, 2, 1)]}),
    ("L", {}, {(1, 1): [(h * f, 1, 2)], (2, 1): [(h * f, 1, 1)], (1, 2): [(h, 2, 2)],
               (2, 2): [(h, 2, 1)]}),
    ("B", {}, {(1, 1): [(h, 2, 2)], (1, 2): [(h, 1, 2)], (2, 1): [(-h, 2, 1)],
               (2, 2): [(h, 1, 1)]}),
    # Proposition 9.4: D(p=-1, h=1) = O(f=0, h=1)
    ("D", {p: -1, h: 1}, {(1, 1): [(1, 1, 1)], (1, 2): [(-1, 2, 1), (1, 1, 2)],
                          (2, 1): [(-1, 1, 2)], (2, 2): [(1, 1, 1), (1, 2, 2)]}),
    ("O", {f: 0, h: 1}, {(1, 1): [(1, 1, 1)], (1, 2): [(-1, 2, 1), (1, 1, 2)],
                         (2, 1): [(-1, 1, 2)], (2, 2): [(1, 1, 1), (1, 2, 2)]}),
    # Remark 10.16: Y(f, -1)
    ("Y", {h: -1}, {(1, 1): [(-1, 1, 1)], (2, 1): [(-1, 1, 2)],
                    (1, 2): [(1, 2, 1), (-f, 1, 1), (-1, 1, 2)],
                    (2, 2): [(1, 2, 2), (-1, 1, 1), (-f, 1, 2)]}),
    # Remark 11.31(iii): N(f=0)
    ("N", {f: 0}, {(1, 1): [(-g, 2, 1)], (2, 1): [(-g, 2, 2)], (1, 2): [(g, 1, 1)],
                   (2, 2): [(g, 1, 2)]}),
]


def main(argv=None):
    args = parse_args(__doc__, argv)
    rep = Report("Check 01: presentations, PBW basis, Hilbert series, Koszul spaces",
                 verbose=not args.quiet)
    fams = selected_families(args)

    # ---- diamond lemma, exact -------------------------------------------------
    for name in fams:
        fam = FAMILIES[name]
        A = algebra.PBWAlgebra(fam, coeffs.ExactCoeffs(fam))
        ok = True
        bad = []
        for w in OVERLAPS:
            left = algebra.reduce_word(A, w, first=0)
            right = algebra.reduce_word(A, w, first=1)
            if not A.equal(left, right):
                ok = False
                bad.append("".join(LNAME[l] for l in w))
        rep.check(f"{name}: diamond lemma, all degree-3 ambiguities resolve (exact)",
                  ok, "unresolved: " + ",".join(bad) if bad else "")

    # ---- Hilbert function and Koszul spaces over F_P ------------------------------
    nmax = 4 if args.quick else 5
    primes = LARGE_PRIMES[:1] if args.quick else LARGE_PRIMES[:2]
    for P in primes:
        F = PrimeField(P)
        rng = rng_for(args, f"hilb{P}")
        for name in fams:
            fam = FAMILIES[name]
            pt = fam.fp_point(F, rng)
            R = quadratic.relation_matrix_fp(fam, pt, P)
            dims = quadratic.hilbert_dims(R, P, nmax)
            expect = [comb(n + 3, 3) for n in range(nmax + 1)]
            rep.check(f"{name}: dim B_n = C(n+3,3) for n<={nmax} over F_{P}",
                      dims == expect, f"{dims}")
            W = [quadratic.koszul_space(R, P, n).shape[0] for n in range(5)]
            rep.check(f"{name}: Lemma 4.1, dim W_i = 1,4,6,4,1 over F_{P}",
                      W == [1, 4, 6, 4, 1], f"{W}")

    # ---- relations displayed in the text ------------------------------------------
    for name, subs, rels in DISPLAYED:
        fam = FAMILIES[name]
        C = coeffs.ExactCoeffs(fam, subs={k: v for k, v in subs.items() if k in fam.params
                                          and k not in fam.minpoly})
        A = algebra.PBWAlgebra(fam, C)
        ok = True
        for (i, s), rhs in rels.items():
            lhs = A.mul(A.gen(f"y{i}"), A.gen(f"x{s}"))
            r = A.lin(*[(sp_sub(c, subs), A.mul(A.gen(f"x{t}"), A.gen(f"y{j}")))
                        for c, t, j in rhs])
            if not A.equal(lhs, r):
                ok = False
        label = name + ("" if not subs else "(" + ",".join(f"{k}={v}" for k, v in subs.items()) + ")")
        rep.check(f"{label}: mixed relations displayed in the text agree with Table 8", ok)

    return rep.summary()


def sp_sub(c, subs):
    import sympy as sp
    return sp.sympify(c).subs(subs)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
