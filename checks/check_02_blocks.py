"""Check 02 - the 2x2 blocks Sigma_ij, M_st and their commutants.

* Table 1 (two non-commuting blocks): every block listed equals the block
  read off Table 8 (h = 1), the commutator AB - BA is as printed, and the
  commutant of the four blocks of that side is K*I in the admissible range.
* "Remaining sides" in the proof of Theorem 5.1: blocks and commutants.
All computations are exact (SymPy).
"""

from __future__ import annotations

import sys

import sympy as sp

from _common import Report, parse_args

from zz14641.families import FAMILIES, f, g, h, p, q

Mat = sp.Matrix
I2 = sp.eye(2)
S = Mat([[0, 1], [1, 0]])
J = Mat([[0, -1], [1, 0]])
E = Mat([[0, 0], [1, 0]])
Zr = sp.zeros(2)
M2 = [sp.diag(1, 0), sp.diag(0, 1), Mat([[0, 1], [0, 0]]), E]   # all of M_2


def blk(fam, kind, a, b):
    """Block at h = 1:  kind 'S' -> Sigma_ab,  'M' -> M_ab."""
    S0 = fam.S0
    return fam.Sigma_block(a, b, S0) if kind == "S" else fam.M_block(a, b, S0)


def side_blocks(fam, side):
    kind = "S" if side == "x" else "M"
    return [blk(fam, kind, a, b) for a in (1, 2) for b in (1, 2)]


def commutant(blocks, subs=None):
    """Exact basis of {X in M_2 : XB = BX for all B} (generic in the symbols
    that remain after ``subs``)."""
    xs = sp.symbols("c0:4")
    X = Mat([[xs[0], xs[1]], [xs[2], xs[3]]])
    eqs = []
    for B in blocks:
        B = B.subs(subs or {})
        eqs += list(X * B - B * X)
    A = sp.Matrix([[sp.diff(e, v) for v in xs] for e in eqs])
    return [Mat(2, 2, list(v)) for v in A.nullspace(simplify=True)]


def same_span(basis, target):
    """Do the 2x2 matrices in basis and target span the same space?"""
    flat = lambda L: sp.Matrix([list(m) for m in L]) if L else sp.zeros(0, 4)
    A, B = flat(basis), flat(target)
    rA, rB = A.rank(simplify=True), B.rank(simplify=True)
    return rA == rB and sp.Matrix.vstack(A, B).rank(simplify=True) == rA


TABLE1 = [
    ("A", "y", ("M", 2, 1), [[0, 1], [0, -1]], ("M", 2, 2), [[1, 0], [-2, 1]], [[-2, 0], [2, 2]]),
    ("A", "x", ("S", 1, 2), [[0, 0], [1, 0]], ("S", 2, 1), [[0, 0], [0, -2]], [[0, 0], [2, 0]]),
    ("B", "y", ("M", 1, 2), [[0, 1], [-1, 0]], ("M", 2, 1), [[0, 1], [1, 0]], [[2, 0], [0, -2]]),
    ("B", "x", ("S", 1, 2), [[0, 1], [1, 0]], ("S", 2, 1), [[0, -1], [1, 0]], [[2, 0], [0, -2]]),
    ("C", "y", ("M", 1, 1), [[-1, 1], [-p, p]], ("M", 2, 2), [[1, -p], [p**2, -1]], [[0, -3], [-3 * p, 0]]),
    ("C", "x", ("S", 1, 1), [[-1, p**2], [-p, 1]], ("S", 1, 2), [[1, -p], [1, -p]], [[0, 3 * p], [3, 0]]),
    ("D", "y", ("M", 1, 1), [[-p, 0], [0, p]], ("M", 2, 1), [[0, 1], [1, 0]], [[0, -2 * p], [2 * p, 0]]),
    ("D", "x", ("S", 1, 2), [[0, 0], [1, 0]], ("S", 2, 2), [[p, 0], [0, 1]], [[0, 0], [p - 1, 0]]),
    ("E", "y", ("M", 1, 1), [[0, 1], [-1, 0]], ("M", 1, 2), [[0, 1], [1, 0]], [[2, 0], [0, -2]]),
    ("E", "x", ("S", 1, 2), [[1, 1], [1, -1]], ("S", 2, 1), [[-1, 1], [1, 1]], [[0, 4], [-4, 0]]),
    ("F", "y", ("M", 1, 1), [[-1, 1], [-p, p]], ("M", 1, 2), [[-p, -1], [p, 1]], [[0, 2 * (p + 1)], [2 * (p - 1), 0]]),
    ("F", "x", ("S", 1, 1), [[-1, -p], [-p, 1]], ("S", 2, 2), [[p, 1], [1, -p]], [[0, -4], [4, 0]]),
    ("G", "y", ("M", 2, 1), [[p, 1], [f, -1]], ("M", 2, 2), [[p**2, 0], [0, 1]], [[0, 1 - p**2], [f * (p**2 - 1), 0]]),
    ("G", "x", ("S", 1, 2), [[0, 0], [1, 0]], ("S", 2, 2), [[p, 0], [-1, 1]], [[0, 0], [p - 1, 0]]),
    ("I", "y", ("M", 1, 1), [[-q, 1], [1, q]], ("M", 2, 2), [[1, -q], [-q, -1]], [[0, -4], [4, 0]]),
    ("I", "x", ("S", 1, 1), [[-q, -q], [1, 1]], ("S", 1, 2), [[1, -q], [1, -q]], [[0, 2 * (q - 1)], [2 * (q + 1), 0]]),
    ("J", "y", ("M", 1, 2), [[1, 1], [1, -1]], ("M", 2, 1), [[-1, 1], [1, 1]], [[0, 4], [-4, 0]]),
    ("J", "x", ("S", 1, 1), [[0, 1], [-1, 0]], ("S", 1, 2), [[0, 1], [1, 0]], [[2, 0], [0, -2]]),
    ("M", "y", ("M", 1, 1), [[0, 1], [1, 0]], ("M", 1, 2), [[1, 0], [0, -1]], [[0, -2], [2, 0]]),
    ("M", "x", ("S", 1, 1), [[0, 1], [f, 0]], ("S", 1, 2), [[1, 0], [0, -1]], [[0, -2], [2 * f, 0]]),
    ("N", "x", ("S", 1, 1), [[0, -g], [g, 0]], ("S", 1, 2), [[0, f], [f, 0]], [[-2 * f * g, 0], [0, 2 * f * g]]),
    ("O", "y", ("M", 1, 1), [[1, 0], [0, -1]], ("M", 2, 1), [[0, 1], [1, 0]], [[0, 2], [-2, 0]]),
    ("O", "x", ("S", 1, 1), [[1, 0], [0, -1]], ("S", 1, 2), [[0, f], [1, 0]], [[0, 2 * f], [-2, 0]]),
    ("P", "y", ("M", 1, 1), [[0, 1], [1, 0]], ("M", 2, 1), [[0, 1], [-1, 0]], [[-2, 0], [0, 2]]),
    ("Q", "y", ("M", 1, 1), [[0, 1], [-1, 0]], ("M", 2, 1), [[1, 1], [1, -1]], [[2, -2], [-2, -2]]),
    ("Q", "x", ("S", 1, 1), [[0, 0], [1, 1]], ("S", 1, 2), [[1, 0], [1, 0]], [[0, 0], [2, 0]]),
    ("R", "y", ("M", 1, 1), [[1, 1], [0, 0]], ("M", 2, 2), [[0, 0], [-1, 1]], [[-1, 1], [1, 1]]),
    ("R", "x", ("S", 1, 1), [[1, 1], [0, 0]], ("S", 2, 2), [[0, 0], [-1, 1]], [[-1, 1], [1, 1]]),
    ("T", "y", ("M", 1, 1), [[-1, 1], [1, 1]], ("M", 1, 2), [[1, 1], [1, -1]], [[0, -4], [4, 0]]),
    ("U", "x", ("S", 1, 1), [[-1, 1], [1, 1]], ("S", 1, 2), [[1, 1], [1, -1]], [[0, -4], [4, 0]]),
    ("V", "y", ("M", 1, 1), [[0, 1], [-1, 0]], ("M", 1, 2), [[1, 0], [1, 0]], [[1, -1], [-1, -1]]),
    ("V", "x", ("S", 1, 1), [[0, 1], [0, 1]], ("S", 2, 2), [[0, 0], [0, 1]], [[0, 1], [0, 0]]),
    ("W", "x", ("S", 1, 1), [[0, f], [1, 0]], ("S", 1, 2), [[1, 0], [0, -1]], [[0, -2 * f], [2, 0]]),
    ("Y", "x", ("S", 1, 2), [[0, 0], [1, 0]], ("S", 2, 2), [[1, 0], [f, -1]], [[0, 0], [2, 0]]),
    ("Z", "y", ("M", 1, 1), [[1, 0], [0, -1]], ("M", 1, 2), [[0, 1], [f, 0]], [[0, 2], [-2 * f, 0]]),
]

# Where the printed commutator may vanish inside the admissible range, the
# paper treats the parameter value separately (proof of Theorem 5.1).
SPECIAL = {("D", "x"): {p: 1}, ("N", "x"): None}

# "Remaining sides" of the proof of Theorem 5.1: (family, side, subs,
# {block: matrix}, commutant basis)
REMAINING = [
    ("H", "y", {}, {("M", 1, 1): S, ("M", 2, 2): S, ("M", 2, 1): f * S, ("M", 1, 2): Zr}, [I2, S]),
    ("H", "x", {}, {("S", 1, 2): I2 + f * E, ("S", 2, 1): I2 + f * E, ("S", 1, 1): Zr, ("S", 2, 2): Zr}, [I2, E]),
    ("H", "x", {f: 0}, {}, M2),
    ("K", "y", {}, {("M", 1, 1): I2, ("M", 2, 2): Mat([[0, 1], [f, 0]]), ("M", 1, 2): Zr, ("M", 2, 1): Zr},
     [I2, Mat([[0, 1], [f, 0]])]),
    ("K", "x", {}, {("S", 1, 1): sp.diag(1, 0), ("S", 2, 2): sp.diag(1, 0), ("S", 1, 2): sp.diag(0, 1),
                    ("S", 2, 1): sp.diag(0, f)}, [sp.diag(1, 0), sp.diag(0, 1)]),
    ("L", "y", {}, {("M", 1, 1): f * S, ("M", 2, 2): S, ("M", 1, 2): Zr, ("M", 2, 1): Zr}, [I2, S]),
    ("L", "x", {}, {("S", 1, 2): sp.diag(f, 1), ("S", 2, 1): sp.diag(f, 1), ("S", 1, 1): Zr, ("S", 2, 2): Zr},
     [sp.diag(1, 0), sp.diag(0, 1)]),
    ("L", "x", {f: 1}, {}, M2),
    ("N", "y", {}, {("M", 1, 2): -g * I2 + f * S, ("M", 2, 1): g * I2 + f * S, ("M", 1, 1): Zr, ("M", 2, 2): Zr},
     [I2, S]),
    ("N", "y", {f: 0}, {}, M2),
    ("N", "x", {f: 0}, {("S", 1, 1): g * J, ("S", 2, 2): g * J, ("S", 1, 2): Zr, ("S", 2, 1): Zr}, [I2, J]),
    ("N", "x", {g: 0}, {("S", 1, 2): f * S, ("S", 2, 1): f * S, ("S", 1, 1): Zr, ("S", 2, 2): Zr}, [I2, S]),
    ("P", "x", {}, {("S", 1, 2): I2 + Mat([[0, f], [1, 0]]), ("S", 2, 1): I2 - Mat([[0, f], [1, 0]]),
                    ("S", 1, 1): Zr, ("S", 2, 2): Zr}, [I2, Mat([[0, f], [1, 0]])]),
    ("S", "x", {}, {}, [I2, S]),
    ("S", "y", {}, {}, [I2, S]),
    ("T", "x", {}, {}, [I2, S]),
    ("U", "y", {}, {}, [I2, S]),
    ("W", "y", {}, {("M", 1, 1): S, ("M", 1, 2): f * I2, ("M", 2, 1): I2, ("M", 2, 2): -S}, [I2, S]),
    ("X", "y", {}, {("M", 1, 1): S, ("M", 2, 1): S, ("M", 2, 2): S, ("M", 1, 2): Zr}, [I2, S]),
    ("Y", "y", {}, {("M", 1, 1): I2, ("M", 2, 1): f * I2 + S, ("M", 2, 2): -I2, ("M", 1, 2): Zr}, [I2, S]),
    ("Z", "x", {}, {("S", 1, 1): I2, ("S", 1, 2): S, ("S", 2, 1): f * S, ("S", 2, 2): -I2}, [I2, S]),
    ("X", "x", {}, {("S", 1, 2): I2 + E, ("S", 2, 1): I2 + E, ("S", 1, 1): Zr, ("S", 2, 2): Zr}, [I2, E]),
]


def main(argv=None):
    args = parse_args(__doc__, argv)
    rep = Report("Check 02: blocks Sigma_ij, M_st and commutants (Table 1, Thm 5.1)",
                 verbose=not args.quiet)

    for fam_name, side, b1, m1, b2, m2, comm in TABLE1:
        fam = FAMILIES[fam_name]
        A1, A2 = Mat(m1), Mat(m2)
        ok_blocks = (all(fam.is_zero(e) for e in (blk(fam, *b1) - A1))
                     and all(fam.is_zero(e) for e in (blk(fam, *b2) - A2)))
        rep.check(f"Table 1 {fam_name}/{side}: blocks {b1[0]}{b1[1]}{b1[2]}, {b2[0]}{b2[1]}{b2[2]} "
                  f"agree with Table 8", ok_blocks)
        ok_comm = all(fam.is_zero(e) for e in (A1 * A2 - A2 * A1 - Mat(comm)))
        rep.check(f"Table 1 {fam_name}/{side}: commutator as printed", ok_comm)
        # commutant of the four blocks is scalar (generic point, and both
        # admissible values of p, q)
        for sub in fam.algebraic_values():
            cm = commutant([B.subs(sub) for B in side_blocks(fam, side)])
            rep.check(f"Table 1 {fam_name}/{side}: commutant of the four blocks is K*I"
                      + (f" at {sub}" if sub else ""), same_span(cm, [I2]), f"dim {len(cm)}")
    # the exception noted in the proof: D, x-side at p = 1
    famD = FAMILIES["D"]
    cm = commutant(side_blocks(famD, "x"), {p: 1})
    rep.check("Proof of Thm 5.1: D x-side at p=1 has commutant K[E]", same_span(cm, [I2, E]))

    for fam_name, side, subs, blocks, cbasis in REMAINING:
        fam = FAMILIES[fam_name]
        ok = True
        for (kind, a, b), Mx in blocks.items():
            if not all(fam.is_zero(e) for e in (blk(fam, kind, a, b) - Mx).subs(subs)):
                ok = False
        lab = f"Thm 5.1 remaining sides {fam_name}/{side}" + (f" {subs}" if subs else "")
        if blocks:
            rep.check(lab + ": blocks as stated", ok)
        for sub in fam.algebraic_values():
            cm = commutant([B.subs(sub) for B in side_blocks(fam, side)], subs)
            rep.check(lab + ": commutant as stated" + (f" at {sub}" if sub else ""),
                      same_span(cm, [m.subs(subs) for m in cbasis]), f"dim {len(cm)}")
    return rep.summary()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
