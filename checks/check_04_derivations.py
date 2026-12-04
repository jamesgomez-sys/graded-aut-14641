"""Check 04 - degree-zero derivations (Section 9 and Appendix A).

Exact (SymPy, identically in the parameters and modulo p^2+1, p^2+p+1, q^2+1):
* every coefficient equation [rho : w] of Table 9 equals the coefficient
  computed from Table 8 with the PBW engine (226 equations);
* every determinant of four forms is as printed, and the determinants (or the
  coefficients along a chain) have no common zero in the admissible range;
* in a chain, each equation involves only the current and the previous
  unknowns;
* the special arguments of Proposition 9.4 for D and O (d_-) and for N (d_-);
* d_- of B_*(+-1) = D(-1, +-1) = O(0, +-1) is spanned by the derivation
  x2 -> y2 (h = 1), x2 -> y1 (h = -1), and the two presentations coincide.

Over F_P (random admissible points and special members): d = d_0, and d_0 is
the Lie algebra of the identity component listed in Theorem 10.3(i).
"""

from __future__ import annotations

import sys

import numpy as np
import sympy as sp

from _common import Report, parse_args, rng_for, selected_families

from zz14641 import algebra, appendix_a, coeffs, derivations as dv, ideals, quadratic
from zz14641.families import FAMILIES, f, g, h, p, q
from zz14641.fields import LARGE_PRIMES, PrimeField, rank_mod


def exact_algebra(fam, subs=None):
    return algebra.PBWAlgebra(fam, coeffs.ExactCoeffs(fam, subs=subs))


def vec_equal(C, computed, parsed_exprs):
    return all(C.is_zero(C.sub(c, C.from_expr(e))) for c, e in zip(computed, parsed_exprs))


def check_row(rep, name, side, content, forms, C, fam):
    toks = dv.parse_row(content)
    has_labels = any(t[0] == "label" for t in toks)
    ok_eqs = True
    bad = []
    for t in toks:
        if t[0] == "eq":
            _, rho, word, form, extra = t
            vec = dv.form_vector(form)
            if not vec_equal(C, forms[(rho, word)], vec):
                ok_eqs = False
                bad.append(f"[{rho}:{word}]")
    n_eq = sum(1 for t in toks if t[0] == "eq")
    rep.check(f"Table 9 {name} d_{side}: the {n_eq} printed equations equal the computed "
              f"coefficients", ok_eqs, ", ".join(bad))

    if has_labels:
        # chain: list of (unknowns, [eq vectors], det or None)
        steps = []
        for t in toks:
            if t[0] == "label":
                steps.append([t[1], [], None])
            elif t[0] == "eq":
                steps[-1][1].append(dv.form_vector(t[3]))
            elif t[0] == "det":
                steps[-1][2] = t[1]
        seen = []
        ok_support, ok_nonzero = True, True
        for unk, vecs, det in steps:
            allowed = set(seen) | set(unk)
            for v in vecs:
                for k, c in zip(dv.UNKNOWNS, v):
                    if k not in allowed and not fam.is_zero(c):
                        ok_support = False
            idx = [dv.UNKNOWNS.index(k) for k in unk]
            if len(unk) == 1:
                coeffs_ = [v[idx[0]] for v in vecs]
                if not ideals.is_empty(fam, coeffs_):
                    ok_nonzero = False
            else:
                M = sp.Matrix([[v[i] for i in idx] for v in vecs])
                dd = M.det()
                if det is not None and not fam.is_zero(dd - det):
                    ok_nonzero = False
                if not ideals.is_empty(fam, [dd]):
                    ok_nonzero = False
            seen += unk
        rep.check(f"Table 9 {name} d_{side}: chain, each step uses only the current and "
                  f"previous unknowns", ok_support)
        rep.check(f"Table 9 {name} d_{side}: chain, coefficients (or 2x2 determinants) have "
                  f"no common zero in the admissible range", ok_nonzero)
    else:
        groups, cur = [], []
        for t in toks:
            if t[0] == "eq":
                cur.append(dv.form_vector(t[3]))
            elif t[0] == "det":
                groups.append((cur, t[1]))
                cur = []
        dets_ok, dets = True, []
        for vecs, det in groups:
            M = sp.Matrix(vecs)
            dd = sp.expand(M.det())
            dets.append(dd)
            if M.shape != (4, 4) or not fam.is_zero(dd - det):
                dets_ok = False
        rep.check(f"Table 9 {name} d_{side}: determinant(s) of the four forms as printed",
                  dets_ok, "; ".join(str(sp.factor(d)) for d in dets))
        if (name, side) == ("N", "-"):
            # the determinant vanishes on f^2 - g^2 = 1; Prop. 9.4 continues with a
            # second argument, checked separately below
            rep.check("Table 9 N d_-: the determinant vanishes exactly on f^2-g^2 = 1",
                      ideals.same_zero_set(fam, dets, [f**2 - g**2 - 1]))
        else:
            rep.check(f"Table 9 {name} d_{side}: the determinant(s) have no common zero in the "
                      f"admissible range", ideals.is_empty(fam, dets))


def generic_rank(C, forms):
    """Exact rank of all sixteen forms (generic parameters)."""
    M = sp.Matrix([[C.to_expr(c) for c in v] for v in forms.values()])
    return M.rank(simplify=True)


def main(argv=None):
    args = parse_args(__doc__, argv)
    rep = Report("Check 04: degree-zero derivations, Proposition 9.4, Appendix A",
                 verbose=not args.quiet)
    fams = set(selected_families(args))

    cache = {}
    for name, side, content in appendix_a.ROWS:
        if name not in fams:
            continue
        fam = FAMILIES[name]
        if name not in cache:
            A = exact_algebra(fam)
            cache[name] = (A, {s: dv.forms(A, s) for s in "+-"})
        A, F2 = cache[name]
        forms = F2[side]
        if (name, side) in (("D", "-"), ("O", "-")):
            continue                       # treated below (proof of Prop. 9.4)
        check_row(rep, name, side, content, forms, A.C, fam)
        if (name, side) != ("N", "-"):
            rep.check(f"{name} d_{side}: the sixteen equations have rank 4 (exact, generic)",
                      generic_rank(A.C, forms) == 4)

    # ---------------------------------------------------- Proposition 9.4: D, O, N
    if "D" in fams:
        fam = FAMILIES["D"]
        A, F2 = cache.get("D") or (None, None)
        if A is None:
            A = exact_algebra(fam)
            F2 = {s: dv.forms(A, s) for s in "+-"}
        fm, C = F2["-"], A.C
        e = lambda rho, w: [C.to_expr(c) for c in fm[(rho, w)]]
        ok = (sp.simplify(sp.Matrix(e("y_2x_2", "y_1^2")) - sp.Matrix([-h, 0, 0, 0])) == sp.zeros(4, 1)
              and sp.simplify(sp.Matrix(e("y_1x_2", "y_2^2")) - sp.Matrix([0, -h, 0, 0])) == sp.zeros(4, 1))
        rep.check("Prop 9.4, D d_-: [y2x2:y1^2] = -h f11 and [y1x2:y2^2] = -h f12", ok)
        lst21 = [("r_x", "x_1y_1", 1 - h * p), ("y_1x_2", "y_1^2", 1 + h * p**2), ("y_2x_2", "y_1y_2", p - h)]
        lst22 = [("r_x", "x_1y_2", 1 + h * p), ("y_1x_2", "y_1y_2", 1 + h * p**3), ("y_2x_2", "y_2^2", 1 - h)]
        ok = True
        listed = set()
        for (rho, w, c), k in [(t, 2) for t in lst21] + [(t, 3) for t in lst22]:
            v = e(rho, w)
            listed.add((rho, w))
            other = 5 - k
            ok &= sp.simplify(v[other]) == 0 and (sp.simplify(v[k] - c) == 0 or sp.simplify(v[k] + c) == 0)
        rest = all(sp.simplify(e(r, w)[2]) == 0 and sp.simplify(e(r, w)[3]) == 0
                   for (r, w) in fm if (r, w) not in listed)
        rep.check("Prop 9.4, D d_-: on f11 = f12 = 0 the six listed equations are "
                  "(1-hp)f21, (1+hp^2)f21, (p-h)f21, (1+hp)f22, (1+hp^3)f22, (1-h)f22 "
                  "(up to sign) and the others vanish", ok and rest)
        rep.check("Prop 9.4, D d_-: f21 != 0 forces (p,h) = (-1,-1)",
                  ideals.same_zero_set(fam, [c for _, _, c in lst21], [p + 1, h + 1]))
        rep.check("Prop 9.4, D d_-: f22 != 0 forces (p,h) = (-1,1)",
                  ideals.same_zero_set(fam, [c for _, _, c in lst22], [p + 1, h - 1]))
    if "O" in fams:
        fam = FAMILIES["O"]
        A = exact_algebra(fam)
        fm, C = dv.forms(A, "-"), A.C
        e = lambda rho, w: [C.to_expr(c) for c in fm[(rho, w)]]
        ok = (sp.simplify(sp.Matrix(e("y_2x_2", "y_1^2")) - sp.Matrix([-h, 0, 0, 0])) == sp.zeros(4, 1)
              and sp.simplify(sp.Matrix(e("y_1x_2", "y_2^2")) - sp.Matrix([0, -h, 0, 0])) == sp.zeros(4, 1))
        rep.check("Prop 9.4, O d_-: [y2x2:y1^2] = -h f11 and [y1x2:y2^2] = -h f12", ok)
        four = [e(r, w) for r, w in (("y_1x_2", "y_1^2"), ("y_2x_1", "y_1^2"),
                                      ("y_2x_2", "y_2^2"), ("y_1x_1", "y_2^2"))]
        c21 = [v[2] for v in four if sp.simplify(v[2]) != 0]
        c22 = [v[3] for v in four if sp.simplify(v[3]) != 0]

        def same_up_to_sign(A_, B_):
            match = lambda a, b: sp.simplify(a - b) == 0 or sp.simplify(a + b) == 0
            return (len(A_) == len(B_) and all(any(match(a, b) for b in B_) for a in A_)
                    and all(any(match(a, b) for a in A_) for b in B_))
        rep.check("Prop 9.4, O d_-: the four listed equations give (1+h)f21, fh f21, "
                  "(1-h)f22, fh f22 (up to sign)",
                  same_up_to_sign(c21, [1 + h, f * h]) and same_up_to_sign(c22, [1 - h, f * h]),
                  f"{c21} {c22}")
        rep.check("Prop 9.4, O d_-: f21 != 0 forces (f,h) = (0,-1), f22 != 0 forces (0,1)",
                  ideals.same_zero_set(fam, [1 + h, f * h], [f, h + 1])
                  and ideals.same_zero_set(fam, [1 - h, f * h], [f, h - 1]))
    if "N" in fams:
        fam = FAMILIES["N"]
        A = exact_algebra(fam)
        fm, C = dv.forms(A, "-"), A.C
        s_, t_ = sp.symbols("s t")
        par = {dv.U["11"]: g * s_ - f * t_, dv.U["12"]: g * t_ - f * s_, dv.U["21"]: s_, dv.U["22"]: t_}
        toks = dv.parse_row(dict(((n, sd), c) for n, sd, c in appendix_a.ROWS)[("N", "-")])
        eqs = [t for t in toks if t[0] == "eq"]
        rel = f**2 - g**2 - 1
        red = lambda ex: sp.rem(sp.expand(sp.numer(sp.together(ex))), rel, f)
        ok = all(red(t[3].subs(par)) == 0 for t in eqs[:4])
        rep.check("Prop 9.4, N d_-: on f^2-g^2 = 1 the solutions of the four forms are "
                  "(gs-ft, gt-fs, s, t)", ok)
        ok = all(red(t[3].subs(par) - t[4]) == 0 for t in eqs[4:])
        rep.check("Prop 9.4, N d_-: the four further forms evaluate to -2fs, 2ft, 2gs-ft, 2gt-fs", ok)
        vals = [t[4] for t in eqs[4:]] + [rel]
        G1 = sp.groebner(vals + [1 - sp.Symbol("_w") * s_], f, g, s_, t_, sp.Symbol("_w"))
        G2 = sp.groebner(vals + [1 - sp.Symbol("_w") * t_], f, g, s_, t_, sp.Symbol("_w"))
        rep.check("Prop 9.4, N d_-: these force s = t = 0",
                  list(G1.exprs) == [1] and list(G2.exprs) == [1])
        allf = [[C.to_expr(c) for c in v] for v in fm.values()]
        M = sp.Matrix(allf)
        rep.check("N d_-: the sixteen equations have rank 4 (exact, generic)", M.rank(simplify=True) == 4)

    # B_* : exact derivation at the special members
    for name, subs in (("D", {p: -1}), ("O", {f: 0})):
        if name not in fams:
            continue
        fam = FAMILIES[name]
        for hv, k in ((1, "22"), (-1, "21")):
            A = exact_algebra(fam, subs={**subs, h: hv})
            fm = dv.forms(A, "-")
            M = sp.Matrix([[A.C.to_expr(c) for c in v] for v in fm.values()])
            ns = M.nullspace()
            ok = len(ns) == 1 and all(ns[0][i] == 0 for i in range(4) if dv.UNKNOWNS[i] != k)
            rep.check(f"Prop 9.4: d_- of {name}({list(subs)[0]}={list(subs.values())[0]}, h={hv}) "
                      f"is spanned by x2 -> y{k[1]}", ok)
            fmp = dv.forms(A, "+")
            Mp = sp.Matrix([[A.C.to_expr(c) for c in v] for v in fmp.values()])
            rep.check(f"Prop 9.4: d_+ of {name}({list(subs)[0]}={list(subs.values())[0]}, h={hv}) is 0",
                      Mp.rank() == 4)

    # ------------------------------------------------------------- F_P: d and d_0
    P = LARGE_PRIMES[0]
    F = PrimeField(P)
    rng = rng_for(args, "der")
    ex, ey = np.diag([1, 1, 0, 0]), np.diag([0, 0, 1, 1])

    def E(a, b):
        M = np.zeros((4, 4), dtype=np.int64)
        M[a, b] = 1
        return M
    torus = [ex, ey]
    expected = {n: torus for n in FAMILIES}
    for n in ("H", "X"):
        expected[n] = torus + [E(1, 0)]
    for n in ("K", "L"):
        expected[n] = [E(0, 0), E(1, 1), ey]
    special = [
        ("L", {q: 1, f: 1}, [E(0, 0), E(0, 1), E(1, 0), E(1, 1), ey]),
        ("L", {q: 1}, [E(0, 0), E(1, 1), ey]), ("L", {f: 1}, [E(0, 0), E(1, 1), ey]),
        ("L", {q: -1, f: -1}, [E(0, 0), E(1, 1), ey]),
        ("K", {q: 1, f: 1, h: 1}, [E(0, 0), E(1, 1), ey]), ("K", {q: -1, f: -1}, [E(0, 0), E(1, 1), ey]),
        ("N", {f: 0}, [ex, E(2, 2), E(3, 3)]), ("N", {g: 0}, torus),
        ("H", {f: 0}, torus + [E(1, 0)]), ("H", {f: 1}, torus + [E(1, 0)]),
        ("D", {p: 1}, torus), ("D", {p: -1}, torus), ("O", {f: 0}, torus),
        ("M", {f: 0}, torus), ("P", {f: 0}, torus), ("W", {f: 0}, torus),
        ("Y", {h: -1}, torus), ("Y", {f: 0}, torus), ("S", {h: sp.Rational(1, 2)}, torus),
        ("B", {h: 1}, torus), ("R", {h: 1}, torus),
    ]
    cases = [(n, {}, expected[n]) for n in sorted(fams)] + [c for c in special if c[0] in fams]
    for name, fixed, basis in cases:
        fam = FAMILIES[name]
        for _ in range(1 if args.quick else 2):
            pt = fam.fp_point(F, rng, fixed={k: int(v) if v == int(v) else F.inv(2) * int(2 * v)
                                             for k, v in fixed.items()})
            R = quadratic.relation_matrix_fp(fam, pt, P)
            d = quadratic.derivation_algebra(R, P)
            flat = np.array([m.reshape(-1) for m in d], dtype=np.int64) if d else np.zeros((0, 16), dtype=np.int64)
            off = [m for m in d if np.any(m[:2, 2:]) or np.any(m[2:, :2])]
            target = np.array([m.reshape(-1) for m in basis], dtype=np.int64) % P
            same = (len(d) == len(basis) and rank_mod(np.vstack([flat, target]), P) == len(basis))
            lab = name + ("(" + ",".join(f"{k}={v}" for k, v in fixed.items()) + ")" if fixed else "")
            rep.check(f"{lab}: d = d_0 is the Lie algebra of BD(B)^o in Thm 10.3(i) (F_{P})",
                      same and not off, f"dim d = {len(d)}")
    for name, fixed in (("D", {p: -1, h: 1}), ("D", {p: -1, h: -1}), ("O", {f: 0, h: 1}), ("O", {f: 0, h: -1})):
        if name not in fams:
            continue
        fam = FAMILIES[name]
        pt = fam.fp_point(F, rng, fixed=fixed)
        R = quadratic.relation_matrix_fp(fam, pt, P)
        d = quadratic.derivation_algebra(R, P)
        k = 3 if fixed[h] == 1 else 2               # column of y2 or y1
        partial = E(1, k)
        flat = np.array([m.reshape(-1) for m in d], dtype=np.int64)
        target = np.array([m.reshape(-1) for m in (ex, ey, partial)], dtype=np.int64)
        ok = len(d) == 3 and rank_mod(np.vstack([flat, target]), P) == 3
        # exp(c d) is an automorphism
        G = np.eye(4, dtype=np.int64)
        G[1, k] = 7
        ok2 = quadratic.preserves_relations(G, R, P)
        lab = f"{name}({','.join(f'{a}={b}' for a, b in fixed.items())})"
        rep.check(f"Thm 9.5(ii): {lab}: d = d_0 + K*partial, and x2 -> x2 + c y{k - 1} is an "
                  f"automorphism", ok and ok2)
    # the presentations of B_*(1) and B_*(-1) are identified by y1 -> y2, y2 -> -y1
    if "D" in fams:
        fam = FAMILIES["D"]
        R1 = quadratic.relation_matrix_fp(fam, {p: -1, h: 1}, P)
        R2 = quadratic.relation_matrix_fp(fam, {p: -1, h: -1}, P)
        G = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, P - 1, 0]], dtype=np.int64)
        img = (R1 @ (np.kron(G, G) % P)) % P
        ok = rank_mod(np.vstack([R2, img]), P) == 6
        rep.check("Prop 9.4: y1 -> y2, y2 -> -y1 identifies B_*(1) with B_*(-1)", ok)
    return rep.summary()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
