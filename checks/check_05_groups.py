"""Check 05 - the graded automorphism groups (Section 10, Appendix B).

Exact (PBW engine over Q(parameters), SymPy):
* every generator of Table 5, with the specializations stated below it, and
  every representative of Table 6 that is defined over Q(parameters), is a
  graded automorphism;
* Corollary 10.12(ii)-(iv),(vi): commutators, involutions, the groups D_8 and
  the group of order 32;
* Proposition 10.15 (translations): the parameter loci with nonzero
  translations are exactly K(q=1,h=1) (direction x1*) and Y(h=-1) (x2*);
* Remarks 10.9, 10.16 and Theorem 10.8: the explicit central elements and
  non-graded automorphisms, the scalars c_s.

Exhaustive over small prime fields F_P (random admissible points and the
special members):
* |BD(B)(F_P)| = |BD(B)^o(F_P)| * |Gamma| with |Gamma| as in Table 5, and the
  generators of Table 5 generate Gamma (modulo T);
* plane interchanges exist exactly on the loci of Table 6 (none at random
  points, none on the similarity loci where Remark 10.4 says there are none),
  they form one coset, and Autgr(B)/T is the group of Corollary 10.12(v);
* Corollary 10.6 (graded isomorphisms in L).
Counting over F_P sees the components defined over F_P; using several primes
and points makes a missing component very unlikely (see README).
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import sympy as sp

from _common import Report, parse_args, rng_for, selected_families

from zz14641 import algebra, autos, coeffs, derivations as dv, ideals, quadratic
from zz14641.families import FAMILIES, f, fp_eval, g, h, p, q
from zz14641.fields import PrimeField, det_mod
from zz14641.paper_data import (GAMMA_ORDER, GENS, GROUP_GENERATORS, GROUP_TYPES,
                                IDENTITY_COMPONENT, SPECIAL_GROUPS, SWAPS, X1, X2, Y1, Y2,
                                images_to_matrix)

SMALL_PRIMES = (61, 73, 97)


# ----------------------------------------------------------------- helpers

def exact_is_automorphism(fam, G, subs=None):
    """Exact test (PBW engine) that the linear map G preserves the relations."""
    C = coeffs.ExactCoeffs(fam, subs={k: v for k, v in (subs or {}).items()
                                      if k not in fam.minpoly})
    A = algebra.PBWAlgebra(fam, C)
    gens = [A.gen(l) for l in ("x1", "x2", "y1", "y2")]
    imgs = {}
    for r, l in enumerate(("x1", "x2", "y1", "y2")):
        imgs[l] = A.lin(*[(sp.sympify(G[r, c]).subs(subs or {}), gens[c]) for c in range(4)])
    for name, terms in dv.relation_terms(A).items():
        val = A.zero()
        for c, (l1, l2) in terms:
            val = A.add(val, A.scale(c, A.mul(imgs[l1], imgs[l2])))
        if not A.is_zero(val):
            return False
    return True


def bdo_size(kind, P):
    return {"T": (P - 1) ** 2, "TGa": (P - 1) ** 2 * P, "T3": (P - 1) ** 3, "T3N": (P - 1) ** 3,
            "GL": (P * P - 1) * (P * P - P) * (P - 1)}[kind]


def fp_mat(M, pt, P, extra=None):
    """Evaluate a SymPy matrix at a point of F_P; ``extra`` maps auxiliary
    symbols (e.g. a square root) to values."""
    vals = dict(pt)
    vals.update(extra or {})
    return np.array([[fp_eval(M[i, j], vals, P) for j in range(4)] for i in range(4)],
                    dtype=np.int64)


def roots_in(P, poly_fn):
    return [x for x in range(1, P) if poly_fn(x) % P == 0]


def locus_point(fam, locus, F, rng):
    """A point of F_P on one of the loci of Table 6 (dict), plus auxiliary
    values (square roots) or None if the field does not contain one."""
    P = F.P
    base = fam.fp_point(F, rng)
    i_ = F.sqrt(P - 1)
    if fam.name in ("B", "R", "S"):
        if locus in ("h=1", "h=-1"):
            return {**base, h: 1 if locus == "h=1" else P - 1}, {}
        if locus in ("h=i", "h=-i"):
            return {**base, h: base[p] if locus == "h=i" else (-base[p]) % P}, {}
        if locus in ("h=1/2", "h=-1/2"):
            v = F.inv(2)
            return {**base, h: v if locus == "h=1/2" else (-v) % P}, {}
    if fam.name == "M":
        hs = roots_in(P, lambda x: 4 * x**4 + 1)
        return ({f: P - 1, h: rng.choice(hs)}, {}) if hs else (None, None)
    if fam.name == "N":
        fv = {"g=0,f=1": 1, "g=0,f=-1": P - 1, "g=0,f=i": i_}[locus]
        return {f: fv, g: 0}, {}
    if fam.name == "O":
        sgn = -1 if locus.endswith("=-1") else 1
        for _ in range(500):
            fv = F.random_nonzero(rng, avoid=(1,))
            rf = F.sqrt(fv)
            hh = F.sqrt(sgn * F.inv(fv - 1))
            if rf is not None and hh:
                return {f: fv, h: hh}, {sp.Symbol("SQRTF"): rf}
        return None, None
    raise ValueError(locus)


def subs_sqrt(M):
    """Replace sqrt(f) by an auxiliary symbol (structurally, so f**2 stays)."""
    S_ = sp.Symbol("SQRTF")
    return M.xreplace({sp.sqrt(f): S_, 1 / sp.sqrt(f): 1 / S_})


def same_group(inv, typ):
    want = GROUP_TYPES[typ]
    return all(inv.get(k) == v for k, v in want.items())


# --------------------------------------------------------------------- main

def main(argv=None):
    args = parse_args(__doc__, argv)
    rep = Report("Check 05: graded automorphism groups (Section 10, Appendix B)",
                 verbose=not args.quiet)
    fams = selected_families(args)

    # ---------------------------------------------------- A. exact membership
    for name in fams:
        fam = FAMILIES[name]
        for gen in GROUP_GENERATORS[name]:
            G = images_to_matrix(gen)
            ok = exact_is_automorphism(fam, G) and not fam.is_zero(G.det())
            rep.check(f"{name}: Table 5 generator {gen} is a graded automorphism (exact)", ok)
    for name, vals, gens, order, kind in SPECIAL_GROUPS:
        if name not in fams:
            continue
        fam = FAMILIES[name]
        for gen in gens:
            G = images_to_matrix(gen, vals)
            rep.check(f"{name}{vals}: generator {gen} is a graded automorphism (exact)",
                      exact_is_automorphism(fam, G, vals))
    for name, locus, rep_, typ in SWAPS:
        if name not in fams:
            continue
        exact_loci = {"h=1": {h: 1}, "h=-1": {h: -1}, "h=1/2": {h: sp.Rational(1, 2)},
                      "h=-1/2": {h: sp.Rational(-1, 2)}, "h=i": {h: p}, "h=-i": {h: -p},
                      "g=0,f=1": {g: 0, f: 1}, "g=0,f=-1": {g: 0, f: -1}}
        if locus in exact_loci:
            vals = exact_loci[locus]
            G = images_to_matrix(rep_, vals)
            fam = FAMILIES[name]
            rep.check(f"{name}({locus}): Table 6 interchange {rep_} is an automorphism (exact)",
                      exact_is_automorphism(fam, G, vals))

    # ------------------------------------- B. |Gamma| by exhaustive enumeration
    primes = SMALL_PRIMES[:1] if args.quick else SMALL_PRIMES[:2]
    for P in primes:
        F = PrimeField(P)
        rng = rng_for(args, f"groups{P}")
        cases = [(n, {}, GROUP_GENERATORS[n], GAMMA_ORDER[n], IDENTITY_COMPONENT[n]) for n in fams]
        cases += [c for c in SPECIAL_GROUPS if c[0] in fams]
        for name, vals, gens, order, kind in cases:
            fam = FAMILIES[name]
            try:
                for _ in range(100):
                    pt = fam.fp_point(F, rng, fixed={k: int(v) for k, v in vals.items()})
                    if vals or not is_special(name, pt, P):
                        break
            except (ValueError, RuntimeError):
                continue
            cnt, found = autos.enumerate_bd(fam, pt, P, collect=(kind == "T"))
            gam = cnt / bdo_size(kind, P)
            lab = name + (str(vals) if vals else "")
            rep.check(f"{lab}: |Gamma| = {order} by exhaustive count over F_{P}",
                      gam == order, f"|BD(F_P)| = {cnt}")
            sw, _ = autos.swap_count(fam, pt, P)
            if not vals:
                on = on_swap_locus(name, pt, P)
                if on and name == "O" and F.sqrt(pt[f]) is None:
                    pass            # the interchange needs sqrt(f), not in F_P
                else:
                    rep.check(f"{lab}: interchanges exist at this point of F_{P} iff it lies on "
                              f"the Table 6 locus", (sw > 0) == on, f"{pt}, {sw} interchanges")
            if kind == "T":
                mats = [fp_mat(images_to_matrix(gn, vals), pt, P) for gn in gens]
                grp = autos.quotient_group(mats, P) if mats else [np.eye(4, dtype=np.int64)]
                rep.check(f"{lab}: the Table 5 generators generate Gamma modulo T over F_{P}",
                          len(grp) == order, f"{len(grp)}")
                allg = [autos.full_matrix(a, b) for a, b in found]
                inv = autos.group_invariants(autos.quotient_group(allg, P), P)
                ok = inv["order"] == order and inv["centre"] == order and \
                    set(inv["orders"]) <= {1, 2}
                rep.check(f"{lab}: Cor 10.12(i), Gamma is elementary abelian (F_{P})", ok)

    # -------------------------------------------------- C. interchanges (Table 6)
    for P in (73, 97, 113) if not args.quick else (73, 97):
        F = PrimeField(P)
        rng = rng_for(args, f"swaps{P}")
        for name, locus, rep_, typ in SWAPS:
            if name not in fams:
                continue
            fam = FAMILIES[name]
            pt, extra = locus_point(fam, locus, F, rng)
            if pt is None:
                continue
            G = fp_mat(subs_sqrt(images_to_matrix(rep_)), pt, P, extra)
            R = quadratic.relation_matrix_fp(fam, pt, P)
            ok_rep = quadratic.preserves_relations(G, R, P) and det_mod(G, P) != 0
            bd, found = autos.enumerate_bd(fam, pt, P, collect=True)
            sw, sfound = autos.swap_count(fam, pt, P, collect=True)
            rep.check(f"{name}({locus}): Table 6 representative is an automorphism, the "
                      f"interchanges form one coset (F_{P})", ok_rep and sw == bd, f"{sw} vs {bd}")
            mats = [autos.full_matrix(a, b) for a, b in found] + [G]
            inv = autos.group_invariants(autos.quotient_group(mats, P), P)
            rep.check(f"{name}({locus}): Cor 10.12(v), Autgr(B)/T is {typ} (F_{P})",
                      same_group(inv, typ), str(inv))
    # no interchange where the Nakayama blocks are similar (Remark 10.4)
    tests = []
    for P in (97, 193, 241, 337):
        tests += similarity_tests(P, fams)
    count = {}
    for name, pt, P in tests:
        count[name] = count.get(name, 0) + 1
        fam = FAMILIES[name]
        sw, _ = autos.swap_count(fam, pt, P)
        rep.check(f"Remark 10.4: no interchange in {name} at {pt} although N_x ~ N_y (F_{P})", sw == 0)
    for name in "CDKLPQ":
        if name in fams:
            rep.check(f"Remark 10.4: {name} was tested on its similarity locus", count.get(name, 0) > 0,
                      f"{count.get(name, 0)} points")
    # ------------------------------------------------ D. Corollary 10.12 exact
    I4 = sp.eye(4)
    cx, cy = sp.diag(-1, -1, 1, 1), sp.diag(1, 1, -1, -1)
    comm = lambda A_, B_: B_.inv() * A_.inv() * B_ * A_      # matrix of [a,b] in row convention
    expect_c = {"M": -I4, "O": -I4, "N": cy, "W": cy, "Y": cy, "P": cx, "Z": cx}
    for name, c in expect_c.items():
        if name not in fams:
            continue
        g1, g2 = [images_to_matrix(x) for x in GROUP_GENERATORS[name]]
        ok = sp.simplify(comm(g1, g2) - c) == sp.zeros(4) and \
            sp.simplify(g1 * g1 - sp.diag(*[(g1 * g1)[0, 0]] * 2, *[(g1 * g1)[2, 2]] * 2)) == sp.zeros(4) and \
            sp.simplify(g2 * g2 - sp.diag(*[(g2 * g2)[0, 0]] * 2, *[(g2 * g2)[2, 2]] * 2)) == sp.zeros(4)
        rep.check(f"Cor 10.12(ii) {name}: g_i^2 in T and [g1,g2] = {['-1','c_y','c_x'][[ -I4, cy, cx].index(c)]}",
                  ok)
    if "N" in fams:
        famN = FAMILIES["N"]
        i_ = sp.I
        g1 = images_to_matrix((X1, X2, Y2, Y1))
        g2 = images_to_matrix((i_ * X2, -i_ * X1, Y1, -Y2))
        g3 = images_to_matrix((X1, -X2, Y1, -Y2))
        ok = (comm(g1, g2) == cy and comm(g1, g3) == cy and comm(g2, g3) == cx)
        grp = closure([g1, g2, g3])
        inT = [m for m in grp if m.is_diagonal() and m[0, 0] == m[1, 1] and m[2, 2] == m[3, 3]]
        rep.check("Cor 10.12(iii) N(g=0): [g1,g2] = [g1,g3] = c_y, [g2,g3] = c_x, |F| = 32, "
                  "F meets T in 4 elements", ok and len(grp) == 32 and len(inT) == 4,
                  f"|F| = {len(grp)}")
        ok = all(exact_is_automorphism(famN, m, {g: 0}) for m in (g1, g3))
        PN = 97
        FN = PrimeField(PN)
        iv = FN.sqrt(PN - 1)
        for fv in (2, 3, 5):
            ptN = {f: fv, g: 0}
            Rn = quadratic.relation_matrix_fp(famN, ptN, PN)
            ok &= quadratic.preserves_relations(fp_mat(g2.subs(sp.I, sp.Symbol("II")), ptN, PN,
                                                      {sp.Symbol("II"): iv}), Rn, PN)
            ptN0 = {f: 0, g: fv}
            Rn0 = quadratic.relation_matrix_fp(famN, ptN0, PN)
            ok &= quadratic.preserves_relations(fp_mat(g2.subs(sp.I, sp.Symbol("II")), ptN0, PN,
                                                       {sp.Symbol("II"): iv}), Rn0, PN)
        rep.check("Cor 10.12(iii),(iv): the lifts g1, g2, g3 are automorphisms of N(g=0), "
                  "and g1, g2 of N(f=0)", ok)
        # (iv) N(f=0)
        gg = closure([g1, g2])
        b1, b2 = sp.symbols("b1 b2")
        t3 = sp.diag(1, 1, b1, b2)
        ok = (g1 * g1 == I4 and g2 * g2 == I4 and comm(g1, g2) == cy and len(gg) == 8
              and sum(1 for m in gg if m * m == I4 and m != I4) == 5
              and sp.simplify(g2 * t3 - t3 * g2) == sp.zeros(4)
              and sp.simplify(g1 * t3 * g1.inv() - sp.diag(1, 1, b2, b1)) == sp.zeros(4))
        T3part = [m for m in gg if m.is_diagonal() and m[0, 0] == m[1, 1]]
        rep.check("Cor 10.12(iv) N(f=0): g1^2 = g2^2 = 1, g2 centralizes T_3, g1 swaps "
                  "the V_y entries, [g1,g2] = c_y, <g1,g2> = D_8 meeting T_3 in <c_y>",
                  ok and len(T3part) == 2)
    if "R" in fams:
        i_ = sp.I
        gR = images_to_matrix((i_ * X2, -i_ * X1, i_ * Y2, -i_ * Y1))
        tau = images_to_matrix((Y1, -Y2, X1, -X2))
        grp = closure([gR, tau])
        ok = (gR * gR == I4 and tau * tau == I4 and tau * gR * tau.inv() == -gR and len(grp) == 8
              and sum(1 for m in grp if m * m == I4 and m != I4) == 5
              and len([m for m in grp if m.is_diagonal()]) == 2)
        rep.check("Cor 10.12(vi) R(h=+-1): g^2 = tau^2 = 1, tau g tau^-1 = -g, <g,tau> = D_8 "
                  "meeting T in {+-1}", ok)

    # -------------------------------------- E. Theorem 10.7 (K), Prop 10.10 (D shear)
    P = 97
    F = PrimeField(P)
    rng = rng_for(args, "kl")
    if "K" in fams:
        famK = FAMILIES["K"]
        for _ in range(3):
            pt = famK.fp_point(F, rng)
            sv = None
            while sv is None:
                pt = famK.fp_point(F, rng)
                sv = F.sqrt(pt[f])
            Fm = np.array([[0, 1], [pt[f], 0]], dtype=np.int64)
            G = autos.full_matrix(np.eye(2, dtype=np.int64), (F.inv(sv) * Fm) % P)
            R = quadratic.relation_matrix_fp(famK, pt, P)
            ok = quadratic.preserves_relations(G, R, P) and not np.any((G @ G - np.eye(4, dtype=np.int64)) % P)
            rep.check(f"Thm 10.7: in K the map X fixed, Y -> s^-1 F Y (s^2 = f) is an involutive "
                      f"automorphism (F_{P})", ok)
    if "D" in fams:
        famD = FAMILIES["D"]
        for hv, k in ((1, 3), (P - 1, 2)):
            pt = {p: P - 1, h: hv}
            R = quadratic.relation_matrix_fp(famD, pt, P)
            ok = True
            for a, b, c in ((3, 5, 7), (2, 9, 11)):
                u = np.eye(4, dtype=np.int64)
                u[1, k] = c
                t = np.diag([a, a, b, b])
                tinv = np.diag([F.inv(a)] * 2 + [F.inv(b)] * 2)
                conj = (tinv @ u % P) @ t % P          # matrix of t o u o t^-1
                ok &= int(conj[1, k]) == c * b * F.inv(a) % P
                d = np.diag([1, P - 1, 1, P - 1])
                cd = (d @ u % P) @ d % P
                want = c if hv == 1 else (-c) % P
                ok &= int(cd[1, k]) == want
                ok &= quadratic.preserves_relations(u, R, P)
            rep.check(f"Prop 10.10: D(-1,{'+1' if hv == 1 else '-1'}): T acts on the shear by "
                      f"c -> b a^-1 c, d by c -> {'c' if hv == 1 else '-c'}", ok)

    # ------------------------------------------------ F. Corollary 10.6 (L)
    if "L" in fams:
        famL = FAMILIES["L"]
        P = 61
        F = PrimeField(P)
        rng = rng_for(args, "Liso")
        for _ in range(2 if args.quick else 4):
            pt = famL.fp_point(F, rng)
            qv, fv, hv = pt[q], pt[f], pt[h]
            listed = [(qv, fv, hv), (qv, fv, (-hv) % P), (F.inv(qv), F.inv(fv), fv * hv % P),
                      (F.inv(qv), F.inv(fv), (-fv * hv) % P)]
            others = [(qv, fv, 2 * hv % P), (qv, fv * fv % P, hv), (F.inv(qv), fv, hv),
                      (qv, F.inv(fv), hv), ((qv * 3) % P, fv, hv)]
            ok_listed = all(autos.enumerate_bd(famL, pt, P, famL, {q: a, f: b, h: c})[0] > 0
                            for a, b, c in listed)
            ok_others = all(autos.enumerate_bd(famL, pt, P, famL, {q: a, f: b, h: c})[0] == 0
                            for a, b, c in others if (a, b, c) not in listed
                            and fp_ok(famL, {q: a, f: b, h: c}, P))
            rep.check(f"Cor 10.6: L(q,f,h) = L(q',f',h') exactly for the listed triples "
                      f"(test pairs over F_{P})", ok_listed and ok_others)

    # ------------------------------------- G. Proposition 10.15: translations
    for name in fams:
        fam = FAMILIES[name]
        res = translation_locus(fam)
        expect = {"K": ("K(q=1,h=1)", 0), "Y": ("Y(h=-1)", 1)}.get(name)
        if expect is None:
            rep.check(f"Prop 10.15 {name}: no nonzero translation for any admissible parameters",
                      all(r is None for r in res))
        else:
            lab, k = expect
            ok = all(r is None for i, r in enumerate(res) if i != k)
            if name == "K":
                ok &= res[k] is not None and ideals.same_zero_set(fam, res[k], [q - 1, h - 1])
            else:
                ok &= res[k] is not None and ideals.same_zero_set(fam, res[k], [h + 1])
            rep.check(f"Prop 10.15 {name}: nonzero translations exactly on {lab}, direction "
                      f"{['x1*', 'x2*'][k]}", ok)

    # --------------------------- H. Remarks 10.9, 10.16 and Theorem 10.8
    if "K" in fams:
        famK = FAMILIES["K"]
        A = algebra.PBWAlgebra(famK, coeffs.ExactCoeffs(famK, subs={q: 1, h: 1}))
        x1, x2, y1, y2 = [A.gen(l) for l in ("x1", "x2", "y1", "y2")]
        central = lambda z, gens_: all(A.is_zero(A.comm(z, w)) for w in gens_)
        rep.check("Remark 10.16: x1 is central in K(1,f,1)", central(x1, [x1, x2, y1, y2]))
        rep.check("Remark 10.16: y1^2 x2 = x2 y2^2 and y2^2 x2 = f^2 x2 y1^2 in K(1,f,1)",
                  A.equal(A.mul(A.mul(y1, y1), x2), A.mul(x2, A.mul(y2, y2)))
                  and A.equal(A.mul(A.mul(y2, y2), x2), A.lin((f**2, A.mul(x2, A.mul(y1, y1))))))
        for fv in (1, -1):
            A2 = algebra.PBWAlgebra(famK, coeffs.ExactCoeffs(famK, subs={q: 1, h: 1, f: fv}))
            a1, a2, b1, b2 = [A2.gen(l) for l in ("x1", "x2", "y1", "y2")]
            z = A2.add(A2.mul(b1, b1), A2.mul(b2, b2))
            ok = all(A2.is_zero(A2.comm(z, w)) for w in (a2, b1, b2))
            rep.check(f"Remark 10.16: y1^2+y2^2 is central in <x2,y1,y2> of K(1,{fv},1)", ok)
        A3 = algebra.PBWAlgebra(famK, coeffs.ExactCoeffs(famK, subs={q: 1, h: 1, f: 1}))
        a1, a2, b1, b2 = [A3.gen(l) for l in ("x1", "x2", "y1", "y2")]
        z = A3.mul(a2, a2)
        rep.check("Remark 10.9: x1 and x2^2 are central in K(1,1,1)",
                  all(A3.is_zero(A3.comm(w, v)) for w in (a1, z) for v in (a1, a2, b1, b2)))
        rep.check("Remark 10.9: x1 -> x1 + x2^2 is an automorphism of K(1,1,1)",
                  map_is_endomorphism(A3, {"x1": A3.add(a1, z), "x2": a2, "y1": b1, "y2": b2}))
    if "Y" in fams:
        famY = FAMILIES["Y"]
        A = algebra.PBWAlgebra(famY, coeffs.ExactCoeffs(famY, subs={h: -1}))
        x1, x2, y1, y2 = [A.gen(l) for l in ("x1", "x2", "y1", "y2")]
        for n in (1, 2):
            z = A.pow(x1, 2 * n)
            ok = all(A.is_zero(A.comm(z, w)) for w in (x1, y1, y2))
            ok2 = map_is_endomorphism(A, {"x1": x1, "x2": A.add(x2, z), "y1": y1, "y2": y2})
            rep.check(f"Remark 10.16: in Y(f,-1), x1^{2 * n} commutes with x1,y1,y2 and "
                      f"x2 -> x2 + x1^{2 * n} is an automorphism", ok and ok2)
    for name, cs in (("K", (h**2, h**2 * f)), ("L", (h**2 * f**2, h**2))):
        if name not in fams:
            continue
        fam = FAMILIES[name]
        A = algebra.PBWAlgebra(fam, coeffs.ExactCoeffs(fam))
        ok = True
        for s, c in zip((1, 2), cs):
            xs2 = A.mul(A.gen(f"x{s}"), A.gen(f"x{s}"))
            for j in (1, 2):
                yj = A.gen(f"y{j}")
                ok &= A.equal(A.mul(yj, xs2), A.lin((c, A.mul(xs2, yj))))
        rep.check(f"Thm 10.8: in {name}, Y x_s^2 = c_s x_s^2 Y with (c1,c2) = {cs}", ok)
    return rep.summary()


def is_special(name, pt, P):
    """Members with a larger group (stated below Table 5)."""
    if name == "L":
        return pt[f] in (1, P - 1) and pt[q] in (1, P - 1)
    return False


def on_swap_locus(name, pt, P):
    """Table 6: the members with a plane interchange."""
    hv, fv, gv = pt.get(h), pt.get(f), pt.get(g)
    if name == "B":
        return pow(hv, 4, P) == 1
    if name == "M":
        return fv == P - 1 and (4 * pow(hv, 4, P) + 1) % P == 0
    if name == "N":
        return gv == 0 and pow(fv, 4, P) == 1
    if name == "O":
        return fv != 0 and ((fv - 1) ** 2 * pow(hv, 4, P) - 1) % P == 0
    if name == "R":
        return pow(hv, 2, P) == 1
    if name == "S":
        return (4 * hv * hv - 1) % P == 0
    return False


def similarity_tests(P, fams):
    """Points of F_P where N_x and N_y are similar but, by Remark 10.4, no
    interchange exists (families C, D, K, L, P, Q)."""
    tests = []
    if (P - 1) % 3 == 0 and "C" in fams:
        for pv in roots_in(P, lambda x: x * x + x + 1):
            for hv in roots_in(P, lambda x: 9 * x**4 - pv * pv):
                tests.append(("C", {p: pv, h: hv}, P))
    if "D" in fams:
        tests += [("D", {p: P - 1, h: hv}, P) for hv in roots_in(P, lambda x: x**4 - 1)]
    if "K" in fams:
        tests += [("K", {q: P - 1, f: P - 1, h: hv}, P) for hv in roots_in(P, lambda x: x**8 + 1)]
    if "L" in fams:
        tests += [("L", {q: P - 1, f: 1, h: hv}, P) for hv in roots_in(P, lambda x: x**4 - 1)]
        tests += [("L", {q: P - 1, f: P - 1, h: hv}, P) for hv in roots_in(P, lambda x: x**4 + 1)]
    if "P" in fams:
        for fv in range(2, 8):
            for hv in roots_in(P, lambda x: (fv - 1) ** 2 * x**4 - 1):
                tests.append(("P", {f: fv, h: hv}, P))
    if "Q" in fams:
        tests += [("Q", {h: hv}, P) for hv in roots_in(P, lambda x: x**8 + 1)]
    return tests


def fp_ok(fam, pt, P):
    from zz14641.families import fp_eval as ev
    return all(ev(e, pt, P) != 0 for e in fam.nonzero)


def map_is_endomorphism(A, imgs):
    for name, terms in dv.relation_terms(A).items():
        val = A.zero()
        for c, (l1, l2) in terms:
            val = A.add(val, A.scale(c, A.mul(imgs[l1], imgs[l2])))
        if not A.is_zero(val):
            return False
    return True


def closure(mats):
    """Finite matrix group generated by mats (exact SymPy)."""
    I4 = sp.eye(4)
    elems = [I4]
    keys = {tuple(I4)}
    frontier = [I4]
    while frontier:
        new = []
        for a in frontier:
            for m in mats:
                b = sp.simplify(a * m)
                k = tuple(b)
                if k not in keys:
                    keys.add(k)
                    elems.append(b)
                    new.append(b)
        frontier = new
        if len(elems) > 200:
            break
    return elems


def translation_locus(fam):
    """For each coordinate chart s_k = 1 (k = 0..3), the parameter locus on
    which a translation s with s_k = 1 exists (list of polynomials whose zero
    set is the projection), or None if there is none."""
    s = sp.symbols("s0:4")
    # relations as coefficient dictionaries over words (a, b)
    q12, q11 = fam.Q
    p12, p11 = fam.P
    rels = [{(1, 0): 1, (0, 1): -q12, (0, 0): -q11}, {(3, 2): 1, (2, 3): -p12, (2, 2): -p11}]
    for i in (1, 2):
        for s_ in (1, 2):
            r = {(1 + i, s_ - 1): 1}
            for j in (1, 2):
                for t in (1, 2):
                    key = (t - 1, 1 + j)
                    r[key] = r.get(key, 0) - fam.a(i, j, s_, t)
            rels.append(r)
    eqs = []
    for r in rels:
        lin = [0] * 4
        const = 0
        for (a, b), c in r.items():
            lin[b] += c * s[a]
            lin[a] += c * s[b]
            const += c * s[a] * s[b]
        eqs += [sp.expand(e) for e in lin] + [sp.expand(const)]
    out = []
    gens = list(fam.params)
    N = sp.Integer(1)
    for e in fam.nonzero:
        N *= e
    tt = sp.Symbol("_t")
    for k in range(4):
        sys_ = [sp.numer(sp.together(e.subs(s[k], 1))) for e in eqs]
        sys_ = [e for e in sys_ if e != 0]
        others = [v for i, v in enumerate(s) if i != k]
        Gb = sp.groebner(sys_ + [sp.expand(m) for m in fam.minpoly.values()] + [1 - tt * N],
                         *others, tt, *gens, order="lex")
        if list(Gb.exprs) == [1]:
            out.append(None)
        else:
            elim = [e for e in Gb.exprs if not (e.free_symbols & (set(others) | {tt}))]
            out.append(elim if elim else [sp.Integer(0)])
    return out


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
