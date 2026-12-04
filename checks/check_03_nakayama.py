"""Check 03 - Nakayama automorphisms (Section 7) and the two planes (Section 8).

Exact (SymPy):
* Proposition 7.1 applied to Table 8 reproduces D = det_r(sigma),
  H = hdet(sigma), N_x = Q^{-1} D^{-1}, N_y = H P^{-1} of Table 2.
* Remark 7.2 (CSW): -(J^T)^{-1} J = P^{-1} and H P^{-1} = P^{-1} H.
* Remark 7.5: d(N_x) d(N_y) = 1 for every row.
* Table 3 (Corollary 7.4): the Calabi--Yau locus {N_x = N_y = I}.
* Table 4 (Theorem 8.4): the locus Delta where N_x, N_y share an eigenvalue
  (resultant of the characteristic polynomials).
* Proposition 8.3: the locus where N_x and N_y are similar.
Loci are compared with Groebner bases inside the admissible parameter range.

Independent (F_P, random admissible points): the Nakayama automorphism
computed from the twisted superpotential spanning W_4 (convention
Ext^4_{B^e}(B, B^e) = 1B^nu; the method is first validated on the quantum
plane, the Jordan plane and a skew polynomial ring) is block diagonal, equals
(N_x, N_y) of Table 2, and has homological determinant 1.
"""

from __future__ import annotations

import sys

import numpy as np
import sympy as sp

from _common import Report, parse_args, rng_for, selected_families

from zz14641 import ideals, quadratic
from zz14641.families import FAMILIES, fp_matrix
from zz14641.fields import LARGE_PRIMES, PrimeField
from zz14641.paper_data import CALABI_YAU, DELTA, NAKAYAMA, SWAP_NECESSARY

lam = sp.Symbol("lam")


def plane_matrix(c12, c11):
    """The matrix PP of [ZVZ, (1.6)] for the plane (c12, c11)."""
    return sp.Matrix([[c12, 0], [-(1 + 1 / c12) * c11, 1 / c12]])


def relation_coeff_matrix(c12, c11):
    """R_x: entry (s,t) is the coefficient of z_s z_t in z2 z1 - c12 z1 z2 - c11 z1^2."""
    return sp.Matrix([[-c11, -c12], [1, 0]])


def d_scalar(fam, A, plane):
    """d(a): scalar of a (x) a on the relation line (row convention A^T R A)."""
    c12, c11 = fam.Q if plane == "x" else fam.P
    R = relation_coeff_matrix(c12, c11)
    T = A.T * R * A
    d = sp.simplify(T[1, 0] / R[1, 0])
    return d, T - d * R


def formula_nakayama(fam):
    Sig = fam.Sigma
    B = {(i, j): fam.Sigma_block(i, j, Sig) for i in (1, 2) for j in (1, 2)}
    p12, p11 = fam.P
    q12, q11 = fam.Q
    Dm = B[1, 1] * B[2, 2] - p12 * B[2, 1] * B[1, 2] - p11 * B[1, 1] * B[1, 2]
    Rx = relation_coeff_matrix(q12, q11)
    H = sp.zeros(2)
    resid = []
    for i in (1, 2):
        for j in (1, 2):
            L = sum((B[i, k].T * Rx * B[k, j] for k in (1, 2)), sp.zeros(2))
            H[i - 1, j - 1] = L[1, 0]                      # R_x[1,0] = 1
            resid += list(L - L[1, 0] * Rx)
    PP, QQ = plane_matrix(p12, p11), plane_matrix(q12, q11)
    Nx = QQ.inv() * Dm.inv()
    Ny = H * PP.inv()
    return Dm, H, Nx, Ny, PP, resid


def mat_zero(fam, M):
    return all(fam.is_zero(e) for e in M)


def is_identically_scalar(fam, M):
    return fam.is_zero(M[0, 1]) and fam.is_zero(M[1, 0]) and fam.is_zero(M[0, 0] - M[1, 1])


def scalar_ideal(M):
    return [M[0, 1], M[1, 0], M[0, 0] - M[1, 1]]


def main(argv=None):
    args = parse_args(__doc__, argv)
    rep = Report("Check 03: Nakayama automorphisms, Calabi-Yau, Delta, interchanges",
                 verbose=not args.quiet)
    fams = selected_families(args)

    # ---------------------------------------------------------------- exact
    for name in fams:
        fam = FAMILIES[name]
        Dm, H, Nx, Ny, PP, resid = formula_nakayama(fam)
        tD, tH, tNx, tNy = NAKAYAMA[name]
        rep.check(f"{name}: eq. (7.2) defines H (the sums are multiples of R_x)",
                  all(fam.is_zero(e) for e in resid))
        rep.check(f"{name}: Table 2, D = det_r(sigma)", mat_zero(fam, Dm - tD))
        rep.check(f"{name}: Table 2, H = hdet(sigma)", mat_zero(fam, H - tH))
        rep.check(f"{name}: Table 2, N_x = Q^-1 D^-1", mat_zero(fam, Nx - tNx))
        rep.check(f"{name}: Table 2, N_y = H P^-1", mat_zero(fam, Ny - tNy))
        p12, p11 = fam.P
        Jc = sp.Matrix([[-p11, -p12], [1, 0]])
        rep.check(f"{name}: Remark 7.2, -(J^T)^-1 J = P^-1 and H P^-1 = P^-1 H",
                  mat_zero(fam, -(Jc.T).inv() * Jc - PP.inv())
                  and mat_zero(fam, H * PP.inv() - PP.inv() * H))
        dx, rx = d_scalar(fam, tNx, "x")
        dy, ry = d_scalar(fam, tNy, "y")
        rep.check(f"{name}: Remark 7.5, d(N_x) d(N_y) = 1",
                  mat_zero(fam, rx) and mat_zero(fam, ry) and fam.is_zero(dx * dy - 1))

        # ---- Calabi--Yau locus (Table 3)
        cy_eqs = list(tNx - sp.eye(2)) + list(tNy - sp.eye(2))
        table = CALABI_YAU[name]
        if table is None:
            ok = ideals.is_empty(fam, cy_eqs)
        else:
            ok = ideals.same_zero_set(fam, cy_eqs, table)
        rep.check(f"{name}: Table 3, Calabi-Yau iff "
                  + ("never" if table is None else " and ".join(f"{t}=0" for t in table)), ok)

        # ---- Delta (Table 4)
        cx = (lam * sp.eye(2) - tNx).det()
        cy = (lam * sp.eye(2) - tNy).det()
        res = sp.resultant(sp.numer(sp.together(cx)), sp.numer(sp.together(cy)), lam)
        ok = ideals.same_zero_set(fam, [res], [ideals.union_poly(DELTA[name])])
        rep.check(f"{name}: Table 4, Delta = " + " or ".join(f"{t}=0" for t in DELTA[name]), ok)

        # ---- similarity of N_x and N_y (Proposition 8.3)
        sx_always, sy_always = is_identically_scalar(fam, tNx), is_identically_scalar(fam, tNy)
        sx_never = ideals.is_empty(fam, scalar_ideal(tNx))
        sy_never = ideals.is_empty(fam, scalar_ideal(tNy))
        tr_det = [tNx.trace() - tNy.trace(), tNx.det() - tNy.det()]
        table = SWAP_NECESSARY[name]
        if sx_always and sy_always:
            locus = list(tNx - tNy)
            how = "both scalar"
        elif (sx_always and sy_never) or (sy_always and sx_never):
            locus = None
            how = "exactly one scalar"
        elif sy_always:
            locus = scalar_ideal(tNx) + list(tNx - tNy)
            how = "N_y scalar"
        elif sx_always:
            locus = scalar_ideal(tNy) + list(tNx - tNy)
            how = "N_x scalar"
        else:
            # both non-scalar on the tr/det locus is required
            bad = [m for m, never in ((tNx, sx_never), (tNy, sy_never)) if not never]
            if any(not ideals.is_empty(fam, tr_det + scalar_ideal(m)) for m in bad):
                rep.check(f"{name}: Prop 8.3 (case analysis)", False, "mixed scalar loci")
                continue
            locus = tr_det
            how = "both non-scalar: trace and determinant"
        if locus is None:
            ok = table is None
        elif table is None:
            ok = ideals.is_empty(fam, locus)
        else:
            ok = ideals.same_zero_set(fam, locus, table)
        rep.check(f"{name}: Prop 8.3, N_x ~ N_y iff "
                  + ("impossible" if table is None else " and ".join(f"{t}=0" for t in table)),
                  ok, how)

    # --------------------------------------------------------- independent: F_P
    for P in (LARGE_PRIMES[:1] if args.quick else LARGE_PRIMES[:2]):
        F = PrimeField(P)
        # validation of the superpotential method
        c = 98765
        mu = quadratic.superpotential_twist(quadratic.plane_relation(c, 0, P), 2, P)
        rep.check(f"F_{P}: superpotential method gives diag(q^-1, q) on the quantum plane",
                  mu.tolist() == [[F.inv(c), 0], [0, c]])
        mu = quadratic.superpotential_twist(quadratic.plane_relation(1, 1, P), 2, P)
        rep.check(f"F_{P}: superpotential method gives y2 -> 2y1 + y2 on the Jordan plane",
                  mu.tolist() == [[1, 0], [2, 1]])
        rng = rng_for(args, f"skew{P}")
        pij = {(i, j): F.random_nonzero(rng) for i in range(4) for j in range(i + 1, 4)}
        R = np.zeros((6, 16), dtype=np.int64)
        r = 0
        for (i, j), v in pij.items():
            R[r, 4 * j + i] = 1
            R[r, 4 * i + j] = (-v) % P
            r += 1
        M = quadratic.superpotential_twist(quadratic.koszul_space(R, P, 4)[0], 4, P)

        def pp(i, j):
            return 1 if i == j else (pij[(i, j)] if i < j else F.inv(pij[(j, i)]))
        expect = []
        for i in range(4):
            v = 1
            for j in range(4):
                v = v * pp(j, i) % P
            expect.append(v)
        rep.check(f"F_{P}: superpotential method agrees with [LWW, Thm 3.3] on a skew "
                  f"polynomial ring in 4 variables",
                  np.array_equal(M, np.diag(expect)))

        rng = rng_for(args, f"nak{P}")
        npts = 1 if args.quick else 2
        for name in fams:
            fam = FAMILIES[name]
            tD, tH, tNx, tNy = NAKAYAMA[name]
            for _ in range(npts):
                pt = fam.fp_point(F, rng)
                Mnu, w = quadratic.nakayama_fp(fam, pt, P)
                bd = not np.any(Mnu[:2, 2:]) and not np.any(Mnu[2:, :2])
                ok = bd and np.array_equal(Mnu[:2, :2], fp_matrix(tNx, pt, P)) \
                    and np.array_equal(Mnu[2:, 2:], fp_matrix(tNy, pt, P))
                hd = quadratic.scalar_on_line(Mnu, w, 4, P)
                rep.check(f"{name}: superpotential Nakayama = (N_x, N_y) of Table 2 and "
                          f"hdet = 1 at a random point of F_{P}", ok and hd == 1)
    return rep.summary()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
