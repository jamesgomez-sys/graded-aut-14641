"""Ozone groups at sample PI parameters (Section 11), over F_P.

By [CGWZ25, Lemma 1.9] (Remark 11.1 of the paper) Oz(B) is contained in
BD(B) and consists of conjugations by bihomogeneous normal elements.  For a
point of F_P we compute

* Z_box: the center of B in all bidegrees (a, b) with a, b <= box;
* the UPPER bound  S_box = {g in BD(B) : g fixes Z_box pointwise}, as the
  union over the classes gamma of Gamma of the torus elements t with
  t*gamma = id on Z_box (an exact lattice computation, Smith normal form);
* the LOWER bound: for a generating set of S_box, bihomogeneous normal
  elements n of B with n v = g(v) n for every generator v.  Conjugations by
  normal elements fix the center, so they lie in Oz(B).

When every generator of S_box is realized by a normal element, Oz(B) = S_box.
The prime P is chosen with P = 1 mod 20160, so every torus element of
S_box is defined over F_P in the cases used here (the check verifies that
the count over F_P equals the lattice index).
"""

from __future__ import annotations

from collections import Counter
from math import gcd

import numpy as np

from .algebra import PBWAlgebra
from .bigraded import BigradedFp
from .coeffs import FpCoeffs
from .fields import nullspace_mod, rank_mod, rref_mod

# ----------------------------------------------------------- Smith normal form

def smith(A):
    """Integer Smith normal form: returns (U, D, V) with U A V = D, U, V
    unimodular (lists of lists of Python ints)."""
    A = [list(map(int, r)) for r in A]
    m, n = len(A), (len(A[0]) if A else 0)
    U = [[int(i == j) for j in range(m)] for i in range(m)]
    V = [[int(i == j) for j in range(n)] for i in range(n)]

    def swap_rows(M, i, j):
        M[i], M[j] = M[j], M[i]

    def swap_cols(M, i, j):
        for r in M:
            r[i], r[j] = r[j], r[i]

    t = 0
    while t < min(m, n):
        # pivot: smallest nonzero |entry| in the submatrix
        piv = None
        for i in range(t, m):
            for j in range(t, n):
                if A[i][j] and (piv is None or abs(A[i][j]) < abs(A[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            break
        i, j = piv
        swap_rows(A, t, i), swap_rows(U, t, i)
        swap_cols(A, t, j), swap_cols(V, t, j)
        done = False
        while not done:
            done = True
            for i in range(t + 1, m):
                if A[i][t]:
                    qq = A[i][t] // A[t][t]
                    A[i] = [a - qq * b for a, b in zip(A[i], A[t])]
                    U[i] = [a - qq * b for a, b in zip(U[i], U[t])]
                    if A[i][t]:
                        swap_rows(A, t, i), swap_rows(U, t, i)
                        done = False
            for j in range(t + 1, n):
                if A[t][j]:
                    qq = A[t][j] // A[t][t]
                    for r in range(m):
                        A[r][j] -= qq * A[r][t]
                    for r in range(n):
                        V[r][j] -= qq * V[r][t]
                    if A[t][j]:
                        swap_cols(A, t, j), swap_cols(V, t, j)
                        done = False
            if done:
                # divisibility condition
                for i in range(t + 1, m):
                    for j in range(t + 1, n):
                        if A[i][j] % A[t][t]:
                            A[t] = [a + b for a, b in zip(A[t], A[i])]
                            U[t] = [a + b for a, b in zip(U[t], U[i])]
                            done = False
                            break
                    if not done:
                        break
        if A[t][t] < 0:
            A[t] = [-a for a in A[t]]
            U[t] = [-a for a in U[t]]
        t += 1
    return U, A, V


def lattice_index(W):
    """[Z^r : L] for L spanned by the rows of the integer matrix W (or 0 if
    L has rank < r)."""
    if not len(W):
        return 0
    _, D, _ = smith(W)
    r = len(W[0])
    d = [D[i][i] for i in range(min(len(D), r))]
    if len(d) < r or any(x == 0 for x in d):
        return 0
    out = 1
    for x in d:
        out *= x
    return out


def solve_torus(W, targets_log, modulus):
    """All x in (Z/modulus)^r with W x = targets (mod modulus).
    W: k x r integer matrix, targets_log: k integers.  Returns a list of
    solutions (lists), or [] if none; raises if the solution set is not finite
    modulo modulus in the sense that a free coordinate remains."""
    k = len(W)
    r = len(W[0])
    U, D, V = smith(W)
    Ue = [sum(U[i][j] * targets_log[j] for j in range(k)) % modulus for i in range(k)]
    sols_y = [[]]
    for i in range(r):
        d = D[i][i] if i < k else 0
        if d == 0:
            raise ValueError("torus part not finite: increase the box")
        g = gcd(d, modulus)
        if Ue[i] % g:
            return []
        # d y = Ue (mod modulus): y = y0 + j*modulus/g
        dd, rhs, mm = d // g, Ue[i] // g, modulus // g
        y0 = rhs * pow(dd % mm, -1, mm) % mm if mm > 1 else 0
        sols_y = [s + [y0 + j * mm] for s in sols_y for j in range(g)]
    for i in range(r, k):
        if Ue[i] % modulus:
            return []
    out = []
    for y in sols_y:
        out.append([sum(V[a][b] * y[b] for b in range(r)) % modulus for a in range(r)])
    return out


# --------------------------------------------------------------- the computation

class OzoneBox:
    def __init__(self, fam, point, F, torus_weights, gamma_reps, box, cache_center=None):
        """torus_weights: dict letter -> weight vector in Z^r (letters x1, x2,
        y1, y2); the torus T_r = BD(B)^o acts by t(v) = t^{w(v)} v.
        gamma_reps: list of (alpha, beta) 2x2 matrices over F_P representing
        Gamma = BD(B)/T_r (the identity included)."""
        self.fam, self.pt, self.F, self.P = fam, dict(point), F, F.P
        self.alg = PBWAlgebra(fam, FpCoeffs(F.P, point))
        self.bg = BigradedFp(self.alg)
        self.w = {k: tuple(v) for k, v in torus_weights.items()}
        self.r = len(next(iter(self.w.values())))
        self.gamma = [(np.asarray(a, dtype=np.int64) % self.P, np.asarray(b, dtype=np.int64) % self.P)
                      for a, b in gamma_reps]
        self.box = box
        self.center = {}            # (a, b) -> basis rows

    # ---- center ------------------------------------------------------------------------
    def compute_center(self, progress=None):
        for a in range(self.box + 1):
            for b in range(self.box + 1):
                if a == b == 0:
                    continue
                Z = self.bg.center(a, b)
                if Z.shape[0]:
                    self.center[(a, b)] = Z
        return self.center

    def weight_of_index(self, a, b, idx):
        i, j = divmod(idx, b + 1)
        e = {"x1": a - i, "x2": i, "y1": b - j, "y2": j}
        return tuple(sum(e[l] * self.w[l][k] for l in e) for k in range(self.r))

    def center_weight_spaces(self):
        """{(a, b, weight): basis rows of Z(B) in that T_r-weight space}."""
        out = {}
        P = self.P
        for (a, b), Z in self.center.items():
            groups = {}
            for idx in range(Z.shape[1]):
                groups.setdefault(self.weight_of_index(a, b, idx), []).append(idx)
            for wt, idxs in groups.items():
                proj = np.zeros_like(Z)
                proj[:, idxs] = Z[:, idxs]
                R, piv = rref_mod(proj, P)
                if R.shape[0]:
                    out[(a, b, wt)] = R
        return out

    # ---- upper bound -------------------------------------------------------------------
    def upper_bound(self):
        """S_box as a list of (alpha, beta, gamma_index)."""
        P = self.P
        spaces = self.center_weight_spaces()
        weights = [k[2] for k in spaces]
        elems = []
        gen = self.F.gen
        for gi, (al, be) in enumerate(self.gamma):
            ok = True
            targets = []
            for (a, b, wt), Zb in spaces.items():
                c = None
                for z in Zb:
                    _, _, gz = self.bg.apply_bd(al, be, (a, b, z))
                    # gz must be c * z with the same c for the whole space
                    k = int(np.nonzero(z)[0][0])
                    cz = int(gz[k]) * pow(int(z[k]), P - 2, P) % P
                    if np.any((gz - cz * z) % P):
                        ok = False
                        break
                    if c is None:
                        c = cz
                    elif c != cz:
                        ok = False
                        break
                if not ok:
                    break
                targets.append(self.F.dlog(pow(c, P - 2, P)))
            if not ok:
                continue
            sols = solve_torus([list(w) for w in weights], targets, P - 1)
            for x in sols:
                t = [pow(gen, xi, P) for xi in x]
                tx = np.diag([self._tval(t, "x1"), self._tval(t, "x2")])
                ty = np.diag([self._tval(t, "y1"), self._tval(t, "y2")])
                # g = t o gamma: matrix gamma * t (row convention)
                elems.append(((al @ tx) % P, (be @ ty) % P, gi))
        self.weights = weights
        return elems

    def _tval(self, t, letter):
        P = self.P
        v = 1
        for ti, wi in zip(t, self.w[letter]):
            v = v * pow(ti, wi % (P - 1), P) % P
        return v

    def torus_index(self):
        return lattice_index([list(w) for w in self.weights])

    # ---- lower bound -------------------------------------------------------------------
    def realize(self, elems, maxdeg, nbox=None, limit_pending=None):
        """Lower bound.  Search bihomogeneous normal elements n, in increasing
        total degree <= maxdeg (each partial degree <= nbox), with Ad_n equal to
        an element of ``elems`` not yet in the subgroup H generated by the
        conjugations found so far.  Returns (found, H) where found lists
        (alpha, beta, (a, b)) and H is the set of keys of the generated group.
        Conjugation by a normal element fixes Z(B), so H <= Oz(B)."""
        P = self.P
        nbox = self.box if nbox is None else nbox
        I2 = np.eye(2, dtype=np.int64)
        target = {key_bd((al, be)): (al, be) for al, be, _ in elems}
        H = {key_bd((I2, I2))}
        found = []
        for d in range(1, maxdeg + 1):
            for a in range(0, d + 1):
                b = d - a
                if a > nbox or b > nbox:
                    continue
                dim = BigradedFp.dim(a, b)
                pending = [k for k in target if k not in H]
                if not pending:
                    return found, H
                if limit_pending and len(pending) > limit_pending:
                    pending = pending[:limit_pending]
                for k in pending:
                    if k in H:
                        continue
                    al, be = target[k]
                    M = self.bg.normal_system(a, b, al, be)
                    if rank_mod(M, P) < dim:
                        found.append((al, be, (a, b)))
                        H = {key_bd(x) for x in generate([(f0, f1) for f0, f1, _ in found], P)}
            if all(k in H for k in target):
                return found, H
        return found, H

    def find_normal(self, alpha, beta, maxdeg=None):
        """A bihomogeneous normal element n with Ad_n = (alpha, beta), searched
        in increasing total degree; returns (a, b, vec) or None."""
        maxdeg = maxdeg if maxdeg is not None else 2 * self.box
        for d in range(1, maxdeg + 1):
            for a in range(0, d + 1):
                b = d - a
                if a > self.box or b > self.box:
                    continue
                N = self.bg.normal_elements(a, b, alpha, beta)
                if N.shape[0]:
                    return a, b, N[0]
        return None


# ---------------------------------------------------------------- group helpers

def compose_bd(g1, g2, P):
    """(alpha, beta) of g1 o g2 (apply g2 first) in the row convention."""
    return ((g2[0] @ g1[0]) % P, (g2[1] @ g1[1]) % P)


def key_bd(g):
    return tuple(np.asarray(g[0]).reshape(-1)) + tuple(np.asarray(g[1]).reshape(-1))


def order_bd(g, P, limit=100000):
    """Order of the block-diagonal element g."""
    I2 = np.eye(2, dtype=np.int64)
    one = key_bd((I2, I2))
    x, k = (np.asarray(g[0]) % P, np.asarray(g[1]) % P), 1
    while key_bd(x) != one:
        x = compose_bd(x, g, P)
        k += 1
        if k > limit:
            raise RuntimeError("element of large order")
    return k


def generate(gens, P, limit=100000):
    I2 = np.eye(2, dtype=np.int64)
    elems = {key_bd((I2, I2)): (I2, I2)}
    frontier = [(I2, I2)]
    while frontier:
        new = []
        for a in frontier:
            for g in gens:
                b = compose_bd(a, g, P)
                k = key_bd(b)
                if k not in elems:
                    elems[k] = b
                    new.append(b)
        frontier = new
        if len(elems) > limit:
            raise RuntimeError("group too large")
    return list(elems.values())


def is_abelian(elems, P):
    return all(np.array_equal(compose_bd(a, b, P)[0], compose_bd(b, a, P)[0])
               and np.array_equal(compose_bd(a, b, P)[1], compose_bd(b, a, P)[1])
               for a in elems for b in elems)


def order_of(g, P, maxn=10**6):
    I2 = np.eye(2, dtype=np.int64)
    x, n = g, 1
    while not (np.array_equal(x[0], I2) and np.array_equal(x[1], I2)):
        x = compose_bd(x, g, P)
        n += 1
        if n > maxn:
            raise RuntimeError("order too large")
    return n


def generating_set(elems, P):
    """A small generating set (greedy) of a finite group given by its elements."""
    elems = sorted(elems, key=lambda g: -order_of(g, P))
    gens, sub = [], {key_bd((np.eye(2, dtype=np.int64),) * 2)}
    for g in elems:
        if key_bd(g) in sub:
            continue
        gens.append(g)
        sub = {key_bd(x) for x in generate(gens, P)}
        if len(sub) == len(elems):
            break
    return gens


def order_statistics(elems, P):
    return Counter(order_of(g, P) for g in elems)


def abelian_counts(cyclic_orders, d):
    """#{x in prod C_n : x^d = 1} for the abelian group prod_n C_n."""
    out = 1
    for n in cyclic_orders:
        out *= gcd(n, d)
    return out


def same_abelian_type(elems, P, cyclic_orders):
    """Compare a finite abelian group (by elements) with prod C_n via the
    numbers of solutions of x^d = 1 (these determine the isomorphism type)."""
    stats = order_statistics(elems, P)
    n_el = len(elems)
    if n_el != np.prod(cyclic_orders):
        return False
    exps = set()
    for o in stats:
        for d in range(1, o + 1):
            if o % d == 0:
                exps.add(d)
    for n in cyclic_orders:
        for d in range(1, n + 1):
            if n % d == 0:
                exps.add(d)
    for d in exps:
        got = sum(c for o, c in stats.items() if d % o == 0)
        if got != abelian_counts(cyclic_orders, d):
            return False
    return True
