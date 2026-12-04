"""Bigraded linear algebra over F_P.

B = (+) B_(a,b), where B_(a,b) has the basis x1^(a-i) x2^i y1^(b-j) y2^j,
flattened as index i*(b+1) + j.  Left and right multiplication by the
generators are Kronecker products of small tables:

    L_{x_s} = LX_s(a) (x) I,               R_{y_j} = I (x) RY_j(b),
    R_{x_s} = sum_t RX_t(a) (x) D_{s,t}(b),  L_{y_j} = sum_k C_{j,k}(a) (x) LY_k(b),

where y^n x_s = sum_t sum_n' D_{s,t}[n',n] x_t y^n' and
      y_j x^m = sum_k sum_m' C_{j,k}[m',m] x^m' y_k   (computed exactly with
the PBW engine).  All matrices are int64 with entries in [0, P).
"""

from __future__ import annotations

import numpy as np

from .algebra import PBWAlgebra
from .fields import nullspace_mod, rank_mod, solve_mod


class BigradedFp:
    def __init__(self, alg: PBWAlgebra):
        if alg.C.exact:
            raise TypeError("BigradedFp needs an algebra over F_P")
        self.alg = alg
        self.P = alg.C.P
        self._plane = {}       # ('LX'|'RX'|'LY'|'RY', s, a) -> matrix
        self._C = {}           # (j, k, a)
        self._D = {}           # (s, t, b)
        self._ops = {}         # cache of operators

    # ---- plane tables -------------------------------------------------------------
    def _plane_mat(self, kind, s, a):
        key = (kind, s, a)
        if key in self._plane:
            return self._plane[key]
        plane = self.alg.Ax if kind in ("LX", "RX") else self.alg.Ay
        left = kind in ("LX", "LY")
        M = np.zeros((a + 2, a + 1), dtype=np.int64)
        for i in range(a + 1):
            mono = {(a - i, i): 1}
            img = plane.left_letter(mono, s) if left else plane.right_letter(mono, s)
            for (u, v), c in img.items():
                M[v, i] = c % self.P
        self._plane[key] = M
        return M

    def LX(self, s, a):
        return self._plane_mat("LX", s, a)

    def RX(self, s, a):
        return self._plane_mat("RX", s, a)

    def LY(self, j, b):
        return self._plane_mat("LY", j, b)

    def RY(self, j, b):
        return self._plane_mat("RY", j, b)

    def Dmat(self, s, t, b):
        key = (s, t, b)
        if key not in self._D:
            for tt in (1, 2):
                self._D[(s, tt, b)] = np.zeros((b + 1, b + 1), dtype=np.int64)
            for j in range(b + 1):
                for (u, (c2, d2)), c in self.alg.yx_letter(b - j, j, s).items():
                    self._D[(s, u, b)][d2, j] = c % self.P
        return self._D[key]

    def Cmat(self, j, k, a):
        key = (j, k, a)
        if key not in self._C:
            for kk in (1, 2):
                self._C[(j, kk, a)] = np.zeros((a + 1, a + 1), dtype=np.int64)
            yc, yd = (1, 0) if j == 1 else (0, 1)
            for i in range(a + 1):
                for ((i1, i2), (c2, d2)), c in self.alg.yx_mono(yc, yd, a - i, i).items():
                    kk = 1 if (c2, d2) == (1, 0) else 2
                    self._C[(j, kk, a)][i2, i] = c % self.P
        return self._C[key]

    # ---- operators on B_(a,b) ---------------------------------------------------------
    def op(self, kind, v, a, b):
        """kind in {'L','R'}, v in {'x1','x2','y1','y2'}."""
        key = (kind, v, a, b)
        if key in self._ops:
            return self._ops[key]
        P = self.P
        idx = int(v[1])
        if v[0] == "x":
            if kind == "L":
                M = np.kron(self.LX(idx, a), np.eye(b + 1, dtype=np.int64)) % P
            else:
                M = sum(np.kron(self.RX(t, a), self.Dmat(idx, t, b)) for t in (1, 2)) % P
        else:
            if kind == "R":
                M = np.kron(np.eye(a + 1, dtype=np.int64), self.RY(idx, b)) % P
            else:
                M = sum(np.kron(self.Cmat(idx, k, a), self.LY(k, b)) for k in (1, 2)) % P
        if len(self._ops) > 4000:
            self._ops.clear()
        self._ops[key] = M
        return M

    # ---- conversions -------------------------------------------------------------------
    @staticmethod
    def dim(a, b):
        return (a + 1) * (b + 1)

    def to_vec(self, elem):
        """Bihomogeneous dict element -> (a, b, vector)."""
        if not elem:
            raise ValueError("zero element has no bidegree")
        degs = {(k[0] + k[1], k[2] + k[3]) for k in elem}
        if len(degs) != 1:
            raise ValueError(f"element is not bihomogeneous: {degs}")
        a, b = degs.pop()
        vec = np.zeros(self.dim(a, b), dtype=np.int64)
        for (a1, a2, b1, b2), c in elem.items():
            vec[a2 * (b + 1) + b2] = c % self.P
        return a, b, vec

    def from_vec(self, a, b, vec):
        out = {}
        for i in range(a + 1):
            for j in range(b + 1):
                c = int(vec[i * (b + 1) + j]) % self.P
                if c:
                    out[(a - i, i, b - j, j)] = c
        return out

    # ---- products ----------------------------------------------------------------------
    def right_word(self, a, b, vec, word):
        for v in word:
            vec = self.op("R", v, a, b) @ vec % self.P
            if v[0] == "x":
                a += 1
            else:
                b += 1
        return a, b, vec

    def mul(self, u, v):
        """u, v given as (a, b, vec).  Returns (a+c, b+d, vec)."""
        a, b, uvec = u
        c, d, vvec = v
        P = self.P
        out = np.zeros(self.dim(a + c, b + d), dtype=np.int64)
        # u * x^m for all x-monomials m of degree c
        xs = {}
        for i in range(c + 1):
            word = ["x1"] * (c - i) + ["x2"] * i
            xs[i] = self.right_word(a, b, uvec, word)[2]
        for i in range(c + 1):
            for j in range(d + 1):
                coef = int(vvec[i * (d + 1) + j]) % P
                if not coef:
                    continue
                word = ["y1"] * (d - j) + ["y2"] * j
                _, _, w = self.right_word(a + c, b, xs[i], word)
                out = (out + coef * w) % P
        return a + c, b + d, out

    def power(self, u, n):
        res = None
        for _ in range(n):
            res = u if res is None else self.mul(res, u)
        return res

    # ---- center and normal elements ---------------------------------------------------
    def commutator_system(self, a, b):
        P = self.P
        blocks = []
        for v in ("x1", "x2", "y1", "y2"):
            blocks.append((self.op("L", v, a, b) - self.op("R", v, a, b)) % P)
        return np.vstack(blocks)

    def center(self, a, b):
        """Basis (rows) of Z(B)_(a,b)."""
        return nullspace_mod(self.commutator_system(a, b), self.P)

    def is_central(self, u):
        a, b, vec = u
        return not np.any(self.commutator_system(a, b) @ vec % self.P)

    def normal_system(self, a, b, alpha, beta):
        """Equations for n in B_(a,b) with n v = g(v) n for v = x_s, y_j,
        where g = alpha (+) beta is block diagonal (alpha, beta 2x2 over F_P,
        rows = images: g(x_s) = sum_t alpha[s][t] x_t)."""
        P = self.P
        rows = []
        for s in (1, 2):
            M = self.op("R", f"x{s}", a, b).copy()
            for t in (1, 2):
                M = (M - int(alpha[s - 1][t - 1]) * self.op("L", f"x{t}", a, b)) % P
            rows.append(M)
        for j in (1, 2):
            M = self.op("R", f"y{j}", a, b).copy()
            for k in (1, 2):
                M = (M - int(beta[j - 1][k - 1]) * self.op("L", f"y{k}", a, b)) % P
            rows.append(M)
        return np.vstack(rows)

    def normal_elements(self, a, b, alpha, beta):
        """Basis of {n in B_(a,b) : n v = g(v) n}, i.e. Ad_n = g on B_1."""
        return nullspace_mod(self.normal_system(a, b, alpha, beta), self.P)

    def conjugation_of(self, u):
        """If u (bihomogeneous) is normal with Ad_u block diagonal, return
        (alpha, beta); otherwise None."""
        a, b, vec = u
        P = self.P
        res = []
        for letters in (("x1", "x2"), ("y1", "y2")):
            L = np.column_stack([self.op("L", w, a, b) @ vec % P for w in letters])
            if rank_mod(L, P) < 2:
                return None
            rows = []
            for v in letters:
                target = self.op("R", v, a, b) @ vec % P          # u v
                sol = solve_mod(L, target, P)                      # = sum c_w w u
                if sol is None:
                    return None
                rows.append(sol)
            res.append(np.array(rows, dtype=np.int64))
        return res[0], res[1]

    # ---- block-diagonal automorphisms ----------------------------------------------------
    def plane_power_matrix(self, mat, a, side):
        """Matrix of the plane automorphism with 2x2 matrix ``mat`` on the
        degree-a part of A_x (side='x') or A_y (side='y')."""
        P = self.P
        R = self.RX if side == "x" else self.RY
        M = np.zeros((a + 1, a + 1), dtype=np.int64)
        cols = {(0, 0): np.array([1], dtype=np.int64)}

        def col(d, i):
            if (d, i) in cols:
                return cols[(d, i)]
            if i > 0:
                prev, row = col(d - 1, i - 1), mat[1]
            else:
                prev, row = col(d - 1, 0), mat[0]
            out = np.zeros(d + 1, dtype=np.int64)
            for t in (1, 2):
                c = int(row[t - 1]) % P
                if c:
                    out = (out + c * ((R(t, d - 1) @ prev) % P)) % P
            cols[(d, i)] = out
            return out

        for i in range(a + 1):
            M[:, i] = col(a, i)
        return M

    def apply_bd(self, alpha, beta, u):
        a, b, vec = u
        Ma = self.plane_power_matrix(alpha, a, "x")
        Mb = self.plane_power_matrix(beta, b, "y")
        return a, b, (np.kron(Ma, Mb) % self.P) @ vec % self.P
