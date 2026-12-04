"""Quadratic-algebra tools over F_P: relation space, Hilbert function,
Koszul spaces W_i, twisted superpotential, Nakayama automorphism,
homological determinant, degree-zero derivations.

Words of length n in the letters 0..3 = x1, x2, y1, y2 are indexed in base 4,
first letter most significant.  A linear map g on V = B_1 is a 4x4 matrix
G with g(v_a) = sum_b G[a, b] v_b (the paper's row convention).
"""

from __future__ import annotations

from functools import reduce

import numpy as np

from .families import fp_eval
from .fields import matmul_mod, nullspace_mod, rank_mod, solve_mod

LETTER_NAMES = ("x1", "x2", "y1", "y2")


def relation_matrix_fp(fam, point, P):
    """6 x 16 matrix over F_P: rows r_x, r_y, rho_11, rho_12, rho_21, rho_22
    (rho_is = y_i x_s - sum a_ijst x_t y_j), columns the words v_a v_b."""
    ev = lambda e: fp_eval(e, point, P)
    q12, q11 = ev(fam.Q[0]), ev(fam.Q[1])
    p12, p11 = ev(fam.P[0]), ev(fam.P[1])
    R = np.zeros((6, 16), dtype=np.int64)

    def w(a, b):
        return 4 * a + b

    R[0, w(1, 0)] = 1
    R[0, w(0, 1)] = (-q12) % P
    R[0, w(0, 0)] = (-q11) % P
    R[1, w(3, 2)] = 1
    R[1, w(2, 3)] = (-p12) % P
    R[1, w(2, 2)] = (-p11) % P
    Sig = fam.Sigma
    row = 2
    for i in (1, 2):
        for s in (1, 2):
            R[row, w(1 + i, s - 1)] = 1
            for j in (1, 2):
                for t in (1, 2):
                    c = ev(fam.a(i, j, s, t, Sig))
                    R[row, w(t - 1, 1 + j)] = (R[row, w(t - 1, 1 + j)] - c) % P
            row += 1
    return R


def annihilator(R, P):
    """Rows spanning R^perp: Q with Q r = 0 for every row r of R."""
    return nullspace_mod(R, P)


def _kron_eye(M, left, right):
    """I_left (x) M (x) I_right."""
    out = M
    if left:
        out = np.kron(np.eye(left, dtype=np.int64), out)
    if right:
        out = np.kron(out, np.eye(right, dtype=np.int64))
    return out


def ideal_span(R, n):
    """Spanning rows of I_n = sum_i V^i R V^(n-2-i) inside V^n."""
    blocks = []
    for i in range(n - 1):
        blocks.append(np.kron(np.kron(np.eye(4 ** i, dtype=np.int64), R),
                              np.eye(4 ** (n - 2 - i), dtype=np.int64)))
    return np.vstack(blocks)


def hilbert_dims(R, P, nmax=4):
    dims = [1, 4]
    for n in range(2, nmax + 1):
        dims.append(4 ** n - rank_mod(ideal_span(R, n) % P, P))
    return dims


def koszul_space(R, P, n):
    """Basis (rows) of W_n = intersection of V^i R V^(n-2-i)."""
    if n == 0:
        return np.ones((1, 1), dtype=np.int64)
    if n == 1:
        return np.eye(4, dtype=np.int64)
    Q = annihilator(R, P)
    eqs = [_kron_eye(Q, 4 ** i, 4 ** (n - 2 - i)) for i in range(n - 1)]
    return nullspace_mod(np.vstack(eqs) % P, P)


def apply_tensor(G, vec, n, P):
    """g^{(x) n} applied to a vector of V^{(x) n} (G in row convention)."""
    T = np.asarray(vec, dtype=np.int64).reshape((4,) * n) % P
    Gt = np.asarray(G, dtype=np.int64) % P
    for k in range(n):
        # new index b at slot k: sum_a T[..a..] G[a, b]
        T = np.moveaxis(np.tensordot(T, Gt, axes=([k], [0])) % P, -1, k)
    return T.reshape(-1) % P


def scalar_on_line(G, w, n, P):
    """The scalar c with g^{(x)n} w = c w (w spans a g-stable line)."""
    gw = apply_tensor(G, w, n, P)
    k = int(np.nonzero(w % P)[0][0])
    c = int(gw[k]) * pow(int(w[k]), P - 2, P) % P
    if np.any((gw - c * w) % P):
        raise ValueError("the line is not g-stable")
    return c


def superpotential_twist(w, d, P):
    """For the twisted superpotential w in V^{(x)d} return the matrix M of mu
    (row convention) determined by  w = (-1)^(d+1) sum_a w_a (x) mu(e_a),
    where w = sum_a e_a (x) w_a.  Raises if no such mu exists."""
    w = np.asarray(w, dtype=np.int64) % P
    dimV = 4 if w.size == 4 ** d else 2
    m = dimV ** (d - 1)
    first = w.reshape(dimV, m)              # rows: w_a  (split off first factor)
    last = w.reshape(m, dimV)               # columns: w'_b (split off last factor)
    sign = 1 if (d + 1) % 2 == 0 else P - 1
    # w'_b = sign * sum_a M[a, b] w_a   ->   first^T @ M[:, b] = sign^{-1} w'_b
    A = first.T % P
    M = np.zeros((dimV, dimV), dtype=np.int64)
    s_inv = pow(sign, P - 2, P)
    for b in range(dimV):
        sol = solve_mod(A, (s_inv * last[:, b]) % P, P)
        if sol is None:
            raise ValueError("w is not a twisted superpotential")
        M[:, b] = sol
    if rank_mod(A, P) < dimV:
        raise ValueError("degenerate superpotential")
    return M


def nakayama_fp(fam, point, P):
    """(M, w): the Nakayama automorphism of B (4x4, row convention) computed
    from the twisted superpotential spanning W_4, and w itself."""
    R = relation_matrix_fp(fam, point, P)
    W4 = koszul_space(R, P, 4)
    if W4.shape[0] != 1:
        raise ValueError(f"dim W_4 = {W4.shape[0]}")
    w = W4[0]
    return superpotential_twist(w, 4, P), w


def plane_relation(c12, c11, P):
    """Coefficient vector (in z_s z_t, index 2s+t) of z2 z1 - c12 z1 z2 - c11 z1^2."""
    r = np.zeros(4, dtype=np.int64)
    r[2] = 1
    r[1] = (-c12) % P
    r[0] = (-c11) % P
    return r


def plane_d(A2, c12, c11, P):
    """d(a): scalar of a (x) a on the relation line of a plane."""
    r = plane_relation(c12, c11, P)
    T = r.reshape(2, 2)
    A2 = np.asarray(A2, dtype=np.int64) % P
    T2 = (A2.T @ T % P) @ A2 % P          # (a(x)a) r  in row convention
    v = T2.reshape(-1)
    k = int(np.nonzero(r)[0][0])
    c = int(v[k]) * pow(int(r[k]), P - 2, P) % P
    if np.any((v - c * r) % P):
        raise ValueError("a does not preserve the plane relation")
    return c


def derivation_algebra(R, P):
    """Basis of d = {D in gl(V) : (D (x) 1 + 1 (x) D) R subset R}.
    Each basis element is a 4x4 matrix in row convention (D(v_a) = sum_b D[a,b] v_b)."""
    Q = annihilator(R, P)
    I4 = np.eye(4, dtype=np.int64)
    cols = []
    for a in range(4):
        for b in range(4):
            E = np.zeros((4, 4), dtype=np.int64)
            E[a, b] = 1
            # action on words v_c v_d: (E (x) 1 + 1 (x) E) in row convention
            Op = (np.kron(E, I4) + np.kron(I4, E)) % P      # rows: input word, cols: output word
            img = (R @ Op) % P                                # images of relations (rows)
            cols.append(((Q @ img.T) % P).reshape(-1))
    M = np.column_stack(cols) % P
    basis = nullspace_mod(M, P)
    return [b.reshape(4, 4) for b in basis]


def preserves_relations(G, R, P):
    """Does the linear map G (row convention) preserve span(R)?"""
    Q = annihilator(R, P)
    G = np.asarray(G, dtype=np.int64) % P
    Op = np.kron(G, G) % P
    img = matmul_mod(R, Op, P)
    return not np.any(matmul_mod(Q, img.T, P))
