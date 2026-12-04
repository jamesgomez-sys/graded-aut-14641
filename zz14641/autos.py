"""Graded automorphisms over F_P: block-diagonal maps and plane interchanges.

A graded endomorphism is given by a 4x4 matrix G in the row convention of the
paper (g(v_a) = sum_b G[a,b] v_b, basis x1, x2, y1, y2).  Block-diagonal maps
are pairs (alpha, beta) of 2x2 matrices; interchanges are X -> C Y,
Y -> D X.

The enumeration is exhaustive over F_P: one block runs over the (normalized)
graded automorphisms of its plane, the other block is then the solution of a
*linear* system, intersected with the automorphisms of its plane.
"""

from __future__ import annotations

import itertools

import numpy as np

from .families import fp_eval
from .fields import det_mod, nullspace_mod
from .quadratic import relation_matrix_fp


# ------------------------------------------------------------------ planes

def plane_coeffs(fam, point, P, side):
    c12, c11 = fam.Q if side == "x" else fam.P
    return fp_eval(c12, point, P), fp_eval(c11, point, P)


def plane_rel_matrix(c12, c11, P):
    """T[s,t] = coefficient of z_s z_t in z2 z1 - c12 z1 z2 - c11 z1^2."""
    return np.array([[(-c11) % P, (-c12) % P], [1, 0]], dtype=np.int64)


def is_plane_iso(A, T_src, T_tgt, P):
    """Does z -> A z map the relation T_src to a nonzero multiple of T_tgt?"""
    A = np.asarray(A, dtype=np.int64) % P
    if det_mod(A, P) == 0:
        return False
    M = (A.T @ T_src % P) @ A % P
    # M must be c * T_tgt
    k = 2  # entry (1,0) of T_tgt is 1
    c = int(M.reshape(-1)[k])
    return c != 0 and not np.any((M - c * T_tgt) % P)


def plane_kind(c12, c11, P):
    if c11 % P:
        return "jordan"
    if c12 % P == 1:
        return "comm"
    if c12 % P == P - 1:
        return "minus"
    return "quantum"


def normalized_plane_maps(kind_src, c_src, kind_tgt, c_tgt, P):
    """Representatives, modulo scalars, of the graded isomorphisms between two
    planes given by (c12, c11).  Not used for the commutative plane."""
    T1, T2 = plane_rel_matrix(*c_src, P), plane_rel_matrix(*c_tgt, P)
    cands = []
    if kind_src == "jordan" or kind_tgt == "jordan":
        cands = [np.array([[1, 0], [c, 1]], dtype=np.int64) for c in range(P)]
    else:
        cands = [np.array([[1, 0], [0, u]], dtype=np.int64) for u in range(1, P)]
        cands += [np.array([[0, 1], [u, 0]], dtype=np.int64) for u in range(1, P)]
    return [A for A in cands if is_plane_iso(A, T1, T2, P)]


# ------------------------------------------------------------- block equations

def sigma_blocks_fp(fam, point, P):
    Sig = fam.Sigma
    return {(i, j): np.array([[fp_eval(fam.a(i, j, s, t, Sig), point, P) for t in (1, 2)]
                              for s in (1, 2)], dtype=np.int64)
            for i in (1, 2) for j in (1, 2)}


def block_system_in_alpha(beta, Ssrc, Stgt, P):
    """Linear equations (16 x 4) in alpha for
       sum_k beta_ik alpha Stgt_kj = sum_l Ssrc_il alpha beta_lj ."""
    cols = []
    for e in range(4):
        al = np.zeros((2, 2), dtype=np.int64)
        al[e // 2, e % 2] = 1
        eqs = []
        for i in (1, 2):
            for j in (1, 2):
                lhs = sum(int(beta[i - 1, k - 1]) * (al @ Stgt[(k, j)]) for k in (1, 2))
                rhs = sum(Ssrc[(i, l)] @ al * int(beta[l - 1, j - 1]) for l in (1, 2))
                eqs.append(((lhs - rhs) % P).reshape(-1))
        cols.append(np.concatenate(eqs))
    return np.column_stack(cols) % P


def block_system_in_beta(alpha, Ssrc, Stgt, P):
    cols = []
    for e in range(4):
        be = np.zeros((2, 2), dtype=np.int64)
        be[e // 2, e % 2] = 1
        eqs = []
        for i in (1, 2):
            for j in (1, 2):
                lhs = sum(int(be[i - 1, k - 1]) * (alpha @ Stgt[(k, j)]) for k in (1, 2))
                rhs = sum(Ssrc[(i, l)] @ alpha * int(be[l - 1, j - 1]) for l in (1, 2))
                eqs.append(((lhs - rhs) % P).reshape(-1))
        cols.append(np.concatenate(eqs))
    return np.column_stack(cols) % P


def _vectors_of_span(basis, P, limit=2_000_000):
    """All vectors of the F_P-span of the rows of basis (small dimension)."""
    k = basis.shape[0]
    if P ** k > limit:
        raise ValueError(f"span of dimension {k} too large to enumerate")
    for coeffs in itertools.product(range(P), repeat=k):
        if any(coeffs):
            yield (np.array(coeffs, dtype=np.int64) @ basis) % P


def enumerate_bd(fam_src, pt_src, P, fam_tgt=None, pt_tgt=None, collect=False):
    """All block-diagonal graded isomorphisms B(src) -> B(tgt) over F_P.

    Returns (count, list of (alpha, beta) if collect)."""
    fam_tgt = fam_tgt or fam_src
    pt_tgt = pt_tgt if pt_tgt is not None else pt_src
    cx_s, cy_s = plane_coeffs(fam_src, pt_src, P, "x"), plane_coeffs(fam_src, pt_src, P, "y")
    cx_t, cy_t = plane_coeffs(fam_tgt, pt_tgt, P, "x"), plane_coeffs(fam_tgt, pt_tgt, P, "y")
    kx, ky = plane_kind(*cx_s, P), plane_kind(*cy_s, P)
    Tx_s, Tx_t = plane_rel_matrix(*cx_s, P), plane_rel_matrix(*cx_t, P)
    Ty_s, Ty_t = plane_rel_matrix(*cy_s, P), plane_rel_matrix(*cy_t, P)
    Ss, St = sigma_blocks_fp(fam_src, pt_src, P), sigma_blocks_fp(fam_tgt, pt_tgt, P)
    count, found = 0, []
    if ky != "comm":
        # beta runs over normalized automorphisms of A_y, alpha is solved for
        for beta in normalized_plane_maps(ky, cy_s, plane_kind(*cy_t, P), cy_t, P):
            W = nullspace_mod(block_system_in_alpha(beta, Ss, St, P), P)
            c, f_ = _count_in_span(W, Tx_s, Tx_t, P, collect, lambda al: (al, beta))
            count += c
            found += f_
    else:
        # A_y commutative: alpha runs over A_x, beta is solved for
        for al in normalized_plane_maps(kx, cx_s, plane_kind(*cx_t, P), cx_t, P):
            W = nullspace_mod(block_system_in_beta(al, Ss, St, P), P)
            c, f_ = _count_in_span(W, Ty_s, Ty_t, P, collect, lambda be: (al, be))
            count += c
            found += f_
    # every normalized block stands for its P-1 scalar multiples
    return count * (P - 1), found


def _count_all_plane_maps(T_src, T_tgt, P):
    """Number of graded isomorphisms between two planes (with relation
    matrices T_src, T_tgt) over F_P."""
    c12s, c11s = (-int(T_src[0, 1])) % P, (-int(T_src[0, 0])) % P
    kind = plane_kind(c12s, c11s, P)
    if kind == "comm":
        if not np.array_equal(T_src % P, T_tgt % P):
            return 0
        return (P * P - 1) * (P * P - P)
    c12t, c11t = (-int(T_tgt[0, 1])) % P, (-int(T_tgt[0, 0])) % P
    cands = normalized_plane_maps(kind, (c12s, c11s), plane_kind(c12t, c11t, P), (c12t, c11t), P)
    return len(cands) * (P - 1)


def _count_in_span(W, T_src, T_tgt, P, collect, pack):
    """Number of plane isomorphisms in the span of the rows of W (all scalar
    multiples counted)."""
    if W.shape[0] == 0:
        return 0, []
    found = []
    if W.shape[0] == 4:
        # every 2x2 matrix solves the linear system: count the plane maps directly
        return _count_all_plane_maps(T_src, T_tgt, P), []
    if W.shape[0] == 1:
        M = W[0].reshape(2, 2)
        if is_plane_iso(M, T_src, T_tgt, P):
            return P - 1, ([pack(M)] if collect else [])
        return 0, []
    count = 0
    for v in _vectors_of_span(W, P):
        M = v.reshape(2, 2)
        if is_plane_iso(M, T_src, T_tgt, P):
            count += 1
            if collect:
                found.append(pack(M))
    return count, found


def swap_count(fam, pt, P, collect=False):
    """Number of graded automorphisms of B over F_P exchanging V_x and V_y:
    X -> C Y, Y -> D X (C, D 2x2)."""
    cx, cy = plane_coeffs(fam, pt, P, "x"), plane_coeffs(fam, pt, P, "y")
    kx, ky = plane_kind(*cx, P), plane_kind(*cy, P)
    Tx, Ty = plane_rel_matrix(*cx, P), plane_rel_matrix(*cy, P)
    R = relation_matrix_fp(fam, pt, P)
    from .quadratic import annihilator
    Q = annihilator(R, P)
    mixed = R[2:]
    if {kx, ky} & {"comm"}:
        if kx != ky:
            return 0, []
        raise NotImplementedError("both planes commutative")
    Cs = normalized_plane_maps(kx, cx, ky, cy, P)        # C : A_x -> A_y
    count, found = 0, []
    for C in Cs:
        cols = []
        for e in range(4):
            Dm = np.zeros((2, 2), dtype=np.int64)
            Dm[e // 2, e % 2] = 1
            G = np.zeros((4, 4), dtype=np.int64)
            G[0:2, 2:4] = C
            G[2:4, 0:2] = Dm
            img = (mixed @ (np.kron(G, G) % P)) % P
            cols.append(((Q @ img.T) % P).reshape(-1))
        W = nullspace_mod(np.column_stack(cols) % P, P)
        if W.shape[0] == 0:
            continue
        vecs = [W[0]] if W.shape[0] == 1 else list(_vectors_of_span(W, P))
        for v in vecs:
            Dm = v.reshape(2, 2)
            if is_plane_iso(Dm, Ty, Tx, P):
                count += (P - 1) if W.shape[0] == 1 else 1
                if collect:
                    found.append((C, Dm))
    return count * (P - 1), found


def full_matrix(alpha=None, beta=None, C=None, D=None):
    G = np.zeros((4, 4), dtype=np.int64)
    if alpha is not None:
        G[0:2, 0:2] = alpha
        G[2:4, 2:4] = beta
    else:
        G[0:2, 2:4] = C
        G[2:4, 0:2] = D
    return G


def normalize_mod_T(G, P):
    """Canonical representative of the coset G*T (T scales the x-columns and
    the y-columns of G independently)."""
    G = np.asarray(G, dtype=np.int64) % P
    out = G.copy()
    for cols in ((0, 1), (2, 3)):
        sub = G[:, cols]
        nz = np.nonzero(sub.reshape(-1))[0]
        c = pow(int(sub.reshape(-1)[nz[0]]), P - 2, P)
        out[:, cols] = sub * c % P
    return out


def compose(G1, G2, P):
    """Matrix of g1 o g2 (apply g2 first) in the row convention: G2 G1."""
    return (np.asarray(G2) @ np.asarray(G1)) % P


def quotient_group(mats, P):
    """Close a set of 4x4 matrices under composition modulo T; return the list
    of canonical representatives."""
    key = lambda M: tuple(normalize_mod_T(M, P).reshape(-1))
    elems = {key(np.eye(4, dtype=np.int64)): normalize_mod_T(np.eye(4, dtype=np.int64), P)}
    frontier = list(elems.values())
    gens = [normalize_mod_T(M, P) for M in mats]
    while frontier:
        new = []
        for A in frontier:
            for Gm in gens:
                Bm = normalize_mod_T(compose(A, Gm, P), P)
                k = key(Bm)
                if k not in elems:
                    elems[k] = Bm
                    new.append(Bm)
        frontier = new
    return list(elems.values())


def group_invariants(elems, P):
    """Order, element-order statistics, centre size, derived subgroup size of a
    finite group of canonical representatives modulo T."""
    key = lambda M: tuple(normalize_mod_T(M, P).reshape(-1))
    idx = {key(M): i for i, M in enumerate(elems)}
    n = len(elems)
    mult = [[idx[key(compose(elems[i], elems[j], P))] for j in range(n)] for i in range(n)]
    e = idx[key(np.eye(4, dtype=np.int64))]
    inv = [next(j for j in range(n) if mult[i][j] == e) for i in range(n)]
    orders = []
    for i in range(n):
        k, x = 1, i
        while x != e:
            x = mult[x][i]
            k += 1
        orders.append(k)
    centre = [i for i in range(n) if all(mult[i][j] == mult[j][i] for j in range(n))]
    comms = {mult[mult[i][j]][mult[inv[i]][inv[j]]] for i in range(n) for j in range(n)}
    derived = set(comms) | {e}
    changed = True
    while changed:
        changed = False
        for a in list(derived):
            for b in list(derived):
                c = mult[a][b]
                if c not in derived:
                    derived.add(c)
                    changed = True
    # exponent of the abelianization: smallest k with g^k in derived for all g
    def ab_order(i):
        k, x = 1, i
        while x not in derived:
            x = mult[x][i]
            k += 1
        return k
    ab_exp = max(ab_order(i) for i in range(n))
    from collections import Counter
    return {"order": n, "orders": dict(Counter(orders)), "centre": len(centre),
            "derived": len(derived), "abelianization_exponent": ab_exp,
            "involutions": sum(1 for o in orders if o == 2)}
