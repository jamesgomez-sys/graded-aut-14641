"""Exact PBW normal forms for the double extensions of type (14641).

Elements are dictionaries {(a1, a2, b1, b2): c} representing
sum c * x1^a1 x2^a2 y1^b1 y2^b2 (the PBW basis), with coefficients in a
field given by a coefficient object (``FpCoeffs`` or ``ExactCoeffs``).

Rewriting rules (deg-lex order with x1 < x2 < y1 < y2):

    x2 x1 -> q12 x1 x2 + q11 x1^2
    y2 y1 -> p12 y1 y2 + p11 y1^2
    y_i x_s -> sum_{j,t} a_{ijst} x_t y_j

The engine multiplies normal words by moving y-letters across x-letters with
memoised tables.  Its correctness (associativity, i.e. confluence) is not
assumed: ``checks/check_01_presentation.py`` verifies the diamond-lemma
overlaps directly with ``reduce_word``.
"""

from __future__ import annotations

from .coeffs import FpCoeffs

X1, X2, Y1, Y2 = "x1", "x2", "y1", "y2"
LETTERS = (X1, X2, Y1, Y2)


class Plane:
    """The plane z2 z1 = c12 z1 z2 + c11 z1^2; monomials (i, j) = z1^i z2^j."""

    def __init__(self, C, c12, c11):
        self.C = C
        self.c12 = c12
        self.c11 = c11
        self._T = {}       # j -> z2^j z1
        self._W = {}       # (j, k) -> z2^j z1^k

    def _addto(self, out, key, c):
        C = self.C
        v = out.get(key)
        v = c if v is None else C.add(v, c)
        if C.is_zero(v):
            out.pop(key, None)
        else:
            out[key] = v

    def T(self, j):
        """Normal form of z2^j z1."""
        if j in self._T:
            return self._T[j]
        C = self.C
        if j == 0:
            res = {(1, 0): C.one}
        else:
            prev = self.T(j - 1)
            res = {}
            # q12 * prev * z2
            if not C.is_zero(self.c12):
                for (i2, j2), c in prev.items():
                    self._addto(res, (i2, j2 + 1), C.mul(self.c12, c))
            # q11 * prev * z1
            if not C.is_zero(self.c11):
                for (i2, j2), c in prev.items():
                    for (i3, j3), c3 in self.T(j2).items():
                        self._addto(res, (i2 + i3, j3), C.mul(self.c11, C.mul(c, c3)))
        self._T[j] = res
        return res

    def right_z1(self, elem):
        C = self.C
        out = {}
        for (i, j), c in elem.items():
            for (i3, j3), c3 in self.T(j).items():
                self._addto(out, (i + i3, j3), C.mul(c, c3))
        return out

    def W(self, j, k):
        """Normal form of z2^j z1^k."""
        key = (j, k)
        if key in self._W:
            return self._W[key]
        if k == 0:
            res = {(0, j): self.C.one}
        else:
            res = self.right_z1(self.W(j, k - 1))
        self._W[key] = res
        return res

    def mono_mul(self, m1, m2):
        """(i,j) * (k,l) = z1^i (z2^j z1^k) z2^l."""
        (i, j), (k, l) = m1, m2
        if j == 0 or k == 0:
            return {(i + k, j + l): self.C.one}
        return {(i + a, b + l): c for (a, b), c in self.W(j, k).items()}

    def right_letter(self, elem, s):
        """elem * z_s, s in {1, 2}."""
        if s == 2:
            return {(i, j + 1): c for (i, j), c in elem.items()}
        return self.right_z1(elem)

    def left_letter(self, elem, s):
        """z_s * elem."""
        C = self.C
        if s == 1:
            return {(i + 1, j): c for (i, j), c in elem.items()}
        out = {}
        for (i, j), c in elem.items():
            for (a, b), c2 in self.W(1, i).items():
                self._addto(out, (a, b + j), C.mul(c, c2))
        return out


class PBWAlgebra:
    """One member of a family, over the coefficient field ``C``."""

    def __init__(self, fam, C):
        self.fam = fam
        self.C = C
        fe = C.from_expr
        self.q12, self.q11 = fe(fam.Q[0]), fe(fam.Q[1])
        self.p12, self.p11 = fe(fam.P[0]), fe(fam.P[1])
        Sig = fam.Sigma
        # a[i][j][s][t], 0-based
        self.a = [[[[fe(fam.a(i + 1, j + 1, s + 1, t + 1, Sig)) for t in range(2)]
                    for s in range(2)] for j in range(2)] for i in range(2)]
        self.Ax = Plane(C, self.q12, self.q11)
        self.Ay = Plane(C, self.p12, self.p11)
        self._yx = {}       # (c, d, s) -> {(t, (c', d')): coeff}  (y-mono * x_s)
        self._yxm = {}      # (c, d, i, j) -> {((i',j'),(c',d')): coeff}

    # ---- elements -----------------------------------------------------------
    def zero(self):
        return {}

    def one(self):
        return {(0, 0, 0, 0): self.C.one}

    def gen(self, name):
        idx = {X1: (1, 0, 0, 0), X2: (0, 1, 0, 0), Y1: (0, 0, 1, 0), Y2: (0, 0, 0, 1)}[name]
        return {idx: self.C.one}

    def const(self, c):
        return {} if self.C.is_zero(c) else {(0, 0, 0, 0): c}

    def _addto(self, out, key, c):
        C = self.C
        v = out.get(key)
        v = c if v is None else C.add(v, c)
        if C.is_zero(v):
            out.pop(key, None)
        else:
            out[key] = v

    def add(self, *elems):
        out = {}
        for e in elems:
            for k, c in e.items():
                self._addto(out, k, c)
        return out

    def scale(self, c, e):
        C = self.C
        if C.is_zero(c):
            return {}
        return {k: C.mul(c, v) for k, v in e.items() if not C.is_zero(C.mul(c, v))}

    def sub(self, u, v):
        return self.add(u, self.scale(self.C.neg(self.C.one), v))

    def lin(self, *pairs):
        """sum c_k * e_k for pairs (c_k, e_k); c_k may be a SymPy expression."""
        out = {}
        for c, e in pairs:
            if not isinstance(c, tuple) and not isinstance(c, int):
                c = self.C.from_expr(c)
            elif isinstance(c, int):
                c = self.C.from_int(c)
            for k, v in e.items():
                self._addto(out, k, self.C.mul(c, v))
        return out

    def is_zero(self, e):
        return all(self.C.is_zero(c) for c in e.values())

    def equal(self, u, v):
        return self.is_zero(self.sub(u, v))

    # ---- mixed tables -----------------------------------------------------------
    def yx_letter(self, c, d, s):
        """y1^c y2^d * x_s  ->  {(t, (c',d')): coeff}   (t, s in {1,2})."""
        key = (c, d, s)
        if key in self._yx:
            return self._yx[key]
        C = self.C
        res = {}
        if c == 0 and d == 0:
            res = {(s, (0, 0)): C.one}
        else:
            if d > 0:
                i, rest = 1, (c, d - 1)          # last letter y2
            else:
                i, rest = 0, (c - 1, 0)          # last letter y1
            for j in range(2):
                for t in range(2):
                    a = self.a[i][j][s - 1][t]
                    if C.is_zero(a):
                        continue
                    # (rest * x_{t+1}) * y_{j+1}
                    for (u, ymon), cu in self.yx_letter(rest[0], rest[1], t + 1).items():
                        prod = self.Ay.right_letter({ymon: C.one}, j + 1)
                        for ym2, c2 in prod.items():
                            key2 = (u, ym2)
                            v = C.mul(a, C.mul(cu, c2))
                            old = res.get(key2)
                            v = v if old is None else C.add(old, v)
                            if C.is_zero(v):
                                res.pop(key2, None)
                            else:
                                res[key2] = v
        self._yx[key] = res
        return res

    def yx_mono(self, c, d, i, j):
        """y1^c y2^d * x1^i x2^j -> {((i',j'),(c',d')): coeff}."""
        key = (c, d, i, j)
        if key in self._yxm:
            return self._yxm[key]
        C = self.C
        if i == 0 and j == 0:
            res = {((0, 0), (c, d)): C.one}
        else:
            if j > 0:
                prev, s = self.yx_mono(c, d, i, j - 1), 2
            else:
                prev, s = self.yx_mono(c, d, i - 1, 0), 1
            res = {}
            for (xm, ym), cc in prev.items():
                for (t, ym2), c2 in self.yx_letter(ym[0], ym[1], s).items():
                    for xm2, c3 in self.Ax.right_letter({xm: C.one}, t).items():
                        k2 = (xm2, ym2)
                        v = C.mul(cc, C.mul(c2, c3))
                        old = res.get(k2)
                        v = v if old is None else C.add(old, v)
                        if C.is_zero(v):
                            res.pop(k2, None)
                        else:
                            res[k2] = v
        self._yxm[key] = res
        return res

    # ---- products -----------------------------------------------------------------
    def mono_mul(self, m1, m2):
        C = self.C
        a1, a2, b1, b2 = m1
        c1, c2, d1, d2 = m2
        out = {}
        for (xm, ym), cc in self.yx_mono(b1, b2, c1, c2).items():
            xs = self.Ax.mono_mul((a1, a2), xm)
            ys = self.Ay.mono_mul(ym, (d1, d2))
            for (i, j), cx in xs.items():
                cxc = C.mul(cc, cx)
                for (k, l), cy in ys.items():
                    self._addto(out, (i, j, k, l), C.mul(cxc, cy))
        return out

    def mul(self, u, v):
        C = self.C
        out = {}
        for m1, c1 in u.items():
            for m2, c2 in v.items():
                c12 = C.mul(c1, c2)
                for k, c in self.mono_mul(m1, m2).items():
                    self._addto(out, k, C.mul(c12, c))
        return out

    def prod(self, *elems):
        out = self.one()
        for e in elems:
            out = self.mul(out, e)
        return out

    def pow(self, u, n):
        out = self.one()
        base = u
        while n:
            if n & 1:
                out = self.mul(out, base)
            n >>= 1
            if n:
                base = self.mul(base, base)
        return out

    def word(self, *letters):
        return self.prod(*[self.gen(l) for l in letters])

    def comm(self, u, v):
        return self.sub(self.mul(u, v), self.mul(v, u))

    # ---- linear maps on B_1 ----------------------------------------------------------
    def image_of_generators(self, G):
        """G: 4x4 matrix (rows = images of x1,x2,y1,y2 in the basis x1,x2,y1,y2),
        entries in C.  Returns the list of images as elements."""
        gens = [self.gen(l) for l in LETTERS]
        return [self.add(*[self.scale(G[r][c], gens[c]) for c in range(4)]) for r in range(4)]

    def apply_linear(self, G, u):
        """Extend the linear map G on B_1 multiplicatively to the element u
        (meaningful when G is an automorphism)."""
        imgs = self.image_of_generators(G)
        out = {}
        cache = {}
        for (a1, a2, b1, b2), c in u.items():
            key = (a1, a2, b1, b2)
            if key not in cache:
                cache[key] = self.prod(*([imgs[0]] * a1 + [imgs[1]] * a2
                                         + [imgs[2]] * b1 + [imgs[3]] * b2))
            for k, v in cache[key].items():
                self._addto(out, k, self.C.mul(c, v))
        return out

    # ---- printing -----------------------------------------------------------------------
    def to_str(self, e):
        if not e:
            return "0"
        terms = []
        for (a1, a2, b1, b2), c in sorted(e.items()):
            mon = "".join(f"{v}^{k}" if k > 1 else v
                          for v, k in zip(LETTERS, (a1, a2, b1, b2)) if k)
            terms.append(f"({c})*{mon or '1'}")
        return " + ".join(terms)


# ------------------------------------------------------------------------------------
# raw rewriting of words, for the diamond lemma
# ------------------------------------------------------------------------------------

def rewrite_rules(alg: PBWAlgebra):
    """The rules as {(l1, l2): [(coeff, (m1, m2)), ...]} on letters 0..3."""
    C = alg.C
    rules = {}
    # x2 x1 -> q12 x1 x2 + q11 x1 x1
    rules[(1, 0)] = [(alg.q12, (0, 1)), (alg.q11, (0, 0))]
    rules[(3, 2)] = [(alg.p12, (2, 3)), (alg.p11, (2, 2))]
    for i in range(2):
        for s in range(2):
            rhs = []
            for j in range(2):
                for t in range(2):
                    rhs.append((alg.a[i][j][s][t], (t, 2 + j)))
            rules[(2 + i, s)] = rhs
    # drop zero coefficients
    return {k: [(c, w) for c, w in v if not C.is_zero(c)] for k, v in rules.items()}


def reduce_word(alg: PBWAlgebra, word, strategy="leftmost", first=None):
    """Normal form of a word (tuple of letters 0..3) by repeated rewriting.

    ``strategy`` chooses which reducible position is rewritten: 'leftmost' or
    'rightmost'.  ``first`` forces the position of the very first rewrite.
    Returns an element {exponent tuple: coeff}."""
    C = alg.C
    rules = rewrite_rules(alg)
    todo = {tuple(word): C.one}
    out = {}
    forced = first
    while todo:
        w, c = todo.popitem()
        if C.is_zero(c):
            continue
        positions = [k for k in range(len(w) - 1) if (w[k], w[k + 1]) in rules]
        if not positions:
            exps = (w.count(0), w.count(1), w.count(2), w.count(3))
            alg._addto(out, exps, c)
            continue
        if forced is not None:
            pos = forced
            forced = None
            if pos not in positions:
                raise ValueError("forced position is not reducible")
        else:
            pos = positions[0] if strategy == "leftmost" else positions[-1]
        for c2, (m1, m2) in rules[(w[pos], w[pos + 1])]:
            w2 = w[:pos] + (m1, m2) + w[pos + 2:]
            v = C.mul(c, c2)
            old = todo.get(w2)
            todo[w2] = v if old is None else C.add(old, v)
    return out


def fp_algebra(fam, F, point):
    return PBWAlgebra(fam, FpCoeffs(F.P, point))


class El:
    """Light wrapper with arithmetic operators, for writing elements of an
    algebra over F_P readably:  w = x1**2 + x2**2,  n = x1*w - 3*x2*y1, ..."""

    __slots__ = ("A", "d")

    def __init__(self, A, d):
        self.A, self.d = A, d

    def _coerce(self, other):
        if isinstance(other, El):
            return other
        return El(self.A, self.A.const(other % self.A.C.P if not self.A.C.exact
                                       else self.A.C.from_expr(other)))

    def __add__(self, o):
        return El(self.A, self.A.add(self.d, self._coerce(o).d))

    __radd__ = __add__

    def __sub__(self, o):
        return El(self.A, self.A.sub(self.d, self._coerce(o).d))

    def __rsub__(self, o):
        return El(self.A, self.A.sub(self._coerce(o).d, self.d))

    def __neg__(self):
        return El(self.A, self.A.scale(self.A.C.neg(self.A.C.one), self.d))

    def __mul__(self, o):
        if isinstance(o, El):
            return El(self.A, self.A.mul(self.d, o.d))
        c = o % self.A.C.P if not self.A.C.exact else self.A.C.from_expr(o)
        return El(self.A, self.A.scale(c, self.d))

    def __rmul__(self, o):
        c = o % self.A.C.P if not self.A.C.exact else self.A.C.from_expr(o)
        return El(self.A, self.A.scale(c, self.d))

    def __pow__(self, n):
        return El(self.A, self.A.pow(self.d, n))

    def __eq__(self, o):
        return self.A.equal(self.d, self._coerce(o).d)

    def __hash__(self):
        return id(self)

    def is_zero(self):
        return self.A.is_zero(self.d)


def gens_el(A):
    return tuple(El(A, A.gen(l)) for l in LETTERS)
