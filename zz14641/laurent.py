"""Exact calculus of Laurent monomials for families with monomial relations.

When both planes are quantum planes (q11 = p11 = 0) and every mixed relation
is a single term, y_i x_s = c x_t y_j, the nonzero monomials
c x1^a1 x2^a2 y1^b1 y2^b2 (a_i, b_j in Z) form a group N inside Q(B)^x.
Every element of N has a unique normal form c x1^a1 x2^a2 y1^b1 y2^b2:
multiplying on the left by x1^k x2^k and on the right by y1^k y2^k turns
distinct normal forms into distinct PBW monomials.  So identities between
Laurent monomials (with the inverses used in Section 11 of the paper, such
as theta = x1^-1 x2) are decided exactly by comparing normal forms.

The swap rules for moving y_i^e past x_s^f (e, f = +-1) are derived from the
relations:
    y_i x_s       = c  x_t y_j                    (a relation)
    y_i x_s^-1    = c' x_t^-1 y_j   iff  y_j x_s = c'^-1 x_t y_i
    y_i^-1 x_s    = c' x_t y_j^-1   iff  y_i x_t = c'^-1 x_s y_j
    y_i^-1 x_s^-1 = c' x_t^-1 y_j^-1 iff y_j x_t = c' x_s y_i
"""

from __future__ import annotations

from .families import fp_eval


class Mono:
    """c * x1^a1 x2^a2 y1^b1 y2^b2 over F_P."""

    __slots__ = ("alg", "c", "e")

    def __init__(self, alg, c, e):
        self.alg, self.c, self.e = alg, c % alg.P, tuple(e)

    def __mul__(self, other):
        if isinstance(other, int):
            return Mono(self.alg, self.c * other, self.e)
        return self.alg.mul(self, other)

    __rmul__ = lambda self, k: Mono(self.alg, self.c * k, self.e)

    def __neg__(self):
        return Mono(self.alg, -self.c, self.e)

    def __pow__(self, n):
        if n < 0:
            return self.alg.inv(self) ** (-n)
        out = self.alg.one()
        for _ in range(n):
            out = out * self
        return out

    def inv(self):
        return self.alg.inv(self)

    def __eq__(self, other):
        return self.e == other.e and self.c == other.c

    def ratio(self, other):
        """The scalar r with self = r * other, or None if the monomials differ."""
        if self.e != other.e:
            return None
        return self.c * pow(other.c, self.alg.P - 2, self.alg.P) % self.alg.P

    def __repr__(self):
        return f"{self.c}*x^{self.e[:2]}y^{self.e[2:]}"


class MonomialAlgebra:
    def __init__(self, fam, point, P):
        self.P = P
        if fp_eval(fam.Q[1], point, P) or fp_eval(fam.P[1], point, P):
            raise ValueError("planes are not quantum planes")
        self.qx = fp_eval(fam.Q[0], point, P)        # x2 x1 = qx x1 x2
        self.qy = fp_eval(fam.P[0], point, P)        # y2 y1 = qy y1 y2
        Sig = fam.Sigma
        self.rel = {}
        for i in (1, 2):
            for s in (1, 2):
                r = 2 * (i - 1) + (s - 1)
                terms = [(col, fp_eval(Sig[r, col], point, P)) for col in range(4)]
                terms = [(col, c) for col, c in terms if c]
                if len(terms) != 1:
                    raise ValueError(f"relation y{i}x{s} is not monomial")
                col, c = terms[0]
                j, t = divmod(col, 2)
                self.rel[(i, s)] = (c, t + 1, j + 1)
        self._swap = {}
        for i in (1, 2):
            for s in (1, 2):
                c, t, j = self.rel[(i, s)]
                self._swap[(i, 1, s, 1)] = (c, t, j)
        for i in (1, 2):
            for s in (1, 2):
                # y_i x_s^-1: find j with rel[(j, s)] = (c0, t, i)
                cand = [(jj, self.rel[(jj, s)]) for jj in (1, 2) if self.rel[(jj, s)][2] == i]
                if len(cand) != 1:
                    raise ValueError("degenerate relations")
                jj, (c0, t, _) = cand[0]
                self._swap[(i, 1, s, -1)] = (pow(c0, P - 2, P), t, jj)
                # y_i^-1 x_s: find t with rel[(i, t)] = (c0, s, j)
                cand = [(tt, self.rel[(i, tt)]) for tt in (1, 2) if self.rel[(i, tt)][1] == s]
                if len(cand) != 1:
                    raise ValueError("degenerate relations")
                tt, (c0, _, j) = cand[0]
                self._swap[(i, -1, s, 1)] = (pow(c0, P - 2, P), tt, j)
                # y_i^-1 x_s^-1: find (j, t) with rel[(j, t)] = (c0, s, i)
                cand = [((jj, tt), self.rel[(jj, tt)]) for jj in (1, 2) for tt in (1, 2)
                        if self.rel[(jj, tt)][1:] == (s, i)]
                if len(cand) != 1:
                    raise ValueError("degenerate relations")
                (jj, tt), (c0, _, _) = cand[0]
                self._swap[(i, -1, s, -1)] = (c0, tt, jj)

    # ---- constructors ----------------------------------------------------------------
    def one(self):
        return Mono(self, 1, (0, 0, 0, 0))

    def gens(self):
        return tuple(Mono(self, 1, e) for e in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))

    def scalar(self, c):
        return Mono(self, c, (0, 0, 0, 0))

    # ---- normal ordering -------------------------------------------------------------
    @staticmethod
    def _letters(kind, e1, e2):
        out = []
        for idx, ex in ((1, e1), (2, e2)):
            sgn = 1 if ex > 0 else -1
            out += [(idx, sgn)] * abs(ex)
        return out

    def _plane_normal(self, letters, qpar):
        """Normal form c * l1^a l2^b of a word in a quantum plane l2 l1 = q l1 l2."""
        P = self.P
        c = 1
        word = list(letters)
        # bubble the letters with index 1 to the left
        changed = True
        while changed:
            changed = False
            for k in range(len(word) - 1):
                (i1, e1), (i2, e2) = word[k], word[k + 1]
                if i1 == 2 and i2 == 1:
                    # l2^e1 l1^e2 = q^(e1 e2) l1^e2 l2^e1
                    c = c * pow(qpar, (e1 * e2) % (P - 1), P) % P
                    word[k], word[k + 1] = word[k + 1], word[k]
                    changed = True
        a = sum(e for i, e in word if i == 1)
        b = sum(e for i, e in word if i == 2)
        return c, a, b

    def mul(self, m1, m2):
        P = self.P
        a1, a2, b1, b2 = m1.e
        c1, d1, e1, e2 = m2.e
        ys = self._letters("y", b1, b2)
        xs = self._letters("x", c1, d1)
        c = m1.c * m2.c % P
        out_y = []
        # move the y letters, last one first, to the right of the x word
        for (i, e) in reversed(ys):
            cur_i = i
            new_xs = []
            for (s, fexp) in xs:
                cc, t, j = self._swap[(cur_i, e, s, fexp)]
                c = c * cc % P
                new_xs.append((t, fexp))
                cur_i = j
            xs = new_xs
            out_y.insert(0, (cur_i, e))
        cx, xa, xb = self._plane_normal(self._letters("x", a1, a2) + xs, self.qx)
        cy, ya, yb = self._plane_normal(out_y + self._letters("y", e1, e2), self.qy)
        return Mono(self, c * cx * cy, (xa, xb, ya, yb))

    def inv(self, m):
        P = self.P
        a1, a2, b1, b2 = m.e
        out = self.scalar(pow(m.c, P - 2, P))
        for e in ((0, 0, 0, -b2), (0, 0, -b1, 0), (0, -a2, 0, 0), (-a1, 0, 0, 0)):
            out = out * Mono(self, 1, e)
        return out

    def conj(self, w, v):
        """w v w^-1."""
        return w * v * self.inv(w)

    def comm_scalar(self, u, v):
        """The scalar k with u v = k v u (u, v monomials)."""
        return (u * v).ratio(v * u)
