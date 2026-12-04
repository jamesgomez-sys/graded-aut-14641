"""Degree-zero derivations between the two planes (Section 9, Appendix A).

For d_+ the unknowns are D(y_i) = sum_u e_iu x_u (D(V_x) = 0), for d_- they
are D(x_s) = sum_j f_sj y_j (D(V_y) = 0).  [rho : w] is the coefficient of the
PBW word w in D(rho), for rho = r_x, r_y or the mixed relation with leading
word y_i x_s.  Each [rho : w] is a linear form in the four unknowns, ordered
11, 12, 21, 22; we return its coefficient vector.
"""

from __future__ import annotations

import re

import sympy as sp

from .algebra import PBWAlgebra
from .families import f, g, h, p, q

WORDS = {
    "x_1^2": (2, 0, 0, 0), "x_1x_2": (1, 1, 0, 0), "x_2^2": (0, 2, 0, 0),
    "x_1y_1": (1, 0, 1, 0), "x_2y_1": (0, 1, 1, 0), "x_1y_2": (1, 0, 0, 1),
    "x_2y_2": (0, 1, 0, 1), "y_1^2": (0, 0, 2, 0), "y_1y_2": (0, 0, 1, 1),
    "y_2^2": (0, 0, 0, 2),
}
UNKNOWNS = ("11", "12", "21", "22")


def relation_terms(A: PBWAlgebra):
    """{name: [(coeff, (letter, letter))]} with letters 'x1','x2','y1','y2'."""
    C = A.C
    neg = C.neg
    rels = {
        "r_x": [(C.one, ("x2", "x1")), (neg(A.q12), ("x1", "x2")), (neg(A.q11), ("x1", "x1"))],
        "r_y": [(C.one, ("y2", "y1")), (neg(A.p12), ("y1", "y2")), (neg(A.p11), ("y1", "y1"))],
    }
    for i in (1, 2):
        for s in (1, 2):
            terms = [(C.one, (f"y{i}", f"x{s}"))]
            for j in (1, 2):
                for t in (1, 2):
                    terms.append((neg(A.a[i - 1][j - 1][s - 1][t - 1]), (f"x{t}", f"y{j}")))
            rels[f"y_{i}x_{s}"] = terms
    return rels


def basis_derivation(A, side, k):
    """The derivation with a single nonzero coefficient e_k (side '+') or f_k
    (side '-'), k in UNKNOWNS: images of the four generators."""
    a, b = int(k[0]), int(k[1])
    imgs = {l: A.zero() for l in ("x1", "x2", "y1", "y2")}
    if side == "+":
        imgs[f"y{a}"] = A.gen(f"x{b}")          # D(y_a) = x_b
    else:
        imgs[f"x{a}"] = A.gen(f"y{b}")          # D(x_a) = y_b
    return imgs


def apply_derivation(A, imgs, terms):
    out = A.zero()
    for c, (l1, l2) in terms:
        t = A.add(A.mul(imgs[l1], A.gen(l2)), A.mul(A.gen(l1), imgs[l2]))
        out = A.add(out, A.scale(c, t))
    return out


def forms(A, side):
    """{(rho, word): [coefficient of each unknown]} (coefficients in A.C)."""
    rels = relation_terms(A)
    out = {}
    for k_i, k in enumerate(UNKNOWNS):
        imgs = basis_derivation(A, side, k)
        for name, terms in rels.items():
            img = apply_derivation(A, imgs, terms)
            for wname, mono in WORDS.items():
                out.setdefault((name, wname), [A.C.zero] * 4)
                c = img.get(mono)
                if c is not None:
                    out[(name, wname)][k_i] = c
    return out


# ---------------------------------------------------------------- LaTeX parsing

U = {k: sp.Symbol("U" + k) for k in UNKNOWNS}
_LOCALS = {"h": h, "p": p, "q": q, "f": f, "g": g, **{"U" + k: v for k, v in U.items()},
           "s": sp.Symbol("s"), "t": sp.Symbol("t")}


def tex_to_sympy(s: str):
    s = s.replace("\\,", " ").replace("\\cdot", "*")
    s = re.sub(r"\b[ef]_\{(\d)(\d)\}", lambda m: f" U{m.group(1)}{m.group(2)} ", s)
    s = re.sub(r"\^\{([^}]*)\}", r"**(\1)", s)
    s = re.sub(r"\^(\d)", r"**\1", s)
    s = re.sub(r"(?<=[a-z])(?=[a-z])", "*", s)              # fh -> f*h
    s = re.sub(r"(?<=\d)\s*(?=[a-zA-Z(])", "*", s)           # 2h, 2 h, 2(
    s = re.sub(r"(?<=[a-zA-Z0-9)])\s+(?=[a-zA-Z(])", "*", s)  # h p, p (..), ) U
    s = re.sub(r"(?<=[a-z])\(", "*(", s)                      # h(
    s = re.sub(r"\)\s*(?=[a-zA-Z0-9(])", ")*", s)             # )( , )h
    return sp.sympify(s, locals=_LOCALS)


_TOKEN = re.compile(
    r"\$\((?P<pair>[ef]_\{\d\d\},[ef]_\{\d\d\})\)\$:"
    r"|\$(?P<single>[ef]_\{\d\d\})\$:"
    r"|\\mbox\{\$\[(?P<rho>[^:\]]+):(?P<word>[^\]]+)\]=(?P<form>[^$]*)\$\}"
    r"|\$\(\\det=(?P<pdet>[^$]*)\)\$"
    r"|\$\\det=(?P<det>[^$]*)\$"
)


def parse_row(content: str):
    """Tokens of a row of Table A.2: ('label', [unknowns]), ('eq', rho, word,
    form_expr, extra_expr or None), ('det', expr)."""
    toks = []
    for m in _TOKEN.finditer(content):
        if m.group("pair"):
            ks = re.findall(r"_\{(\d\d)\}", m.group("pair"))
            toks.append(("label", ks))
        elif m.group("single"):
            toks.append(("label", re.findall(r"_\{(\d\d)\}", m.group("single"))))
        elif m.group("rho"):
            rho = m.group("rho").strip()
            word = m.group("word").strip()
            parts = m.group("form").split("\\,=")
            form = tex_to_sympy(parts[0])
            extra = tex_to_sympy(parts[1]) if len(parts) > 1 else None
            toks.append(("eq", rho, word, form, extra))
        else:
            d = m.group("pdet") if m.group("pdet") is not None else m.group("det")
            toks.append(("det", tex_to_sympy(d)))
    return toks


def form_vector(expr):
    """Coefficient vector of a linear form in U11, U12, U21, U22."""
    expr = sp.expand(expr)
    return [expr.coeff(U[k]) for k in UNKNOWNS]
