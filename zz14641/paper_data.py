"""Tables of the paper, transcribed as SymPy data (the check scripts compare
them with independent computations).

Matrix convention (Section 2): u(X) = U X, i.e. u(x_s) = sum_t U[s,t] x_t.
Notation of Table 2:  S = [[0,1],[1,0]],  J = [[0,-1],[1,0]],  E = [[0,0],[1,0]].
"""

import sympy as sp

from .families import f, g, h, p, q

I2 = sp.eye(2)
S = sp.Matrix([[0, 1], [1, 0]])
J = sp.Matrix([[0, -1], [1, 0]])
E = sp.Matrix([[0, 0], [1, 0]])
D = sp.diag


def _m(x):
    """A scalar stands for that multiple of I."""
    return x if isinstance(x, sp.MatrixBase) else sp.sympify(x) * I2


# --------------------------------------------------------------------------
# Table 2 (Theorem 7.3): D = det_r(sigma), H = hdet(sigma), N_x, N_y
# --------------------------------------------------------------------------
NAKAYAMA = {
    "A": (h**2, h**2 * (I2 - 2 * E), h**-2, h**2),
    "B": (h**2 * p * D(1, -1), h**2 * p * D(-1, 1), -h**-2, -h**2),
    "C": (-3 * h**2 * D(p, 1), -3 * h**2 * D(1, p), -p / (3 * h**2), -3 * h**2 * p**2),
    "D": (-h**2 * p**2, h**2 * p * D(p**2, 1), (h * p)**-2, (h * p)**2),
    "E": (-2 * h**2 * p * J, 2 * h**2, p / (2 * h**2) * J, 2 * h**2 * p * D(-1, 1)),
    "F": (-2 * h**2 * p, 2 * h**2 * D(-1, 1), -p / (2 * h**2), 2 * h**2 * p),
    "G": (h**2 * p**2, h**2 * p * D(p**2, 1), (h * p)**-2, (h * p)**2),
    "H": (h**2 * (I2 + 2 * f * E), h**2, h**-2 * (I2 - 2 * (f - 1) * E), -h**2),
    "I": (2 * h**2 * D(1, -1), -2 * h**2 * q, -q / (2 * h**2), 2 * h**2 * q),
    "J": (2 * h**2, 2 * h**2 * q * J, q / (2 * h**2) * D(-1, 1), -2 * h**2 * q * J),
    "K": (h**2 * D(1, f), h**2 * sp.Matrix([[0, 1], [f, 0]]), h**-2 * D(1 / q, q / f),
          -h**2 * sp.Matrix([[0, 1], [f, 0]])),
    "L": (h**2 * D(f**2, 1), f * h**2, h**-2 * D(1 / (f**2 * q), q), -f * h**2),
    "M": (-(f - 1) * h**2, (f - 1) * h**2, 1 / ((f - 1) * h**2), -(f - 1) * h**2),
    "N": (f**2 - g**2, f**2 - g**2, 1 / (g**2 - f**2), g**2 - f**2),
    "O": ((f - 1) * h**2, (f - 1) * h**2, -1 / ((f - 1) * h**2), -(f - 1) * h**2),
    "P": (-(f - 1) * h**2, -(f - 1) * h**2, 1 / ((f - 1) * h**2), (f - 1) * h**2),
    "Q": (h**2 * D(-1, 1), -h**2 * J, h**-2 * D(1, -1), h**2 * J),
    "R": (-h**2 * J, -h**2 * J, -h**-2 * J, h**2 * J),
    "S": (4 * h**2, 4 * h**2, -1 / (4 * h**2), -4 * h**2),
    "T": (4 * h**2 * S, 4 * h**2, -S / (4 * h**2), -4 * h**2),
    "U": (4 * h**2, 4 * h**2 * S, -1 / (4 * h**2), -4 * h**2 * S),
    "V": (h**2 * sp.Matrix([[-1, 1], [0, 1]]), -h**2 * J, h**-2 * sp.Matrix([[-1, 1], [0, 1]]), h**2 * J),
    "W": ((f + 1) * h**2, -(f + 1) * h**2, 1 / ((f + 1) * h**2), (f + 1) * h**2),
    "X": (h**2 * (I2 + 2 * E), h**2, h**-2 * (I2 - 2 * E), -h**2),
    "Y": (h**2, -h**2, h**-2, h**2),
    "Z": (-(f + 1) * h**2, (f + 1) * h**2, 1 / ((f + 1) * h**2), (f + 1) * h**2),
}
NAKAYAMA = {k: tuple(_m(x) for x in v) for k, v in NAKAYAMA.items()}

# --------------------------------------------------------------------------
# Table 3 (Corollary 7.4): Calabi--Yau members.  A list of equations (a
# conjunction), or None for "never".
# --------------------------------------------------------------------------
CALABI_YAU = {
    "A": [h**2 - 1], "Y": [h**2 - 1],
    "B": [h**2 + 1],
    "C": [3 * h**2 + p],
    "D": [(h * p)**2 - 1], "G": [(h * p)**2 - 1],
    "F": [2 * h**2 + p],
    "I": [2 * h**2 + q],
    "L": [h**2 - q, f + 1 / q],
    "N": [g**2 - f**2 - 1],
    "O": [(1 - f) * h**2 - 1],
    "P": [(f - 1) * h**2 - 1],
    "S": [4 * h**2 + 1],
    "W": [(f + 1) * h**2 - 1], "Z": [(f + 1) * h**2 - 1],
}
for _k in "EHJKMQRTUVX":
    CALABI_YAU[_k] = None

# --------------------------------------------------------------------------
# Table 4 (Theorem 8.4): the set Delta where N_x and N_y share an eigenvalue.
# A list of polynomials whose product vanishes exactly on Delta (a union).
# --------------------------------------------------------------------------
DELTA = {
    "A": [h**4 - 1], "B": [h**4 - 1], "Y": [h**4 - 1],
    "C": [9 * h**4 - p**2],
    "D": [(h * p)**4 - 1], "G": [(h * p)**4 - 1],
    "E": [16 * h**8 + 1], "J": [16 * h**8 + 1],
    "F": [4 * h**4 + 1], "I": [4 * h**4 + 1],
    "H": [h**4 + 1], "X": [h**4 + 1],
    "K": [f * h**8 * q**2 - 1, q**2 - f**3 * h**8],
    "L": [q + f * h**4, f**3 * h**4 * q + 1],
    "M": [(f - 1)**2 * h**4 + 1],
    "N": [(g**2 - f**2)**2 - 1],
    "O": [(f - 1)**2 * h**4 - 1], "P": [(f - 1)**2 * h**4 - 1],
    "Q": [h**8 + 1], "V": [h**8 + 1],
    "R": [h**8 - 1],
    "S": [16 * h**4 - 1],
    "T": [256 * h**8 - 1], "U": [256 * h**8 - 1],
    "W": [(f + 1)**2 * h**4 - 1], "Z": [(f + 1)**2 * h**4 - 1],
}

# --------------------------------------------------------------------------
# Proposition 8.3: necessary condition for a plane interchange (N_x ~ N_y).
# A conjunction of equations, or None for "impossible".
# --------------------------------------------------------------------------
SWAP_NECESSARY = {
    "A": [h**4 - 1], "B": [h**4 - 1], "Y": [h**4 - 1],
    "C": [9 * h**4 - p**2],
    "D": [(h * p)**4 - 1], "G": [(h * p)**4 - 1],
    "F": [4 * h**4 + 1], "I": [4 * h**4 + 1],
    "E": [16 * h**8 + 1], "J": [16 * h**8 + 1],
    "H": [f - 1, h**4 + 1],
    "K": [q**2 + f, f**2 * h**8 + 1],
    "L": [q + f * h**4, f**4 * h**8 - 1],
    "M": [(f - 1)**2 * h**4 + 1],
    "N": [(g**2 - f**2)**2 - 1],
    "O": [(f - 1)**2 * h**4 - 1], "P": [(f - 1)**2 * h**4 - 1],
    "Q": [h**8 + 1], "V": [h**8 + 1],
    "R": [h**8 - 1],
    "S": [16 * h**4 - 1],
    "W": [(f + 1)**2 * h**4 - 1], "Z": [(f + 1)**2 * h**4 - 1],
    "T": None, "U": None, "X": None,
}


# --------------------------------------------------------------------------
# Table 5 (Theorem 10.3): matrix generators of Gamma = BD(B)/BD(B)^o, written
# as the images of (x1, x2 | y1, y2).
# --------------------------------------------------------------------------
X1, X2, Y1, Y2 = sp.symbols("X1 X2 Y1 Y2")
GENS = (X1, X2, Y1, Y2)

_inv = (X1, -X2, Y1, -Y2)
_swy = (X1, X2, Y2, Y1)
GROUP_GENERATORS = {
    "A": [], "C": [], "F": [], "I": [],
    "B": [_inv], "D": [_inv],
    "E": [(X2, -X1, Y1, -Y2)],
    "G": [(X1, -2 / (p - 1) * X1 - X2, Y1, -Y2)],
    "H": [_swy], "L": [_swy], "U": [_swy], "X": [_swy],
    "J": [(X1, -X2, Y2, -Y1)], "Q": [(X1, -X2, Y2, -Y1)],
    "K": [(X1, X2, Y2, f * Y1)],
    "R": [(X2, -X1, Y2, -Y1)],
    "T": [(X2, X1, Y1, Y2)],
    "V": [(X1 - X2, -X2, Y2, -Y1)],
    "M": [(X1, -X2, Y2, Y1), (X2, f * X1, Y1, -Y2)],
    "N": [_swy, (X2, -X1, Y1, -Y2)],
    "O": [_inv, (X2, X1 / f, Y2, Y1)],
    "P": [(X1, -X2, Y2, Y1), (X2, X1 / f, Y1, Y2)],
    "S": [(X2, X1, Y1, Y2), _swy],
    "W": [_swy, (X2, X1 / f, Y1, -Y2)],
    "Y": [_swy, (X1, f * X1 - X2, Y1, -Y2)],
    "Z": [_inv, (X2, X1, Y1, Y2)],
}
GAMMA_ORDER = {k: (1 if not v else 2 ** len(v)) for k, v in GROUP_GENERATORS.items()}

# identity components (Theorem 10.3(i)): 'T' the torus, 'TGa' = H, X,
# 'T3' = diag(a1,a2) + bI (K, L), 'T3N' = aI + diag(b1,b2) (N, f=0),
# 'GL' = GL(V_x) x K^* (L, q=f=1)
IDENTITY_COMPONENT = {k: "T" for k in GROUP_GENERATORS}
IDENTITY_COMPONENT.update({"H": "TGa", "X": "TGa", "K": "T3", "L": "T3"})

# specializations stated below Table 5: (family, values, generators, |Gamma|, BD^o)
SPECIAL_GROUPS = [
    ("M", {f: 0}, [(X1, -X2, Y2, Y1)], 2, "T"),
    ("O", {f: 0}, [_inv], 2, "T"),
    ("P", {f: 0}, [(X1, -X2, Y2, Y1)], 2, "T"),
    ("W", {f: 0}, [_swy], 2, "T"),
    ("N", {f: 0}, [_swy, (X2, -X1, Y1, -Y2)], 4, "T3N"),
    ("N", {g: 0}, [_swy, (X2, -X1, Y1, -Y2), _inv], 8, "T"),
    ("L", {f: 1, q: -1}, [_swy, (X2, X1, Y1, Y2)], 4, "T3"),
    ("L", {f: -1, q: 1}, [_swy, (X2, X1, Y1, -Y2)], 4, "T3"),
    ("L", {f: -1, q: -1}, [_swy, (X2, X1, Y1, -Y2)], 4, "T3"),
    ("L", {f: 1, q: 1}, [_swy], 2, "GL"),
]

# --------------------------------------------------------------------------
# Table 6: plane interchanges tau, and Corollary 10.12(v): Autgr(B)/T.
# 'locus' is a description used by the check script to build points.
# --------------------------------------------------------------------------
SWAPS = [
    ("B", "h=1", (Y1, Y2, X1, X2), "C2xC2"),
    ("B", "h=-1", (Y1, Y2, X1, X2), "C2xC2"),
    ("B", "h=i", (Y1, -Y2, X1, X2), "C4"),
    ("B", "h=-i", (Y1, -Y2, X1, X2), "C4"),
    ("M", "f=-1,4h^4=-1", (Y1, -2 * h**2 * Y2, X1, 2 * h**2 * X2), "D8"),
    ("N", "g=0,f=1", (Y1, Y2, X1, f**2 * X2), "C2xD8"),
    ("N", "g=0,f=-1", (Y1, Y2, X1, f**2 * X2), "C2xD8"),
    ("N", "g=0,f=i", (Y1, Y2, X1, f**2 * X2), "(C4xC2):C2"),
    ("O", "(f-1)h^2=-1", (Y1, -Y2 / sp.sqrt(f), X1, sp.sqrt(f) * X2), "C4xC2"),
    ("O", "(f-1)h^2=1", (Y1, -Y2 / sp.sqrt(f), X2, -X1 / sp.sqrt(f)), "C4xC2"),
    ("R", "h=1", (Y1, -Y2, X1, -X2), "C2xC2"),
    ("R", "h=-1", (Y1, -Y2, X1, -X2), "C2xC2"),
    ("S", "h=1/2", (Y1, Y2, X1, X2), "D8"),
    ("S", "h=-1/2", (Y1, Y2, X1, X2), "D8"),
]

GROUP_TYPES = {
    "C2xC2": dict(order=4, involutions=3, centre=4),
    "C4": dict(order=4, involutions=1, centre=4),
    "D8": dict(order=8, involutions=5, centre=2),
    "C4xC2": dict(order=8, involutions=3, centre=8),
    "C2xD8": dict(order=16, involutions=11, centre=4, derived=2),
    "(C4xC2):C2": dict(order=16, involutions=7, centre=4, derived=2, abelianization_exponent=4),
}


def images_to_matrix(imgs, subs=None):
    """4x4 SymPy matrix (row convention) of the tuple of images."""
    subs = subs or {}
    return sp.Matrix([[sp.expand(sp.sympify(u).subs(subs)).coeff(v) for v in GENS] for u in imgs])
