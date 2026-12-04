"""Prime fields F_P and exact linear algebra modulo P (NumPy, int64).

All matrices are ``numpy.int64`` arrays with entries in [0, P).  Products of
two entries stay below 2**63 because the primes used here are < 2**31; matrix
products are reduced after every block of at most ``_CHUNK`` terms, so they
are exact as well.
"""

from __future__ import annotations

import random
from math import gcd

import numpy as np

# --------------------------------------------------------------------------
# primes and roots of unity
# --------------------------------------------------------------------------

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime(n: int) -> bool:
    """Deterministic Miller--Rabin for n < 3.3e24."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def factorize(n: int) -> dict:
    """Trial-division factorization (enough for P - 1 with P < 2**31)."""
    out = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            out[d] = out.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def primes_1_mod(modulus: int, start: int, count: int = 1) -> list:
    """The first ``count`` primes P > start with P = 1 (mod modulus)."""
    out = []
    k = start // modulus + 1
    while len(out) < count:
        P = k * modulus + 1
        if is_prime(P):
            out.append(P)
        k += 1
    return out


# Default large primes: P = 1 mod 2^6*3^2*5*7 = 20160, about 1.1e7, so every
# root of unity of order dividing 20160 exists in F_P and products of two
# entries are < 2^47.
DEFAULT_MODULUS = 20160
LARGE_PRIMES = (10100161, 10180801, 10241281)


class PrimeField:
    """The field F_P with a few helpers."""

    def __init__(self, P: int):
        if not is_prime(P):
            raise ValueError(f"{P} is not prime")
        self.P = P
        self._fac = factorize(P - 1)
        self.gen = self._primitive_root()

    def __repr__(self):
        return f"F_{self.P}"

    # ---- arithmetic -------------------------------------------------------
    def inv(self, a: int) -> int:
        a %= self.P
        if a == 0:
            raise ZeroDivisionError("inverse of 0 in F_P")
        return pow(a, self.P - 2, self.P)

    def neg(self, a: int) -> int:
        return (-a) % self.P

    def _primitive_root(self) -> int:
        P = self.P
        for g in range(2, P):
            if all(pow(g, (P - 1) // q, P) != 1 for q in self._fac):
                return g
        raise RuntimeError("no primitive root")

    def order(self, a: int) -> int:
        """Multiplicative order of a != 0."""
        P = self.P
        a %= P
        if a == 0:
            raise ValueError("0 has no multiplicative order")
        n = P - 1
        for q, e in self._fac.items():
            for _ in range(e):
                if pow(a, n // q, P) == 1:
                    n //= q
                else:
                    break
        return n

    def root_of_unity(self, n: int, k: int = 1) -> int:
        """zeta_n ** k for the fixed primitive n-th root zeta_n = gen^((P-1)/n)."""
        if (self.P - 1) % n:
            raise ValueError(f"F_{self.P} has no primitive {n}-th root of unity")
        return pow(self.gen, (self.P - 1) // n * (k % n), self.P)

    def roots_of_unity(self, n: int) -> list:
        """All primitive n-th roots of unity."""
        return [self.root_of_unity(n, k) for k in range(1, n + 1) if gcd(k, n) == 1]

    def sqrt(self, a: int):
        """A square root of a, or None (Tonelli--Shanks)."""
        P = self.P
        a %= P
        if a == 0:
            return 0
        if pow(a, (P - 1) // 2, P) != 1:
            return None
        q, s = P - 1, 0
        while q % 2 == 0:
            q //= 2
            s += 1
        z = 2
        while pow(z, (P - 1) // 2, P) != P - 1:
            z += 1
        m, c, t, r = s, pow(z, q, P), pow(a, q, P), pow(a, (q + 1) // 2, P)
        while t != 1:
            i, t2 = 0, t
            while t2 != 1:
                t2 = t2 * t2 % P
                i += 1
            b = pow(c, 1 << (m - i - 1), P)
            m, c, t, r = i, b * b % P, t * b * b % P, r * b % P
        return r

    def dlog(self, a: int) -> int:
        """Discrete logarithm of an element of small order, base ``gen``."""
        P = self.P
        d = self.order(a)
        step = (P - 1) // d
        base = pow(self.gen, step, P)
        x = 1
        for k in range(d):
            if x == a % P:
                return step * k
            x = x * base % P
        raise RuntimeError("dlog failed")

    def random_nonzero(self, rng: random.Random, avoid=()) -> int:
        avoid = {v % self.P for v in avoid}
        while True:
            x = rng.randrange(1, self.P)
            if x not in avoid:
                return x


# --------------------------------------------------------------------------
# linear algebra mod P
# --------------------------------------------------------------------------

_CHUNK = 4096


def matmul_mod(A, B, P: int):
    """Exact product of int64 matrices with entries in [0, P), reduced mod P."""
    A = np.asarray(A, dtype=np.int64) % P
    B = np.asarray(B, dtype=np.int64) % P
    n = A.shape[1]
    # each term < P^2; a block of _CHUNK terms is < _CHUNK * P^2 < 2^63
    if n <= _CHUNK and P < 2**25:
        return (A @ B) % P
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    step = max(1, min(_CHUNK, (2**62) // (P * P)))
    for i in range(0, n, step):
        out = (out + (A[:, i:i + step] @ B[i:i + step, :]) % P) % P
    return out


def rref_mod(M, P: int):
    """Reduced row echelon form mod P.  Returns (R, pivot_columns)."""
    A = np.array(M, dtype=np.int64) % P
    rows, cols = A.shape
    pivots = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        k = r + nz[0]
        if k != r:
            A[[r, k]] = A[[k, r]]
        inv = pow(int(A[r, c]), P - 2, P)
        A[r] = (A[r] * inv) % P
        col = A[:, c].copy()
        col[r] = 0
        nzr = np.nonzero(col)[0]
        if nzr.size:
            A[nzr] = (A[nzr] - np.outer(col[nzr], A[r])) % P
        pivots.append(c)
        r += 1
    return A[:r], pivots


def rank_mod(M, P: int) -> int:
    M = np.asarray(M)
    if M.size == 0:
        return 0
    return len(rref_mod(M, P)[1])


def nullspace_mod(M, P: int):
    """Basis (as rows) of {x : M x = 0} over F_P."""
    M = np.asarray(M, dtype=np.int64)
    cols = M.shape[1]
    if M.shape[0] == 0:
        return np.eye(cols, dtype=np.int64)
    R, piv = rref_mod(M, P)
    free = [c for c in range(cols) if c not in set(piv)]
    basis = np.zeros((len(free), cols), dtype=np.int64)
    for k, fc in enumerate(free):
        basis[k, fc] = 1
        for i, pc in enumerate(piv):
            basis[k, pc] = (-R[i, fc]) % P
    return basis


def solve_mod(A, b, P: int):
    """One solution x of A x = b mod P, or None."""
    A = np.asarray(A, dtype=np.int64) % P
    b = np.asarray(b, dtype=np.int64).reshape(-1, 1) % P
    R, piv = rref_mod(np.hstack([A, b]), P)
    n = A.shape[1]
    if n in piv:
        return None
    x = np.zeros(n, dtype=np.int64)
    for i, pc in enumerate(piv):
        x[pc] = R[i, n]
    return x


def det_mod(M, P: int) -> int:
    A = np.array(M, dtype=np.int64) % P
    n = A.shape[0]
    det = 1
    for c in range(n):
        nz = np.nonzero(A[c:, c])[0]
        if nz.size == 0:
            return 0
        k = c + nz[0]
        if k != c:
            A[[c, k]] = A[[k, c]]
            det = -det
        det = det * int(A[c, c]) % P
        inv = pow(int(A[c, c]), P - 2, P)
        f = (A[c + 1:, c] * inv) % P
        A[c + 1:] = (A[c + 1:] - np.outer(f, A[c])) % P
    return det % P


def inv_mod(M, P: int):
    n = M.shape[0]
    R, piv = rref_mod(np.hstack([np.asarray(M) % P, np.eye(n, dtype=np.int64)]), P)
    if piv[:n] != list(range(n)):
        raise ZeroDivisionError("singular matrix")
    return R[:, n:]


def span_contains(basis, v, P: int) -> bool:
    """Is v in the row span of basis?"""
    basis = np.asarray(basis, dtype=np.int64)
    if basis.size == 0:
        return not np.any(np.asarray(v) % P)
    return rank_mod(np.vstack([basis, v]), P) == rank_mod(basis, P)
