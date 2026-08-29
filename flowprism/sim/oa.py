"""Orthogonal arrays for the network-condition grid.

The whole invariance argument in this project rests on application label and
network condition being *decorrelated by design*.  A full factorial over four
4-level factors is 256 cells; an orthogonal array of strength 2 gets the same
main-effect and pairwise balance in 16.

Construction: rows are indexed by (a, b) in GF(4)^2 and the columns are the
linear forms a, b, a+b, a+2b, a+3b.  That is the standard OA(16, 5, 4, 2).
Strength 2 means: for *any* pair of columns, all 16 level-combinations appear
exactly once.  `tests/test_oa.py` asserts exactly that, so the property is
checked rather than believed.
"""

from __future__ import annotations

import numpy as np

# GF(4) = GF(2)[x] / (x^2 + x + 1).  Elements 0, 1, x -> 2, x+1 -> 3.
# Addition is XOR; multiplication on {1,2,3} is the cyclic group of order 3.
_MUL = np.array(
    [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
    ],
    dtype=np.int64,
)


def gf4_mul(a: int, b: int) -> int:
    return int(_MUL[a, b])


def gf4_add(a: int, b: int) -> int:
    return a ^ b


def orthogonal_array_16() -> np.ndarray:
    """OA(16, 5, 4, 2) -- 16 runs, 5 factors, 4 levels, strength 2."""
    rows = []
    for a in range(4):
        for b in range(4):
            rows.append(
                [
                    a,
                    b,
                    gf4_add(a, b),
                    gf4_add(a, gf4_mul(2, b)),
                    gf4_add(a, gf4_mul(3, b)),
                ]
            )
    return np.array(rows, dtype=np.int64)


def is_strength_two(oa: np.ndarray) -> bool:
    """Every pair of columns must show every level pair the same number of times."""
    n_rows, n_cols = oa.shape
    levels = int(oa.max()) + 1
    expected = n_rows // (levels * levels)
    if expected * levels * levels != n_rows:
        return False
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            counts = np.zeros((levels, levels), dtype=np.int64)
            for r in range(n_rows):
                counts[oa[r, i], oa[r, j]] += 1
            if not np.all(counts == expected):
                return False
    return True

def orthogonal_array_25() -> np.ndarray:
    """OA(25, 6, 5, 2) -- 25 runs, 6 factors, 5 levels, strength 2.

    Simpler than the 4-level array above: 5 is prime, so GF(5) is just
    integers mod 5 -- no lookup tables needed. Same construction idea (rows
    indexed by (a, b) in GF(5)^2, columns are linear forms a + k*b), one more
    column than the 4-level version because a prime field of size p supports
    p+1 mutually orthogonal Latin squares instead of p-1.
    """
    rows = []
    for a in range(5):
        for b in range(5):
            rows.append([a, b, (a + b) % 5, (a + 2 * b) % 5, (a + 3 * b) % 5, (a + 4 * b) % 5])
    return np.array(rows, dtype=np.int64)

