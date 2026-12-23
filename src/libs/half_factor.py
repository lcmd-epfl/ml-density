"""The lower Cholesky factor L of a system matrix, on disk and in memory as its lower half only.

L is P x P and triangular, so a square array spends half its bytes on zeros: 18.4 of 36.7 GiB at
tz M1024. This module keeps the P(P+1)/2 numbers that mean something, in LAPACK's rectangular full
packed layout (RFP, transr = 'N', uplo = 'L'): a (P+1) x P/2 rectangle for even P, P x (P+1)/2 for
odd P. With k = ceil(P/2) and L = [[L11, 0], [L21, L22]], column c of the rectangle holds one row of
L22 above column c of [L11; L21]:

    P = 6, k = 3                      P = 5, k = 3

    33 43 53                          00 33 43
    00 44 54                          10 11 44
    10 11 55                          20 21 22
    20 21 22                          30 31 32
    30 31 32                          40 41 42
    40 41 42
    50 51 52

The plain row-by-row packing of the Gram matrix would save as much, but its solver (dtpsv) goes one
right-hand side at a time and is over twenty times slower. RFP is made of two triangles and a
rectangle with a common leading dimension, so dtfsm works in matrix-matrix products and is as fast as
the square solve.

dtfsm is called through scipy.linalg.cython_lapack and not scipy.linalg.lapack: the latter passes the
rectangle as a vector whose length P(P+1)/2 is a 32-bit integer, which overflows from P = 65536
(tz M1024 has P = 70214). dtfsm itself only ever sees P.
"""

import ctypes
import numpy as np
import scipy.linalg as spl
from numba.extending import get_cython_function_address

# Columns copied at once between the square and the half layout.
BLOCK = 256

# dtfsm(transr, side, uplo, trans, diag, m, n, alpha, a, b, ldb), every argument by reference.
_dtfsm = ctypes.CFUNCTYPE(None, *[ctypes.c_void_p]*11)(
    get_cython_function_address('scipy.linalg.cython_lapack', 'dtfsm'))


class HalfFactor:
    """A lower Cholesky factor in the RFP layout of this module.

    Attributes:
        n (int): Order P of the factor.
        rect (np.ndarray): half_shape(n), Fortran-ordered.
    """

    def __init__(self, rect):
        """Wrap a rectangle.

        Args:
            rect (np.ndarray): The factor in the RFP layout, float64, Fortran-ordered.

        Raises:
            ValueError: Not such an array, or not a Cholesky factor: an entry that is not finite or a
                diagonal entry that is not positive.
        """
        if rect.dtype != np.float64 or not rect.flags.f_contiguous:
            msg = f'a half factor is a Fortran-ordered float64 array, not {rect.dtype} with strides {rect.strides}'
            raise ValueError(msg)
        self.n = order_of(rect.shape)
        self.rect = rect
        # Checked once here; spl.solve_triangular scans the whole square again for every molecule.
        for c in range(0, rect.shape[1], BLOCK):
            if not np.isfinite(rect[:, c:c+BLOCK]).all():
                msg = 'the Cholesky factor has entries that are not finite'
                raise ValueError(msg)
        if not (self.diagonal() > 0.0).all():
            msg = 'the Cholesky factor has diagonal entries that are not positive'
            raise ValueError(msg)

    @property
    def shape(self):
        """tuple[int, int]: (P, P), the shape of the factor this stands for."""
        return (self.n, self.n)

    def diagonal(self):
        """The diagonal of L.

        Returns:
            np.ndarray: (P,).
        """
        k, off = _split(self.n)
        c = np.arange(k)
        r = np.arange(self.n - k)
        return np.concatenate([self.rect[c + off, c], self.rect[r, r + 1 - off]])

    def solve_lower(self, rhs):
        """L^-1 rhs.

        Args:
            rhs (np.ndarray): (P,) or (P, m). Not modified.

        Returns:
            np.ndarray: The solution, of the shape of `rhs`.

        Raises:
            ValueError: `rhs` has the wrong number of rows or entries that are not finite.
        """
        x = np.array(np.asarray_chkfinite(rhs), dtype=np.float64, order='F', copy=True)
        if x.ndim not in {1, 2} or x.shape[0] != self.n:
            msg = f'the factor is {self.n} x {self.n}, the right-hand side has shape {x.shape}'
            raise ValueError(msg)
        if x.size == 0:
            return x
        m, ncol = ctypes.c_int(self.n), ctypes.c_int(1 if x.ndim == 1 else x.shape[1])
        flags = [ctypes.c_char(f) for f in (b'N', b'L', b'L', b'N', b'N')]
        _dtfsm(*[ctypes.byref(f) for f in flags], ctypes.byref(m), ctypes.byref(ncol),
               ctypes.byref(ctypes.c_double(1.0)), self.rect.ctypes.data, x.ctypes.data, ctypes.byref(m))
        return x

    def to_square(self):
        """L as a square array -- for tests, not for large P.

        Returns:
            np.ndarray: (P, P), lower triangular, Fortran-ordered.
        """
        k, off = _split(self.n)
        square = np.zeros(self.shape, order='F')
        for c in range(k):
            square[c:, c] = self.rect[c + off:, c]
        for r in range(self.n - k):
            square[k + r, k:k + r + 1] = self.rect[:r + 1, r + 1 - off]
        return square


def solve_lower(l_factor, rhs):
    """L^-1 rhs for a factor in either form.

    Args:
        l_factor (HalfFactor | np.ndarray): From load_factor, or a dense lower-triangular (P, P) array,
            such as the one regression.py has just computed.
        rhs (np.ndarray): (P,) or (P, m).

    Returns:
        np.ndarray: The solution, of the shape of `rhs`.
    """
    if isinstance(l_factor, HalfFactor):
        return l_factor.solve_lower(rhs)
    return spl.solve_triangular(l_factor, rhs, lower=True)


def save_factor(path, square):
    """Write the lower half of a dense Cholesky factor, in the layout of this module, as an .npy file.

    Written block by block, so it needs no memory beside the square: regression.py holds two P x P
    arrays at this point.

    Args:
        path (str): The file.
        square (np.ndarray): (P, P) factor. Only its lower triangle is read.

    Raises:
        ValueError: `square` is not a square float64 array.
    """
    if square.ndim != 2 or square.shape[0] != square.shape[1] or square.dtype != np.float64:
        msg = f'expected a square float64 factor, got {square.dtype} {square.shape}'
        raise ValueError(msg)
    n = square.shape[0]
    k, off = _split(n)
    nrow, ncol = half_shape(n)
    with open(path, 'wb') as f:
        np.lib.format.write_array_header_1_0(f, {'descr': np.lib.format.dtype_to_descr(np.dtype(np.float64)),
                                                 'fortran_order': True, 'shape': (nrow, ncol)})
        for c0 in range(0, ncol, BLOCK):
            c1 = min(c0 + BLOCK, ncol)
            block = np.empty((nrow, c1 - c0), order='F')
            r0, r1 = max(c0 - 1 + off, 0), c1 - 1 + off   # rows r of L22 that top these columns
            top = np.array(square[k + r0:k + r1, k:k + r1])
            for c in range(c0, c1):
                r = c - 1 + off
                block[:r + 1, c - c0] = top[r - r0, :r + 1] if r >= 0 else 0.0
                block[c + off:, c - c0] = square[c:, c]
            block.T.tofile(f)


def load_factor(path):
    """Read a Cholesky factor, whichever way it was written.

    Args:
        path (str): An .npy file from save_factor, or a square one from np.save (every factor written
            before December 2026). Of the square, only the lower half is read, and never more than
            a block of it is held beside the result.

    Returns:
        HalfFactor: The factor.

    Raises:
        ValueError: The file holds neither.
    """
    stored = np.load(path, mmap_mode='r')
    if stored.ndim != 2 or stored.dtype != np.float64:
        msg = f'{path} is no Cholesky factor: {stored.dtype} array of shape {stored.shape}'
        raise ValueError(msg)
    if stored.shape[0] != stored.shape[1]:
        order_of(stored.shape)
        del stored
        return HalfFactor(np.asfortranarray(np.load(path)))

    n = stored.shape[0]
    k, off = _split(n)
    rect = np.empty(half_shape(n), order='F')
    by_column = stored.flags.f_contiguous
    for j0 in range(0, n, BLOCK):
        j1 = min(j0 + BLOCK, n)
        # A map of its own per block: the pages of one map over the whole file would count as memory.
        cols = (np.memmap(path, dtype=np.float64, mode='r', offset=stored.offset + j0*n*8, shape=(n, j1 - j0), order='F')
                if by_column else stored[:, j0:j1])
        split = min(max(k, j0), j1)
        for j in range(j0, split):
            rect[j + off:, j] = cols[j:, j - j0]
        if split < j1:
            # columns split..j1 of L22 are rows split-k..j1-k of the rectangle: triangle, then the rest
            for j in range(split, j1):
                rect[j - k, j - k + 1 - off:j1 - k + 1 - off] = cols[j:j1, j - j0]
            rect[split - k:j1 - k, j1 - k + 1 - off:] = cols[j1:, split - j0:].T
        del cols
    return HalfFactor(rect)


def half_shape(n):
    """Shape of the rectangle that holds an n x n triangle.

    Args:
        n (int): Order of the triangle.

    Returns:
        tuple[int, int]: (n + 1, n/2) for even n, (n, (n + 1)/2) for odd n.
    """
    k, off = _split(n)
    return (n + off, k)


def order_of(shape):
    """Order of the triangle a rectangle holds, the inverse of half_shape.

    Args:
        shape (tuple[int, ...]): Shape of the rectangle.

    Returns:
        int: n.

    Raises:
        ValueError: No triangle has this rectangle.
    """
    if len(shape) == 2:
        for n in (shape[0] - 1, shape[0]):
            if n > 0 and half_shape(n) == tuple(shape):
                return n
    msg = f'an array of shape {tuple(shape)} holds no triangular factor, square or half'
    raise ValueError(msg)


def _split(n):
    """Where an n x n triangle is cut.

    Args:
        n (int): Order of the triangle.

    Returns:
        tuple[int, int]: Columns in [L11; L21], and the row of the rectangle where L11 starts (1 for
        even n, 0 for odd n).
    """
    return (n + 1)//2, 1 - n % 2
