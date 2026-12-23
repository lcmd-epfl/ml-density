"""A symmetric P x P matrix A and its lower Cholesky factor L, on disk and in memory as their lower half only.

A is symmetric and L triangular, so a square array spends half its bytes on copies or zeros: 18.4 of
36.7 GiB at tz M1024. This module keeps the P(P+1)/2 numbers that mean something, in LAPACK's
rectangular full packed layout (RFP, transr = 'N', uplo = 'L'): a (P+1) x P/2 rectangle for even P,
P x (P+1)/2 for odd P. With k = ceil(P/2) and [[A11, .], [A21, A22]], column c of the rectangle holds
one row of A22 above column c of [A11; A21]:

    P = 6, k = 3                      P = 5, k = 3

    33 43 53                          00 33 43
    00 44 54                          10 11 44
    10 11 55                          20 21 22
    20 21 22                          30 31 32
    30 31 32                          40 41 42
    40 41 42
    50 51 52

The plain row-by-row packing of the Gram matrix file saves as much, but its solver (dtpsv) goes one
right-hand side at a time and is over twenty times slower. RFP is made of two triangles and a
rectangle with a common leading dimension, so its routines work in matrix-matrix products and are as
fast as those of a square: dpftrf factorizes, dtfsm and dpftrs solve, dpftri inverts.

They are called through scipy.linalg.cython_lapack and not scipy.linalg.lapack: the latter passes the
rectangle as a vector whose length P(P+1)/2 is a 32-bit integer, which overflows from P = 65536
(tz M1024 has P = 70214). The routines themselves only ever see P.
"""

import ctypes
import os
import numpy as np
import scipy.linalg as spl
from numba import jit
from numba.extending import get_cython_function_address

# Rows or columns handled at once when a matrix is read, copied or checked.
BLOCK = 256


def _lapack(name, nargs):
    """A LAPACK routine as a C function that takes every argument by reference.

    Args:
        name (str): Its name in scipy.linalg.cython_lapack.
        nargs (int): How many arguments it takes.

    Returns:
        Callable: The function.
    """
    return ctypes.CFUNCTYPE(None, *[ctypes.c_void_p]*nargs)(get_cython_function_address('scipy.linalg.cython_lapack', name))


_dtfsm = _lapack('dtfsm', 11)   # transr, side, uplo, trans, diag, m, n, alpha, a, b, ldb
_dpftrf = _lapack('dpftrf', 5)  # transr, uplo, n, a, info
_dpftri = _lapack('dpftri', 5)  # transr, uplo, n, a, info
_dpftrs = _lapack('dpftrs', 8)  # transr, uplo, n, nrhs, a, b, ldb, info


class _Half:
    """The lower half of a P x P matrix in the RFP layout of this module.

    Attributes:
        n (int): Order P of the matrix.
        rect (np.ndarray): half_shape(n), Fortran-ordered.
    """

    def __init__(self, rect):
        """Wrap a rectangle.

        Args:
            rect (np.ndarray): The lower half in the RFP layout, float64, Fortran-ordered.

        Raises:
            ValueError: Not such an array.
        """
        if rect.dtype != np.float64 or not rect.flags.f_contiguous:
            msg = f'a half matrix is a Fortran-ordered float64 array, not {rect.dtype} with strides {rect.strides}'
            raise ValueError(msg)
        self.n = order_of(rect.shape)
        self.rect = rect

    @classmethod
    def from_square(cls, square):
        """Copy the lower half of a square array.

        Args:
            square (np.ndarray): (P, P), float64. Only its lower triangle is read.

        Returns:
            _Half: The half, of the class this is called on.

        Raises:
            ValueError: `square` is not a square array.
        """
        if square.ndim != 2 or square.shape[0] != square.shape[1]:
            msg = f'expected a square array, got shape {square.shape}'
            raise ValueError(msg)
        return cls(_pack(lambda j0, j1: square[:, j0:j1], square.shape[0]))

    @property
    def shape(self):
        """tuple[int, int]: (P, P), the shape of the matrix this stands for."""
        return (self.n, self.n)

    def diagonal_indices(self):
        """Where the diagonal of the matrix sits in the rectangle.

        Returns:
            tuple[np.ndarray, np.ndarray]: Index arrays such that rect[indices] is the (P,) diagonal.
        """
        k, off = _split(self.n)
        c, r = np.arange(k), np.arange(self.n - k)
        return np.concatenate([c + off, r]), np.concatenate([c, r + 1 - off])

    def diagonal(self):
        """The diagonal of the matrix.

        Returns:
            np.ndarray: (P,), a copy.
        """
        return self.rect[self.diagonal_indices()]

    def trace(self):
        """The trace of the matrix.

        Returns:
            float: The sum of the diagonal.
        """
        return float(self.diagonal().sum())

    def check_finite(self, name):
        """Refuse NaN and infinity, block by block so that no mask of the whole matrix is held.

        Args:
            name (str): What the matrix is, for the message.

        Raises:
            ValueError: An entry is not finite.
        """
        for c in range(0, self.rect.shape[1], BLOCK):
            if not np.isfinite(self.rect[:, c:c+BLOCK]).all():
                msg = f'{name} has entries that are not finite'
                raise ValueError(msg)

    def to_square(self):
        """The lower half as a square array -- for tests, not for large P.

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


class HalfMatrix(_Half):
    """A symmetric matrix, such as the system matrix of a sparse-GP fit."""

    @classmethod
    def zeros(cls, n):
        """An n x n matrix of zeros.

        Args:
            n (int): Order of the matrix.

        Returns:
            HalfMatrix: The matrix.
        """
        return cls(np.zeros(half_shape(n), order='F'))

    def read_packed(self, path, jitter):
        """Overwrite the matrix with one stored as its lower triangle row by row, and add to its diagonal.

        That is the layout of the Gram-matrix files. Read block by block, so nothing of the size of
        the matrix is held beside it.

        Args:
            path (str): The file: P(P+1)/2 float64 and nothing else.
            jitter (float): Added to every diagonal entry.

        Raises:
            ValueError: The file has another size.
        """
        size, expected = os.path.getsize(path), 8*(self.n*(self.n + 1)//2)
        if size != expected:
            msg = f'{path} has {size} bytes, the lower triangle of a {self.n} x {self.n} matrix has {expected}'
            raise ValueError(msg)
        k, off = _split(self.n)
        with open(path, 'rb') as f:
            for r0 in range(0, self.n, BLOCK):
                r1 = min(r0 + BLOCK, self.n)
                _store_rows(self.rect, k, off, np.fromfile(f, count=(r1*(r1 + 1) - r0*(r0 + 1))//2), r0, r1)
        self.rect[self.diagonal_indices()] += jitter

    def add_blocks(self, rows, cols, values, scale):
        """Add scale*values[p] to the block of the matrix that starts at (rows[p], cols[p]), for every p.

        Args:
            rows (np.ndarray[int]): (npairs,) first row of each block.
            cols (np.ndarray[int]): (npairs,) its first column. A block lies below the diagonal, or on
                it (rows[p] == cols[p]); of the latter only the lower half is used.
            values (np.ndarray): (npairs, m, m) blocks.
            scale (float): Coefficient on every block.
        """
        _add_blocks(self.rect, *_split(self.n), rows, cols, values, float(scale))

    def blocks(self, rows, cols, msize):
        """Read blocks of the matrix; the counterpart of add_blocks.

        Args:
            rows (np.ndarray[int]): (npairs,) first row of each block.
            cols (np.ndarray[int]): (npairs,) its first column.
            msize (int): Size m of the blocks.

        Returns:
            np.ndarray: (npairs, m, m), the blocks on the diagonal in full.
        """
        return _get_blocks(self.rect, *_split(self.n), rows, cols, msize)

    def rows(self, i0, i1, dtype=np.float64):
        """Rows i0..i1 of the lower triangle as a dense array.

        Args:
            i0 (int): First row.
            i1 (int): One past the last row.
            dtype (type): Type of the array, written directly: at tz M1024 a second pass to convert it
                would double the time.

        Returns:
            np.ndarray: (i1 - i0, i1). Entries above the diagonal of the matrix are zero.
        """
        k, off = _split(self.n)
        out = np.zeros((i1 - i0, i1), dtype=dtype)
        for c in range(0, min(i1, k), BLOCK):
            d = min(c + BLOCK, i1, k)
            out[:, c:d] = self.rect[i0 + off:i1 + off, c:d]
        if i1 > k:
            r0 = max(i0, k)
            out[r0 - i0:, k:] = self.rect[:i1 - k, r0 - k + 1 - off:i1 - k + 1 - off].T
        for i in range(i0, i1 - 1):
            out[i - i0, i + 1:] = 0.0   # there the rectangle holds other entries
        return out

    def cholesky(self):
        """Factorize the matrix, which must be positive definite, as L L^T.

        Entries that are not finite are refused with a ValueError before anything is computed.

        Returns:
            HalfFactor: L, in memory of its own.

        Raises:
            scipy.linalg.LinAlgError: The matrix is not positive definite.
        """
        self.check_finite('the matrix to factorize')
        rect = self.rect.copy(order='F')
        info = _call_on_half(_dpftrf, self.n, rect)
        if info != 0:
            msg = f'the leading minor of order {info} is not positive definite (dpftrf)'
            raise spl.LinAlgError(msg)
        return HalfFactor(rect)


class HalfFactor(_Half):
    """A lower Cholesky factor L of a symmetric matrix A = L L^T."""

    def __init__(self, rect):
        """Wrap a rectangle.

        Args:
            rect (np.ndarray): The factor in the RFP layout, float64, Fortran-ordered.

        Raises:
            ValueError: Not such an array, or not a Cholesky factor: an entry that is not finite or a
                diagonal entry that is not positive.
        """
        super().__init__(rect)
        # Checked once here; spl.solve_triangular scans the whole square again for every molecule.
        self.check_finite('the Cholesky factor')
        if not (self.diagonal() > 0.0).all():
            msg = 'the Cholesky factor has diagonal entries that are not positive'
            raise ValueError(msg)

    def solve_lower(self, rhs):
        """L^-1 rhs.

        Args:
            rhs (np.ndarray): (P,) or (P, m). Not modified.

        Returns:
            np.ndarray: The solution, of the shape of `rhs`.
        """
        x, m, ncol = self._right_hand_side(rhs)
        if x.size:
            flags = [ctypes.c_char(f) for f in (b'N', b'L', b'L', b'N', b'N')]
            _dtfsm(*[ctypes.byref(f) for f in flags], ctypes.byref(m), ctypes.byref(ncol),
                   ctypes.byref(ctypes.c_double(1.0)), self.rect.ctypes.data, x.ctypes.data, ctypes.byref(m))
        return x

    def solve(self, rhs):
        """A^-1 rhs = L^-T L^-1 rhs.

        Args:
            rhs (np.ndarray): (P,) or (P, m). Not modified.

        Returns:
            np.ndarray: The solution, of the shape of `rhs`.
        """
        x, m, ncol = self._right_hand_side(rhs)
        if x.size:
            transr, uplo, info = ctypes.c_char(b'N'), ctypes.c_char(b'L'), ctypes.c_int(0)
            _dpftrs(ctypes.byref(transr), ctypes.byref(uplo), ctypes.byref(m), ctypes.byref(ncol),
                    self.rect.ctypes.data, x.ctypes.data, ctypes.byref(m), ctypes.byref(info))
        return x

    def inverse(self):
        """Turn L into A^-1, in place: at tz M1024 that is 18.4 GiB not allocated.

        Returns:
            HalfMatrix: A^-1, in the memory of the factor, which can no longer be used.

        Raises:
            RuntimeError: dpftri failed.
        """
        rect, self.rect = self.rect, None
        info = _call_on_half(_dpftri, self.n, rect)
        if info != 0:
            msg = f'dpftri failed (info = {info}) while inverting a matrix from its Cholesky factor'
            raise RuntimeError(msg)
        return HalfMatrix(rect)

    def _right_hand_side(self, rhs):
        """Check a right-hand side and copy it into the array LAPACK will overwrite with the solution.

        Args:
            rhs (np.ndarray): (P,) or (P, m).

        Returns:
            tuple[np.ndarray, ctypes.c_int, ctypes.c_int]: The copy, P and m.

        Raises:
            ValueError: `rhs` has the wrong number of rows or entries that are not finite.
        """
        x = np.array(np.asarray_chkfinite(rhs), dtype=np.float64, order='F', copy=True)
        if x.ndim not in {1, 2} or x.shape[0] != self.n:
            msg = f'the factor is {self.n} x {self.n}, the right-hand side has shape {x.shape}'
            raise ValueError(msg)
        return x, ctypes.c_int(self.n), ctypes.c_int(1 if x.ndim == 1 else x.shape[1])


def solve_lower(l_factor, rhs):
    """L^-1 rhs for a factor in either form.

    Args:
        l_factor (HalfFactor | np.ndarray): The factor, or a dense lower-triangular (P, P) array, such as
            the factor of K_RR from gp_common.kmm_cholesky.
        rhs (np.ndarray): (P,) or (P, m).

    Returns:
        np.ndarray: The solution, of the shape of `rhs`.
    """
    if isinstance(l_factor, HalfFactor):
        return l_factor.solve_lower(rhs)
    return spl.solve_triangular(l_factor, rhs, lower=True)


def save_factor(path, l_factor):
    """Write a Cholesky factor as an .npy file that holds its rectangle.

    Args:
        path (str): The file.
        l_factor (HalfFactor): The factor.
    """
    np.save(path, l_factor.rect)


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
    if stored.shape[0] == 1 or not stored.flags.f_contiguous:
        return HalfFactor.from_square(stored)
    # A map of its own per block: the pages of one map over the whole file would count as memory.
    n, start = stored.shape[0], stored.offset
    del stored
    return HalfFactor(_pack(lambda j0, j1: np.memmap(path, dtype=np.float64, mode='r', offset=start + j0*n*8,
                                                     shape=(n, j1 - j0), order='F'), n))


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
    msg = f'an array of shape {tuple(shape)} holds no half matrix'
    raise ValueError(msg)


def _split(n):
    """Where an n x n triangle is cut.

    Args:
        n (int): Order of the triangle.

    Returns:
        tuple[int, int]: Columns in [A11; A21], and the row of the rectangle where A11 starts (1 for
        even n, 0 for odd n).
    """
    return (n + 1)//2, 1 - n % 2


def _call_on_half(routine, n, rect):
    """Run a LAPACK routine with the arguments (transr, uplo, n, a, info) on a rectangle, in place.

    Args:
        routine (Callable): _dpftrf or _dpftri.
        n (int): Order of the matrix.
        rect (np.ndarray): Its rectangle. Overwritten.

    Returns:
        int: info.
    """
    transr, uplo, order, info = ctypes.c_char(b'N'), ctypes.c_char(b'L'), ctypes.c_int(n), ctypes.c_int(0)
    routine(ctypes.byref(transr), ctypes.byref(uplo), ctypes.byref(order), rect.ctypes.data, ctypes.byref(info))
    return info.value


def _pack(columns, n):
    """Copy the lower half of a square into a new rectangle, block by block.

    Args:
        columns (Callable[[int, int], np.ndarray]): columns(j0, j1) returns columns j0..j1 of the square.
        n (int): Order of the square.

    Returns:
        np.ndarray: The rectangle.
    """
    k, off = _split(n)
    rect = np.empty(half_shape(n), order='F')
    for j0 in range(0, n, BLOCK):
        j1 = min(j0 + BLOCK, n)
        cols = columns(j0, j1)
        split = min(max(k, j0), j1)
        for j in range(j0, split):
            rect[j + off:, j] = cols[j:, j - j0]
        if split < j1:
            # columns split..j1 of A22 are rows split-k..j1-k of the rectangle: triangle, then the rest
            for j in range(split, j1):
                rect[j - k, j - k + 1 - off:j1 - k + 1 - off] = cols[j:j1, j - j0]
            rect[split - k:j1 - k, j1 - k + 1 - off:] = cols[j1:, split - j0:].T
        del cols
    return rect


# Below, entry (i, j) of the lower triangle, i >= j, is rect[i + off, j] for j < k and
# rect[j - k, i - k + 1 - off] otherwise.

@jit(nopython=True)
def _store_rows(rect, k, off, data, r0, r1):
    """Store rows r0..r1 of a lower triangle, column by column of the rectangle.

    Args:
        rect (np.ndarray): Updated in place.
        k (int): From _split.
        off (int): From _split.
        data (np.ndarray): The rows one after the other, row r with its r + 1 entries.
        r0 (int): First row.
        r1 (int): One past the last row.
    """
    start = r0*(r0 + 1)//2
    for c in range(min(k, r1)):
        for r in range(max(r0, c), r1):
            rect[r + off, c] = data[r*(r + 1)//2 - start + c]
    for r in range(max(r0, k), r1):
        for c in range(k, r + 1):
            rect[c - k, r - k + 1 - off] = data[r*(r + 1)//2 - start + c]


@jit(nopython=True)
def _add_blocks(rect, k, off, rows, cols, values, scale):
    """HalfMatrix.add_blocks on the rectangle; the arguments are explained there and in _store_rows."""
    msize = values.shape[1]
    for p in range(len(rows)):
        for a in range(msize):
            i = rows[p] + a
            for b in range(msize):
                j = cols[p] + b
                if j > i:
                    break
                if j < k:
                    rect[i + off, j] += scale*values[p, a, b]
                else:
                    rect[j - k, i - k + 1 - off] += scale*values[p, a, b]


@jit(nopython=True)
def _get_blocks(rect, k, off, rows, cols, msize):
    """HalfMatrix.blocks on the rectangle; the arguments are explained there and in _store_rows.

    Returns:
        np.ndarray: (npairs, msize, msize).
    """
    out = np.empty((len(rows), msize, msize))
    for p in range(len(rows)):
        for a in range(msize):
            for b in range(msize):
                i, j = rows[p] + a, cols[p] + b
                if j > i:
                    i, j = j, i
                out[p, a, b] = rect[i + off, j] if j < k else rect[j - k, i - k + 1 - off]
    return out
