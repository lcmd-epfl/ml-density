"""A prior variance per channel for the DTC model -- Article/prior_per_channel.pdf ("the note").

main.pdf gives every density coefficient one prior variance sigma_p^2. Here each channel carries its
own s_c: c = (Z, l, n) under `prior_variance = per_zln`, and under `per_zl` the n of one (Z, l) share
one value. The kernel is diagonal in Z, l and n, so the variance moves into it, S K = K S (note
Eq. 2), and with the ridges lambda_c = sigma_rho^2/s_c (Eq. 3) DTC becomes

    A_W   = G + sigma_rho^2 K_RR S_R^-1 = G + sum_c lambda_c K_RR^(c)               (Eq. 7)
    mu    = c_av + K_*R A_W^-1 K_TR^T M_T (c~_T - c_av)                             (Eq. 7)
    Sigma = S_*(K_** - Q_**) + sigma_rho^2 K_*R A_W^-1 K_R*                         (Eq. 8)

G, the target vector and (c~ - c_av)^T M_T (c~ - c_av) are main.pdf's, so nothing is re-assembled,
and at s_c = sigma_p^2, sigma_rho^2 = lambda sigma_p^2 these are main.pdf Eqs. 21-22. The model is
described by the s_c and sigma_rho^2 alone. Its hyperparameters split into the ridges, which set
the mean, and one common scale, which only sets the size of the covariance.

Three routes set them (note Sec. 9; config_paths.check_per_channel_options):

- maximum likelihood: the common scale profiles out in closed form (Eq. 12) and the ridges minimise
  the profiled score of Eq. 13, whose gradient is Eq. 14 -- fit_channel_ridges();
- the same ridges with the common scale calibrated on held-out molecules (Eq. 23) -- prior_scale.py;
- the s_c calibrated on held-out molecules at a pinned sigma_rho^2 (Eq. 22, iterated to its fixed
  point) -- regression.py, with HeldOutMoments and solve_moment_system().
"""

import gc
import itertools
import logging
from typing import NamedTuple
import numpy as np
import pandas as pd
import scipy.linalg as spl
from ase.data import chemical_symbols
from libs.config_utils import PRIOR_PER_ZLN
from libs.gp_common import robust_cholesky
from libs.half_factor import solve_lower
from libs.variance_lib import query_kernel_rect, query_self_kernel, compute_coulomb_metric, metric_sqrt
from libs.timing import StepTimer

logger = logging.getLogger('__main__')

ANGULAR = 'spdfghik'

# Search interval of every ridge lambda_c. The floor is the scalar fit's (dtc_lib.REG_BOUNDS); the
# ceiling is far above it because the likelihood can switch a channel off (note Sec. 4.4): its ridge
# then runs to the ceiling, where the channel's weights are negligible, and the fit reports it.
RIDGE_BOUNDS = (1e-8, 1e4)
# The fit stops when no ridge's projected gradient exceeds RIDGE_GTOL nats per e-fold of lambda_c,
# after at most RIDGE_SWEEPS sweeps, or when the gradient has not improved for RIDGE_STALL sweeps.
RIDGE_GTOL = 0.1
RIDGE_SWEEPS = 200
RIDGE_STALL = 25
# Rows of A handled at once by the extended-precision product of refined_quadratic.
MATVEC_BLOCK = 1024

# Held-out route (note Sec. 6). A channel's variance counts as resolved by the validation set when
# it exceeds RESOLVE_Z bootstrap standard errors, i.e. when it is significantly positive; one that
# is not takes its (Z, l) value, then its element's (property 4 of Eq. 22; solve_moment_system).
RESOLVE_Z = 2.0
NBOOT = 200
BOOT_SEED = 0
# Fixed point of Eq. 22 at pinned sigma_rho^2: converged once no s_c moves by more than this, in ln s.
HELDOUT_TOL = 1e-3
HELDOUT_MAXITER = 8


class Channels:
    """The channels of a basis, and how the configured prior ties them.

    The variance is stored per (Z, l, n) channel at either resolution, so that every consumer looks it
    up the same way. Under `per_zl` the n of one (Z, l) form one *group* and share its value; under
    `per_zln` every channel is its own group.
    """

    def __init__(self, basis, ref_elements, resolution):
        """Initialize a Channels instance.

        Args:
            basis (.functions.Basis): Basis of the reference elements.
            ref_elements (np.ndarray[int]): Atomic number of each reference environment.
            resolution (str): `per_zl` or `per_zln`.
        """
        self.resolution = resolution
        self.keys = [(q, l, n) for q in basis.elements.tolist()
                     for l in range(basis.lmax[q]+1) for n in range(int(basis.nmax[q][l]))]
        self.index = {key: c for c, key in enumerate(self.keys)}
        counts = dict(zip(*np.unique(ref_elements, return_counts=True), strict=True))
        # N_R,c: 2l+1 coefficients per reference environment of element Z (note, after Eq. 10)
        self.n_ref = np.array([(2*l+1)*int(counts.get(q, 0)) for q, l, _ in self.keys])
        group_of = (lambda key: key) if resolution == PRIOR_PER_ZLN else (lambda key: key[:2])
        self.group_keys = list(dict.fromkeys(group_of(key) for key in self.keys))
        position = {key: g for g, key in enumerate(self.group_keys)}
        self.group = np.array([position[group_of(key)] for key in self.keys])

    def __len__(self):
        return len(self.keys)

    @property
    def ngroups(self):
        """int: Number of independent variances the prior has."""
        return len(self.group_keys)

    def label(self, c):
        """Readable name of channel c, e.g. `O-d3` for the third d function of oxygen.

        Args:
            c (int): Channel index.

        Returns:
            str: Element, angular momentum and radial function counted from 1 (the tightest).
        """
        q, l, n = self.keys[c]
        return f'{chemical_symbols[q]}-{ANGULAR[l]}{n+1}'

    def ao_channels(self, basis, atoms):
        """Channel of every basis function of a molecule.

        Args:
            basis (.functions.Basis): Basis used for AO indexing.
            atoms (np.ndarray[int]): Atomic numbers of the molecule.

        Returns:
            np.ndarray[int]: Channel index per AO, GPR AO order.
        """
        return np.array([self.index[tuple(row)] for row in basis.cat(atoms)[:, 1:4].tolist()])


class _KernelBlock(NamedTuple):
    """One (l, Z) block of K_RR, reduced to the reference pairs iref1 >= iref2."""
    rows: np.ndarray      # (npairs,) first AO of the (iref1, l) block, n = 0
    cols: np.ndarray      # (npairs,) first AO of the (iref2, l) block, n = 0
    weight: np.ndarray    # (npairs,) 1 on the diagonal pairs, 2 off it: the upper triangle's copy
    values: np.ndarray    # (npairs, 2l+1, 2l+1)
    msize: int
    channels: list        # channel index of each radial function n


class ChannelKernel:
    """K_RR split into its channel blocks K_RR^(c), never densified.

    K_RR is the (Z, l) kernel copied on each radial function n with nothing between them (the
    kron(eye) structure), so the channel-(Z, l, n) block is that kernel at the AO offset of n. Only
    the pairs iref1 >= iref2 are kept, which is all regression.add_kernel uses: the upper triangle
    is never read by the Cholesky factorization.
    """

    def __init__(self, k_mm, idx, nmax, channels):
        """Initialize a ChannelKernel instance.

        Args:
            k_mm (metatensor.TensorMap): Reference-reference kernel.
            idx (np.ndarray): Sparse AO start indices per reference and l (Basis.sparse_indices).
            nmax (dict[int, np.ndarray]): Radial basis sizes indexed by element and l.
            channels (Channels): Channel bookkeeping.
        """
        self.nchannels = len(channels)
        self.blocks = []
        for (l, q), kblock in k_mm.items():
            l, q = int(l), int(q)
            pairs = np.asarray(kblock.samples.values)
            lower = pairs[:, 0] >= pairs[:, 1]
            ref1, ref2 = pairs[lower, 0], pairs[lower, 1]
            self.blocks.append(_KernelBlock(
                rows=idx[ref1, l], cols=idx[ref2, l], weight=np.where(ref1 == ref2, 1.0, 2.0),
                values=np.ascontiguousarray(kblock.values[lower, :, :, 0]), msize=2*l+1,
                channels=[channels.index[q, l, n] for n in range(int(nmax[q][l]))]))

    def _positions(self, blk, n):
        """Row and column indices of the block entries of radial function n, broadcastable.

        Args:
            blk (_KernelBlock): The block.
            n (int): Radial function.

        Returns:
            tuple[np.ndarray, np.ndarray]: Shapes (npairs, m, 1) and (npairs, 1, m).
        """
        m = np.arange(blk.msize)
        offset = n*blk.msize
        return ((blk.rows + offset)[:, None, None] + m[None, :, None],
                (blk.cols + offset)[:, None, None] + m[None, None, :])

    def add(self, mat, scales):
        """Add sum_c scales[c] K_RR^(c) to `mat` in place.

        Every entry receives exactly one product scale*value, in the same order as in
        regression.add_kernel, so equal scales reproduce its result bit for bit.

        Args:
            mat (np.ndarray): (P, P) matrix, lower triangle (and whole diagonal blocks) updated.
            scales (np.ndarray): (nchannels,) coefficient of each channel block.
        """
        for blk in self.blocks:
            for n, c in enumerate(blk.channels):
                if not scales[c]:
                    continue
                rows, cols = self._positions(blk, n)
                mat[rows, cols] += scales[c] * blk.values

    def quad_forms(self, x):
        """x_c^T K_c x_c for every channel c.

        Args:
            x (np.ndarray): (P,) vector over the reference coefficients.

        Returns:
            np.ndarray: (nchannels,) quadratic forms.
        """
        out = np.zeros(self.nchannels)
        for blk in self.blocks:
            m = np.arange(blk.msize)
            for n, c in enumerate(blk.channels):
                offset = n*blk.msize
                x1 = x[(blk.rows + offset)[:, None] + m]
                x2 = x[(blk.cols + offset)[:, None] + m]
                out[c] += np.einsum('p,pa,pab,pb->', blk.weight, x1, blk.values, x2)
        return out

    def traces(self, ainv):
        """Tr[(A^-1)_cc K_c] for every channel c, from the lower triangle of A^-1 only.

        Args:
            ainv (np.ndarray): (P, P) matrix whose lower triangle holds A^-1 (cholesky_inverse).

        Returns:
            np.ndarray: (nchannels,) traces.
        """
        out = np.zeros(self.nchannels)
        for blk in self.blocks:
            for n, c in enumerate(blk.channels):
                rows, cols = self._positions(blk, n)
                # Off-diagonal pairs lie entirely in the lower triangle (iref1 > iref2 puts every row
                # after every column); the diagonal pairs straddle it, so read them symmetrically.
                entries = ainv[np.maximum(rows, cols), np.minimum(rows, cols)]
                out[c] += np.einsum('p,pab,pab->', blk.weight, entries, blk.values)
        return out


def cholesky_inverse(l_factor):
    """Overwrite a lower Cholesky factor of A with the lower triangle of A^-1.

    LAPACK dpotri works in place on the Fortran-ordered factor scipy.linalg.cholesky returns, so the
    inverse costs no memory beyond the factor itself -- at n_R = 1024 that is the difference between
    two and three 28 GiB matrices.

    Args:
        l_factor (np.ndarray): Lower Cholesky factor of A. **Overwritten**.

    Returns:
        np.ndarray: The same memory, its lower triangle now holding A^-1.

    Raises:
        RuntimeError: dpotri failed.
    """
    lower = l_factor.flags.f_contiguous
    inv, info = spl.lapack.dpotri(l_factor if lower else l_factor.T, lower=int(lower), overwrite_c=1)
    if info != 0:
        msg = f'dpotri failed (info = {info}) while inverting the Cholesky factor of A_W'
        raise RuntimeError(msg)
    if not np.shares_memory(inv, l_factor):
        logger.warning('dpotri copied the Cholesky factor instead of overwriting it: one more P x P '
                       'matrix is held during the gradient evaluation')
    return inv if lower else inv.T


class _RidgeScore:
    """The profiled score of note Eq. 13 as a function of the log ridges, evaluated on `mat` in place.

    `mat` holds A_W at the ridges of the last evaluation; each new one adds only the change of the
    ridges, block by block, so the Gram matrix is read once. Evaluations are cached by their exact
    argument, because L-BFGS-B and the MacKay sweeps ask for the same point more than once.
    """

    def __init__(self, mat, kernel, channels, target, quad, n_ao, log_bounds):
        """Initialize a _RidgeScore instance; see fit_channel_ridges for the arguments."""
        self.mat, self.kernel, self.channels, self.target = mat, kernel, channels, target
        self.quad, self.n_ao, self.log_bounds = quad, float(n_ao), log_bounds
        self.current = np.zeros(len(channels))   # the ridges currently inside `mat`
        self.cache = {}
        self.nevals = 0

    def __call__(self, theta):
        """Score, gradient and the pieces of both at ln lambda_g = theta.

        Args:
            theta (np.ndarray): (ngroups,) log ridges.

        Returns:
            dict: score F, grad dF/dtheta, and per channel lam, quads x_c^T K_c x_c, traces
            Tr[(A_W^-1)_cc K_c], with sigma_rho2 of Eq. 12.

        Raises:
            RuntimeError: sigma_rho^2 of Eq. 12 is not positive, i.e. precision was lost.
        """
        key = theta.tobytes()
        if key in self.cache:
            return self.cache[key]
        channels = self.channels
        lam = np.exp(theta)[channels.group]
        self.kernel.add(self.mat, lam - self.current)
        self.current[:] = lam
        l_factor, used_jit = robust_cholesky(self.mat, 0.0)
        if used_jit > 0.0:
            logger.warning(f'  A_W needed relative jitter {used_jit} to be positive definite here')
        x, t_ainv_t = refined_quadratic(l_factor, self.mat, self.target)
        bracket = self.quad - t_ainv_t
        if bracket <= 0.0:
            msg = (f'(c~-c_av)^T M (c~-c_av) - t^T A_W^-1 t = {bracket:.6e} is not positive: the '
                   'assembly or the solve lost precision (see dtc_lib.fit_prior_scale)')
            raise RuntimeError(msg)
        sigma_rho2 = bracket / self.n_ao
        score = self.n_ao*np.log(sigma_rho2) - channels.n_ref @ np.log(lam) + 2.0*np.sum(np.log(np.diag(l_factor)))
        quads = self.kernel.quad_forms(x)
        traces = self.kernel.traces(cholesky_inverse(l_factor))
        del l_factor
        gc.collect()
        grad = np.bincount(channels.group, lam*(quads/sigma_rho2 + traces) - channels.n_ref,
                           minlength=channels.ngroups)
        self.nevals += 1
        logger.info(f'  eval {self.nevals:3d}: F = {score:.10e}   max|dF/dln lambda| = {np.abs(grad).max():.3e}   '
                    f'sigma_rho^2 = {sigma_rho2:.6e}   lambda_c in [{lam.min():.2e}, {lam.max():.2e}]')
        self.cache[key] = {'score': score, 'grad': grad, 'lam': lam, 'quads': quads, 'traces': traces,
                           'sigma_rho2': sigma_rho2}
        return self.cache[key]

    def mackay(self, theta):
        """One fixed-point sweep of Eq. 15: s_g = sum_g x_c^T K_c x_c / sum_g gamma_c, lambda_g = sigma_rho^2/s_g.

        Args:
            theta (np.ndarray): (ngroups,) current log ridges.

        Returns:
            np.ndarray: The updated log ridges, clipped to the bounds.
        """
        point = self(theta)
        channels = self.channels
        gamma = np.bincount(channels.group, channels.n_ref - point['lam']*point['traces'], minlength=channels.ngroups)
        quads = np.bincount(channels.group, point['quads'], minlength=channels.ngroups)
        # a channel whose weights vanish has s -> 0, i.e. its ridge goes to the ceiling
        s_g = np.maximum(quads, 0.0) / np.maximum(gamma, np.finfo(float).tiny)
        with np.errstate(divide='ignore'):
            return np.clip(np.log(point['sigma_rho2']) - np.log(s_g), *self.log_bounds)


def _lower_matvec(mat, x):
    """A x in extended precision (np.longdouble), from the lower triangle of the symmetric A alone.

    Args:
        mat (np.ndarray): (P, P) matrix whose lower triangle holds A; the upper one is not read.
        x (np.ndarray): (P,) vector.

    Returns:
        np.ndarray: (P,) A x, as np.longdouble.
    """
    xl = x.astype(np.longdouble)
    y = np.zeros(len(x), dtype=np.longdouble)
    for i0 in range(0, len(x), MATVEC_BLOCK):
        i1 = min(i0 + MATVEC_BLOCK, len(x))
        rows = mat[i0:i1, :i1].astype(np.longdouble)
        rows[:, i0:i1] = np.tril(rows[:, i0:i1])
        y[i0:i1] += rows @ xl[:i1]
        rows[:, i0:i1] = np.tril(rows[:, i0:i1], -1)
        y[:i1] += rows.T @ xl[i0:i1]
    return y


def refined_quadratic(l_factor, mat, target):
    """Solve A x = t and return t^T A^-1 t, accurate despite the conditioning of A.

    A is near-singular (its smallest eigenvalues are the absolute jitter), and the Cholesky solve
    carries that into t^T A^-1 t: measured at dz n_R = 256 it scatters by 1.5e-5 (2e-8 relative)
    between ridges 1e-7 apart. Eq. 12 subtracts it from (c~ - c_av)^T M (c~ - c_av), which is only
    ~1 % larger, and multiplies the logarithm of the difference by N_T = 1.4e6, so the score of
    Eq. 13 scattered by ~4 nats -- enough to stop the line search far from the optimum. One step of
    iterative refinement with the residual t - A x formed in extended precision, and the
    second-order estimate 2 t^T x - x^T A x, bring the scatter down to the rounding of the stored
    entries of A (~1e-7, i.e. ~0.03 nats), and the noise of the gradient from 0.1 to 0.003.

    Args:
        l_factor (np.ndarray): Lower Cholesky factor of A.
        mat (np.ndarray): (P, P) matrix whose lower triangle holds A.
        target (np.ndarray): (P,) right-hand side t.

    Returns:
        tuple[np.ndarray, float]: The refined x and t^T A^-1 t.
    """
    x = spl.cho_solve((l_factor, True), target)
    x += spl.cho_solve((l_factor, True), (target.astype(np.longdouble) - _lower_matvec(mat, x)).astype(float))
    xl = x.astype(np.longdouble)
    return x, float(2.0*(target.astype(np.longdouble) @ xl) - xl @ _lower_matvec(mat, x))


def fit_channel_ridges(mat, kernel, channels, target, quad, n_ao, lam0, bounds=RIDGE_BOUNDS):
    """Choose the ridges lambda_c by maximizing the DTC marginal likelihood (note Sec. 4).

    The common scale profiles out in closed form (Eq. 12),

        sigma_rho^2(lambda) = [(c~_T - c_av)^T M_T (c~_T - c_av) - t^T A_W^-1 t] / N_T,

    and leaves the score of Eq. 13, which is minimized over the ln lambda_g of the groups,

        F = N_T ln sigma_rho^2 - sum_c N_R,c ln lambda_c + ln|A_W|,
        dF/d ln lambda_c = lambda_c [x_c^T K_c x_c / sigma_rho^2 + Tr((A_W^-1)_cc K_c)] - N_R,c   (Eq. 14)

    with x = A_W^-1 t. At equal ridges F is the score dtc_lib.fit_regularisation minimizes. One
    evaluation costs a Cholesky factorization of A_W and its in-place inverse, i.e. about three
    times one point of the scalar scan.

    The search is MacKay's fixed point (Eq. 15) from the global optimum lam0,
    s_g = sum_{c in g} x_c^T K_c x_c / sum_{c in g} gamma_c with the profiled sigma_rho^2, which moves
    every ridge at once, and it is steered by the gradient alone. The value of F is logged but never
    decides anything: even after refined_quadratic it scatters by 0.03 nats at dz n_R = 256 and by
    0.5-1 nat at tz n_R = 256, which stopped both a MacKay phase checked on F (while it still gained
    5 nats a sweep) and the line search of L-BFGS-B, with the gradient still at 1-5. The gradient is
    reproducible to ~1e-3, so the sweeps run until its projected maximum falls below RIDGE_GTOL.

    Args:
        mat (np.ndarray): On entry the (P, P) lower triangle of the Gram matrix with the jitter on its
            diagonal, i.e. A_W at zero ridges. **Overwritten**: on exit it holds A_W at the last
            ridges evaluated, so the caller rebuilds the system at the returned ridges.
        kernel (ChannelKernel): K_RR by channel.
        channels (Channels): Channel bookkeeping; the ridges are free per group.
        target (np.ndarray): (P,) target vector t = K_TR^T M_T (c~_T - c_av).
        quad (float): (c~_T - c_av)^T M_T (c~_T - c_av), from p.ml_terms.
        n_ao (float): N_T, the number of training coefficients, from p.ml_terms.
        lam0 (float): Starting ridge for every group, the global maximum-likelihood lambda.
        bounds (tuple[float, float]): Search interval of every ridge.

    Returns:
        tuple[np.ndarray, dict]: The ridges per channel, and a summary (score gain over lam0, number
        of evaluations, groups on a bound, how the sweeps ended). An evaluation that loses the
        positivity of Eq. 12 raises RuntimeError rather than being skipped.
    """
    log_bounds = np.log(bounds)
    score = _RidgeScore(mat, kernel, channels, target, quad, n_ao, log_bounds)
    theta = np.full(channels.ngroups, np.log(np.clip(lam0, *bounds)))
    logger.info(f'fitting {channels.ngroups} ridges ({channels.resolution}) by the DTC marginal likelihood, '
                f'from the global lambda = {lam0:.6e}, each in {bounds[0]:.0e} .. {bounds[1]:.0e}')
    score0 = score(theta)['score']
    best = (np.inf, theta, 0)
    message = f'{RIDGE_SWEEPS} sweeps without reaching max|projected gradient| < {RIDGE_GTOL}'
    for sweep in range(RIDGE_SWEEPS):
        grad = score(theta)['grad']
        # at a bound the gradient pointing out of the interval is satisfied, not left to reduce
        projected = np.where(((theta <= log_bounds[0]) & (grad > 0)) | ((theta >= log_bounds[1]) & (grad < 0)),
                             0.0, grad)
        gmax = float(np.abs(projected).max())
        if gmax < best[0]:
            best = (gmax, theta, sweep)
        if gmax < RIDGE_GTOL:
            message = f'converged: max|projected gradient| = {gmax:.3e} < {RIDGE_GTOL} after {sweep} sweeps'
            break
        if sweep - best[2] >= RIDGE_STALL:
            message = (f'stalled: no improvement of max|projected gradient| for {RIDGE_STALL} sweeps '
                       f'(best {best[0]:.3e}, sweep {best[2]})')
            break
        theta = score.mackay(theta)
    gmax, theta, _ = best
    ridges = np.exp(theta)[channels.group]
    at_floor = [channels.group_keys[g] for g in np.flatnonzero(theta <= log_bounds[0] + 1e-9)]
    at_ceiling = [channels.group_keys[g] for g in np.flatnonzero(theta >= log_bounds[1] - 1e-9)]
    summary = {'gain': score0 - score(theta)['score'], 'nevals': score.nevals, 'message': message,
               'success': gmax < RIDGE_GTOL, 'at_floor': at_floor, 'at_ceiling': at_ceiling}
    logger.info(f'ridge fit: {message}; {score.nevals} evaluations; the score is {summary["gain"]:.4f} nats '
                'below the global lambda (to within the noise of F)')
    if not summary['success']:
        logger.warning(f'the ridge fit did not converge; the ridges with the smallest gradient '
                       f'({gmax:.3e}) are used')
    if at_ceiling:
        logger.warning(f'{len(at_ceiling)} group(s) reached the ridge ceiling {bounds[1]:.0e}, i.e. the '
                       f'likelihood switches them off: {at_ceiling}')
    if at_floor:
        logger.warning(f'{len(at_floor)} group(s) reached the ridge floor {bounds[0]:.0e}: {at_floor}')
    return ridges, summary


class ChannelPrior(NamedTuple):
    """The per-channel hyperparameters a model was built with, as stored by save_channel_prior."""
    keys: list            # (q, l, n) of each channel
    s: np.ndarray         # prior variance s_c
    sigma_rho2: float     # noise variance
    status: list          # how each s_c was determined

    @property
    def ridges(self):
        """np.ndarray: lambda_c = sigma_rho^2 / s_c."""
        return self.sigma_rho2 / self.s

    def ao_variances(self, basis, atoms):
        """s_c(k) for every basis function k of a molecule, i.e. the diagonal of S_*.

        Args:
            basis (.functions.Basis): Basis used for AO indexing.
            atoms (np.ndarray[int]): Atomic numbers of the molecule.

        Returns:
            np.ndarray: (nao,) prior variances, GPR AO order.
        """
        lookup = dict(zip(self.keys, self.s, strict=True))
        return np.array([lookup[tuple(row)] for row in basis.cat(atoms)[:, 1:4].tolist()])


def save_channel_prior(path, channels, s, sigma_rho2, status):
    """Write the per-channel hyperparameters of a model.

    Args:
        path (str): Formatted p.channel_prior or p.channel_prior_ml.
        channels (Channels): Channel bookkeeping.
        s (np.ndarray): (nchannels,) prior variances.
        sigma_rho2 (float): Noise variance.
        status (Sequence[str]): Per channel, how its variance was determined.
    """
    q, l, n = (np.array(col) for col in zip(*channels.keys, strict=True))
    pd.DataFrame({'q': q, 'l': l, 'n': n, 'label': [channels.label(c) for c in range(len(channels))],
                  'n_ref': channels.n_ref, 's': s, 'ridge': sigma_rho2/np.asarray(s),
                  'sigma_rho2': sigma_rho2, 'status': list(status)}).to_csv(path, index=False, float_format='%.17g')


def load_channel_prior(path, *, source):
    """Read back what save_channel_prior wrote.

    Args:
        path (str): Formatted p.channel_prior or p.channel_prior_ml.
        source (str): The script that writes it under this config, for the error message.

    Returns:
        ChannelPrior: The hyperparameters.

    Raises:
        RuntimeError: The file does not exist. As for sigma_p^2 there is no fallback: the s_c scale
            the whole error bar, channel by channel.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        msg = (f'{path} does not exist -- the per-channel prior variances come from {source} under '
               'this config. Run it for this training fraction first.')
        raise RuntimeError(msg) from None
    return ChannelPrior(keys=list(zip(df['q'], df['l'], df['n'], strict=True)), s=df['s'].to_numpy(),
                        sigma_rho2=float(df['sigma_rho2'].iloc[0]), status=df['status'].tolist())


def log_channel_prior(channels, prior, title):
    """Log the per-channel hyperparameters, one line per channel.

    Args:
        channels (Channels): Channel bookkeeping.
        prior (ChannelPrior): The hyperparameters.
        title (str): Heading line.
    """
    logger.info(f'{title}: sigma_rho^2 = {prior.sigma_rho2:.6e}')
    logger.info(f'  {"channel":8s} {"N_R,c":>6s} {"s_c":>13s} {"lambda_c":>13s}  status')
    for c in range(len(channels)):
        logger.info(f'  {channels.label(c):8s} {channels.n_ref[c]:6d} {prior.s[c]:13.6e} '
                    f'{prior.ridges[c]:13.6e}  {prior.status[c]}')


class MoleculeStatic(NamedTuple):
    """What the held-out moments of one validation molecule need that no hyperparameter changes."""
    imol: int
    atoms: np.ndarray
    ao_ch: np.ndarray     # channel of each AO
    h: np.ndarray         # M^1/2, the symmetric (Löwdin) root of the molecule's metric
    a: np.ndarray         # (nchannels, nchannels) A^(i) of note Eq. 21
    n: np.ndarray         # (nchannels,) AO count per channel
    target: np.ndarray    # the fitted coefficients c~, GPR AO order


class Moments(NamedTuple):
    """The hyperparameter-dependent half of note Eq. 21, per validation molecule."""
    eps: np.ndarray       # (nmol,) ||c~ - mu||^2_M
    e: np.ndarray         # (nmol, nchannels) whitened shares e_ic
    pi: np.ndarray        # (nmol, nchannels) pi_ic = Tr[(H K_iR A_W^-1 K_Ri H)_cc]


class HeldOutMoments:
    """The moments of note Eq. 21 over the validation molecules.

    Everything that depends on the kernel and the metric alone -- M^1/2, the matrices A^(i) built from
    the Nystrom residual R_i = K_ii - Q_ii, the channel counts -- is computed once, here. Each
    evaluate() then needs only the mean and the Cholesky factor of A_W: one K_*R contraction and one
    triangular solve per molecule.
    """

    def __init__(self, basis, ref_elements, channels, l_mm, molecules, atomic_numbers, positions,
                 dataset_paths, basisname, clean_coefficients, timer=None):
        """Initialize a HeldOutMoments instance.

        Args:
            basis (.functions.Basis): Basis of the reference elements.
            ref_elements (np.ndarray[int]): Atomic number of each reference environment.
            channels (Channels): Channel bookkeeping.
            l_mm (np.ndarray): Lower Cholesky factor of the jittered K_RR (gp_common.kmm_cholesky).
            molecules (np.ndarray[int]): Dataset indices of the validation molecules.
            atomic_numbers (list[np.ndarray]): Atomic numbers of every dataset molecule.
            positions (list[np.ndarray]): Coordinates of every dataset molecule.
            dataset_paths (.functions.DatasetPaths): Kernel and power-spectrum templates.
            basisname (str): Basis-set name, for the Coulomb metric.
            clean_coefficients (str): Template of the fitted coefficients c~ (p.clean_coefficients).
            timer (.timing.StepTimer | None): Optional profiler.
        """
        self.timer = timer if timer is not None else StepTimer(enabled=False)
        self.basis, self.ref_elements, self.channels = basis, ref_elements, channels
        self.dataset_paths = dataset_paths
        nch = len(channels)
        self.molecules = []
        for imol in molecules:
            atoms = atomic_numbers[imol]
            with self.timer.step('held-out: metric and its square root'):
                h, _ = metric_sqrt(compute_coulomb_metric(atoms, positions[imol], basisname))
            kmat = query_kernel_rect(basis, atoms, imol, ref_elements, dataset_paths.kernel, self.timer)
            kself = query_self_kernel(basis, atoms, imol, dataset_paths.power, self.timer)
            with self.timer.step('held-out: Nystrom residual R = K_** - Q_**'):
                u = spl.solve_triangular(l_mm, kmat.T, lower=True)
                residual = kself - u.T @ u
            del kmat, u
            ao_ch = channels.ao_channels(basis, atoms)
            with self.timer.step('held-out: A^(i)'):
                a = np.zeros((nch, nch))
                for c in np.unique(ao_ch):
                    cols = np.flatnonzero(ao_ch == c)
                    hc = h[:, cols]
                    # diag(H R^(c) H): the channel-c residual seen by every whitened coefficient
                    a[:, c] = np.bincount(ao_ch, np.einsum('kj,jl,kl->k', hc, residual[np.ix_(cols, cols)], hc),
                                          minlength=nch)
            self.molecules.append(MoleculeStatic(imol=int(imol), atoms=atoms, ao_ch=ao_ch, h=h, a=a,
                                                 n=np.bincount(ao_ch, minlength=nch).astype(float),
                                                 target=np.load(clean_coefficients.format(imol))))

    @property
    def a(self):
        """np.ndarray: (nmol, nchannels, nchannels) the A^(i)."""
        return np.array([mol.a for mol in self.molecules])

    @property
    def n(self):
        """np.ndarray: (nmol, nchannels) AO counts per channel."""
        return np.array([mol.n for mol in self.molecules])

    @property
    def rho(self):
        """np.ndarray: (nmol, nchannels) rho_ic = Tr[M_cc R_cc], the column sums of A^(i)."""
        return self.a.sum(axis=1)

    def evaluate(self, l_factor, mean_of):
        """The hyperparameter-dependent moments at the model whose A_W factor is `l_factor`.

        Args:
            l_factor (.half_factor.HalfFactor | np.ndarray): Lower Cholesky factor of A_W.
            mean_of (Callable[[int, np.ndarray, np.ndarray], np.ndarray]): mean_of(imol, atoms, kmat)
                returns the predictive mean of a molecule (with the averages), GPR AO order, given
                its dense K_*R.

        Returns:
            Moments: Per-molecule eps, e and pi.
        """
        nch = len(self.channels)
        eps, e, pi = [], [], []
        for mol in self.molecules:
            kmat = query_kernel_rect(self.basis, mol.atoms, mol.imol, self.ref_elements,
                                     self.dataset_paths.kernel, self.timer)
            with self.timer.step('held-out: whitened residual'):
                z = mol.h @ (mol.target - mean_of(mol.imol, mol.atoms, kmat))
            with self.timer.step('held-out: triangular solve vs L (pi)'):
                vh = solve_lower(l_factor, kmat.T) @ mol.h
            eps.append(float(z @ z))
            e.append(np.bincount(mol.ao_ch, z*z, minlength=nch))
            pi.append(np.bincount(mol.ao_ch, np.einsum('pk,pk->k', vh, vh), minlength=nch))
        return Moments(eps=np.array(eps), e=np.array(e), pi=np.array(pi))


def global_heldout_scale(moments, rho, n, lam):
    """main.pdf Eq. 34 from the moments: the global sigma_p^2 at ridge lambda.

    With all s_c equal, Eq. 20 of the note summed over the validation set is main.pdf's
    sum_i eps_i = sigma_p^2 sum_i [Tr(M_i B_i) + lambda n_i] with Tr(M_i B_i) = rho_i + lambda pi_i.

    Args:
        moments (Moments): At the global model with ridge lambda.
        rho (np.ndarray): (nmol, nchannels) rho_ic.
        n (np.ndarray): (nmol, nchannels) AO counts.
        lam (float): The ridge.

    Returns:
        float: The held-out sigma_p^2.
    """
    return float(moments.eps.sum() / (rho.sum() + lam*(moments.pi.sum() + n.sum())))


# Resolutions of the held-out prior, coarsest first; a group key is the level followed by its labels:
# ('all',), ('z', q), ('zl', q, l), ('c', q, l, n).
LEVELS = ('all', 'z', 'zl', 'c')


def _level_key(key, level):
    """The group of channel (q, l, n) at one resolution.

    Args:
        key (tuple[int, int, int]): The channel.
        level (str): One of LEVELS.

    Returns:
        tuple: Its group key.
    """
    return {'all': ('all',), 'z': ('z', key[0]), 'zl': ('zl', *key[:2]), 'c': ('c', *key)}[level]


def initial_partition(channels):
    """One group per channel under `per_zln`, one per (Z, l) under `per_zl`.

    Args:
        channels (Channels): Channel bookkeeping.

    Returns:
        list[tuple]: Group key of every channel.
    """
    finest = 'c' if channels.resolution == PRIOR_PER_ZLN else 'zl'
    return [_level_key(key, finest) for key in channels.keys]


def _reduced_solve(a, b, member, fixed):
    """Solve the moment system for the free groups, the other channels held at fixed variances.

    Each free group contributes one equation, the sum of its channels' rows; the tied channels'
    columns are summed into one unknown, and the fixed channels' columns move to the right-hand side.

    Args:
        a (np.ndarray): (nchannels, nchannels) summed A.
        b (np.ndarray): (nchannels,) summed right-hand side e - sigma_rho^2 (pi + n).
        member (np.ndarray): (ngroups, nchannels) 0/1 membership of the free groups.
        fixed (np.ndarray): (nchannels,) variances of the channels outside every free group, 0 inside.

    Returns:
        np.ndarray: (ngroups,) variances of the free groups.
    """
    return np.linalg.solve(member @ a @ member.T, member @ (b - a @ fixed))


class MomentSolution(NamedTuple):
    """The held-out variances and the resolution each was determined at."""
    s: np.ndarray         # (nchannels,) variance of every channel
    partition: list       # group key of every channel: the group whose variance it took
    se: np.ndarray        # (nchannels,) bootstrap standard error of that group's variance


def solve_moment_system(a_mol, b_mol, n_mol, channels, partition):
    """Solve note Eq. 22 at pinned sigma_rho^2, from the global variance down to the channels.

    Property 4 of Eq. 22: a channel the validation set cannot resolve takes its (Z, l) value,
    s_(Z,l,n) = s_(Z,l), and a (Z, l) that cannot be resolved either takes its element's. The
    system is therefore solved one resolution at a time, coarsest first:

        all    one variance for every channel -- with sigma_rho^2 pinned at lambda times main.pdf
               Eq. 34 this is Eq. 34 itself (property 2), and it only has to be positive;
        z      one per element, each channel of an unresolved element keeping the global value;
        zl     one per (Z, l) of a resolved element, unresolved ones keeping their element's value;
        c      one per channel of a resolved (Z, l) (`per_zln` only), likewise.

    At each resolution the groups are solved together, with every channel not free at that level
    held at its parent's value (its columns move to the right-hand side). A group is resolved when
    its variance exceeds RESOLVE_Z bootstrap standard errors (NBOOT resamples of the validation
    molecules); unresolved groups are fixed at their parent's value and the rest re-solved, until
    every free group is resolved. Solving the finest groups jointly and pooling only what is left
    over does not work: with 81 coupled channels the leftovers absorb the compensation between free
    channels and come out significantly negative (dz n_R = 256: C-p remainder -7.7e-6 +- 1.6e-6).

    `partition` carries the resolutions of a previous call: a channel never becomes freer than it
    was, so the fixed-point iteration that calls this repeatedly cannot oscillate between two
    partitions.

    Args:
        a_mol (np.ndarray): (nmol, nchannels, nchannels) A^(i).
        b_mol (np.ndarray): (nmol, nchannels) e_i - sigma_rho^2 (pi_i + n_i).
        n_mol (np.ndarray): (nmol, nchannels) AO counts; a channel absent from every validation
            molecule cannot be resolved.
        channels (Channels): Channel bookkeeping.
        partition (list[tuple] | None): Group key of every channel from a previous call, or None.

    Returns:
        MomentSolution: The variances, the group each was taken from, and the standard errors.

    Raises:
        RuntimeError: The global variance comes out non-positive.
    """
    nch = len(channels)
    finest = initial_partition(channels)[0][0]
    levels = LEVELS[:LEVELS.index(finest)+1]
    allowed = [finest]*nch if partition is None else [key[0] for key in partition]
    draws = np.random.default_rng(BOOT_SEED).integers(0, len(a_mol), size=(NBOOT, len(a_mol)))
    a_all, b_all = a_mol.sum(axis=0), b_mol.sum(axis=0)
    present = n_mol.sum(axis=0) > 0
    s_all = float(b_all.sum() / a_all.sum())
    if s_all <= 0.0:
        msg = (f'The held-out moment system gives a non-positive global prior variance ({s_all:.3e}): '
               'the pinned sigma_rho^2 is too large for the observed error.')
        raise RuntimeError(msg)
    value = np.full(nch, s_all)
    group = [('all',)]*nch
    se = np.zeros(nch)
    for parent_level, level in itertools.pairwise(levels):
        free = [c for c in range(nch) if group[c][0] == parent_level
                and LEVELS.index(allowed[c]) >= LEVELS.index(level)]
        while free:
            keys = list(dict.fromkeys(_level_key(channels.keys[c], level) for c in free))
            member = np.zeros((len(keys), nch))
            member[[keys.index(_level_key(channels.keys[c], level)) for c in free], free] = 1.0
            fixed = np.where(member.sum(axis=0) > 0, 0.0, value)
            s_g = _reduced_solve(a_all, b_all, member, fixed)
            boot = []
            for draw in draws:
                try:
                    boot.append(_reduced_solve(a_mol[draw].sum(axis=0), b_mol[draw].sum(axis=0), member, fixed))
                except np.linalg.LinAlgError:
                    continue
            se_g = np.std(boot, axis=0, ddof=1) if len(boot) >= NBOOT//2 else np.full(len(keys), np.inf)
            bad = [g for g in range(len(keys)) if not (member[g] @ present) or not s_g[g] > RESOLVE_Z*se_g[g]]
            if not bad:
                for c in free:
                    g = keys.index(_level_key(channels.keys[c], level))
                    value[c], group[c], se[c] = s_g[g], keys[g], se_g[g]
                break
            for g in bad:
                logger.info(f'  {"/".join(map(str, keys[g]))}: s = {s_g[g]:.3e} +- {se_g[g]:.1e} is not '
                            f'resolved, keeps its {parent_level} value')
            free = [c for c in free if keys.index(_level_key(channels.keys[c], level)) not in bad]
    return MomentSolution(s=value, partition=group, se=se)


def partition_status(channels, partition):
    """How each channel's variance was determined: its own, or tied to a coarser one.

    Args:
        channels (Channels): Channel bookkeeping.
        partition (list[tuple]): Group key of every channel.

    Returns:
        list[str]: `heldout` for a channel at the configured resolution, `heldout_tied_zl`,
        `heldout_tied_z` or `heldout_tied_all` otherwise.
    """
    native = initial_partition(channels)
    return ['heldout' if key == own else f'heldout_tied_{key[0]}' for key, own in zip(partition, native, strict=True)]


def heldout_channel_shares(channels, prior, a_mol, moments, n_mol):
    """Observed against predicted whitened error per (Z, l), summed over the validation set.

    The prediction is the right-hand side of note Eq. 21 at the given hyperparameters, so the ratio is
    1 in expectation in every (Z, l) when the per-channel variances are right, and it shows where
    they are not.

    Args:
        channels (Channels): Channel bookkeeping.
        prior (ChannelPrior): The hyperparameters.
        a_mol (np.ndarray): (nmol, nchannels, nchannels) A^(i).
        moments (Moments): At the model built with `prior`.
        n_mol (np.ndarray): (nmol, nchannels) AO counts.

    Returns:
        pd.DataFrame: One row per (Z, l): observed, predicted, their ratio and the observed share.
    """
    predicted = a_mol.sum(axis=0) @ prior.s + prior.sigma_rho2*(moments.pi.sum(axis=0) + n_mol.sum(axis=0))
    observed = moments.e.sum(axis=0)
    zl = [f'{chemical_symbols[q]}-{ANGULAR[l]}' for q, l, _ in channels.keys]
    df = pd.DataFrame({'zl': zl, 'observed': observed, 'predicted': predicted}).groupby('zl', sort=False).sum()
    df['ratio'] = df['observed'] / df['predicted']
    df['share'] = df['observed'] / observed.sum()
    return df


def predicted_totals(prior, rho, moments, n_mol):
    """Per-molecule predicted error, sum_c s_c rho_ic + sigma_rho^2 (pi_i + N_i) (note Eq. 20).

    Args:
        prior (ChannelPrior): The hyperparameters.
        rho (np.ndarray): (nmol, nchannels) rho_ic.
        moments (Moments): At the model built with `prior`.
        n_mol (np.ndarray): (nmol, nchannels) AO counts.

    Returns:
        np.ndarray: (nmol,) expected ||c~ - mu||^2_M.
    """
    return rho @ prior.s + prior.sigma_rho2*(moments.pi.sum(axis=1) + n_mol.sum(axis=1))


def weights_mean(basis, av_coefs, x):
    """Predictive mean of a molecule from the regression weights, as prediction.py computes it.

    Args:
        basis (.functions.Basis): Basis used for AO indexing.
        av_coefs (dict[int, np.ndarray]): Per-element l=0 averages (tmap.tmap2averages).
        x (np.ndarray): (P,) weights.

    Returns:
        Callable[[int, np.ndarray, np.ndarray], np.ndarray]: mean_of(imol, atoms, kmat) for
        HeldOutMoments.evaluate.
    """
    def mean_of(imol, atoms, kmat):  # noqa: ARG001 -- the signature is HeldOutMoments.evaluate's
        mean = kmat @ x
        index = basis.index(atoms)
        for iat, q in enumerate(atoms):
            mean[index.find(iat=iat, l=0)] += av_coefs[q]
        return mean
    return mean_of
