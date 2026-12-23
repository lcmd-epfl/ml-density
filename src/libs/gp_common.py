"""Numerics shared by both sparse-GP models, owned by neither.

Nothing here is specific to DTC (main.pdf Sec. IIE) or to PITC: these are the jitter convention and
the Cholesky factorizations that any of the models needs. They live apart so that dtc_lib.py and
pitc_lib.py never have to import from each other, which would suggest one is derived from the other.
"""

import logging
import numpy as np
import scipy.linalg as spl
from libs.half_matrix import HalfMatrix
from libs.kernels_lib import kernel_block_to_dense_self

logger = logging.getLogger('__main__')


def jitter_scale(mat):
    """Reference magnitude a relative jitter is measured against: the mean diagonal entry.

    `o.jit` is a *relative* jitter. The matrices it regularizes here span many orders of magnitude,
    therefore the absolute jitter must scale with the matrix. The mean diagonal entry is a simple
    and robust measure of the matrix's scale, and it is guaranteed to be positive for a
    positive-definite matrix.

    Args:
        mat (np.ndarray | .half_matrix.HalfMatrix): Symmetric matrix whose diagonal sets the scale.

    Returns:
        float: Mean diagonal entry, or 1.0 if that is not a usable positive scale (which would
        make the relative jitter meaningless, so it degrades to an absolute one).
    """
    scale = float(mat.trace()) / mat.shape[0]
    if not np.isfinite(scale) or scale <= 0.0:
        logger.error('jitter_scale: mean diagonal is not positive finite, using 1.0 instead')
        scale = 1.0
    return scale


def kmm_cholesky(basis, ref_elem, k_mm_tmap, jit):
    """Build the dense K_MM matrix and its lower Cholesky factor.

    Args:
        basis (.functions.Basis): Basis used for AO indexing.
        ref_elem (np.ndarray[int]): Reference-environment atomic numbers.
        k_mm_tmap (metatensor.TensorMap): Reference-reference kernel, as loaded from p.kernel_mm.
        jit (float): Relative diagonal jitter added for numerical stability
            before the Cholesky factorization.

    Returns:
        tuple[np.ndarray, np.ndarray]: Dense, jittered K_MM (nao_ref, nao_ref), and its lower
        Cholesky factor.
    """
    k_mm_dense = kernel_block_to_dense_self(basis, ref_elem, k_mm_tmap)
    k_mm_dense[np.diag_indices_from(k_mm_dense)] += jit * jitter_scale(k_mm_dense)
    l_mm = spl.cholesky(k_mm_dense, lower=True)
    return k_mm_dense, l_mm


def robust_cholesky(mat, jit, max_tries=10):
    """Cholesky-factorize a symmetric matrix, growing a relative diagonal jitter until it succeeds.

    Args:
        mat (.half_matrix.HalfMatrix | np.ndarray): Symmetric matrix, restored on exit: a system matrix
            as its lower half, or a small block as a square (only the lower triangle contributes; the
            whole array must be finite).
        jit (float): Relative diagonal jitter added for numerical stability
        max_tries (int): Maximum number of ×10 escalations of the jitter before giving up.

    Returns:
        tuple[.half_matrix.HalfFactor | np.ndarray, float]: Lower Cholesky factor, in the form of `mat`,
        and the *relative* jitter that succeeded.

    Raises:
        scipy.linalg.LinAlgError: Still indefinite after max_tries escalations.
    """
    half = isinstance(mat, HalfMatrix)
    entries, diag = (mat.rect, mat.diagonal_indices()) if half else (mat, np.diag_indices_from(mat))
    scale = jitter_scale(mat)
    saved = entries[diag].copy()
    cur_jit = jit
    try:
        for i in range(max_tries):
            entries[diag] = saved + cur_jit * scale
            try:
                return (mat.cholesky() if half else spl.cholesky(mat, lower=True)), cur_jit
            except spl.LinAlgError:
                if i == max_tries - 1:
                    raise
                # A zero starting jitter has nothing to escalate from: step to the roundoff floor.
                cur_jit = cur_jit * 10 if cur_jit > 0.0 else np.finfo(float).eps
    finally:
        entries[diag] = saved


def calibration_scale(observed, predicted):
    """Held-out calibration estimate of the prior variance sigma_p^2 (main.pdf Eq. 37).

    Eq. 26 estimates sigma_p^2 from the training marginal likelihood, in which the prior scale
    multiplies Q_TT alone -- the K_TT - Q_TT residual having been deleted by Eq. 20. Q_TT has rank
    at most N_R against N_T observations, so what that likelihood actually identifies is the noise
    variance sigma_rho^2 = lambda*sigma_p^2, and sigma_p^2 = sigma_rho^2/lambda inherits an
    arbitrary 1/lambda (measured on QM7: sigma_p^2*lambda constant to five significant figures over
    four decades of lambda, i.e. the reported error bar is set by hand whenever lambda is).

    This estimator instead matches the quantity the model actually reports, the whole-molecule
    uncertainty V(A_*) = Tr(M Sigma) of Eq. 33, to the error observed on molecules the fit never
    saw. It is model-agnostic: gpr_PITC needs it for the same reason and takes the same form,
    because its Lambda_i = D_i + eta*M_i^-1 gives the same sigma_rho^2 = eta*sigma_p^2 that Eq. 17
    defines for DTC -- only the bracket B_i differs, each model supplying its own
    predictive_covariance at sigma_p^2 = 1. For a validation molecule i, the predictive covariance
    and the observation model of Eq. 15 give
    Delta_i = c~_i - mu_i ~ N(0, sigma_p^2 (B_i + lambda M_i^-1)) with B_i the bracket of Eq. 22,
    so that

        E[ ||rho_i - mu_i||^2_M ] = sigma_p^2 [ Tr(M_i B_i) + lambda n_i ],

    and summing over the validation set leaves one scalar to solve for. Because the trace weights
    every direction of K_** - Q_** by the metric, it is dominated by the directions where the
    Nystrom residual is large, which are exactly the ones the validation residuals determine; the
    result is stable in lambda where Eq. 26 is not (measured on the sidechains set: 1.147e-04 to
    1.099e-04 across lambda = 1e-6 .. 2e-3, against a 2e5-fold swing for Eq. 26).

    The estimate is the ratio of the sums rather than the mean of the per-molecule ratios, which
    makes the calibration diagnostic of compute_error.py exactly 1 on the validation set -- that
    diagnostic being mean(observed)/mean(predicted) over molecules. The mean of the ratios is the
    more efficient estimator if the per-molecule ratios are treated as independent draws of common
    shape; prior_scale.py reports it too, and the gap between the two measures how unevenly the
    error bar is spread over molecules.

    Args:
        observed (np.ndarray): Per-molecule ||rho_i - mu_i||^2_M = Delta_i^T M_i Delta_i.
        predicted (np.ndarray): Per-molecule Tr(M_i B_i) + lambda n_i, i.e. the same expectation
            evaluated at sigma_p^2 = 1.

    Returns:
        float: The calibrated sigma_p^2.

    Raises:
        RuntimeError: The validation set is empty, or the predicted total is non-positive (B_i is
            positive semidefinite and lambda n_i > 0, so this can only mean the blocks are wrong).
    """
    if len(observed) == 0:
        msg = 'No validation molecules: Eq. 37 has nothing to calibrate against.'
        raise RuntimeError(msg)
    total = float(np.sum(predicted))
    if total <= 0.0:
        msg = (f'The predicted variance summed to {total:.6e}, which cannot happen for '
               'Tr(M B) + lambda n with B positive semidefinite -- check the kernel blocks.')
        raise RuntimeError(msg)
    return float(np.sum(observed)) / total


def whitened_quadratic_form(cov, residual, metric, lam):
    """Delta^T (B + lambda M^-1)^-1 Delta for one molecule, without inverting the metric.

    This is the per-molecule term of the cross-validated predictive log-likelihood of Rasmussen &
    Williams Sec. 5.4.2, whose closed-form maximum over sigma_p^2 is the mean of these forms over
    the validation basis functions. prior_scale.py reports it beside Eq. 37 but does not use it, for
    a measured reason: L_M^T (K_** - Q_**) L_M spans some seventeen orders of magnitude, several
    hundred of its ~1500 eigenvalues falling below the noise floor lambda, and the inverse weights
    each direction by the reciprocal of its eigenvalue. The estimate is therefore set by the
    directions in which DTC claims no prior variance at all, where the residual can only be charged
    to the noise -- which puts sigma_rho^2 = lambda*sigma_p^2 back in control and reinstates
    exactly the 1/lambda degeneracy of Eq. 26 (measured on the sidechains set: sigma_p^2 varies
    2e5-fold across lambda = 1e-6 .. 1e0 while sigma_p^2*lambda varies 4.6-fold).

    Writing M = L_M L_M^T turns the metric inverse into a congruence,

        (B + lambda M^-1)^-1 = L_M (L_M^T B L_M + lambda I)^-1 L_M^T,

    so the form is s^T (G + lambda I)^-1 s with s = L_M^T Delta and G = L_M^T B L_M. G is positive
    semidefinite and lambda > 0, so the Cholesky of G + lambda I never sees a non-positive pivot,
    whereas M^-1 built explicitly would be formed from a metric whose condition number is ~1e10.

    Args:
        cov (np.ndarray): Dense (n, n) bracket B, i.e. the model's predictive covariance evaluated
            at sigma_p^2 = 1, in the molecule's AO order.
        residual (np.ndarray): Dense (n,) Delta = c~ - mu, same AO order.
        metric (np.ndarray): Dense (n, n) AO metric M, same AO order.
        lam (float): lambda, the regularization parameter of Eq. 17.

    Returns:
        float: The quadratic form.
    """
    l_metric = np.linalg.cholesky(metric)
    s = l_metric.T @ residual
    gram = l_metric.T @ cov @ l_metric
    gram[np.diag_indices_from(gram)] += lam
    return float(s @ spl.cho_solve(spl.cho_factor(gram, lower=True), s))
