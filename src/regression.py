#!/usr/bin/env python3
"""Solve the regression system and save model weights."""

import gc
import os
import numpy as np
import pandas as pd
import scipy.linalg as spl
from numba import jit
import ase.io
import metatensor
from libs.tmap import vector2tmap, tmap2averages
from libs.config import get_settings
from libs.config_utils import GPR_DTC, GPR_PITC
from libs.functions import Basis, Subset, get_dataset_paths
from libs.gp_common import jitter_scale, robust_cholesky
from libs.half_matrix import HalfMatrix, save_factor
from libs.variance_lib import validation_molecules
from libs import dtc_lib, pitc_lib, channel_prior
from libs.logger_setup import setup_logger

logger = setup_logger(__name__, __file__)


def main():  # noqa: D103
    o, p = get_settings()

    ref_elements = pd.read_csv(p.reference_environments)['q'].to_numpy()
    basis = Basis(o.basisname, ref_elements)
    nao_ref = basis.nao_for_mol(ref_elements)

    # The GP models hold the system matrix as its lower half; the symmetric-indefinite solver of SA-GPR
    # needs a square.
    mat = HalfMatrix.zeros(nao_ref) if o.is_gpr else np.zeros((nao_ref, nao_ref))

    logger.debug(f'problem dimensionality = {nao_ref}')

    def save_gpr(frac, mat, target_vec, lam, jit):
        """Cholesky-solve one sparse-GP system, then save the factor, the prior scale and the weights.

        Shared by the gpr_DTC and gpr_PITC branches, which hand in the matrix their own equations
        call for: DTC's A = K_TR^T M_T K_TR + lambda K_RR (main.pdf Eq. 21), PITC's Sigma_M. `lam`
        is DTC's lambda, and None for PITC; it selects the model's own prior-scale estimator --
        Eq. 26 for DTC, its counterpart for PITC.

        Args:
            frac (float): Training fraction, formatted into every output path.
            mat (.half_matrix.HalfMatrix): The system matrix.
            target_vec (np.ndarray): The right-hand side.
            lam (float | None): lambda for gpr_DTC, None for gpr_PITC.
            jit (float): Relative jitter robust_cholesky starts from. o.jit for gpr_PITC; 0.0 for
                gpr_DTC, whose jitter is already inside `mat` in SA-GPR's absolute convention.
        """
        L, used_jit = robust_cholesky(mat, jit)
        if used_jit!=jit:
            logger.warning(f'{o.regression_model} system needed relative jitter {used_jit} (bigger than {jit}) to be positive definite')
        x = L.solve(target_vec)
        save_factor(p.cholesky.format(train_frac=frac), L)

        quad, n_ao = np.loadtxt(p.ml_terms.format(train_frac=frac))
        # Always evaluated, even when the config pins sigma_p^2: it costs one inner product on top
        # of the solve, and it is the number the pinned one overrides, so it belongs in the log.
        if lam is None:
            fitted = pitc_lib.fit_prior_scale(quad, target_vec @ x, n_ao)
        else:
            fitted = dtc_lib.fit_prior_scale(quad, target_vec @ x, n_ao, lam)
        if o.fit_sigma_p2 or o.cv_sigma_p2:
            # Saved under `prior_scale = cv` too, though nothing downstream reads it then: it is
            # the training-set estimate the held-out one is to be judged against, and prior_scale.py
            # prints the two side by side.
            logger.info(f'type-II maximum-likelihood prior scale sigma_p^2 = {fitted:.6e} '
                        f'(main.pdf Eq. 26, from {int(n_ao)} training AO coefficients)')
            np.savetxt(p.sigma_p2.format(train_frac=frac), [fitted])
            if o.cv_sigma_p2:
                logger.info('`prior_scale = cv`: the variance will use the held-out calibration of '
                            'Eq. 37 instead -- run prior_scale.py after prediction.py')
        else:
            logger.info(f'using the configured prior scale sigma_p^2 = {o.sigma_p2:.6e} '
                        f'(the type-II maximum-likelihood estimate it overrides is {fitted:.6e})')

        metatensor.save(p.weights.format(train_frac=frac), vector2tmap(ref_elements, basis.llist, x))

    k_MM = metatensor.load(p.kernel_mm)
    idx = basis.sparse_indices(ref_elements)
    if o.regression_model==GPR_PITC:
        for frac in o.fracs:
            target_vec = np.loadtxt(p.target_vec.format(train_frac=frac))
            mat.read_packed(p.gram_mat.format(train_frac=frac), 0.0)
            mat.rect += jittered_kernel(nao_ref, k_MM, idx, basis.nmax, o.jit).rect
            save_gpr(frac, mat, target_vec, lam=None, jit=o.jit)
    else:
        if o.per_channel:
            regress_per_channel(o, p, basis, ref_elements, idx, k_MM, mat)
            return

        for frac in o.fracs:
            target_vec = np.loadtxt(p.target_vec.format(train_frac=frac))
            gram_file = p.gram_mat.format(train_frac=frac)
            reg = (fit_reg(o, p, basis, idx, k_MM, frac, mat, gram_file, target_vec)
                   if o.fit_reg or o.vte_reg else o.reg)
            # gpr_DTC solves the same system as SA-GPR, so the two share this call unchanged --
            # including o.jit as an *absolute* diagonal addition, unlike the relative jitter the GP
            # models use elsewhere.
            fill_matrix(mat, k_MM, gram_file, idx, basis.nmax, o.jit, reg)
            if o.regression_model==GPR_DTC:
                # robust_cholesky starts at 0 and escalates only if the factorization actually
                # fails, so gpr_DTC and SA-GPR solve one and the same matrix.
                save_gpr(frac, mat, target_vec, lam=reg, jit=0.0)
                continue
            weights = spl.solve(mat, target_vec, assume_a='sym', lower=True, overwrite_a=True, overwrite_b=True)
            weights = vector2tmap(ref_elements, basis.llist, weights)
            metatensor.save(p.weights.format(train_frac=frac), weights)


def fit_reg(o, p, basis, idx, k_MM, frac, mat, gram_file, target_vec):
    """Pick eta by marginal likelihood for one training fraction, and persist it.

    Only reachable with `regularisation = fit`, which config_paths.py restricts to gpr_DTC.
    `mat` is loaded with the Gram matrix alone here, because dtc_lib.fit_regularisation has to move
    lambda around on the K_RR term; the caller then rebuilds the system matrix through fill_matrix at
    the fitted lambda,
    so the factorized system is bit-for-bit the one a fixed-eta run would produce.

    K_MM is added block by block from its TensorMap (add_kernel, as fill_matrix does), never held
    dense, so peak memory is that of a fixed-eta run: the lower halves of the system matrix and of one
    Cholesky factor, 2 x 18.4 GiB at tz M1024.

    Args:
        o (SimpleNamespace): Configured options.
        p (SimpleNamespace): Configured paths.
        basis (.functions.Basis): Basis used for AO indexing.
        idx (np.ndarray): Sparse AO start indices per reference and l.
        k_MM (metatensor.TensorMap): Reference-reference kernel.
        frac (float): Training fraction, formatted into every path.
        mat (.half_matrix.HalfMatrix): The (P, P) scratch matrix. Overwritten.
        gram_file (str): Path to the packed Gram-matrix binary file.
        target_vec (np.ndarray): The right-hand side.

    Returns:
        float: The fitted eta.

    Raises:
        RuntimeError: `regularisation = vte` was configured but src/variational_term.py has not
            written the Titsias trace T for this training fraction yet.
    """
    quad, n_ao = np.loadtxt(p.ml_terms.format(train_frac=frac))
    trace_term = None
    if o.vte_reg:
        path = p.variational_term.format(train_frac=frac)
        if not os.path.exists(path):
            msg = (f'{path} does not exist -- `regularisation = vte` needs the Titsias trace T. '
                   'Run src/variational_term.py for this training fraction first.')
            raise RuntimeError(msg)
        trace_term = float(np.loadtxt(path))
    mat.read_packed(gram_file, o.jit)
    bounds = dtc_lib.VTE_BOUNDS if o.vte_reg else dtc_lib.REG_BOUNDS
    reg = dtc_lib.fit_regularisation(mat, lambda m, alpha: add_kernel(m, k_MM, idx, basis.nmax, alpha),
                                     target_vec, quad, n_ao, bounds=bounds, trace_term=trace_term)
    route = 'Titsias variational bound' if o.vte_reg else 'marginal likelihood'
    logger.info(f'fitted regularisation lambda = {reg:.6e} ({route}, {int(n_ao)} training AO coefficients)')
    np.savetxt(p.fitted_reg.format(train_frac=frac), [reg])
    return reg


def regress_per_channel(o, p, basis, ref_elements, idx, k_MM, mat):
    """gpr_DTC with one prior variance per channel (`prior_variance = per_zl | per_zln`).

    The system is A_W = G + sum_c lambda_c K_RR^(c), lambda_c = sigma_rho^2/s_c (Article/
    prior_per_channel.pdf Eq. 7): the Gram matrix and target vector of a global-prior run, with the
    ridge of each K_RR block set per channel. Two routes choose the ridges (its Sec. 9):

    - `regularisation = fit`: maximum likelihood. The global lambda is fitted first, exactly as for
      the global prior, and the per-channel fit starts from it. The maximum-likelihood s_c and
      sigma_rho^2 go to p.channel_prior_ml; under `prior_scale = cv` prior_scale.py then rescales
      them on held-out molecules.
    - a number lambda (with `prior_scale = cv`): the s_c are calibrated on held-out molecules at
      sigma_rho^2 pinned to lambda times the global held-out sigma_p^2, iterated to the fixed point.
      They go straight to p.channel_prior, since nothing downstream changes them.

    Args:
        o (SimpleNamespace): Configured options.
        p (SimpleNamespace): Configured paths.
        basis (.functions.Basis): Basis used for AO indexing.
        ref_elements (np.ndarray[int]): Atomic number of each reference environment.
        idx (np.ndarray): Sparse AO start indices per reference and l.
        k_MM (metatensor.TensorMap): Reference-reference kernel.
        mat (.half_matrix.HalfMatrix): The (P, P) scratch matrix. Overwritten.
    """
    channels = channel_prior.Channels(basis, ref_elements, o.prior_variance)
    kernel = channel_prior.ChannelKernel(k_MM, idx, basis.nmax, channels)
    logger.info(f'prior_variance = {o.prior_variance}: {channels.ngroups} prior variances over '
                f'{len(channels)} (element, l, n) channels')
    for frac in o.fracs:
        target_vec = np.loadtxt(p.target_vec.format(train_frac=frac))
        gram_file = p.gram_mat.format(train_frac=frac)
        quad, n_ao = np.loadtxt(p.ml_terms.format(train_frac=frac))
        if not o.fit_reg:
            heldout_per_channel(o, p, basis, ref_elements, idx, k_MM, kernel, channels, frac, mat,
                                gram_file, target_vec, quad, n_ao)
            continue
        lam0 = fit_reg(o, p, basis, idx, k_MM, frac, mat, gram_file, target_vec)
        fill_matrix_channels(mat, kernel, gram_file, o.jit, np.zeros(len(channels)))
        ridges, summary = channel_prior.fit_channel_ridges(mat, kernel, channels, target_vec, quad, n_ao, lam0)
        fill_matrix_channels(mat, kernel, gram_file, o.jit, ridges)
        _, sigma_rho2 = save_channel_gpr(o, p, basis, ref_elements, frac, mat, target_vec, quad, n_ao)
        off = set(summary['at_ceiling'])
        status = ['ml_off' if channels.group_keys[g] in off else 'ml' for g in channels.group]
        prior = channel_prior.ChannelPrior(keys=channels.keys, s=sigma_rho2/ridges, sigma_rho2=sigma_rho2,
                                           status=status)
        channel_prior.save_channel_prior(p.channel_prior_ml.format(train_frac=frac), channels, prior.s,
                                         sigma_rho2, status)
        channel_prior.log_channel_prior(channels, prior, 'type-II maximum-likelihood prior (Eqs. 12-14)')
        if o.cv_sigma_p2:
            logger.info('`prior_scale = cv`: the variance will use these s_c and sigma_rho^2 rescaled by '
                        'the held-out common scale of Eq. 23 -- run prior_scale.py after prediction.py')


def heldout_per_channel(o, p, basis, ref_elements, idx, k_MM, kernel, channels, frac, mat, gram_file,
                        target_vec, quad, n_ao):
    """Calibrate the s_c on held-out molecules at a pinned noise variance (prior_per_channel.pdf Sec. 6).

    Iteration 0 is the global model at the configured lambda, built exactly as a fixed-lambda run
    builds it. Its held-out residuals give main.pdf Eq. 34, and sigma_rho^2 is pinned at lambda
    times that value, inside the region where the mean does not depend on the ridges. Each further
    iteration solves the moment system of Eq. 22 for the s_c with the residuals of the current mean,
    re-solves A_W at the ridges sigma_rho^2/s_c, and repeats until no s_c moves. Finally the common
    scale of Eq. 23 matches the total held-out error, which the tied channels otherwise break.

    Args:
        o (SimpleNamespace): Configured options.
        p (SimpleNamespace): Configured paths.
        basis (.functions.Basis): Basis used for AO indexing.
        ref_elements (np.ndarray[int]): Atomic number of each reference environment.
        idx (np.ndarray): Sparse AO start indices per reference and l.
        k_MM (metatensor.TensorMap): Reference-reference kernel.
        kernel (.channel_prior.ChannelKernel): K_RR by channel.
        channels (.channel_prior.Channels): Channel bookkeeping.
        frac (float): Training fraction, formatted into every path.
        mat (.half_matrix.HalfMatrix): The (P, P) scratch matrix. Overwritten.
        gram_file (str): Path to the packed Gram-matrix binary file.
        target_vec (np.ndarray): The right-hand side.
        quad (float): (c~_T - c_av)^T M_T (c~_T - c_av), from p.ml_terms.
        n_ao (float): N_T, from p.ml_terms.
    """
    lam = o.reg
    dataset_paths = get_dataset_paths(p, extra=False)
    asemols = ase.io.read(dataset_paths.xyz, ':')
    molecules = validation_molecules(Subset(p.train_test_sets), o.cv_nmol)
    logger.info(f'held-out calibration of the s_c on {len(molecules)} test molecules, lambda = {lam}')
    # Built before `mat` is first written, and with K_RR dropped at once: the static moments need L_RR,
    # every later step only the factor of A_W, so the two are never held together.
    l_mm = jittered_kernel(mat.n, k_MM, idx, basis.nmax, o.jit).cholesky()
    held_out = channel_prior.HeldOutMoments(basis, ref_elements, channels, l_mm, molecules,
                                            [mol.get_atomic_numbers() for mol in asemols],
                                            [mol.get_positions() for mol in asemols],
                                            dataset_paths, o.basisname, p.clean_coefficients)
    del l_mm
    gc.collect()
    av_coefs = tmap2averages(metatensor.load(p.spherical_averages))
    a_mol, n_mol, rho = held_out.a, held_out.n, held_out.rho

    s = partition = sigma_rho2 = ridges = None
    for iteration in range(channel_prior.HELDOUT_MAXITER + 1):
        if ridges is None:
            fill_matrix(mat, k_MM, gram_file, idx, basis.nmax, o.jit, lam)
        else:
            fill_matrix_channels(mat, kernel, gram_file, o.jit, ridges)
        l_factor, used_jit = robust_cholesky(mat, 0.0)
        if used_jit > 0.0:
            logger.warning(f'A_W needed relative jitter {used_jit} to be positive definite')
        x = l_factor.solve(target_vec)
        moments = held_out.evaluate(l_factor, channel_prior.weights_mean(basis, av_coefs, x))
        del l_factor
        gc.collect()
        if sigma_rho2 is None:
            sigma_p2 = channel_prior.global_heldout_scale(moments, rho, n_mol, lam)
            sigma_rho2 = lam*sigma_p2
            logger.info(f'iteration 0 (global prior): main.pdf Eq. 34 gives sigma_p^2 = {sigma_p2:.6e}; '
                        f'sigma_rho^2 pinned at lambda sigma_p^2 = {sigma_rho2:.6e}')
        else:
            prior = channel_prior.ChannelPrior(channels.keys, s, sigma_rho2, [])
            ratio = moments.eps.sum() / channel_prior.predicted_totals(prior, rho, moments, n_mol).sum()
            logger.info(f'iteration {iteration}: observed/predicted held-out error at the current s_c = {ratio:.6f}')
        solution = channel_prior.solve_moment_system(a_mol, moments.e - sigma_rho2*(moments.pi + n_mol),
                                                     n_mol, channels, partition)
        change = np.inf if s is None else float(np.abs(np.log(solution.s/s)).max())
        stable = partition is not None and solution.partition == partition
        s, partition = solution.s, solution.partition
        ridges = sigma_rho2 / s
        ntied = sum(status != 'heldout' for status in channel_prior.partition_status(channels, partition))
        logger.info(f'iteration {iteration}: s_c in [{s.min():.3e}, {s.max():.3e}], {ntied} of {len(channels)} '
                    f'channels tied, ridges in [{ridges.min():.2e}, {ridges.max():.2e}], '
                    f'max |d ln s_c| = {change:.2e}')
        if stable and change < channel_prior.HELDOUT_TOL:
            break
    else:
        logger.warning(f'the held-out fixed point did not converge in {channel_prior.HELDOUT_MAXITER} '
                       f'iterations (last max |d ln s_c| = {change:.2e}); the last s_c are used')

    s, sigma_rho2 = heldout_common_scale(channels, s, sigma_rho2, moments, rho, n_mol)
    fill_matrix_channels(mat, kernel, gram_file, o.jit, ridges)
    save_channel_gpr(o, p, basis, ref_elements, frac, mat, target_vec, quad, n_ao)
    status = channel_prior.partition_status(channels, partition)
    channel_prior.save_channel_prior(p.channel_prior.format(train_frac=frac), channels, s, sigma_rho2, status)
    channel_prior.log_channel_prior(channels, channel_prior.ChannelPrior(channels.keys, s, sigma_rho2, status),
                                    'held-out prior (Eq. 22 at pinned sigma_rho^2)')


def heldout_common_scale(channels, s, sigma_rho2, moments, rho, n_mol):
    """Rescale the held-out s_c and sigma_rho^2 by the common scale of Eq. 23.

    A tied channel's own moment equation is replaced by "take the parent's value", so the fixed
    point no longer matches the total held-out error (property 3 of Eq. 22): measured at dz
    n_R = 256 it over-predicts it 1.7-fold. One common factor on every s_c and on sigma_rho^2 restores
    the total and leaves the ridges -- hence the weights and the mean -- those of the fixed point.

    Args:
        channels (.channel_prior.Channels): Channel bookkeeping.
        s (np.ndarray): (nchannels,) variances of the fixed point.
        sigma_rho2 (float): The pinned noise variance.
        moments (.channel_prior.Moments): At the last iteration.
        rho (np.ndarray): (nmol, nchannels) rho_ic.
        n_mol (np.ndarray): (nmol, nchannels) AO counts.

    Returns:
        tuple[np.ndarray, float]: alpha s and alpha sigma_rho^2.
    """
    prior = channel_prior.ChannelPrior(channels.keys, s, sigma_rho2, [])
    alpha = moments.eps.sum() / channel_prior.predicted_totals(prior, rho, moments, n_mol).sum()
    logger.info(f'common scale of Eq. 23 on the same molecules: alpha = {alpha:.6f}, so sigma_rho^2 = '
                f'{alpha*sigma_rho2:.6e} and every s_c is multiplied by it (the ridges do not change)')
    return alpha*s, alpha*sigma_rho2


def fill_matrix_channels(mat, kernel, gram_file, jitter, ridges):
    """Assemble A_W = G + sum_c lambda_c K_RR^(c), the per-channel counterpart of fill_matrix.

    Args:
        mat (.half_matrix.HalfMatrix): (P, P) matrix, overwritten with A_W.
        kernel (.channel_prior.ChannelKernel): K_RR by channel.
        gram_file (str): Path to packed Gram-matrix binary file.
        jitter (float): Diagonal jitter added after unpacking the Gram matrix, as in fill_matrix.
        ridges (np.ndarray): (nchannels,) lambda_c.
    """
    mat.read_packed(gram_file, jitter)
    kernel.add(mat, ridges)


def save_channel_gpr(o, p, basis, ref_elements, frac, mat, target_vec, quad, n_ao):
    """Factorize A_W, solve for the weights and save both, as save_gpr does for the global prior.

    Args:
        o (SimpleNamespace): Configured options.
        p (SimpleNamespace): Configured paths.
        basis (.functions.Basis): Basis used for AO indexing.
        ref_elements (np.ndarray[int]): Atomic number of each reference environment.
        frac (float): Training fraction, formatted into every path.
        mat (.half_matrix.HalfMatrix): A_W.
        target_vec (np.ndarray): The right-hand side.
        quad (float): (c~_T - c_av)^T M_T (c~_T - c_av), from p.ml_terms.
        n_ao (float): N_T, from p.ml_terms.

    Returns:
        tuple[np.ndarray, float]: The weights, and sigma_rho^2 of Eq. 12 at these ridges (the
        maximum-likelihood common scale; logged on every route).
    """
    l_factor, used_jit = robust_cholesky(mat, 0.0)
    if used_jit > 0.0:
        logger.warning(f'{o.regression_model} system needed relative jitter {used_jit} to be positive definite')
    x = l_factor.solve(target_vec)
    save_factor(p.cholesky.format(train_frac=frac), l_factor)
    # The weights are the plain solve, as in every global-prior cell; Eq. 12 needs t^T A^-1 t more
    # accurately than that solve gives it (channel_prior.refined_quadratic). Eq. 26 at lambda = 1 is
    # Eq. 12, (quad - t^T A^-1 t)/N_T, with the same positivity check.
    _, t_ainv_t = channel_prior.refined_quadratic(l_factor, mat, target_vec)
    del l_factor
    gc.collect()
    sigma_rho2 = dtc_lib.fit_prior_scale(quad, t_ainv_t, n_ao, 1.0)
    logger.info(f'type-II maximum-likelihood noise variance at these ridges sigma_rho^2 = {sigma_rho2:.6e} '
                f'(Eq. 12, from {int(n_ao)} training AO coefficients)')
    metatensor.save(p.weights.format(train_frac=frac), vector2tmap(ref_elements, basis.llist, x))
    return x, sigma_rho2


@jit(nopython=True)
def unravel_tril(mat, data, jitter):
    """Fill a lower-triangular matrix from its vector form and add a constant to the diagonal.

    One should not use `np.tril_indices()` because it creates a huge indices array.

    Args:
        mat (np.ndarray): Updated in place.
        data (np.ndarray): Packed lower-triangular coefficients.
        jitter (float): Diagonal jitter added for numerical stability.
    """
    n = mat.shape[0]
    k = 0
    for j in range(n):
        for i in range(j+1):
            mat[j,i] = data[k]
            k += 1
        mat[j,j] += jitter


def fill_matrix(mat, k_MM, gram_file, idx, nmax, jitter, reg):
    """Assemble the regression matrix from the Gram matrix and add regularization.

    Args:
        mat (.half_matrix.HalfMatrix | np.ndarray): (P, P) matrix, overwritten; of a square, the lower
            triangle is filled.
        k_MM (metatensor.TensorMap): Reference-reference kernel.
        gram_file (str): Path to packed Gram-matrix binary file.
        idx (np.ndarray): Sparse AO start indices per reference and l.
        nmax (dict[int, np.ndarray]): Radial basis sizes indexed by element and l.
        jitter (float): Diagonal jitter added after unpacking the Gram matrix.
        reg (float): Regularization coefficient scaling kernel blocks.
    """
    if isinstance(mat, HalfMatrix):
        mat.read_packed(gram_file, jitter)
    else:
        mat[:] = 0
        data = np.fromfile(gram_file)
        unravel_tril(mat, data, jitter)
        del data
        gc.collect()
    add_kernel(mat, k_MM, idx, nmax, reg)


def add_kernel(mat, k_MM, idx, nmax, scale):
    """Add `scale` times the reference-reference kernel to the lower triangle of `mat`, in place.

    Block by block from the TensorMap, diagonal in n: K_MM is never expanded to a dense matrix.

    Args:
        mat (.half_matrix.HalfMatrix | np.ndarray): Updated in place.
        k_MM (metatensor.TensorMap): Reference-reference kernel.
        idx (np.ndarray): Sparse AO start indices per reference and l.
        nmax (dict[int, np.ndarray]): Radial basis sizes indexed by element and l.
        scale (float): Coefficient on the kernel.
    """
    for (l, q), kblock in k_MM.items():
        msize = 2*l+1
        if isinstance(mat, HalfMatrix):
            pairs = np.asarray(kblock.samples.values)
            lower = pairs[:, 0] >= pairs[:, 1]
            rows, cols = idx[pairs[lower, 0], l], idx[pairs[lower, 1], l]
            values = np.ascontiguousarray(kblock.values[lower, :, :, 0])
            for n in range(nmax[q][l]):
                mat.add_blocks(rows + n*msize, cols + n*msize, values, scale)
            continue
        for iiref12, (iref1, iref2) in enumerate(kblock.samples):
            if iref1<iref2:
                continue
            dk = scale * kblock.values[iiref12,:,:,0]
            for n in range(nmax[q][l]):
                i1 = idx[iref1, l] + n*msize
                i2 = idx[iref2, l] + n*msize
                mat[i1:i1+msize, i2:i2+msize] += dk


def jittered_kernel(n, k_MM, idx, nmax, jit):
    """The reference-reference kernel with its jitter, as gp_common.kmm_cholesky builds it.

    Args:
        n (int): Number of reference coefficients P.
        k_MM (metatensor.TensorMap): Reference-reference kernel.
        idx (np.ndarray): Sparse AO start indices per reference and l.
        nmax (dict[int, np.ndarray]): Radial basis sizes indexed by element and l.
        jit (float): Diagonal jitter relative to the mean diagonal entry of the kernel.

    Returns:
        .half_matrix.HalfMatrix: K_MM + jitter.
    """
    kernel = HalfMatrix.zeros(n)
    add_kernel(kernel, k_MM, idx, nmax, 1.0)
    kernel.rect[kernel.diagonal_indices()] += jit * jitter_scale(kernel)
    return kernel


if __name__=='__main__':
    main()
