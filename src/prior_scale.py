#!/usr/bin/env python3
"""Calibrate the prior variance sigma_p^2 on held-out molecules (main.pdf Sec. IIH, Eq. 37).

Runs between prediction.py and variance.py, and is what `prior_scale = cv` selects. Eq. 26, which
regression.py evaluates, maximizes the *training* marginal likelihood, where sigma_p^2 multiplies
Q_TT alone -- the K_TT - Q_TT residual having been dropped by the Nystrom replacement. That
likelihood identifies sigma_rho^2 = lambda*sigma_p^2 and not sigma_p^2 itself, so the reported error
bar inherits a free 1/lambda. Eq. 37 instead matches the uncertainty the model reports, V(A_*) =
Tr(M Sigma) of Eq. 33, to the error actually observed on molecules the fit never saw.

Every run logs three estimates of the same symbol, so the choice is visible rather than implicit:

  Eq. 37 (used)         sum_i ||rho_i - mu_i||^2_M  /  sum_i [Tr(M_i B_i) + lambda n_i]
  mean of the ratios    the same per molecule, then averaged -- the more efficient estimator if the
                        per-molecule ratios are independent draws of common shape, and its distance
                        from Eq. 37 is a direct measure of how unevenly the error bar sits
  predictive log-lik.   Rasmussen & Williams Sec. 5.4.2, mean of Delta^T (B + lambda M^-1)^-1 Delta
                        over the validation basis functions -- reported for comparison only, because
                        it is dominated by the directions in which K_** - Q_** falls below the noise
                        floor and so reinstates the very 1/lambda degeneracy Eq. 37 removes

Both sparse-GP models are supported: the estimator only needs each model's predictive covariance
evaluated at sigma_p^2 = 1, and gpr_PITC's noise ratio is the same o.reg through
Lambda_i = D_i + eta*M_i^-1.

Under a per-channel prior (`prior_variance = per_zl | per_zln`, Article/prior_per_channel.pdf) there
is no single sigma_p^2 to calibrate. With fitted ridges the held-out molecules fix their common scale
(the note's Eq. 23) and the rescaled s_c and sigma_rho^2 are written to p.channel_prior; with a fixed
`regularisation` regression.py has already calibrated the s_c themselves on these molecules, and this
script only checks the fixed point it reached. See calibrate_per_channel.

The validation molecules are taken from the *test* set, never the training set: a training
molecule's residual is an interpolation residual (measured on the sidechains set: baselined MAE
0.118% on training against 9.20% on test) and would calibrate sigma_p^2 nearly two orders of
magnitude too low. `cv_molecules` should stay well below the test-set size so that the calibration
compute_error.py reports over the whole test set remains a held-out number.
"""

import os
from functools import partial
import numpy as np
import pandas as pd
import ase.io
import metatensor
from qstack.io.metatensor import tensormap_to_array
from libs.progress import tqdm
from libs.config import get_settings
from libs.config_utils import GPR_DTC, GPR_MODELS
from libs.functions import Basis, Subset, get_dataset_paths, make_dummy_mol
from libs.gp_common import kmm_cholesky, calibration_scale, whitened_quadratic_form
from libs.half_matrix import load_factor
from libs import dtc_lib, pitc_lib
from libs.variance_lib import (query_kernel_blocks, molecule_variance_trace, compute_coulomb_metric,
                               dtc_lambda, coeff_path_formatter, load_predicted_coeffs, validation_molecules)
from libs.channel_prior import (Channels, HeldOutMoments, load_channel_prior, save_channel_prior,
                                heldout_channel_shares, predicted_totals)
from libs.timing import StepTimer
from libs.logger_setup import setup_logger

logger = setup_logger(__name__, __file__)

# Relative agreement below which the stored and computed metrics are the same integral. The two are
# built by different code paths (a stored file versus pyscf int2c2e), so roundoff-level equality is
# not expected; anything above this is a convention difference, not noise.
METRIC_RTOL = 1e-8
# How far from 1 the held-out ratio may sit at the fixed point regression.py reached under a
# per-channel prior with a fixed `regularisation` before it is reported: the exported means are the
# text copy of the in-process ones (prediction.py writes 18 digits), so only roundoff separates them.
FIXED_POINT_RTOL = 1e-6


def check_metric_consistency(o, p, atoms, positions, imol):
    """Warn if the stored metric and the computed Coulomb one are not the same matrix.

    Eq. 37 is calibrated against Tr(M B) with M built by pyscf, exactly as variance.py builds it,
    while compute_error.py scores the observed error against the *stored* p.metric_matrix. Those are
    the same integral on a consistent tree (agreement to ~1e-13), and when they are not, no estimate
    of sigma_p^2 can make the reported calibration 1 -- the two sides of the ratio are contracted
    with different matrices. Checked once, on the first validation molecule: a convention mismatch
    is systematic, so one molecule settles it and the check costs one file read.

    A permutation shows up here as matching eigenvalues and diagonal with mismatched off-diagonal
    entries, which is the signature of an AO-ordering declaration (`metric_order`) that does not
    describe the stored files.

    Args:
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        atoms (np.ndarray[int]): Atomic numbers of the molecule.
        positions (np.ndarray): Atomic coordinates, shape (natoms, 3).
        imol (int): Dataset index of the molecule.
    """
    path = p.metric_matrix.format(imol)
    if not os.path.exists(path):
        return
    computed = compute_coulomb_metric(atoms, positions, o.basisname)
    mol = make_dummy_mol(atoms=atoms, basis=o.basisname, ignore=True)
    stored = tensormap_to_array(mol, metatensor.load(path), dest='gpr', fast=True)
    scale = np.abs(computed).max()
    if (dev := np.abs(computed - stored).max()/scale) <= METRIC_RTOL:
        return
    permuted = np.allclose(np.linalg.eigvalsh(computed), np.linalg.eigvalsh(stored),
                           rtol=1e-10, atol=1e-10*scale)
    logger.warning(
        f'molecule {imol}: the stored metric ({path}) differs from the pyscf int2c2e metric by '
        f'{dev:.2e} relative. variance.py contracts Tr(Sigma M) with the computed one and '
        'compute_error.py scores the observed error with the stored one, so its calibration cannot '
        'reach 1 whatever sigma_p^2 is -- the mismatch multiplies straight into it.'
        + (' The two have the same eigenvalues, so the stored file is a *permutation* of the '
           'computed one, which means `metric_order` does not describe the AO ordering of the '
           'input metric files. Check it by reordering one raw input file to pyscf order and '
           'differencing it against mol.intor("int2c2e_sph"); if that is the cause, fixing '
           '`metric_order` requires re-running from preprocess.py, because the training '
           'projections, Gram matrix and target vector were all built with the same permutation.'
           if permuted else ''))


def molecule_terms(o, p, basis, ref_elements, l_factor, l_mm, dataset_paths, c_fmter, atoms,
                   positions, imol, lam, timer):
    """Accumulate one validation molecule's observed and predicted whole-molecule variance.

    Args:
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        basis (.functions.Basis): Basis used for AO indexing.
        ref_elements (np.ndarray[int]): Reference-environment atomic numbers.
        l_factor (.half_matrix.HalfFactor | np.ndarray): Lower Cholesky factor of A, from regression.py.
        l_mm (np.ndarray): Lower Cholesky factor of the jittered K_RR.
        dataset_paths (types.SimpleNamespace): Kernel/power-spectrum paths for this subset.
        c_fmter (Callable[..., str]): Formatter for prediction.py's coefficient files.
        atoms (np.ndarray[int]): Atomic numbers of the molecule.
        positions (np.ndarray): Atomic coordinates, shape (natoms, 3).
        imol (int): Dataset index of the molecule.
        lam (float): lambda, the regularization parameter of Eq. 17.
        timer (.timing.StepTimer): Profiler.

    Returns:
        tuple[float, float, float, int]: The observed ||rho - mu||^2_M, the predicted
        Tr(M B) + lambda n at sigma_p^2 = 1, the predictive-log-likelihood quadratic form
        Delta^T (B + lambda M^-1)^-1 Delta, and the molecule's number of AO coefficients.
    """
    with timer.step('metric: Coulomb integrals (pyscf int2c2e)'):
        metric = compute_coulomb_metric(atoms, positions, o.basisname)
    kself, u, v = query_kernel_blocks(basis, atoms, imol, ref_elements, l_factor, l_mm,
                                      dataset_paths.kernel, dataset_paths.power, timer)
    with timer.step('sigma: assemble the predictive bracket at sigma_p^2 = 1'):
        # Each model's own equation, evaluated at unit prior scale so that Eq. 37 can solve for it.
        cov = (dtc_lib.predictive_covariance(kself, u, v, 1.0, lam) if o.regression_model == GPR_DTC
               else pitc_lib.predictive_covariance(kself, u, v, 1.0))
    with timer.step('residual: load mu and the reference coefficients'):
        residual = load_predicted_coeffs(c_fmter, o, atoms, imol) - np.load(p.clean_coefficients.format(imol))
    with timer.step('calibration: observed and predicted variance'):
        observed = float(residual @ metric @ residual)
        # lambda*n is Tr(M sigma_rho^2 M^-1)/sigma_p^2: the observation noise Eq. 15 puts on the
        # validation molecule's own fitted coefficients, which the residual carries but Eq. 22 --
        # the covariance of the latent c_*, not of c~_* -- does not.
        predicted = molecule_variance_trace(cov, metric) + lam*len(residual)
    with timer.step('calibration: predictive log-likelihood quadratic form'):
        try:
            quad = whitened_quadratic_form(cov, residual, metric, lam)
        except np.linalg.LinAlgError:
            # Only the diagnostic needs the metric Cholesky; Eq. 37 does not. A metric that is not
            # numerically positive definite must not take the calibration down with it.
            logger.warning(f'molecule {imol}: the metric is not numerically positive definite, so '
                           'the predictive-log-likelihood diagnostic is skipped for it (Eq. 37 is '
                           'unaffected)')
            quad = np.nan
    return observed, predicted, quad, len(residual)


def report(frac, sigma_p2, observed, predicted, quads, naos, ml_path, *, used):
    """Log the three estimates of sigma_p^2 side by side, with the training-set one for reference.

    Args:
        frac (float): Training fraction.
        sigma_p2 (float): The Eq. 37 estimate.
        observed (np.ndarray): Per-molecule observed ||rho - mu||^2_M.
        predicted (np.ndarray): Per-molecule Tr(M B) + lambda n.
        quads (np.ndarray): Per-molecule Delta^T (B + lambda M^-1)^-1 Delta.
        naos (np.ndarray[int]): Per-molecule AO counts.
        ml_path (str): Formatted path to regression.py's Eq. 26 estimate, logged when it exists.
        used (bool): Whether variance.py will actually read this estimate, i.e. `prior_scale = cv`.
    """
    ratios = observed/predicted
    logger.info(f'frac = {frac}: sigma_p^2 calibrated on {len(observed)} test molecules '
                f'({naos.sum()} AO coefficients)')
    logger.info(f'  Eq. 37, ratio of the sums    sigma_p^2 = {sigma_p2:.6e}   '
                f'<- {"written, and used by variance.py" if used else "written but not used"}')
    logger.info(f'  mean of the ratios           sigma_p^2 = {ratios.mean():.6e}')
    usable = np.isfinite(quads)
    skipped = '' if usable.all() else f', {(~usable).sum()} molecule(s) skipped'
    logger.info(f'  predictive log-likelihood    sigma_p^2 = {quads[usable].sum()/naos[usable].sum():.6e}   '
                f'(reported only; see gp_common.whitened_quadratic_form{skipped})')
    try:
        ml = float(np.loadtxt(ml_path))
    except OSError:
        logger.info('  Eq. 26 (training marginal likelihood) not on disk, so not compared')
    else:
        logger.info(f'  Eq. 26, training marg. lik.  sigma_p^2 = {ml:.6e}   '
                    f'(Eq. 37 / Eq. 26 = {sigma_p2/ml:.4g}, so the error bars move by that factor)')
    # Spread of the per-molecule ratios around 1: Eq. 37 fixes the mean, nothing fixes the spread,
    # and a wide one means the *ranking* of molecules by error bar is poor even when the overall
    # scale is right.
    scaled = ratios/sigma_p2
    logger.info(f'  per-molecule observed/predicted at this sigma_p^2: median {np.median(scaled):.3f}, '
                f'min {scaled.min():.3f}, max {scaled.max():.3f}')


def exported_mean(c_fmter, o, imol, atoms, _kmat):
    """The predictive mean prediction.py exported, in the form HeldOutMoments.evaluate asks for.

    Args:
        c_fmter (Callable[..., str]): Formatter from coeff_path_formatter.
        o (types.SimpleNamespace): Options namespace.
        imol (int): Dataset index of the molecule.
        atoms (np.ndarray[int]): Atomic numbers of the molecule.
        _kmat (np.ndarray): K_*R, unused: the mean is read back rather than recomputed, so that the
            calibration scores exactly what compute_error.py will.

    Returns:
        np.ndarray: The predicted coefficients, GPR AO order.
    """
    return load_predicted_coeffs(c_fmter, o, atoms, imol)


def calibrate_per_channel(args, o, p, basis, ref_elements, dataset_paths, atomic_numbers, positions,
                          val_configs, timer):
    """Held-out calibration under a per-channel prior variance (Article/prior_per_channel.pdf Sec. 6).

    Under `regularisation = fit` the ridges are regression.py's maximum-likelihood ones, and the held-out
    molecules fix only the common scale (Eq. 23),

        alpha = sum_i eps_i / sum_i [sum_c s_c rho_ic + sigma_rho^2 (pi_i + N_i)],

    by which every s_c and sigma_rho^2 is multiplied; the mean does not move. It is written to
    p.channel_prior under `prior_scale = cv`, and only reported under `fit`. Under a fixed
    `regularisation` regression.py has already calibrated the s_c on these molecules, so this checks
    the fixed point it reached against prediction.py's exported means: alpha is 1 there (property 3
    of Eq. 22).

    Either way the observed and predicted whitened error are compared per (Z, l), which is where a
    per-channel prior can be right or wrong beyond its overall scale.

    Args:
        args (argparse.Namespace): Parsed CLI arguments.
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        basis (.functions.Basis): Basis used for AO indexing.
        ref_elements (np.ndarray[int]): Reference-environment atomic numbers.
        dataset_paths (types.SimpleNamespace): Kernel/power-spectrum paths for this subset.
        atomic_numbers (list[np.ndarray]): Atomic numbers of every dataset molecule.
        positions (list[np.ndarray]): Coordinates of every dataset molecule.
        val_configs (np.ndarray[int]): Dataset indices of the validation molecules.
        timer (.timing.StepTimer): Profiler.
    """
    channels = Channels(basis, ref_elements, o.prior_variance)
    with timer.step('setup: dense K_MM Cholesky (once)'):
        l_mm = kmm_cholesky(basis, ref_elements, metatensor.load(p.kernel_mm), o.jit)[1]
    held_out = HeldOutMoments(basis, ref_elements, channels, l_mm, val_configs, atomic_numbers, positions,
                              dataset_paths, o.basisname, p.clean_coefficients, timer)
    del l_mm
    a_mol, n_mol, rho = held_out.a, held_out.n, held_out.rho

    for frac in o.fracs:
        source = (p.channel_prior_ml if o.fit_reg else p.channel_prior).format(train_frac=frac)
        prior = load_channel_prior(source, source='regression.py')
        with timer.step('setup: load Cholesky factor L (once per fraction)'):
            l_factor = load_factor(p.cholesky.format(train_frac=frac))
        c_fmter = coeff_path_formatter(args, o, p, frac)
        moments = held_out.evaluate(l_factor, partial(exported_mean, c_fmter, o))
        del l_factor
        predicted = predicted_totals(prior, rho, moments, n_mol)
        alpha = calibration_scale(moments.eps, predicted)
        logger.info(f'frac = {frac}: {len(val_configs)} validation molecules, observed/predicted = {alpha:.6f} '
                    f'at the s_c of {source}')
        if o.fit_reg:
            scaled = prior._replace(s=alpha*prior.s, sigma_rho2=alpha*prior.sigma_rho2)
            logger.info(f'  common scale of Eq. 23: alpha = {alpha:.6e}, so sigma_rho^2 = {scaled.sigma_rho2:.6e} '
                        + ('<- written, and used by variance.py' if o.cv_sigma_p2 else
                           '(reported only: `prior_scale = fit` keeps the maximum-likelihood scale)'))
            if o.cv_sigma_p2:
                prior = scaled
                predicted = alpha*predicted
                save_channel_prior(p.channel_prior.format(train_frac=frac), channels, prior.s,
                                   prior.sigma_rho2, prior.status)
        elif abs(alpha - 1.0) > FIXED_POINT_RTOL:
            logger.warning(f'  regression.py calibrated these s_c on the same molecules, so the ratio should '
                           f'be 1 (Eq. 22, property 3); {alpha:.6f} means the fixed point was not reached or '
                           'prediction.py was not re-run after regression.py')
        ratios = moments.eps/predicted
        logger.info(f'  per-molecule observed/predicted: median {np.median(ratios):.3f}, '
                    f'min {ratios.min():.3f}, max {ratios.max():.3f}')
        shares = heldout_channel_shares(channels, prior, a_mol, moments, n_mol)
        logger.info('  whitened error per (Z, l), summed over the validation molecules (note Eq. 21):')
        logger.info(f'    {"(Z,l)":6s} {"share":>7s} {"observed":>13s} {"predicted":>13s} {"obs/pred":>9s}')
        for zl, row in shares.iterrows():
            logger.info(f'    {zl:6s} {row["share"]:7.3f} {row["observed"]:13.6e} {row["predicted"]:13.6e} '
                        f'{row["ratio"]:9.3f}')

    timer.report(f'prior_scale.py: {len(o.fracs)*len(val_configs)} validation molecule(s), '
                 f'P = nao_ref = {basis.nao_for_mol(ref_elements)}', nunits=len(o.fracs)*len(val_configs))


def main():  # noqa: D103
    args, o, p = get_settings(return_args=['profile', 'nmol'])

    if o.regression_model not in GPR_MODELS:
        msg = (f'prior_scale.py calibrates a predictive variance, so it needs one of {GPR_MODELS} '
               f'(config has regression_model = {o.regression_model}).')
        raise RuntimeError(msg)
    if not o.cv_sigma_p2:
        # INFO, not a warning: the DTC pipeline runs this step unconditionally so that the two
        # estimates are always in the log, and under any other `prior_scale` that is all it is for.
        logger.info('`prior_scale` is not `cv` in this config, so variance.py will keep using the '
                    'value that setting selects; what follows is reported for comparison, and the '
                    'file written here is ignored.')
    timer = StepTimer(enabled=args.profile)

    dataset_paths = get_dataset_paths(p, extra=False)
    ref_elements = pd.read_csv(p.reference_environments)['q'].to_numpy()
    basis = Basis(o.basisname, elements=ref_elements)

    asemols = ase.io.read(dataset_paths.xyz, ':')
    atomic_numbers = [mol.get_atomic_numbers() for mol in asemols]
    positions = [mol.get_positions() for mol in asemols]

    subsets = Subset(p.train_test_sets)
    nmol = o.cv_nmol if args.nmol is None else args.nmol
    val_configs = validation_molecules(subsets, nmol)
    logger.info(f'calibrating on {len(val_configs)} of {len(subsets.test)} test molecules')
    check_metric_consistency(o, p, atomic_numbers[val_configs[0]], positions[val_configs[0]],
                             val_configs[0])
    if o.per_channel:
        calibrate_per_channel(args, o, p, basis, ref_elements, dataset_paths, atomic_numbers, positions,
                              val_configs, timer)
        return
    with timer.step('setup: dense K_MM Cholesky (once)'):
        _, l_mm = kmm_cholesky(basis, ref_elements, metatensor.load(p.kernel_mm), o.jit)

    nprofiled = 0
    for frac in o.fracs:
        with timer.step('setup: load Cholesky factor L (once per fraction)'):
            l_factor = load_factor(p.cholesky.format(train_frac=frac))
        # sigma_rho^2/sigma_p^2 either way: DTC carries it explicitly in Eq. 22, gpr_PITC hides it
        # in Lambda_i = D_i + eta*M_i^-1, but it is the same ratio and the same o.reg. dtc_lambda
        # returns o.reg whenever the fit is off, which for gpr_PITC it always is.
        lam = dtc_lambda(o, p, frac)
        c_fmter = coeff_path_formatter(args, o, p, frac)

        terms = [molecule_terms(o, p, basis, ref_elements, l_factor, l_mm, dataset_paths, c_fmter,
                                atomic_numbers[imol], positions[imol], imol, lam, timer)
                 for imol in tqdm(val_configs)]
        observed, predicted, quads, naos = (np.array(col) for col in zip(*terms, strict=True))
        nprofiled += len(val_configs)

        sigma_p2 = calibration_scale(observed, predicted)
        report(frac, sigma_p2, observed, predicted, quads, naos,
               p.sigma_p2.format(train_frac=frac), used=o.cv_sigma_p2)
        np.savetxt(p.sigma_p2_cv.format(train_frac=frac), [sigma_p2])

    timer.report(f'prior_scale.py: {nprofiled} validation molecule(s), '
                 f'P = nao_ref = {basis.nao_for_mol(ref_elements)}', nunits=nprofiled)


if __name__=='__main__':
    main()
