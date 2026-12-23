#!/usr/bin/env python3
"""Run the sparse-GP whole-molecule predictive-variance computation for train/test/extrapolation subsets.

Reports one number per molecule, computed a priori without the reference coefficients c0:

    var_relative = Tr(Sigma_c* M) / [(c - c_av)^T M (c - c_av)] * 100

The denominator is the *baselined* density rho - rho_av, not rho itself, to assess the variance
of what the model really learned independently of the baseline.

Both numerator and denominator are metric dependent (here Coulomb).

Beside that table it writes p.var_calibration, the rest of each molecule's predictive law -- the
spectrum and diagonal of M^1/2 Sigma_c* M^1/2 and the diagonal of Sigma_c* -- which calibration.py
needs to test the whole law rather than its mean.
"""

import numpy as np
import pandas as pd
import ase.io
import metatensor
from libs.progress import tqdm
from libs.config import get_settings
from libs.config_utils import GPR_DTC
from libs.functions import Basis, Subset, get_dataset_paths, remove_averages
from libs.gp_common import kmm_cholesky
from libs.half_factor import load_factor
from libs.tmap import tmap2averages
from libs.variance_lib import (compute_molecule_sigma, molecule_variance_trace, compute_coulomb_metric,
                               density_self_repulsion, prior_scale, dtc_lambda,
                               coeff_path_formatter, load_predicted_coeffs,
                               predictive_marginals, save_calibration_marginals)
from libs.channel_prior import load_channel_prior
from libs.timing import StepTimer
from libs.logger_setup import setup_logger

logger = setup_logger(__name__, __file__)


def hyperparameters(o, p, frac):
    """The hyperparameters the covariance of this config is built with, for one training fraction.

    Args:
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        frac (float): Training fraction.

    Returns:
        tuple: sigma_p^2 and lambda (None under a per-channel prior), sigma_rho^2, and the per-channel
        prior (None under the global one).
    """
    if o.per_channel:
        # s_c and sigma_rho^2 replace sigma_p^2 and lambda (Article/prior_per_channel.pdf Eq. 8). The
        # file is regression.py's, except under `regularisation = fit` with `prior_scale = cv`, where
        # prior_scale.py rescales it.
        prior = load_channel_prior(p.channel_prior.format(train_frac=frac),
                                   source='prior_scale.py' if o.fit_reg and o.cv_sigma_p2 else 'regression.py')
        return None, None, prior.sigma_rho2, prior
    sigma_p2 = prior_scale(o, p, frac)
    lam = dtc_lambda(o, p, frac) if o.regression_model==GPR_DTC else None
    # sigma_rho^2/sigma_p^2, which both models have even though only DTC's Eq. 22 shows it:
    # gpr_PITC puts it inside Lambda_i = D_i + eta*M_i^-1 during assembly. Only the var_noise
    # column needs it, the covariance itself being the model's own business.
    noise_ratio = dtc_lambda(o, p, frac)
    return sigma_p2, lam, sigma_p2*noise_ratio, None


def main():  # noqa: D103
    args, o, p = get_settings(return_args=['training', 'extra', 'profile'])

    if not o.is_gpr:
        msg = 'variance.py requires regression_model = gpr_DTC or gpr_PITC in the config (no Cholesky factor exists otherwise)'
        raise RuntimeError(msg)
    timer = StepTimer(enabled=args.profile)

    dataset_paths = get_dataset_paths(p, extra=args.extra)
    ref_elements = pd.read_csv(p.reference_environments)['q'].to_numpy()
    basis = Basis(o.basisname, elements=ref_elements)
    av_coefs = tmap2averages(metatensor.load(p.spherical_averages))
    with timer.step('setup: dense K_MM Cholesky (once)'):
        _, l_mm = kmm_cholesky(basis, ref_elements, metatensor.load(p.kernel_mm), o.jit)
    frac_list = o.fracs[-1:] if args.extra else o.fracs

    # every subset needs real geometry: the Coulomb metric behind Tr(Sigma_c* J) is computed from
    # it rather than loaded, so extrapolation molecules take the same path (see variance_lib).
    asemols = ase.io.read(dataset_paths.xyz, ':')
    atomic_numbers = [mol.get_atomic_numbers() for mol in asemols]
    positions = [mol.get_positions() for mol in asemols]

    if args.extra:
        test_configs = np.arange(len(atomic_numbers))
        subset = 'extra'
    else:
        subsets = Subset(p.train_test_sets)
        subset = 'training' if args.training else 'test'

    nprofiled = 0
    for frac in frac_list:
        with timer.step('setup: load Cholesky factor L (once per fraction)'):
            l_factor = load_factor(p.cholesky.format(train_frac=frac))
        # Per fraction, not once: under `regularisation = fit` / `prior_scale = fit` each
        # fraction has its own value.
        sigma_p2, lam, sigma_rho2, prior = hyperparameters(o, p, frac)

        if not args.extra:
            test_configs = subsets.get_training(frac) if args.training else subsets.get_test()

        logger.debug(f'Number of {subset} molecules = {len(test_configs)}')

        c_fmter = coeff_path_formatter(args, o, p, frac)

        traces, marginals = [], []
        for imol in tqdm(test_configs):
            atoms = atomic_numbers[imol]
            with timer.step('metric: Coulomb integrals (pyscf int2c2e)'):
                metric = compute_coulomb_metric(atoms, positions[imol], o.basisname)
            sigma_star = compute_molecule_sigma(o.regression_model, basis, atoms, imol, ref_elements,
                                                 l_factor, l_mm, dataset_paths.kernel, dataset_paths.power,
                                                 sigma_p2, lam,
                                                 timer=timer, channel_prior=prior)
            with timer.step('trace: Tr(Sigma_c* M)'):
                var_coul = molecule_variance_trace(sigma_star, metric)
            # The trace is the mean of the error's law; calibration.py tests the whole law, which
            # takes the spectrum of M^1/2 Sigma_c* M^1/2 and two diagonals. Both are cheap beside
            # Sigma_c* itself, and only computable here, where Sigma_c* exists.
            with timer.step('calibration: M^1/2 and eig(M^1/2 Sigma_c* M^1/2)'):
                marginals.append(predictive_marginals(sigma_star, metric))
            with timer.step('norm: load predicted coefficients'):
                coeffs = load_predicted_coeffs(c_fmter, o, atoms, imol)
            with timer.step('norm: baselined density self-repulsion'):
                rho_bl_coul = density_self_repulsion(remove_averages(basis.index(atoms), coeffs, av_coefs), metric)
            # var_absolute is kept alongside the normalised column so compute_error.py can compare it
            # against the observed (c - c0)^T M (c - c0) on held-out molecules (the calibration check).
            # var_noise = Tr(M sigma_rho^2 M^-1) = sigma_p^2 lambda n completes that comparison: the
            # observed error is measured against c~, which Eq. 15 says carries the observation noise
            # on top of the latent c_* that Eq. 22 describes. It belongs to the calibration check
            # only, not to var_relative/var_absolute, which report the model's own uncertainty about
            # the density it predicts.
            noise = sigma_rho2*basis.nao_for_mol(atoms)
            traces.append((imol, var_coul/rho_bl_coul * 100.0, var_coul, noise))
        nprofiled += len(test_configs)

        pd.DataFrame(traces, columns=['mol_idx', 'var_relative', 'var_absolute', 'var_noise']).to_csv(
            p.var_trace.format(subset=subset, train_frac=frac), index=False)
        save_calibration_marginals(p.var_calibration.format(subset=subset, train_frac=frac),
                                   test_configs, marginals, sigma_rho2)

    timer.report(f'variance.py: {nprofiled} {subset} molecule(s), '
                 f'P = nao_ref = {basis.nao_for_mol(ref_elements)}', nunits=nprofiled)


if __name__=='__main__':
    main()
