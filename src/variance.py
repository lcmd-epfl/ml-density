#!/usr/bin/env python3
"""Run the sparse-GP whole-molecule predictive-variance computation for train/test/extrapolation subsets.

Reports one number per molecule, computed a priori without the reference coefficients c0:

    var_relative = Tr(Sigma_c* M) / [(c - c_av)^T M (c - c_av)] * 100

The denominator is the *baselined* density rho - rho_av, not rho itself, to assess the variance
of what the model really learned independently of the baseline.

Both numerator and denominator are metric dependent (here Coulomb).
"""

import os
from functools import partial
import numpy as np
import pandas as pd
import ase.io
import metatensor
from libs.progress import tqdm
from qstack import reorder
from libs.config import get_settings
from libs.config_utils import GPR_DTC
from libs.functions import Basis, Subset, get_dataset_paths, make_dummy_mol, remove_averages
from libs.gp_common import kmm_cholesky
from libs.tmap import tmap2averages
from libs.variance_lib import (compute_molecule_sigma, molecule_variance_trace, compute_coulomb_metric,
                               density_self_repulsion, prior_scale, dtc_lambda)
from libs.timing import StepTimer
from libs.logger_setup import setup_logger

logger = setup_logger(__name__, __file__)


def coeff_path_formatter(args, o, p, frac):
    """Build the path formatter for prediction.py's exported coefficient files.

    Args:
        args (argparse.Namespace): Parsed CLI arguments (only .extra is used).
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        frac (float): Training fraction.

    Returns:
        Callable[..., str]: Formatter taking imol= and returning the coefficient file path.
    """
    if args.extra:
        return partial(p.extra_predicted_coeff.format, order=o.output_coeff_order)
    return partial(p.predicted_coeff.format, train_frac=frac, order=o.output_coeff_order)


def load_predicted_coeffs(c_fmter, o, atoms, imol):
    """Load one molecule's predicted density coefficients, in GPR AO order.

    Args:
        c_fmter (Callable[..., str]): Formatter from coeff_path_formatter.
        o (types.SimpleNamespace): Options namespace.
        atoms (np.ndarray[int]): Atomic numbers of the molecule.
        imol (int): Dataset index of the molecule.

    Returns:
        np.ndarray: Density coefficient vector, GPR AO order.

    Raises:
        RuntimeError: If prediction.py has not exported this molecule's coefficients yet.
    """
    path = c_fmter(imol=imol)
    if not os.path.exists(path):
        msg = (f'{path} does not exist -- run prediction.py for this subset first. The '
               'dimensionless var_relative column normalises by int (rho(r) - rho_av(r))^2 dr '
               'of the predicted density, which is what prediction.py exports.')
        raise RuntimeError(msg)
    coeffs = np.loadtxt(path)
    if o.output_coeff_order!='gpr':
        # positions do not affect AO ordering, so a dummy mol is enough to reorder
        mol = make_dummy_mol(atoms, basis=o.basisname, ignore=True)
        coeffs = reorder.reorder_ao(mol, coeffs, dest='gpr', src=o.output_coeff_order)
    return coeffs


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
            l_factor = np.load(p.cholesky.format(train_frac=frac))
        # Per fraction, not once: under `regularisation = fit` / `prior_scale = fit` each
        # fraction has its own value.
        sigma_p2 = prior_scale(o, p, frac)
        lam = dtc_lambda(o, p, frac) if o.regression_model==GPR_DTC else None
        # sigma_rho^2/sigma_p^2, which both models have even though only DTC's Eq. 22 shows it:
        # gpr_PITC puts it inside Lambda_i = D_i + eta*M_i^-1 during assembly. Only the var_noise
        # column needs it, the covariance itself being the model's own business.
        noise_ratio = dtc_lambda(o, p, frac)

        if not args.extra:
            test_configs = subsets.get_training(frac) if args.training else subsets.get_test()

        logger.debug(f'Number of {subset} molecules = {len(test_configs)}')

        c_fmter = coeff_path_formatter(args, o, p, frac)

        traces = []
        for imol in tqdm(test_configs):
            atoms = atomic_numbers[imol]
            with timer.step('metric: Coulomb integrals (pyscf int2c2e)'):
                metric = compute_coulomb_metric(atoms, positions[imol], o.basisname)
            sigma_star = compute_molecule_sigma(o.regression_model, basis, atoms, imol, ref_elements,
                                                 l_factor, l_mm, dataset_paths.kernel, dataset_paths.power,
                                                 sigma_p2, lam,
                                                 timer=timer)
            with timer.step('trace: Tr(Sigma_c* M)'):
                var_coul = molecule_variance_trace(sigma_star, metric)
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
            noise = sigma_p2*noise_ratio*basis.nao_for_mol(atoms)
            traces.append((imol, var_coul/rho_bl_coul * 100.0, var_coul, noise))
        nprofiled += len(test_configs)

        pd.DataFrame(traces, columns=['mol_idx', 'var_relative', 'var_absolute', 'var_noise']).to_csv(
            p.var_trace.format(subset=subset, train_frac=frac), index=False)

    timer.report(f'variance.py: {nprofiled} {subset} molecule(s), '
                 f'P = nao_ref = {basis.nao_for_mol(ref_elements)}', nunits=nprofiled)


if __name__=='__main__':
    main()
