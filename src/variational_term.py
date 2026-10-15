#!/usr/bin/env python3
"""Accumulate the Titsias trace T = Tr(M_T (K_TT - Q_TT)) over the training set.

This is the one quantity the variational bound needs that main.pdf Eq. 23 does not. Eq. 20 deletes
K_TT - Q_TT from the marginal likelihood; the bound of Titsias (2009) keeps it as a penalty on the
noise, and with the observation model of Eq. 15, Sigma_n = sigma_rho^2 M_T^-1, that penalty is

    -2F = -2 log p(c~_T | lambda, sigma_p^2) + T / lambda,   T = Tr(M_T (K_TT - Q_TT)),

because sigma_p^2 Tr(M_T(K_TT-Q_TT)) / sigma_rho^2 = T/lambda by Eq. 17.

Two properties make this worth precomputing. T carries no lambda, so a whole lambda scan costs one
evaluation of it; and it carries no sigma_p^2, so the closed form of Eq. 26 survives untouched and
the bound moves lambda alone. M_T is block diagonal over molecules, so only the diagonal blocks
contribute and T = sum_i Tr(M_i (K_ii - Q_ii)) -- one triangular solve against L_RR per training
molecule, with no metric inverse and no per-molecule Cholesky.

Cost is one triangular solve per training molecule, i.e. about half a variance.py pass over a set of
the same size: measured 0.85 s/molecule at M=128, so roughly half an hour for QM7's 2048. It grows
as O(P^2 n) like everything else here, so at large M prefer --nmol to sample the training set and
scale, which is unbiased because T is a plain sum over molecules.

Run it after kernel_nm.py and before regression.py, for any config with `regularisation = vte`:

    ../src/variational_term.py --config config_fix_M128_dtc_regvte_sp2cv.txt
"""

import numpy as np
import pandas as pd
import ase.io
import metatensor
from qstack.io.metatensor import tensormap_to_array
from libs.progress import tqdm
from libs.config import get_settings
from libs.config_utils import GPR_DTC
from libs.functions import Basis, Subset, get_dataset_paths, make_dummy_mol
from libs.gp_common import kmm_cholesky
from libs.variance_lib import query_kernel_blocks, molecule_variance_trace
from libs.logger_setup import setup_logger

logger = setup_logger(__name__, __file__)


def main():  # noqa: D103
    args, o, p = get_settings(return_args=['nmol'])
    if o.regression_model != GPR_DTC:
        msg = f'the variational bound is written for {GPR_DTC}, config says {o.regression_model}'
        raise RuntimeError(msg)

    dataset_paths = get_dataset_paths(p, extra=False)
    ref_elements = pd.read_csv(p.reference_environments)['q'].to_numpy()
    basis = Basis(o.basisname, elements=ref_elements)
    _, l_mm = kmm_cholesky(basis, ref_elements, metatensor.load(p.kernel_mm), o.jit)
    asemols = ase.io.read(dataset_paths.xyz, ':')
    subsets = Subset(p.train_test_sets)

    for frac in o.fracs:
        train = subsets.get_training(frac)
        sample = train if not args.nmol or args.nmol >= len(train) else train[:args.nmol]
        terms = []
        for imol in tqdm(sample):
            atoms = asemols[imol].get_atomic_numbers()
            mol = make_dummy_mol(atoms, basis=o.basisname, ignore=True)
            metric = tensormap_to_array(mol, metatensor.load(p.metric_matrix.format(imol)),
                                        dest='gpr', fast=True)
            # Only U is needed: Q_ii = U^T U. The second solve query_kernel_blocks does is against
            # the trained Cholesky factor, which does not exist yet when this runs, so L_RR is
            # passed for both and the second result is discarded.
            kself, u, _ = query_kernel_blocks(basis, atoms, imol, ref_elements, l_mm, l_mm,
                                              dataset_paths.kernel, dataset_paths.power)
            terms.append(molecule_variance_trace(kself - u.T @ u, metric))
        terms = np.array(terms)
        total = terms.sum() * (len(train)/len(sample))
        logger.info(f'frac = {frac}: T = {total:.6e} from {len(sample)} of {len(train)} training '
                    f'molecules (mean {terms.mean():.6e} per molecule, '
                    f'spread {terms.min():.3e} .. {terms.max():.3e})')
        if len(sample) < len(train):
            # T is a plain sum over molecules, so a prefix of the (shuffled) training list is an
            # unbiased estimate; the standard error of the scaled total says how much to trust it.
            err = terms.std(ddof=1)/np.sqrt(len(sample))*len(train)
            logger.warning(f'  T is extrapolated from a sample: {total:.6e} +- {err:.2e} '
                           f'({100*err/total:.2f} %)')
        np.savetxt(p.variational_term.format(train_frac=frac), [total])


if __name__=='__main__':
    main()
