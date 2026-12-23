"""Whole-molecule predictive variance for query molecules, for either sparse-GP model.

Only scalar whole-molecule numbers are computed here. The spatially resolved field
sigma[rho(r)] = sqrt(phi(r)^T Sigma_c* phi(r)) is a separate, on-demand computation reserved
for extract_cube.py --std.

The quantity of interest is the predictive variance relative to a metric: V(A*) = Tr(Sigma_c* @ metric)
"""

import os
import logging
from functools import partial
import numpy as np
import scipy.linalg as spl
import metatensor
from qstack import reorder
from libs.kernels_lib import kernel_block_to_dense_rect, kernel_block_to_dense_self, kernel_mm
from libs.tmap import merge_ref_ps
from libs.functions import make_pyscf_mol, make_dummy_mol
from libs.config_utils import GPR_DTC
from libs.half_factor import solve_lower
from libs import dtc_lib, pitc_lib
from libs.timing import StepTimer

logger = logging.getLogger('__main__')


def coeff_path_formatter(args, o, p, frac):
    """Build the path formatter for prediction.py's exported coefficient files.

    Args:
        args (argparse.Namespace): Parsed CLI arguments. Only `.extra` is read, and its absence
            counts as False -- prior_scale.py has no such flag, extrapolation molecules having no
            reference coefficients to calibrate against.
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        frac (float): Training fraction.

    Returns:
        Callable[..., str]: Formatter taking imol= and returning the coefficient file path.
    """
    if getattr(args, 'extra', False):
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
        msg = (f'{path} does not exist -- run prediction.py for this subset first. These are the '
               'predictive means: variance.py normalises by the self-repulsion of the predicted '
               'baselined density, and prior_scale.py measures the residual against them.')
        raise RuntimeError(msg)
    coeffs = np.loadtxt(path)
    if o.output_coeff_order!='gpr':
        # positions do not affect AO ordering, so a dummy mol is enough to reorder
        mol = make_dummy_mol(atoms, basis=o.basisname, ignore=True)
        coeffs = reorder.reorder_ao(mol, coeffs, dest='gpr', src=o.output_coeff_order)
    return coeffs


def validation_molecules(subsets, nmol):
    """Pick the test molecules sigma_p^2 is calibrated on.

    Taken from the front of the stored test list rather than from the sorted one: training_selection
    writes it in shuffled order, so a prefix is a random sample of the test set and the same prefix
    is reproduced by every run of every fraction.

    Args:
        subsets (.functions.Subset): Train/test split.
        nmol (int): How many molecules to take; 0 or more than the test set means all of them.

    Returns:
        np.ndarray[int]: Dataset indices of the validation molecules.
    """
    test = subsets.test
    if nmol <= 0 or nmol >= len(test):
        if nmol > len(test):
            logger.warning(f'cv_molecules = {nmol} exceeds the {len(test)} test molecules available; '
                           'calibrating on all of them. The calibration compute_error.py then '
                           'reports is in-sample and is 1 by construction.')
        return test
    return test[:nmol]


def load_prior_scale(path, *, source):
    """Load a prior variance sigma_p^2 that an earlier stage determined.

    Args:
        path (str): Formatted path to the prior-scale file (p.sigma_p2 or p.sigma_p2_cv).
        source (str): The script that writes it, for the error message.

    Returns:
        float: The stored sigma_p^2.

    Raises:
        RuntimeError: The file does not exist. There is deliberately no fallback: sigma_p^2 is the
            single overall factor on Eq. 22, so substituting a placeholder would not degrade the
            error bars, it would silently rescale every one of them.
    """
    if not os.path.exists(path):
        msg = (f'{path} does not exist -- sigma_p^2 comes from {source} under this config. Re-run '
               'it for this training fraction, or set a fixed `prior_scale` in the config.')
        raise RuntimeError(msg)
    return float(np.loadtxt(path))


def load_fitted_reg(path):
    """Load the lambda that regression.py chose by marginal likelihood (main.pdf Eq. 23).

    Args:
        path (str): Formatted path to the fitted-lambda file (p.fitted_reg).

    Returns:
        float: The fitted lambda.

    Raises:
        RuntimeError: The file does not exist. The configured `regularisation = fit` says the
            number is not known ahead of the fit, and guessing one would mis-scale the second term
            of Eq. 22 by that guess.
    """
    if not os.path.exists(path):
        msg = (f'{path} does not exist -- the config sets `regularisation = fit`, so lambda comes '
               'from regression.py. Re-run it for this training fraction.')
        raise RuntimeError(msg)
    return float(np.loadtxt(path))


def prior_scale(o, p, frac):
    """The prior variance sigma_p^2 to use, by whichever of the three routes the config selected.

    `prior_scale = fit` is main.pdf Eq. 26, written by regression.py; `prior_scale = cv` is Eq. 37,
    written by prior_scale.py once the predictive means exist; a float is taken as given. Only the
    last is known before anything has run, which is why the other two go through a file.

    Args:
        o (SimpleNamespace): Configured options (reads o.fit_sigma_p2, o.cv_sigma_p2, o.sigma_p2).
        p (SimpleNamespace): Configured paths (reads p.sigma_p2, p.sigma_p2_cv).
        frac (float): Training fraction whose model is being evaluated.

    Returns:
        float: sigma_p^2, the overall factor of main.pdf Eq. 22.
    """
    if o.fit_sigma_p2:
        return load_prior_scale(p.sigma_p2.format(train_frac=frac), source='regression.py')
    if o.cv_sigma_p2:
        return load_prior_scale(p.sigma_p2_cv.format(train_frac=frac), source='prior_scale.py')
    return o.sigma_p2


def dtc_lambda(o, p, frac):
    """The regularization parameter lambda to use, whether configured or fitted.

    lambda appears explicitly in DTC's predictive covariance (main.pdf Eq. 22), multiplying the
    K_*R A^-1 K_*R^T term, because A = K_TR^T M_T K_TR + lambda K_RR is what regression.py
    factorized. Under `regularisation = fit` it is whatever the marginal-likelihood fit settled on,
    per training fraction, so it is read back from disk rather than taken from o.reg (None then).

    Args:
        o (SimpleNamespace): Configured options (reads o.fit_reg, o.vte_reg, o.reg).
        p (SimpleNamespace): Configured paths (reads p.fitted_reg).
        frac (float): Training fraction whose model is being evaluated.

    Returns:
        float: lambda, as defined by main.pdf Eq. 17.
    """
    if o.fit_reg or o.vte_reg:
        return load_fitted_reg(p.fitted_reg.format(train_frac=frac))
    return o.reg


def query_kernel_blocks(basis, atoms_star, mol_idx, ref_elem, l_factor, l_mm, path_kern, path_ps, timer=None):
    """Build the three kernel quantities both models' predictive covariances are made of.

    This is the expensive part and it is model-independent: the exact self-kernel K_**, and the two
    triangular solves U = L_RR^-1 K_R* and V = L^-1 K_R* against the two persisted Cholesky factors.
    Which formula they are then combined by is the model's own business -- dtc_lib and pitc_lib each
    hold theirs.

    Args:
        basis (.functions.Basis): Basis used for AO indexing.
        atoms_star (np.ndarray[int]): Atomic numbers of the query molecule.
        mol_idx (int): Dataset index of the query molecule.
        ref_elem (np.ndarray[int]): Reference-environment atomic numbers.
        l_factor (.half_factor.HalfFactor | np.ndarray): Persisted lower Cholesky factor from
            regression.py (nao_ref, nao_ref): of A for gpr_DTC, of Sigma_M for gpr_PITC.
        l_mm (np.ndarray): Lower Cholesky factor of the jittered K_RR, from gp_common.kmm_cholesky.
        path_kern (str): Template path to K_{query,R} kernel files.
        path_ps (str): Template path to the query molecule's own power spectrum.
        timer (.timing.StepTimer | None): Optional profiler; None disables the instrumentation.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: K_** (nao_star, nao_star), U and V, both
        (nao_ref, nao_star).
    """
    timer = timer if timer is not None else StepTimer(enabled=False)
    kmat_star = query_kernel_rect(basis, atoms_star, mol_idx, ref_elem, path_kern, timer)
    kself_star = query_self_kernel(basis, atoms_star, mol_idx, path_ps, timer)

    with timer.step('sigma: triangular solve vs L_MM (Nystrom Q_**)'):
        u = spl.solve_triangular(l_mm, kmat_star.T, lower=True)      # U^T U = Q_**
    with timer.step('sigma: triangular solve vs L (posterior term)'):
        v = solve_lower(l_factor, kmat_star.T)  # V^T V = K_*R (L L^T)^-1 K_R*
    return kself_star, u, v


def query_kernel_rect(basis, atoms_star, mol_idx, ref_elem, path_kern, timer=None):
    """Load a query molecule's kernel against the reference environments, K_*R, dense.

    Args:
        basis (.functions.Basis): Basis used for AO indexing.
        atoms_star (np.ndarray[int]): Atomic numbers of the query molecule.
        mol_idx (int): Dataset index of the query molecule.
        ref_elem (np.ndarray[int]): Reference-environment atomic numbers.
        path_kern (str): Template path to K_{query,R} kernel files.
        timer (.timing.StepTimer | None): Optional profiler; None disables the instrumentation.

    Returns:
        np.ndarray: K_*R, shape (nao_star, nao_ref).
    """
    timer = timer if timer is not None else StepTimer(enabled=False)
    with timer.step('sigma: load K_*M tensormap'):
        k_tmap = metatensor.load(path_kern.format(mol_idx))
    with timer.step('sigma: densify K_*M'):
        return kernel_block_to_dense_rect(basis, atoms_star, ref_elem, k_tmap)


def query_self_kernel(basis, atoms_star, mol_idx, path_ps, timer=None):
    """Build a query molecule's exact self-kernel K_** from its own power spectrum, dense.

    Args:
        basis (.functions.Basis): Basis used for AO indexing.
        atoms_star (np.ndarray[int]): Atomic numbers of the query molecule.
        mol_idx (int): Dataset index of the query molecule.
        path_ps (str): Template path to the query molecule's own power spectrum.
        timer (.timing.StepTimer | None): Optional profiler; None disables the instrumentation.

    Returns:
        np.ndarray: K_**, shape (nao_star, nao_star).
    """
    timer = timer if timer is not None else StepTimer(enabled=False)
    lmax_star = {q: basis.lmax[q] for q in np.unique(atoms_star)}
    idx_star = [(q, mol_idx, iat) for iat, q in enumerate(atoms_star)]
    with timer.step('sigma: read own power spectrum (merge_ref_ps)'):
        power_star = merge_ref_ps(lmax_star, idx_star, path_ps)
    with timer.step('sigma: self-kernel K_** + densify'):
        return kernel_block_to_dense_self(basis, atoms_star, kernel_mm(lmax_star, power_star))


def compute_molecule_sigma(model, basis, atoms_star, mol_idx, ref_elem, l_factor, l_mm, path_kern,
                           path_ps, sigma_p2, lam=None, timer=None, channel_prior=None):
    """Reconstruct one query molecule's dense predictive AO covariance, by the model's own equation.

    Builds the shared kernel blocks and hands them to gpr_DTC's main.pdf Eq. 22 or to gpr_PITC's
    counterpart -- or, under a per-channel prior, to Eq. 8 of Article/prior_per_channel.pdf. The
    hyperparameters are applied here, once, rather than in each caller, so that the scalar trace
    computed by variance.py and the spatial std field computed by extract_cube.py --std stay
    consistently calibrated.

    Args:
        model (str): o.regression_model, one of GPR_DTC / GPR_PITC.
        basis (.functions.Basis): Basis used for AO indexing.
        atoms_star (np.ndarray[int]): Atomic numbers of the query molecule.
        mol_idx (int): Dataset index of the query molecule.
        ref_elem (np.ndarray[int]): Reference-environment atomic numbers.
        l_factor (.half_factor.HalfFactor | np.ndarray): Persisted lower Cholesky factor from
            regression.py.
        l_mm (np.ndarray): Lower Cholesky factor of the jittered K_RR.
        path_kern (str): Template path to K_{query,R} kernel files.
        path_ps (str): Template path to the query molecule's own power spectrum.
        sigma_p2 (float | None): The prior variance, from prior_scale(); None under a per-channel prior.
        lam (float | None): lambda, from dtc_lambda(). Required for gpr_DTC with the global prior,
            unused by gpr_PITC and by a per-channel prior.
        timer (.timing.StepTimer | None): Optional profiler; None disables the instrumentation.
        channel_prior (.channel_prior.ChannelPrior | None): The per-channel s_c and sigma_rho^2, from
            channel_prior.load_channel_prior; None for the global prior.

    Returns:
        np.ndarray: Dense (nao_star, nao_star) predictive covariance matrix, GPR AO order.

    Raises:
        ValueError: gpr_DTC was asked for without a lambda.
    """
    timer = timer if timer is not None else StepTimer(enabled=False)
    kself_star, u, v = query_kernel_blocks(basis, atoms_star, mol_idx, ref_elem, l_factor, l_mm,
                                           path_kern, path_ps, timer)
    with timer.step('sigma: assemble U^T U / V^T V'):
        if channel_prior is not None:
            return dtc_lib.predictive_covariance_channels(kself_star, u, v,
                                                          channel_prior.ao_variances(basis, atoms_star),
                                                          channel_prior.sigma_rho2)
        if model != GPR_DTC:
            return pitc_lib.predictive_covariance(kself_star, u, v, sigma_p2)
        if lam is None:
            msg = 'gpr_DTC needs lambda: Eq. 22 carries it explicitly. Pass dtc_lambda(o, p, frac).'
            raise ValueError(msg)
        return dtc_lib.predictive_covariance(kself_star, u, v, sigma_p2, lam)


def molecule_variance_trace(sigma_star, metric_star):
    """Contract the predictive AO covariance against an AO metric: Tr(Sigma_c* M_A*).

    Both arguments must be in the same AO order -- the trace is invariant under a simultaneous
    permutation of the two, but not under permuting only one.

    Args:
        sigma_star (np.ndarray): Dense (nao_star, nao_star) predictive AO covariance, GPR AO
            order, as returned by compute_molecule_sigma.
        metric_star (np.ndarray): Dense (nao_star, nao_star) AO metric matrix M_A*, GPR AO order.

    Returns:
        float: The contracted scalar, in the units implied by metric_star.
    """
    return float(np.sum(sigma_star * metric_star.T))


# Most negative eigenvalue of M^1/2 Sigma_c* M^1/2, relative to its largest, still taken as roundoff.
# Sigma_c* is positive semidefinite by construction -- Eq. 22's K_** - Q_** because the jitter only
# shrinks Q_**, and its lambda term because it is a Gram matrix -- so anything below this is a defect
# of the covariance rather than noise.
SPECTRUM_RTOL = 1e-8


def metric_sqrt(metric):
    """Symmetric (Löwdin) square root of an AO metric, and the diagonal of its inverse.

    One eigendecomposition M = U diag(m) U^T gives both:

        M^1/2 = U diag(sqrt(m)) U^T,     (M^-1)_kk = sum_j U_kj^2 / m_j.

    M^1/2 maps coefficients onto the symmetrically orthonormalised basis -- the orthonormal set
    closest to the original atom-centred functions, each still labelled by the function it came
    from -- with ||rho||^2_M = c^T M c = |M^1/2 c|^2. In that basis the observation noise
    sigma_rho^2 M^-1 of Eq. 15 becomes sigma_rho^2 I, the white noise of Eq. 12 with one independent
    sigma_rho^2 per coefficient; diag(M^-1) is what the same noise puts on each *original*
    coefficient instead.

    Args:
        metric (np.ndarray): Dense (n, n) symmetric AO metric.

    Returns:
        tuple[np.ndarray, np.ndarray]: M^1/2, shape (n, n), and diag(M^-1), shape (n,), both in the
        AO order of metric.

    Raises:
        numpy.linalg.LinAlgError: The metric is not numerically positive definite, so that neither its
            inverse nor an orthonormalised basis exists.
    """
    m, u = np.linalg.eigh(metric)
    if m[0] <= 0.0:
        msg = (f'the metric is not numerically positive definite (eigenvalues {m[0]:.3e} .. {m[-1]:.3e}), '
               'so it has neither an inverse nor an orthonormalised basis')
        raise np.linalg.LinAlgError(msg)
    return (u*np.sqrt(m)) @ u.T, (u*u) @ (1.0/m)


def predictive_marginals(sigma_star, metric):
    """The pieces of one molecule's predictive law that calibration.py needs beyond Tr(Sigma_c* M).

    With G = M^1/2 Sigma_c* M^1/2, the residual c~ - mu of Eqs. 15 + 22 has Löwdin coordinates
    M^1/2 (c~ - mu) ~ N(0, G + sigma_rho^2 I), so that

        spectrum     eig(G) -- the weights of the error's law, eps = sum_k (g_k + sigma_rho^2) chi^2_1,
                     summing to Tr(Sigma_c* M), i.e. to var_absolute;
        var_lowdin   diag(G) -- the latent variance of each Löwdin coefficient;
        var_coeff    diag(Sigma_c*) -- the latent variance of each original coefficient.

    All three describe the latent c_*, sigma_p^2 included. The observation noise -- sigma_rho^2 per
    Löwdin coefficient, sigma_rho^2 (M^-1)_kk per original one -- stays apart, as var_noise does from
    var_absolute, and calibration.py adds it.

    Args:
        sigma_star (np.ndarray): Dense (n, n) predictive AO covariance, from compute_molecule_sigma.
        metric (np.ndarray): Dense (n, n) AO metric M, in the same AO order; its square root comes
            from metric_sqrt, whose error for a metric that is not positive definite propagates.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: spectrum (ascending), var_lowdin and var_coeff,
        each of shape (n,) and clipped at zero, the clipping being roundoff alone (see
        SPECTRUM_RTOL).
    """
    m_half, _ = metric_sqrt(metric)
    g = m_half @ sigma_star @ m_half
    g = 0.5*(g + g.T)
    spectrum = np.linalg.eigvalsh(g)
    if spectrum[0] < -SPECTRUM_RTOL*spectrum[-1]:
        logger.warning(f'M^1/2 Sigma_c* M^1/2 has an eigenvalue {spectrum[0]:.3e} against a largest '
                       f'{spectrum[-1]:.3e}: Sigma_c* is not positive semidefinite beyond roundoff. The '
                       'negative part is clipped to zero, but the covariance itself is suspect.')
    return (np.clip(spectrum, 0.0, None), np.clip(np.diag(g), 0.0, None),
            np.clip(np.diag(sigma_star), 0.0, None))


CALIBRATION_FIELDS = ('spectrum', 'var_lowdin', 'var_coeff')


def save_calibration_marginals(path, mol_idx, marginals, sigma_rho2):
    """Write one subset's predictive_marginals outputs, for calibration.py.

    Molecules differ in size, so each field is stored concatenated, molecule i occupying the slice
    offsets[i]:offsets[i+1].

    Args:
        path (str): Formatted p.var_calibration.
        mol_idx (Sequence[int]): Dataset indices of the molecules, in the order of marginals.
        marginals (list[tuple[np.ndarray, np.ndarray, np.ndarray]]): Per molecule, the
            (spectrum, var_lowdin, var_coeff) returned by predictive_marginals.
        sigma_rho2 (float): sigma_rho^2 = sigma_p^2 lambda, the observation noise per Löwdin
            coefficient -- the same value variance.py's var_noise column multiplies by n.
    """
    columns = list(zip(*marginals, strict=True)) or [()]*len(CALIBRATION_FIELDS)
    offsets = np.concatenate(([0], np.cumsum([len(spectrum) for spectrum in columns[0]], dtype=int)))
    arrays = {name: np.concatenate(column) if column else np.empty(0)
              for name, column in zip(CALIBRATION_FIELDS, columns, strict=True)}
    np.savez(path, mol_idx=np.asarray(mol_idx, dtype=int), offsets=offsets, sigma_rho2=sigma_rho2, **arrays)


def load_calibration_marginals(path):
    """Read back what save_calibration_marginals wrote.

    Args:
        path (str): Formatted p.var_calibration.

    Returns:
        tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]], float]: For each dataset index,
        its (spectrum, var_lowdin, var_coeff); and sigma_rho^2.

    Raises:
        RuntimeError: The file does not exist, i.e. variance.py has not been run for this subset and
            fraction since it began writing it.
    """
    if not os.path.exists(path):
        msg = (f'{path} does not exist -- re-run variance.py for this subset and fraction. It writes '
               'this file beside the variance table, and the error law calibration.py tests cannot be '
               'rebuilt from the trace alone.')
        raise RuntimeError(msg)
    with np.load(path) as data:
        offsets = data['offsets']
        columns = [data[name] for name in CALIBRATION_FIELDS]
        per_mol = {int(imol): tuple(column[offsets[i]:offsets[i+1]] for column in columns)
                   for i, imol in enumerate(data['mol_idx'])}
        return per_mol, float(data['sigma_rho2'])


def density_self_repulsion(coeffs, metric):
    """Self-repulsion of a fitted density:  c^T J c.

    Args:
        coeffs (np.ndarray): Density-fitting coefficients, GPR AO order.
        metric (np.ndarray): Dense (nao, nao) 2-center Coulomb metric, GPR AO order.

    Returns:
        float: The self-repulsion, in Hartree -- the same units as Tr(Sigma_c* J), so the ratio
        of the two is dimensionless.
    """
    return float(coeffs @ metric @ coeffs)


def compute_coulomb_metric(atoms_star, positions_star, basisname):
    """Compute a query molecule's 2-center Coulomb metric directly via PySCF.

    J depends only on geometry and basis, so it can be evaluated for any molecule -- train, test
    or extrapolated -- without a reference DFT calculation. It is computed rather than loaded from
    p.metric_matrix so that extrapolation molecules, which have no stored metric, take the same
    code path; the stored jmat_* inputs are the same integral to ~1e-13.

    Args:
        atoms_star (np.ndarray[int]): Atomic numbers of the query molecule.
        positions_star (np.ndarray): Atomic coordinates, shape (natoms, 3).
        basisname (str): Basis-set name.

    Returns:
        np.ndarray: The (nao_star, nao_star) Coulomb metric
        J_ij = int int phi_i(r) phi_j(r')/|r-r'| dr dr', in GPR AO order.
    """
    mol = make_pyscf_mol(atoms_star, positions_star, basis=basisname, ignore=True)
    return reorder.reorder_ao(mol, mol.intor('int2c2e_sph'), src='pyscf', dest='gpr')
