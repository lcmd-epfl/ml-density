#!/usr/bin/env python3
"""Compute prediction errors and electron number diagnostics."""

import os
import logging
import numpy as np
import pandas as pd
import metatensor
from qstack.io.metatensor import split, tensormap_to_array
from qstack.fields.moments import r2_c as rho_moments
from libs.config import get_settings
from libs.functions import moldata_read, make_dummy_mol, Subset
from libs.tmap import tmap_add
from libs.logger_setup import setup_logger

logger = setup_logger(__name__, __file__)


def correct_number_of_electrons(c, metric, q, N):
    """Project coefficients onto the subspace with the constrained electron number.

    Args:
        c (np.ndarray[float]): Input coefficient vector.
        metric (np.ndarray[float]): Metric matrix.
        q (np.ndarray[float]): Number of electrons in each AO.
        N (int | float): Target number of electrons.

    Returns:
        np.ndarray: Corrected coefficient vector with q @ c equal to N.
    """
    metric_inv_q = np.linalg.solve(metric, q)
    return c + metric_inv_q * (N - c@q)/(q@metric_inv_q)


def get_number_of_electrons(use_charges, atomic_numbers, df):
    """Compute the target number of electrons for each molecule.

    Args:
        use_charges (str | None): Mode controlling which dataset column is used (None, "charge", or "N").
        atomic_numbers (list[np.ndarray]): Atomic numbers for each molecule.
        df (pd.DataFrame): Dataset containing charge/electron-count columns.

    Returns:
        np.ndarray: Per-molecule electron counts used for evaluation.
    """
    if use_charges in {None, 'charge'}:
        nuc_charges = np.array([sum(atoms) for atoms in atomic_numbers])
        if use_charges is None:
            return nuc_charges
    inp = df[use_charges].to_numpy()
    if use_charges=='N':
        return inp
    return nuc_charges - inp  # use_charges=='charge'


class Error:
    """Prediction errors."""
    fields = ('abs', 'rel', 'rel_bl', 'rel_bl_N', 'N', 'N_rel')

    def __init__(self):
        """Initialize an Error instance with 0."""
        for key in self.fields:
            setattr(self, key, 0.0)

    def __repr__(self):
        return self.__class__.__qualname__+'('+', '.join(f'{key}={getattr(self, key)}' for key in self.fields)+')'

    def __iadd__(self, other):
        if isinstance(other, self.__class__):
            for key in self.fields:
                setattr(self, key, getattr(self, key) + getattr(other, key))
            return self
        return NotImplemented

    def __itruediv__(self, other):
        if isinstance(other, (int, float)):
            for key in self.fields:
                setattr(self, key, getattr(self, key)/other)
            return self
        return NotImplemented


def table_legend(use_charges, *, has_variance):
    """Build the legend explaining the columns of the printed error table.

    Args:
        use_charges (str | None): Mode controlling which dataset column is used (None, "charge", or "N").
        has_variance (bool): Whether predicted-variance columns were printed for at least one fraction.

    Returns:
        str: Legend text; the variance lines are included only when relevant.
    """
    return '\n'.join([
        '',
        'TABLE LEGEND',
        'mol # i (j) : molecule i within this test set (dataset index j)',
        'baselined   : (c - c0)^T M (c - c0) / (c0 - c_av)^T M (c0 - c_av) * 100',
        'relative    : (c - c0)^T M (c - c0) / c0^T M c0 * 100',
        'absolute    : (c - c0)^T M (c - c0)',
        *(['pred var    : Tr(Sigma_c* M) / (c - c_av)^T M (c - c_av) * 100'] if has_variance else []),
        'nel_pred    : predicted number of electrons, q^T c',
        'nel_ref     : reference number of electrons, q^T c0',
        'ΔN          : nel_pred - nel_ref for this molecule',
        'ΔN/N        : ΔN relative to the reference electron count, ΔN / nel_ref',
        'corr N      : baselined relative error after projecting the prediction onto q^T c = N,',
        '              where N is the target electron count (see the note below).',
        'MAE         : mean of the above over all molecules in the fraction',
        'MAX         : max of the above over all molecules in the fraction',
        'frac        : fraction of the training set actually used to fit the model being evaluated',
        *(['correlation : Pearson correlation, over the fraction\'s molecules, between the observed "absolute"',
           '              error and the predicted Tr(Sigma_c* M) + sigma_rho^2 n. Both absolute, on purpose:',
           '              see the note below.',
           'ceiling     : the largest correlation a perfectly calibrated model could reach on this test set',
           'spearman    : rank correlation of the same two quantities',
           'calibration : mean[(c - c0)^T M (c - c0)] / mean[Tr(Sigma_c* M) + sigma_rho^2 n]'] if has_variance else []),
        'where',
        'c    = predicted coefficients',
        'c0   = reference (ab initio) coefficients',
        'c_av = per-element average coefficients, subtracted before training and added back at prediction time',
        'M    = Metric used. Currently it is the 2-center Coulomb (RI) metric, int int phi_i(r) phi_j(r\')/|r-r\'| dr dr\' based on '
        'Briling, K. R., Fabrizio, A. & Corminboeuf, C. Impact of quantum-chemical metrics on the machine learning prediction of electron density. J. Chem. Phys. 155, 024107 (2021).',
        'q    = number of electrons per atomic orbital',
        '',
        'Notes:',
        'The baselined error isolates the ML-predicted part (c - c_av) from the trivial part (c_av),',
        'making it the most meaningful measure of model error.',
        *(['',
           'Calibration is a diagnostic of the model\'s uncertainty quantification: 1.0 is perfect, < 1 means the model',
           'reports more uncertainty than it needs, > 1 that it reports too little.',
           'Its denominator is the predicted variance of the *observed* coefficients c0, so it carries the',
           'observation noise sigma_rho^2 n = sigma_p^2 lambda n on top of Tr(Sigma_c* M). How much it adds follows',
           'lambda: negligible at lambda = 1e-6, but at the lambda a marginal-likelihood or variational fit selects it',
           'can exceed the trace several times over, and calibration ~ 1 is then carried by a term that does nothing',
           'but count basis functions. Setting prior_scale = cv drives this number to 1 on the calibration molecules',
           'by construction; away from them it stays a genuine held-out diagnostic.',
           '',
           'The correlation is computed on the absolute error and variance rather than on the printed "baselined" and',
           '"pred var" columns, which divide by almost the same per-molecule norm -- the reference',
           '(c0 - c_av)^T M (c0 - c_av) against the predicted (c - c_av)^T M (c - c_av). Those two denominators agree',
           'to better than 1% in correlation, so correlating one ratio against the other credits the model for a',
           'divisor the two share and can lift the number several-fold above what the uncertainties actually earn.',
           '',
           'Read the correlation against the ceiling printed beside it, never against 1. The observed error is a',
           'quadratic form in a Gaussian, so it scatters about the predicted variance as a weighted chi-square even',
           'when Sigma_c* is exact; that scatter, together with how little Tr(Sigma_c* M) varies across a homogeneous',
           'test set, caps the attainable correlation at a few tenths. correlation ~ ceiling means the uncertainties',
           'are as informative as this test set permits; correlation << ceiling, and a fortiori a negative one, means',
           'they are not. The reliability table is the sharper test: averaging within a bin cancels the chi-square',
           'scatter, so a ratio drifting monotonically across bins is systematic miscalibration and not noise.'] if has_variance else []),
        '',
        ])


def load_variances(o, p, training, frac):
    """Load per-molecule whole-molecule predictive variance produced by variance.py, if available.

    Args:
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        training (bool): Whether the training or test subset is being reported (matches variance.py's --training).
        frac (float): Training fraction.

    Returns:
        tuple[dict[int, float] | None, dict[int, float] | None]: Mappings from dataset molecule index
        to (a) the dimensionless predicted variance relative to the baselined density, as a
        percentage, and (b) the predicted variance of the *observed* coefficients in Hartree, used
        for the calibration check: Tr(Sigma_c* M) plus the var_noise column, which is the
        sigma_rho^2 M^-1 of main.pdf Eq. 15 contracted with the same metric. Both are None if the
        regression model is not a GP or variance.py hasn't been run yet for this subset/fraction;
        the second alone is None for CSVs written before var_absolute was recorded. var_noise is
        taken as zero when absent, i.e. for CSVs predating the column; variance.py writes it for
        both GP models, gpr_PITC carrying the same sigma_rho^2/sigma_p^2 inside its Lambda_i.
    """
    if not o.is_gpr:
        return None, None
    path = p.var_trace.format(subset='training' if training else 'test', train_frac=frac)
    if not os.path.exists(path):
        logger.info(f'regression_model={o.regression_model} but {path} does not exist -- run variance.py to include predicted variance here')
        return None, None
    var_df = pd.read_csv(path)
    relative = dict(zip(var_df['mol_idx'], var_df['var_relative'], strict=True))
    if 'var_absolute' not in var_df.columns:
        return relative, None
    total = var_df['var_absolute'] + var_df.get('var_noise', 0.0)
    return relative, dict(zip(var_df['mol_idx'], total, strict=True))


def evaluate_molecule(o, p, df, atomic_numbers, averages, norms, N_all, pred, imol, itest, npred, pred_var):
    """Compute one molecule's prediction error and format its report line.

    Args:
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        df (pd.DataFrame): Dataset CSV, for the molecule's xyz file name.
        atomic_numbers (list[np.ndarray]): Atomic numbers for each dataset molecule.
        averages (metatensor.TensorMap): Per-element average coefficients.
        norms (np.ndarray): Per-molecule (norm, norm_baselined) pairs.
        N_all (np.ndarray): Per-molecule target electron counts.
        pred (metatensor.TensorMap): This molecule's predicted (baselined) coefficients.
        imol (int): Dataset index of the molecule.
        itest (int): Position of the molecule within the current subset.
        npred (int): Number of molecules in the current subset.
        pred_var (float | None): Predicted whole-molecule variance from variance.py, if available.

    Returns:
        tuple[Error, list[str]]: The molecule's Error, and its formatted column values in table
        order (mol label, baselined, relative, absolute, [pred var], nel_pred, nel_ref, ΔN,
        ΔN/N, corr N, xyz file). Column widths aren't decided here -- that needs every molecule's
        fields first, so it's the caller's job (see format_row).
    """
    atoms  = atomic_numbers[imol]
    N      = N_all[imol]
    mol    = make_dummy_mol(atoms=atoms, basis=o.basisname, charge=sum(atoms)-N, spin=N%2)
    qvec   = rho_moments(mol, rho=None, moments=(0,), per_atom=False)[0]
    metric = tensormap_to_array(mol, metatensor.load(p.metric_matrix.format(imol)), dest='gpr', fast=True)
    c0     = np.load(p.clean_coefficients.format(imol))
    norm, norm_bl = norms[imol]

    tmap_add(pred, averages)
    c = tensormap_to_array(mol, pred, dest='gpr', fast=True)
    dc = c - c0

    error = Error()
    error.abs    = dc @ metric @ dc
    error.rel    = error.abs/norm * 100.0
    error.rel_bl = error.abs/norm_bl * 100.0

    N_c0 = qvec @ c0
    N_pred = qvec @ c
    dN = N_pred - N_c0  # signed, so the printed row reads exactly as nel_pred - nel_ref = ΔN
    error.N = abs(dN)
    error.N_rel = abs(dN)/abs(N_c0) * 100.0
    dcn = correct_number_of_electrons(c, metric, qvec, N) - c0
    error.rel_bl_N = (dcn @ metric @ dcn) / norm_bl * 100.0

    fields = [
        f'mol # {itest:{len(str(npred))}} ({imol:{len(str(len(atomic_numbers)))}}):',
        f'{error.rel_bl:.2e} %',
        f'{error.rel:.2e} %',
        f'{error.abs:.2e}',
        ]
    if pred_var is not None:
        fields.append(f'{pred_var:.2e} %')
    fields += [f'{N_pred:.4f}', f'{N_c0:.4f}', f'{dN:+.4f}', f'{dN/N_c0*100.0:+.2e} %',
               f'{error.rel_bl_N:.2e} %']
    fields.append(p.xyz.format(mol_name=df['id'][imol]))
    return error, fields


def format_row(fields, widths, separators):
    """Center-pad fields to per-column widths and join them with per-gap separators.

    Args:
        fields (list[str]): Formatted field values, in column order.
        widths (list[int]): Column width for every field except the last.
        separators (list[str]): Separator placed after each field except the last (see
            main()'s `gap_after`: normally '   ', but ' - ' and ' = ' around nel_pred/nel_ref/ΔN
            so the row reads as the equation nel_pred - nel_ref = ΔN).

    Returns:
        str: The assembled, aligned row.
    """
    padded = (f'{field:^{width}}' for field, width in zip(fields, widths, strict=True))
    return ''.join(f'{field}{sep}' for field, sep in zip(padded, separators, strict=True))


def summary_line(label, err, headers, widths, separators, *, var_value=None):
    """Format one MAE/MAX-style summary line, aligned to the table columns above it.

    Args:
        label (str): Line label, e.g. 'MAE' or 'MAX'.
        err (Error): Aggregated (mean- or max-reduced) baselined, relative, absolute,
            electron-number (absolute and relative) and electron-number-corrected baselined error.
        headers (list[str]): Table column headers, from main().
        widths (list[int]): Table column widths, from main().
        separators (list[str]): Table column separators, from main().
        var_value (float | None): Aggregated predicted variance to report, if available.

    Returns:
        str: The formatted summary line.
    """
    fields = ['' for _ in headers]
    # - 2 because = should be aligned with :
    fields[0] = f'{label:>{widths[0] - 2}} ='
    fields[headers.index('baselined')] = f'{err.rel_bl:.2e} %'
    fields[headers.index('relative')] = f'{err.rel:.2e} %'
    fields[headers.index('absolute')] = f'{err.abs:.2e}'
    if var_value is not None:
        fields[headers.index('pred var')] = f'{var_value:.2e} %'
    fields[headers.index('ΔN')] = f'{err.N:+.4f}'
    fields[headers.index('ΔN/N')] = f'{err.N_rel:.2e} %'
    fields[headers.index('corr N')] = f'{err.rel_bl_N:.2e} %'
    blanks = [' ' * len(sep) for sep in separators]
    return format_row(fields, widths, blanks).rstrip()


def get_settings_quiet(return_args):
    """Load settings while suppressing get_settings' INFO "Configuration file: ..." log line.

    That line is emitted by config parsing during get_settings, so it can only be silenced around
    the call itself. INFO (and below) is disabled just for this call, keeping this script's stdout
    to the report table alone (it is redirected to a file); WARNING/ERROR still get through, and
    other scripts are unaffected.

    Args:
        return_args (list[str]): Script-specific CLI flags to parse (forwarded to get_settings).

    Returns:
        tuple: (args, options, paths), as returned by get_settings.
    """
    logging.disable(logging.INFO)
    try:
        return get_settings(return_args=return_args)
    finally:
        logging.disable(logging.NOTSET)


def rank_correlation(a, b):
    """Spearman rank correlation, tied ranks averaged.

    Args:
        a (np.ndarray): First quantity.
        b (np.ndarray): Second quantity, paired with a.

    Returns:
        float: The rank correlation.
    """
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def correlation_ceiling(obs_abs, pred_abs):
    """The largest error/variance correlation a perfectly calibrated model could reach here.

    (c - c0)^T M (c - c0) is a quadratic form in a Gaussian, so even an exact Sigma_c* does not
    predict it -- only its mean. In the eigenbasis of Sigma_c*^(1/2) M Sigma_c*^(1/2),

        e = sum_k lambda_k z_k^2,   E[e] = v = Tr(Sigma_c* M) + sigma_rho^2 n,
        Var(e | v) = 2 sum_k lambda_k^2 = 2 v^2 / n_eff,   n_eff = (sum lambda)^2 / sum lambda^2,

    a weighted chi-square about v with n_eff degrees of freedom. Feeding that irreducible scatter
    into the definition of the Pearson coefficient gives

        corr(e, v) = [1 + 2 E[v^2] / (n_eff Var(v))]^(-1/2),

    which collapses when the predicted variances resemble one another (small Var(v)) or the metric
    concentrates the error on few directions (small n_eff). Both hold for the Coulomb metric on a
    chemically homogeneous test set, so the ceiling is usually a few tenths: a correlation of 1 is
    not a target the model could hit however good it were.

    n_eff comes from the observed spread of e/v, whose *squared coefficient of variation* is
    2/n_eff for a calibrated model. The relative spread and not the raw variance, because an
    overall mis-scaling of sigma_p^2 multiplies every e/v by the same factor: taking the variance
    alone would then read a badly calibrated model as having a huge n_eff and report a ceiling of
    1, exactly where the ceiling is least trustworthy. Misspecification still inflates the spread,
    so the estimate errs low -- it lowers the ceiling, flattering the model rather than accusing
    it.

    Args:
        obs_abs (np.ndarray): Per-molecule observed (c - c0)^T M (c - c0).
        pred_abs (np.ndarray): Per-molecule predicted Tr(Sigma_c* M) + sigma_rho^2 n.

    Returns:
        float: The ceiling, or nan when it is undetermined -- no molecules, a non-positive
        predicted variance or mean error, or no spread in the predictions or in their ratio to the
        error (a single molecule lands in the latter).
    """
    if pred_abs.size == 0 or np.any(pred_abs <= 0.0):
        return float('nan')
    var_pred = pred_abs.var()
    ratio = obs_abs/pred_abs
    if var_pred <= 0.0 or ratio.var() <= 0.0 or ratio.mean() <= 0.0:
        return float('nan')
    n_eff = 2.0*ratio.mean()**2/ratio.var()
    return float(1.0/np.sqrt(1.0 + 2.0*np.mean(pred_abs**2)/(n_eff*var_pred)))


MIN_PER_BIN = 5   # fewer than this and a bin mean is chi-square noise rather than a trend
MIN_BINS = 2      # one bin cannot show a drift across the predicted-variance range


def reliability_lines(obs_abs, pred_abs, nbins=5):
    """Bin molecules by predicted variance and compare each bin's mean error against it.

    This is the diagnostic the correlation cannot be: averaging inside a bin cancels the
    chi-square scatter that caps corr(e, v) (see correlation_ceiling), leaving the systematic
    question of whether the molecules the model calls uncertain really are the harder ones. A
    calibrated model gives ratio ~ 1 in every bin; a ratio rising from the low-variance bin to the
    high-variance one means the spread of Sigma_c* is too narrow to span the errors, and one
    falling across the bins means the model is most confident where it is worst.

    Args:
        obs_abs (np.ndarray): Per-molecule observed (c - c0)^T M (c - c0).
        pred_abs (np.ndarray): Per-molecule predicted Tr(Sigma_c* M) + sigma_rho^2 n.
        nbins (int): Requested number of bins, reduced to keep at least MIN_PER_BIN molecules in
            each.

    Returns:
        list[str]: The table's lines, or [] when there are too few molecules to bin meaningfully.
    """
    nbins = min(nbins, len(obs_abs)//MIN_PER_BIN)
    if nbins < MIN_BINS:
        return []
    order = np.argsort(pred_abs)
    lines = ['',
             '   RELIABILITY   (molecules binned by predicted variance; ratio = 1 is perfect)',
             f'   {"bin":>3}  {"n":>4}  {"<predicted>":>12}  {"<observed>":>12}  {"ratio":>6}']
    for ibin, idx in enumerate(np.array_split(order, nbins), start=1):
        pred, obs = pred_abs[idx].mean(), obs_abs[idx].mean()
        lines.append(f'   {ibin:>3}  {len(idx):>4}  {pred:>12.2e}  {obs:>12.2e}  {obs/pred:>6.2f}')
    return lines


def variance_diagnostics(bl_errors, pred_vars, obs_abs, pred_abs, npred):
    """Format the predictive-variance diagnostics appended to the `frac=` line.

    They are computed on the absolute (Hartree) error and variance, not on the printed "baselined"
    and "pred var" columns: those divide by almost the same per-molecule norm -- the reference
    (c0 - c_av)^T M (c0 - c_av) against the predicted (c - c_av)^T M (c - c_av) -- so correlating
    one ratio against the other credits the model for a divisor the two share. Only when
    var_absolute is missing from the CSV (see load_variances) is the relative correlation reported
    instead, labelled as the inflated number it is.

    Args:
        bl_errors (list[float]): Per-molecule baselined errors, empty when no variance is available.
        pred_vars (list[float]): Per-molecule relative predicted variances, paired with bl_errors.
        obs_abs (list[float]): Per-molecule observed (c - c0)^T M (c - c0), empty when var_absolute
            is not in the CSV.
        pred_abs (list[float]): Per-molecule predicted Tr(Sigma_c* M) + sigma_rho^2 n, paired with
            obs_abs.
        npred (int): Number of molecules in this fraction.

    Returns:
        str: The formatted diagnostics, each prefixed by three spaces, or '' when unavailable.
    """
    parts = []
    if pred_abs:
        obs, pred = np.asarray(obs_abs), np.asarray(pred_abs)
        if npred > 1:
            parts += [f'correlation = {np.corrcoef(obs, pred)[0, 1]:.2f}',
                      f'ceiling = {correlation_ceiling(obs, pred):.2f}',
                      f'spearman = {rank_correlation(obs, pred):.2f}']
        parts.append(f'calibration = {obs.mean()/pred.mean():.2e}')
    elif pred_vars and npred > 1:
        corr = np.corrcoef(bl_errors, pred_vars)[0, 1]
        parts.append(f'correlation (relative, inflated) = {corr:.2f}')
    return ''.join(f'   {part}' for part in parts)


def main():  # noqa: D103
    args, o, p = get_settings_quiet(return_args=['training'])

    df = pd.read_csv(p.dataset)
    subsets = Subset(p.train_test_sets)
    averages = metatensor.load(p.spherical_averages)
    atomic_numbers = moldata_read(p.xyzfilename)
    N_all = get_number_of_electrons(o.use_charges, atomic_numbers, df)
    norms = np.load(p.coef_norms)

    any_variance = False
    for frac in o.fracs:
        pred_configs, pred_path = subsets.get_pred_idx(args.training, p.predictions, frac)
        predictions = split(metatensor.load(pred_path))
        npred = len(pred_configs)
        variances, variances_abs = load_variances(o, p, args.training, frac)
        any_variance |= variances is not None

        headers = ['', 'baselined', 'relative', 'absolute']
        if variances is not None:
            headers.append('pred var')
        headers += ['nel pred', 'nel ref', 'ΔN', 'ΔN/N', 'corr N', 'xyz file']

        # nel_pred - nel_ref = ΔN, spelled out with real operators instead of the usual 3-space gap
        gap_after = {'nel pred': '  -  ', 'nel ref': '  =  '}
        separators = [gap_after.get(headers[i], '   ') for i in range(len(headers))]

        total = Error()
        max_error = Error()
        # The relative pair feeds the printed columns; the absolute pair feeds the diagnostics,
        # which must not inherit the denominator "baselined" and "pred var" nearly share.
        bl_errors, pred_vars, rows = [], [], []
        obs_abs, pred_abs = [], []
        for itest, imol in enumerate(pred_configs):
            pred_var = variances[imol] if variances is not None else None
            error, fields = evaluate_molecule(o, p, df, atomic_numbers, averages, norms, N_all,
                                              predictions[itest], imol, itest, npred, pred_var)
            total += error
            for key in Error.fields:
                setattr(max_error, key, max(getattr(max_error, key), getattr(error, key), key=abs))
            if pred_var is not None:
                bl_errors.append(error.rel_bl)
                pred_vars.append(pred_var)
            if variances_abs is not None:
                obs_abs.append(error.abs)
                pred_abs.append(variances_abs[imol])
            rows.append(fields)

        widths = [max(len(headers[i]), max(len(row[i]) for row in rows)) for i in range(len(headers))]
        print(format_row(headers, widths, separators))
        for fields in rows:
            print(format_row(fields, widths, separators))

        total /= npred
        mean_var = np.mean(pred_vars) if variances is not None else None
        max_var = max(pred_vars) if variances is not None else None
        corr_extra = variance_diagnostics(bl_errors, pred_vars, obs_abs, pred_abs, npred)
        print()
        print(summary_line('MAE', total, headers, widths, separators, var_value=mean_var))
        print(summary_line('MAX', max_error, headers, widths, separators, var_value=max_var))
        print(f"frac={frac}", corr_extra)
        for line in reliability_lines(np.asarray(obs_abs), np.asarray(pred_abs)):
            print(line)

    print(table_legend(o.use_charges, has_variance=any_variance), end='')


if __name__=='__main__':
    main()
