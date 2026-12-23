#!/usr/bin/env python3
"""Calibration curves and reliability diagrams of the GP's predictive law for the density error.

compute_error.py's calibration ratio <eps>/<V> tests the *mean* of the predicted error over the
whole test set. This script draws two figures that resolve it:

  p.calibration_plot  interval-based, following Kuleshov et al. (2018) and Dai et al. (2024),
                      Sec. 4.1.1: each data point's predictive CDF is evaluated at the observed
                      value, and the fraction of those PIT values below p is plotted against p, in
                      the style of that paper's FIG 10. It tests the whole law.
  p.reliability_plot  error-based, following Levi et al. (2022) and Dai et al.'s FIG 9b: the data
                      points are binned by predicted variance and each bin's RMSE is plotted
                      against its root-mean variance (RMV). It tests the predicted variance
                      point by point, which <eps>/<V> = 1 cannot: that holds whenever the bins'
                      errors balance out.
  p.reliability_vshare_plot  the same diagrams over bins that each hold an equal share of the summed
                      predicted variance instead of an equal number of points: where the variance
                      budget is right or wrong, rather than how a typical data point fares. The
                      numbers of points per bin then differ by orders of magnitude.

Under the model (Eqs. 15 + 22, as stated under eq:sigmapcv of main.tex) the residual against the
fitted coefficients is Delta = c~ - mu ~ N(0, Sigma_c* + sigma_rho^2 M^-1). With
G = M^1/2 Sigma_c* M^1/2, its Löwdin coordinates are s = M^1/2 Delta ~ N(0, G + sigma_rho^2 I) -- the
white noise of Eq. 12 -- and |s|^2 = Delta^T M Delta = eps, the density error of eq:abserror. The
three panels are that error at three granularities:

  per molecule            eps_i against its exact law sum_k (g_k + sigma_rho^2) chi^2_1, g_k = eig(G),
                          whose mean Tr(Sigma_c* M) + sigma_rho^2 n is the V that compute_error.py
                          divides by. One point per molecule, one-sided (eps >= 0).
  per Löwdin coefficient  every s_k against N(0, G_kk + sigma_rho^2): eps split coefficient by
                          coefficient, in the orthonormal basis closest to the atom-centred one.
  per raw coefficient     every Delta_k against N(0, (Sigma_c*)_kk + sigma_rho^2 (M^-1)_kk): the
                          original coefficients, whose errors are not pieces of eps.

Both figures have these three panels. In the reliability diagrams a data point's squared error is
eps_i, s_k^2 or Delta_k^2 and its predicted variance the mean of that under the law above: V_i,
G_kk + sigma_rho^2 or (Sigma_c*)_kk + sigma_rho^2 (M^-1)_kk. So the per-molecule RMSE of a bin is the
root-mean-square Coulomb norm of its error densities, in Ha^1/2 like the Löwdin coefficients; the
raw coefficients keep their own units.

How the regime label -- over-confident, under-confident, or mixed for a curve that crosses the
diagonal -- is decided is set out in libs/calibration_lib.py; the numbers behind each label are
logged. So are, per panel, the mean, variance, L-skewness and L-kurtosis of the normal scores
Phi^-1(u), a standard normal under a right law: they separate a wrong scale (the variance) from a
wrong shape (tau_4, also after rescaling each molecule), which the two figures can only show mixed.
Per molecule the scores come from the Imhof PIT (the saddlepoint r* beyond its resolution), per
coefficient they are z = residual / sd.

With --no-noise the same three panels test the law without the noise sigma_rho^2 M^-1, i.e. the law
of the exact coefficients' residual c - mu ~ N(0, Sigma_c*), while the residual is still the one
against the fitted c~: weights g_k, variances G_kk and (Sigma_c*)_kk, V = Tr(Sigma_c* M). It shows how
much of the calibration the noise term carries. Coefficients outside the model's span (variance below
SPAN_RTOL of their molecule's largest, some exactly 0) have a point-mass law without the noise and leave
the two coefficient panels; the log gives their number. Its figures are tagged _nonoise and its summary is
written as <stem>_nonoise.json (not *.summary.json, so the collectors of the base summaries skip it).

Needs variance.py to have been run for the same subset and fraction since it began writing
p.var_calibration. All test molecules are used, including the cv_molecules that `prior_scale = cv`
calibrated sigma_p^2 on, exactly as compute_error.py does.

The predictive mean is read from the cell's own p.predictions TensorMap, plus the per-element
averages -- the mean compute_error.py scores.
"""

from typing import NamedTuple
import numpy as np
import pandas as pd
import ase.io
import metatensor
from qstack.io.metatensor import split, tensormap_to_array
from libs.progress import tqdm
from libs.config import get_settings
from libs.functions import Subset, get_dataset_paths, make_dummy_mol
from libs.tmap import tmap_add
from libs.variance_lib import compute_coulomb_metric, metric_sqrt, load_calibration_marginals
from libs.calibration_lib import (RELIABILITY_BINS, COUNT_BINS, VARIANCE_BINS, GAUSS_L_KURT, gaussian_pit, summarise,
                                  null_area, reliability, weighted_chi2_pit, shape_summary, plot_calibration,
                                  plot_reliability)
from libs.calibration_export import write_summary
from libs.logger_setup import setup_logger

logger = setup_logger(__name__, __file__)

# Relative agreement expected between two routes to the same number: the spectrum's sum against the
# stored Tr(Sigma_c* M), sigma_rho^2 n against the stored var_noise, and |M^1/2 Delta|^2 against
# Delta^T M Delta. M^1/2 is formed through an eigendecomposition of a metric whose condition number
# is ~1e10, which costs about its square root in digits; anything beyond that is a stale or mixed
# file, not roundoff.
CHECK_RTOL = 1e-6
# --no-noise: a coefficient variance below this fraction of its molecule's largest is zero up to roundoff
# (the coefficient lies outside the model's span; some raw ones are exactly 0).
SPAN_RTOL = 1e-12

PANELS = ('Per molecule', 'Per Löwdin coefficient', 'Per raw coefficient')


class MoleculeTerms(NamedTuple):
    """One molecule's density error at the three granularities, under its predictive law."""
    eps: float              # Delta^T M Delta
    eps_var: float          # its variance under the law, 2 sum_k (g_k + sigma_rho^2)^2
    pit: float              # its PIT under the law (Imhof; Phi(r*) in the far tails)
    score: float            # its normal score Phi^-1(pit), from the saddlepoint r* in the far tails
    tail: bool              # whether the score came from the saddlepoint
    lowdin: np.ndarray      # s = M^1/2 Delta
    var_lowdin: np.ndarray  # G_kk + sigma_rho^2
    residual: np.ndarray    # Delta
    var_raw: np.ndarray     # (Sigma_c*)_kk + sigma_rho^2 (M^-1)_kk
    imhof_err: float        # Imhof's error estimate
    warned: bool            # whether Imhof's integrals raised an IntegrationWarning
    deviation: float        # the largest relative deviation among the consistency checks


def relative_deviation(a, b):
    """|a - b| / |b|, the measure every consistency check below is reported in.

    Args:
        a (float): Recomputed value.
        b (float): Reference value; nonzero.

    Returns:
        float: The relative deviation.
    """
    return abs(a - b)/abs(b)


def molecule_terms(o, p, prediction, averages, atoms, positions, imol, marginals, sigma_rho2, trace, *,
                   noise=True):
    """One molecule's density error at the three granularities, with its law and consistency checks.

    Args:
        o (types.SimpleNamespace): Options namespace.
        p (types.SimpleNamespace): Paths namespace.
        prediction (metatensor.TensorMap): The molecule's predicted baselined coefficients, split
            from p.predictions; the averages are added to it in place.
        averages (metatensor.TensorMap): Per-element average coefficients.
        atoms (np.ndarray[int]): Atomic numbers of the molecule.
        positions (np.ndarray): Atomic coordinates, shape (natoms, 3).
        imol (int): Dataset index of the molecule.
        marginals (tuple[np.ndarray, np.ndarray, np.ndarray]): Its (spectrum, var_lowdin, var_coeff),
            from variance.py.
        sigma_rho2 (float): sigma_rho^2 = sigma_p^2 lambda.
        trace (pd.Series): Its row of variance.py's table (var_absolute, var_noise).
        noise (bool): Whether the law includes the noise sigma_rho^2 M^-1 (False: --no-noise). The
            consistency checks use sigma_rho2 either way.

    Returns:
        MoleculeTerms: The error, its pieces and their predicted variances.

    Raises:
        RuntimeError: The stored marginals do not have this molecule's number of AO coefficients.
    """
    spectrum, var_lowdin, var_coeff = marginals
    # The same metric variance.py contracted Sigma_c* with -- pyscf int2c2e, not the stored file.
    metric = compute_coulomb_metric(atoms, positions, o.basisname)
    m_half, minv_diag = metric_sqrt(metric)
    # The mean compute_error.py scores: this cell's own predictions plus the averages.
    tmap_add(prediction, averages)
    mean = tensormap_to_array(make_dummy_mol(atoms, basis=o.basisname, ignore=True), prediction, dest='gpr', fast=True)
    residual = np.load(p.clean_coefficients.format(imol)) - mean
    if residual.size != spectrum.size:
        msg = (f'molecule {imol}: {residual.size} coefficients, but variance.py stored {spectrum.size} -- '
               'the calibration file was written for a different basis or dataset')
        raise RuntimeError(msg)
    lowdin = m_half @ residual
    eps = float(lowdin @ lowdin)
    deviation = max(relative_deviation(spectrum.sum(), trace['var_absolute']),
                    relative_deviation(sigma_rho2*residual.size, trace['var_noise']),
                    relative_deviation(eps, float(residual @ metric @ residual)))
    added = sigma_rho2 if noise else 0.0
    # Without the noise, eigenvalues of G at roundoff level can come out slightly negative: a weight is >= 0.
    weights = spectrum + added if noise else np.clip(spectrum, 0.0, None)
    pit, score, tail, imhof_err, warned = weighted_chi2_pit(eps, weights)
    var_lowdin, var_coeff = var_lowdin + added, var_coeff + added*minv_diag
    if not noise:
        # Without the noise, a coefficient outside the model's span has no variance: its law is a point
        # mass with no PIT, so it leaves the two coefficient panels (it stays in eps).
        on_l, on_c = (v > SPAN_RTOL*v.max() for v in (var_lowdin, var_coeff))
        lowdin, var_lowdin, residual, var_coeff = lowdin[on_l], var_lowdin[on_l], residual[on_c], var_coeff[on_c]
    return MoleculeTerms(eps, 2.0*float(weights @ weights), pit, score, tail, lowdin, var_lowdin,
                         residual, var_coeff, imhof_err, warned, deviation)


def report_reliability(diagrams):
    """Log one set of reliability diagrams: regime, ENCE and the end bins, and the per-bin counts.

    Args:
        diagrams (list[calibration_lib.Reliability]): The three panels, all with the same binning.
    """
    rule = {COUNT_BINS: 'equal-count', VARIANCE_BINS: 'equal-share-of-summed-variance'}[diagrams[0].binning]
    logger.info(f'  reliability (RMSE against RMV over {RELIABILITY_BINS} {rule} bins of predicted variance):')
    for diagram in diagrams:
        logger.info(f'  {diagram.label:<23s} {diagram.regime:<15s}  ENCE {diagram.ence:.4f}   (noise floor '
                    f'{diagram.null_ence:.4f})   RMSE/RMV {diagram.rmse[0]/diagram.rmv[0]:.3f} in the '
                    f'lowest-variance bin, {diagram.rmse[-1]/diagram.rmv[-1]:.3f} in the highest   '
                    f'sum |log(RMSE/RMV)| {diagram.over:.3f} above + {diagram.under:.3f} below')
        if diagram.binning == VARIANCE_BINS:
            logger.info(f'  {"":<23s} RMSE/RMV per bin {" ".join(f"{r:.2f}" for r in diagram.rmse/diagram.rmv)}; '
                        f'points per bin {" ".join(str(c) for c in diagram.counts)}')


def report(subset, frac, curves, diagrams, shapes, eps, predicted, imhof_errs, nwarned, deviation, outputs):
    """Log what the figures show, with the numbers behind each regime label, and the shape statistics.

    Args:
        subset (str): 'test' or 'training'.
        frac (float): Training fraction.
        curves (list[calibration_lib.Curve]): The three calibration-curve panels.
        diagrams (list[calibration_lib.Reliability]): The reliability panels: three per binning, the
            equal-count ones first.
        shapes (list[calibration_lib.Shape]): The three panels' normal-score L-moments.
        eps (np.ndarray): Per-molecule density errors.
        predicted (np.ndarray): Per-molecule V = Tr(Sigma_c* M) + sigma_rho^2 n.
        imhof_errs (np.ndarray): Imhof's per-molecule error estimates.
        nwarned (int): Molecules whose Imhof integral raised an IntegrationWarning.
        deviation (float): Largest relative deviation among the consistency checks.
        outputs (list[str]): The files written.
    """
    logger.info(f'frac = {frac}, {subset} set: {curves[0].n} molecules, {curves[1].n} coefficients')
    logger.info(f'  <eps>/<V> = {eps.mean()/predicted.mean():.4f}   (compute_error.py\'s calibration, '
                'the mean of the per-molecule law)')
    for curve in curves:
        rule = 'one-sided, D = <u> - 1/2' if curve.one_sided else 'two-sided, D = <u^2> - <u> + 1/6'
        logger.info(f'  {curve.label:<23s} {curve.regime:<15s}  area {curve.area:.4f} = {curve.above:.4f} '
                    f'above + {curve.below:.4f} below the diagonal   (noise floor {null_area(curve.n):.4f})   '
                    f'D = {curve.d:+.4f} ({rule})   <u> = {curve.mean_pit:.4f}')
    for start in range(0, len(diagrams), len(PANELS)):
        report_reliability(diagrams[start:start + len(PANELS)])
    logger.info(f'  shape (normal scores Phi^-1(u), the residual over its predicted sd for a coefficient; N(0, 1) '
                f'when the law is right: mean 0, var 1, L-skew 0, L-kurt {GAUSS_L_KURT:.4f}; 95 % intervals over '
                'molecules):')
    for s in shapes:
        within = ('' if np.isnan(s.l_kurt_within) else
                  f'   within molecules {s.l_kurt_within:.3f} [{s.l_kurt_within_ci[0]:.3f}, {s.l_kurt_within_ci[1]:.3f}]')
        clipped = f'   ({s.ntail} beyond Imhof\'s resolution, scored by the saddlepoint r*)' if s.ntail else ''
        logger.info(f'  {s.label:<23s} mean {s.mean:+.3f}  var {s.var:7.3f}  L-skew {s.l_skew:+.3f} '
                    f'[{s.l_skew_ci[0]:+.3f}, {s.l_skew_ci[1]:+.3f}]  L-kurt {s.l_kurt:.3f} '
                    f'[{s.l_kurt_ci[0]:.3f}, {s.l_kurt_ci[1]:.3f}]{within}{clipped}')
    if deviation > CHECK_RTOL:
        logger.warning(f'  consistency: the files disagree by up to {deviation:.2e} relative (tolerance '
                       f'{CHECK_RTOL:.0e}). variance.py\'s table and calibration file, the predictions and the '
                       'metric should all describe the same run -- re-run variance.py.')
    else:
        logger.info(f'  consistency: sum of the spectrum = Tr(Sigma_c* M), sigma_rho^2 n = var_noise and '
                    f'|M^1/2 Delta|^2 = Delta^T M Delta, to {deviation:.1e} relative')
    logger.info(f'  Imhof: largest error estimate {imhof_errs.max():.1e}, {nwarned} integration warning(s)')
    logger.info(f'  wrote {", ".join(outputs)}')


def main():  # noqa: D103
    args, o, p = get_settings(return_args=['training', 'no_noise'])
    noise = not args.no_noise
    tag = '' if noise else '_nonoise'

    def out(pattern, ext, **fmt):
        """An output path, with the _nonoise tag before the extension under --no-noise."""
        path = pattern.format(ext=ext, **fmt)
        return path if noise else f'{path[:-len(ext) - 1]}{tag}.{ext}'
    if not o.is_gpr:
        msg = ('calibration.py tests the predictive law that variance.py computes, so it needs '
               'regression_model = gpr_DTC or gpr_PITC')
        raise RuntimeError(msg)

    asemols = ase.io.read(get_dataset_paths(p, extra=False).xyz, ':')
    atomic_numbers = [mol.get_atomic_numbers() for mol in asemols]
    positions = [mol.get_positions() for mol in asemols]
    subsets = Subset(p.train_test_sets)
    subset = 'training' if args.training else 'test'
    averages = metatensor.load(p.spherical_averages)

    for frac in o.fracs:
        molecules, pred_path = subsets.get_pred_idx(args.training, p.predictions, frac)
        predictions = split(metatensor.load(pred_path))
        marginals, sigma_rho2 = load_calibration_marginals(p.var_calibration.format(subset=subset, train_frac=frac))
        traces = pd.read_csv(p.var_trace.format(subset=subset, train_frac=frac)).set_index('mol_idx')
        missing = [imol for imol in molecules if imol not in marginals]
        if missing:
            msg = (f'{len(missing)} of the {len(molecules)} {subset} molecules (e.g. {missing[0]}) are missing from '
                   f'{p.var_calibration.format(subset=subset, train_frac=frac)} -- re-run variance.py')
            raise RuntimeError(msg)
        terms = [molecule_terms(o, p, prediction, averages, atomic_numbers[imol], positions[imol], imol,
                                marginals[imol], sigma_rho2, traces.loc[imol], noise=noise)
                 for imol, prediction in tqdm(zip(molecules, predictions, strict=True), total=len(molecules))]
        eps = np.array([t.eps for t in terms])
        lowdin, var_lowdin, residual, var_raw = (np.concatenate([getattr(t, key) for t in terms])
                                                 for key in ('lowdin', 'var_lowdin', 'residual', 'var_raw'))
        predicted = (traces.loc[molecules, 'var_absolute'] + (traces.loc[molecules, 'var_noise'] if noise else 0.0)).to_numpy()
        if not noise:
            total = sum(marginals[imol][1].size for imol in molecules)
            logger.info(f'--no-noise: {total - lowdin.size} Löwdin and {total - residual.size} raw coefficients of '
                        f'{total} have no variance without the noise (below {SPAN_RTOL:g} of the largest in their molecule'
                        ') and leave the coefficient panels')

        curves = [summarise(PANELS[0], [t.pit for t in terms], one_sided=True),
                  summarise(PANELS[1], gaussian_pit(lowdin, var_lowdin), one_sided=False),
                  summarise(PANELS[2], gaussian_pit(residual, var_raw), one_sided=False)]
        # A squared N(0, v) residual has variance 2 v^2.
        eps_var = [t.eps_var for t in terms]
        diagrams, diagrams_v = ([reliability(PANELS[0], eps, predicted, eps_var, binning=binning),
                                 reliability(PANELS[1], lowdin**2, var_lowdin, 2.0*var_lowdin**2, binning=binning),
                                 reliability(PANELS[2], residual**2, var_raw, 2.0*var_raw**2, binning=binning)]
                                for binning in (COUNT_BINS, VARIANCE_BINS))
        cell = (f'{o.regression_model}, M = {o.M}, regularisation = {o.reg_tag}, '
                f'prior_scale = {o.sigma_p2 if o.sigma_p2 is not None else "fit"}, '
                + (f'prior_variance = {o.prior_variance}, ' if o.per_channel else '')
                + ('law without the noise sigma_rho^2 M^-1, ' if not noise else '')
                + f'train_frac = {frac}, '
                f'{subset} set ({len(molecules)} molecules); config {args.config}. ')
        outputs = [out(p.calibration_plot, ext, subset=subset, train_frac=frac) for ext in ('pdf', 'png')]
        plot_calibration(curves, outputs, title=f'Calibration curves, {o.regression_model}',
                         description=cell + '; '.join(f'{c.label}: {c.regime}, area {c.area:.4f}' for c in curves))
        rel_outputs = [out(p.reliability_plot, ext, subset=subset, train_frac=frac) for ext in ('pdf', 'png')]
        plot_reliability(diagrams, rel_outputs, title=f'Reliability diagrams, {o.regression_model}',
                         description=cell + '; '.join(f'{d.label}: {d.regime}, ENCE {d.ence:.4f}' for d in diagrams))
        relv_outputs = [out(p.reliability_vshare_plot, ext, subset=subset, train_frac=frac) for ext in ('pdf', 'png')]
        plot_reliability(diagrams_v, relv_outputs,
                         title=f'Reliability diagrams over bins of equal summed variance, {o.regression_model}',
                         description=cell + '; '.join(f'{d.label}: {d.regime}, ENCE {d.ence:.4f}' for d in diagrams_v))
        # A coefficient's normal score is its residual over the predicted sd exactly (u = Phi(z)), so z
        # is used as it is rather than round-tripped through the PIT and its clipping.
        mol_scores = np.array([t.score for t in terms])
        shapes = [shape_summary(PANELS[0], mol_scores[:, None], ntail=sum(t.tail for t in terms)),
                  shape_summary(PANELS[1], [t.lowdin/np.sqrt(t.var_lowdin) for t in terms]),
                  shape_summary(PANELS[2], [t.residual/np.sqrt(t.var_raw) for t in terms])]
        report(subset, frac, curves, diagrams + diagrams_v, shapes, eps, predicted,
               np.array([t.imhof_err for t in terms]), sum(t.warned for t in terms), max(t.deviation for t in terms),
               outputs + rel_outputs + relv_outputs)
        write_summary(out(p.calibration_plot, 'summary.json' if noise else 'json', subset=subset, train_frac=frac),
                      o, args, subset, frac, curves, diagrams, shapes, eps, predicted, diagrams_vshare=diagrams_v)


if __name__=='__main__':
    main()
