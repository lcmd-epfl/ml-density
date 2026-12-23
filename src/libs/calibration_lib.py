"""Interval- and error-based calibration of a predictive law (Dai et al. 2024, Sec. 4.1, FIGs 9-10).

Interval-based (Kuleshov et al. 2018; Dai et al.'s Sec. 4.1.1 and FIG 10):

Each data point i carries a predictive CDF F_i and an observed value y_i. The probability integral
transform u_i = F_i(y_i) is uniform on [0, 1] exactly when the predictive law is right, so the
calibration curve -- the fraction of u_i <= p, plotted against p -- lies on the diagonal (Kuleshov's
Eq. 25), and the area between the two is the miscalibration area of Tran et al. 2020.

Which side of the diagonal means over-confidence depends on whether the observed quantity is signed:

* two-sided -- a signed residual with a law symmetric about zero, as in Dai et al.'s FIG 8. A law
  too narrow throws the u_i to *both* ends, so the curve runs above the diagonal at low p and below
  it at high p. D = int (obs - p)(1 - 2p) dp = <u^2> - <u> + 1/6 > 0 reads over-confident.
* one-sided -- a squared norm such as the density error eps >= 0, whose law is a scale family. A
  law too small moves *every* quantile towards zero, so the u_i pile up near 1 alone and the whole
  curve sits below the diagonal. D = <u> - 1/2 = A_below - A_above > 0 reads over-confident. FIG 8's
  D cannot be used here: it sees that shift only squared, and comes out exactly zero for an
  exponential law that overestimates the error twofold. A curve crossing the diagonal with both
  sides holding a substantial share of the area is reported as MIXED instead: the law is then too
  small for some data points and too large for others, which no single verdict describes.

Error-based (Levi et al. 2022; Dai et al.'s Eqs. 26-27 and FIG 9): a model is calibrated when the
expected squared error at a given predicted variance equals it, E[(y - mu)^2 | sigma^2] = sigma^2.
The data points are sorted by sigma^2 and split into bins, and each bin's root-mean-square error is
plotted against its root-mean variance (RMV), the reliability diagram; ENCE is the mean of
|RMV - RMSE|/RMV over the bins. This tests the predicted *variance* only, not the shape of the law,
and here the direction needs no side rule: RMSE above RMV is over-confidence for a signed residual
and for a norm alike. Bins on both sides of the diagonal, the minority holding at least MIXED_SHARE
of the summed |log(RMSE/RMV)|, again read MIXED.

Shape (L-moments; Hosking 1990): the normal score Phi^-1(u) of every PIT value is a standard normal
when the predictive law is right, whatever that law is -- for a Gaussian marginal it is simply the
residual over its predicted standard deviation; for a molecule's weighted chi^2 law it is taken from
the saddlepoint r* wherever the error lies beyond Imhof's resolution, so no score is ever clipped --
a law far too narrow shows as scores of tens, not as a pile at a cap. Its mean, variance, L-skewness
tau_3 and L-kurtosis tau_4 (0, 1, 0 and 0.1226 for a standard normal) say how the law is wrong: the
mean and variance measure its location and scale, tau_3 and tau_4 its shape. L-moments are linear in
the order
statistics, so unlike the ordinary skewness and kurtosis they are bounded and not dominated by the
few largest errors. Under the model every score is N(0, 1) marginally, so the pooled values are
those of a standard normal whatever the correlations; these only widen the intervals, which is why
the bootstrap resamples molecules. Pooling data points whose predicted variances are off by
different factors inflates tau_4 by itself (a scale mixture of Gaussians is heavy-tailed), so tau_4
is also reported after rescaling each molecule's scores to unit mean square. That within-molecule
value is one-sided evidence: the correlations of a molecule's coefficients under the model pull it
*below* 0.1226 (simulated: 0.08 when three directions carry 96 % of the variance, 0.12 when the
white noise carries 85 %), so a value above 0.1226 is heavier tails than the model can produce,
while one below it says nothing.
"""

import warnings
from typing import NamedTuple
import numpy as np
from scipy import integrate, optimize, special

OVER, UNDER, MIXED = 'Over-confident', 'Under-confident', 'Mixed'

# Smallest share of the miscalibration area that the minority side of the diagonal must hold for a
# one-sided curve to be called MIXED rather than over- or under-confident (and of the summed
# |log(RMSE/RMV)| for a reliability diagram).
MIXED_SHARE = 0.25

# Bins of the reliability diagram, as many as FIG 9's. They hold equal numbers of points rather than
# spanning equal widths of sigma^2, the paper's "for simplicity" choice: the coefficient variances
# span decades, so equal widths would leave all but the first bin nearly empty (FIG 9's last bin
# already holds 3 of its 400 points).
RELIABILITY_BINS = 10
# How the sorted data points are cut into those bins (reliability's `binning`):
#   COUNT_BINS     equal numbers of points, the paper's rule above: every data point weighs the same.
#   VARIANCE_BINS  equal shares of the summed predicted variance: every bin carries 1/nbins of the
#                  variance budget, so the diagram says where that budget is right or wrong. On QM7's
#                  Löwdin coefficients the noise-floor coefficients (~10 % of the points, 0.3 % of the
#                  variance) fill a bin of their own under COUNT_BINS and merge into the first one here,
#                  while the largest-variance tenth of the points spreads over seven bins.
# Equal widths of log sigma^2 were tried and left out: their edges follow the extreme values, and the
# top bins hold a few hundred correlated coefficients of a handful of molecules.
COUNT_BINS, VARIANCE_BINS = 'count', 'variance'

# L-kurtosis of a normal law, 30 arctan(sqrt 2)/pi - 9 (Hosking 1990); its L-skewness is 0.
GAUSS_L_KURT = 30.0*np.arctan(np.sqrt(2.0))/np.pi - 9.0
# Imhof's CDF is good to ~3e-11 absolute (IMHOF_EPSABS), so within TAIL_SWITCH of 0 or 1 its relative
# error grows past ~0.3 % and a molecule's normal score is taken from the saddlepoint r* instead
# (weighted_chi2_pit), which keeps its relative accuracy however far out the tail. There the two
# agree to ~0.02 on scores of 5-6 for a QM7-like spectrum, so the switch is seamless.
TAIL_SWITCH = 1e-8
TAIL_SCORE = float(-special.ndtri(TAIL_SWITCH))   # 5.61
# Relative distance to the mean within which r* is not evaluated (weighted_chi2_pit).
NEAR_MEAN = 1e-3
# Generic PIT values are clipped this far from 0 and 1 by normal_scores, which has no tail formula.
PIT_CLIP = 1e-10
# Bootstrap replicates, resampling molecules, behind the 95 % intervals of the shape statistics. The
# coefficients of one molecule are correlated, so molecules, not coefficients, are the unit.
SHAPE_BOOTSTRAP = 200

# Points of the expected-CDF grid, endpoints included (the paper's step 1).
NGRID = 1001

# Absolute tolerance of each of the three Imhof integrals; the CDF is good to about 3x this over pi.
IMHOF_EPSABS = 1e-10
IMHOF_LIMIT = 10_000   # subintervals, per integral (and per cycle of the Fourier tail)
IMHOF_LIMLST = 200     # cycles of the Fourier tail

# Beyond x = 2 + 4 w_max TAIL_LOG (weights normalised to unit sum) a Chernoff bound puts P(Q > x)
# below exp(-TAIL_LOG), so the CDF is 1 to that accuracy and the integral is not needed.
TAIL_LOG = 30.0

# FIG 10 of Dai et al. (Tran et al. 2020's figure), drawn in seaborn's "deep" palette.
IDEAL_COLOR = '#4C72B0'
FILL_ALPHA = 0.2
# The curve wears its regime's colour. The orange is FIG 10's own. The violet and the neutral were
# chosen with the palette validator against IDEAL_COLOR, which they share every panel with:
# seaborn's violet #8172B3 sits at Delta E 7.2 from it to normal vision and 1.9 to a protanope,
# #7A2E8E at 17.3 and 9.6; the neutral #8C8C8C at 13.8, #4D4D4D at 17.0.
REGIME_COLOR = {OVER: '#DD8452', UNDER: '#7A2E8E', MIXED: '#4D4D4D'}
# The label keeps its regime's hue but must read as text: #DD8452 is only 2.8:1 on white, so the
# over-confident label takes the darker #B0582A (4.9:1). The other two already pass (8.0:1, 8.5:1).
REGIME_TEXT_COLOR = {OVER: '#B0582A', UNDER: '#7A2E8E', MIXED: '#4D4D4D'}

FIG10_RC = {
    'font.size': 10,
    'axes.labelsize': 10.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9.5,
    'axes.linewidth': 0.9,
    'lines.linewidth': 1.6,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'pdf.fonttype': 42,
}


class Curve(NamedTuple):
    """One panel: a calibration curve and the numbers that summarise it."""
    label: str              # legend entry, e.g. 'Per molecule'
    expected: np.ndarray    # p, the expected CDF grid
    observed: np.ndarray    # fraction of PIT values <= p
    n: int                  # number of data points
    area: float             # miscalibration area, above + below
    above: float            # area where the curve is above the diagonal
    below: float            # area where the curve is below the diagonal
    d: float                # signed statistic whose sign decides over/under (see the module docstring)
    mean_pit: float         # <u>, 1/2 when calibrated
    regime: str             # OVER, UNDER or MIXED
    one_sided: bool         # which rule decided the regime


class Reliability(NamedTuple):
    """One panel of the error-based reliability diagram and the numbers that summarise it."""
    label: str              # legend entry, e.g. 'Per molecule'
    rmv: np.ndarray         # root-mean variance of each bin, ascending
    rmse: np.ndarray        # root-mean-square error of each bin
    rmse_err: np.ndarray    # standard error of each RMSE, from the spread of its squared errors
    n: int                  # number of data points
    ence: float             # expected normalised calibration error, Dai et al.'s Eq. 27
    null_ence: float        # the ENCE a calibrated model would show from sampling noise alone
    over: float             # sum of log(RMSE/RMV) over the bins above the diagonal
    under: float            # sum of log(RMV/RMSE) over the bins below it
    regime: str             # OVER, UNDER or MIXED
    binning: str            # COUNT_BINS or VARIANCE_BINS
    counts: np.ndarray      # number of data points in each bin
    shares: np.ndarray      # each bin's share of the summed predicted variance


class Shape(NamedTuple):
    """Location, scale and shape of one panel's normal scores, with bootstrap 95 % intervals."""
    label: str              # e.g. 'Per molecule'
    n: int                  # number of scores
    mean: float             # 0 when calibrated
    var: float              # 1 when calibrated
    l_skew: float           # tau_3, 0 when calibrated
    l_skew_ci: tuple        # its 95 % interval over molecules
    l_kurt: float           # tau_4, GAUSS_L_KURT when calibrated
    l_kurt_ci: tuple
    l_kurt_within: float    # tau_4 after rescaling each molecule to unit mean square (nan for one score each)
    l_kurt_within_ci: tuple
    ntail: int              # scores taken from the saddlepoint tail (weighted_chi2_pit)


def imhof_cdf(x, weights):
    """P(sum_k w_k z_k^2 <= x) for independent standard normal z_k and w_k >= 0 (Imhof 1961).

        P(Q > x) = 1/2 + (1/pi) int_0^inf sin(theta(u)) / (u rho(u)) du,
        theta(u) = c(u) - x u/2,   c(u) = 1/2 sum_k arctan(w_k u),   rho(u) = prod_k (1 + w_k^2 u^2)^(1/4).

    The weights are normalised to unit sum, so that the integrand varies on a scale of order one
    whatever the units, and rho is accumulated as a sum of logarithms -- a product of ~10^3 factors
    overflows otherwise.

    The integrand oscillates at frequency x/2 while decaying only as u^(-1 - n_eff/2), so a single
    quadrature over [0, inf) loses accuracy and warns once few weights dominate (4e-5 for chi^2_1).
    The integral is therefore split at U = 1/w_max: [0, U] is smooth and bounded, and beyond U
    sin(c - xu/2) = sin(c) cos(xu/2) - cos(c) sin(xu/2) leaves slowly varying amplitudes under pure
    cosine and sine weights, which is QUADPACK's Fourier-integral routine (QAWF). That is exact to
    1e-12 against chi^2_n for n = 1..50 and x from 1e-3 to 150 times the mean. Far below that range
    the Fourier tail stops converging and the result is wrong without a warning (u = 0.36 for
    chi^2_1 at x = 1e-8, against 8e-5), which is why weighted_chi2_pit leaves the far tails to
    the saddlepoint rather than trusting u to say when it has stopped resolving.

    Args:
        x (float): Where to evaluate the CDF.
        weights (np.ndarray): Non-negative weights w_k; zeros are dropped.

    Returns:
        tuple[float, float, bool]: The CDF, clipped to [0, 1]; quad's estimate of its absolute error;
        and whether any of the integrals raised an IntegrationWarning.
    """
    w = np.asarray(weights, dtype=float)
    w = w[w > 0.0]
    if w.size == 0:
        return float(x >= 0.0), 0.0, False
    if x <= 0.0:
        return 0.0, 0.0, False
    total = w.sum()
    w /= total
    x /= total
    w_max = w.max()
    if x >= 2.0 + 4.0*w_max*TAIL_LOG:
        return 1.0, float(np.exp(-TAIL_LOG)), False
    omega = 0.5*x

    def phase(u):
        return 0.5*np.arctan(w*u).sum()

    def amplitude(u):
        wu = w*u
        return np.exp(-0.25*np.log1p(wu*wu).sum())/u

    def head(u):
        if u <= 0.0:
            return 0.5*(1.0 - x)   # sin(theta)/(u rho) -> theta'(0) = (sum w - x)/2
        return np.sin(phase(u) - omega*u)*amplitude(u)

    split = 1.0/w_max
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', integrate.IntegrationWarning)
        body, err_body = integrate.quad(head, 0.0, split, epsabs=IMHOF_EPSABS, epsrel=0.0, limit=IMHOF_LIMIT)
        tail_cos, err_cos = integrate.quad(lambda u: np.sin(phase(u))*amplitude(u), split, np.inf,
                                           weight='cos', wvar=omega, epsabs=IMHOF_EPSABS,
                                           limit=IMHOF_LIMIT, limlst=IMHOF_LIMLST)
        tail_sin, err_sin = integrate.quad(lambda u: np.cos(phase(u))*amplitude(u), split, np.inf,
                                           weight='sin', wvar=omega, epsabs=IMHOF_EPSABS,
                                           limit=IMHOF_LIMIT, limlst=IMHOF_LIMLST)
    warned = any(issubclass(c.category, integrate.IntegrationWarning) for c in caught)
    cdf = 0.5 - (body + tail_cos - tail_sin)/np.pi
    return float(np.clip(cdf, 0.0, 1.0)), (err_body + err_cos + err_sin)/np.pi, warned


def weighted_chi2_cdf(x, weights):
    """P(sum_k w_k z_k^2 <= x), the CDF alone; see imhof_cdf.

    Args:
        x (float): Where to evaluate the CDF.
        weights (np.ndarray): Non-negative weights w_k.

    Returns:
        float: The CDF.
    """
    return imhof_cdf(x, weights)[0]


def saddlepoint_score(x, weights):
    """Normal score of P(sum_k w_k z_k^2 <= x) by Barndorff-Nielsen's r*, for the far tails.

    With the cumulant generating function K(t) = -1/2 sum_k log(1 - 2 w_k t) and the saddlepoint t
    solving K'(t) = x,

        r* = r + log(v/r)/r,   r = sign(t) sqrt(2 (t x - K(t))),   v = t sqrt(K''(t)),

    satisfies Phi(r*) = P(Q <= x) to the relative accuracy of the Lugannani-Rice formula, and keeps
    it however far out x is -- where the probability itself underflows, the score does not. Measured
    against exact chi^2_n tails: within 0.03 of the score at n = 1, 0.003 at n = 5. It is singular at
    the mean (r = v = 0), so it is meant only where imhof_cdf no longer resolves the probability.
    The weights are normalised to unit sum, as in imhof_cdf.

    Args:
        x (float): Where to evaluate; positive.
        weights (np.ndarray): Non-negative weights w_k; zeros are dropped.

    Returns:
        float: The normal score r*; -inf for x <= 0.
    """
    w = np.asarray(weights, dtype=float)
    w = w[w > 0]
    if x <= 0.0:
        return -np.inf
    total = w.sum()
    w /= total
    x /= total

    def slope(t):
        return np.sum(w/(1.0 - 2.0*w*t))

    # K' is increasing on (-inf, 1/(2 w_max)), equal to 1 (the mean) at t = 0. Above the mean, K'
    # passes x + 1 before the pole; below it, K'(t) < n/(2|t|) <= x once t < -n/(2x).
    if x > 1.0:
        lo, hi = 0.0, (1.0 - w.max()/(x + 1.0))/(2.0*w.max())
    else:
        lo, hi = -len(w)/(2.0*x) - 1.0, 0.0
    t = optimize.brentq(lambda s: slope(s) - x, lo, hi, xtol=1e-15*max(1.0, abs(lo)), rtol=1e-15, maxiter=500)
    a = 1.0 - 2.0*w*t
    r2 = 2.0*(t*x + 0.5*np.sum(np.log(a)))   # 2 (t x - K(t)) >= 0 by convexity
    if r2 <= 0.0:
        return 0.0
    r = np.sign(t)*np.sqrt(r2)
    v = t*np.sqrt(2.0*np.sum((w/a)**2))
    return float(r + np.log(v/r)/r)


def weighted_chi2_pit(x, weights):
    """PIT value and normal score of x under a weighted chi^2 law, right in both far tails.

    The regime is decided by the saddlepoint, not by Imhof: far in the lower tail imhof_cdf's
    Fourier tail stops converging and returns a confident wrong value without a warning (u = 0.21
    for any x below ~1e-5 of the mean of a QM7-like spectrum, where the truth is below 1e-200), so
    its u cannot be trusted to say when it has stopped resolving. Where |r*| exceeds TAIL_SCORE --
    a probability below TAIL_SWITCH -- r* gives the score and u = Phi(r*); elsewhere Imhof gives u
    and the score is Phi^-1(u). Within 1e-3 of the mean r* is not evaluated (it is 0/0 there, and
    the score is far below TAIL_SCORE anyway).

    Args:
        x (float): The observed value.
        weights (np.ndarray): The law's weights.

    Returns:
        tuple[float, float, bool, float, bool]: u; the normal score; whether the saddlepoint gave
        them; Imhof's error estimate (0 when unused); and whether Imhof warned.
    """
    total = float(np.sum(weights))
    if abs(x/total - 1.0) > NEAR_MEAN:
        score = saddlepoint_score(x, weights)
        if abs(score) > TAIL_SCORE:
            return float(special.ndtr(score)), score, True, 0.0, False
    u, err, warned = imhof_cdf(x, weights)
    return u, float(special.ndtri(u)), False, err, warned


def gaussian_pit(residual, variance):
    """PIT values of signed residuals under centred Gaussian laws: Phi(residual / sqrt(variance)).

    Args:
        residual (np.ndarray): Observed minus predicted mean.
        variance (np.ndarray): Predicted variance, paired with residual.

    Returns:
        np.ndarray: The PIT values.

    Raises:
        ValueError: A predicted variance is not positive, so its law has no CDF to evaluate.
    """
    residual = np.asarray(residual, dtype=float)
    variance = np.asarray(variance, dtype=float)
    if np.any(variance <= 0.0):
        msg = f'{np.count_nonzero(variance <= 0.0)} predicted variance(s) are not positive'
        raise ValueError(msg)
    return special.ndtr(residual/np.sqrt(variance))


def calibration_curve(pit, npoints=NGRID):
    """Observed against expected CDF: the fraction of PIT values u_i <= p, on a uniform grid of p.

    Args:
        pit (np.ndarray): PIT values.
        npoints (int): Number of grid points, endpoints included.

    Returns:
        tuple[np.ndarray, np.ndarray]: The expected CDF p and the observed one.
    """
    expected = np.linspace(0.0, 1.0, npoints)
    return expected, np.searchsorted(np.sort(pit), expected, side='right')/len(pit)


def area_split(expected, observed):
    """Areas between the curve and the diagonal, on either side of it (trapezoid rule).

    Args:
        expected (np.ndarray): The expected CDF grid p.
        observed (np.ndarray): The observed CDF on that grid.

    Returns:
        tuple[float, float]: The area where the curve is above the diagonal and where it is below.
        Their sum is the miscalibration area.
    """
    gap = observed - expected
    return (float(np.trapezoid(np.clip(gap, 0.0, None), expected)),
            float(np.trapezoid(np.clip(-gap, 0.0, None), expected)))


def null_area(n):
    """Miscalibration area expected from sampling noise alone, for n calibrated data points.

    For uniform PIT values the empirical CDF departs from the diagonal as a Brownian bridge,
    E|obs(p) - p| = sqrt(2 p (1 - p) / (pi n)), which integrates to sqrt(2 pi) / (8 sqrt(n)). Read a
    measured area against this, not against zero: at n = 512 it is 0.014. It assumes independent
    data points, so for the coefficient panels, whose points are correlated within a molecule, it is
    a lower bound.

    Args:
        n (int): Number of data points.

    Returns:
        float: The expected area.
    """
    return float(np.sqrt(2.0*np.pi)/(8.0*np.sqrt(n)))


def summarise(label, pit, *, one_sided):
    """Build one panel's calibration curve and decide its regime (see the module docstring).

    Args:
        label (str): Legend entry for the curve.
        pit (np.ndarray): PIT values.
        one_sided (bool): Whether the observed quantity is a non-negative norm (eps) rather than a
            signed residual.

    Returns:
        Curve: The curve and its summary numbers.
    """
    pit = np.asarray(pit, dtype=float)
    expected, observed = calibration_curve(pit)
    above, below = area_split(expected, observed)
    mean_pit = float(pit.mean())
    if one_sided:
        d = mean_pit - 0.5
        crossing = min(above, below) >= MIXED_SHARE*(above + below) > 0.0
        regime = MIXED if crossing else (OVER if below > above else UNDER)
    else:
        d = float(np.mean(pit*pit)) - mean_pit + 1.0/6.0
        regime = OVER if d > 0.0 else UNDER
    return Curve(label, expected, observed, len(pit), above + below, above, below, d, mean_pit,
                 regime, one_sided)


def bin_edges(variance_sorted, nbins, binning):
    """Where to cut variances sorted in ascending order into reliability bins.

    Under VARIANCE_BINS a point goes to bin floor(nbins x the share of the summed variance held by
    the points before it), so each bin holds 1/nbins of the sum to within one point. A point holding
    more than 1/nbins on its own closes its bin early and the bins it spans are dropped, so fewer than
    nbins can come back.

    Args:
        variance_sorted (np.ndarray): Predicted variances, ascending, all positive.
        nbins (int): Number of bins asked for; at most the number of points.
        binning (str): COUNT_BINS or VARIANCE_BINS.

    Returns:
        np.ndarray[int]: Strictly increasing split indices for np.split, without 0 and len.

    Raises:
        ValueError: An unknown binning.
    """
    n = len(variance_sorted)
    if binning == COUNT_BINS:
        sizes = [len(b) for b in np.array_split(np.arange(n), nbins)]
        return np.cumsum(sizes)[:-1]
    if binning == VARIANCE_BINS:
        before = np.concatenate(([0.0], np.cumsum(variance_sorted)[:-1]))/variance_sorted.sum()
        cuts = np.searchsorted(before, np.arange(1, nbins)/nbins, side='left')
        return np.unique(cuts[(cuts > 0) & (cuts < n)])
    msg = f'binning must be {COUNT_BINS!r} or {VARIANCE_BINS!r}, not {binning!r}'
    raise ValueError(msg)


def reliability(label, sq_error, variance, sq_error_var, nbins=RELIABILITY_BINS, binning=COUNT_BINS):
    """Squared errors binned by predicted variance: one reliability diagram (Dai et al.'s FIG 9b).

    The standard error drawn on each RMSE comes from the observed spread of its bin's squared errors
    (RMSE = sqrt(MSE), so half the relative error of MSE). The noise floor of ENCE comes from the
    model instead: were it calibrated, a bin's MSE - MV would be centred with variance
    sum_i Var(e_i^2) / n_j^2, and |RMV - RMSE|/RMV ~ |MSE - MV| / (2 MV) would average sqrt(2/pi)
    times its standard deviation. Like null_area it assumes independent data points, so for the
    coefficient panels it is a lower bound.

    Args:
        label (str): Legend entry for the curve.
        sq_error (np.ndarray): Observed squared errors: eps, or squared signed residuals.
        variance (np.ndarray): Their predicted means: V, or the Gaussian marginals' variances.
        sq_error_var (np.ndarray): Their predicted variances: 2 sum_k w_k^2 for a weighted chi^2
            law, 2 v^2 for a squared N(0, v) residual.
        nbins (int): Number of bins; capped at the number of data points.
        binning (str): COUNT_BINS (equal numbers of points) or VARIANCE_BINS (equal shares of the
            summed variance); see RELIABILITY_BINS. ENCE, its noise floor and the regime are the same
            formulas over whichever bins result, so under VARIANCE_BINS they weigh the bins by the
            variance budget instead of by the number of points.

    Returns:
        Reliability: The diagram and its summary numbers.
    """
    sq_error, variance, sq_error_var = (np.asarray(a, dtype=float).ravel()
                                        for a in (sq_error, variance, sq_error_var))
    order = np.argsort(variance, kind='stable')
    bins = np.split(order, bin_edges(variance[order], min(nbins, len(variance)), binning))
    mse = np.array([sq_error[b].mean() for b in bins])
    mv = np.array([variance[b].mean() for b in bins])
    mse_err = np.array([sq_error[b].std(ddof=1)/np.sqrt(len(b)) if len(b) > 1 else np.nan for b in bins])
    null_sd = np.array([np.sqrt(sq_error_var[b].sum())/len(b) for b in bins])
    rmse, rmv = np.sqrt(mse), np.sqrt(mv)
    log_ratio = np.log(rmse/rmv)
    over, under = float(np.clip(log_ratio, 0.0, None).sum()), float(np.clip(-log_ratio, 0.0, None).sum())
    crossing = min(over, under) >= MIXED_SHARE*(over + under) > 0.0
    regime = MIXED if crossing else (OVER if over > under else UNDER)
    return Reliability(label, rmv, rmse, mse_err/(2.0*rmse), len(variance),
                       float(np.mean(np.abs(rmv - rmse)/rmv)),
                       float(np.mean(np.sqrt(2.0/np.pi)*null_sd/(2.0*mv))), over, under, regime, binning,
                       np.array([len(b) for b in bins]), np.array([variance[b].sum() for b in bins])/variance.sum())


def l_moment_ratios(x):
    """Sample L-skewness and L-kurtosis, from the unbiased probability-weighted moments (Hosking 1990).

    Args:
        x (np.ndarray): The sample; at least four values.

    Returns:
        tuple[float, float]: tau_3 = l_3/l_2 and tau_4 = l_4/l_2.
    """
    x = np.sort(np.asarray(x, dtype=float).ravel())
    n = len(x)
    i = np.arange(n, dtype=float)
    b0 = x.mean()
    b1 = np.dot(i, x)/(n*(n - 1))
    b2 = np.dot(i*(i - 1), x)/(n*(n - 1)*(n - 2))
    b3 = np.dot(i*(i - 1)*(i - 2), x)/(n*(n - 1)*(n - 2)*(n - 3))
    l2 = 2*b1 - b0
    return float((6*b2 - 6*b1 + b0)/l2), float((20*b3 - 30*b2 + 12*b1 - b0)/l2)


def normal_scores(pit):
    """Phi^-1(u) of PIT values, clipped at PIT_CLIP from 0 and 1.

    Args:
        pit (np.ndarray): PIT values.

    Returns:
        tuple[np.ndarray, int]: The scores and how many values were clipped.
    """
    pit = np.asarray(pit, dtype=float)
    clipped = int(np.count_nonzero((pit < PIT_CLIP) | (pit > 1.0 - PIT_CLIP)))
    return special.ndtri(np.clip(pit, PIT_CLIP, 1.0 - PIT_CLIP)), clipped


def _ci(values):
    """Central 95 % interval of bootstrap replicates.

    Args:
        values (np.ndarray): The replicates.

    Returns:
        tuple[float, float]: The 2.5 and 97.5 percentiles.
    """
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def shape_summary(label, groups, *, ntail=0, nboot=SHAPE_BOOTSTRAP, seed=0):
    """Location, scale and L-moment shape of normal scores grouped by molecule (see the module docstring).

    Args:
        label (str): Panel name.
        groups (Sequence[np.ndarray]): One array of normal scores per molecule.
        ntail (int): Scores taken from the saddlepoint tail, passed through for the record.
        nboot (int): Bootstrap replicates over molecules for the intervals.
        seed (int): Seed of the bootstrap.

    Returns:
        Shape: The summary.
    """
    groups = [np.asarray(g, dtype=float).ravel() for g in groups]
    within = [g/np.sqrt(np.mean(g*g)) for g in groups if len(g) > 1 and np.any(g)]
    z = np.concatenate(groups)
    tau3, tau4 = l_moment_ratios(z)
    tau4_within = l_moment_ratios(np.concatenate(within))[1] if within else np.nan
    rng = np.random.default_rng(seed)
    reps, reps_within = [], []
    for _ in range(nboot):
        pick = rng.integers(len(groups), size=len(groups))
        reps.append(l_moment_ratios(np.concatenate([groups[k] for k in pick])))
        if within:
            pick_w = rng.integers(len(within), size=len(within))
            reps_within.append(l_moment_ratios(np.concatenate([within[k] for k in pick_w]))[1])
    reps = np.array(reps)
    nan_ci = (np.nan, np.nan)
    return Shape(label, len(z), float(z.mean()), float(np.mean(z*z) - z.mean()**2), tau3, _ci(reps[:, 0]),
                 tau4, _ci(reps[:, 1]), float(tau4_within), _ci(reps_within) if within else nan_ci, ntail)


def draw_panel(ax, curve, *, ylabel):
    """Draw one calibration curve in the style of Dai et al.'s FIG 10.

    Args:
        ax (matplotlib.axes.Axes): Target axes.
        curve (Curve): The curve, from summarise.
        ylabel (bool): Whether to label the y axis; FIG 10 labels only the leftmost panel.
    """
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle='--', color=IDEAL_COLOR, label='Ideal')
    ax.plot(curve.expected, curve.observed, color=REGIME_COLOR[curve.regime], label=curve.label)
    ax.fill_between(curve.expected, curve.expected, curve.observed, color=IDEAL_COLOR,
                    alpha=FILL_ALPHA, linewidth=0.0)
    ticks = np.linspace(0.0, 1.0, 6)
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=ticks, yticks=ticks, aspect='equal',
           xlabel='Expected cumulative distribution')
    if ylabel:
        ax.set_ylabel('Observed cumulative distribution')
    ax.legend(loc='upper left')
    # The two summary lines are stacked in the lower-right corner, where FIG 10 places its area, on
    # top of the fill but beneath the lines: the diagonal never enters that corner (y = x >= 0.35
    # there), so only a grossly miscalibrated curve can cross the text, and then the data stays
    # visible rather than the text hiding it.
    anchor = {'xy': (0.96, 0.04), 'xycoords': 'axes fraction', 'ha': 'right', 'va': 'bottom', 'zorder': 1.5}
    ax.annotate(f'Miscalibration area = {curve.area:.2f}', color='black', **anchor)
    ax.annotate(curve.regime, color=REGIME_TEXT_COLOR[curve.regime], fontweight='bold',
                xytext=(0.0, 15.0), textcoords='offset points', **anchor)


def draw_reliability_panel(ax, diagram, *, ylabel):
    """Draw one reliability diagram in the style of Dai et al.'s FIG 9b, dressed as the FIG 10 panels.

    Log-log, since the variances span decades, on a square box with equal limits so that the
    diagonal runs at 45 degrees. The gap to the diagonal is shaded and the curve wears its regime's
    colour, as in draw_panel; error bars are one standard error of each RMSE. As in FIG 9b there is
    no legend -- the panel is titled instead -- because an over-confident curve fills the upper-left
    triangle, where a legend would sit; the summary text takes the corner the curve leaves free.

    Args:
        ax (matplotlib.axes.Axes): Target axes.
        diagram (Reliability): The diagram, from reliability.
        ylabel (bool): Whether to label the y axis; only the leftmost panel is labelled.
    """
    # A lower bar reaching zero has no place on a log axis: clip it just short of the point.
    lower = np.minimum(np.nan_to_num(diagram.rmse_err), 0.9*diagram.rmse)
    upper = np.nan_to_num(diagram.rmse_err)
    values = np.concatenate((diagram.rmv, diagram.rmse - lower, diagram.rmse + upper))
    lo, hi = values.min(), values.max()
    pad = max((hi/lo)**0.08, 1.3)
    lo, hi = lo/pad, hi*pad
    from matplotlib.ticker import NullFormatter  # noqa: PLC0415

    ax.plot([lo, hi], [lo, hi], linestyle='--', color=IDEAL_COLOR)
    ax.fill_between(diagram.rmv, diagram.rmv, diagram.rmse, color=IDEAL_COLOR, alpha=FILL_ALPHA, linewidth=0.0)
    ax.errorbar(diagram.rmv, diagram.rmse, yerr=(lower, upper), color=REGIME_COLOR[diagram.regime], marker='o',
                markersize=4.5, elinewidth=1.0, capsize=0.0)
    title = diagram.label if diagram.binning == COUNT_BINS else f'{diagram.label}\nbins of equal summed variance'
    ax.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi), xlabel='RMV (a.u.)', title=title)
    ax.set_box_aspect(1.0)
    if diagram.binning == VARIANCE_BINS:
        # The bins no longer hold equal numbers of points; the first one says how lopsided that is.
        ax.annotate(f'{diagram.counts[0]/diagram.n:.0%} of the points', (diagram.rmv[0], diagram.rmse[0]),
                    xytext=(6.0, -4.0), textcoords='offset points', ha='left', va='top', fontsize=8.5,
                    color='#4D4D4D')
    if np.log10(hi/lo) >= 1.0:
        # Over a decade or more the decades carry enough labels; matplotlib's minor ones then collide.
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    if ylabel:
        ax.set_ylabel('RMSE (a.u.)')
    # The noise floor is printed beside ENCE, unlike the area's in draw_panel: with ten bins of a few
    # dozen molecules each, a calibrated model's bins already straddle the diagonal, so the label alone
    # can read MIXED on noise.
    if diagram.regime == UNDER:
        anchor = {'xy': (0.04, 0.96), 'ha': 'left', 'va': 'top'}
        offset = -15.0
    else:
        anchor = {'xy': (0.96, 0.04), 'ha': 'right', 'va': 'bottom'}
        offset = 15.0
    anchor |= {'xycoords': 'axes fraction', 'zorder': 1.5}
    ence = f'ENCE = {diagram.ence:.3g} (noise {diagram.null_ence:.2g})'
    regime = {'text': diagram.regime, 'color': REGIME_TEXT_COLOR[diagram.regime], 'fontweight': 'bold'}
    first, second = ((regime, {'text': ence, 'color': 'black'}) if diagram.regime == UNDER
                     else ({'text': ence, 'color': 'black'}, regime))
    ax.annotate(**first, **anchor)
    ax.annotate(**second, xytext=(0.0, offset), textcoords='offset points', **anchor)


def plot_calibration(curves, outputs, *, title='', description=''):
    """Draw the calibration curves side by side, FIG 10 style, and write them to disk.

    Args:
        curves (Sequence[Curve]): One curve per panel, left to right.
        outputs (Iterable[str]): Paths to write; the format follows each extension.
        title (str): Stored in the files' metadata, not drawn.
        description (str): Stored in the files' metadata, not drawn.
    """
    _plot_panels(curves, draw_panel, outputs, title, description)


def plot_reliability(diagrams, outputs, *, title='', description=''):
    """Draw the reliability diagrams side by side, FIG 9b style, and write them to disk.

    Args:
        diagrams (Sequence[Reliability]): One diagram per panel, left to right.
        outputs (Iterable[str]): Paths to write; the format follows each extension.
        title (str): Stored in the files' metadata, not drawn.
        description (str): Stored in the files' metadata, not drawn.
    """
    _plot_panels(diagrams, draw_reliability_panel, outputs, title, description)


def _plot_panels(panels, draw, outputs, title, description):
    """Draw one row of panels with `draw` and save it to each output.

    matplotlib is imported here, and through its object API rather than pyplot, so that importing
    this module costs nothing and no global figure state or interactive backend is involved.

    Args:
        panels (Sequence): What `draw` takes, one per panel, left to right.
        draw (Callable): draw_panel or draw_reliability_panel.
        outputs (Iterable[str]): Paths to write; the format follows each extension.
        title (str): Stored in the files' metadata, not drawn.
        description (str): Stored in the files' metadata, not drawn.
    """
    from matplotlib import rc_context, style  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415

    with style.context('default'), rc_context(FIG10_RC):
        fig = Figure(figsize=(3.75*len(panels), 3.9))
        axes = fig.subplots(1, len(panels), squeeze=False)[0]
        for i, (ax, panel) in enumerate(zip(axes, panels, strict=True)):
            draw(ax, panel, ylabel=(i == 0))
        fig.tight_layout()
        for path in outputs:
            metadata = ({'Title': title, 'Subject': description} if path.endswith('.pdf')
                        else {'Title': title, 'Description': description})
            fig.savefig(path, dpi=200, bbox_inches='tight', metadata=metadata)
