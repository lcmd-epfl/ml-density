"""Interval-based calibration of a predictive law (Kuleshov et al. 2018; Dai et al. 2024, Sec. 4.1.1).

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
"""

import warnings
from typing import NamedTuple
import numpy as np
from scipy import integrate, special

OVER, UNDER, MIXED = 'Over-confident', 'Under-confident', 'Mixed'

# Smallest share of the miscalibration area that the minority side of the diagonal must hold for a
# one-sided curve to be called MIXED rather than over- or under-confident.
MIXED_SHARE = 0.25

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
    1e-12 against chi^2_n for n = 1..50 and x from 1e-3 to 150 times the mean.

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


def plot_calibration(curves, outputs, *, title='', description=''):
    """Draw the calibration curves side by side, FIG 10 style, and write them to disk.

    matplotlib is imported here, and through its object API rather than pyplot, so that importing
    this module costs nothing and no global figure state or interactive backend is involved.

    Args:
        curves (Sequence[Curve]): One curve per panel, left to right.
        outputs (Iterable[str]): Paths to write; the format follows each extension.
        title (str): Stored in the files' metadata, not drawn.
        description (str): Stored in the files' metadata, not drawn.
    """
    from matplotlib import rc_context, style  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415

    with style.context('default'), rc_context(FIG10_RC):
        fig = Figure(figsize=(3.75*len(curves), 3.9))
        axes = fig.subplots(1, len(curves), squeeze=False)[0]
        for i, (ax, curve) in enumerate(zip(axes, curves, strict=True)):
            draw_panel(ax, curve, ylabel=(i == 0))
        fig.tight_layout()
        for path in outputs:
            metadata = ({'Title': title, 'Subject': description} if path.endswith('.pdf')
                        else {'Title': title, 'Description': description})
            fig.savefig(path, dpi=200, bbox_inches='tight', metadata=metadata)
