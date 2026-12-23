"""Small JSON summaries of calibration.py's figures, for the QM7 dashboard.

Two parts:

1. write_summary(): called at the end of calibration.py's frac loop, it writes next to the PNGs a
   `<p.calibration_plot stem>.summary.json` holding exactly what the two figures draw -- the three
   reliability diagrams (10 bins each) and the three PIT calibration curves (201 of the 1001 grid
   points; the areas are computed on the full grid) -- plus the regime numbers and shape statistics
   that report() logs. Since 2026-11-26 it also holds `reliability_vshare`, the same three diagrams
   over bins of equal summed variance, with the points and variance share of each bin.

2. `python calibration_export.py <root> [-o calibration_summary.json]`: collects every
   *.summary.json under <root> (e.g. QM7_test) into one file to upload to the dashboard.
"""

import glob
import json
import os
import sys
import numpy as np
from libs.calibration_lib import null_area

CURVE_STRIDE = 5        # 1001-point grid -> 201 points; plenty for a line, and keeps the file small
DIGITS = 6              # significant digits kept


def _num(x):
    """A JSON-safe float: rounded, with NaN and inf as null."""
    x = float(x)
    if not np.isfinite(x):
        return None
    return float(f'{x:.{DIGITS}g}')


def _arr(a):
    return [_num(v) for v in np.asarray(a, dtype=float).ravel()]


def _reliability(d):
    return {'label': d.label, 'regime': d.regime, 'n': int(d.n), 'binning': d.binning,
            'ence': _num(d.ence), 'null_ence': _num(d.null_ence), 'over': _num(d.over), 'under': _num(d.under),
            'rmv': _arr(d.rmv), 'rmse': _arr(d.rmse), 'rmse_err': _arr(d.rmse_err),
            'count': [int(c) for c in d.counts], 'v_share': _arr(d.shares)}


def write_summary(path, o, args, subset, frac, curves, diagrams, shapes, eps, predicted, *, diagrams_vshare=()):
    """Write one cell's calibration summary as JSON (see the module docstring).

    Args:
        path (str): Output path, normally p.calibration_plot with ext='summary.json'.
        o, args: calibration.py's options namespace and parsed arguments.
        subset (str): 'test' or 'training'.
        frac (float): Training fraction.
        curves (list[calibration_lib.Curve]): The three PIT panels.
        diagrams (list[calibration_lib.Reliability]): The three reliability panels.
        shapes (list[calibration_lib.Shape]): The three panels' normal-score statistics.
        eps (np.ndarray): Per-molecule density errors.
        predicted (np.ndarray): Per-molecule V.
        diagrams_vshare (list[calibration_lib.Reliability]): The three panels over bins of equal
            summed variance; written as `reliability_vshare` when given.
    """
    def opt(name):
        v = getattr(o, name, None)
        return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)

    out = {
        'file': os.path.basename(path),
        'folder': os.path.basename(os.path.dirname(os.path.abspath(path))),
        'config': str(getattr(args, 'config', '')),
        'basis': opt('basisname'),
        'M': opt('M'),
        'model': opt('regression_model'),
        'reg_tag': opt('reg_tag'),
        'sigma_p2': opt('sigma_p2'),
        'per_channel': bool(getattr(o, 'per_channel', False)),
        'prior_variance': opt('prior_variance'),
        'subset': subset,
        'train_frac': _num(frac),
        'n_molecules': int(len(eps)),
        'eps_over_V': _num(np.mean(eps)/np.mean(predicted)),
        'reliability': [_reliability(d) for d in diagrams],
        'curves': [{
            'label': c.label, 'regime': c.regime, 'n': int(c.n), 'one_sided': bool(c.one_sided),
            'area': _num(c.area), 'above': _num(c.above), 'below': _num(c.below),
            'null_area': _num(null_area(c.n)), 'd': _num(c.d), 'mean_pit': _num(c.mean_pit),
            'expected': _arr(c.expected[::CURVE_STRIDE]), 'observed': _arr(c.observed[::CURVE_STRIDE]),
        } for c in curves],
        'shapes': [{
            'label': s.label, 'n': int(s.n), 'mean': _num(s.mean), 'var': _num(s.var),
            'l_skew': _num(s.l_skew), 'l_skew_ci': _arr(s.l_skew_ci),
            'l_kurt': _num(s.l_kurt), 'l_kurt_ci': _arr(s.l_kurt_ci),
            'l_kurt_within': _num(s.l_kurt_within), 'l_kurt_within_ci': _arr(s.l_kurt_within_ci),
            'ntail': int(s.ntail),
        } for s in shapes],
    }
    if diagrams_vshare:
        out['reliability_vshare'] = [_reliability(d) for d in diagrams_vshare]
    with open(path, 'w') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))


def collect(root, output):
    """Gather every *.summary.json under root into one JSON list."""
    files = sorted(glob.glob(os.path.join(root, '**', '*.summary.json'), recursive=True))
    rows = []
    for path in files:
        with open(path) as f:
            row = json.load(f)
        row['path'] = os.path.relpath(path, root)
        rows.append(row)
    with open(output, 'w') as f:
        json.dump(rows, f, ensure_ascii=False, separators=(',', ':'))
    print(f'{len(rows)} summaries -> {output} ({os.path.getsize(output)/1e3:.0f} kB)')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit('usage: python calibration_export.py <root> [-o calibration_summary.json]')
    root = sys.argv[1]
    output = sys.argv[sys.argv.index('-o') + 1] if '-o' in sys.argv else 'calibration_summary.json'
    collect(root, output)