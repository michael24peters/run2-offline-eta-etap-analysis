"""
fit_sideband.py

Fit a 2nd-order Chebyshev background to the sidebands of a mass distribution, with the bins of a
blinded region left out of the likelihood, using iminuit ExtendedBinnedNLL. The background is
normalised over the whole window [xmin, xmax], blinded region included, so n_bkg and the fitted
shape extrapolate into it (background_count).
"""

import os
import sys

import numpy as np
from iminuit.cost import ExtendedBinnedNLL

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'utils'))
import fit_utils


def make_sideband_cost(counts, bin_edges, xmin, xmax, sideband):
    """
    ExtendedBinnedNLL cost of n_bkg * fit_utils.cheb_cdf over the bins where `sideband` is True.
    Free parameters: n_bkg, c0, c1.
    """
    def expected(x, n_bkg, c0, c1):
        """Expected candidates below x: n_bkg times the Chebyshev CDF over [xmin, xmax]."""
        return n_bkg * fit_utils.cheb_cdf(x, xmin, xmax, c0, c1)

    cost = ExtendedBinnedNLL(counts, bin_edges, expected)
    cost.mask = sideband
    return cost


def background_count(m, xmin, xmax, low, high):
    """
    Background candidates in [low, high) of sideband fit `m`, n_bkg times the Chebyshev CDF
    difference, and its error from the fit covariance (numerical derivatives).

    Returns (count, error).
    """
    # Best-fit parameters, in the order count() takes them
    names = ('n_bkg', 'c0', 'c1')
    values = np.array([m.values[name] for name in names])

    # n_bkg is the background over the whole window [xmin, xmax]; the share of it in [low, high)
    # is the Chebyshev CDF at high minus the CDF at low
    def count(params):
        """Background in [low, high) for params = (n_bkg, c0, c1)."""
        n_bkg, c0, c1 = params
        return n_bkg * (fit_utils.cheb_cdf(high, xmin, xmax, c0, c1)
                        - fit_utils.cheb_cdf(low, xmin, xmax, c0, c1))

    # Gradient of count: d count / d param by central differences, (f(p + h) - f(p - h)) / 2h,
    # with h = 1e-3 of each parameter's HESSE error
    gradient = np.zeros(len(names))
    for i, name in enumerate(names):
        step = np.zeros(len(names))
        step[i] = 1e-3 * m.errors[name]
        gradient[i] = (count(values + step) - count(values - step)) / (2.0 * step[i])
    # Linear error propagation: variance = gradient^T . covariance . gradient, which includes the
    # correlations between n_bkg, c0 and c1
    covariance = np.array([[m.covariance[row, column] for column in names] for row in names])
    return float(count(values)), float(np.sqrt(gradient @ covariance @ gradient))


def fit_sideband(values, xmin, xmax, nbins, blinded):
    """
    Run the sideband fit and return (result, m).

    Arguments:
    ----------
    values  : 1-D numpy array of masses [MeV].
    xmin, xmax, nbins : the window and number of bins of the histogram.
    blinded : (low, high) [MeV], the region left out; both must be bin edges.

    One MIGRAD + HESSE stage (fit_utils.run_fit) from n_bkg = the sideband entries, c0 = c1 = 0.
    chi2 (fit_utils.neyman_chi2) and pulls are over the sideband bins; ndof is the number of
    sideband bins with data minus 3.

    Returns:
    --------
    result : JSON-serialisable dict: 'meta' (window, nbins, blinded region), 'fit' (status,
             chi2, parameters, covariance), 'histogram' (sideband bins only: centers, counts,
             expected background, pulls).
    m      : the iminuit.Minuit object.
    """
    # Histogram of the masses over the whole window, blinded region included (its bins are empty)
    values = np.asarray(values, dtype=float)
    counts, edges = np.histogram(values, bins=nbins, range=(xmin, xmax))
    counts = counts.astype(float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    low, high = blinded
    # A bin across a blinded edge would hold only part of its sideband data
    if not (np.isclose(edges, low).any() and np.isclose(edges, high).any()):
        raise ValueError(f'blinded region {low:g}-{high:g} MeV does not start and end on bin edges')
    # Sideband bins: True outside the blinded region; the fit and chi2 use these bins only
    sideband = (centers < low) | (centers > high)
    # Guard against an input that is not blinded
    if counts[~sideband].sum() > 0:
        raise ValueError(f'{int(counts[~sideband].sum())} entries in the blinded region')
    print(f'[INFO] {int(counts.sum())} entries in the sidebands of [{xmin}, {xmax}], '
          f'{int(sideband.sum())} of {nbins} bins', file=sys.stderr)

    # Fit: n_bkg starts at the sideband entries, the shape flat (c0 = c1 = 0)
    cost = make_sideband_cost(counts, edges, xmin, xmax, sideband)
    init = {'n_bkg': counts.sum(), **fit_utils.BKG_INIT}
    m = fit_utils.run_fit(cost, init, limits={'n_bkg': (0.0, None)})

    # Expected background per bin (n_bkg times the CDF difference across the bin), then chi2,
    # ndof and pulls over the sideband bins only
    bin_bkg = np.diff(m.values['n_bkg'] * fit_utils.cheb_cdf(edges, xmin, xmax, m.values['c0'],
                                                             m.values['c1']))
    side_counts, side_bkg = counts[sideband], bin_bkg[sideband]
    chi2 = fit_utils.neyman_chi2(side_counts, side_bkg)
    ndof = int((side_counts > 0).sum()) - m.nfit
    print(f"[INFO] valid={m.valid}  n_bkg={m.values['n_bkg']:.0f}±{m.errors['n_bkg']:.0f}  "
          f"c0={m.values['c0']:.4f}±{m.errors['c0']:.4f}  "
          f"c1={m.values['c1']:.4f}±{m.errors['c1']:.4f}  χ²/ndf = {chi2 / ndof:.4f} "
          f"({chi2:.2f} / {ndof})", file=sys.stderr)

    covariance = None
    if m.covariance is not None:
        covariance = {'names': list(m.parameters), 'matrix': np.asarray(m.covariance).tolist()}
    result = {
        'meta': {
            'n_input': int(values.size),
            'model': 'cheb',
            'xmin': float(xmin),
            'xmax': float(xmax),
            'nbins': int(nbins),
            'blinded': [float(low), float(high)],
        },
        'fit': {
            'valid': bool(m.valid),
            'fval': round(float(m.fval), 4),
            'chi2': round(chi2, 4),
            'ndof': ndof,
            'chi2_per_ndof': round(chi2 / ndof, 6),
            'n_free_params': m.nfit,
            'covariance': covariance,
            'parameters': {name: {'value': float(m.values[name]), 'error': float(m.errors[name])}
                           for name in m.parameters},
        },
        'histogram': {
            'bin_centers': centers[sideband].tolist(),
            'bin_counts': side_counts.tolist(),
            'bin_bkg': side_bkg.tolist(),
            'bin_pulls': fit_utils.data_pulls(side_counts, side_bkg).tolist(),
        },
    }
    return result, m
