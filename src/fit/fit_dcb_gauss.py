"""
fit_dcb_gauss.py

Fits a DCB + Gaussian signal (one mean, the Gaussian's width a multiple of the DCB's;
fit_utils.dcb_gauss_cdf) + 2nd-order Chebyshev background to a distribution of mass values (as an
array), using iminuit ExtendedBinnedNLL. The result's fit block also holds 'derived' (gauss_width_from_fit):
the Gaussian width, with its error from the covariance.
"""

import os
import sys

import numpy as np
from iminuit.cost import NormalConstraint

# Ensure utils/fit_utils.py is importable
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'utils'))
import fit_utils
import kinematics
from fit_dcb import DCB_LIMITS, TAIL_PARAMS

# Default limits: those of the DCB, the width ratio at least 0, the Gaussian's share 0 to 1
DCB_GAUSS_LIMITS = {**DCB_LIMITS, 'sigma_ratio': (0.0, None), 'frac_gauss': (0.0, 1.0)}


def gauss_width_from_fit(fit):
    """
    Gaussian width sigma_gauss = sigma_ratio * sigma of a DCB + Gaussian fit block (result['fit']),
    its error propagated through the covariance of sigma and sigma_ratio (nan without one):

        error**2 = sigma_ratio**2 var(sigma) + sigma**2 var(sigma_ratio)
                   + 2 sigma_ratio sigma cov(sigma, sigma_ratio)

    Returns {'sigma_gauss': {'value', 'error'}}.
    """
    params = fit['parameters']
    sigma = params['sigma']['value']
    ratio = params['sigma_ratio']['value']
    error = float('nan')
    if fit.get('covariance') is not None:
        names = fit['covariance']['names']
        index = [names.index('sigma'), names.index('sigma_ratio')]
        cov = np.asarray(fit['covariance']['matrix'])[np.ix_(index, index)]
        gradient = np.array([ratio, sigma])   # d(sigma_gauss) / d(sigma, sigma_ratio)
        error = float(np.sqrt(gradient @ cov @ gradient))
    return {'sigma_gauss': {'value': float(ratio * sigma), 'error': error}}


def fit_dcb_gauss(values, xmin=500.0, xmax=600.0, nbins=100,
                  mean_init=kinematics.M_ETA, sigma_init=5.0,
                  alphaL_init=1.5, nL_init=2.0,
                  alphaR_init=1.5, nR_init=2.0,
                  sigma_ratio_init=1.5, frac_gauss_init=0.2,
                  tail_prior=None, sigma_prior=None, fixed_params=None, limits=None):
    """
    Run the DCB + Gaussian + background fit and return (result, m).

    Arguments:
    ----------
    values : 1-D numpy array of values to fit.
    xmin, xmax, nbins : float, float, int : The range and number of bins for the histogram.
    mean_init, sigma_init : float : Initial values for the DCB parameters; the mean is the
             Gaussian's too.
    alphaL_init, nL_init : float : Initial values for the left tail parameters.
    alphaR_init, nR_init : float : Initial values for the right tail parameters.
    sigma_ratio_init : float : Initial width of the Gaussian over the DCB sigma.
    frac_gauss_init : float : Initial share of the signal in the Gaussian, 0 to 1.
    tail_prior, sigma_prior : optional (values, cov) priors on the DCB tails and sigma, as in
             fit_dcb.fit_dcb.
    fixed_params : optional dict {param_name: value}, any of mean, sigma, alphaL, nL, alphaR, nR,
             sigma_ratio, frac_gauss, n_sig, n_bkg, c0, c1. Each is seeded at the given value and
             held fixed through both fit stages instead of floating.
    limits : optional dict {param_name: (lo, hi)} replacing the default limits of those parameters
             (DCB_GAUSS_LIMITS); either bound may be None.

    The stages of fit_dcb: stage 1 with the tails fixed at their start values, stage 2 with every
    parameter not in fixed_params floating from the stage-1 values.

    Returns:
    --------
    result : JSON-serialisable dict; result['fit']['derived'] holds gauss_width_from_fit(result['fit']).
    m      : the final iminuit.Minuit object.
    """
    values = np.asarray(values, dtype=float)

    counts, bin_edges = np.histogram(values, bins=nbins, range=(xmin, xmax))
    counts = counts.astype(float)
    n_total = counts.sum()
    print(f'[INFO] {int(n_total)} entries in [{xmin}, {xmax}] across {nbins} bins',
          file=sys.stderr)

    # Fit
    cost = fit_utils.make_dcb_gauss_cost(counts, bin_edges, xmin, xmax)
    if tail_prior is not None:
        cost = cost + NormalConstraint(TAIL_PARAMS, tail_prior[0], error=tail_prior[1])
    if sigma_prior is not None:
        cost = cost + NormalConstraint(('sigma',), sigma_prior[0], error=sigma_prior[1])

    init = dict(
        mean        = mean_init,
        sigma       = sigma_init,
        alphaL      = alphaL_init,
        nL          = nL_init,
        alphaR      = alphaR_init,
        nR          = nR_init,
        sigma_ratio = sigma_ratio_init,
        frac_gauss  = frac_gauss_init,
        n_sig       = n_total * 0.5,
        n_bkg       = n_total * 0.5,
        **fit_utils.BKG_INIT,
    )
    if fixed_params:
        init.update(fixed_params)
    # Default limits, with any given in `limits` replacing them
    all_limits = dict(DCB_GAUSS_LIMITS)
    if limits:
        all_limits.update(limits)

    # Stage 1: fit with the tail params fixed at their init values (also anything in fixed_params).
    # Stage 2: float everything except fixed_params, starting from stage 1's result.
    stage1_fixed = set(TAIL_PARAMS) | set(fixed_params or {})
    stage1 = fit_utils.run_fit(cost, init, all_limits, fixed=list(stage1_fixed))
    m = fit_utils.run_fit(cost, stage1.values.to_dict(), all_limits,
                          fixed=list(fixed_params) if fixed_params else None)
    p, e = m.values, m.errors

    print(f"[INFO] valid={m.valid}  "
          f"mean={p['mean']:.3f}±{e['mean']:.3f} MeV  "
          f"σ={p['sigma']:.3f}±{e['sigma']:.3f} MeV",
          file=sys.stderr)
    print(f"[INFO] α_L={p['alphaL']:.3f}±{e['alphaL']:.3f}  n_L={p['nL']:.3f}±{e['nL']:.3f}",
          file=sys.stderr)
    print(f"[INFO] α_R={p['alphaR']:.3f}±{e['alphaR']:.3f}  n_R={p['nR']:.3f}±{e['nR']:.3f}",
          file=sys.stderr)
    print(f"[INFO] σ_G/σ={p['sigma_ratio']:.3f}±{e['sigma_ratio']:.3f}  "
          f"f_G={p['frac_gauss']:.3f}±{e['frac_gauss']:.3f}",
          file=sys.stderr)

    # Expected counts per mass bin, goodness of fit, and the result
    prediction = fit_utils.bin_prediction(m, counts, bin_edges, xmin, xmax,
                                          fit_utils.dcb_gauss_cdf, fit_utils.DCB_GAUSS_PARAMS,
                                          fit_utils.cheb_cdf)
    result = fit_utils.fit_result(m, 'dcb_gauss', values.size, bin_edges, counts, prediction)
    fit = result['fit']
    fit['derived'] = gauss_width_from_fit(fit)
    print(f"[INFO] χ²/ndf = {fit['chi2_per_ndof']:.4f}  ({fit['chi2']:.2f} / {fit['ndof']})",
          file=sys.stderr)
    return result, m
