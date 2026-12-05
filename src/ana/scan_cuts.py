"""
scan_cuts.py

Stepwise scan of offline cuts by a figure of merit of the data mass fit, S / sqrt(B) or
S / sqrt(S + B) (--fom; both are written):

    for each step (one quantity):
        one pass over the data and one over the MC: per point (the step's cuts), the mass of the
        random candidate per event among those passing [MC match], TOS, the cuts chosen so far
        and the point's cut
        per point: MC Gaussian -> MC DCB -> data DCB + Chebyshev with the MC sigma and tails as
        priors (the chain of run_mass_fits.sh), and both figures of merit
        the point with the highest --fom whose MC DCB and data DCB fits are valid joins every
        later step; None adds no cut. The MC Gaussian only starts the MC DCB sigma, so its
        validity does not count (a signal-only Gaussian does not describe the tails).

The first point of each step is its loosest: the requirement the trigger or the ntuple already
applies, or None (no cut) for a quantity with no requirement in place; the summary notes which
when that point is chosen.

--channel eta2mumu scans MUON_STEPS (cuts on every muon) on top of FIXED_MUON_CUTS. --channel
eta2mumugamma scans PHOTON_STEPS (cuts on every photon) on top of the muon cuts of --muon-cuts.
--channel eta2mumumumu scans MUON_STEPS_4MU on top of FIXED_MUON_CUTS_4MU, its MC DCB tails under
the prior of --mc-tail-prior (the eta2mumu MC-matched results_dcb.json, as run_mass_fits.sh). Each
cut is a string such as 'pnn_mu > 0.9' or '0 <= ip_chi2 < 6' (selection.parse_cut). The inputs,
MC (MC-matched, the first cut), TOS lines, windows, bins, Gaussian sigma start, prior factor and
the estimate that chooses ('fit' or 'count') of each channel are in CHANNELS.

Each pass reads the branches of driver_mass_fit.py (selection.branches) in chunks of
selection.STEP_SIZE, the random candidate of chunk i picked with seed selection.SEED + i, so a
point with the selection of a driver_mass_fit.py run gives that run's masses and fits. Only the
masses in the fit window are kept; the fits histogram only the window.

Two estimates of S and B in mean +- SR_SIGMAS sigma of a step's points:
    fit     the fitted signal and background of the point's data DCB fit (fit_utils.dcb_cdf,
            cheb_cdf)
    count   S: the fit S of the step's first point times the point's MC-matched candidates over
            the first point's; B: the point's data candidates outside mean +- SIDEBAND_SIGMAS
            sigma of the first point's data fit, scaled to the width of mean +- SR_SIGMAS sigma
            (a flat background, the signal in the sidebands neglected)
A channel chooses by one of them (CHANNELS 'choose_by'); with 'count', every point can be chosen,
whatever its fits.

Writes into --outdir:
    <NN>_<quantity>/<point>/results_gauss_mc.json, results_dcb_mc.json, results_dcb.json
    summary.txt         per step, per point: S / sqrt(B), S / sqrt(S + B), S, B of both
                        estimates, n_sig, n_bkg, chi2/ndf (data), MC sigma, validity of the MC DCB
                        and data DCB fits; the chosen point marked *, with a note when it is the
                        requirement already in place; the final cut lists
    muon_cuts.txt       the final muon cuts, one per line
    photon_cuts.txt     the final photon cuts, one per line

Usage:
    python src/ana/scan_cuts.py --channel eta2mumu --outdir OUTDIR [--fom sqrt_b|sqrt_s_plus_b]
        [--max-events N] [--max-points N]
    python src/ana/scan_cuts.py --channel eta2mumugamma --muon-cuts CUT [CUT ...] --outdir OUTDIR
        [--fom sqrt_b|sqrt_s_plus_b] [--max-events N] [--max-points N]
    python src/ana/scan_cuts.py --channel eta2mumumumu --mc-tail-prior RESULTS_JSON
        --outdir OUTDIR [--fom sqrt_b|sqrt_s_plus_b] [--max-events N] [--max-points N]
"""

import argparse
import json
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'utils'))
sys.path.insert(0, os.path.join(_here, '..', 'fit'))
sys.path.insert(0, os.path.join(_here, '..', 'plot'))
import cut_utils
import fit_utils
import selection
from fit_dcb import TAIL_PARAMS, fit_dcb
from fit_gauss import fit_gauss
from plot_cut_steps import slug

REPO = os.path.normpath(os.path.join(_here, '..', '..'))

# --- Settings ----------------------------------------------------------------

MASS_BRANCH = 'tag_dtf_m'
SR_SIGMAS = 2.0            # signal region of F: mean +- SR_SIGMAS sigma of the data DCB fit
SIDEBAND_SIGMAS = 5.0      # count estimate: the sidebands lie outside mean +- SIDEBAND_SIGMAS sigma

# Inputs (relative to the repository), MC-matched daughter PIDs, TOS lines, fit windows (xmin,
# xmax, nbins) [MeV], Gaussian sigma start [MeV] and the stdev factor of the MC sigma and tail
# priors of each channel, as run_mass_fits.sh and driver_mass_fit.py; eta2mumugamma MC: phsp
# (generator photon pT > 0.5 GeV); 'choose_by': the estimate of S and B that chooses each step
CHANNELS = {
    'eta2mumu': {
        'data': 'ntuple/lhcb/eta2mumu/20261109/mag*/*.root',
        'mc': 'ntuple/mc/eta2mumu/signal_20261109/mag*/*.root',
        'mc_pids': [-13, 13],
        'tos_lines': selection.TOS_LINES,
        'mc_window': (500.0, 600.0, 100),
        'data_window': (535.0, 560.0, 100),
        'sigma_init': 5.0,
        'prior_factor': 5.0,
        'choose_by': 'fit',
    },
    'eta2mumugamma': {
        'data': 'ntuple/lhcb/eta2mumugamma/20261109/mag*/*.root',
        'mc': 'ntuple/mc/eta2mumugamma/signal_20261109/phsp/mag*/*.root',
        'mc_pids': [-13, 13, 22],
        'tos_lines': selection.TOS_LINES,
        'mc_window': (450.0, 650.0, 200),
        'data_window': (450.0, 650.0, 200),
        'sigma_init': 13.0,
        'prior_factor': 5.0,
        'choose_by': 'fit',
    },
    'eta2mumumumu': {
        'data': 'ntuple/lhcb/eta2mumumumu/20261109/mag*/*.root',
        'mc': 'ntuple/mc/eta2mumumumu/signal_20261109/mag*/*.root',
        'mc_pids': [-13, -13, 13, 13],
        'tos_lines': selection.TOS_LINES_4MU,
        'mc_window': (500.0, 600.0, 100),
        'data_window': (500.0, 600.0, 100),
        'sigma_init': 5.0,
        'prior_factor': 2.0,
        'choose_by': 'count',
    },
}

# eta -> mu+ mu-: muon cuts at every point (acceptance, IsMuonTight), then one step per quantity,
# in order: (points, note). The first point is the loosest: the requirement already in place, or
# None (no cut) where none is (the online IPchi2 < 6 of HLT2 does not carry over to the offline
# IPchi2); the note says which, for the summary.
FIXED_MUON_CUTS = ['2 < eta < 4.5', 'tight_mu > 0.5']
MUON_STEPS = [
    (['pnn_mu > 0.8', 'pnn_mu > 0.85', 'pnn_mu > 0.9', 'pnn_mu > 0.925', 'pnn_mu > 0.95',
      'pnn_mu > 0.97', 'pnn_mu > 0.98', 'pnn_mu > 0.99'],
     'already required by Hlt2ExoticaPrmptDiMuonTurbo (ProbNNmu > 0.8)'),
    ([None, '0 <= ip_chi2 < 10', '0 <= ip_chi2 < 9', '0 <= ip_chi2 < 8', '0 <= ip_chi2 < 7',
      '0 <= ip_chi2 < 6', '0 <= ip_chi2 < 5', '0 <= ip_chi2 < 4', '0 <= ip_chi2 < 3',
      '0 <= ip_chi2 < 2'],
     'no offline IPchi2 cut'),
    (['pt > 500', 'pt > 600', 'pt > 750', 'pt > 1000', 'pt > 1250', 'pt > 1500', 'pt > 1750',
      'pt > 2000'],
     'already required by Hlt1DiMuonNoIP, Hlt2ExoticaPrmptDiMuonTurbo and the ntuple '
     '(pT > 500 MeV)'),
    (['p > 10000', 'p > 11000', 'p > 12500', 'p > 14000', 'p > 15000', 'p > 16000', 'p > 17500',
      'p > 20000'],
     'already required by Hlt1DiMuonNoIP and Hlt2ExoticaPrmptDiMuonTurbo (p > 10 GeV)'),
    (['prb_ghost < 0.2', 'prb_ghost < 0.1', 'prb_ghost < 0.05', 'prb_ghost < 0.03',
      'prb_ghost < 0.02', 'prb_ghost < 0.01'],
     'already required by Hlt1DiMuonNoIP (ghost probability < 0.2)'),
]
# eta -> 4mu: ghost probability first, then as MUON_STEPS, every cut on all four muons. The first
# points are the ntuple's requirements on every muon (the trigger lines need only two of the four).
FIXED_MUON_CUTS_4MU = ['2 < eta < 4.5']
MUON_STEPS_4MU = [
    (['prb_ghost < 0.4', 'prb_ghost < 0.3', 'prb_ghost < 0.25', 'prb_ghost < 0.2',
      'prb_ghost < 0.15', 'prb_ghost < 0.1', 'prb_ghost < 0.075', 'prb_ghost < 0.05',
      'prb_ghost < 0.04', 'prb_ghost < 0.03', 'prb_ghost < 0.02', 'prb_ghost < 0.01'],
     'already required by the HLT2 reconstruction (ghost probability < 0.4)'),
    (['pnn_mu > 0.4', 'pnn_mu > 0.5', 'pnn_mu > 0.6', 'pnn_mu > 0.65', 'pnn_mu > 0.7',
      'pnn_mu > 0.75', 'pnn_mu > 0.8', 'pnn_mu > 0.85', 'pnn_mu > 0.875', 'pnn_mu > 0.9',
      'pnn_mu > 0.925', 'pnn_mu > 0.95'],
     'already required by the ntuple (ProbNNmu > 0.4)'),
    ([None, '0 <= ip_chi2 < 25', '0 <= ip_chi2 < 16', '0 <= ip_chi2 < 12', '0 <= ip_chi2 < 9',
      '0 <= ip_chi2 < 6', '0 <= ip_chi2 < 4', '0 <= ip_chi2 < 2'],
     'no offline IPchi2 cut'),
    (['pt > 250', 'pt > 300', 'pt > 350', 'pt > 400', 'pt > 450', 'pt > 500', 'pt > 550',
      'pt > 600', 'pt > 700', 'pt > 800', 'pt > 900', 'pt > 1000'],
     'already required by the ntuple (pT > 250 MeV)'),
    (['p > 3000', 'p > 3500', 'p > 4000', 'p > 4500', 'p > 5000', 'p > 5500', 'p > 6000',
      'p > 6500', 'p > 7000', 'p > 8000', 'p > 9000', 'p > 10000'],
     'already required by the ntuple (p > 3 GeV)'),
    ([None, 'tight_mu > 0.5'],
     'no IsMuonTight cut'),
]
# eta -> mu+ mu- gamma: one step per photon quantity, in order, as MUON_STEPS
PHOTON_STEPS = [
    (['pt > 500', 'pt > 600', 'pt > 650', 'pt > 750', 'pt > 850', 'pt > 900', 'pt > 1000',
      'pt > 1250', 'pt > 1500', 'pt > 1750', 'pt > 2000'],
     'already required by the ntuple (photon pT > 500 MeV)'),
    ([None, 'p > 3000', 'p > 5000', 'p > 7500', 'p > 10000', 'p > 15000', 'p > 20000'],
     'no photon p cut'),
    ([None, '2 < eta < 4.5'],
     'no photon pseudorapidity cut'),
]


def picked_masses(infile, mc_pids, tos_lines, muon_cuts, photon_cuts, points, pid, window,
                  max_events):
    """
    One pass over infile. Per point (a cut on every daughter with |pid| == pid, or None for no
    cut), the DTF mass of the candidate picked at random per event among those passing [the MC
    match to mc_pids], TOS on tos_lines, muon_cuts, photon_cuts and the point's cut, for the picks
    in `window` (xmin, xmax, nbins).

    Returns {point: numpy array of masses}.
    """
    xmin, xmax, _ = window
    in_window = f'{xmin:g} <= {MASS_BRANCH} <= {xmax:g}'   # the range np.histogram counts
    masses = {point: [] for point in points}
    chunks = cut_utils.iterate_branches(
        infile, selection.branches(MASS_BRANCH, tos_lines, mc_match=bool(mc_pids)),
        selection.STEP_SIZE, entry_stop=max_events)
    for i, tree in enumerate(chunks):
        tree['prt_tight_mu'] = cut_utils.align_muons(tree, 'prt_tight_mu')   # one entry per daughter
        tree, _ = cut_utils.drop_malformed(tree, tag_ref=MASS_BRANCH)
        steps, _ = selection.cut_steps(tree, MASS_BRANCH, tos_lines, mc_pids=mc_pids,
                                       muon_cuts=muon_cuts, photon_cuts=photon_cuts)
        for point in points:
            keep = steps[-1][1]
            if point is not None:
                daughter_ok = selection.daughter_masks(tree, [point], pid)[point]
                keep = keep & cut_utils.reduce(tree, daughter_ok, 'prt_idx_mom', how='all',
                                               target_ref=MASS_BRANCH)
            picked = cut_utils.random_candidate_mask(keep, selection.SEED + i)
            values = cut_utils.values(tree, MASS_BRANCH, picked)
            masses[point].append(values[selection.cut_mask(values, in_window)])
        print(f'[INFO] {infile}: chunk {i} done', file=sys.stderr)
    return {point: np.concatenate(chunk_masses) for point, chunk_masses in masses.items()}


def fit_chain(mc_masses, data_masses, channel, mc_tail_prior=None):
    """
    The fits of run_mass_fits.sh on one point: MC Gaussian (no background, sigma started at the
    channel's sigma_init) -> MC DCB (no background, sigma started at the Gaussian sigma; with
    mc_tail_prior, the 'fit' block of a results JSON, the tails started at its values and held
    under its NormalConstraint prior) -> data DCB + Chebyshev (sigma and tails started at the MC
    DCB values and held under NormalConstraint priors; after an invalid MC DCB, started at
    sigma_init and the default tails, with no prior). Every prior has its stdevs times the
    channel's prior_factor.

    Returns {'gauss_mc', 'dcb_mc', 'dcb'}: the result dicts of the three fits.
    """
    settings = CHANNELS[channel]
    mc_xmin, mc_xmax, mc_nbins = settings['mc_window']
    xmin, xmax, nbins = settings['data_window']
    factor = settings['prior_factor']
    no_background = {'n_bkg': 0.0, **fit_utils.BKG_INIT}

    gauss_mc, m_gauss = fit_gauss(mc_masses, xmin=mc_xmin, xmax=mc_xmax, nbins=mc_nbins,
                                  sigma_init=settings['sigma_init'], fixed_params=no_background)
    mc_prior = None
    mc_tails = (1.5, 2.0, 1.5, 2.0)   # the tail start values of driver_mass_fit.py
    if mc_tail_prior is not None:
        mc_prior = fit_utils.build_prior_from_result(mc_tail_prior, TAIL_PARAMS, factor=factor)
        mc_tails = mc_prior[0]
    dcb_mc, _ = fit_dcb(mc_masses, xmin=mc_xmin, xmax=mc_xmax, nbins=mc_nbins,
                        sigma_init=m_gauss.values['sigma'], alphaL_init=mc_tails[0],
                        nL_init=mc_tails[1], alphaR_init=mc_tails[2], nR_init=mc_tails[3],
                        tail_prior=mc_prior, fixed_params=no_background)

    # An invalid MC DCB gives no priors: the data DCB starts at sigma_init and the default tails
    sigma_prior, tail_prior = None, None
    sigma_init, (alphaL, nL, alphaR, nR) = settings['sigma_init'], (1.5, 2.0, 1.5, 2.0)
    if dcb_mc['fit']['valid']:
        sigma_prior = fit_utils.build_prior_from_result(dcb_mc['fit'], ['sigma'], factor=factor)
        tail_prior = fit_utils.build_prior_from_result(dcb_mc['fit'], TAIL_PARAMS, factor=factor)
        sigma_init, (alphaL, nL, alphaR, nR) = sigma_prior[0][0], tail_prior[0]
    dcb, _ = fit_dcb(data_masses, xmin=xmin, xmax=xmax, nbins=nbins,
                     sigma_init=sigma_init, alphaL_init=alphaL, nL_init=nL,
                     alphaR_init=alphaR, nR_init=nR, tail_prior=tail_prior,
                     sigma_prior=sigma_prior)
    for result in (gauss_mc, dcb_mc):
        result['meta']['fixed_params'] = no_background
    return {'gauss_mc': gauss_mc, 'dcb_mc': dcb_mc, 'dcb': dcb}


def s_over_sqrt_b(n_sig_sr, n_bkg_sr):
    """S / sqrt(B)."""
    return n_sig_sr / np.sqrt(n_bkg_sr)


def s_over_sqrt_s_plus_b(n_sig_sr, n_bkg_sr):
    """S / sqrt(S + B)."""
    return n_sig_sr / np.sqrt(n_sig_sr + n_bkg_sr)


# The figures of merit --fom chooses from
FOMS = {'sqrt_b': s_over_sqrt_b, 'sqrt_s_plus_b': s_over_sqrt_s_plus_b}


def signal_region_yields(dcb):
    """
    (n_sig_sr, n_bkg_sr) of a data DCB + Chebyshev result: the fitted signal and background in
    mean +- SR_SIGMAS sigma (inside the fit window).
    """
    values = {name: parameter['value'] for name, parameter in dcb['fit']['parameters'].items()}
    xmin, xmax = dcb['meta']['xmin'], dcb['meta']['xmax']
    edges = np.array([max(xmin, values['mean'] - SR_SIGMAS * values['sigma']),
                      min(xmax, values['mean'] + SR_SIGMAS * values['sigma'])])
    signal_cdf = fit_utils.dcb_cdf(edges, xmin, xmax, values['mean'], values['sigma'],
                                   values['alphaL'], values['nL'], values['alphaR'], values['nR'])
    background_cdf = fit_utils.cheb_cdf(edges, xmin, xmax, values['c0'], values['c1'])
    n_sig_sr = values['n_sig'] * (signal_cdf[1] - signal_cdf[0])
    n_bkg_sr = values['n_bkg'] * (background_cdf[1] - background_cdf[0])
    return n_sig_sr, n_bkg_sr


def sideband_background(masses, mean, sigma, window):
    """
    Count estimate of B: the masses (all in `window`, (xmin, xmax, nbins)) outside mean +-
    SIDEBAND_SIGMAS sigma, scaled to the width of mean +- SR_SIGMAS sigma.
    """
    xmin, xmax, _ = window
    low, high = mean - SIDEBAND_SIGMAS * sigma, mean + SIDEBAND_SIGMAS * sigma
    n_sideband = np.sum((masses < low) | (masses > high))
    return n_sideband * 2 * SR_SIGMAS * sigma / ((xmax - xmin) - (high - low))


def summary_row(row, chosen):
    """One summary.txt line of a point's row {'point', 'fits', 'valid', 'fit', 'count'} ('fit' and
    'count': {'n_sig_sr', 'n_bkg_sr', 'foms'} of each estimate), marked * if chosen."""
    data_fit = row['fits']['dcb']['fit']
    n_sig = data_fit['parameters']['n_sig']
    estimates = ''
    for estimate in ('fit', 'count'):
        values = row[estimate]
        estimates += (f"{values['foms']['sqrt_b']:11.2f} {values['foms']['sqrt_s_plus_b']:11.2f} "
                      f"{values['n_sig_sr']:12.0f} {values['n_bkg_sr']:12.0f} ")
    return (f"{'*' if chosen else ' '} {row['point'] or 'no cut':20s} {estimates}"
            f"{n_sig['value']:12.0f} "
            f"{n_sig['error']:9.0f} {data_fit['parameters']['n_bkg']['value']:12.0f} "
            f"{data_fit['chi2_per_ndof']:8.3f} "
            f"{row['fits']['dcb_mc']['fit']['parameters']['sigma']['value']:8.3f} "
            f"{row['valid']}")


def write_lines(path, lines):
    """Write `lines` to `path`, one per line."""
    with open(path, 'w') as f:
        f.write(''.join(f'{line}\n' for line in lines))


def main():
    parser = argparse.ArgumentParser(
        description='Stepwise scan of offline cuts by S / sqrt(S + B) of the data mass fit',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('--channel', required=True, choices=list(CHANNELS))
    parser.add_argument('--outdir', required=True, help='Directory for the results')
    parser.add_argument('--muon-cuts', nargs='+', default=None, metavar='CUT',
                        help='eta2mumugamma: the muon cuts of every point (the eta2mumu scan '
                             'result)')
    parser.add_argument('--mc-tail-prior', default=None, metavar='RESULTS_JSON',
                        help='eta2mumumumu: results JSON whose DCB tails are the prior of the MC '
                             'DCB (the eta2mumu MC-matched results_dcb.json)')
    parser.add_argument('--max-events', type=int, default=None,
                        help='Only read the first N events of each input (default: all)')
    parser.add_argument('--fom', choices=list(FOMS), default='sqrt_b',
                        help='Figure of merit that chooses each step: S / sqrt(B) (sqrt_b, the '
                             'default) or S / sqrt(S + B) (sqrt_s_plus_b); both are written')
    parser.add_argument('--max-points', type=int, default=None,
                        help='Only the first N points of each step (default: all)')
    args = parser.parse_args()
    if args.channel == 'eta2mumugamma' and args.muon_cuts is None:
        parser.error('--channel eta2mumugamma needs --muon-cuts')
    if args.channel == 'eta2mumumumu' and args.mc_tail_prior is None:
        parser.error('--channel eta2mumumumu needs --mc-tail-prior')
    os.makedirs(args.outdir, exist_ok=True)
    settings = CHANNELS[args.channel]
    mc_tail_prior = None
    if args.mc_tail_prior:
        with open(args.mc_tail_prior) as f:
            mc_tail_prior = json.load(f)['fit']

    # eta2mumu: muon steps on top of FIXED_MUON_CUTS; eta2mumugamma: photon steps on top of
    # --muon-cuts; eta2mumumumu: muon steps on top of FIXED_MUON_CUTS_4MU
    if args.channel == 'eta2mumu':
        muon_cuts, photon_cuts = list(FIXED_MUON_CUTS), []
        scan_steps, pid = MUON_STEPS, selection.MUON_PID
    elif args.channel == 'eta2mumugamma':
        muon_cuts, photon_cuts = list(args.muon_cuts), []
        scan_steps, pid = PHOTON_STEPS, selection.PHOTON_PID
    else:
        muon_cuts, photon_cuts = list(FIXED_MUON_CUTS_4MU), []
        scan_steps, pid = MUON_STEPS_4MU, selection.MUON_PID
    data_path = os.path.join(REPO, settings['data'])
    mc_path = os.path.join(REPO, settings['mc'])

    header = (f"  {'':20s} {'fit':-^49s} {'count':-^49s}\n"
              f"  {'cut':20s} {'S/sqrt(B)':>11s} {'S/sqrt(S+B)':>11s} {'S':>12s} {'B':>12s} "
              f"{'S/sqrt(B)':>11s} {'S/sqrt(S+B)':>11s} {'S':>12s} {'B':>12s} "
              f"{'n_sig':>12s} {'error':>9s} {'n_bkg':>12s} {'chi2/ndf':>8s} {'MC sigma':>8s} "
              f"valid")
    lines = [f'{args.channel}: S, B in mean +- {SR_SIGMAS:g} sigma; fit: of the data DCB fit; '
             f'count: S = the first point\'s fit S times the MC-matched candidates relative to it, '
             f'B = data candidates outside mean +- {SIDEBAND_SIGMAS:g} sigma scaled to '
             f'+- {SR_SIGMAS:g} sigma; * = chosen by {args.fom} of the {settings["choose_by"]} '
             f'estimate', '']
    for step, (cuts, note) in enumerate(scan_steps, start=1):
        points = cuts[:args.max_points]
        name = selection.parse_cut([cut for cut in cuts if cut][0])[0][0]
        step_dir = os.path.join(args.outdir, f'{step:02d}_{name}')
        print(f'[INFO] step {step}: {name}, on top of {muon_cuts + photon_cuts}', file=sys.stderr)

        # --- Masses of every point: one pass over the MC, one over the data ---
        mc_masses = picked_masses(mc_path, settings['mc_pids'], settings['tos_lines'],
                                  muon_cuts, photon_cuts, points, pid, settings['mc_window'],
                                  args.max_events)
        data_masses = picked_masses(data_path, None, settings['tos_lines'], muon_cuts,
                                    photon_cuts, points, pid, settings['data_window'],
                                    args.max_events)

        # --- Fit chain and F of every point; write the fit JSONs ---
        rows = []
        for point in points:
            fits = fit_chain(mc_masses[point], data_masses[point], args.channel, mc_tail_prior)
            n_sig_sr, n_bkg_sr = signal_region_yields(fits['dcb'])
            fit_estimate = {'n_sig_sr': n_sig_sr, 'n_bkg_sr': n_bkg_sr,
                            'foms': {fom: FOMS[fom](n_sig_sr, n_bkg_sr) for fom in FOMS}}
            valid = fits['dcb_mc']['fit']['valid'] and fits['dcb']['fit']['valid']
            # Count estimate, relative to the step's first point
            if not rows:
                first = {'n_sig_sr': n_sig_sr, 'n_mc': len(mc_masses[point]),
                         'mean': fits['dcb']['fit']['parameters']['mean']['value'],
                         'sigma': fits['dcb']['fit']['parameters']['sigma']['value']}
            count_sig = first['n_sig_sr'] * len(mc_masses[point]) / first['n_mc']
            count_bkg = sideband_background(data_masses[point], first['mean'], first['sigma'],
                                            settings['data_window'])
            count_estimate = {'n_sig_sr': count_sig, 'n_bkg_sr': count_bkg,
                              'foms': {fom: FOMS[fom](count_sig, count_bkg) for fom in FOMS}}
            point_cuts = [point] if point else []
            if pid == selection.MUON_PID:
                point_muon_cuts, point_photon_cuts = muon_cuts + point_cuts, photon_cuts
            else:
                point_muon_cuts, point_photon_cuts = muon_cuts, photon_cuts + point_cuts
            point_dir = os.path.join(step_dir, slug(point) if point else 'no_cut')
            os.makedirs(point_dir, exist_ok=True)
            for fit, result in fits.items():
                result['meta']['input_file'] = mc_path if fit.endswith('_mc') else data_path
                result['meta']['muon_cuts'] = point_muon_cuts
                result['meta']['photon_cuts'] = point_photon_cuts
                with open(os.path.join(point_dir, f'results_{fit}.json'), 'w') as f:
                    json.dump(result, f, indent=2)
            rows.append({'point': point, 'fits': fits, 'valid': valid, 'fit': fit_estimate,
                         'count': count_estimate})
            print(f"[INFO] {point or 'no cut'}: S/sqrt(B) fit "
                  f"{fit_estimate['foms']['sqrt_b']:.2f}, count "
                  f"{count_estimate['foms']['sqrt_b']:.2f}; valid {valid}", file=sys.stderr)

        # --- Choose the point of highest --fom of the channel's estimate, among those with valid
        # MC and data DCB fits for the fit estimate, among all for the count estimate; the first
        # (loosest) point wins ties ---
        choose_by = settings['choose_by']
        best = None
        for row in rows:
            eligible = row['valid'] or choose_by == 'count'
            if eligible and (best is None or row[choose_by]['foms'][args.fom]
                             > best[choose_by]['foms'][args.fom]):
                best = row
        if best is None:
            print(f'[WARN] step {step}: no point with valid MC and data DCB fits, no cut',
                  file=sys.stderr)
        elif best['point'] is not None:
            if pid == selection.MUON_PID:
                muon_cuts.append(best['point'])
            else:
                photon_cuts.append(best['point'])

        lines += [f'step {step}: {name}', header]
        lines += [summary_row(row, row is best) for row in rows]
        if best is rows[0]:
            lines.append(f'  chosen: the loosest point, {note}')
        lines.append('')
        write_lines(os.path.join(args.outdir, 'summary.txt'), lines)

    lines += ['muon cuts:'] + [f'  {cut}' for cut in muon_cuts]
    lines += ['photon cuts:'] + [f'  {cut}' for cut in photon_cuts]
    write_lines(os.path.join(args.outdir, 'summary.txt'), lines)
    write_lines(os.path.join(args.outdir, 'muon_cuts.txt'), muon_cuts)
    write_lines(os.path.join(args.outdir, 'photon_cuts.txt'), photon_cuts)
    print(f'[DONE] {args.outdir}: summary.txt, muon_cuts.txt, photon_cuts.txt', file=sys.stderr)


if __name__ == '__main__':
    main()
