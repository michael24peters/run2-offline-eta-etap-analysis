"""
scan_cuts.py

Stepwise scan of offline cuts by S / sqrt(S + B) of the data mass fit (S / sqrt(B) and the count
estimate are written too):

    for each step (one quantity):
        one pass over the data and two over the MC: per point (the step's cuts), the mass of the
        random candidate per event among those passing [MC match], TOS, the cuts chosen so far
        and the point's cut
        per point: MC Gaussian -> MC DCB -> data DCB + Chebyshev with the MC sigma and tails as
        priors (the chain of run_mass_fits.sh), and both figures of merit of both estimates
        the point with the highest fit S / sqrt(S + B) whose MC DCB and data DCB fits are valid
        joins every later step; None adds no cut. The MC Gaussian only starts the MC DCB sigma,
        so its validity does not count (a signal-only Gaussian does not describe the tails).

The first point of each step is its loosest: the requirement the trigger or the ntuple already
applies, or None (no cut) for a quantity with no requirement in place; the summary notes which
when that point is chosen.

--channel eta2mumu scans MUON_STEPS (cuts on every muon) on top of FIXED_MUON_CUTS. --channel
eta2mumugamma scans PHOTON_STEPS (cuts on every photon) on top of the muon cuts of --muon-cuts.
--channel eta2mumumumu scans MUON_STEPS_4MU on top of FIXED_MUON_CUTS_4MU, its MC DCB tails under
the prior of --mc-tail-prior (the eta2mumu MC-matched results_dcb.json, as run_mass_fits.sh). Each
cut is a string such as 'pnn_mu > 0.9' or '0 <= ip_chi2 < 6' (selection.parse_cut). The inputs,
MC (MC-matched, the first cut), TOS lines, windows, bins, Gaussian sigma start and prior factor
of each channel are in CHANNELS.

Each pass reads the branches of driver_mass_fit.py (selection.branches) in chunks of
selection.STEP_SIZE, the random candidate of chunk i picked with seed selection.SEED + i, so a
point with the selection of a driver_mass_fit.py run gives that run's masses and fits. Only the
masses in the fit window are kept; the fits histogram only the window.

Two estimates of S and B of a step's points, each over the whole data window:
    fit     the fitted signal and background yields (n_sig, n_bkg) of the point's data DCB fit,
            with their errors
    count   the second MC pass, with no MC match: the candidate picked at random per event among
            those passing TOS and the cuts; S: the picks MC-matched to the signal decay, B: the
            picks not MC-matched
            TODO: B from minimum-bias samples; signal MC holds no background from non-signal
            events, so this B is far below the data background

Writes into --outdir:
    <NN>_<quantity>/<point>/results_gauss_mc.json, results_dcb_mc.json, results_dcb.json
    summary.md          one markdown table per step, one row per point: S / sqrt(B),
                        S / sqrt(S + B), S, B of both estimates (fit S and B with errors),
                        chi2/ndf (data), validity of the MC DCB and data DCB fits; the chosen row in
                        bold, with a note when it is the requirement already in place
    muon_cuts.txt       the final muon cuts, one per line
    photon_cuts.txt     the final photon cuts, one per line

Usage:
    python src/ana/scan_cuts.py --channel eta2mumu --outdir OUTDIR [--max-events N]
        [--max-points N]
    python src/ana/scan_cuts.py --channel eta2mumugamma --muon-cuts CUT [CUT ...] --outdir OUTDIR
        [--max-events N] [--max-points N]
    python src/ana/scan_cuts.py --channel eta2mumumumu --mc-tail-prior RESULTS_JSON
        --outdir OUTDIR [--max-events N] [--max-points N]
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
import bkg_utils
import cut_utils
import fit_utils
import selection
from fit_dcb import TAIL_PARAMS, fit_dcb
from fit_gauss import fit_gauss
from plot_cut_steps import slug

REPO = os.path.normpath(os.path.join(_here, '..', '..'))

# --- Settings ----------------------------------------------------------------

MASS_BRANCH = 'tag_dtf_m'

# Inputs (relative to the repository), MC-matched daughter PIDs, TOS lines, fit windows (xmin,
# xmax, nbins) [MeV], Gaussian sigma start [MeV] and the stdev factor of the MC sigma and tail
# priors of each channel, as run_mass_fits.sh and driver_mass_fit.py; eta2mumugamma MC: phsp
# (generator photon pT > 0.5 GeV)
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
    },
}

# eta -> mu+ mu-: muon cuts at every point (acceptance, IsMuonTight), then one step per quantity,
# in order: (points, note). The first point is the loosest: the requirement already in place, or
# None (no cut) where none is; the note says which, for the summary. Every cut applies to every
# muon.
FIXED_MUON_CUTS = ['2 < eta < 4.5', 'tight_mu > 0.5']
MUON_STEPS = [
    (['pnn_mu > 0.8', 'pnn_mu > 0.85', 'pnn_mu > 0.9', 'pnn_mu > 0.925'],
     'already required by Hlt2ExoticaPrmptDiMuonTurbo (ProbNNmu > 0.8)'),
    ([None, '0 <= ip_chi2 < 10', '0 <= ip_chi2 < 8', '0 <= ip_chi2 < 6'],
     'no offline IPchi2 cut (Hlt2ExoticaPrmptDiMuonTurbo requires IPchi2 < 6 of the smaller-IPchi2 '
     'muon only)'),
    (['pt > 500', 'pt > 650', 'pt > 800', 'pt > 950'],
     'already required by Hlt1DiMuonNoIP, Hlt2ExoticaPrmptDiMuonTurbo and the ntuple '
     '(pT > 500 MeV)'),
    (['p > 10000', 'p > 11000', 'p > 12500'],
     'already required by Hlt1DiMuonNoIP and Hlt2ExoticaPrmptDiMuonTurbo (p > 10 GeV)'),
    (['prb_ghost < 0.2', 'prb_ghost < 0.1', 'prb_ghost < 0.05', 'prb_ghost < 0.03'],
     'already required by Hlt1DiMuonNoIP (ghost probability < 0.2)'),
]
# eta -> 4mu: ghost probability first, then as MUON_STEPS, every cut on all four muons. The first
# points are the ntuple's requirements on every muon (the trigger lines need only two of the four).
FIXED_MUON_CUTS_4MU = ['2 < eta < 4.5']
MUON_STEPS_4MU = [
    (['prb_ghost < 0.4', 'prb_ghost < 0.2', 'prb_ghost < 0.15', 'prb_ghost < 0.1',
      'prb_ghost < 0.075', 'prb_ghost < 0.05', 'prb_ghost < 0.03', 'prb_ghost < 0.02'],
     'already required by the HLT2 reconstruction (ghost probability < 0.4)'),
    (['pnn_mu > 0.4', 'pnn_mu > 0.5', 'pnn_mu > 0.6'],
     'already required by the ntuple (ProbNNmu > 0.4)'),
    ([None, '0 <= ip_chi2 < 25', '0 <= ip_chi2 < 16', '0 <= ip_chi2 < 9', '0 <= ip_chi2 < 6'],
     'no offline IPchi2 cut'),
    (['pt > 250', 'pt > 300', 'pt > 350', 'pt > 400'],
     'already required by the ntuple (pT > 250 MeV)'),
    (['p > 3000', 'p > 3500', 'p > 4000', 'p > 4500', 'p > 5000'],
     'already required by the ntuple (p > 3 GeV)'),
    ([None, 'tight_mu > 0.5'],
     'no IsMuonTight cut'),
]
# eta -> mu+ mu- gamma: one step per photon quantity, in order, as MUON_STEPS
# TODO: add isnoth and isnote steps once the next analysis production (MC and data) holds the
# photon branches prt_isnoth and prt_isnote
PHOTON_STEPS = [
    (['pt > 500', 'pt > 600', 'pt > 650', 'pt > 750', 'pt > 850', 'pt > 1000'],
     'already required by the ntuple (photon pT > 500 MeV)'),
    ([None, 'p > 3000', 'p > 5000', 'p > 7500', 'p > 10000'],
     'no photon p cut'),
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


def mc_counts(infile, mc_pids, tos_lines, muon_cuts, photon_cuts, points, pid, window,
              max_events):
    """
    One pass over the MC infile with no MC match. Per point (a cut on every daughter with |pid| ==
    pid, or None for no cut), the candidate picked at random per event among those passing TOS on
    tos_lines, muon_cuts, photon_cuts and the point's cut, for the picks in `window` (xmin, xmax,
    nbins): counted as signal when MC-matched to eta -> mc_pids, as background otherwise.

    Returns {point: (n_signal, n_background)}.
    """
    xmin, xmax, _ = window
    in_window = f'{xmin:g} <= {MASS_BRANCH} <= {xmax:g}'   # the range np.histogram counts
    counts = {point: [0, 0] for point in points}
    chunks = cut_utils.iterate_branches(
        infile, selection.branches(MASS_BRANCH, tos_lines, mc_match=True),
        selection.STEP_SIZE, entry_stop=max_events)
    for i, tree in enumerate(chunks):
        tree['prt_tight_mu'] = cut_utils.align_muons(tree, 'prt_tight_mu')   # one entry per daughter
        tree, _ = cut_utils.drop_malformed(tree, tag_ref=MASS_BRANCH)
        steps, _ = selection.cut_steps(tree, MASS_BRANCH, tos_lines, mc_pids=None,
                                       muon_cuts=muon_cuts, photon_cuts=photon_cuts)
        tree['tag_mc_matched'] = bkg_utils.signal_candidate_mask(
            tree, selection.MOTHER_PID, mc_pids, target_ref=MASS_BRANCH)
        for point in points:
            keep = steps[-1][1]
            if point is not None:
                daughter_ok = selection.daughter_masks(tree, [point], pid)[point]
                keep = keep & cut_utils.reduce(tree, daughter_ok, 'prt_idx_mom', how='all',
                                               target_ref=MASS_BRANCH)
            picked = cut_utils.random_candidate_mask(keep, selection.SEED + i)
            masses = cut_utils.values(tree, MASS_BRANCH, picked)
            picked_matched = cut_utils.values(tree, 'tag_mc_matched', picked)
            picked_matched = picked_matched[selection.cut_mask(masses, in_window)]
            counts[point][0] += int(np.sum(picked_matched))
            counts[point][1] += int(np.sum(~picked_matched))
        print(f'[INFO] {infile}: chunk {i} done (no MC match)', file=sys.stderr)
    return {point: tuple(point_counts) for point, point_counts in counts.items()}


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


def s_over_sqrt_b(signal, background):
    """S / sqrt(B)."""
    return signal / np.sqrt(background)


def s_over_sqrt_s_plus_b(signal, background):
    """S / sqrt(S + B)."""
    return signal / np.sqrt(signal + background)


# The figures of merit of every estimate; FOM chooses, from the fit estimate
FOMS = {'sqrt_b': s_over_sqrt_b, 'sqrt_s_plus_b': s_over_sqrt_s_plus_b}
FOM = 'sqrt_s_plus_b'

# summary.md table header: one column per figure of merit and yield of each estimate
TABLE_HEADER = ['| Cut | fit S/√B | fit S/√(S+B) | fit S | fit S error | fit B | fit B error '
                '| count S/√B | count S/√(S+B) | count S | count B | χ²/ndf | valid |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: '
                '| ---: | --- |']


def short_cut(cut):
    """A cut without its quantity, for the tables: 'pnn_mu > 0.8' -> '> 0.8', '2 < eta < 4.5' ->
    '(2, 4.5)', '0 <= ip_chi2 < 10' -> '[0, 10)', None -> 'no cut'."""
    if cut is None:
        return 'no cut'
    conditions = selection.parse_cut(cut)
    if len(conditions) == 1:
        _, op, threshold = conditions[0]
        return f'{op} {threshold:g}'
    (_, low_op, low), (_, high_op, high) = conditions
    return f"{'(' if low_op == '>' else '['}{low:g}, {high:g}{')' if high_op == '<' else ']'}"


def summary_row(row, chosen):
    """One summary.md table row of a point's row {'point', 'fits', 'valid', 'fit', 'count'} ('fit'
    and 'count': {'signal', 'background', 'foms'} of each estimate), in bold if chosen."""
    parameters = row['fits']['dcb']['fit']['parameters']
    fit, count = row['fit'], row['count']
    cells = [f"`{short_cut(row['point'])}`",
             f"{fit['foms']['sqrt_b']:.2f}", f"{fit['foms']['sqrt_s_plus_b']:.2f}",
             f"{fit['signal']:,.0f}", f"{parameters['n_sig']['error']:,.0f}",
             f"{fit['background']:,.0f}", f"{parameters['n_bkg']['error']:,.0f}",
             f"{count['foms']['sqrt_b']:.2f}", f"{count['foms']['sqrt_s_plus_b']:.2f}",
             f"{count['signal']:,}", f"{count['background']:,}",
             f"{row['fits']['dcb']['fit']['chi2_per_ndof']:.3f}", str(row['valid'])]
    if chosen:
        cells = [f'**{cell}**' for cell in cells]
    return '| ' + ' | '.join(cells) + ' |'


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

    xmin, xmax, _ = settings['data_window']
    lines = [f'## {args.channel}', '',
             f'- **fit S**, **fit B**: n_sig and n_bkg of the data DCB fit over the whole fit '
             f'window ({xmin:g}–{xmax:g} MeV), with their errors.',
             f'- **count S**, **count B**: signal MC, one random candidate per event among those '
             f'passing TOS and the cuts (no MC match), in the same window: MC-matched (S) and not '
             f'MC-matched (B).', '']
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
        counts = mc_counts(mc_path, settings['mc_pids'], settings['tos_lines'], muon_cuts,
                           photon_cuts, points, pid, settings['data_window'], args.max_events)

        # --- Fit chain and F of every point; write the fit JSONs ---
        rows = []
        for point in points:
            fits = fit_chain(mc_masses[point], data_masses[point], args.channel, mc_tail_prior)
            # Fit estimate: the data fit's yields over the whole data window
            fit_sig = fits['dcb']['fit']['parameters']['n_sig']['value']
            fit_bkg = fits['dcb']['fit']['parameters']['n_bkg']['value']
            fit_estimate = {'signal': fit_sig, 'background': fit_bkg,
                            'foms': {fom: FOMS[fom](fit_sig, fit_bkg) for fom in FOMS}}
            valid = fits['dcb_mc']['fit']['valid'] and fits['dcb']['fit']['valid']
            # Count estimate: MC-matched and not MC-matched picks over the whole data window
            count_sig, count_bkg = counts[point]
            count_estimate = {'signal': count_sig, 'background': count_bkg,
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
            print(f"[INFO] {point or 'no cut'}: S/sqrt(S+B) fit "
                  f"{fit_estimate['foms'][FOM]:.2f}, count "
                  f"{count_estimate['foms'][FOM]:.2f}; valid {valid}", file=sys.stderr)

        # --- Choose the point of highest FOM of the fit estimate, among those with valid MC and
        # data DCB fits; the first (loosest) point wins ties ---
        best = None
        for row in rows:
            if row['valid'] and (best is None
                                 or row['fit']['foms'][FOM] > best['fit']['foms'][FOM]):
                best = row
        if best is None:
            print(f'[WARN] step {step}: no point with valid MC and data DCB fits, no cut',
                  file=sys.stderr)
        elif best['point'] is not None:
            if pid == selection.MUON_PID:
                muon_cuts.append(best['point'])
            else:
                photon_cuts.append(best['point'])

        prefix = 'photon ' if pid == selection.PHOTON_PID else ''
        lines += [f'### {prefix}{name}', ''] + TABLE_HEADER
        lines += [summary_row(row, row is best) for row in rows]
        if best is rows[0]:
            lines += ['', f'Chosen: the loosest point, {note}.']
        lines.append('')
        write_lines(os.path.join(args.outdir, 'summary.md'), lines)

    write_lines(os.path.join(args.outdir, 'muon_cuts.txt'), muon_cuts)
    write_lines(os.path.join(args.outdir, 'photon_cuts.txt'), photon_cuts)
    print(f'[DONE] {args.outdir}: summary.md, muon_cuts.txt, photon_cuts.txt', file=sys.stderr)


if __name__ == '__main__':
    main()
