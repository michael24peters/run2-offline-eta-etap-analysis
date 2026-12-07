"""
driver_sideband_fit.py

Background fit of the blinded eta' -> mu+ mu- study: a 2nd-order Chebyshev fit to the sidebands of
the sideband ntuple (src/root/sidebands.py), extrapolated into the blinded region:

    read ROOT → select → random candidate → fit_sideband → selection.json, results_sideband.json,
                                                           sideband_fit.png

The selection is driver_mass_fit's for eta -> mu+ mu- (selection.TOS_LINES, MUON_CUTS, then one
candidate per event picked at random, seed selection.SEED + chunk index); --muon-cuts replaces
the muon cuts. The fit window is [--xmin, --xmax] in --nbins bins, BLINDED left out of the
likelihood; BLINDED must start and end on bin edges.

results_sideband.json holds the fit_sideband result and an 'extrapolation' block: the background
candidates (n_bkg times the Chebyshev CDF difference) and their error from the fit covariance in
BLINDED (m_eta' +- 5 sigma, rounded outward) and in m_eta' +- 2 sigma, sigma the DCB sigma of
--sigma-from (a results_dcb.json); each with its range and number of sigma.

Usage:
    python src/fit/driver_sideband_fit.py ntuple/lhcb/eta2mumu/<production>/sidebands_etap.root \
        --outdir OUTDIR --sigma-from RESULTS_DCB_JSON
        [--xmin 870] [--xmax 980] [--nbins 220] [--muon-cuts CUT [CUT ...]] [--max-events N]
"""

import argparse
import json
import os
import sys

import awkward as ak
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'utils'))
sys.path.insert(0, os.path.join(_here, '..', 'plot'))
import cut_utils
import kinematics
import selection
from fit_sideband import background_count, fit_sideband
from plot_sideband_fit import plot_sideband_fit

# --- Settings ----------------------------------------------------------------

MASS_BRANCH = 'tag_dtf_m'        # the quantity being fit
BLINDED = (945.0, 970.0)         # [MeV], the eta' -> mu+ mu- signal region
BLINDED_N_SIGMA = 5              # BLINDED is m_eta' +- 5 sigma, rounded outward

parser = argparse.ArgumentParser(
    description="Chebyshev background fit to the sidebands of the eta' -> mu+ mu- blinded region",
    formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
parser.add_argument('infile', help='Sideband ntuple (src/root/sidebands.py)')
parser.add_argument('--outdir', required=True,
                    help='Directory for selection.json, results_sideband.json, sideband_fit.png')
parser.add_argument('--sigma-from', required=True,
                    help="results_dcb.json whose sigma sets the m_eta' +- 2 sigma window")
parser.add_argument('--xmin', type=float, default=870.0, help='Lower mass bound [MeV]')
parser.add_argument('--xmax', type=float, default=980.0, help='Upper mass bound [MeV]')
parser.add_argument('--nbins', type=int, default=220, help='Number of histogram bins')
parser.add_argument('--muon-cuts', nargs='+', default=None, metavar='CUT',
                    help="Muon cuts in place of selection.MUON_CUTS, e.g. 'pnn_mu > 0.95'")
parser.add_argument('--max-events', type=int, default=None,
                    help='Only read the first N events (default: all)')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
muon_cuts = selection.MUON_CUTS if args.muon_cuts is None else args.muon_cuts
branches = selection.branches(MASS_BRANCH, selection.TOS_LINES)

# --- Read and select, one chunk of selection.STEP_SIZE at a time ------------

drop_report, cutflow, mass_chunks = {}, {}, []
chunks = cut_utils.iterate_branches(args.infile, branches, selection.STEP_SIZE,
                                    entry_stop=args.max_events)
for i, tree in enumerate(chunks):
    tree['prt_tight_mu'] = cut_utils.align_muons(tree, 'prt_tight_mu')   # one entry per daughter
    tree, chunk_drop_report = cut_utils.drop_malformed(tree, tag_ref=MASS_BRANCH)
    steps, _ = selection.cut_steps(tree, MASS_BRANCH, selection.TOS_LINES, muon_cuts=muon_cuts,
                                   photon_cuts=[])
    picked = cut_utils.random_candidate_mask(steps[-1][1], selection.SEED + i)
    mass_chunks.append(cut_utils.values(tree, MASS_BRANCH, picked))  # <- awkward → numpy
    drop_report = cut_utils.add_counts(drop_report, chunk_drop_report)
    cutflow = cut_utils.add_counts(cutflow, {label: int(ak.sum(mask)) for label, mask in steps})
    print(f"[INFO] chunk {i}: {drop_report['read']} events read", file=sys.stderr)
masses = np.concatenate(mass_chunks)
cutflow = list(cutflow.items())
cutflow.append(('random candidates', len(masses)))
for label, n in cutflow:
    print(f'[INFO]   {label:24s} {n:9d}', file=sys.stderr)

selection_json = {
    'meta': {
        'input_file': args.infile,
        'mass_branch': MASS_BRANCH,
        'selection': {
            'tos': selection.TOS_LINES,
            'muon_cuts': muon_cuts,
            'random_candidate': {'seed': selection.SEED, 'step_size': selection.STEP_SIZE},
            'max_events': args.max_events,
        },
    },
    'selection_report': {
        'events': drop_report,
        'cutflow': [{'cut': label, 'candidates': n} for label, n in cutflow],
    },
}
selection_path = os.path.join(args.outdir, 'selection.json')
with open(selection_path, 'w') as f:
    json.dump(selection_json, f, indent=2)
print(f'[DONE] JSON saved to: {selection_path}', file=sys.stderr)

# --- Fit and extrapolate -----------------------------------------------------

result, m = fit_sideband(masses, args.xmin, args.xmax, args.nbins, BLINDED)
result['meta']['input_file'] = args.infile

with open(args.sigma_from) as f:
    sigma = json.load(f)['fit']['parameters']['sigma']['value']
# (low, high, n_sigma) of each window
windows = [(*BLINDED, BLINDED_N_SIGMA),
           (kinematics.M_ETA_PRIME - 2.0 * sigma, kinematics.M_ETA_PRIME + 2.0 * sigma, 2)]
result['meta']['sigma_from'] = args.sigma_from
result['meta']['sigma'] = sigma
result['extrapolation'] = []
for low, high, n_sigma in windows:
    count, error = background_count(m, args.xmin, args.xmax, low, high)
    result['extrapolation'].append({'low': low, 'high': high, 'n_sigma': n_sigma,
                                    'n_bkg': count, 'error': error})
    print(f'[INFO] background in {low:.2f}-{high:.2f} MeV: {count:.0f} ± {error:.0f}',
          file=sys.stderr)

# --- Write -------------------------------------------------------------------

json_path = os.path.join(args.outdir, 'results_sideband.json')
with open(json_path, 'w') as f:
    json.dump(result, f, indent=2)
print(f'[DONE] JSON saved to: {json_path}', file=sys.stderr)
plot_sideband_fit(result, os.path.join(args.outdir, 'sideband_fit.png'))
