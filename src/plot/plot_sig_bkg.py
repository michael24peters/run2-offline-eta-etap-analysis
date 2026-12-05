"""
plot_sig_bkg.py

Each muon quantity of MUON_QUANTITIES, and each photon quantity of PHOTON_QUANTITIES when the decay
has a photon (22 in --mc-match), in signal MC with no cut, split by the MC match into signal
(MC-matched candidates: every daughter matched to a daughter of a generated eta -> --mc-match
decay, bkg_utils.signal_candidate_mask) and background (every other candidate of the same file),
each bin the fraction of its entries (stacked: the counts). The proposed cut on each quantity is a dashed line labelled
'Proposed cut (<conditions>)': the cut of the channel's muon (photon) cuts where they cut the
quantity, otherwise the requirement already in place on every muon (photon): REQUIRED_CUTS,
REQUIRED_CUTS_4MU, REQUIRED_PHOTON_CUTS. The muon cuts are selection.MUON_CUTS_4MU for an
eta2mumumumu path and selection.MUON_CUTS otherwise, unless --muon-cuts replaces them; the photon
cuts are selection.PHOTON_CUTS.

    <quantity>.png          one entry per muon daughter
    <quantity>_min.png      one entry per candidate, the smallest value of its muons, for each
                            quantity of REQUIRED_MIN_CUTS (not eta2mumumumu), its cut drawn
    photon_<quantity>.png   one entry per photon daughter (one per candidate)
    *_stacked.png           the same, signal stacked on background, in counts
    *_log.png               the same with a log y axis
    cuts.json               the cuts: {"muon_cuts": [...], "photon_cuts": [...],
                            "proposed_cuts": {quantity: cut},
                            "proposed_photon_cuts": {quantity: cut},
                            "required_min_cuts": {quantity: cut}}

The input is read one chunk of selection.STEP_SIZE at a time (cut_utils.iterate_branches). The
fraction of signal and background passing each cut is printed. Every figure carries
plot_style.sample_label of MC.

Usage:
    python src/plot/plot_sig_bkg.py MC --mc-match PID [PID ...] --outdir OUTDIR \
        [--muon-cuts CUT [CUT ...]]
"""

import argparse
import json
import os
import sys

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'utils'))
import bkg_utils
import cut_utils
import plot_style
import plot_utils
import selection

MASS_BRANCH = 'tag_dtf_m'   # the branch defining the candidates

# Requirements already in place on every muon, drawn where the channel's muon cuts do not cut the
# quantity. eta -> mu+ mu- (gamma): Hlt1DiMuonNoIP (pT > 500 MeV, p > 10 GeV, ghost probability
# < 0.2). eta -> 4mu: the ntuple (ProbNNmu > 0.4, pT > 250 MeV, p > 3 GeV). The online IPchi2 < 6
# of Hlt2ExoticaPrmptDiMuonTurbo applies to the smaller-IPchi2 muon only: REQUIRED_MIN_CUTS.
# pt and p in MeV.
REQUIRED_CUTS = ['pt > 500', 'p > 10000', 'prb_ghost < 0.2']
REQUIRED_CUTS_4MU = ['pnn_mu > 0.4', 'pt > 250', 'p > 3000']
# Requirements on the smallest value of each candidate's muons, eta -> mu+ mu- (gamma):
# Hlt2ExoticaPrmptDiMuonTurbo MINTREE(BPVIPCHI2()) < 6
REQUIRED_MIN_CUTS = {'ip_chi2': 'ip_chi2 < 6'}
# Requirement already in place on every photon, drawn where selection.PHOTON_CUTS does not cut the
# quantity: the ntuple (pT > 500 MeV)
REQUIRED_PHOTON_CUTS = ['pt > 500']

# Muon quantities plotted (selection.quantity names): x axis name, unit ('' for none, None for a
# 0/1 flag), histogram range, number of bins
MUON_QUANTITIES = {
    'pnn_mu':    ('ProbNNmu',              '',    (0, 1),        50),
    'tight_mu':  ('IsMuonTight',           None,  (-0.5, 1.5),   2),
    'eta':       (r'$\eta$',               '',    (1.5, 5.5),    40),
    'ip_chi2':   (r'IP $\chi^2$',          '',    (0, 30),       60),
    'pt':        (r'$p_\mathrm{T}$',       'MeV', (0, 5000),     50),
    'p':         (r'$p$',                  'MeV', (0, 100000),   100),
    'prb_ghost': ('Ghost probability',     '',    (0, 0.4),      40),
}
# Photon quantities plotted, as MUON_QUANTITIES
PHOTON_QUANTITIES = {
    'pt':        (r'Photon $p_\mathrm{T}$', 'MeV', (0, 5000),     50),
    'p':         (r'Photon $p$',            'MeV', (0, 100000),   100),
}


def daughter_values(tree, keep, values, how, pid):
    """
    (`values` (daughter level) per daughter of |PID| `pid`, their `how` ('min' or 'max') over each
    candidate's daughters of that PID, or None for how None) of the candidates where `keep`, as
    flat numpy arrays.
    """
    has_pid = abs(tree['prt_pid']) == pid
    # Candidate -> daughter: each daughter takes its candidate's `keep` (prt_idx_mom), daughters of
    # another PID dropped. One event, candidate 0 kept, candidate 1 not, pid 13:
    #     keep          = [[T, F]]
    #     prt_idx_mom   = [[0, 0, 0, 1, 1, 1]]
    #     prt_pid       = [[-13, 13, 22, -13, 13, 22]]
    #     daughter_keep = [[T, T, F, F, F, F]]
    daughter_keep = cut_utils.follow(tree, keep, 'prt_idx_mom') & has_pid
    # One entry per daughter of a kept candidate. prt_* holds the daughters of every candidate, so a
    # track or photon in several candidates enters once per candidate.
    per_daughter = ak.to_numpy(ak.flatten(values[daughter_keep]))
    if how is None:
        return per_daughter, None
    # A daughter of another PID takes the value that never sets the min or max
    neutral = np.inf if how == 'min' else -np.inf
    pid_branch = ak.where(has_pid, values, neutral)
    # Daughter -> candidate: the min or max over each candidate's daughters, e.g. how='min':
    #     pid_branch    = [[0.9, 0.7, inf, 0.3, 0.8, inf]]
    #     per_candidate = [[0.7, 0.3]]
    per_candidate = cut_utils.reduce(tree, pid_branch, 'prt_idx_mom', how=how,
                                     target_ref=MASS_BRANCH)
    return per_daughter, ak.to_numpy(ak.flatten(per_candidate[keep]))


def read_values(path, mc_match, species, min_quantities):
    """
    {'signal' | 'background': {pid: {quantity: (per daughter, per candidate)}}} of daughter_values
    for every quantity of each daughter species of `species` ({pid: quantities}, e.g.
    {13: MUON_QUANTITIES}), for the candidates of `path` MC-matched to eta -> `mc_match` (signal)
    and the rest (background), read in chunks, as float32 numpy arrays. Per candidate: the min
    over the candidate's muons for the muon quantities in `min_quantities`, None otherwise.
    """
    branches = [MASS_BRANCH, 'prt_idx_mom'] + selection.MUON_CUT_BRANCHES + selection.MC_BRANCHES
    chunks = {}
    for name in ('signal', 'background'):
        chunks[name] = {pid: {quantity: ([], []) for quantity in quantities}
                        for pid, quantities in species.items()}
    for tree in cut_utils.iterate_branches(path, branches, selection.STEP_SIZE):
        tree['prt_tight_mu'] = cut_utils.align_muons(tree, 'prt_tight_mu')   # one entry per daughter
        tree, _ = cut_utils.drop_malformed(tree, tag_ref=MASS_BRANCH)
        # MC match, one bool per candidate. A daughter is a signal daughter when its generator
        # particle (prt_idx_gen) has its reco PID (mc_pid) and its mother (mc_idx_mom) is a
        # generated eta (MOTHER_PID) decaying to exactly `mc_match`; a candidate is signal when
        # every daughter is (reduce how='all' over prt_idx_mom):
        #     prt_idx_mom     = [[0, 0, 1, 1]]
        #     signal daughter = [[T, T, T, F]]   the last muon: no match, other PID or other mother
        #     signal          = [[T, F]]
        signal = bkg_utils.signal_candidate_mask(tree, selection.MOTHER_PID, mc_match,
                                                 target_ref=MASS_BRANCH)
        valid = selection.valid_ip_chi2_mask(tree, MASS_BRANCH)
        for pid, quantities in species.items():
            for quantity in quantities:
                if pid == selection.MUON_PID and quantity in min_quantities:
                    how = 'min'
                else:
                    how = None
                # One value per daughter (every PID), split below by candidate and PID
                values = selection.quantity(tree, quantity)
                # Background: every candidate that is not signal
                for name, keep in (('signal', signal & valid), ('background', ~signal & valid)):
                    per_daughter, per_candidate = daughter_values(tree, keep, values, how, pid)
                    chunks[name][pid][quantity][0].append(per_daughter.astype(np.float32))
                    if per_candidate is not None:
                        chunks[name][pid][quantity][1].append(per_candidate.astype(np.float32))
    values = {}
    for name, by_pid in chunks.items():
        values[name] = {}
        for pid, quantities in by_pid.items():
            values[name][pid] = {}
            for quantity, (per_daughter, per_candidate) in quantities.items():
                values[name][pid][quantity] = (
                    np.concatenate(per_daughter),
                    np.concatenate(per_candidate) if per_candidate else None)
    return values


def plot(signal, background, edges, cut, xlabel, ylabel, sample, path, stacked=False):
    """`signal` and `background` histogrammed over `edges`: superimposed, each bin the fraction of
    its entries, or with `stacked` signal stacked on background in counts. Each threshold of the
    cut string `cut` (or None) a dashed line with one legend entry 'Proposed cut (<conditions>)',
    the text `sample` in the upper left; `path` and `path` with _log."""
    signal_label = f'Signal, MC-matched ({len(signal)})'
    background_label = f'Background, not MC-matched ({len(background)})'
    for logy, suffix in ((False, ''), (True, '_log')):
        fig, ax = plt.subplots()
        if stacked:
            # Signal drawn last, so on top of the stack
            counts, _, _ = ax.hist(
                [background, signal], bins=edges, stacked=True, histtype='stepfilled',
                color=[plot_style.COLORS['background'], plot_style.COLORS['fit']],
                label=[background_label, signal_label])
            top = counts[-1].max()
        else:
            # Each entry weighs 1 / (number of entries): each bin is a fraction, to compare shapes
            signal_fraction, _, _ = ax.hist(signal, bins=edges,
                                            weights=np.full(len(signal), 1 / len(signal)),
                                            histtype='step', linewidth=1.5,
                                            color=plot_style.COLORS['fit'], label=signal_label)
            background_fraction, _, _ = ax.hist(
                background, bins=edges, weights=np.full(len(background), 1 / len(background)),
                histtype='step', linewidth=1.5, color=plot_style.COLORS['background'],
                label=background_label)
            top = max(signal_fraction.max(), background_fraction.max())
        if cut is not None:
            conditions = selection.parse_cut(cut)
            label = ', '.join(f'{op} {threshold:g}' for _, op, threshold in conditions)
            label = f'Proposed cut ({label})'
            for _, _, threshold in conditions:
                ax.axvline(threshold, color=plot_style.COLORS['reference'], linestyle='--',
                           label=label)
                label = None   # one legend entry for both lines of a range
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plot_style.style_axes(ax)
        # Legend order: signal, background, cut
        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(signal_label), labels.index(background_label)]
        order += [index for index in range(len(labels)) if index not in order]
        legend = ax.legend([handles[index] for index in order],
                           [labels[index] for index in order], loc='upper right', frameon=True,
                           fancybox=False, edgecolor='none', framealpha=1)
        sample_box = plot_style.add_stats_box(ax, '', sample=sample)
        if logy:
            ax.set_yscale('log')
            plot_style.reserve_top_margin(ax, top, [sample_box, legend], ymin=ax.get_ylim()[0],
                                          growth=2.0, max_iter=12)
        else:
            plot_style.reserve_top_margin(ax, top, [sample_box, legend])
            if stacked:
                plot_style.format_y_axis(ax)   # count axis tick labels
        plot_style.save_plot(fig, path.replace('.png', f'{suffix}.png'))
        plt.close(fig)


def print_passing(cut, entries, signal, background):
    """Print the fraction of the `signal` and `background` values (`entries`, e.g. 'muons')
    passing `cut`."""
    signal_pass = np.mean(selection.cut_mask(signal, cut))
    background_pass = np.mean(selection.cut_mask(background, cut))
    print(f'[INFO] {cut:20s} {entries:14s}: signal {signal_pass:.3f}, '
          f'background {background_pass:.3f}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description='Muon and photon quantities in MC, MC-matched signal against background, '
                    'no cut',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('mc', help='Signal MC ROOT file, or a quoted glob of them')
    parser.add_argument('--mc-match', nargs='+', type=int, required=True, metavar='PID',
                        help='Signal: candidates MC-matched to eta -> these daughter PIDs')
    parser.add_argument('--outdir', required=True, help='Directory for the PNGs')
    parser.add_argument('--muon-cuts', nargs='+', default=None, metavar='CUT',
                        help='Proposed muon cuts (default: selection.MUON_CUTS, or MUON_CUTS_4MU '
                             'for an eta2mumumumu path)')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    is_4mu = 'eta2mumumumu' in args.mc.split('/')
    muon_cuts = selection.MUON_CUTS_4MU if is_4mu else selection.MUON_CUTS
    if args.muon_cuts is not None:
        muon_cuts = args.muon_cuts
    required_cuts = REQUIRED_CUTS_4MU if is_4mu else REQUIRED_CUTS
    has_photon = selection.PHOTON_PID in args.mc_match
    photon_cuts = selection.PHOTON_CUTS if has_photon else []
    required_photon_cuts = REQUIRED_PHOTON_CUTS if has_photon else []
    # {quantity: cut} per species; a muon (photon) cut replaces the requirement on the same quantity
    cuts = {selection.parse_cut(cut)[0][0]: cut for cut in required_cuts + muon_cuts}
    photon_proposed = {selection.parse_cut(cut)[0][0]: cut
                       for cut in required_photon_cuts + photon_cuts}
    # The prompt dimuon line's requirement on the smaller-IPchi2 muon; eta -> 4mu has no such
    # requirement
    min_cuts = {} if is_4mu else REQUIRED_MIN_CUTS

    # Daughter species plotted: (pid, y axis entries, file name prefix, quantities, proposed cuts)
    species = [(selection.MUON_PID, 'muons', '', MUON_QUANTITIES, cuts)]
    if has_photon:
        species.append((selection.PHOTON_PID, 'photons', 'photon_', PHOTON_QUANTITIES,
                        photon_proposed))
    values = read_values(args.mc, args.mc_match,
                         {pid: quantities for pid, _, _, quantities, _ in species}, min_cuts)

    plot_utils.apply_font()
    sample = plot_style.sample_label(args.mc)
    for pid, daughters, prefix, quantities, proposed in species:
        for quantity, (name, unit, limits, nbins) in quantities.items():
            edges = np.linspace(limits[0], limits[1], nbins + 1)
            unit_suffix = f' [{unit}]' if unit else ''
            signal_daughter, signal_candidate = values['signal'][pid][quantity]
            background_daughter, background_candidate = values['background'][pid][quantity]
            for entries, signal, background, cut, xlabel, filename in (
                    (daughters, signal_daughter, background_daughter, proposed.get(quantity),
                     f'{name}{unit_suffix}', f'{prefix}{quantity}.png'),
                    ('candidates', signal_candidate, background_candidate, min_cuts.get(quantity),
                     f'Smallest {name} of the candidate\'s muons{unit_suffix}',
                     f'{prefix}{quantity}_min.png')):
                if signal is None:
                    continue
                # A 0/1 flag's bin width means nothing: the y axis names the entries alone
                if unit is None:
                    ylabel = f'Fraction of {entries}'
                    stacked_ylabel = entries.capitalize()
                else:
                    ylabel = plot_style.count_label(f'Fraction of {entries}', edges, unit)
                    stacked_ylabel = plot_style.count_label(entries.capitalize(), edges, unit)
                plot(signal, background, edges, cut, xlabel, ylabel, sample,
                     os.path.join(args.outdir, filename))
                plot(signal, background, edges, cut, xlabel, stacked_ylabel, sample,
                     os.path.join(args.outdir, filename.replace('.png', '_stacked.png')),
                     stacked=True)
                if cut is not None:
                    print_passing(cut, entries, signal, background)

    # --- The cuts of these figures ---
    with open(os.path.join(args.outdir, 'cuts.json'), 'w') as f:
        json.dump({'muon_cuts': muon_cuts, 'photon_cuts': photon_cuts, 'proposed_cuts': cuts,
                   'proposed_photon_cuts': photon_proposed, 'required_min_cuts': min_cuts}, f,
                  indent=1)


if __name__ == '__main__':
    main()
