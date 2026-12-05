"""
plot_photon_quality.py

The photon quality branches prt_isnoth and prt_isnote of eta -> mu+ mu- gamma MC with no cut, split
by the MC match into signal (MC-matched candidates: every daughter matched to a daughter of a
generated eta -> mu+ mu- gamma, bkg_utils.signal_candidate_mask) and background (every other
candidate of the same file), one entry per photon daughter (one per candidate):

    <quantity>_fraction.png   signal and background superimposed, each bin the fraction of entries
    <quantity>_stacked.png    signal stacked on background, the stack the count of all photons

The input is read one chunk of selection.STEP_SIZE at a time (cut_utils.iterate_branches). Every
figure carries the sample label of eta -> mu+ mu- gamma MC.

Usage:
    python src/plot/plot_photon_quality.py MC --outdir OUTDIR
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'utils'))
import bkg_utils
import cut_utils
import plot_sig_bkg
import plot_style
import plot_utils
import selection

MASS_BRANCH = 'tag_dtf_m'   # the branch defining the candidates
MC_MATCH = [-13, 13, 22]    # signal: candidates MC-matched to eta -> mu+ mu- gamma

# Photon quantities plotted (branch prt_<quantity>): x axis name, histogram range, number of bins
QUANTITIES = {
    'isnoth': ('Photon IsNotH', (0, 1), 50),
    'isnote': ('Photon IsNotE', (0, 1), 50),
}


def read_values(path):
    """{'signal' | 'background': {quantity: values}} of every quantity of QUANTITIES, one value per
    photon daughter of the candidates of `path` MC-matched to eta -> MC_MATCH (signal) and the rest
    (background), read in chunks, as flat numpy arrays."""
    branches = ([MASS_BRANCH, 'prt_idx_mom', 'prt_pid', 'prt_ip_chi2']
                + [f'prt_{quantity}' for quantity in QUANTITIES] + selection.MC_BRANCHES)
    chunks = {}
    for name in ('signal', 'background'):
        chunks[name] = {quantity: [] for quantity in QUANTITIES}
    for tree in cut_utils.iterate_branches(path, branches, selection.STEP_SIZE):
        tree, _ = cut_utils.drop_malformed(tree, tag_ref=MASS_BRANCH)
        # MC match, one bool per candidate
        signal = bkg_utils.signal_candidate_mask(tree, selection.MOTHER_PID, MC_MATCH,
                                                 target_ref=MASS_BRANCH)
        valid = selection.valid_ip_chi2_mask(tree, MASS_BRANCH)
        for quantity in QUANTITIES:
            values = tree[f'prt_{quantity}']   # one value per daughter, -1 for muons
            for name, keep in (('signal', signal & valid), ('background', ~signal & valid)):
                per_photon, _ = plot_sig_bkg.daughter_values(tree, keep, values, None,
                                                             selection.PHOTON_PID)
                chunks[name][quantity].append(per_photon)
    values = {}
    for name, by_quantity in chunks.items():
        values[name] = {}
        for quantity, arrays in by_quantity.items():
            values[name][quantity] = np.concatenate(arrays)
    return values


def finish(ax, legend, top, xlabel, ylabel, sample, path):
    """Axis labels and the `sample` box of `ax`, its y range from 0 to above `top` and the
    `legend` and box; save to `path`."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plot_style.style_axes(ax)
    sample_box = plot_style.add_stats_box(ax, '', sample=sample)
    plot_style.reserve_top_margin(ax, top, [sample_box, legend])
    if not ylabel.startswith('Fraction'):
        plot_style.format_y_axis(ax)   # count axis tick labels
    plot_style.save_plot(ax.figure, path)
    plt.close(ax.figure)


def plot_fraction(signal, background, edges, xlabel, sample, path):
    """`signal` and `background` superimposed over `edges`, each bin the fraction of entries."""
    fig, ax = plt.subplots()
    signal_fraction, _, _ = ax.hist(signal, bins=edges,
                                    weights=np.full(len(signal), 1 / len(signal)),
                                    histtype='step', linewidth=1.5,
                                    color=plot_style.COLORS['fit'],
                                    label=f'Signal, MC-matched ({len(signal)})')
    background_fraction, _, _ = ax.hist(
        background, bins=edges, weights=np.full(len(background), 1 / len(background)),
        histtype='step', linewidth=1.5, color=plot_style.COLORS['background'],
        label=f'Background, not MC-matched ({len(background)})')
    legend = ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='none',
                       framealpha=1)
    top = max(signal_fraction.max(), background_fraction.max())
    finish(ax, legend, top, xlabel, plot_style.count_label('Fraction of photons', edges), sample,
           path)


def plot_stacked(signal, background, edges, xlabel, sample, path):
    """`signal` stacked on `background` over `edges`, in counts."""
    fig, ax = plt.subplots()
    # Signal drawn last, so on top of the stack and first in the legend
    counts, _, _ = ax.hist(
        [background, signal], bins=edges, stacked=True, histtype='stepfilled',
        color=[plot_style.COLORS['background'], plot_style.COLORS['fit']],
        label=[f'Background, not MC-matched ({len(background)})',
               f'Signal, MC-matched ({len(signal)})'])
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(handles[::-1], labels[::-1], loc='upper right', frameon=True,
                       fancybox=False, edgecolor='none', framealpha=1)
    finish(ax, legend, counts[-1].max(), xlabel, plot_style.count_label('Photons', edges), sample,
           path)


def main():
    parser = argparse.ArgumentParser(
        description='Photon isnoth and isnote in eta -> mu+ mu- gamma MC, MC-matched signal '
                    'against background, no cut',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('mc', help='eta -> mu+ mu- gamma MC ROOT file, or a quoted glob of them')
    parser.add_argument('--outdir', required=True, help='Directory for the PNGs')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    values = read_values(args.mc)
    plot_utils.apply_font()
    sample = f'${plot_style.CHANNEL_LABELS["eta2mumugamma"]}$ MC {plot_style.DATA_YEAR}'
    for quantity, (xlabel, limits, nbins) in QUANTITIES.items():
        edges = np.linspace(limits[0], limits[1], nbins + 1)
        signal = values['signal'][quantity]
        background = values['background'][quantity]
        plot_fraction(signal, background, edges, xlabel, sample,
                      os.path.join(args.outdir, f'{quantity}_fraction.png'))
        plot_stacked(signal, background, edges, xlabel, sample,
                     os.path.join(args.outdir, f'{quantity}_stacked.png'))


if __name__ == '__main__':
    main()
