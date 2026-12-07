"""
plot_sideband_fit.py

Fit + pull plot of a sideband fit result (fit_sideband.fit_sideband, with the 'extrapolation' block
of driver_sideband_fit.py): the data in the sidebands only, the fitted Chebyshev background, solid
over the sidebands and dashed across the blinded region, and the PDG η′ mass. The stats box gives
n_bkg over the whole window, then the extrapolated background of each extrapolation window with its
range and number of sigma, then c0, c1 and χ²/ndof.

    plot_sideband_fit(result, output)
"""

import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))
import fit_utils
import kinematics
import plot_style
import plot_utils


def mass_range(low, high):
    """'<low>–<high> MeV' with at most 2 decimals, e.g. '945–970 MeV', '952.97–962.59 MeV'."""
    return f"{round(low, 2):g}–{round(high, 2):g} MeV"


def sideband_text(result):
    """
    Stats box of a sideband fit: (plot_text, term_text). One line per background count: n_bkg over
    the fit window, then each extrapolation window with its range and number of sigma; then c0,
    c1 and chi2/ndof.
    """
    params = result['fit']['parameters']
    meta = result['meta']
    plot_lines, term_lines = [], []

    # n_bkg over the whole fit window
    value, error = plot_utils.val_err(params['n_bkg'])
    window = mass_range(meta['xmin'], meta['xmax'])
    plot_lines.append(f'$n_{{bkg}}$ ({window}) = {value:.0f} ± {error:.0f}')
    term_lines.append(f'n_bkg ({window}) = {value:.0f} ± {error:.0f}')

    # Extrapolated background in each window, e.g. 'n_bkg (945–970 MeV) (±5σ)'
    for row in result['extrapolation']:
        window = mass_range(row['low'], row['high'])
        plot_lines.append(f"$n_{{bkg}}$ ({window}) (±{row['n_sigma']:g}$\\sigma$) = "
                          f"{row['n_bkg']:.0f} ± {row['error']:.0f}")
        term_lines.append(f"n_bkg ({window}) (±{row['n_sigma']:g}σ) = "
                          f"{row['n_bkg']:.0f} ± {row['error']:.0f}")

    # Chebyshev shape and goodness of fit
    c0, c0_err = plot_utils.val_err(params['c0'])
    c1, c1_err = plot_utils.val_err(params['c1'])
    plot_lines.append(f'$c0$ = {c0:.4f} ± {c0_err:.4f}, $c1$ = {c1:.4f} ± {c1_err:.4f}')
    term_lines.append(f'c0 = {c0:.4f} ± {c0_err:.4f}, c1 = {c1:.4f} ± {c1_err:.4f}')
    chi2_per_ndof = result['fit']['chi2_per_ndof']
    plot_lines.append(f'$\\chi^2/ndof$ = {chi2_per_ndof:.2f}')
    term_lines.append(f'χ²/ndof = {chi2_per_ndof:.2f}')
    return '\n'.join(plot_lines), '\n'.join(term_lines)


def plot_sideband_fit(result, output):
    """Fit + pull plot of a sideband fit result, saved to output, with its stats printed."""
    meta = result['meta']
    hist = result['histogram']
    params = result['fit']['parameters']
    x = np.array(hist['bin_centers'])
    y = np.array(hist['bin_counts'])
    yerr = np.maximum(np.sqrt(y), 1.0)
    pulls = np.array(hist['bin_pulls'])
    xmin, xmax = meta['xmin'], meta['xmax']
    low, high = meta['blinded']
    bin_width = (xmax - xmin) / meta['nbins']

    # Background curve in candidates per bin, on a fine grid over the window
    grid = np.linspace(xmin, xmax, 2000)
    curve = (params['n_bkg']['value'] * bin_width
             * fit_utils.cheb_bkg_pdf(grid, xmin, xmax, params['c0']['value'],
                                      params['c1']['value']))
    in_blinded = (grid >= low) & (grid <= high)

    plot_utils.apply_font()
    plt.rcParams['font.size'] = 19
    fig, (ax, ax_pull) = plt.subplots(2, 1, figsize=(12, 12),
                                      gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    ax.set_xlim(xmin, xmax)
    ax.errorbar(x, y, yerr=yerr, fmt='+', label='Data', color=plot_style.COLORS['data'],
                markersize=7, markeredgewidth=1.3, elinewidth=1.3, capsize=0)
    ax.plot(np.where(in_blinded, np.nan, grid), curve, color=plot_style.COLORS['background'],
            linewidth=1.8, label='Background fit')
    ax.plot(np.where(in_blinded, grid, np.nan), curve, color=plot_style.COLORS['background'],
            linewidth=1.8, linestyle='--', label='Extrapolation')
    ax.axvline(x=kinematics.M_ETA_PRIME, color=plot_style.COLORS['reference'], linestyle='--',
               label='PDG Mass')
    plot_style.style_axes(ax)
    legend = ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='none',
                       framealpha=1)
    edges = np.linspace(xmin, xmax, meta['nbins'] + 1)
    ax.set_ylabel(plot_style.count_label('Candidates', edges, 'MeV'))

    plot_text, term_text = sideband_text(result)
    sample = plot_style.sample_label(meta['input_file']).replace(r'\eta', r"\eta'", 1)
    stats_box = plot_style.add_stats_box(ax, plot_text, sample=sample,
                                         fontsize=legend.get_texts()[0].get_fontsize())
    plot_style.reserve_top_margin(ax, max(curve.max(), (y + yerr).max()),
                                  artists=[stats_box, legend])
    plot_style.format_y_axis(ax)

    ax_pull.bar(x, pulls, width=bin_width, color=plot_style.COLORS['pull'], edgecolor='none')
    ax_pull.axhline(0, color=plot_style.COLORS['data'], lw=0.8)
    ax_pull.set_ylim(int(np.floor(pulls.min())) - 1, int(np.ceil(pulls.max())) + 1)
    ax_pull.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6, integer=True))
    plot_style.style_axes(ax_pull, minor_y=False)
    ax_pull.set_ylabel('Pulls')
    ax_pull.set_xlabel(plot_style.decay_label(meta))

    plot_style.save_plot(fig, output)
    plot_style.print_summary(term_text)
