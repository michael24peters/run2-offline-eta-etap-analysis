"""
sidebands.py

Sideband ntuple of the blinded eta' -> mu+ mu- study: every branch of an eta2mumu production, with
only the candidates whose MASS_BRANCH is in one of SIDEBANDS. No selection is applied. The
candidates in the blinded region between the sidebands, and those outside them, are removed with
their daughters.

    read the sorted glob in STEP_SIZE chunks (uproot.iterate), every branch
      -> drop_malformed (prt_* branches empty in every event of the chunk not checked)
      -> keep: MASS_BRANCH in a sideband, low <= m < high
      -> skim.keep_candidates: the kept candidates and their daughters, prt_idx_mom renumbered to
         them, events with no kept candidate dropped; the empty prt_* branches written empty
      -> OUTFILE, TTree 'tree'
      -> OUTFILE with .json for .root: input files, sidebands, the drop_malformed report summed
         over the chunks, events kept and candidates kept

Event-level branches (run_n, evt_*, pvr_*) are kept whole. uproot adds a counter branch n<branch>
per jagged branch.

Usage:
    python src/root/sidebands.py 'ntuple/lhcb/eta2mumu/<production>/mag*/*.root' \
        ntuple/lhcb/eta2mumu/<production>/sidebands_etap.root [--max-events N]
"""

import argparse
import glob
import json
import os
import sys

import awkward as ak
import uproot

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'utils'))
import cut_utils
from skim import keep_candidates

MASS_BRANCH = 'tag_dtf_m'                    # MASS_BRANCH of driver_mass_fit
SIDEBANDS = [(865.0, 945.0), (970.0, 1005.0)]  # [MeV], low <= m < high; blinded: 945-970
STEP_SIZE = '2 GB'                           # uproot.iterate chunk size


def sideband_mask(mass):
    """Per candidate: `mass` in one of SIDEBANDS."""
    keep = ak.zeros_like(mass, dtype=bool)
    for low, high in SIDEBANDS:
        keep = keep | ((mass >= low) & (mass < high))
    return keep


def main():
    parser = argparse.ArgumentParser(
        description="Sideband ntuple of the blinded eta' -> mu+ mu- study",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('inglob', help='Quoted glob of the input ROOT files')
    parser.add_argument('outfile', help='Output ROOT file; its report is OUTFILE with .json')
    parser.add_argument('--max-events', type=int, default=None,
                        help='Read at most this many events (default: all)')
    args = parser.parse_args()

    paths = sorted(glob.glob(args.inglob))
    if not paths:
        parser.error(f'no file matches {args.inglob}')

    drop_report = {}
    n_kept = n_candidates = 0
    if os.path.exists(args.outfile):
        os.remove(args.outfile)   # uproot.recreate leaves the old file's bytes beyond the new end
    with uproot.recreate(args.outfile) as out:
        with uproot.open(paths[0]) as f:
            branches = f['tree'].keys()
        chunks = cut_utils.iterate_branches(args.inglob, branches, STEP_SIZE,
                                            entry_stop=args.max_events)
        for i, chunk in enumerate(chunks):
            empty = [field for field in chunk.fields
                     if field.startswith('prt_') and ak.sum(ak.num(chunk[field])) == 0]
            checked = [field for field in chunk.fields
                       if field.startswith('prt_') and field not in empty]
            # Drop malformed events
            events, chunk_drop_report = cut_utils.drop_malformed(
                chunk, tag_ref=MASS_BRANCH, daughter_fields=checked)
            # Apply sideband mask
            keep = sideband_mask(events[MASS_BRANCH])
            # Must have at least one candidate
            kept = keep_candidates(events[[field for field in events.fields
                                           if field not in empty]], keep)
            has_kept = ak.any(keep, axis=1)
            for field in empty:
                kept[field] = events[field][has_kept]
            kept = {field: kept[field] for field in events.fields}   # input branch order
            if i == 0:
                out.mktree('tree', kept)   # a TTree; assigning out['tree'] writes an RNTuple
            else:
                out['tree'].extend(kept)
            # Update the drop report and counts
            drop_report = cut_utils.add_counts(drop_report, chunk_drop_report)
            n_kept += len(kept['run_n'])
            n_candidates += int(ak.sum(keep))
            print(f"[INFO] events: read {drop_report['read']}, kept {n_kept}", file=sys.stderr)

    report = {
        'input_files': paths,
        'mass_branch': MASS_BRANCH,
        'sidebands': SIDEBANDS,
        'drop_malformed': drop_report,
        'events_kept': n_kept,
        'candidates_kept': n_candidates,
    }
    report_path = os.path.splitext(args.outfile)[0] + '.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'[DONE] {args.outfile}, {report_path}', file=sys.stderr)


if __name__ == '__main__':
    main()
