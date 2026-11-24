#!/usr/bin/env bash
# Stepwise scan of the offline cuts (src/ana/scan_cuts.py) on the 20261109 ntuples, and the
# cut-step figures (src/plot/plot_cut_steps.py, data) of the chosen cuts, into --outdir
# (default out/explain/<today>/cut_scan/):
#
#   1. eta2mumu: muon cuts, one quantity per step                    eta2mumu/
#   2. eta2mumu data cut steps with the muon cuts of 1                eta2mumu/cut_steps/
#      (fit window 535-560 MeV, 100 bins)
#   3. eta2mumugamma: photon cuts, one quantity per step, on top of   eta2mumugamma/
#      the muon cuts of 1
#   4. eta2mumugamma data cut steps with the muon and photon cuts     eta2mumugamma/cut_steps/
#      of 3 (fit window 450-650 MeV, 200 bins)
#   5. eta2mumu MC-matched Gaussian and DCB with the muon cuts of 1   eta2mumumumu/
#      (driver_mass_fit.py, 500-600 MeV): the tail prior of 6         eta2mumu_mc_matched/
#   6. eta2mumumumu: muon cuts, one quantity per step                 eta2mumumumu/
#   7. eta2mumumumu data cut steps with the muon cuts of 6            eta2mumumumu/cut_steps/
#      (fit window 500-600 MeV, 100 bins)
#
# Each step takes the cut lists of the one before from its muon_cuts.txt and photon_cuts.txt.
# --channel runs the steps of the listed channels only (default: all three); the later channels
# read the eta2mumu muon cuts from OUTDIR/eta2mumu/muon_cuts.txt. Every job prints to the terminal
# with its lines prefixed [job]; the script stops at the first failed job.
#
# Usage:
#   src/ana/run_cut_scan.sh [--outdir DIR] [--channel "eta2mumu eta2mumugamma eta2mumumumu"]
#       [--fom sqrt_b|sqrt_s_plus_b] [--max-events N] [--max-points N]
# (--fom: the figure of merit that chooses each step, S / sqrt(B) by default; scan_cuts.py)

set -eo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export MPLBACKEND=Agg   # figures are only saved
NTUPLE=20261109
OUT=out/explain/$(date +%Y%m%d)/cut_scan
CHANNELS="eta2mumu eta2mumugamma eta2mumumumu"
SCAN_ARGS=()
EVENT_ARGS=()
while [ $# -gt 0 ]; do
    case $1 in
        --outdir) OUT=$2; shift 2 ;;
        --channel) CHANNELS=$2; shift 2 ;;
        --max-events) SCAN_ARGS+=(--max-events "$2"); EVENT_ARGS+=(--max-events "$2"); shift 2 ;;
        --max-points) SCAN_ARGS+=(--max-points "$2"); shift 2 ;;
        --fom) SCAN_ARGS+=(--fom "$2"); shift 2 ;;
        *) echo "unknown argument: $1"; exit 1 ;;
    esac
done

# run LABEL CMD...: run CMD with its output prefixed [LABEL]
run() {
    local label=$1; shift
    "$@" 2>&1 | sed -u "s|^|[$label] |"
}

# cut_args FLAG FILE: FLAG and the cuts of FILE (one per line), nothing for an empty FILE
cut_args() {
    local cuts
    mapfile -t cuts < "$2"
    if [ ${#cuts[@]} -gt 0 ]; then
        CUT_ARGS=("$1" "${cuts[@]}")
    else
        CUT_ARGS=()
    fi
}

# selected CHANNEL: true if CHANNEL is one of --channel
selected() {
    [[ " $CHANNELS " == *" $1 "* ]]
}

if selected eta2mumu; then
    # 1. eta2mumu muon cuts
    run "eta2mumu scan" $PY src/ana/scan_cuts.py --channel eta2mumu --outdir $OUT/eta2mumu \
        "${SCAN_ARGS[@]}"

    # 2. eta2mumu cut steps
    cut_args --muon-cuts $OUT/eta2mumu/muon_cuts.txt
    run "eta2mumu cut steps" $PY src/plot/plot_cut_steps.py \
        "ntuple/lhcb/eta2mumu/$NTUPLE/mag*/*.root" --outdir $OUT/eta2mumu/cut_steps \
        --fit-xmin 535 --fit-xmax 560 --fit-nbins 100 "${CUT_ARGS[@]}" "${EVENT_ARGS[@]}"
fi
cut_args --muon-cuts $OUT/eta2mumu/muon_cuts.txt
MUON_ARGS=("${CUT_ARGS[@]}")

if selected eta2mumugamma; then
    # 3. eta2mumugamma photon cuts on top of the eta2mumu muon cuts
    run "eta2mumugamma scan" $PY src/ana/scan_cuts.py --channel eta2mumugamma \
        --outdir $OUT/eta2mumugamma "${MUON_ARGS[@]}" "${SCAN_ARGS[@]}"

    # 4. eta2mumugamma cut steps
    cut_args --photon-cuts $OUT/eta2mumugamma/photon_cuts.txt
    run "eta2mumugamma cut steps" $PY src/plot/plot_cut_steps.py \
        "ntuple/lhcb/eta2mumugamma/$NTUPLE/mag*/*.root" --outdir $OUT/eta2mumugamma/cut_steps \
        --fit-xmin 450 --fit-xmax 650 --fit-nbins 200 "${MUON_ARGS[@]}" "${CUT_ARGS[@]}" \
        "${EVENT_ARGS[@]}"
fi

if selected eta2mumumumu; then
    # 5. eta2mumu MC-matched fits with the eta2mumu muon cuts, as run_mass_fits.sh
    run "eta2mumu mc_matched" $PY src/fit/driver_mass_fit.py \
        "ntuple/mc/eta2mumu/signal_$NTUPLE/mag*/*.root" \
        --outdir $OUT/eta2mumumumu/eta2mumu_mc_matched --mc-match -13 13 \
        --xmin 500 --xmax 600 --nbins 100 --sigma-init 5 "${MUON_ARGS[@]}" "${EVENT_ARGS[@]}"

    # 6. eta2mumumumu muon cuts, the MC DCB tails under the eta2mumu MC DCB tails of 5
    run "eta2mumumumu scan" $PY src/ana/scan_cuts.py --channel eta2mumumumu \
        --outdir $OUT/eta2mumumumu \
        --mc-tail-prior $OUT/eta2mumumumu/eta2mumu_mc_matched/results_dcb.json "${SCAN_ARGS[@]}"

    # 7. eta2mumumumu cut steps
    cut_args --muon-cuts $OUT/eta2mumumumu/muon_cuts.txt
    run "eta2mumumumu cut steps" $PY src/plot/plot_cut_steps.py \
        "ntuple/lhcb/eta2mumumumu/$NTUPLE/mag*/*.root" --outdir $OUT/eta2mumumumu/cut_steps \
        --fit-xmin 500 --fit-xmax 600 --fit-nbins 100 "${CUT_ARGS[@]}" "${EVENT_ARGS[@]}"
fi

echo "cut scan done: $OUT"
