#!/usr/bin/env bash
# Mass fits of the NTUPLE ntuples into out/<channel>/<turbo|signal>/<today>/, for each channel (all
# three by default).

# Usage:
#   src/fit/run_mass_fits.sh [--channel "eta2mumu eta2mumugamma eta2mumumumu"]
#                            [--sig-fit dcb|dcb_gauss]
#   (eta2mumumumu needs eta2mumu in the same run)

set -o pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export MPLBACKEND=Agg   # figures are only saved
NTUPLE=20261109
DATE=$(date +%Y%m%d)
CHANNELS="eta2mumu eta2mumugamma eta2mumumumu"
SIG_FIT=dcb
while [ $# -gt 0 ]; do
    case $1 in
        --channel) CHANNELS=$2; shift 2 ;;
        --sig-fit) SIG_FIT=$2; shift 2 ;;
        *) echo "unknown argument: $1"; exit 1 ;;
    esac
done
FAILED=$(mktemp)
trap 'rm -f "$FAILED"' EXIT

# run LABEL CMD...: run CMD with its output prefixed [LABEL]; list LABEL in FAILED if it fails
run() {
    local label=$1; shift
    if ! "$@" 2>&1 | sed -u "s|^|[$label] |"; then
        echo "$label: $*" >> "$FAILED"
    fi
}

# Data input of each channel: the raw files (a quoted glob)
data_input() {
    echo "ntuple/lhcb/$1/$NTUPLE/mag*/*.root"
}

# Signal MC input of each channel: the raw files (a quoted glob), MC match first
mc_input() {
    case $1 in
        eta2mumugamma) echo "ntuple/mc/$1/signal_$NTUPLE/pi0_dalitz/mag*/*.root" ;;
        *)             echo "ntuple/mc/$1/signal_$NTUPLE/mag*/*.root" ;;
    esac
}

# Signal daughter PIDs of each channel, for --mc-match
daughter_pids() {
    case $1 in
        eta2mumu)      echo "-13 13" ;;
        eta2mumugamma) echo "-13 13 22" ;;
        eta2mumumumu)  echo "-13 -13 13 13" ;;
    esac
}

# Mass window of each channel, at least 100 bins, none wider than 1 MeV
mass_window() {
    case $1 in
        eta2mumugamma) echo "--xmin 450 --xmax 650 --nbins 200" ;;
        *)             echo "--xmin 500 --xmax 600 --nbins 100" ;;
    esac
}

# Data fit window of each channel, at least 100 bins, none wider than 1 MeV: eta2mumu 535-560 MeV,
# the others mass_window
data_window() {
    case $1 in
        eta2mumu) echo "--xmin 535 --xmax 560 --nbins 100" ;;
        *)        mass_window $1 ;;
    esac
}

# Gaussian sigma start of each channel [MeV]
sigma_init() {
    case $1 in
        eta2mumugamma) echo "--sigma-init 13" ;;
        *)             echo "--sigma-init 5" ;;
    esac
}

# Tail prior of the MC-matched DCB: eta2mumumumu takes the tails of the eta2mumu MC-matched DCB
mc_tail_prior() {
    case $1 in
        eta2mumumumu)
            echo "--tail-prior out/eta2mumu/signal/$DATE/mc_matched/results_$SIG_FIT.json" ;;
    esac
}

# mc_matched CHANNEL: step 1 for one channel
mc_matched() {
    local channel=$1
    run "$channel mc_matched" $PY src/fit/driver_mass_fit.py "$(mc_input $channel)" \
        --outdir out/$channel/signal/$DATE/mc_matched $(mass_window $channel) \
        $(sigma_init $channel) --mc-match $(daughter_pids $channel) $(mc_tail_prior $channel) \
        --sig-fit $SIG_FIT
}

# data_dcb CHANNEL: step 2 for one channel
data_dcb() {
    local channel=$1
    local prior=out/$channel/signal/$DATE/mc_matched/results_$SIG_FIT.json
    run "$channel mc_prior" $PY src/fit/driver_mass_fit.py "$(data_input $channel)" \
        --outdir out/$channel/turbo/$DATE/mc_prior $(data_window $channel) \
        --sigma-prior $prior --tail-prior $prior --sig-fit $SIG_FIT
}

# Step 1 for every channel, eta2mumumumu after the others (it takes the eta2mumu tails), then
# step 2 for every channel
for channel in $CHANNELS; do
    if [ "$channel" != eta2mumumumu ]; then
        mc_matched $channel &
    fi
done
wait
for channel in $CHANNELS; do
    if [ "$channel" = eta2mumumumu ]; then
        mc_matched $channel
    fi
done
for channel in $CHANNELS; do
    data_dcb $channel &
done
wait

if [ -s "$FAILED" ]; then
    echo "FAILED jobs:"
    cat "$FAILED"
    exit 1
fi
echo "all mass fits done: out/<channel>/<turbo|signal>/$DATE"
