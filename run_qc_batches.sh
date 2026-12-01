#!/bin/bash
###############################################################################
# run_qc_batches.sh
#
# Runs the QC chain on daily MWR L1 files in chunks of N days:
#   01_preproc_1file_2scan_freq.py   (resample raw files of the chunk to scans)
#   02_find_obstacles.py
#   03_derive_angle_and_direction_of_tilt.py
#   04_scan2raw_freq.py              (map flags/corrections back to the raw files)
# and afterwards loops over every single day of the chunk (placeholder for
# per-day processing of the outputs).
#
# Usage:
#   ./run_qc_batches.sh [-n DAYS] [-o OUTDIR] [-k] [-f] FILES_OR_PATTERNS...
#
#   -n DAYS    chunk length in days (= number of daily files per batch), 1–366, default 1
#   -o OUTDIR  output folder for the raw files + flags (default: ../output)
#   -k         keep the processed scan file of every chunk in OUTDIR/scans/
#   -f         overwrite existing output files
#   -h         show this help
#
# Examples:
#   ./run_qc_batches.sh -n 5 -o ~/PhD_data/qc_out \
#       "/home/aki/PhD_data/vitII_data/MWR/sinthern/MWR_1C01_sinthern_202607*.nc"
#   ./run_qc_batches.sh -n 1 day1.nc day2.nc day3.nc
#   ./run_qc_batches.sh -n 7 /home/aki/PhD_data/vitII_data/MWR/vettweiss/   # all .nc in folder
###############################################################################

set -uo pipefail

# ── Settings (adapt here) ───────────────────────────────────────────────────
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$REPO_DIR/python_src"
TEMP_DIR="$REPO_DIR/temp"

# Scan file written by 01 and read (after 02/03 have processed it) by 04:
SCAN_FILE="$TEMP_DIR/MWR_scans_resamp_temp.nc"
PROCESSED_SCAN="$TEMP_DIR/MWR_scans_resamp_temp_tiltcorr.nc"    # written by 03, read by 04

# Python interpreter: project venv if it exists, else python3 from PATH
if [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
    PYTHON="$REPO_DIR/.venv/bin/python"
else
    PYTHON="python3"
fi

# Extra arguments for the individual steps (fill in if your scripts need them):
ARGS_02=()
ARGS_03=()
ARGS_04=()          # e.g. (--time-vars comb_flag)
SUFFIX="_qc"        # must match --suffix of 04 (default there: "_qc")

# ── Command line ────────────────────────────────────────────────────────────
DAYS=1
OUT_DIR="$REPO_DIR/output"
KEEP_SCANS=0
OVERWRITE=0

usage() { sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while getopts ":n:o:kfh" opt; do
    case "$opt" in
        n) DAYS="$OPTARG" ;;
        o) OUT_DIR="$OPTARG" ;;
        k) KEEP_SCANS=1 ;;
        f) OVERWRITE=1 ;;
        h) usage 0 ;;
        :) echo "ERROR: option -$OPTARG needs a value." >&2; usage 1 ;;
        \?) echo "ERROR: unknown option -$OPTARG" >&2; usage 1 ;;
    esac
done
shift $((OPTIND - 1))

if ! [[ "$DAYS" =~ ^[0-9]+$ ]] || (( DAYS < 1 || DAYS > 366 )); then
    echo "ERROR: -n must be an integer between 1 and 366 (got '$DAYS')." >&2
    exit 1
fi
if (( $# == 0 )); then
    echo "ERROR: no input files or patterns given." >&2
    usage 1
fi

OUT_DIR="$(mkdir -p "$OUT_DIR" && cd "$OUT_DIR" && pwd)"
mkdir -p "$TEMP_DIR"
(( KEEP_SCANS )) && mkdir -p "$OUT_DIR/scans"
(( OVERWRITE ))  && ARGS_04+=(--overwrite)

# ── Collect input files (paths, quoted patterns or folders) ─────────────────
FILES=()
for arg in "$@"; do
    arg="${arg/#\~/$HOME}"
    if [[ -d "$arg" ]]; then
        mapfile -t hits < <(compgen -G "${arg%/}/*.nc")
    elif [[ -f "$arg" ]]; then
        hits=("$arg")
    else
        mapfile -t hits < <(compgen -G "$arg")
    fi
    if (( ${#hits[@]} == 0 )); then
        echo "WARNING: nothing matches '$arg'" >&2
        continue
    fi
    for h in "${hits[@]}"; do
        [[ -f "$h" && "$h" == *.nc ]] && FILES+=("$(realpath "$h")")
    done
done
mapfile -t FILES < <(printf '%s\n' "${FILES[@]}" | sort -u)

N_FILES=${#FILES[@]}
if (( N_FILES == 0 )) || [[ -z "${FILES[0]}" ]]; then
    echo "ERROR: no .nc input files found." >&2
    exit 1
fi
N_CHUNKS=$(( (N_FILES + DAYS - 1) / DAYS ))

echo "==================================================================="
echo " Files: $N_FILES   chunk length: $DAYS day(s)   chunks: $N_CHUNKS"
echo " Output: $OUT_DIR"
echo " Python: $PYTHON"
echo "==================================================================="

# ── Helpers ─────────────────────────────────────────────────────────────────
day_of() {                                   # YYYYMMDD from the file name (or the name itself)
    local b; b="$(basename "$1")"
    [[ "$b" =~ ([0-9]{8}) ]] && echo "${BASH_REMATCH[1]}" || echo "$b"
}

CHUNK_DIR=""
cleanup() { [[ -n "$CHUNK_DIR" && -d "$CHUNK_DIR" ]] && rm -rf "$CHUNK_DIR"; }
trap cleanup EXIT

# Batch processing of one chunk (all steps for the whole period of the chunk)
run_batch() {
    local -a chunk=("$@")
    rm -f "$SCAN_FILE" "$PROCESSED_SCAN"        # never reuse results of the previous chunk

    cleanup
    CHUNK_DIR="$(mktemp -d "$TEMP_DIR/chunk_XXXX")"
    for f in "${chunk[@]}"; do ln -s "$f" "$CHUNK_DIR/"; done

    ( cd "$SRC_DIR" &&
      "$PYTHON" ./01_preproc_1file_2scan_freq.py -i "$CHUNK_DIR/*.nc" -o "$SCAN_FILE" &&
      "$PYTHON" ./02_find_obstacles.py "${ARGS_02[@]}" &&
      "$PYTHON" ./03_derive_angle_and_direction_of_tilt.py "${ARGS_03[@]}" &&
      { [[ -f "$PROCESSED_SCAN" ]] || { echo "ERROR: $PROCESSED_SCAN was not written by 03." >&2; false; }; } &&
      "$PYTHON" ./04_scan2raw_freq.py -r "${chunk[@]}" -s "$PROCESSED_SCAN" -o "$OUT_DIR" \
                --suffix "$SUFFIX" "${ARGS_04[@]}" )
}

# Placeholder for per-day processing of the batch outputs
process_single_day() {
    local raw_file="$1"            # original daily input file
    local qc_file="$2"             # corresponding output of 04 (raw + flags)
    local day="$3"                 # YYYYMMDD

    echo "    [day $day] placeholder – qc file: $(basename "$qc_file")"
    # ── put single-day processing here, e.g.:
    # ( cd "$SRC_DIR" && "$PYTHON" ./05_some_daily_step.py -i "$qc_file" ) || return 1
    return 0
}

# ── Main loop over chunks ───────────────────────────────────────────────────
FAILED_CHUNKS=()
FAILED_DAYS=()

for (( c = 0; c < N_CHUNKS; c++ )); do
    chunk=("${FILES[@]:c*DAYS:DAYS}")
    first="$(day_of "${chunk[0]}")"
    last="$(day_of "${chunk[-1]}")"
    echo
    echo "─── Chunk $((c + 1))/$N_CHUNKS: $first – $last (${#chunk[@]} file(s)) ───"

    if ! run_batch "${chunk[@]}"; then
        echo "!!! Chunk $first – $last FAILED – continuing with the next chunk." >&2
        FAILED_CHUNKS+=("$first-$last")
        continue
    fi

    if (( KEEP_SCANS )) && [[ -f "$PROCESSED_SCAN" ]]; then
        cp "$PROCESSED_SCAN" "$OUT_DIR/scans/scans_${first}_${last}.nc"
    fi

    # Per-day loop over the outputs of this batch
    for f in "${chunk[@]}"; do
        day="$(day_of "$f")"
        base="$(basename "$f" .nc)"
        qc_file="$OUT_DIR/${base}${SUFFIX}.nc"
        if [[ ! -f "$qc_file" ]]; then
            echo "    [day $day] no output file found ($qc_file) – skipped." >&2
            FAILED_DAYS+=("$day")
            continue
        fi
        process_single_day "$f" "$qc_file" "$day" || FAILED_DAYS+=("$day")
    done
done

# ── Summary ─────────────────────────────────────────────────────────────────
echo
echo "==================================================================="
echo " Finished: $N_CHUNKS chunk(s), ${#FAILED_CHUNKS[@]} failed chunk(s), ${#FAILED_DAYS[@]} failed day(s)."
(( ${#FAILED_CHUNKS[@]} )) && printf '   failed chunk: %s\n' "${FAILED_CHUNKS[@]}"
(( ${#FAILED_DAYS[@]} ))   && printf '   failed day:   %s\n' "${FAILED_DAYS[@]}"
echo "==================================================================="
(( ${#FAILED_CHUNKS[@]} + ${#FAILED_DAYS[@]} == 0 ))
