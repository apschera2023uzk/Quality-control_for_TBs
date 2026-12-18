#!/bin/bash
###############################################################################
# run_chunk_length_test.sh
#
# 1) Test run on June: chunk length n = 14, 13, ..., 1 days.
#    Outputs of each run are copied to ~/Desktop/outNN and then removed.
#    As soon as a chunk length fails (any chunk or day failed), no smaller n
#    is tried.
# 2) Final run on all Vettweiß data with the smallest chunk length that worked
#    (or FINAL_N, if set).
###############################################################################

set -uo pipefail

REPO_DIR="/home/aki/Quality-control_for_TBs"
OUT_DIR="$REPO_DIR/output"
TEST_FILES="/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc"
ALL_FILES="/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_20260*.nc"
DESKTOP="$HOME/Desktop"
N_MAX=14
FINAL_N="10"            # empty = smallest successful n from the test; or a fixed number, e.g. 5

cd "$REPO_DIR" || exit 1

best_n=""
for (( n = N_MAX; n >= 1; n-- )); do
    nn=$(printf "%02d" "$n")
    echo
    echo "################ Test run: chunk length $n day(s) ################"

    ./run_qc_batches.sh -n "$n" "$TEST_FILES"
    status=$?

    mkdir -p "$DESKTOP/out$nn"
    cp -r "$OUT_DIR"/* "$DESKTOP/out$nn"/ 2>/dev/null
    cp /home/aki/PhD_plots/tilts/02_tilts_QCgit/Teste_Maske.png "$DESKTOP/out$nn"/
    rm -f "$OUT_DIR"/*vettweiss*

    if (( status != 0 )); then
        echo ">>> chunk length $n FAILED (exit $status) – no smaller chunk lengths are tested."
        echo "    (outputs of this run kept in $DESKTOP/out$nn for inspection)"
        break
    fi
    best_n=$n
    echo ">>> chunk length $n OK."
done

if [[ -z "$best_n" && -z "$FINAL_N" ]]; then
    echo "ERROR: no chunk length worked – final run skipped." >&2
    exit 1
fi
final_n="${FINAL_N:-$best_n}"

echo
echo "################ Final run: all Vettweiß data, chunk length $final_n ################"
if ./run_qc_batches.sh -n "$final_n" "$ALL_FILES"; then
    echo "Vettweiss was processed successfully! (chunk length $final_n)"
else
    echo "Final Vettweiss run finished with errors (chunk length $final_n)." >&2
    exit 1
fi
