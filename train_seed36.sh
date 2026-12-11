#!/bin/bash
# Train the two networks of the presentation again, from the start, with SEED 36.
#
#   bash train_seed36.sh attention     # the self-attention network
#   bash train_seed36.sh slaternet     # SlaterNet
#
# The seed is fixed to 36 in this script on purpose: both runs shown in the presentation used
# seed 36. Every other setting is also that of those runs: epsilon = 3, 18 electrons on 27 sites,
# the authors' released settings, 1,024 walkers, 200,000 iterations
# (the same as eps3_seed_screen/long/ours_seed_36/settings.json and
#  eps3_seed_screen/long/slaternet_seed_36/settings.json).
#
# After training, the final weights are evaluated with 20,000 steps x 1,024 walkers
# (20,480,000 electron configurations), and the final energy is printed in meV per electron.
#
# Needs Linux, one NVIDIA GPU and the environment made by env/setup_env.sh (.venv in this folder).
# GPU 0 is used; for another GPU, e.g.:   GPU=1 bash train_seed36.sh slaternet
# Output: reproduce/<network>_seed_36/ (training) and reproduce/evaluation/<network>_seed_36/.
# If a run stops, start the same command again: training continues from its newest checkpoint.
cd "$(dirname "$0")" || exit 1
REPO=$PWD
SEED=36
case "${1:-}" in
    attention|slaternet) NETWORK=$1 ;;
    *) echo "usage: bash train_seed36.sh attention|slaternet"; exit 2 ;;
esac
GPU=${GPU:-0}
PY=${PY:-$REPO/.venv/bin/python}
RUN=$REPO/reproduce/${NETWORK}_seed_$SEED
EVALUATION=$REPO/reproduce/evaluation/${NETWORK}_seed_$SEED
mkdir -p "$REPO/reproduce/evaluation"
cd "$REPO/learn/stage08_own_code" || exit 1

echo "=== training $NETWORK, seed $SEED, into $RUN"
CUDA_VISIBLE_DEVICES=$GPU $PY train_moire.py --network "$NETWORK" --eps 3 --electrons 18 \
    --settings released --laplacian folx --determinants slogdet --gradient real \
    --seed $SEED --iterations 200000 --out "$RUN" || exit $?

echo "=== evaluating the final weights into $EVALUATION"
CUDA_VISIBLE_DEVICES=$GPU $PY analysis/evaluate_weights.py "$RUN" --steps 20000 --out "$EVALUATION" || exit $?

$PY - "$EVALUATION/energies.csv" "$NETWORK" <<'END'
import sys
import pandas as pd
# energies.csv holds the energy of all 18 electrons in units of 3.375559 meV
energy = pd.read_csv(sys.argv[1])["energy"] * 3.375559 / 18
print(f"=== {sys.argv[2]}, seed 36: final energy {energy.mean():.4f} meV per electron")
END
