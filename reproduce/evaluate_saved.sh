#!/bin/bash
# Evaluate the presentation's saved final weights again, on this machine (no training).
#
#   bash reproduce/evaluate_saved.sh reimplementation attention
#   bash reproduce/evaluate_saved.sh reimplementation slaternet
#   bash reproduce/evaluate_saved.sh authors attention
#   bash reproduce/evaluate_saved.sh authors slaternet
#
# The same evaluation as for the presentation: the final weights held fixed, 20,000 steps x 1,024
# walkers = 20,480,000 configurations, the same evaluation programs with their default settings.
# Output: reproduce/evaluations/saved_weights/<code>_<network>/
# Figures and table afterwards:   python reproduce/make_figures.py saved_weights
#
# Needs Linux, an NVIDIA GPU and the environment of env/setup_env.sh (.venv in the repository).
# GPU 0 is used; another one with e.g.   GPU=1 bash reproduce/evaluate_saved.sh authors slaternet
cd "$(dirname "$0")/.." || exit 1
REPO=$PWD
USAGE="usage: bash reproduce/evaluate_saved.sh reimplementation|authors attention|slaternet"
[ $# -eq 2 ] || { echo "$USAGE"; exit 2; }
case "$1" in reimplementation|authors) CODE=$1 ;; *) echo "$USAGE"; exit 2 ;; esac
case "$2" in attention|slaternet) NETWORK=$2 ;; *) echo "$USAGE"; exit 2 ;; esac
PY=${PY:-$REPO/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONUNBUFFERED=1
EVALUATION=$REPO/reproduce/evaluations/saved_weights/${CODE}_$NETWORK
mkdir -p "$REPO/reproduce/evaluations/saved_weights"

case "${CODE}_$NETWORK" in    # the training folders of the presentation's runs
    reimplementation_attention) RUN=$REPO/eps3_seed_screen/long/ours_seed_36 ;;
    reimplementation_slaternet) RUN=$REPO/eps3_seed_screen/long/slaternet_seed_36 ;;
    authors_attention) RUN=$REPO/authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/ordinary
                       AUTHORS_NETWORK=CustomPsiformer ;;
    authors_slaternet) RUN=$REPO/authors_exact_code_runs/runs/18_electrons_27_sites_eps3_released_settings
                       AUTHORS_NETWORK=SlaterNet ;;
esac

echo "=== evaluating the saved final weights of $RUN into $EVALUATION"
if [ "$CODE" = reimplementation ]; then
    (cd learn/stage08_own_code && $PY analysis/evaluate_weights.py "$RUN" --steps 20000 \
        --out "$EVALUATION") || exit $?
else
    (cd authors_exact_code_runs/code && $PY evaluate_authors_weights.py "$RUN" --inverse-eps 1/3 \
        --network $AUTHORS_NETWORK --out "$EVALUATION") || exit $?
fi
echo "=== finished. Figures and table:   python reproduce/make_figures.py saved_weights"
