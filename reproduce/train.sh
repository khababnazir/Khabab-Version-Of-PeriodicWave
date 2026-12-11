#!/bin/bash
# Train one network of the presentation again, from the start, then evaluate its final weights.
#
#   bash reproduce/train.sh reimplementation attention   # our code, self-attention, seed 36
#   bash reproduce/train.sh reimplementation slaternet   # our code, SlaterNet, seed 36
#   bash reproduce/train.sh authors attention            # authors' code, self-attention, seed 42
#   bash reproduce/train.sh authors slaternet            # authors' code, SlaterNet, seed from the clock
#
# The seeds are written below and cannot be changed from the command line. They are those of the
# presentation's runs: 36 for both reimplementation runs; 42 for the authors' self-attention run
# (their script with one line added, cfg.debug.deterministic = True, which makes their train.py use
# seed 42: authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/changes.diff); for the
# authors' SlaterNet run their script unchanged, which takes its seed from the clock.
# All runs: epsilon = 3, 18 electrons on 27 sites, the authors' released settings, 1,024 walkers,
# 200,000 iterations, one GPU.
#
# Then the final weights are evaluated: 20,000 steps x 1,024 walkers = 20,480,000 configurations.
# Training:   reproduce/runs/<code>_<network>/
# Evaluation: reproduce/evaluations/new/<code>_<network>/
# Figures and table afterwards:   python reproduce/make_figures.py new
#
# Needs Linux, an NVIDIA GPU and the environment of env/setup_env.sh (.venv in the repository).
# GPU 0 is used; another one with e.g.   GPU=1 bash reproduce/train.sh authors slaternet
# If a run stops, start the same command again: both codes continue from their newest checkpoint.
cd "$(dirname "$0")/.." || exit 1
REPO=$PWD
USAGE="usage: bash reproduce/train.sh reimplementation|authors attention|slaternet"
[ $# -eq 2 ] || { echo "$USAGE"; exit 2; }
case "$1" in reimplementation|authors) CODE=$1 ;; *) echo "$USAGE"; exit 2 ;; esac
case "$2" in attention|slaternet) NETWORK=$2 ;; *) echo "$USAGE"; exit 2 ;; esac
PY=${PY:-$REPO/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONUNBUFFERED=1    # exactly one GPU visible, as in our runs
RUN=$REPO/reproduce/runs/${CODE}_$NETWORK
EVALUATION=$REPO/reproduce/evaluations/new/${CODE}_$NETWORK
mkdir -p "$RUN" "$REPO/reproduce/evaluations/new"

if [ "$CODE" = reimplementation ]; then
    SEED=36
    echo "=== training: reimplementation, $NETWORK, seed $SEED, into $RUN"
    (cd learn/stage08_own_code && $PY train_moire.py --network "$NETWORK" --eps 3 --electrons 18 \
        --settings released --laplacian folx --determinants slogdet --gradient real \
        --seed $SEED --iterations 200000 --out "$RUN") || exit $?
    echo "=== evaluating the final weights into $EVALUATION"
    (cd learn/stage08_own_code && $PY analysis/evaluate_weights.py "$RUN" --steps 20000 \
        --out "$EVALUATION") || exit $?
else
    # Their code does not check for a GPU; stop here instead of training on the CPU.
    $PY -c "import jax, sys; sys.exit(0 if jax.default_backend() == 'gpu' else 'JAX found no GPU; not starting')" || exit 1
    # spins, sites, m*/m_e, 1/eps (= 1/3), a_M (nm), V (meV), phi (degrees): as in our runs
    ARGS="18_0 27 0.35 0.3333333333333333 8.031 15 45"
    if [ "$NETWORK" = attention ]; then
        AUTHORS_NETWORK=CustomPsiformer
        SCRIPT=run_2deg_triangular_potential_seed42.py          # their script, seed 42
        cp "$REPO/authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/$SCRIPT" "$RUN/$SCRIPT"
        echo "=== training: authors' code, self-attention, seed 42, into $RUN"
    else
        AUTHORS_NETWORK=SlaterNet
        SCRIPT=$REPO/external/PeriodicWave/periodicwave/configs/run_2deg_triangular_potential.py   # unchanged
        echo "=== training: authors' code, SlaterNet, seed from the clock, into $RUN"
    fi
    (cd "$RUN" && $PY "$SCRIPT" $ARGS $AUTHORS_NETWORK) || exit $?
    echo "=== evaluating the final weights into $EVALUATION"
    (cd authors_exact_code_runs/code && $PY evaluate_authors_weights.py "$RUN" --inverse-eps 1/3 \
        --network $AUTHORS_NETWORK --out "$EVALUATION") || exit $?
fi
echo "=== finished. Figures and table:   python reproduce/make_figures.py new"
