#!/usr/bin/env bash
# Train both levels of the fast guesser again, make their ranges right, score them and write the tables of README.md.
#
#     bash training/fast_guesser/everything.sh                                          about four hours
#     LEVELS=instant bash training/fast_guesser/everything.sh --steps 30 --copies 2     a trial of a few minutes
#
# All words behind the name go to train.py. The new networks replace those in src/metareferee/data/guess. If the
# computer stops in between, the same command goes on with the training where it was. It needs jax and optax.
set -euo pipefail
cd "$(dirname "$0")/../.."

for level in ${LEVELS:-rough instant}; do
  model=src/metareferee/data/guess/house-plastic-1-$level.npz
  python training/fast_guesser/train.py datasets/mr_2d "$model" --level "$level" --work "unfinished/$level" "$@"
  # The first guesses only show by which factor all ranges must become wider. The second ones count.
  python baselines/predict.py guesser - - predict-2d-dev "unfinished/$level.json" --level "$level"
  python training/fast_guesser/calibrate.py "$model" "unfinished/$level.json"
  for part in dev test; do
    folder=submissions/fast-guesser-$level-2d-$part
    mkdir -p "$folder"
    python baselines/predict.py guesser - - "predict-2d-$part" "$folder/predictions.json" --level "$level"
    metareferee prediction score "$folder/predictions.json" "results/fast-guesser-$level-2d-$part.forecast.json"
  done
done
python training/fast_guesser/report.py
python baselines/tables.py
