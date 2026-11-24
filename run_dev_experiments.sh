#!/usr/bin/env bash
# Dev-set experiments (first 100 shuffled instances). Run from the repo root in the labelloop-model env.
set -e
C="--coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --split dev --save-worst 12"
run() { echo "=== $1"; PYTHONPATH=. python -m eval.simulate_clicks $C --backend sam2 "${@:2}" --out results/dev/$1 | tail -25; }
run tiny_click
run tiny_largest   --multimask-first --first-select largest
run tiny_box       --first-prompt box --box-jitter 0.05
for size in small base-plus large; do
  run ${size}_click --model-id facebook/sam2.1-hiera-$size
done
echo "=== grabcut_box"; PYTHONPATH=. python -m eval.simulate_clicks $C --backend grabcut --first-prompt box --box-jitter 0.05 --out results/dev/grabcut_box | tail -25
