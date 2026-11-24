#!/usr/bin/env bash
# Dev experiments incl. small objects (min area 100 px^2; image-level dev split, 30% of images).
# Run from the repo root in the labelloop-model env.
set -e
C="--coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --split dev --min-area 100 --save-worst 12"
run() {
  echo "=== $1"
  PYTHONPATH=. python -m eval.simulate_clicks $C --backend sam2 "${@:2}" --out results/dev2/$1 > /dev/null
  python -c "import json; s=json.load(open('results/dev2/$1/summary.json')); print('n', s['n_instances'], '| mIoU@1', s['mIoU_by_click']['1'], '| mIoU@10', s['mIoU_by_click']['10'], '| NoC@85', s['NoC@85'], '| latency', s['latency_ms']); [print('  ', k, v) for k, v in s['by_size'].items()]"
}
run tiny_click
run tiny_click_zoom  --zoom
run tiny_box         --first-prompt box --box-jitter 0.05
run tiny_box_zoom    --first-prompt box --box-jitter 0.05 --zoom
run large_box        --first-prompt box --box-jitter 0.05 --model-id facebook/sam2.1-hiera-large
run large_box_zoom   --first-prompt box --box-jitter 0.05 --model-id facebook/sam2.1-hiera-large --zoom
