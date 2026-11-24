#!/usr/bin/env bash
# Accuracy of what the app actually SAVES: raw mask vs. old conversion (largest piece, pixel centres)
# vs. new conversion (all pieces, pixel edges). Same dev split, official COCO ground truth.
set -e
C="--coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --split dev --min-area 100"
run() {
  echo "=== $1"
  PYTHONPATH=. python -m eval.simulate_clicks $C "${@:2}" --out results/dev4/$1 > /dev/null
  python -c "import json; s=json.load(open('results/dev4/$1/summary.json')); print('score', s['score'], '| mIoU@1', s['mIoU_by_click']['1'], '| mIoU@10', s['mIoU_by_click']['10'], '| NoC@85', s['NoC@85'], '| NoC@90', s['NoC@90']); [print('  ', k, v) for k, v in s['by_size'].items()]"
}
run tiny_box_raw        --backend sam2 --first-prompt box --box-jitter 0.05 --score raw
run tiny_box_largest_piece --backend sam2 --first-prompt box --box-jitter 0.05 --score polygon
run tiny_box_polygons   --backend sam2 --first-prompt box --box-jitter 0.05 --score polygons
run large_box_polygons  --backend sam2 --first-prompt box --box-jitter 0.05 --score polygons --model-id facebook/sam2.1-hiera-large
