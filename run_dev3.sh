#!/usr/bin/env bash
# Re-measure with the official COCO ground-truth rasterization and real GPU timings.
set -e
C="--coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --split dev --min-area 100 --save-worst 12"
run() {
  echo "=== $1"
  PYTHONPATH=. python -m eval.simulate_clicks $C "${@:2}" --out results/dev3/$1 > /dev/null
  python -c "import json; s=json.load(open('results/dev3/$1/summary.json')); print('gt', s['gt_rasterizer'], '| n', s['n_instances'], '| mIoU@1', s['mIoU_by_click']['1'], '| mIoU@10', s['mIoU_by_click']['10'], '| NoC@85', s['NoC@85'], '| NoC@90', s['NoC@90'], '| latency', s['latency_ms']); [print('  ', k, v) for k, v in s['by_size'].items()]"
}
run grabcut_box  --backend grabcut --first-prompt box --box-jitter 0.05
run tiny_click   --backend sam2
run tiny_box     --backend sam2 --first-prompt box --box-jitter 0.05
run large_click  --backend sam2 --model-id facebook/sam2.1-hiera-large
run large_box    --backend sam2 --first-prompt box --box-jitter 0.05 --model-id facebook/sam2.1-hiera-large
