# Evaluation protocol

Fixed *before* collecting results, so the report cannot be accused of cherry-picking.

## 1. Model quality (no humans, fully reproducible)

| Question | Metric | Script |
|---|---|---|
| How many clicks does the model need to reach a good mask? | **NoC@85, NoC@90** (mean number of clicks, capped at 10), failure rate = share of instances not reaching the threshold, **mIoU after k clicks** | `eval/simulate_clicks.py` |
| Is the learned model better than a classical method? | same metrics, backend `grabcut` vs `sam2` | same script |
| Does a detector fine-tuned on the exported labels work? | **mAP@[.5:.95]**, AP50 (COCO protocol, `pycocotools`) — offline on the GPU server | `eval/coco_map.py` *(todo)* |
| Where does it fail? | per-category and per-size breakdown from `per_instance.csv`; ≥ 6 annotated failure screenshots | notebook *(todo)* |

Oracle click policy: first click = interior point farthest from the border of the ground-truth mask; each next click = centre of the largest remaining error blob (positive for missed foreground, negative for spurious foreground). This is the standard protocol in the interactive-segmentation literature, so numbers are comparable in spirit, but **simulated clicks are cleaner than human clicks**: treat NoC as a model benchmark, not as the user's experience.

**Known bias to report:** SAM models were trained on SA-1B, which overlaps in visual style with common benchmarks such as COCO. Results on COCO are therefore an optimistic estimate. A domain-shift set (Sentinel-1 SAR tiles) is evaluated separately.

## 2. Effort saved (humans, from the app's own telemetry)

- **Design:** within-subject. Each participant labels two disjoint image sets of equal difficulty, one in *Manual* mode and one in *AI-assisted* mode; order counterbalanced across participants. Target n ≥ 4 participants × 20 images per condition.
- **Measured per (participant, image):** active time (gaps between events capped at 30 s), number of interactions (clicks, vertices), annotations committed, share of annotations whose source is the AI.
- **Reported:** mean/median seconds per annotation per mode, relative reduction, and a **95% bootstrap CI** of the difference (`eval/analyze_telemetry.py`). With n this small, say so; do not claim significance the data cannot support.

## 3. Label quality (does speed cost accuracy?)

Compare manual and assisted annotations of the same images against a gold subset (IoU, boundary IoU). Report whether assisted labels are *worse* — annotators can accept plausible-looking wrong masks (automation bias). Speed without this check is not a result.

## 4. Learning-loop curve *(after the loop is built)*

Class-suggestion accuracy and "accepted without edit" rate as a function of the number of labeled objects (learning curve). Plot with confidence bands over ≥ 3 random orders of the same images.

## Threats to validity (to be written up in the report)

Small sample; participants are classmates with similar background; the author knows the tool; image sets may differ in difficulty; simulated clicks ≠ human clicks; SAM training-data overlap with benchmarks.
