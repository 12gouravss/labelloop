# User study: manual vs. AI-assisted annotation

Single-annotator, within-subject pilot study. It measures **effort** (active time and actions per object, from the
app's telemetry) and **label quality** (IoU of every exported label against the hidden COCO ground truth).

## Design

| Block | Mode | Images | Purpose |
|---|---|---|---|
| B0 | warm-up (try both) | 3 | learn the tools; not scored |
| B1 | manual | 10 | |
| B2 | AI-assisted | 10 | |
| B3 | AI-assisted | 10 | |
| B4 | manual | 10 | |

* Images come from the benchmark's **test split** (never used for tuning), with 1–4 objects of
  `dog cat car bus bicycle bottle`, all ≥ 100 px² (no ambiguous specks).
* **No image is labelled twice** (that would make the second pass faster regardless of the tool). The 40 images form
  two sets balanced by object count, size and class; one set is labelled manually, the other with AI assistance.
* **ABBA order** (manual → assisted → assisted → manual) spreads practice effects over both modes equally.
* Same quality standard in both modes; quality is checked against COCO, so "faster but sloppier" is visible.

Limitations to state in the report: one annotator who also built the tool; COCO polygons are themselves approximate;
few small objects (images with tiny objects were excluded to keep the task unambiguous).

## Steps

Run everything from the repo root in the `labelloop-model` environment, with the model service and the stack running.

**1. Prepare the images (once)**

```bash
PYTHONPATH=. python -m eval.study prepare --coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --out data_eval/study
```

Creates `data_eval/study/upload/` (43 images named `B0-WARMUP_01_…`, `B1-MANUAL_01_…`, …), `manifest.csv` and
`gold.json`. Do **not** open `gold.json` before you finish.

**2. Create a fresh project** named `study` with the classes exactly `dog, cat, car, bus, bicycle, bottle`
(lowercase; the names must match COCO for scoring). Hotkeys then are 1 dog, 2 cat, 3 car, 4 bus, 5 bicycle, 6 bottle.

**3. Upload all 43 images at once** (`+ Upload images`, open `data_eval/study/upload`, Cmd+A, Open). The list must
start with `B0-WARMUP_01_…` and end with `B4-MANUAL_10_…`. Upload only once: duplicates get renamed and break scoring.

**4. Label, block by block.** The file name prefix says which mode to use.

* Rules for every image: label **every** visible dog, cat, car, bus, bicycle and bottle; one annotation per object,
  including all its visible pieces; choose the class first (keys 1–6); aim for the quality you would hand in; zoom is
  allowed in both modes. Then click **Mark done & next image**. Do not go back to finished images.
* **B0 (warm-up):** try both modes; not scored.
* **B1 and B4 (MANUAL):** click **Manual** in the top bar; use **Polygon (P)** only — click the outline, click the
  first point (or Enter) to close; fix vertices with Select (V).
* **B2 and B3 (ASSISTED):** click **AI-assisted**; use **AI box (B)**: drag a tight box, left-click to add a missed
  part, right-click to remove a wrong part, **Enter** to accept; fix vertices with Select (V) if needed.
* Check the mode button at the start of every block. Breaks are fine between images (idle time over 30 s is not
  counted) but don't leave an image half-done.

**5. Collect the data** (replace `<ID>` with the project id: `curl -s localhost:8080/api/projects`):

```bash
mkdir -p data_eval/study/raw
curl -s localhost:8080/api/projects/<ID>/events > data_eval/study/raw/events.json
curl -s localhost:8080/api/projects/<ID>/images > data_eval/study/raw/images.json
```

Then click **Export COCO** (all images, not only "done") and unzip `annotations.json` into `data_eval/study/raw/`.

**6. Analyze**

```bash
PYTHONPATH=. python -m eval.study analyze --study data_eval/study --events data_eval/study/raw/events.json --images-json data_eval/study/raw/images.json --export data_eval/study/raw/annotations.json
```

Writes `data_eval/study/results/study_summary.json` (by mode, by block, manual − assisted with 95% bootstrap CIs,
failure cases, warnings) and `study_per_image.csv`. Warnings list images labelled in the wrong mode or skipped.

## What goes into the report

* Seconds and actions per object, manual vs. assisted, with 95% CIs, and the relative time saved.
* Mean IoU vs. COCO for both modes (assisted should be at least as accurate), missed / extra / wrong-class labels.
* Per-block table (B1…B4) to show whether practice, not the tool, explains the difference.
* 3–4 failure cases from `failure_cases` with screenshots and the reason (occlusion, thin parts, small objects…).
