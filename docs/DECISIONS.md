# Decision log

Every feature, model and stack choice: the user problem it solves, why this option, what was rejected, and the
evidence. Numbers refer to the benchmark (`eval/simulate_clicks.py`, COCO 2017 val subset, dev split unless stated)
and the user study (`eval/study.py`, `docs/USER_STUDY.md`). Newest decisions at the bottom of each section.

## Scope

| Decision | Problem for the user | Why | Rejected |
|---|---|---|---|
| General-purpose platform: any image domain, labels defined per project, class-agnostic AI | Annotators work on street scenes, medical scans, products, documents, satellite images; a tool tied to one dataset is useless to them | Course requirement (scope clarification) and how real tools (e.g. Roboflow) work | A COCO-specific tool with fixed classes |
| Own canvas, backend and model service | Requirement: no forking or wrapping existing annotation tools | Built on general libraries only (React, react-konva, FastAPI, SQLAlchemy, transformers) | Forking CVAT / Label Studio / X-AnyLabeling (not allowed; X-AnyLabeling is GPLv3) |

## Stack

| Decision | Problem | Why | Rejected |
|---|---|---|---|
| FastAPI + SQLAlchemy 2 + Postgres (SQLite in tests) | Annotations must persist and be queryable (counts, export, telemetry) | Typed request validation (pydantic), automatic OpenAPI docs, the same code runs on SQLite for fast tests | Flask (no built-in validation), a JSON-file store (no concurrent writes, no queries) |
| Separate model service (FastAPI) | The heavy model must not block the API and must be swappable / scalable on a GPU | One HTTP contract (`/v1/segment`) for every backend (SAM 2, GrabCut); runs natively on the Mac GPU while the rest stays in Docker | Model inside the API process (one crash takes both down; can't use MPS from Docker) |
| React + TypeScript + react-konva | Smooth polygon drawing, zoom/pan, vertex dragging in the browser | Canvas scene graph with hit-testing; types catch API mismatches at build time | Plain SVG (slow with many vertices), HTML canvas by hand (re-implementing hit-testing) |
| Docker Compose (db, backend, frontend, model) | Reviewers must run it with one command | `docker compose up` on any OS; GPU users can run the model service natively | Manual install instructions |
| Telemetry events from the UI (time-stamped actions per image and mode) | The effort saving must be *measured*, not claimed | Every click, box, vertex, zoom, commit is logged with mode; analysis caps idle gaps at 30 s | Stopwatch timing (no per-action detail), self-report |

## Model

| Decision | Problem | Why | Rejected / evidence |
|---|---|---|---|
| SAM 2.1 (Meta, Apache-2.0), pretrained, **no fine-tuning** | Outlines must work for any object in any domain | Promptable, class-agnostic, trained on SA-1B (~11 M images); a box or click is enough for a mask | Fine-tuning on COCO (would narrow it to COCO-like photos, against the "generalizes" requirement); detectors with fixed classes (YOLO: closed vocabulary, AGPL) |
| Encoder once per image, decoder per click | Interaction must feel instant | ~120 ms per new image (tiny, Apple M-series GPU), ~8 ms per click | Running the full model per click |
| Default **tiny**, optional **large** (`make model-native-accurate`) | Speed vs accuracy trade-off differs per user | Large: 0.25 fewer actions/object (95% CI 0.03-0.45; medium/large objects only, none on small) at ~0.5 s per new image | Large by default (4x slower image open for a modest gain) |
| GrabCut as the baseline | "Model quality" needs a reference point | Classical, training-free interactive segmentation, given the same box | No baseline. Evidence: SAM 2 needs 3.6 fewer actions/object (CI 2.9-4.3), better on 67 of 69 differing instances |

## Interaction design (all measured on the dev split, then frozen)

| Decision | Problem | Evidence |
|---|---|---|
| Feed the previous mask back to SAM 2 with every correction click | Corrections sometimes made the mask *worse* (38 of 100 instances) | Drops 38 -> 19; IoU after 10 clicks 0.83 -> 0.89 |
| First click: keep the **largest** of SAM's 3 candidates | A single click is ambiguous (bus window vs bus) | First-click IoU 0.62 -> 0.68; picking SAM's own best score had no effect |
| **Box first** is the default tool, clicks then correct | Click-first starts from a poor mask | -0.56 actions/object (CI -0.79 to -0.32); small objects -1.14, better on 11 of 11 differing |
| Zoom-in refinement for small objects: **rejected** | Small objects are hardest | Made small objects worse (never reaching 0.85 IoU: 32% -> 64%); the hard small cases are occluded/thin, not low-resolution |
| Save **every piece** of an object, traced along pixel edges | The app stored only the largest piece, through pixel centres: even a perfect mask lost up to 0.28 IoU | Saved labels now equal the raw mask (IoU after 10 actions 0.895 vs 0.896); dropping pieces alone cost 0.06 |
| Drop specks < 3% of the outline; simplify no finer than 0.4 px | SAM leaves bits of ground/fence; vertex clutter makes editing slow | No accuracy change on COCO (0.8955 vs 0.8952); up to ~45% fewer vertices |
| Zoom / pan | Small objects can't be clicked precisely at fit-to-screen | Required for both modes; zoom is logged as effort |
| "Mark done" refuses while an outline is unsaved | In the study 8 AI outlines were silently discarded | Found by the study's telemetry; the guard makes the loss impossible |

## Any image domain

| Decision | Problem | Why |
|---|---|---|
| Display copy + original for non-web formats | Browsers can't show TIFF/DICOM; 16-bit data cast to 8-bit turns black/white | Canvas and SAM 2 get an 8-bit image of identical size; the original is kept and exported (`originals/`) |
| Percentile stretch (0.5-99.5% per band) | Medical/scientific images use a small part of their range | Robust to outliers and NaN (SAR); keeps contrast |
| DICOM: modality LUT + the file's own window (PS3.3 C.11.2.1.2), MONOCHROME1 inverted | Clinicians expect the scan's intended window | Tested: water 0 HU -> mid-grey under C40/W400 |
| Multi-band rasters: 2 bands -> false colour, >3 bands -> bands 1-3 | SAR (VV/VH) and multispectral images | Shown to the user in the image tooltip so nothing is hidden |

## Labels

| Decision | Problem | Why |
|---|---|---|
| Labels are project data (list + colours), never code | Users bring their own classes | Per-project label editor: add, rename, recolour, reorder (order = hotkeys 1-9), delete |
| Rename updates existing annotations; deleting a used label requires "move to" or "delete them" | Renaming or deleting must not corrupt existing work | No annotation can end up with an unknown label (tested) |

## Evaluation

| Decision | Why |
|---|---|
| Dev/test split by image (30/70), all tuning on dev, test run once | Prevents tuning on the numbers we report |
| Official COCO rasterization (pycocotools) for ground truth | OpenCV filled polygons differently: a perfect 15x12 px prediction scored only 0.865 |
| Paired bootstrap CIs (`eval/compare_runs.py`) | Distinguishes real differences from noise on the same instances |
| User study: within-subject, ABBA blocks, no image labelled twice, quality vs COCO gold | One annotator, so practice and learning effects must be controlled; speed without quality is meaningless |
| Report protocol deviations instead of hiding them (8 redone images; analysis with and without) | Honest evidence: -30% time with them, -46% (CI 9-69 s) without; actions -85% either way |
