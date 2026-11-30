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

## AI that works on new image types and classes (label assistance)

No model is trained on a fixed class list. Three pretrained, open-vocabulary models (all Apache-2.0) take the
project's own label names as text, and the project's own labelled objects as examples.

| Decision | Problem | Why |
|---|---|---|
| Class suggestion = SigLIP zero-shot (label names) blended with few-shot kNN (the user's labelled objects from *other* images). *Superseded*: replaced by a per-project logistic regression with a self-check (EXPERIMENT_LOG section 11) | Users define any labels; the AI must name objects it was never trained on | Works from the first object (names) and improves as the user labels (examples). Few-shot weight = n/(n+10), and only redistributes probability among labels that have examples, so an unlabelled label is not pushed out |
| Suggestion is used automatically only where the AI has proven itself on the project's own labels (cross-validated, >= 95 % right, after 6+ labelled objects); otherwise shown as chips. Replaces a fixed p >= 0.7 threshold: | A wrong automatic label is worse than none: it is easy to miss | COCO dev (97 objects, 6 labels): at 0.6 the automatic label was wrong 1 in 13 times; at 0.7 it is used for 91% of objects and right 95.5% (names only), 66% / 98.4% once the user has examples. The margin had no effect in any setting. Out of domain the fixed threshold failed (stomata: labels set automatically for 100 % of objects, 31 % right), hence the per-project check |
| Open-set guard: SigLIP's sigmoid per (object, label) < 0.0008 = "none of your labels fits - new label?", unless the object clearly resembles the user's examples (similarity >= 0.78) | The ranking always picks one of the existing labels, even for an object whose label is missing | COCO dev, leave-one-label-out: the label-name signal separates well (AUROC 0.94; the name signal alone catches 77% of missing-label objects while keeping 95% of normal ones; the rule used in the app, with the examples override, catches 71% and wrongly warns on 5%); the examples signal is weaker (AUROC 0.81), so requiring both caught only 24%. Examples now only overrule when clearly similar (helps labels with uninformative names) |
| Embeddings stored per annotation, computed lazily, cleared when the outline changes, tagged with the model id | Few-shot needs the user's examples, without slowing down saving | Earlier work (e.g. the user study) becomes examples automatically; a model change never mixes embeddings |
| Auto-annotate = OWLv2 prompted with the label names -> SAM 2 outline per box -> proposals the user accepts or rejects | Speed up images with many objects of known labels | Nothing is saved without review; Mark done is blocked while proposals are unreviewed; objects already annotated are not proposed again |
| Missed-object check = OWLv2 prompted with the project's labels (low threshold), minus everything an annotation accounts for, before Mark done | The user study showed omissions: 12 COCO objects missed in AI-assisted mode vs 4 manual (`data_eval/study/results/study_summary.json`) | First version used class-agnostic objectness: it caught 84% of forgotten objects but raised ~9 false flags per image (anything object-like), unusable. Label-prompted version on the same forgotten objects: at 0.15, 78% found with 0.96 false flags per image (objectness at a similar 74%: 8.5 per image) Shown once per image; clicking a flagged box starts an AI outline; a second Mark done continues. Same filter (`backend/app/services/geometry.py`) in app and evaluation |
| Box conversion checked against transformers' own OWLv2 post-processing (max difference 1e-5 px) | OWLv2 pads images to a square, an easy source of shifted boxes | Verified for landscape and portrait images |
| No fine-tuning of SAM 2 / OWLv2 / SigLIP | Fine-tuning on COCO would specialise the models to COCO classes, against the any-domain requirement | Generalisation comes from open-vocabulary pretraining plus per-project few-shot examples; measured per domain in step 3 |

## Evaluation

| Decision | Why |
|---|---|
| Dev/test split by image (30/70), all tuning on dev, test run once | Prevents tuning on the numbers we report |
| Official COCO rasterization (pycocotools) for ground truth | OpenCV filled polygons differently: a perfect 15x12 px prediction scored only 0.865 |
| Paired bootstrap CIs (`eval/compare_runs.py`) | Distinguishes real differences from noise on the same instances |
| User study: within-subject, ABBA blocks, no image labelled twice, quality vs COCO gold | One annotator, so practice and learning effects must be controlled; speed without quality is meaningless |
| Auto-annotate stays prompted by label names; visual examples (OWLv2 queried with the user's labelled objects) tested and rejected | Label names fail in domains whose names do not describe the look | With visual examples F1 reached only 0.06–0.32 in those domains even with the best threshold per domain, and lower than label names on COCO (0.57 vs 0.74) and thermal (0.17 vs 0.50); details in EXPERIMENT_LOG section 13. SAM 3 not used: gated weights with uncertain access, and its example boxes must be in the same image |
| Generalisation measured on Roboflow 100 domains (MRI, microscopy, documents, thermal, satellite, fine-grained electronics; CC BY 4.0) with all thresholds frozen from COCO dev (`eval/prepare_rf100.py`, `eval/eval_domains.py`) | The requirement is any image domain and any user labels; COCO is the easy case. Includes datasets whose label names are meaningless (label0/1/2) or misleading (cloud patterns named Fish/Flower) to test learning from the user's own labels |
| Report protocol deviations instead of hiding them (8 redone images; analysis with and without) | Honest evidence: -30% time with them, -46% (CI 9-69 s) without; actions -85% either way |
