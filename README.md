# LabelLoop

An AI-assisted image annotation tool for **any image domain**. Users create projects with **their own labels**, upload
images of any type (photos, 16-bit microscopy, multi-band satellite rasters, DICOM scans), outline objects with the help
of pretrained models, and export the annotations **with the images** in COCO or YOLO format.

Built from scratch for the *AI Vision* course project at SRH University Heidelberg: no existing annotation tool was
forked or wrapped. Full report: [`report/LabelLoop_Report.docx`](report/LabelLoop_Report.docx).

## Submission

| Item | Where |
|---|---|
| Report | [`report/LabelLoop_Report.docx`](report/LabelLoop_Report.docx) (PDF uploaded on Moodle) |
| Source code | https://github.com/12gouravss/labelloop |
| Run with one command | `docker compose up --build`, then open http://localhost:8080 ([Quick start](#quick-start)) |
| Evaluation scripts | [`eval/`](eval/), results in [`results/`](results/) ([Reproducing the results](#reproducing-the-results)) |
| Exported annotations with images (COCO) | [`dataset_stomata/`](dataset_stomata/) – [`STOMATA-coco.zip`](dataset_stomata/STOMATA-coco.zip) |
| Demo video | uploaded on Moodle |
| Experiment log and design decisions | [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md), [`docs/DECISIONS.md`](docs/DECISIONS.md) |

## Requirements and where they are met

| Requirement | How LabelLoop meets it | Evidence |
|---|---|---|
| Users upload images and label them | Upload (JPEG, PNG, WebP, TIFF incl. 16-bit and multi-band, DICOM), polygon / box / AI tools, zoom and pan, edit and delete | `frontend/`, `backend/app/services/ingest.py` |
| At least one model actively helps, integrated in the app | SAM 2.1 outlines from a box or clicks; SigLIP suggests labels; OWLv2 auto-annotates and checks for missed objects | Report section 3 |
| Annotations saved and exportable | PostgreSQL; export COCO, YOLO, YOLO-seg as a zip **with the images** (and the original files of converted formats) | `backend/app/services/export.py` |
| Evidence: model quality | Click-simulation benchmark vs. the classical GrabCut baseline, paired bootstrap confidence intervals | Report 5.1, `results/` |
| Evidence: effort saved vs. manual | User study, ABBA design, 63 images, measured from the app's own telemetry | Report 5.2, `docs/USER_STUDY.md` |
| Evidence: failure cases | Worst cases, small objects, six other image domains, every failed attempt and its fix | Report 5.4, 6, 7; `docs/EXPERIMENT_LOG.md` |
| Every feature, model and stack choice justified | Decision log: the problem, the choice, the rejected alternative, the measured evidence | `docs/DECISIONS.md` |
| Pretrained models and libraries cited | Model and licence table below; references in the report | This README, report references |
| No forking or wrapping of annotation tools | Own canvas (react-konva), own API, own model service | Source code |
| Any image domain, user-defined labels, AI that generalises (clarification) | Format conversion; per-project label editor; open-vocabulary models that take the project's label names and learn from the user's labels | Report 2.3, 2.4, 3.3, 5.4 |
| Runs with one command | `docker compose up --build` | Quick start below |
| Evaluation scripts | `eval/` (all results reproducible, see below) | Reproducing the results |
| One dataset annotated with the tool, exported with its images | 20 stomata microscopy images, 48 objects, labels *open* / *closed* | [`dataset_stomata/`](dataset_stomata/) |

## Results at a glance

| What | Result |
|---|---|
| Outline quality (COCO, 97 objects) | SAM 2.1 needs **3.0 actions per object** to reach IoU 0.85; GrabCut needs 6.7 (difference 3.6, 95 % CI 2.9–4.3) |
| Effort saved (user study, 63 images) | **−85 % actions** (30.3 → 4.7 per object), **−46 % time** (81 → 44 s, CI 9–69 s), outlines as accurate as manual (IoU 0.844 → 0.862), but more objects missed (4 → 12) |
| Label suggestion (COCO) | 92 % correct from label names alone |
| Auto-annotate (COCO) | finds 81 % of objects, 68 % of proposals correct |
| Missed-object check (COCO) | finds 78 % of forgotten objects, under 1 false flag per image |
| Six other domains (MRI, microscopy, documents, thermal, satellite, electronics) | strong where label names describe the look; weak where they do not – documented, with the fixes and rejected alternatives |
| Learning curve (0 → 40 labelled objects per label) | stomata 31 → 62 %, MRI 27 → 49 %, clouds 26 → 47 %; on COCO the AI labels 87–98 % by itself from 5 per label |
| Annotated dataset (stomata) | 33 s and 4.3 actions per object; AI label suggestions right for 6 of the first 10 objects, all of the last 10 |

## Quick start

Requires Docker with Compose.

```bash
docker compose up --build
```

Open **http://localhost:8080**. The first build downloads PyTorch; the first start of each AI feature downloads its
model weights (SAM 2.1 tiny ~150 MB, SigLIP and OWLv2 ~1.5 GB together), kept in a Docker volume afterwards.

**Faster on a Mac.** Docker on macOS cannot use the Apple GPU, so the AI runs on the CPU there. For interactive speed,
run the model service natively (Python 3.10+) and the rest in Docker:

```bash
make model-native                                                                          # terminal 1
MODEL_SERVICE_URL=http://host.docker.internal:8001 docker compose up -d --build db backend frontend   # terminal 2
```

**Without any model weights** (classical GrabCut outlines only, quick build): `make up-light`.

## Using it

1. **Create a project** (left column): a name and your labels, comma separated, e.g. `person, car, bus`.
2. **Upload images.** Formats the browser cannot show (TIFF, DICOM, 16-bit) are converted for display; the original is
   kept and exported.
3. **AI-assisted mode, AI box tool (B):** drag a box around an object; SAM 2.1 outlines it. Click to add a missed part,
   right-click to remove a wrong part, `Enter` to save. The AI suggests a label (`1–9` or a click to choose).
4. **Auto-annotate this image** (right column): finds objects of all your labels at once; accept ✓ or reject ✗ each.
5. **Mark done & next image.** The missed-object check marks possibly unlabelled objects in orange first.
6. **Export** COCO, YOLO or YOLO-seg (top bar), optionally only finished images.
7. **Project insights** (top bar): how much the AI helped in this project, measured from your own work – time and
   actions per object (manual vs AI-assisted), whether the label suggestions improve as you label, where the outlines
   came from.

Manual mode (polygon and box tools without AI) is the baseline used in the user study.

## Architecture

```
 browser: React + TypeScript + react-konva          (canvas, tools, label editor, telemetry)
        │  /api
        ▼
 nginx ──► backend: FastAPI + SQLAlchemy + PostgreSQL  (projects, labels, images, annotations, export, telemetry)
                │
                └──► model service: FastAPI + PyTorch + transformers
                       ├─ SAM 2.1     outlines from boxes / clicks (image encoded once, ~8 ms per click)
                       ├─ SigLIP      label suggestion with a per-project self-check
                       └─ OWLv2       auto-annotate and missed-object check
```

The model service is separate so a crash or a slow model never blocks the app, and so it can run on a GPU machine or
natively on a Mac. Reasons for every choice: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Models, data and licences

No model was trained or fine-tuned for this project; the only learning is a small per-project classifier on the user's
own labels.

| Component | Use | Source | Licence |
|---|---|---|---|
| SAM 2.1 hiera-tiny (optional large) | Outlines | Ravi et al., 2024, `facebook/sam2.1-hiera-tiny` | Apache-2.0 |
| SigLIP base patch16-224 | Label suggestion | Zhai et al., 2023, `google/siglip-base-patch16-224` | Apache-2.0 |
| OWLv2 base patch16 ensemble | Auto-annotate, missed-object check | Minderer et al., 2023, `google/owlv2-base-patch16-ensemble` | Apache-2.0 |
| GrabCut (OpenCV) | Baseline | Rother et al., 2004 | Apache-2.0 |
| DINOv2 base | Evaluated only | Oquab et al., 2023, `facebook/dinov2-base` | Apache-2.0 |
| COCO 2017 subset | Benchmark, user study | Lin et al., 2014 | annotations CC BY 4.0; images filtered to permissive Flickr licences, listed in `ATTRIBUTION.csv` |
| Roboflow 100 (6 datasets) | Generalisation test, annotated dataset | Ciaglia et al., 2022 | CC BY 4.0 |
| Libraries | | FastAPI, SQLAlchemy, PyTorch, transformers, scikit-learn, OpenCV, pycocotools, tifffile, pydicom, React, react-konva | MIT / BSD / Apache-2.0 |

This repository's own code is MIT-licensed.

## Reproducing the results

All scripts run from the repository root in a Python 3.10+ environment with the model service requirements
(`make model-install` and `pip install -r eval/requirements.txt`).

| Result | Command | Output |
|---|---|---|
| COCO subset (150 images) | `PYTHONPATH=. python -m eval.prepare_coco_subset --source hf --classes dog cat car bus bicycle bottle --n 150 --out data_eval/coco_subset` | `data_eval/coco_subset/` |
| Outline benchmark, SAM 2.1 | `PYTHONPATH=. python -m eval.simulate_clicks --coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --split dev --min-area 100 --backend sam2 --first-prompt box --box-jitter 0.05 --score polygons --out results/sam2_box` | `summary.json` |
| Outline benchmark, GrabCut | same command with `--backend grabcut --out results/grabcut_box` | `summary.json` |
| Difference with confidence interval | `PYTHONPATH=. python -m eval.compare_runs results/grabcut_box results/sam2_box` | printed table |
| User study | `PYTHONPATH=. python -m eval.study analyze --events events.json --images-json images.json --export annotations.json` (exports from the app, see `docs/USER_STUDY.md`) | printed table |
| Learning curve | `PYTHONPATH=. python -m eval.learning_curve --out results/learning_curve` | `learning_curve.json` |
| Label assistance, COCO | `python -m eval.eval_assist --coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --split dev --out results/assist_coco_dev` | `summary.json` |
| Six other domains | `python -m eval.prepare_rf100` then `python -m eval.eval_domains --root data_eval/rf100 --out results/assist_domains --reference results/assist_coco_dev` | `domains.md` |

## Repository layout

```
frontend/        React app (canvas, tools, label editor)
backend/         FastAPI app, database models, export, format conversion
model_service/   SAM 2.1, SigLIP and OWLv2 behind one HTTP API
eval/            benchmark, user study, label-assistance and domain evaluation (+ tests)
docs/            EXPERIMENT_LOG.md, DECISIONS.md, USER_STUDY.md, EVALUATION.md, DATASETS.md
results/         raw results of every run in the report
dataset_stomata/ the dataset annotated with LabelLoop (COCO + images + attribution)
report/          the report and its figures
```

## Tests

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
make test      # backend, model service and evaluation tests
```
