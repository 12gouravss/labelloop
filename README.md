# LabelLoop

AI-assisted image annotation platform with a **closed learning loop**: a promptable segmentation model (SAM 2) turns a few clicks into a mask, every accepted or corrected annotation is logged, and the same logs power a reproducible measurement of how much labeling effort the AI actually saves.

Built for the *AI Vision* course project (SRH University Heidelberg). Written from scratch (no fork or wrapper of CVAT, Label Studio or similar tools).

> **Status: scaffold (day 1).** Upload, manual tools, SAM 2 click/box assistance, vertex correction, COCO/YOLO export, telemetry and the evaluation scripts exist. The learning loop, quality control and the full evaluation are on the [roadmap](#roadmap).

## Quick start

Requires Docker with Compose. Running anything outside Docker (tests, `make model-native`) needs **Python 3.10+** (3.11 recommended); the macOS system Python 3.9 will not work.

```bash
docker compose up --build            # SAM 2.1 (tiny). First start downloads the weights, ~150 MB.
# open http://localhost:8080
```

No weights / no torch (classical GrabCut baseline only, much faster to build):

```bash
make up-light       # = MODEL_BACKEND=grabcut WITH_SAM2=0 docker compose up --build
```

**Apple silicon note:** Docker on macOS cannot use the Mac GPU (MPS), so the containerized SAM 2 runs on CPU. For GPU speed run only the model service natively:

```bash
make model-native                    # terminal 1 (uses MPS automatically); or: make model-native-accurate
MODEL_SERVICE_URL=http://host.docker.internal:8001 docker compose up --build db backend frontend   # terminal 2
```

`make model-native-accurate` runs SAM 2.1 **large** instead of tiny: on our COCO dev set it needs 0.25 fewer actions
per object (95% CI 0.03–0.45; gains on medium/large objects, none on small ones) at ~0.5 s instead of ~0.12 s per new
image on an M-series GPU. The top bar shows which model is running (e.g. `AI: sam2 large on mps`).

## Usage

1. Create a project (name + classes), upload images.
2. **AI-assisted mode (default tool: AI box `B`):** drag a tight box around one object; then left-click a missed part to add it, right-click / `Shift`+click a wrong part to remove it; `Enter` accepts. Box-first needs significantly fewer actions than click-first in our benchmark (−0.56 per object, 95% CI −0.79 to −0.32; −1.1 on small objects). `S` = click-only mode.
   **View:** mouse wheel / trackpad pinch zooms at the cursor, `Space`+drag or middle-drag pans, `0` fits the image, `+`/`−` zoom. Zoom in for small objects.
3. **Correct:** `V` (select) → click a shape → drag vertices, `Del` removes, `1–9` changes the class.
4. **Manual mode** (polygon `P`, box `B`) is the baseline condition for the effort study.
5. *Mark done & next*, then export **COCO**, **YOLO** or **YOLO-seg** (zip with the images included).

## Architecture

```
 browser (React + TS + Konva)
        │  /api
        ▼
 nginx ──► backend (FastAPI, SQLAlchemy, Postgres)  ──►  model service (FastAPI)
              │  projects, images, annotations,             ├─ backends/sam2.py      SAM 2.1 via 🤗 transformers
              │  telemetry events, export                   └─ backends/grabcut.py   classical baseline (OpenCV)
              └─ ./data (images)  ◄── shared volume ──────►  reads images by path; caches image embeddings
```

- **Why a separate model service:** models are heavy and change often; the backend stays small, and a model can run on another machine/GPU without touching app code. New models implement `Segmenter.prepare()` / `predict()` (`model_service/app/backends/base.py`).
- **Why SAM 2 embedding caching:** the image encoder runs once per image; each click only runs the light mask decoder, which is what makes interactive use possible on CPU/MPS.
- **Coordinates:** all geometry is stored in original-image pixels. EXIF orientation is baked in at upload so browser display and model input agree.

## Evaluation (reproducible)

Protocol and metrics: [`docs/EVALUATION.md`](docs/EVALUATION.md).

Prepare ground truth once (a license-filtered COCO 2017 subset; the first run downloads ~240 MB of annotations):

```bash
pip install -r eval/requirements.txt          # in the same Python 3.10+ env as the model service
PYTHONPATH=. python -m eval.prepare_coco_subset --classes dog cat car bus bicycle bottle --n 150 --out data_eval/coco_subset
```

This writes `images/`, `instances_subset.json` (hidden gold) and `ATTRIBUTION.csv`. Upload `images/` to the app to annotate it; keep the JSON out of sight until you compare.

```bash
# Model quality: simulated clicks (NoC@85/90, mIoU per click) on any COCO-format ground truth
PYTHONPATH=. python -m eval.simulate_clicks --coco gt/instances.json --images gt/images --backend sam2 --out results/sam2
PYTHONPATH=. python -m eval.simulate_clicks --coco gt/instances.json --images gt/images --backend grabcut --out results/grabcut

# Is B better than A? Paired bootstrap 95% CIs over the same instances, broken down by object size
PYTHONPATH=. python -m eval.compare_runs results/run_a results/run_b

# Effort saved: from the app's own telemetry (manual vs assisted sessions)
curl localhost:8080/api/projects/1/events > events.json
PYTHONPATH=. python -m eval.analyze_telemetry events.json
```

## Development

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
make test                      # backend, model service and eval tests
make dev-backend               # API on :8000
make dev-frontend              # UI on :5173 (proxies /api)
```

## Roadmap

- [x] Upload, polygon/box tools, vertex correction, classes, done-status
- [x] SAM 2 clicks + box prompts, GrabCut baseline, embedding cache
- [x] COCO / YOLO / YOLO-seg export with images
- [x] Telemetry events + effort analysis, oracle-click benchmark (NoC)
- [ ] Online class suggestion (frozen features + kNN) and review queue ordered by uncertainty
- [ ] Automatic mask proposals per image
- [ ] mAP evaluation of fine-tuned detector (offline, GPU server)
- [ ] Label-error detection, automation-bias measurement
- [ ] Optional: SAM 3 text prompts (GPU profile), COCO import, zoom/pan, Alembic migrations

## Models, data and licenses

| Component | Source | License |
|---|---|---|
| SAM 2.1 | Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024 — via Hugging Face `facebook/sam2.1-hiera-tiny` | Apache-2.0 |
| GrabCut | Rother et al., *“GrabCut”: interactive foreground extraction…*, SIGGRAPH 2004 — OpenCV | Apache-2.0 |
| Libraries | FastAPI, SQLAlchemy, Pydantic, OpenCV, Pillow, PyTorch, 🤗 Transformers, React, Konva | MIT / BSD / Apache-2.0 |

Datasets used for evaluation are listed with licenses in [`docs/DATASETS.md`](docs/DATASETS.md). This repository's own code is MIT-licensed.

## AI label assistance (any labels, any image type)

All three features use the project's own label names and the user's own labelled objects. No model is trained on a fixed class list.

| Feature | Model (pretrained, Apache-2.0) | What the user sees |
|---|---|---|
| Label suggestion | SigLIP (`google/siglip-base-patch16-224`) zero-shot + few-shot from your labels | Chips while outlining; used automatically only when confident; "new label?" when none fits |
| Auto-annotate image | OWLv2 (`google/owlv2-base-patch16-ensemble`) + SAM 2 outlines | Proposals to accept ✓ / reject ✗; Mark done waits until all are reviewed |
| Missed-object check | OWLv2 objectness | Orange "missed?" boxes before Mark done; click one to outline it |

The models download on first use (~1.5 GB in total). Evaluate them on any COCO-format dataset:

```
python -m eval.eval_assist --coco data_eval/coco_subset/instances_subset.json --images data_eval/coco_subset/images --split dev --out results/assist_coco_dev
```

Thresholds (`SUGGEST_CONFIDENT_P`, `SUGGEST_CONFIDENT_MARGIN`, `SUGGEST_MIN_MATCH`, `SUGGEST_MIN_EXEMPLAR_SIM`) are backend environment variables, calibrated from that evaluation (see docs/DECISIONS.md).
