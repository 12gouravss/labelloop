# Contributing

- `make test` and `make lint` must pass; CI runs both plus a frontend build and a Docker smoke test.
- **Add a model:** implement `Segmenter` in `model_service/app/backends/`, register it in `create_backend`, add a test with a synthetic image (see `test_grabcut.py`). Keep heavy imports inside the constructor so the light image still builds.
- **Add an export format:** add it to `backend/app/services/export.py` and a test in `backend/tests/test_api.py` that checks the geometry, not just that a file exists.
- Schema changes need an Alembic migration (not set up yet — first contributor to need one, please add it).
- Good first issues: zoom/pan on the canvas, COCO import, per-class colour picker, keyboard shortcut overlay.
