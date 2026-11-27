.PHONY: up up-light down test lint model-install model-native model-native-accurate dev-backend dev-frontend

up:            ## full stack with SAM 2
	docker compose up --build

up-light:      ## full stack with the GrabCut baseline only (no torch, no weights)
	MODEL_BACKEND=grabcut WITH_SAM2=0 docker compose up --build

down:
	docker compose down

test:          ## all Python tests
	cd backend && python -m pytest -q
	PYTHONPATH=. python -m pytest -q model_service eval

lint:
	ruff check backend model_service eval

model-install: ## Python deps for running SAM 2 on the host (Python 3.10+)
	pip install -r model_service/requirements-base.txt -r model_service/requirements-sam2.txt

model-native: model-install ## SAM 2.1 tiny on the host (MPS on Apple silicon); then run the stack with
	## MODEL_SERVICE_URL=http://host.docker.internal:8001 docker compose up db backend frontend
	cd model_service && PYTHONPATH=.. PYTORCH_ENABLE_MPS_FALLBACK=1 DATA_DIR=../data MODEL_BACKEND=sam2 \
		SAM2_MODEL_ID=$${SAM2_MODEL_ID:-facebook/sam2.1-hiera-tiny} uvicorn app.main:app --port 8001

model-native-accurate: ## accuracy mode: SAM 2.1 large (~0.5 s per new image on an M-series GPU instead of ~0.12 s)
	SAM2_MODEL_ID=facebook/sam2.1-hiera-large $(MAKE) model-native

dev-backend:
	cd backend && DATA_DIR=../data uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm install && npm run dev
