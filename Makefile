.PHONY: up up-light down test lint model-native dev-backend dev-frontend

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

model-native:  ## run SAM 2 on the host (MPS on Apple silicon); then MODEL_SERVICE_URL=http://host.docker.internal:8001 docker compose up
	pip install -r model_service/requirements-base.txt -r model_service/requirements-sam2.txt
	cd model_service && DATA_DIR=../data MODEL_BACKEND=sam2 uvicorn app.main:app --port 8001

dev-backend:
	cd backend && DATA_DIR=../data uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm install && npm run dev
