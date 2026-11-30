"""HTTP client for the model service (kept separate so models can be swapped or scaled independently)."""
from typing import Any

import httpx

from ..config import MODEL_SERVICE_TIMEOUT_S, MODEL_SERVICE_URL


class ModelServiceError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=MODEL_SERVICE_TIMEOUT_S) as client:
            resp = client.request(method, f"{MODEL_SERVICE_URL}{path}", **kwargs)
    except httpx.HTTPError as exc:
        raise ModelServiceError(f"Model service unreachable at {MODEL_SERVICE_URL}: {exc}", 503) from exc
    if resp.status_code >= 400:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except ValueError:
            pass
        raise ModelServiceError(f"Model service error: {detail}", 503 if resp.status_code >= 500 else 400)
    return resp.json()


def health() -> dict[str, Any]:
    return _request("GET", "/health")


def segment(
    image_id: int,
    image_path: str,
    points: list[dict[str, float]],
    box: list[float] | None,
) -> dict[str, Any]:
    body = {"image_id": image_id, "image_path": image_path, "points": points, "box": box}
    return _request("POST", "/v1/segment", json=body)


def embed(image_id: int, image_path: str, boxes: list[list[float]]) -> dict[str, Any]:
    return _request("POST", "/v1/embed", json={"image_id": image_id, "image_path": image_path, "boxes": boxes})


def classify(image_id: int, image_path: str, box: list[float], labels: list[str],
             exemplars: list[dict[str, Any]], min_examples: int = 6, target_precision: float = 0.9) -> dict[str, Any]:
    body = {"image_id": image_id, "image_path": image_path, "box": box, "labels": labels, "exemplars": exemplars,
            "min_examples": min_examples, "target_precision": target_precision}
    return _request("POST", "/v1/classify", json=body)


def detect(image_id: int, image_path: str, labels: list[str], threshold: float) -> dict[str, Any]:
    body = {"image_id": image_id, "image_path": image_path, "labels": labels, "threshold": threshold}
    return _request("POST", "/v1/detect", json=body)


def objects(image_id: int, image_path: str, threshold: float, labels: list[str] | None = None) -> dict[str, Any]:
    body = {"image_id": image_id, "image_path": image_path, "threshold": threshold, "labels": labels or []}
    return _request("POST", "/v1/objects", json=body)


_embedder_id: str | None = None


def embedder_id() -> str | None:
    """Which embedding model the model service uses (cached), so stored embeddings of another model are not mixed."""
    global _embedder_id
    if _embedder_id is None:
        try:
            _embedder_id = _request("GET", "/v1/assist/status").get("embedder")
        except ModelServiceError:
            return None
    return _embedder_id
