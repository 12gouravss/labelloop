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
