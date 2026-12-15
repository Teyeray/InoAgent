import time
from typing import Any, Self

import httpx


class InoLabClient:
    def __init__(self, base_url: str, *, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            trust_env=False,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def list_kernels(self) -> list[dict[str, Any]]:
        resp = self._client.get("/api/v1/kernels")
        resp.raise_for_status()
        return list(resp.json())

    def list_models(self) -> list[dict[str, Any]]:
        resp = self._client.get("/api/v1/models")
        resp.raise_for_status()
        return list(resp.json())

    def list_example_structures(self) -> list[dict[str, Any]]:
        resp = self._client.get("/api/v1/examples/structures")
        resp.raise_for_status()
        return list(resp.json())

    def submit_batch(
        self,
        *,
        kernel_id: str,
        payloads: list[dict[str, Any]],
        model_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"kernel_id": kernel_id, "payloads": payloads}
        if model_id is not None:
            body["model_id"] = model_id
        resp = self._client.post("/api/v1/batches", json=body)
        resp.raise_for_status()
        return dict(resp.json())

    def get_batch_summary(self, batch_id: str) -> dict[str, Any]:
        resp = self._client.get(f"/api/v1/batches/{batch_id}")
        resp.raise_for_status()
        return dict(resp.json())

    def get_candidate(self, batch_id: str, idx: int) -> dict[str, Any]:
        resp = self._client.get(f"/api/v1/batches/{batch_id}/candidates/{idx}")
        resp.raise_for_status()
        return dict(resp.json())

    def cancel_batch(self, batch_id: str) -> dict[str, Any]:
        resp = self._client.post(f"/api/v1/batches/{batch_id}/cancel")
        resp.raise_for_status()
        return dict(resp.json())

    def await_batch_brief(self, batch_id: str, *, timeout_seconds: float = 25.0) -> dict[str, Any]:
        capped = min(max(timeout_seconds, 0.5), 25.0)
        deadline = time.monotonic() + capped
        while True:
            summary = self.get_batch_summary(batch_id)
            if summary["status"] in ("completed", "failed", "cancelled"):
                return summary
            if time.monotonic() >= deadline:
                return summary
            time.sleep(0.4)
