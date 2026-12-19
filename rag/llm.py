"""Ollama 的極簡 HTTP client（不用任何 SDK，看得到每個 request 長什麼樣子）。

用到的三個 API：
- GET  /api/tags   列出本機已下載的模型 → 讓使用者選模型
- POST /api/embed  把文字轉成向量
- POST /api/chat   產生回答
"""

from __future__ import annotations

import requests


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        try:
            resp = requests.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise OllamaError(f"連不到 Ollama（{self.base_url}），請先執行 `ollama serve`") from e
        if resp.status_code != 200:
            raise OllamaError(f"{path} 失敗（{resp.status_code}）：{resp.text[:300]}")
        return resp.json()

    def list_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
        except requests.ConnectionError as e:
            raise OllamaError(f"連不到 Ollama（{self.base_url}），請先執行 `ollama serve`") from e
        resp.raise_for_status()
        return sorted(m["name"] for m in resp.json().get("models", []))

    def embed(self, model: str, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            data = self._post("/api/embed", {"model": model, "input": texts[i : i + batch_size]})
            vectors.extend(data["embeddings"])
        return vectors

    def chat(self, model: str, messages: list[dict], temperature: float = 0.0) -> str:
        data = self._post(
            "/api/chat",
            {"model": model, "messages": messages, "stream": False, "options": {"temperature": temperature}},
        )
        return data["message"]["content"]
