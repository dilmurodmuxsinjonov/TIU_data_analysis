"""Local Ollama HTTP client supporting /api/chat, /api/generate, and health checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

from .config import MacroConfig


class OllamaError(RuntimeError):
    """Base error for local Ollama communication failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server is unreachable."""


class OllamaTimeoutError(OllamaError):
    """Raised when model generation exceeds configured timeout."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the requested model is not installed in Ollama."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an error status or unexpected payload."""


@dataclass(slots=True)
class OllamaClient:
    """Synchronous HTTP client bound to a local Ollama endpoint."""

    endpoint_url: str
    model: str
    system_prompt: str
    timeout_seconds: int = 120
    temperature: float = 0.2
    keep_alive: str = "30m"
    session: requests.Session | None = None

    @classmethod
    def from_config(cls, config: MacroConfig) -> OllamaClient:
        return cls(
            endpoint_url=config.ollama_url,
            model=config.model,
            system_prompt=config.system_prompt,
            timeout_seconds=config.timeout_seconds,
            temperature=config.temperature,
            keep_alive=config.keep_alive,
        )

    @property
    def base_url(self) -> str:
        parts = urlsplit(self.endpoint_url)
        return urlunsplit((parts.scheme, parts.netloc, "", "", ""))

    @property
    def _http(self) -> requests.Session | Any:
        return self.session if self.session is not None else requests

    def is_server_ready(self, timeout: float = 3.0) -> bool:
        """Return True if Ollama responds on /api/tags."""
        try:
            response = self._http.get(f"{self.base_url}/api/tags", timeout=timeout)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self, timeout: float = 5.0) -> list[str]:
        """List locally pulled Ollama model names."""
        try:
            response = self._http.get(f"{self.base_url}/api/tags", timeout=timeout)
            response.raise_for_status()
            data = response.json()
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Ollama serveriga ulanib bo'lmadi ({self.base_url}): {exc}"
            ) from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(f"Ollama /api/tags timeout: {exc}") from exc
        except (requests.RequestException, ValueError) as exc:
            raise OllamaResponseError(f"Ollama /api/tags xatosi: {exc}") from exc

        models = data.get("models", [])
        return [
            str(entry["name"])
            for entry in models
            if isinstance(entry, dict) and entry.get("name")
        ]

    def has_model(self, model_name: str | None = None) -> bool:
        """Check whether target model (or exact :latest alias) exists locally."""
        target = (model_name or self.model).strip()
        installed = self.list_models()
        if target in installed:
            return True
        if ":" not in target and f"{target}:latest" in installed:
            return True
        return False

    def generate(self, question: str) -> str:
        """Send Uzbek question to local Ollama and return raw response text."""
        prompt_text = question.strip()
        if not prompt_text:
            raise ValueError("Savol matni bo'sh bo'lmasligi kerak")

        payload = self._build_payload(prompt_text)
        try:
            response = self._http.post(
                self.endpoint_url,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Ollama ishlamayapti ({self.endpoint_url}). "
                "`ollama serve` ni tekshiring."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(
                f"Ollama javobi {self.timeout_seconds}s ichida kelmadi."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaResponseError(f"HTTP so'rov xatosi: {exc}") from exc

        return self._parse_response(response)

    def _build_payload(self, question: str) -> dict[str, Any]:
        common = {
            "model": self.model,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature},
        }
        if self.endpoint_url.rstrip("/").endswith("/api/generate"):
            return {
                **common,
                "system": self.system_prompt,
                "prompt": question,
            }
        return {
            **common,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
        }

    def _parse_response(self, response: requests.Response) -> str:
        if response.status_code == 404:
            detail = _extract_error_detail(response)
            if "model" in detail.lower() or "not found" in detail.lower():
                raise OllamaModelNotFoundError(
                    f"Model topilmadi: '{self.model}'. "
                    f"`ollama pull {self.model}` ni ishga tushiring."
                )
        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise OllamaResponseError(
                f"Ollama xato qaytardi (HTTP {response.status_code}): {detail}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaResponseError("Ollama yaroqsiz JSON qaytardi") from exc

        if isinstance(data, dict) and data.get("error"):
            err = str(data["error"])
            if "not found" in err.lower():
                raise OllamaModelNotFoundError(err)
            raise OllamaResponseError(err)

        text = _extract_answer_text(data)
        if not text:
            raise OllamaResponseError("Ollama bo'sh javob qaytardi")
        return text


def _extract_error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict) and body.get("error"):
            return str(body["error"])
    except ValueError:
        pass
    return response.text.strip()[:300] or f"HTTP {response.status_code}"


def _extract_answer_text(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    message = data.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"].strip()
    if isinstance(data.get("response"), str):
        return data["response"].strip()
    return ""
