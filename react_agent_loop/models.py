from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.openai.com/v1"


@dataclass
class OpenAIChatModel:
    base_url: str
    model: str
    api_key: str = ""
    temperature: float = 0.0
    timeout: float = 60.0

    @classmethod
    def from_env(cls) -> OpenAIChatModel:
        base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("REACT_BASE_URL") or DEFAULT_BASE_URL
        model = os.environ.get("OPENAI_MODEL") or os.environ.get("REACT_MODEL") or ""
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("REACT_API_KEY") or ""
        if not model:
            raise RuntimeError("set OPENAI_MODEL (or REACT_MODEL) to run with a live model")
        timeout = float(os.environ.get("OPENAI_TIMEOUT", "60"))
        temperature = float(os.environ.get("OPENAI_TEMPERATURE", "0"))
        return cls(base_url=base_url, model=model, api_key=api_key, temperature=temperature, timeout=timeout)

    def complete(self, messages: list[dict]) -> str:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"chat request failed ({exc.code}): {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"chat request error: {exc.reason}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected chat response shape: {data!r}") from exc
        if content is None:
            raise RuntimeError("model returned empty content")
        return str(content)
