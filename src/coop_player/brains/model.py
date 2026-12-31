"""Talks to a vision model through any server with an OpenAI-style chat endpoint: llama.cpp's
llama-server, LM Studio, Ollama or vLLM.

By default the server must be on this computer. Another address needs allow_remote.
"""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import re
import time
import urllib.request
from urllib.parse import urlparse

import numpy as np

DEFAULT_URL = "http://localhost:8080/v1"
DEFAULT_MODEL = "qwen3.5-4b"
ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError)


def is_local(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def encode_image(rgb: np.ndarray, long_edge: int) -> str:
    from PIL import Image

    img = Image.fromarray(rgb)
    # Small pictures are enlarged too: Qwen points far better at bigger ones.
    scale = long_edge / max(img.size)
    img = img.resize([max(1, round(side * scale)) for side in img.size], Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def parse_json(text: str) -> dict:
    """Read the model's JSON, tolerating thinking text and code fences around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON in the answer; if the model is thinking first, turn that off")
    out = json.loads(text[start : end + 1])
    if not isinstance(out, dict):
        raise ValueError("the model's answer isn't a JSON object")
    return out


class VisionModel:
    def __init__(self, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL, timeout: float = 8.0,
                 long_edge: int = 512, allow_remote: bool = False) -> None:  # fmt: skip
        if not is_local(url) and not allow_remote:
            raise ValueError(f"{url} is not on this computer; pass --allow-remote if you mean it")
        self.url, self.model = url.rstrip("/"), model
        self.timeout, self.long_edge = timeout, long_edge
        self.seconds: list[float] = []  # how long each good answer took
        # Never route a localhost call through a system proxy.
        handler = urllib.request.ProxyHandler({} if is_local(url) else None)
        self._open = urllib.request.build_opener(handler).open

    def ask(self, prompt: str, pictures: list[np.ndarray], schema: dict, max_tokens: int,
            long_edge: int | None = None, while_writing=None,
            temperature: float = 0) -> dict:  # fmt: skip
        """Show the model some pictures, oldest first, and get JSON that fits the schema.

        while_writing is called with the answer so far, each time the model adds to it.
        """
        start, edge = time.monotonic(), long_edge or self.long_edge
        content = [
            {
                "type": "image_url",
                "image_url": {"url": encode_image(p, edge)},
            }
            for p in pictures
        ]
        body = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            # Qwen3.5 thinks at length by default, which is far too slow here.
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
            "messages": [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}],
        }
        req = urllib.request.Request(
            self.url + "/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        text = ""
        with self._open(req, timeout=self.timeout) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                event = json.loads(line[5:])
                if event.get("error"):
                    raise ValueError(str(event["error"])[:200])
                if event.get("choices"):
                    text += event["choices"][0]["delta"].get("content") or ""
                    if while_writing:
                        while_writing(text)
                if time.monotonic() - start > self.timeout:
                    raise TimeoutError(f"no full answer in {self.timeout:.0f} seconds")
        out = parse_json(text)
        self.seconds.append(time.monotonic() - start)
        return out
