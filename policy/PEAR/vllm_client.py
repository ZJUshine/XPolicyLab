"""Zero-dependency OpenAI-compatible vLLM streaming client for PEAR.

Mirrors mit-han-lab/pear's `VLLMClient` (`pear/deploy/station/agent_loop/clients/vllm.py`):
- Maintains multi-turn conversation history (`system`, `user`, `assistant` with `reasoning`)
- Sends JPEG camera frames with optional vLLM image UUID caching and automatic cache-miss retry
- Streams SSE chunks so long thinking chains never hit idle socket timeouts
- Detects context-length overflow cleanly
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import http.client
import io
import json
import ssl
import time
from typing import Any
import urllib.parse
from uuid import uuid4

import numpy as np
from PIL import Image

from .protocol import split_reasoning_and_answer


class ContextLimitError(RuntimeError):
    """Raised when the conversation hits the model's context length or image limit."""


class VLLMRequestError(RuntimeError):
    """Raised on HTTP or transport failure from the vLLM endpoint."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _ImageCacheMiss(Exception):
    pass


class _UnsupportedImageUUID(Exception):
    pass


@dataclass
class EncodedImage:
    camera_name: str
    b64_jpeg: str
    uuid: str = field(default_factory=lambda: uuid4().hex)


@dataclass
class TurnInput:
    text: str
    images: list[EncodedImage]


@dataclass
class VLLMResponse:
    answer: str
    reasoning: str
    finish_reason: str | None
    usage: dict[str, Any]
    latency_s: float


def encode_rgb_jpeg_b64(frame: Any, quality: int = 95) -> str:
    """Encode an HxWx3 uint8 RGB numpy array (or PIL Image) as base64 JPEG."""
    if isinstance(frame, Image.Image):
        img = frame.convert("RGB")
    else:
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr[:, :, :3]).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii")


class PearVLLMClient:
    """Multi-turn streaming Chat Completions client tailored for Qwen3.8-27B-PEAR on vLLM."""

    IMAGE_URL_PREFIX = "data:image/jpeg;base64,"
    CACHE_MISS_PHRASES = ("cache miss for image", "data is not provided")
    CONTEXT_OVERFLOW_MARKERS = ("maximum context length", "max_model_len", "context length exceeded")

    def __init__(
        self,
        system_prompt: str,
        *,
        api_base: str,
        model: str,
        api_key: str = "local-eval",
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = -1,
        repetition_penalty: float = 1.0,
        enable_thinking: bool = True,
        preserve_thinking: bool = True,
        reasoning_effort: str = "",
        max_output_tokens: int | None = None,
        context_limit: int = 65536,
        max_images: int = 1016,
        timeout_s: float = 300.0,
        image_uuid_cache: bool = True,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key or "local-eval"
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.enable_thinking = bool(enable_thinking)
        self.preserve_thinking = bool(preserve_thinking)
        self.reasoning_effort = str(reasoning_effort or "").strip()
        self.max_output_tokens = int(max_output_tokens) if max_output_tokens is not None else None
        self.context_limit = int(context_limit)
        self.max_images = int(max_images)
        self.timeout_s = float(timeout_s)
        self.image_uuid_cache = bool(image_uuid_cache)

        self.history: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self._parsed = urllib.parse.urlparse(self._endpoint_url())
        if self._parsed.scheme not in ("http", "https") or not self._parsed.hostname:
            raise ValueError(f"Invalid PEAR api_base URL: {api_base!r}")

    def _endpoint_url(self) -> str:
        if self.api_base.endswith("/chat/completions"):
            return self.api_base
        if self.api_base.endswith("/v1"):
            return f"{self.api_base}/chat/completions"
        return f"{self.api_base}/v1/chat/completions"

    def infer(self, turn_input: TurnInput) -> VLLMResponse:
        """Send conversation + ``turn_input`` and append the exchange to history."""
        try:
            resp = self._call_once(turn_input, resends_images=not self.image_uuid_cache)
        except _ImageCacheMiss:
            resp = self._call_once(turn_input, resends_images=True)
        except _UnsupportedImageUUID:
            self.image_uuid_cache = False
            resp = self._call_once(turn_input, resends_images=True)

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.answer}
        if resp.reasoning and self.preserve_thinking:
            assistant_msg["reasoning"] = resp.reasoning
            assistant_msg["reasoning_content"] = resp.reasoning
        self.history.append({"role": "user", "content": turn_input})
        self.history.append(assistant_msg)
        return resp

    def _build_messages(self, pending: TurnInput, *, resends_images: bool) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        image_count = 0
        for msg in [*self.history, {"role": "user", "content": pending}]:
            content = msg["content"]
            if not isinstance(content, TurnInput):
                messages.append(dict(msg))
                continue
            sends_data = resends_images or (content is pending) or (not self.image_uuid_cache)
            parts: list[dict[str, Any]] = [{"type": "text", "text": content.text}]
            for img in content.images:
                image_count += 1
                parts.append({"type": "text", "text": f"[{img.camera_name}]"})
                if self.image_uuid_cache:
                    part: dict[str, Any] = {
                        "type": "image_url",
                        "image_url": {"url": self.IMAGE_URL_PREFIX + img.b64_jpeg} if sends_data else None,
                        "uuid": img.uuid,
                    }
                else:
                    part = {
                        "type": "image_url",
                        "image_url": {"url": self.IMAGE_URL_PREFIX + img.b64_jpeg},
                    }
                parts.append(part)
            messages.append({"role": "user", "content": parts})

        if image_count > self.max_images:
            raise ContextLimitError(f"Image count {image_count} exceeds max_images={self.max_images}")
        return messages

    def _build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        chat_template_kwargs: dict[str, Any] = {
            "enable_thinking": self.enable_thinking,
            "preserve_thinking": self.preserve_thinking,
        }
        if self.reasoning_effort:
            chat_template_kwargs["reasoning_effort"] = self.reasoning_effort

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "chat_template_kwargs": chat_template_kwargs,
        }
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        return payload

    def _open_connection(self) -> http.client.HTTPConnection:
        host = self._parsed.hostname
        assert host is not None
        if self._parsed.scheme == "https":
            port = self._parsed.port or 443
            return http.client.HTTPSConnection(
                host, port, timeout=self.timeout_s, context=ssl.create_default_context()
            )
        port = self._parsed.port or 80
        return http.client.HTTPConnection(host, port, timeout=self.timeout_s)

    def _call_once(self, pending: TurnInput, *, resends_images: bool) -> VLLMResponse:
        messages = self._build_messages(pending, resends_images=resends_images)
        payload = self._build_payload(messages)
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        path = self._parsed.path or "/v1/chat/completions"
        if self._parsed.query:
            path = f"{path}?{self._parsed.query}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
        }

        t0 = time.monotonic()
        conn = self._open_connection()
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            if resp.status >= 400:
                err_text = resp.read().decode("utf-8", errors="replace")
                self._classify_http_error(resp.status, err_text, resends_images=resends_images)

            answer_parts: list[str] = []
            reasoning_parts: list[str] = []
            finish_reason: str | None = None
            usage: dict[str, Any] = {}

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk, dict) and chunk.get("error"):
                    err_msg = str(chunk["error"])
                    self._classify_stream_error(
                        err_msg,
                        resends_images=resends_images,
                        has_output=bool(answer_parts or reasoning_parts),
                    )
                if isinstance(chunk.get("usage"), dict):
                    u = chunk["usage"]
                    usage = {
                        "prompt_tokens": u.get("prompt_tokens"),
                        "completion_tokens": u.get("completion_tokens"),
                        "total_tokens": u.get("total_tokens"),
                    }
                    details = u.get("prompt_tokens_details")
                    if isinstance(details, dict) and details.get("cached_tokens") is not None:
                        usage["cached_tokens"] = details.get("cached_tokens")
                for choice in chunk.get("choices") or ():
                    delta = choice.get("delta") or {}
                    r_delta = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    c_delta = delta.get("content") or ""
                    if r_delta:
                        reasoning_parts.append(r_delta)
                    if c_delta:
                        answer_parts.append(c_delta)
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])
        finally:
            conn.close()

        latency_s = time.monotonic() - t0
        raw_reasoning = "".join(reasoning_parts)
        raw_answer = "".join(answer_parts)
        reasoning, answer = split_reasoning_and_answer(raw_answer, raw_reasoning)

        if finish_reason == "length" and self.max_output_tokens is None:
            raise ContextLimitError("vLLM stopped with finish_reason=length (context limit reached)")

        total_tokens = usage.get("total_tokens")
        if (
            total_tokens is None
            and usage.get("prompt_tokens") is not None
            and usage.get("completion_tokens") is not None
        ):
            total_tokens = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
            usage["total_tokens"] = total_tokens
        if total_tokens is not None and int(total_tokens) >= self.context_limit:
            # Return this turn's response first; agent checks budget before next turn
            usage["near_context_limit"] = True

        return VLLMResponse(
            answer=answer,
            reasoning=reasoning,
            finish_reason=finish_reason,
            usage=usage,
            latency_s=latency_s,
        )

    def _classify_http_error(self, status: int, err_text: str, *, resends_images: bool) -> None:
        lower = err_text.lower()
        if status == 400 and not resends_images and self.image_uuid_cache:
            if all(p in lower for p in self.CACHE_MISS_PHRASES):
                raise _ImageCacheMiss(err_text)
            if "image_url" in lower and any(
                k in lower for k in ("none", "null", "uuid", "validation")
            ):
                raise _UnsupportedImageUUID(err_text)
        if status == 400 and any(m in lower for m in self.CONTEXT_OVERFLOW_MARKERS):
            raise ContextLimitError(err_text[:600])
        raise VLLMRequestError(f"vLLM HTTP {status}: {err_text[:600]}", status_code=status)

    def _classify_stream_error(self, err_msg: str, *, resends_images: bool, has_output: bool) -> None:
        lower = err_msg.lower()
        if not resends_images and not has_output and self.image_uuid_cache:
            if all(p in lower for p in self.CACHE_MISS_PHRASES):
                raise _ImageCacheMiss(err_msg)
        if any(m in lower for m in self.CONTEXT_OVERFLOW_MARKERS):
            raise ContextLimitError(err_msg[:600])
        raise VLLMRequestError(f"vLLM stream error: {err_msg[:600]}")
