from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def estimate_tokens(text: str) -> int:
    """Rough char-to-token estimate (~4 chars/token) for local accounting."""
    return max(1, len(text) // 4) if text else 0


def message_tokens(msg: dict[str, Any]) -> int:
    content = msg.get("content", "")
    if isinstance(content, str):
        return estimate_tokens(content) + 4
    if isinstance(content, list):
        total = 4
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    total += estimate_tokens(part.get("text", ""))
                elif part.get("type") in ("image_url", "input_image", "image"):
                    total += 512  # coarse image token estimate
        return total
    return 4


def validate_messages(data: Any) -> tuple[bool, str]:
    """Validate that transcript.json is a non-empty list of valid chat messages."""
    if not isinstance(data, list):
        return False, "transcript.json must be a JSON array of message objects."
    if not data:
        return False, "transcript.json cannot be empty."
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            return False, f"Message at index {idx} is not an object."
        role = item.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return False, f"Message at index {idx} has invalid role: {role!r}."
    return True, ""


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically so concurrent readers never see partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


@dataclass
class TranscriptLoadResult:
    messages: list[dict[str, Any]]
    modified: bool
    reverted: bool
    error: str = ""


class TranscriptStore:
    """Manages editable transcript.json, cache-prefix watermark, and TTL expiry."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.meta_path = path.parent / "cache_state.json"
        self.last_mtime: float = 0.0
        self.cached_prefix_count: int = 0
        self.last_messages: list[dict[str, Any]] = []

    def save(self, messages: list[dict[str, Any]], cached_tokens: int = 0) -> None:
        """Persist transcript.json and update the estimated cached-prefix watermark."""
        self.last_messages = json.loads(json.dumps(messages))
        atomic_write_json(self.path, messages)
        self.last_mtime = self.path.stat().st_mtime

        if cached_tokens > 0:
            running = 0
            count = 0
            for msg in messages:
                running += message_tokens(msg)
                if running <= cached_tokens:
                    count += 1
                else:
                    break
            self.cached_prefix_count = count

        atomic_write_json(
            self.meta_path,
            {
                "cached_prefix_count": self.cached_prefix_count,
                "cached_tokens": cached_tokens,
                "message_count": len(messages),
            },
        )

    def load_if_modified(self) -> TranscriptLoadResult:
        """Adopt model edits to transcript.json; revert cleanly on invalid JSON/schema."""
        if not self.path.exists():
            return TranscriptLoadResult(self.last_messages, modified=False, reverted=False)

        mtime = self.path.stat().st_mtime
        if mtime == self.last_mtime:
            return TranscriptLoadResult(self.last_messages, modified=False, reverted=False)

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.save(self.last_messages)
            return TranscriptLoadResult(
                self.last_messages,
                modified=False,
                reverted=True,
                error=f"Malformed JSON in transcript.json: {exc}. Reverted to previous valid transcript.",
            )

        ok, err = validate_messages(raw)
        if not ok:
            self.save(self.last_messages)
            return TranscriptLoadResult(
                self.last_messages,
                modified=False,
                reverted=True,
                error=f"Invalid transcript.json schema: {err}. Reverted to previous valid transcript.",
            )

        self.last_messages = raw
        self.last_mtime = mtime
        return TranscriptLoadResult(raw, modified=True, reverted=False)

    def expire_ttl_messages(self, messages: list[dict[str, Any]], current_turn: int) -> tuple[list[dict[str, Any]], int]:
        """Auto-expire ephemeral messages/blocks whose _ttl_expire_turn <= current_turn."""
        kept: list[dict[str, Any]] = []
        expired_count = 0
        for msg in messages:
            expire_at = msg.get("_ttl_expire_turn")
            if isinstance(expire_at, int) and expire_at <= current_turn:
                expired_count += 1
                continue
            kept.append(msg)
        return kept, expired_count
