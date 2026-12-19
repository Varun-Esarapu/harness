"""Atomic, schema-validated CLI helper for editing transcript.json."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path

from .memory import atomic_write_json, message_tokens, validate_messages


def _default_transcript() -> Path:
    session = os.environ.get("FREEHAND_SESSION", ".freehand")
    return Path(session) / "transcript.json"


def _load_meta(transcript_path: Path) -> dict:
    meta_path = transcript_path.parent / "cache_state.json"
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"cached_prefix_count": 0, "cached_tokens": 0}


def cmd_stats(args: argparse.Namespace) -> int:
    path = Path(args.transcript)
    msgs = json.loads(path.read_text(encoding="utf-8"))
    meta = _load_meta(path)
    prefix_n = meta.get("cached_prefix_count", 0)
    total = sum(message_tokens(m) for m in msgs)
    print(f"transcript: {path} | messages: {len(msgs)} | est_tokens: {total} | cached_prefix_msgs: {prefix_n}")
    for i, m in enumerate(msgs):
        tag = " [CACHED]" if i < prefix_n else ""
        ttl = f" [TTL->{m['_ttl_expire_turn']}]" if "_ttl_expire_turn" in m else ""
        print(f"  {i:3d} | {m.get('role', '?'):9s} | ~{message_tokens(m):5d} tok{tag}{ttl}")
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    path = Path(args.transcript)
    msgs = json.loads(path.read_text(encoding="utf-8"))
    meta = _load_meta(path)
    prefix_n = meta.get("cached_prefix_count", 0)

    try:
        start_s, end_s = args.turns.split(":", 1)
        start, end = int(start_s), int(end_s)
    except ValueError:
        print("Error: --turns must be in START:END format (e.g. 2:6).")
        return 2

    if start < 1 or end <= start or end > len(msgs):
        print(f"Error: invalid range {start}:{end} for {len(msgs)} messages (index 0 system prompt is protected).")
        return 2

    if start < prefix_n and not args.force_prefix:
        print(
            f"Warning: range {start}:{end} overlaps cached prefix (0:{prefix_n}). "
            f"Editing inside the prefix breaks KV/prompt caching. "
            f"Re-run with --force-prefix to override, or prune >= {prefix_n}."
        )
        return 1

    summary_msg = {
        "role": "user",
        "content": f"[memctl summary of messages {start}..{end - 1}]: {args.summary}",
    }
    new_msgs = msgs[:start] + [summary_msg] + msgs[end:]
    ok, err = validate_messages(new_msgs)
    if not ok:
        print(f"Error: validation failed: {err}")
        return 2

    atomic_write_json(path, new_msgs)
    print(f"Pruned messages {start}:{end} -> 1 summary message ({len(msgs)} -> {len(new_msgs)} messages).")
    return 0


def cmd_attach_img(args: argparse.Namespace) -> int:
    path = Path(args.transcript)
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: image not found: {img_path}")
        return 2

    msgs = json.loads(path.read_text(encoding="utf-8"))
    mime, _ = mimetypes.guess_type(str(img_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")

    turn_now = int(os.environ.get("FREEHAND_TURN", "0"))
    msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"[memctl image: {img_path.name}]"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ],
    }
    if args.ttl and args.ttl > 0:
        msg["_ttl_expire_turn"] = turn_now + args.ttl

    msgs.append(msg)
    atomic_write_json(path, msgs)
    print(f"Attached {img_path.name} (ttl={args.ttl} turns).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="memctl", description="Atomic transcript.json manager")
    parser.add_argument("--transcript", default=str(_default_transcript()))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stats = sub.add_parser("stats", help="Show per-message token estimates and cache prefix")
    p_stats.set_defaults(func=cmd_stats)

    p_prune = sub.add_parser("prune", help="Replace a slice of messages with a summary")
    p_prune.add_argument("--turns", required=True, help="Message slice START:END (exclusive END)")
    p_prune.add_argument("--summary", required=True, help="Concise replacement summary")
    p_prune.add_argument("--force-prefix", action="store_true", help="Allow pruning inside cached prefix")
    p_prune.set_defaults(func=cmd_prune)

    p_img = sub.add_parser("attach-img", help="Attach a base64 image with optional TTL auto-expiry")
    p_img.add_argument("image", help="Path to image file")
    p_img.add_argument("--ttl", type=int, default=1, help="Auto-expire after N turns (0 = keep)")
    p_img.set_defaults(func=cmd_attach_img)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
