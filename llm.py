import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import urljoin, urlparse

import aiohttp
from google import genai
from google.genai import types
from PIL import Image

from params import (
    ALLOWED_VIDEO_RATIOS,
    DEFAULT_VIDEO_RATIO,
    VIDEO_MAX_DURATION,
    VIDEO_MIN_DURATION,
    Params,
    coerce_video_duration,
    coerce_video_ratio,
)
from state import StateManager
from webtools import (
    WEB_FETCH_MAX_BYTES,
    WEB_FETCH_MAX_CHARS,
    WEB_MAX_FETCHES_PER_TURN,
    WEB_MAX_SEARCHES_PER_TURN,
    fetch_url,
    web_search,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 200_000


@dataclass
class ScheduledReplyResult:
    """Result of a scheduled reply generation.

    `fetch_failure` is set in watch mode when a requested page fetch failed; callers should
    notify the group with the reason and keep the schedule active.
    """
    text: Optional[str] = None
    fetch_failure: Optional[str] = None

# OpenRouter app attribution (shown in OpenRouter logs/rankings); sent only to openrouter.ai API bases.
OPENROUTER_APP_REFERER = "https://github.com/nonoo/pletykas-telegram-bot/"
OPENROUTER_APP_TITLE = "Pletykas"

_WEB_TOOL_TAG_RE = re.compile(r"<(?:WEB_SEARCH|FETCH_URL):\s*[^>]*>", re.IGNORECASE)
_IMAGE_FETCH_TAG_RE = re.compile(r"<FETCH_IMAGE:\s*[^>]*>", re.IGNORECASE)
IMAGE_FETCH_MAX_PER_TURN = 3

_VIDEO_GENERATE_TAG_RE = re.compile(r"<GENERATE_VIDEO\s*>([\s\S]*?)(?:</GENERATE_VIDEO\s*>|\Z)", re.IGNORECASE)
_VIDEO_ANNOTATION_RE = re.compile(
    r"[\[(]\s*generated video\s*[:：\-–—]?\s*([^\])\n]+?)\s*[\])]",
    re.IGNORECASE,
)
VIDEO_RESOLUTION = "720p"
VIDEO_POLL_INTERVAL_SEC = 10
VIDEO_POLL_TIMEOUT_SEC = 900
VIDEO_MAX_REFERENCE_IMAGES = 20
VIDEO_MAX_REFERENCE_VIDEOS = 5
VIDEO_MAX_REFERENCE_AUDIOS = 5
VIDEO_OUTPUT_SIZES = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "4:3": (960, 720),
    "3:4": (720, 960),
    "1:1": (720, 720),
    "21:9": (1680, 720),
}
FFMPEG_TIMEOUT_SEC = 90

# Decision tokens the model may emit next to other protocol blocks (e.g. <NO_REPLY> + <IMAGE_DESCRIPTION>).
_DECISION_TAG_RE = re.compile(r"<NO_REPLY(?::\s*[^>]*?)?>", re.IGNORECASE)

# Visual description block. Tolerant of tag case/whitespace drift and of a missing closing tag
# (then everything after the opening tag is the description), because models routinely drop it.
_IMAGE_DESCRIPTION_RE = re.compile(
    r"<IMAGE_DESCRIPTION\s*>([\s\S]*?)(?:</IMAGE_DESCRIPTION\s*>|\Z)",
    re.IGNORECASE,
)

# Tag-name drift for the same description block: models sometimes label it "<IMAGE:...>" or
# "<IMAGE>...</IMAGE>" instead of the documented tag. Such a block is model metadata too, so it is
# stripped from every dispatch, and used as the description when no documented block is present.
_IMAGE_INLINE_DRIFT_RE = re.compile(
    r"<IMAGE[\s_]*(?:DESC(?:RIPTION)?)?\s*:\s*([\s\S]*?)\s*>?(?:</IMAGE(?:_DESCRIPTION)?\s*>|\Z)",
    re.IGNORECASE,
)
_IMAGE_BLOCK_DRIFT_RE = re.compile(
    r"<IMAGE\s*>([\s\S]*?)(?:</IMAGE\s*>|\Z)|</IMAGE(?:_DESCRIPTION)?\s*>",
    re.IGNORECASE,
)
# Final net for any other IMAGE-family remnant (unknown suffix, stray closing tag).
_STRAY_IMAGE_TAG_RE = re.compile(r"</?IMAGE[^<>]*>", re.IGNORECASE)

# Transcript annotation dialect: the bot's own history notes its past generations as
# "[Generated Image: <prompt>] <caption>", and models sometimes imitate that note as their reply
# instead of emitting a <GENERATE_IMAGE> block. Such a note is read as "send this image".
_IMAGE_ANNOTATION_RE = re.compile(
    r"[\[(]\s*generated image\s*[:：\-–—]?\s*([^\])\n]+?)\s*[\])]",
    re.IGNORECASE,
)

# Model-native tool-call markup (DeepSeek "DSML" tokens, e.g. "<｜｜DSML｜｜tool_calls> ..."). The bot
# exposes no tools to the model, so such a block is a generation artifact and must never reach the
# group as visible text. Tokens are matched loosely because providers re-encode the special-token
# bars ("tool▁calls", "tool_calls", a separate "DSML" marker); a missing closing tag swallows the
# rest of the reply, mirroring the <GENERATE_IMAGE> rule.
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<(?=[^<>]*[｜|])[^<>]*?\btool[_\s▁]?calls\b[^<>]*>"
    r"[\s\S]*?"
    r"(?:<(?=[^<>]*[｜|])[^<>]*?\btool[_\s▁]?calls\b[^<>]*>|\Z)",
    re.IGNORECASE,
)
# Any stray tool-call token left outside a matched block (<｜｜｜｜parameter ...>, </｜｜｜｜invoke>).
_TOOL_CALL_TOKEN_RE = re.compile(
    r"<(?=[^<>]*[｜|])[^<>]*?\b(?:tool[_\s▁]?calls|function[_\s]?calls|invoke|parameter)\b[^<>]*>",
    re.IGNORECASE,
)

# Multi-line protocol blocks whose extractors run before dispatch: a parse miss must never leak them.
# <POLL> and <FORGET> are excluded on purpose - their blocks are extracted later, in the dispatch pipeline.
_LEFTOVER_BLOCK_RE = re.compile(
    r"<GENERATE_IMAGE\s*>[\s\S]*?(?:</GENERATE_IMAGE\s*>|\Z)"
    r"|<GENERATE_VIDEO\s*>[\s\S]*?(?:</GENERATE_VIDEO\s*>|\Z)"
    r"|</?GENERATE_VIDEO[^>]*>"
    r"|<REACTION:\s*[^:>]+(?::\d+)?\s*>"
    r"|<SCHEDULE:(?:oneshot|periodic|reschedule|update|modify)[^>]*>"
    r"[\s\S]*?(?:</SCHEDULE(?::[^>]*)?>|\Z)"
    r"|<SCHEDULE:cancel[^>]*>(?:[\s\S]*?</SCHEDULE:cancel>)?"
    r"|<SCHEDULE:[^>]*>"
    r"|</SCHEDULE(?::[^>]*)?>",
    re.IGNORECASE,
)


def strip_decision_tags(text: str) -> Tuple[str, bool]:
    """Removes decision tokens (<NO_REPLY>) from text.

    Returns the cleaned text and whether a <NO_REPLY> token was present, so callers can tell
    "the model asked for silence" apart from "the model produced nothing".
    """
    saw_no_reply = bool(re.search(r"<NO_REPLY(?::\s*[^>]*?)?>", text, re.IGNORECASE))
    return _DECISION_TAG_RE.sub("", text).strip(), saw_no_reply


_VIDEO_RATIO_WORDS = (
    (
        "9:16",
        re.compile(
            r"\b(?:vertical\w*|portrait\w*|tall\b|upright\b|"
            r"vertikalis\w*|fuggoleges\w*|portre\w*|"
            r"allo(?:t|nak|ban|ba|bol|val|va|formatum\w*)?\b)"
        ),
    ),
    (
        "16:9",
        re.compile(r"\b(?:horizontal\w*|landscape\w*|widescreen\b|wide\b|vizszintes\w*|fekvo\w*)"),
    ),
    (
        "1:1",
        re.compile(r"\b(?:square\w*|negyzet\w*)"),
    ),
)
_VIDEO_RATIO_TOKEN_RE = re.compile(r"(?<!\d)(21|16|9|4|3|1)\s*[:/x×]\s*(9|16|4|3|1)(?!\d)")
_VIDEO_RATIO_NEGATIONS = {
    "not", "no", "never", "dont", "don't", "without", "avoid",
    "nem", "ne", "nincs", "kiveve",
}


def _normalize_video_ratio_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _video_ratio_match_negated(clause: str, start: int) -> bool:
    prefix = clause[max(0, start - 48):start]
    words = re.findall(r"[a-z']+", prefix)[-4:]
    if any(word in _VIDEO_RATIO_NEGATIONS for word in words):
        return True
    tail = " ".join(words)
    return tail.endswith("instead of") or tail.endswith("rather than")


def infer_video_ratio_from_text(text: str) -> Optional[str]:
    """Infers an explicitly requested video aspect ratio from orientation wording.

    Handles vertical/portrait (9:16), horizontal/landscape (16:9), square (1:1), explicit
    ratios, negations like "vertical, not horizontal" or "ne vízszintes", and Hungarian terms.
    Returns None when no ratio or orientation was requested (or the request is ambiguous).
    """
    normalized = _normalize_video_ratio_text(text)
    if not normalized.strip():
        return None
    scores: Dict[str, int] = {ratio: 0 for ratio in ALLOWED_VIDEO_RATIOS}
    clauses = re.split(r"[,.;!?]|\b(?:but|however|hanem|de)\b", normalized)
    for clause in clauses:
        for match in _VIDEO_RATIO_TOKEN_RE.finditer(clause):
            ratio = f"{match.group(1)}:{match.group(2)}"
            if ratio in scores:
                scores[ratio] += -1 if _video_ratio_match_negated(clause, match.start()) else 1
        for ratio, pattern in _VIDEO_RATIO_WORDS:
            for match in pattern.finditer(clause):
                scores[ratio] += -1 if _video_ratio_match_negated(clause, match.start()) else 1

    positive = {ratio: score for ratio, score in scores.items() if score > 0}
    if positive:
        top = max(positive.values())
        winners = [ratio for ratio, score in positive.items() if score == top]
        return winners[0] if len(winners) == 1 else None
    if scores["16:9"] < 0 and scores["9:16"] == 0:
        return "9:16"
    if scores["9:16"] < 0 and scores["16:9"] == 0:
        return "16:9"
    return None


def sanitize_reply_text(text: str) -> str:
    """Strips leftover protocol tags/blocks from an outgoing reply before it is dispatched.

    Backstop for model formatting drift: a parse failure upstream must never leak raw protocol
    markup (e.g. "<NO_REPLY>" + "<IMAGE_DESCRIPTION>") into the group as visible text. Transcript
    annotations ("[Generated Image: ...]", "[Photo: ...]", "[Poll: ...]") keep their text but lose
    the marker: they are notes about media already sent, not message content.
    """
    if not text:
        return text
    cleaned = _IMAGE_DESCRIPTION_RE.sub("", text)
    cleaned = _IMAGE_INLINE_DRIFT_RE.sub("", cleaned)
    cleaned = _IMAGE_BLOCK_DRIFT_RE.sub("", cleaned)
    cleaned = _STRAY_IMAGE_TAG_RE.sub("", cleaned)
    cleaned = _WEB_TOOL_TAG_RE.sub("", cleaned)
    cleaned = _IMAGE_FETCH_TAG_RE.sub("", cleaned)
    cleaned = _TOOL_CALL_BLOCK_RE.sub("", cleaned)
    cleaned = _TOOL_CALL_TOKEN_RE.sub("", cleaned)
    cleaned = _LEFTOVER_BLOCK_RE.sub("", cleaned)
    cleaned = _VIDEO_ANNOTATION_RE.sub("", cleaned)
    cleaned = _IMAGE_ANNOTATION_RE.sub("", cleaned)
    cleaned = re.sub(r"\[(?:Photo|Poll|Voice message|Video)[^\]]*\]", "", cleaned)
    cleaned, _ = strip_decision_tags(cleaned)
    return cleaned.strip()

# Provider-side content-policy blocks: Google phrases them as "safety violations" / "Prohibited Use policy",
# OpenAI-style providers as "safety system" / "content policy".
_IMAGE_SAFETY_BLOCK_RE = re.compile(
    r"safety violations|prohibited use policy|safety system|content policy",
    re.IGNORECASE,
)


class ImageSafetyBlockedError(RuntimeError):
    """Raised when the image provider refuses a generation/edition for content-policy reasons."""


class VideoGenerationError(RuntimeError):
    """Raised when video submission, polling, or download fails."""


class VideoSafetyBlockedError(VideoGenerationError):
    """Raised when the video provider refuses a generation/edition for content-policy reasons."""


_VIDEO_SAFETY_BLOCK_RE = re.compile(
    r"content_policy_violation|content policy|content moderation|safety violations|"
    r"prohibited use policy|blocked by content",
    re.IGNORECASE,
)


async def _run_ffmpeg_command(cmd: List[str], timeout: int = FFMPEG_TIMEOUT_SEC) -> Tuple[int, bytes, bytes]:
    """Runs an ffmpeg/ffprobe command without blocking the event loop."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as e:
        raise VideoGenerationError(f"{cmd[0]} is not installed") from e
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise VideoGenerationError(f"{cmd[0]} timed out after {timeout}s")
    return proc.returncode if proc.returncode is not None else 1, out, err


async def _probe_media_duration(path: str) -> Optional[float]:
    if not shutil.which("ffprobe"):
        return None
    try:
        rc, out, _ = await _run_ffmpeg_command(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", path,
            ],
            timeout=30,
        )
    except VideoGenerationError:
        return None
    if rc != 0:
        return None
    try:
        duration = float(out.decode("utf-8", errors="replace").strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


def select_video_aspect_ratio(
    width: Any, height: Any, rotation: Any = 0
) -> Optional[str]:
    """Maps display dimensions to the nearest supported Muse Video ratio."""
    try:
        w = int(width)
        h = int(height)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    try:
        degrees = int(round(float(rotation or 0)))
    except (TypeError, ValueError):
        degrees = 0
    if abs(degrees) % 180 == 90:
        w, h = h, w
    source_aspect = w / float(h)
    best_ratio = None
    best_distance = None
    for ratio, (target_w, target_h) in VIDEO_OUTPUT_SIZES.items():
        target_aspect = target_w / float(target_h)
        distance = abs(math.log(source_aspect / target_aspect))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_ratio = ratio
    return best_ratio


async def probe_video_aspect_ratio(video_bytes: bytes) -> Optional[str]:
    """Probes a local reference video's display aspect ratio (rotation-aware)."""
    if not shutil.which("ffprobe"):
        return None
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "input.bin")
        with open(in_path, "wb") as f:
            f.write(video_bytes)
        try:
            rc, out, _ = await _run_ffmpeg_command(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries",
                    "stream=width,height:stream_side_data=rotation:stream_tags=rotate",
                    "-of", "json", in_path,
                ],
                timeout=30,
            )
        except VideoGenerationError:
            return None
        if rc != 0:
            return None
        try:
            payload = json.loads(out.decode("utf-8", errors="replace"))
        except ValueError:
            return None
        streams = payload.get("streams") if isinstance(payload, dict) else None
        if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
            return None
        stream = streams[0]
        rotation = None
        side_data = stream.get("side_data_list")
        if isinstance(side_data, list):
            for entry in side_data:
                if isinstance(entry, dict) and entry.get("rotation") is not None:
                    rotation = entry.get("rotation")
                    break
        if rotation is None:
            tags = stream.get("tags")
            if isinstance(tags, dict):
                rotation = tags.get("rotate")
        return select_video_aspect_ratio(stream.get("width"), stream.get("height"), rotation)


async def _probe_media_has_audio(path: str) -> bool:
    if not shutil.which("ffprobe"):
        return False
    try:
        rc, out, _ = await _run_ffmpeg_command(
            [
                "ffprobe", "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=index", "-of", "csv=p=0", path,
            ],
            timeout=30,
        )
    except VideoGenerationError:
        return False
    return rc == 0 and bool(out.decode("utf-8", errors="replace").strip())


async def normalize_video_for_meta(video_bytes: bytes, ratio: str) -> bytes:
    """Converts a local video reference to Muse Video 2 input constraints.

    Output is MP4 (H.264 video, AAC audio when present in the source) at 24 fps,
    sized for the requested aspect ratio, with rotation applied to pixels and
    duration clamped to 4..30 seconds. The source audio track is preserved.
    """
    data, _ = await normalize_video_for_meta_with_audio_info(video_bytes, ratio)
    return data


async def normalize_video_for_meta_with_audio_info(
    video_bytes: bytes, ratio: str
) -> Tuple[bytes, bool]:
    """Normalizes a video reference and reports whether the output has audio."""
    if not shutil.which("ffmpeg"):
        raise VideoGenerationError("ffmpeg is required to prepare reference videos")
    width, height = VIDEO_OUTPUT_SIZES.get(ratio, VIDEO_OUTPUT_SIZES[DEFAULT_VIDEO_RATIO])
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "input.bin")
        out_path = os.path.join(td, "output.mp4")
        with open(in_path, "wb") as f:
            f.write(video_bytes)
        duration = await _probe_media_duration(in_path)
        loop_args: List[str] = []
        if duration is not None and duration < VIDEO_MIN_DURATION:
            loop_args = ["-stream_loop", "-1"]
            target_duration = VIDEO_MIN_DURATION
        elif duration is not None:
            target_duration = min(duration, VIDEO_MAX_DURATION)
        else:
            target_duration = VIDEO_MAX_DURATION
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,"
            f"setpts=PTS-STARTPTS"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            *loop_args, "-i", in_path, "-t", f"{target_duration:.3f}",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
            "-pix_fmt", "yuv420p",
            "-af", "asetpts=PTS-STARTPTS",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", out_path,
        ]
        rc, _, err = await _run_ffmpeg_command(cmd)
        if rc != 0 or not os.path.exists(out_path):
            preview = err.decode("utf-8", errors="replace")[-300:]
            raise VideoGenerationError(f"failed to prepare reference video: {preview}")
        has_audio = await _probe_media_has_audio(out_path)
        with open(out_path, "rb") as f:
            return f.read(), has_audio


async def normalize_audio_for_meta(audio_bytes: bytes) -> bytes:
    """Converts a local audio reference (e.g. Telegram voice) to an MP3 data payload."""
    if not shutil.which("ffmpeg"):
        raise VideoGenerationError("ffmpeg is required to prepare reference audio")
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "input.bin")
        out_path = os.path.join(td, "output.mp3")
        with open(in_path, "wb") as f:
            f.write(audio_bytes)
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", in_path, "-vn", "-c:a", "libmp3lame", "-b:a", "128k", out_path,
        ]
        rc, _, err = await _run_ffmpeg_command(cmd)
        if rc != 0 or not os.path.exists(out_path):
            preview = err.decode("utf-8", errors="replace")[-300:]
            raise VideoGenerationError(f"failed to prepare reference audio: {preview}")
        with open(out_path, "rb") as f:
            return f.read()


# Per-request timeouts that override the shared 120s session default.
CHAT_TIMEOUT_SEC = 10          # conversational chat/vision: fail fast on the interactive path
DEEPMEM_EMBED_TIMEOUT_SEC = 5  # deep-memory embeddings: tiny payloads, no retry
EMBED_BATCH_SIZE = 64          # provider-safe /embeddings batch chunk (Google compat layer caps at 100)

def compress_image(image_bytes: bytes, max_dim: int = 1280, quality: int = 85) -> bytes:
    """Downscales and compresses images to max_dim and JPEG format to prevent bloat."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            w, h = img.size
            if max(w, h) > max_dim:
                ratio = max_dim / float(max(w, h))
                new_size = (int(w * ratio), int(h * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=quality, optimize=True)
            return out.getvalue()
    except Exception as e:
        logger.warning("Image compression failed, using original bytes: %s", e)
        return image_bytes

_QUESTION_PREFIX_RE = re.compile(
    r"^question\s*[:：\-]\s*(.*)$",
    re.IGNORECASE,
)
_OPTIONS_HEADER_RE = re.compile(
    r"^options?\s*[:：\-]?\s*$",
    re.IGNORECASE,
)
_OPTION_BULLET_RE = re.compile(
    r"^(?:[-*•–—+>]|(?:\d+|[a-zA-Z])[\.\)]|\[\d+\]|\(\d+\))\s*(.*)$"
)
_OPTION_PREFIX_RE = re.compile(
    r"^option\s*\d*\s*[:：\-]\s*(.*)$",
    re.IGNORECASE,
)


def extract_poll(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Extracts <POLL>...</POLL> block, stripping it from text and returning (cleaned_text, poll_spec)."""
    if not text:
        return text, None

    pattern = r"<POLL\b[^>]*>([\s\S]*?)(?:</POLL>|$)"
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return text.strip(), None

    block = match.group(1).strip()
    cleaned_text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

    question = ""
    opts: List[str] = []
    in_options = False

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if _OPTIONS_HEADER_RE.match(line):
            in_options = True
            continue

        opt_match = _OPTION_BULLET_RE.match(line)
        opt_pref_match = _OPTION_PREFIX_RE.match(line)

        if opt_match:
            opt_val = opt_match.group(1).strip()
            if opt_val:
                opts.append(opt_val)
            in_options = True
            continue
        elif opt_pref_match:
            opt_val = opt_pref_match.group(1).strip()
            if opt_val:
                opts.append(opt_val)
            in_options = True
            continue

        q_match = _QUESTION_PREFIX_RE.match(line)
        if q_match:
            q_val = q_match.group(1).strip()
            if q_val:
                question = f"{question} {q_val}".strip() if question else q_val
            continue

        if in_options or len(opts) > 0:
            opts.append(line)
        else:
            question = f"{question} {line}".strip() if question else line

    question = question.strip()
    cleaned_opts: List[str] = []
    for opt in opts:
        opt_s = opt.strip().strip("\"'").strip()
        if opt_s and opt_s not in cleaned_opts:
            cleaned_opts.append(opt_s)

    # Telegram constraints: question 1-300 chars, 2-10 options, each <= 100 chars
    if not question or len(cleaned_opts) < 2:
        return cleaned_text, None

    question = question[:300]
    cleaned_opts = [o[:100] for o in cleaned_opts[:10]]

    return cleaned_text, {
        "question": question,
        "options": cleaned_opts,
    }

def extract_forget(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Extracts <FORGET>...</FORGET> or <FORGET:target> block and strips it from text."""
    if not text:
        return text, None

    inline_target = ""
    body = ""
    cleaned_text = text

    closed_pat = r"<FORGET(?::\s*([^>]+))?>([\s\S]*?)</FORGET>"
    closed_match = re.search(closed_pat, text, re.IGNORECASE)
    if closed_match:
        inline_target = (closed_match.group(1) or "").strip()
        body = (closed_match.group(2) or "").strip()
        cleaned_text = (text[:closed_match.start()] + " " + text[closed_match.end():]).strip()
    else:
        inline_pat = r"<FORGET:\s*([^>]+)>"
        inline_match = re.search(inline_pat, text, re.IGNORECASE)
        if inline_match:
            inline_target = inline_match.group(1).strip()
            cleaned_text = (text[:inline_match.start()] + " " + text[inline_match.end():]).strip()
        else:
            unclosed_pat = r"<FORGET>([\s\S]*)$"
            unclosed_match = re.search(unclosed_pat, text, re.IGNORECASE)
            if unclosed_match:
                body = (unclosed_match.group(1) or "").strip()
                cleaned_text = text[:unclosed_match.start()].strip()
            else:
                return text.strip(), None

    forget_spec: Dict[str, Any] = {
        "clear_all": False,
        "facts_to_discard": [],
        "facts_to_update": [],
        "dynamics_to_discard": [],
        "jokes_to_discard": [],
        "raw_targets": [],
    }

    if inline_target.upper() == "ALL" or body.upper() == "ALL":
        forget_spec["clear_all"] = True
        return cleaned_text, forget_spec

    if inline_target and not body:
        forget_spec["raw_targets"].append(inline_target)
        return cleaned_text, forget_spec

    current_section: Optional[str] = None
    pending_update_topic: Optional[str] = None

    for line in body.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue

        lower_line = line_clean.lower()
        if "facts to discard" in lower_line:
            current_section = "facts_to_discard"
            continue
        elif "facts to update" in lower_line:
            current_section = "facts_to_update"
            continue
        elif "dynamics to discard" in lower_line:
            current_section = "dynamics_to_discard"
            continue
        elif "jokes to discard" in lower_line:
            current_section = "jokes_to_discard"
            continue
        elif lower_line == "all":
            forget_spec["clear_all"] = True
            continue

        # In facts_to_update: handle Topic: ... and Content: ...
        if current_section == "facts_to_update":
            topic_match = re.match(r"^(?:-\s*)?Topic:\s*(.*)$", line_clean, re.IGNORECASE)
            content_match = re.match(r"^(?:-\s*)?Content:\s*(.*)$", line_clean, re.IGNORECASE)
            if topic_match:
                pending_update_topic = topic_match.group(1).strip()
            elif content_match and pending_update_topic:
                content_val = content_match.group(1).strip()
                forget_spec["facts_to_update"].append({
                    "topic": pending_update_topic,
                    "content": content_val,
                })
                pending_update_topic = None
            else:
                single_match = re.match(r"^(?:-\s*)?(?:Topic:\s*)?([^:]+):\s*(.*)$", line_clean, re.IGNORECASE)
                if single_match:
                    top = single_match.group(1).strip()
                    con = single_match.group(2).strip()
                    if top and con:
                        forget_spec["facts_to_update"].append({"topic": top, "content": con})
            continue

        val = re.sub(r"^[-*•]\s*", "", line_clean).strip()
        if not val:
            continue

        if current_section == "facts_to_discard":
            forget_spec["facts_to_discard"].append(val)
        elif current_section == "dynamics_to_discard":
            forget_spec["dynamics_to_discard"].append(val)
        elif current_section == "jokes_to_discard":
            forget_spec["jokes_to_discard"].append(val)
        else:
            forget_spec["raw_targets"].append(val)

    if inline_target and inline_target not in forget_spec["raw_targets"]:
        forget_spec["raw_targets"].append(inline_target)

    return cleaned_text, forget_spec


class LLMClient:
    def __init__(self, params: Params, state: StateManager):
        self.params = params
        self.state = state
        self._local = threading.local()
        self._sessions: List[aiohttp.ClientSession] = []
        self._sessions_lock = threading.Lock()

    @property
    def _genai_clients(self) -> Dict[str, genai.Client]:
        clients = getattr(self._local, "genai_clients", None)
        if clients is None:
            clients = {}
            self._local.genai_clients = clients
        return clients

    @_genai_clients.setter
    def _genai_clients(self, val: Dict[str, genai.Client]) -> None:
        self._local.genai_clients = val

    @property
    def _session(self) -> Optional[aiohttp.ClientSession]:
        return getattr(self._local, "session", None)

    @_session.setter
    def _session(self, val: Optional[aiohttp.ClientSession]) -> None:
        self._local.session = val

    def _log_debug_payload(self, title: str, text: str) -> None:
        block = f"--- [DEBUG {title}] ---\n{text}\n--- [END DEBUG {title}] ---"
        self.state.debug_log.append(f"[{self.state.get_current_time_str()}] {block}")
        if self.state.is_debug_mode():
            sys.stdout.write(f"\n{block}\n")
            sys.stdout.flush()

    async def _get_session(self) -> aiohttp.ClientSession:
        current_loop = asyncio.get_running_loop()
        local_session = getattr(self._local, "session", None)
        local_loop = getattr(self._local, "loop", None)
        if local_session is None or local_session.closed or local_loop is not current_loop:
            local_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
            self._local.session = local_session
            self._local.loop = current_loop
            with self._sessions_lock:
                self._sessions.append(local_session)
        return local_session

    async def close_thread_session(self) -> None:
        """Closes the HTTP session associated with the current worker thread."""
        local_session = getattr(self._local, "session", None)
        if local_session and not local_session.closed:
            try:
                await local_session.close()
            except Exception:
                pass
        self._local.session = None
        self._local.loop = None

    async def close(self) -> None:
        with self._sessions_lock:
            for s in self._sessions:
                if not s.closed:
                    try:
                        await s.close()
                    except Exception:
                        pass
            self._sessions.clear()

    def _get_genai_client(self, api_key: str) -> genai.Client:
        key = api_key.strip()
        clients = self._genai_clients
        if key not in clients:
            # Pin v1beta: google-genai >= 3.0 defaults to v1, which rejects beta-only fields
            # (interactions `response_modalities`, `thinking_level`).
            clients[key] = genai.Client(
                api_key=key, http_options=types.HttpOptions(api_version="v1beta")
            )
        return clients[key]
    def _is_genai_model(self, model_name: str, api_base: str) -> bool:
        """Determines whether a model should be called via Google GenAI SDK."""
        if api_base and "googleapis.com" not in api_base.lower() and "generativelanguage" not in api_base.lower():
            return False
        name = model_name.lower()
        return name.startswith("gemini") or name.startswith("gemma") or name.startswith("imagen")

    def _openrouter_app_headers(self, api_base: str) -> Dict[str, str]:
        """Returns OpenRouter app-attribution headers for openrouter.ai API bases (empty elsewhere)."""
        if "openrouter.ai" not in api_base.lower():
            return {}
        return {
            "HTTP-Referer": OPENROUTER_APP_REFERER,
            "X-OpenRouter-Title": OPENROUTER_APP_TITLE,
        }

    def _cache_session_key(self) -> str:
        """Returns a stable per-conversation key for provider prompt-cache routing."""
        group_id = str(getattr(self.params, "group_chat_id", "") or "").strip()
        key = re.sub(r"[^A-Za-z0-9_-]+", "-", f"pletykas-{group_id}")
        key = re.sub(r"-{2,}", "-", key).strip("-_")
        return (key or "pletykas")[:64]

    def _get_thinking_instruction(self, thinking_level: str) -> str:
        """Returns prompt instruction according to configured thinking level."""
        tl = thinking_level.strip().lower()
        if not tl or tl in ("off", "none", "0", "disabled", "false"):
            return "Do not think or use internal reasoning. Answer directly without preamble or chain-of-thought."
        return f"Use a {thinking_level.strip()} level of internal thinking/reasoning before answering."

    def _build_thinking_config(self, thinking_level: str) -> Optional[types.ThinkingConfig]:
        """Constructs Google GenAI ThinkingConfig based on thinking level."""
        tl = thinking_level.strip().lower()
        if not tl or tl in ("off", "none", "0", "disabled", "false"):
            return types.ThinkingConfig(thinking_budget=0)
        if tl.isdigit():
            return types.ThinkingConfig(thinking_budget=int(tl))
        tl_upper = tl.upper()
        if tl_upper in ("MINIMAL", "LOW", "MEDIUM", "HIGH"):
            return types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, tl_upper))
        return None

    async def _call_openai_compatible(
        self,
        api_base: str,
        api_key: str,
        model_name: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        thinking_level: str = "",
        timeout_sec: Optional[float] = None,
    ) -> Tuple[str, int, int]:
        """Calls an OpenAI/DeepSeek compatible /chat/completions endpoint."""
        session = await self._get_session()
        url = api_base.rstrip("/") + "/chat/completions"
        cache_key = self._cache_session_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "x-session-id": cache_key,
        }
        headers.update(self._openrouter_app_headers(api_base))
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "prompt_cache_key": cache_key,
        }
        tl = thinking_level.strip().lower()
        if tl in ("low", "medium", "high"):
            payload["reasoning_effort"] = tl
        elif not tl or tl in ("off", "none", "0", "disabled", "false"):
            payload["reasoning_effort"] = "none"
        elif tl.isdigit():
            payload["thinking"] = {"type": "enabled", "budget_tokens": int(tl)}

        self._log_debug_payload(f"LLM REQUEST: {url}", json.dumps(payload, indent=2, ensure_ascii=False))

        is_retry = False
        final_resp_text = ""
        final_status = 200

        post_kwargs: Dict[str, Any] = {"headers": headers, "json": payload}
        if timeout_sec is not None:
            # Per-request override; when unset the session's 120s default applies.
            post_kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout_sec)

        async with session.post(url, **post_kwargs) as resp:
            resp_text = await resp.text()
            if resp.status == 400:
                self._log_debug_payload(f"LLM RESPONSE ({resp.status}): {url}", resp_text)
                text_err = resp_text
                retry_needed = False

                # 1. If provider rejects max_tokens as out-of-bounds, cap to model maximum
                match = re.search(r"valid range of max_tokens is \[\s*\d+\s*,\s*(\d+)\s*\]", text_err)
                if not match:
                    match = re.search(r"(?:at most|less than or equal to|max(?:imum)? of)\s*(\d+)", text_err)
                if match:
                    capped = int(match.group(1))
                    logger.info("Capping max_tokens from %d to %d based on provider error", payload.get("max_tokens", 0), capped)
                    payload["max_tokens"] = capped
                    retry_needed = True

                # 2. If provider rejects thinking config parameters
                if "reasoning_effort" in payload or "extra_body" in payload or "thinking" in payload:
                    payload.pop("reasoning_effort", None)
                    payload.pop("extra_body", None)
                    payload.pop("thinking", None)
                    retry_needed = True

                # 3. If provider rejects the OpenAI prompt cache routing field
                if "prompt_cache_key" in payload:
                    logger.info("Retrying without prompt_cache_key after provider 400 response")
                    payload.pop("prompt_cache_key", None)
                    retry_needed = True

                if retry_needed:
                    self._log_debug_payload(f"LLM RETRY REQUEST: {url}", json.dumps(payload, indent=2, ensure_ascii=False))
                    async with session.post(url, **post_kwargs) as retry_resp:
                        retry_text = await retry_resp.text()
                        if retry_resp.status != 200:
                            self._log_debug_payload(f"LLM RETRY RESPONSE ({retry_resp.status}): {url}", retry_text)
                            raise RuntimeError(f"OpenAI compatible API error {retry_resp.status}: {retry_text}")
                        data = json.loads(retry_text)
                        final_status = retry_resp.status
                        final_resp_text = retry_text
                        is_retry = True
                else:
                    raise RuntimeError(f"OpenAI compatible API error {resp.status}: {text_err}")
            elif resp.status != 200:
                self._log_debug_payload(f"LLM RESPONSE ({resp.status}): {url}", resp_text)
                raise RuntimeError(f"OpenAI compatible API error {resp.status}: {resp_text}")
            else:
                data = json.loads(resp_text)
                final_status = resp.status
                final_resp_text = resp_text

        content = ""
        choices = data.get("choices", [])
        if choices:
            content = choices[0].get("message", {}).get("content", "") or ""

        raw_clean = final_resp_text.rstrip("\r\n")
        dbg_text = f"{raw_clean}\n{content}" if content else raw_clean
        title = f"LLM RETRY RESPONSE ({final_status}): {url}" if is_retry else f"LLM RESPONSE ({final_status}): {url}"
        self._log_debug_payload(title, dbg_text)
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0

        return content, prompt_tokens, completion_tokens

    async def _call_openai_embeddings(
        self,
        api_base: str,
        api_key: str,
        model_name: str,
        texts: List[str],
        dim: int = 0,
    ) -> List[List[float]]:
        """Embeds texts via an OpenAI-compatible /embeddings endpoint. Raises RuntimeError on any failure.

        Texts are chunked (EMBED_BATCH_SIZE) because providers cap batch size, e.g. Google's
        OpenAI-compat layer rejects batches over 100. Chunk results are concatenated in input order.
        """
        if not api_base or not api_base.strip():
            raise RuntimeError("no embed api_base configured")
        vectors: List[List[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(
                await self._post_embeddings_chunk(
                    api_base, api_key, model_name, texts[start:start + EMBED_BATCH_SIZE], dim
                )
            )
        return vectors

    async def _post_embeddings_chunk(
        self,
        api_base: str,
        api_key: str,
        model_name: str,
        texts: List[str],
        dim: int = 0,
    ) -> List[List[float]]:
        """Single /embeddings request; returns vectors in input order. Raises RuntimeError on failure."""
        session = await self._get_session()
        url = api_base.rstrip("/") + "/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "x-session-id": self._cache_session_key(),
        }
        headers.update(self._openrouter_app_headers(api_base))
        payload: Dict[str, Any] = {"model": model_name, "input": texts}
        if dim > 0:
            payload["dimensions"] = dim
        previews = ", ".join(f"[{len(t)}ch] {t[:80]}" for t in texts)
        self._log_debug_payload(f"EMBED REQUEST: {url}", f"model={model_name} texts={len(texts)}\n{previews}")

        req_timeout = aiohttp.ClientTimeout(total=DEEPMEM_EMBED_TIMEOUT_SEC)
        async with session.post(url, headers=headers, json=payload, timeout=req_timeout) as resp:
            resp_text = await resp.text()
            if resp.status != 200:
                self._log_debug_payload(f"EMBED RESPONSE ({resp.status}): {url}", resp_text)
                raise RuntimeError(f"Embeddings API error {resp.status}: {resp_text}")
        data = json.loads(resp_text)
        rows = sorted(data.get("data", []), key=lambda row: row.get("index", 0))
        vectors = [[float(v) for v in row.get("embedding", [])] for row in rows]
        if len(vectors) != len(texts) or any(not vec for vec in vectors):
            raise RuntimeError(
                f"embedding count/dimension mismatch: got {len(vectors)} vectors for {len(texts)} texts"
            )
        self._log_debug_payload(f"EMBED RESPONSE (200): {url}", f"{len(vectors)} vectors x {len(vectors[0])} dims")
        return vectors

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embeds texts for deep-memory retrieval. Returns [] on ANY failure (never raises)."""
        if not texts:
            return []
        # Safety default literal must match the params.py default (model_embed_name).
        model = self.params.model_embed_name or "google/gemini-embedding-2"
        key = self.params.effective_embed_api_key
        base = self.params.effective_embed_api_base
        dim = self.params.model_embed_dim
        try:
            return await self._call_openai_embeddings(base, key, model, texts, dim)
        except Exception as e:
            logger.warning("Deep-memory embedding failed (model=%s): %s", model, e)
            return []

    async def _call_genai(
        self,
        api_key: str,
        model_name: str,
        contents: Any,
        system_instruction: Optional[str] = None,
        thinking_level: str = "",
        max_output_tokens: Optional[int] = None,
    ) -> Tuple[str, int, int]:
        """Calls Google GenAI SDK asynchronously."""
        client = self._get_genai_client(api_key)

        thinking_config = self._build_thinking_config(thinking_level)
        config_kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
            "thinking_config": thinking_config,
        }
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens
        config = types.GenerateContentConfig(**config_kwargs)
        sdk_dbg = {
            "model": model_name,
            "contents": str(contents),
            "system_instruction": system_instruction,
            "thinking_level": thinking_level,
            "max_output_tokens": max_output_tokens,
        }
        self._log_debug_payload(f"GENAI SDK REQUEST ({model_name})", json.dumps(sdk_dbg, indent=2, default=str))

        try:
            response = await client.aio.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as e:
            if config.thinking_config is not None and ("thinking" in str(e).lower() or "budget" in str(e).lower()):
                logger.warning("Thinking config not supported for model %s: %s. Retrying without thinking_config...", model_name, e)
                config.thinking_config = None
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            else:
                raise

        content = response.text or ""
        raw_resp = ""
        try:
            raw_resp = response.model_dump_json(exclude_none=True)
        except Exception:
            raw_resp = str(response)
        raw_clean = raw_resp.rstrip("\r\n")
        dbg_text = f"{raw_clean}\n{content}" if content else raw_clean
        self._log_debug_payload(f"GENAI SDK RESPONSE ({model_name})", dbg_text)

        p_tokens = 0
        c_tokens = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage = response.usage_metadata
            p_tokens = usage.prompt_token_count or 0
            c_tokens = usage.candidates_token_count or 0
            cached_raw = getattr(usage, "cached_content_token_count", 0)
            cached_tokens = cached_raw if isinstance(cached_raw, int) else 0
            cache_pct = (100.0 * cached_tokens / p_tokens) if p_tokens else 0.0
            self._log_debug_payload(
                f"GENAI CACHE USAGE ({model_name})",
                f"cached_content_token_count={cached_tokens} prompt_token_count={p_tokens} ({cache_pct:.1f}% cached)",
            )

        return content, p_tokens, c_tokens

    def _extract_reaction(self, text: str) -> Tuple[str, Optional[Tuple[str, Optional[int]]]]:
        """Extracts <REACTION:emoji> or <REACTION:emoji:msg_id> and strips it from text."""
        reaction_match = re.search(r"<REACTION:\s*([^:>]+)(?::(\d+))?\s*>", text)
        reaction = None
        if reaction_match:
            emoji = reaction_match.group(1).strip()
            target_id = int(reaction_match.group(2)) if reaction_match.group(2) else None
            reaction = (emoji, target_id)
            text = re.sub(r"<REACTION:\s*[^:>]+(?::\d+)?\s*>", "", text)
        return text.strip(), reaction

    def _extract_generate_image(self, text: str) -> Tuple[str, Optional[Dict[str, str]]]:
        """Extracts <GENERATE_IMAGE>...</GENERATE_IMAGE> block and strips it from text.

        Falls back to the transcript annotation dialect ("[Generated Image: <prompt>] <caption>")
        when no block is present, so a model imitating its own history note still gets an image sent.
        """
        pattern = r"<GENERATE_IMAGE>([\s\S]*?)</GENERATE_IMAGE>"
        match = re.search(pattern, text)
        spec = None
        if match:
            block = match.group(1)
            prompt = ""
            caption = ""
            status = ""
            source = "new"
            mode = "generate"

            for line in block.splitlines():
                line = line.strip()
                lower = line.lower()
                if lower.startswith("prompt:"):
                    prompt = line.split(":", 1)[1].strip()
                elif lower.startswith("caption:"):
                    caption = line.split(":", 1)[1].strip()
                elif lower.startswith("status:"):
                    status = line.split(":", 1)[1].strip()
                elif lower.startswith("source:"):
                    source = line.split(":", 1)[1].strip()
                elif lower.startswith("mode:"):
                    mode = line.split(":", 1)[1].strip().lower()

            if prompt:
                spec = {
                    "prompt": prompt,
                    "caption": caption,
                    "status": status,
                    "source": source,
                    "mode": mode,
                }
            text = re.sub(pattern, "", text)

        text, annotation_spec = self._extract_image_annotation(text)
        if spec is None:
            spec = annotation_spec
        return text.strip(), spec

    @staticmethod
    def _split_reference_tokens(value: str) -> List[str]:
        tokens: List[str] = []
        for raw in re.split(r"[\s,;]+", value or ""):
            token = raw.strip()
            if token and token.lower() not in ("none", "null", "n/a", "-"):
                if token not in tokens:
                    tokens.append(token)
        return tokens

    def _video_defaults(self) -> Tuple[int, str]:
        return self.state.get_video_duration(), self.state.get_video_ratio()

    def _extract_generate_video(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Extracts <GENERATE_VIDEO>...</GENERATE_VIDEO> and strips it from text.

        Falls back to the "[Generated Video: <prompt>] <caption>" transcript annotation dialect,
        mirroring image generation handling.
        """
        match = _VIDEO_GENERATE_TAG_RE.search(text)
        spec: Optional[Dict[str, Any]] = None
        if match:
            block = match.group(1)
            prompt = ""
            caption = ""
            status = ""
            source = "new"
            mode = "generate"
            duration_raw = ""
            ratio_raw = ""
            reference_images: List[str] = []
            reference_videos: List[str] = []
            reference_audios: List[str] = []

            for line in block.splitlines():
                line = line.strip()
                if not line:
                    continue
                lower = line.lower()
                if lower.startswith("prompt:"):
                    prompt = line.split(":", 1)[1].strip()
                elif lower.startswith("caption:"):
                    caption = line.split(":", 1)[1].strip()
                elif lower.startswith("status:"):
                    status = line.split(":", 1)[1].strip()
                elif lower.startswith("source:"):
                    source = line[7:].strip()
                elif lower.startswith("mode:"):
                    mode = line[5:].strip().lower()
                elif lower.startswith(("duration:", "video duration:")):
                    duration_raw = line.split(":", 1)[1].strip()
                elif lower.startswith(("ratio:", "aspect ratio:", "aspect_ratio:")):
                    ratio_raw = line.split(":", 1)[1].strip()
                elif lower.startswith((
                    "reference images:", "reference image:", "reference_images:", "reference_image:"
                )):
                    reference_images = self._split_reference_tokens(line.split(":", 1)[1])
                elif lower.startswith((
                    "reference videos:", "reference video:", "reference_videos:", "reference_video:"
                )):
                    reference_videos = self._split_reference_tokens(line.split(":", 1)[1])
                elif lower.startswith((
                    "reference audios:", "reference audio:", "reference_audios:", "reference_audio:"
                )):
                    reference_audios = self._split_reference_tokens(line.split(":", 1)[1])

            default_duration, default_ratio = self._video_defaults()
            duration_explicit = bool(duration_raw)
            duration = (
                coerce_video_duration(duration_raw, default_duration, clamp=True)
                if duration_explicit
                else default_duration
            )
            if ratio_raw:
                ratio = infer_video_ratio_from_text(ratio_raw) or coerce_video_ratio(ratio_raw, default_ratio)
            else:
                ratio = default_ratio
            if prompt:
                spec = {
                    "type": "video",
                    "prompt": prompt,
                    "caption": caption,
                    "status": status,
                    "source": source or "new",
                    "mode": mode or "generate",
                    "duration": duration,
                    "duration_explicit": duration_explicit,
                    "ratio": ratio,
                    "reference_images": reference_images,
                    "reference_videos": reference_videos,
                    "reference_audios": reference_audios,
                }
            text = _VIDEO_GENERATE_TAG_RE.sub("", text)

        text, annotation_spec = self._extract_video_annotation(text)
        if spec is None:
            spec = annotation_spec
        return text.strip(), spec

    def _extract_video_annotation(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Reads a "[Generated Video: <prompt>] <caption>" note as a video request."""
        match = _VIDEO_ANNOTATION_RE.search(text)
        if not match:
            return text, None
        prompt = match.group(1).strip()
        caption = (text[:match.start()] + " " + text[match.end():]).strip()
        if not prompt:
            return caption, None
        caption, _ = self._extract_reaction(caption)
        caption, _ = strip_decision_tags(caption)
        default_duration, default_ratio = self._video_defaults()
        return "", {
            "type": "video",
            "prompt": prompt,
            "caption": caption,
            "source": "new",
            "mode": "generate",
            "duration": default_duration,
            "duration_explicit": False,
            "ratio": default_ratio,
            "reference_images": [],
            "reference_videos": [],
            "reference_audios": [],
        }

    def _extract_image_annotation(self, text: str) -> Tuple[str, Optional[Dict[str, str]]]:
        """Reads a "[Generated Image: <prompt>] <caption>" annotation as an image request.

        That annotation is the bot's own transcript note for a generated image; when a model
        imitates it as a reply, the intended action is still "post this generated image". The text
        around the annotation becomes the photo caption, so it is not repeated as a separate message.
        """
        match = _IMAGE_ANNOTATION_RE.search(text)
        if not match:
            return text, None
        prompt = match.group(1).strip()
        caption = (text[:match.start()] + " " + text[match.end():]).strip()
        if not prompt:
            return caption, None
        caption, _ = self._extract_reaction(caption)
        caption, _ = strip_decision_tags(caption)
        return "", {"prompt": prompt, "caption": caption, "source": "new", "mode": "generate"}

    def _extract_image_description(self, text: str) -> Tuple[str, str]:
        """Extracts <IMAGE_DESCRIPTION>...</IMAGE_DESCRIPTION> and strips it from text.

        Tolerant of model formatting drift (tag case, stray whitespace, missing closing tag, a
        drifted "<IMAGE:...>"/"<IMAGE>...</IMAGE>" tag name), so a malformed block can never
        survive into the dispatched reply text.
        """
        desc = ""
        match = _IMAGE_DESCRIPTION_RE.search(text)
        if match:
            desc, _ = strip_decision_tags(match.group(1))
            text = _IMAGE_DESCRIPTION_RE.sub("", text)
        else:
            inline = _IMAGE_INLINE_DRIFT_RE.search(text)
            drifted = _IMAGE_BLOCK_DRIFT_RE.search(text)
            if inline:
                desc, _ = strip_decision_tags(inline.group(1))
            elif drifted and drifted.group(1):
                desc, _ = strip_decision_tags(drifted.group(1))
        text = _IMAGE_INLINE_DRIFT_RE.sub("", text)
        text = _IMAGE_BLOCK_DRIFT_RE.sub("", text)
        return text.strip(), desc

    def _extract_schedule(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Extracts <SCHEDULE:oneshot>, <SCHEDULE:periodic>, <SCHEDULE:reschedule:id>,
        or <SCHEDULE:cancel:id> blocks and strips them from text."""
        if not text:
            return text, None

        def parse_fields(block: str) -> Dict[str, str]:
            time_val = ""
            interval_val = ""
            start_val = ""
            mode_val = ""
            body_id = ""
            desc_lines: List[str] = []
            current_key = None

            for line in block.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                if re.match(r"^(?:Schedule\s+)?ID:\s*", line_s, re.IGNORECASE):
                    body_id = re.sub(r"^(?:Schedule\s+)?ID:\s*", "", line_s, flags=re.IGNORECASE).strip()
                    current_key = None
                elif re.match(r"^Time:\s*", line_s, re.IGNORECASE):
                    time_val = re.sub(r"^Time:\s*", "", line_s, flags=re.IGNORECASE).strip()
                    current_key = "time"
                elif re.match(r"^Interval:\s*", line_s, re.IGNORECASE):
                    interval_val = re.sub(r"^Interval:\s*", "", line_s, flags=re.IGNORECASE).strip()
                    current_key = "interval"
                elif re.match(r"^Start:\s*", line_s, re.IGNORECASE):
                    start_val = re.sub(r"^Start:\s*", "", line_s, flags=re.IGNORECASE).strip()
                    current_key = "start"
                elif re.match(r"^Mode:\s*", line_s, re.IGNORECASE):
                    mode_val = re.sub(r"^Mode:\s*", "", line_s, flags=re.IGNORECASE).strip()
                    current_key = "mode"
                elif re.match(r"^Description:\s*", line_s, re.IGNORECASE):
                    desc_lines.append(re.sub(r"^Description:\s*", "", line_s, flags=re.IGNORECASE).strip())
                    current_key = "desc"
                elif current_key == "desc":
                    desc_lines.append(line_s)

            return {
                "id": body_id,
                "time": time_val,
                "interval": interval_val,
                "start": start_val,
                "mode": mode_val,
                "description": " ".join([l for l in desc_lines if l]).strip(),
            }

        # 1. Check for reschedule/update tag
        # e.g. <SCHEDULE:reschedule:sched_123>...fields...</SCHEDULE:reschedule:sched_123>
        resched_pat = (
            r"<SCHEDULE:(?:reschedule|update|modify)(?::\s*([^>\s]+))?\s*>"
            r"([\s\S]*?)"
            r"(?:</SCHEDULE:(?:reschedule|update|modify)(?::\s*[^>]*)?>|</SCHEDULE>|$)"
        )
        resched_match = re.search(resched_pat, text, re.IGNORECASE)
        if resched_match:
            fields = parse_fields(resched_match.group(2))
            sched_id = ((resched_match.group(1) or "").strip() or fields["id"]).strip()
            text_cleaned = re.sub(resched_pat, "", text, flags=re.IGNORECASE).strip()
            if sched_id:
                return text_cleaned, {
                    "action": "reschedule",
                    "schedule_id": sched_id,
                    "time": fields["time"],
                    "interval": fields["interval"],
                    "start": fields["start"],
                    "mode": fields["mode"],
                    "description": fields["description"],
                }
            return text_cleaned, None

        # 2. Check for cancellation tag
        # e.g. <SCHEDULE:cancel:sched_123> or <SCHEDULE:cancel>sched_123</SCHEDULE:cancel>
        cancel_pat = r"<SCHEDULE:cancel(?::\s*([^>]+))?>(?:([\s\S]*?)</SCHEDULE:cancel>)?"
        cancel_match = re.search(cancel_pat, text, re.IGNORECASE)
        if cancel_match:
            sched_id = (cancel_match.group(1) or cancel_match.group(2) or "").strip()
            text_cleaned = re.sub(cancel_pat, "", text, flags=re.IGNORECASE).strip()
            if sched_id:
                return text_cleaned, {"action": "cancel", "schedule_id": sched_id}

        # 3. Check for creation tag
        # e.g. <SCHEDULE:(oneshot|periodic)>...</SCHEDULE:(oneshot|periodic)>
        create_pat = r"<SCHEDULE:(oneshot|periodic)>([\s\S]*?)(?:</SCHEDULE:(?:oneshot|periodic)>|</SCHEDULE>|$)"
        create_match = re.search(create_pat, text, re.IGNORECASE)
        if create_match:
            sched_type = create_match.group(1).lower()
            fields = parse_fields(create_match.group(2))
            text_cleaned = re.sub(create_pat, "", text, flags=re.IGNORECASE).strip()
            return text_cleaned, {
                "action": "create",
                "type": sched_type,
                "time": fields["time"],
                "interval": fields["interval"],
                "start": fields["start"],
                "mode": fields["mode"],
                "description": fields["description"],
            }

        return text.strip(), None

    def _extract_poll(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Extracts <POLL>...</POLL> block and strips it from text."""
        return extract_poll(text)

    def extract_poll(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Public helper to extract <POLL>...</POLL> block and strip it from text."""
        return extract_poll(text)

    def _extract_forget(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Extracts <FORGET>...</FORGET> block and strips it from text."""
        return extract_forget(text)

    def extract_forget(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Public helper to extract <FORGET>...</FORGET> block and strip it from text."""
        return extract_forget(text)

    def _extract_web_tools(
        self, text: str
    ) -> Tuple[str, List[str], List[Tuple[str, bool]]]:
        """Extracts <WEB_SEARCH:query> / <FETCH_URL:url [full]> tags and strips them from text."""
        if not text:
            return text, [], []
        queries = [q.strip() for q in re.findall(r"<WEB_SEARCH:\s*([^>]+)>", text, re.IGNORECASE)]
        urls: List[Tuple[str, bool]] = []
        for raw in re.findall(r"<FETCH_URL:\s*([^>]+)>", text, re.IGNORECASE):
            parts = raw.strip().split()
            if not parts:
                continue
            full = any(part.lower() == "full" for part in parts[1:])
            urls.append((parts[0], full))
        cleaned = _WEB_TOOL_TAG_RE.sub("", text)
        return cleaned.strip(), [q for q in queries if q], urls

    def _extract_image_requests(self, text: str) -> Tuple[str, List[str]]:
        """Extracts <FETCH_IMAGE:id[,id...]> tags and strips them from text."""
        if not text:
            return text, []
        image_ids: List[str] = []
        for raw in re.findall(r"<FETCH_IMAGE:\s*([^>]+)>", text, re.IGNORECASE):
            for token in re.split(r"[\s,;]+", raw.strip()):
                token = token.strip().lstrip("#")
                if token.isdigit() and token not in image_ids:
                    image_ids.append(token)
        cleaned = _IMAGE_FETCH_TAG_RE.sub("", text)
        return cleaned.strip(), image_ids[:IMAGE_FETCH_MAX_PER_TURN]

    def _resolve_requested_images(
        self,
        image_ids: List[str],
        photo_resolver: Optional[Callable[[str], Optional[bytes]]],
    ) -> Tuple[List[Tuple[str, bytes]], List[str]]:
        """Loads requested photos by message ID from the resolver and chat history."""
        resolved: List[Tuple[str, bytes]] = []
        missing: List[str] = []
        history: Optional[List[Dict[str, Any]]] = None
        for image_id in image_ids:
            data: Optional[bytes] = None
            if photo_resolver is not None:
                try:
                    data = photo_resolver(image_id)
                except Exception as e:
                    logger.warning("Photo resolver failed for image ID %s: %s", image_id, e)
            if not data:
                if history is None:
                    history = self.state.get_chat_history()
                for item in reversed(history):
                    if str(item.get("id")) != image_id or item.get("media_type") != "photo":
                        continue
                    b64 = item.get("media_b64")
                    if not b64:
                        continue
                    try:
                        data = base64.b64decode(b64)
                    except (TypeError, ValueError):
                        data = None
                    break
            if data:
                resolved.append((image_id, data))
            else:
                missing.append(image_id)
        return resolved, missing

    def _build_tool_followup_prompt(
        self,
        active_prompt: str,
        tool_results: str,
        resolved_images: List[Tuple[str, bytes]],
        missing_ids: List[str],
        existing_labels: List[str],
        requested_ids: List[str],
    ) -> str:
        """Builds the single follow-up prompt for web tool and/or image fetch results."""
        sections: List[str] = [active_prompt]
        if tool_results:
            sections.append(f"[Web Tool Results]\n{tool_results}")
        if requested_ids:
            lines = ["[Requested Images]"]
            labels = list(existing_labels) + [
                f"requested message ID {image_id}" for image_id, _ in resolved_images
            ]
            if labels:
                lines.append(
                    "Attached images in order: "
                    + "; ".join(f"Image {i + 1}: {label}" for i, label in enumerate(labels))
                )
            else:
                lines.append("No requested images could be attached.")
            if missing_ids:
                lines.append("Unavailable requested IDs (not found): " + ", ".join(missing_ids))
            if resolved_images:
                lines.append(
                    "Use the attached requested image(s) to answer and decide your action. "
                    "When editing one of them with <GENERATE_IMAGE>, set Source to its message ID; "
                    "for a fresh/regenerated image use Mode: generate and Source: new. "
                    "For a video using it as reference, emit <GENERATE_VIDEO> with "
                    "Reference Images set to its message ID (or reply)."
                )
            sections.append("\n".join(lines))
        sections.append(
            "[Instruction]\nThe tool/image results above answer your request. "
            "Now write your normal in-character reply to the group incorporating them "
            "(or emit your <GENERATE_IMAGE> or <GENERATE_VIDEO> action). "
            "Do NOT output any further <WEB_SEARCH:...>, <FETCH_URL:...>, or <FETCH_IMAGE:...> tags in this turn."
        )
        return "\n\n".join(sections)

    async def _run_web_tools_detailed(
        self, queries: List[str], urls: List[Tuple[str, bool]]
    ) -> Tuple[str, List[Tuple[str, str]]]:
        """Executes web tools and returns (formatted results block, fetch failures)."""
        session = await self._get_session()
        sections: List[str] = []
        fetch_failures: List[Tuple[str, str]] = []
        for query in queries[:WEB_MAX_SEARCHES_PER_TURN]:
            results = await web_search(session, query)
            if not results:
                sections.append(f'No results found for "{query}".')
                continue
            lines = [f'Search results for "{query}":']
            for index, item in enumerate(results, 1):
                lines.append(f"{index}. {item.get('title', '')}")
                lines.append(f"   {item.get('url', '')}")
                lines.append(f"   {item.get('snippet', '')}")
            sections.append("\n".join(lines))
        for item in urls[:WEB_MAX_FETCHES_PER_TURN]:
            url, full = item
            content = (
                await fetch_url(session, url, max_chars=None)
                if full
                else await fetch_url(session, url)
            )
            if content:
                sections.append(f"Content of {url}:\n{content}")
            else:
                error = getattr(content, "error", None) or "unknown error"
                fetch_failures.append((url, str(error)))
                sections.append(f"Could not fetch {url}: {error}.")
        block = "\n\n".join(sections)
        self._log_debug_payload("WEB TOOL RESULTS", block)
        return block, fetch_failures

    async def _run_web_tools(
        self, queries: List[str], urls: List[Tuple[str, bool]]
    ) -> str:
        """Executes web searches and page fetches, returning a formatted results block."""
        block, _ = await self._run_web_tools_detailed(queries, urls)
        return block

    def _build_trigger_instruction(self, is_direct_trigger: bool, talkativeness: int) -> str:
        if is_direct_trigger:
            return "You are directly addressed or replied to in the chat. Provide your in-character response to the group now."
        if talkativeness <= 2:
            level_str = (
                "EXTREMELY QUIET & PASSIVE. Your default output MUST BE <NO_REPLY> in 95% of cases. "
                "Do NOT output a text reply unless someone explicitly mentions you or asks a question directly targeted at you. "
                "Do NOT overuse emojis—react with <REACTION:emoji> VERY RARELY (less than 5% of messages). "
                "Never do both (text + reaction) when talkativeness is this low."
            )
        elif talkativeness <= 4:
            level_str = (
                "Reserved. Default heavily to <NO_REPLY> in most cases (~80%). "
                "Only chime in with text or an emoji reaction if a topic directly aligns with your core interests. "
                "Prefer <NO_REPLY> over reacting."
            )
        elif talkativeness <= 6:
            level_str = "Balanced (Default). Participate naturally when you have something relevant, witty, or helpful to say. Otherwise output <NO_REPLY>."
        elif talkativeness <= 8:
            level_str = "Talkative. Participate actively in group discussions, frequently sharing humor, reactions, gossip, and insights."
        else:
            level_str = "Hyperactive & outspoken. Jump into almost every conversation with jokes, gossip, reactions, or banter; rarely stay silent."

        return (
            f"You are passively observing the ongoing group chat. Your talkativeness setting is {talkativeness}/10.\n"
            f"Behavior instructions: {level_str}\n\n"
            "EVALUATION STEP:\n"
            "1. Ask yourself: Was I directly mentioned or asked something? If NO, your response should almost certainly be <NO_REPLY>.\n"
            "2. Choose EXACTLY ONE action: Output <NO_REPLY>, OR output a single <REACTION:emoji>, OR write a text reply. DO NOT combine text and reaction unless explicitly needed."
        )

    def _build_static_instructions(self) -> str:
        default_duration, default_ratio = self._video_defaults()
        image_capability = """[Image Generation & Modification Capability]
If a user asks you to generate a new image, or asks you to change an existing image (NOT a video; in natural language — they do NOT need to say "edit"; e.g. "make it black and white", "remove the person on the left", "szerkeszd..."):
Output a special image block:
<GENERATE_IMAGE>
Prompt: <detailed English visual prompt describing the desired image or modifications>
Caption: <your in-character message or response in the chat language to accompany the image>
Status: <short in-character progress message in the chat language telling the chat you started working on the image; different from Caption>
Source: <message ID of the image the user asks to edit, 'reply' if the trigger message replies to that photo, or 'new' for a fresh image>
Mode: <'modify' only when changing an existing image, or 'generate' when creating a new or regenerated image>
</GENERATE_IMAGE>
Rules:
- MANDATORY: Whenever the user asks you to generate or edit an image, you MUST output the complete <GENERATE_IMAGE> block in this turn. NEVER reply with only plain text such as "one moment" or "készítem" — a plain-text reply does NOT start any generation. Put the progress notice only in the Status: field and the final message in the Caption: field.
- Always include a short Status line: it is sent to Telegram immediately before generation begins so users see that work has started. Keep it in character, in the chat language, and distinct from the final Caption.
- Use Mode: modify and set Source to the referenced image's message ID (or 'reply' when the trigger is a reply to that photo) ONLY when the user asks to edit/change that existing image. Keep the existing image as the base and describe only the changes in Prompt.
- Use Mode: generate with Source: new for a completely new image, and whenever the user asks to regenerate/redo/start over, rewrite your prompt, or make a fresh/different image (even if earlier images exist in the transcript). Do NOT set Source to a previous image merely because one exists.
- A previous bot-generated image is an edit source only when the user explicitly asks to modify that image; a request to rewrite the prompt and generate again is a fresh generation (Mode: generate, Source: new), not an edit.
- IMPORTANT: NEVER use <GENERATE_IMAGE> to edit, modify, or animate a video. If the user replies to a Telegram video/video note or a video document (e.g. a '[Video: ...webm]' transcript entry), or a '[Generated Video: ...]' transcript entry, or references a video message ID, use <GENERATE_VIDEO> with Mode: modify instead.
- If you need to see an earlier image before writing the prompt or deciding, request it with <FETCH_IMAGE:message_id> first. You do not need to fetch an image just to set Source to its message ID.
- When several images exist and the user asks to edit one, use the message ID from the transcript that matches the user's reference; do not blindly use the newest or most recent one.
CRITICAL PROTOCOL RULE: You MUST always keep the exact English field keywords 'Prompt:', 'Caption:', 'Status:', 'Source:', 'Mode:' and tag names verbatim. NEVER translate these field labels into Hungarian or any other language."""
        video_capability = f"""[Video Generation & Editing Capability]
If a user asks you to generate a new video or to change/edit an existing video (in natural language — they do NOT need to say "edit"; e.g. "make this video anime", "animate this photo", "add an explosion", "csinálj videót..."):
Output a special video block:
<GENERATE_VIDEO>
Prompt: <detailed English video prompt or edit instruction; refer to reference assets as @Image1, @Video1, @Audio1 in listed order>
Caption: <your in-character message or response in the chat language to accompany the video>
Status: <short in-character progress message in the chat language telling the chat you started working on the video; different from Caption>
Source: <message ID of the video or image the user asks to edit, 'reply' if the trigger message replies to that media, or 'new' for a fresh video>
Mode: <'modify' ONLY when editing an existing video, or 'generate' when creating a new or regenerated video (including animating a still photo)>
Duration: <ONLY include this line if the user explicitly requested a non-default duration; whole seconds from 4 to 30; otherwise OMIT this line so the bot uses the configured default length ({default_duration} seconds)>
Ratio: <REQUIRED when the user requests a vertical/portrait/tall video -> write 9:16; horizontal/landscape/wide -> write 16:9; square -> write 1:1; also include when the user names 4:3, 3:4, or 21:9. Otherwise OMIT this line>
Reference Images: <optional comma-separated message IDs or 'reply' for photos/images to use as references>
Reference Videos: <optional comma-separated message IDs or 'reply' for videos to use as references>
Reference Audios: <optional comma-separated message IDs or 'reply' for audio/voice clips to use as references>
</GENERATE_VIDEO>
Rules:
- MANDATORY: Whenever the user asks you to generate or edit a video, you MUST output the complete <GENERATE_VIDEO> block in this turn. NEVER reply with only plain text such as "one moment", "jön a videó", or "készítem" — a plain-text reply does NOT start any generation. Put the progress notice only in the Status: field and the final message in the Caption: field.
- Always include a short Status line: it is sent to Telegram immediately before generation begins so users see that work has started. Keep it in character, in the chat language, and distinct from the final Caption.
- Use Mode: modify and set Source to the referenced video's message ID (or 'reply' when the trigger replies to that video, or the trigger itself is that video) ONLY when the user asks to edit/change that existing video. Describe only the changes in Prompt and refer to the source video as @Video1. Video/audio files sent as Telegram documents (e.g. `.webm`, `.mp4`, `.mov`, `.mkv`, shown in the transcript as `[Video: filename]` / `[Audio: filename]`) work exactly like native videos/audio.
- Use Mode: generate with Source: new for a completely new video, including animating/using an existing image as a reference; put the image in Reference Images (use 'reply' when the trigger is a photo or replies to that photo, or its message ID if the user refers to an earlier photo). Do not set Source to a photo for any video request.
- Turning a still photo/image into a video (e.g. "animate this photo", "make a video from this image", "csinálj a képből videót") is ALWAYS a new generation: Mode: generate, Source: new, photo listed in Reference Images. NEVER use Mode: modify with a photo as Source; Mode: modify requires an existing video in Source or Reference Videos.
- Use Reference Videos / Reference Audios when the user refers to or replies to existing video/audio/voice messages, including video/audio document uploads such as `.webm`. You may list multiple message IDs separated by commas. Reference Images are numbered @Image1, @Image2...; Reference Videos @Video1, @Video2...; Reference Audios @Audio1, @Audio2... in the order listed.
- Include Reference Images / Reference Videos / Reference Audios ONLY when the user explicitly asks to use that media or the current trigger/reply is that media. Do NOT add unrelated image/video/audio IDs from earlier turns as references, and never carry over references from a previous request.
- IMPORTANT: When the user asks for a vertical/portrait/tall video (including "vertical", "portrait", "tall", "függőleges", "álló", "not horizontal", "ne vízszintes"), you MUST include `Ratio: 9:16` — NEVER omit Ratio or use 16:9 in that case. When the user asks for a horizontal/landscape/wide video (including "horizontal", "landscape", "vízszintes", "fekvő", "not vertical", "ne függőleges"), you MUST include `Ratio: 16:9`. Square/"négyzet" means `Ratio: 1:1`. When the user names an aspect ratio, include that exact ratio. Only omit Ratio when the user did not mention orientation or aspect ratio at all.
- Duration: omit unless the user explicitly requests one. NEVER invent, guess, or choose a duration or aspect ratio yourself. When Duration/Ratio are omitted, the bot uses the configured defaults ({default_duration} seconds, {default_ratio}) even when a reference video is supplied (a local reference video still overrides the default ratio only). Valid durations are whole seconds 4-30; valid ratios are 16:9, 9:16, 1:1, 4:3, 3:4, 21:9. If the user asks for under 4 seconds, set Duration: 4; if above 30, set Duration: 30. When clamping, make the Caption reflect the actual duration used.
- To edit or use an earlier video/image/audio that is referenced only by description, use its message ID from the transcript markers. Do not fabricate an ID. Use `'reply'` ONLY when the CURRENT trigger message is itself that media or is an actual Telegram reply to that media; if the trigger is a plain-text message that merely follows earlier media (for example 'edit my previous video'), you MUST use the media's numeric message ID from the transcript, NEVER `'reply'`. When the trigger actually replies to a video/image/audio and the user says 'this', 'it', 'belőle', 'ebből', 'rajta' or similar without naming a different ID: in Mode: modify use Source: reply for that replied-to media (never reuse an older Source); in Mode: generate put the replied-to media in Reference Images/Videos/Audios (with Source: new) and refer to it by its @Image/@Video/@Audio tag. Never list the same media in both Source and Reference Videos/Images/Audios.
- When the user replies to a video and asks for a new video based on it (e.g. 'generalj egy uj videot ez alapjan', 'make a new video based on this'), use Mode: generate, Source: new, and put the replied-to video in Reference Videos (use 'reply' or its message ID) as @Video1. Do NOT omit the replied-to video reference.
- IMPORTANT: Editing, modifying, or animating a video (including replying to a Telegram video/video note or a '[Generated Video: ...]' entry) MUST use <GENERATE_VIDEO> with Mode: modify — NEVER <GENERATE_IMAGE>.
- Do not use <GENERATE_IMAGE> for videos or <GENERATE_VIDEO> for still images.
CRITICAL PROTOCOL RULE: You MUST always keep the exact English field keywords 'Prompt:', 'Caption:', 'Status:', 'Source:', 'Mode:', 'Duration:', 'Ratio:', 'Reference Images:', 'Reference Videos:', 'Reference Audios:' and tag names verbatim. NEVER translate these field labels into Hungarian or any other language."""
        image_fetch_section = """[Image Fetching Capability]
If you need to see one or more earlier photos/images from the conversation (to understand what the user refers to, compare images, or write an accurate edit prompt), request them from the bot by outputting only the tag(s) in this turn:
<FETCH_IMAGE:message_id>
You may request multiple images by repeating the tag or separating IDs with commas:
<FETCH_IMAGE:68823>
<FETCH_IMAGE:68839>
(up to 3 images per turn; use message IDs from the [ID: ...] markers in the transcript)
The bot will attach the requested photos and call you again with them. After that follow-up, produce your normal in-character response, reaction, or <GENERATE_IMAGE> action. If an ID cannot be found, the follow-up tells you.
Do NOT output any other text or tags in the same turn as <FETCH_IMAGE:...>. Do not request images when the transcript descriptions are sufficient.
CRITICAL PROTOCOL RULE: You MUST always keep the exact tag name '<FETCH_IMAGE:...>' verbatim. NEVER translate it into Hungarian or any other language."""
        schedule_section = """[Scheduled Replies & Reminders]
If a user asks you to remind them, check something later, or schedule a periodic message/check:
1. For one-shot replies/reminders:
Output a schedule block:
<SCHEDULE:oneshot>
Time: <ISO datetime 'YYYY-MM-DD HH:MM:SS', time 'HH:MM', or relative offset e.g. '+2h', 'in 30m', 'in 3 days', 'in 2 months', 'in 1 year'>
Description: <Comprehensive instruction detailing what to say, who requested it, and necessary context>
</SCHEDULE:oneshot>

2. For recurring / periodic replies:
Output a schedule block:
<SCHEDULE:periodic>
Interval: <recurrence interval e.g. '30m', '12h', '1d', '3 days', '2 weeks', '1 month', '3 months', '1 year'>
Start: <optional first execution time 'YYYY-MM-DD HH:MM:SS' or relative offset>
Mode: <optional; write 'watch' for a conditional check that stays silent until its condition is met, then notifies once and deletes the schedule; omit for ordinary periodic reminders>
Description: <Comprehensive instruction detailing what to say or check periodically>
</SCHEDULE:periodic>

CONDITIONAL WATCH RULES:
- If the user asks to periodically check a web page (or other current information) and notify the group only when some condition/question is satisfied — for example "notify me if the new tour date appears" or "szólj, ha kikerül az idei dátum" — include `Mode: watch` and put the full task in Description: include the URL, the question/condition to evaluate, and what to tell the group when it is met.
- When a watch task fires, you will be able to request the page with `<FETCH_URL:...>` and inspect the result before deciding. If the condition is not met or the result is unclear, output exactly `<NO_REPLY>` — nothing is sent and the schedule stays active. If the page fetch fails (HTTP or runtime error), the bot notifies the group with the error reason and keeps the schedule active. If the condition is met, write the notification in character; the bot sends it and automatically deletes the schedule.
- Do NOT ask the user for an exact target phrase for a watch; put their natural-language question/condition in Description so you can evaluate it when the task fires.
- Do NOT use `Mode: watch` for ordinary periodic messages/reminders that should keep firing and sending on every interval.

3. To move, reschedule, postpone, or modify an active scheduled reminder or task (refer to the IDs in [Active Scheduled Reminders & Tasks]):
Use the exact schedule_id from [Active Scheduled Reminders & Tasks] and output:
<SCHEDULE:reschedule:schedule_id>
Time: <new execution time: ISO datetime 'YYYY-MM-DD HH:MM:SS', time 'HH:MM', or relative offset e.g. '+1 day', '+2h', 'in 30m'>
Description: <optional updated task description; omit to keep the existing description unchanged>
</SCHEDULE:reschedule:schedule_id>
For periodic schedules, you may also include an Interval: field to change the recurrence interval, or `Mode: watch` to turn it into a conditional watch.
When moving an existing reminder to another day, preserve its original time of day (use the Due/Next time shown above and add the requested days) unless the user specifies a different time. Use the Current Time below to compute an absolute datetime when needed. Example: if Due is 2026-12-21T21:55:00+01:00 and the user asks to move it to tomorrow, output Time: 2026-12-22 21:55:00.
NEVER cancel an existing schedule when the user asks to move/postpone/reschedule/change it — use <SCHEDULE:reschedule:schedule_id> so the reminder is preserved and re-timed.

4. To cancel an active scheduled reminder or task (refer to the IDs in [Active Scheduled Reminders & Tasks]):
Output:
<SCHEDULE:cancel:schedule_id>

IMPORTANT: In the SAME turn, write your normal in-character reply to the user confirming that you scheduled, rescheduled, or canceled the reminder! Never leave the reply empty when scheduling, rescheduling, or canceling.
CRITICAL PROTOCOL RULE: You MUST always keep the exact English field keywords 'Time:', 'Interval:', 'Start:', 'Mode:', 'Description:' and tag names verbatim. NEVER translate these field labels into Hungarian or any other language."""


        forget_section = """[Forgetting & Memory Clearing Capability]
If a user in the group asks you to forget something, clear or erase information, stop remembering a detail, or retracts personal facts/lore:
You MUST output a <FORGET> block specifying the items to remove or update from [Current Memory]:
<FORGET>
Facts to Discard:
- <topic or text of fact to remove completely>
Facts to Update:
- Topic: <topic>
  Content: <new content after removing the forgotten detail>
Dynamics to Discard:
- <member name or relation to remove>
Jokes to Discard:
- <title or context to remove>
</FORGET>
If the user asks to forget all memories ("forget everything", "töröld az összes emléket", "clear all memory"), output:
<FORGET>
ALL
</FORGET>

CRITICAL PROTOCOL RULES FOR FORGETTING:
1. Always keep the English field labels verbatim: 'Facts to Discard:', 'Facts to Update:', 'Dynamics to Discard:', 'Jokes to Discard:', 'Topic:', 'Content:'. Do not translate these labels into Hungarian or any other language.
2. In the SAME turn, write your normal in-character reply to the user confirming that you forgot the information. Never output ONLY the <FORGET> block without an accompanying response.
3. Be thorough: if the request implies removing related details (e.g. "forget everything about X"), discard all relevant facts, dynamics, and jokes."""
        poll_section = """[Group Poll Capability]
If a user asks you to create, start, or post a poll, or if an interesting debate or group voting topic fits the conversation:
Output an optional short conversational message introducing the poll, followed by a poll block:
<POLL>
Question: Your poll question?
Options:
- Option 1
- Option 2
- Option 3
</POLL>
You may include both your in-character text message and the <POLL> block in the same response.
CRITICAL PROTOCOL RULE: You MUST always keep the exact English field keywords 'Question:' and 'Options:' and tag names '<POLL>' and '</POLL>' verbatim. NEVER translate these keywords into Hungarian or any other language (e.g. NEVER write 'Kérdés:' or 'Opciók:'), even though the question text and options themselves are in the chat language."""

        tools_section = f"""[Web Search & Page Fetch Tools]
When you need current or external information (weather, news, sports, facts beyond your knowledge), use these tools instead of guessing:
- To search the web: output `<WEB_SEARCH:your search query>` (e.g. `<WEB_SEARCH:weather Budapest today>`). You may output up to {WEB_MAX_SEARCHES_PER_TURN} search tags per turn.
- To read a page: output `<FETCH_URL:https://example.com/page>` to fetch a website's readable text content (e.g. a weather page or article found via search). Fetched text is capped at {WEB_FETCH_MAX_CHARS} characters and pages are downloaded up to {WEB_FETCH_MAX_BYTES} bytes ({WEB_FETCH_MAX_BYTES // 1024} KiB); when either limit truncates the content, the result ends with a `[Truncated: ...]` marker. You may output up to {WEB_MAX_FETCHES_PER_TURN} fetch tags per turn.
- To read the full extracted text without the {WEB_FETCH_MAX_CHARS}-character cap: output `<FETCH_URL:https://example.com/page full>` (put `full` after the URL). The {WEB_FETCH_MAX_BYTES}-byte download cap still applies; if it cuts the page, the result includes a truncation marker saying the rest was not downloaded.
Rules: output tool tags WITHOUT any other text in that turn; the tool results will be fed back to you and you then write your normal in-character reply incorporating them. If results are missing or useless, say so in character instead of inventing facts.
CRITICAL PROTOCOL RULE: You MUST always keep the exact tag names '<WEB_SEARCH:...>' and '<FETCH_URL:...>' verbatim. NEVER translate them."""

        output_rules = """[Output Rules]
- You MUST select EXACTLY ONE primary action per turn: Output '<NO_REPLY>', OR output a single '<REACTION:emoji>', OR write a short text reply, OR emit a single '<GENERATE_IMAGE>' or '<GENERATE_VIDEO>' action. DO NOT combine a text reply and an emoji reaction in the same response.
- A plain-text reply never triggers image or video generation: whenever the user asks to generate/edit media, you MUST emit the complete `<GENERATE_IMAGE>` or `<GENERATE_VIDEO>` block. Never reply with only a "one moment" or progress text.
- When scheduling, rescheduling, or canceling a reminder via `<SCHEDULE:...>`, you MUST provide an in-character text confirmation in addition to the `<SCHEDULE:...>` block.
- When clearing or updating memory via `<FORGET>`, you MUST provide an in-character text confirmation in addition to the `<FORGET>` block.
- When creating a poll via `<POLL>`, you may include an introductory in-character text message in addition to the `<POLL>` block.
- PROTOCOL KEYWORDS RULE: When using special protocol tags (<GENERATE_IMAGE>, <GENERATE_VIDEO>, <FETCH_IMAGE:...>, <SCHEDULE:...>, <POLL>, <FORGET>, <WEB_SEARCH:...>, <FETCH_URL:...>), all tag names and field labels ('Prompt:', 'Caption:', 'Status:', 'Source:', 'Mode:', 'Duration:', 'Ratio:', 'Reference Images:', 'Reference Videos:', 'Reference Audios:', 'Time:', 'Interval:', 'Start:', 'Description:', 'Question:', 'Options:', 'Facts to Discard:', 'Facts to Update:', 'Dynamics to Discard:', 'Jokes to Discard:', 'Topic:', 'Content:') MUST strictly remain in English verbatim. NEVER translate protocol tags or field labels into the conversation language.
- TRANSCRIPT ANNOTATION RULE: bracketed notes in the transcript such as '[Photo] …', '[Photo: …] …', '[Generated Image: …] …', '[Generated Video: …] …', '[Video …] …', '[Poll: …] …' or '[Voice message …] …' are system annotations describing media that was ALREADY sent. They are NOT a message format: NEVER write them in your reply. To send an image you MUST use the <GENERATE_IMAGE> block described above; to send a video you MUST use the <GENERATE_VIDEO> block described above.
- STRICT REACTION RULE: Do NOT use <REACTION:emoji> as a passive default. When talkativeness is low, '<NO_REPLY>' MUST be heavily preferred over reacting in 95% of cases. Only react if a message genuinely warrants a strong reaction.
- To react with an emoji, include `<REACTION:emoji>` (e.g. `<REACTION:🔥>` or `<REACTION:🤣:1042>`). You MUST only use standard Telegram reaction emojis: 👍, 👎, ❤, 🔥, 🥰, 👏, 😁, 🤔, 🤯, 😱, 🤬, 😢, 🎉, 🤩, 🤮, 💩, 🙏, 👌, 🕊, 🤡, 🥱, 🥴, 😍, 🐳, 💯, 🤣, ⚡, 🏆, 💔, 🤨, 😐, 🍓, 🍾, 💋, 😈, 😴, 😭, 🤓, 👻, 👀, 🎃, 🙈, 😇, 😨, 🤝, 🤗, 🫡, 🤪, 🗿, 🆒, 💘, 🦄, 😘, 😎, 👾, 🤷, 😡. Note: Telegram does not support smirks (😏), winks (😉), or laughs (😂, 😄) as reactions; for cheeky/smug/flirty reactions use 😈, 😎, 💅, or 😘 instead.
- If you do not want to intervene or say anything at all, output EXACTLY '<NO_REPLY>'.
- Never explain your decision or output meta-commentary. Speak strictly in character."""

        return f"""{image_capability}

{video_capability}

{image_fetch_section}

{schedule_section}

{forget_section}

{poll_section}
{tools_section}

{output_rules}"""

    def _build_evaluation_instructions(self, is_direct_trigger: bool, talkativeness: int) -> str:
        """Returns the full evaluation instructions with the dynamic trigger part first."""
        static = self._build_static_instructions()
        trigger = self._build_trigger_instruction(is_direct_trigger, talkativeness)
        return f"[Instruction]\n{trigger}\n\n{static}"

    def _build_user_content_prompt(
        self,
        memory_context: str,
        transcript: str,
        static_instructions: str,
        trigger_instruction: str,
    ) -> str:
        current_time_str = self.state.get_current_time_str()
        timezone_str = self.state.get_timezone()
        scheduled_context = self.state.format_scheduled_replies_context()
        return f"""{static_instructions}

[Active Scheduled Reminders & Tasks]
{scheduled_context}

[Current Memory]
{memory_context}

[Recent Conversation Transcript]
{transcript}

[Context Information]
Current Time: {current_time_str}
Timezone: {timezone_str}

[Instruction]
{trigger_instruction}"""

    def _build_image_evaluation_prompt(
        self,
        memory_context: str,
        transcript: str,
        caption: str,
        static_instructions: str,
        trigger_instruction: str,
    ) -> str:
        current_time_str = self.state.get_current_time_str()
        timezone_str = self.state.get_timezone()
        scheduled_context = self.state.format_scheduled_replies_context()
        return f"""{static_instructions}

[Attached Image]
The attached image is the photo uploaded in this turn. Provide its <IMAGE_DESCRIPTION> as required below. If the user asks to change/edit this attached image, emit a <GENERATE_IMAGE> block with Mode: modify and Source: reply (or its transcript message ID). If the user instead asks for a new/regenerated image, to rewrite the prompt, or to start over, emit Mode: generate and Source: new — do not use the attached image as an edit source. If the user asks to animate or turn this photo into a video, emit a <GENERATE_VIDEO> block with Mode: generate, Source: new, and Reference Images: reply (or its transcript message ID). To see other earlier photos, request them with <FETCH_IMAGE:message_id>.

[Special Image Requirement]
In addition to your response and/or emoji reaction, you MUST include exactly ONE detailed, objective visual description of this photo, written in English, enclosed in:
<IMAGE_DESCRIPTION>
(detailed objective description of image subjects, setting, mood, colors, and key details)
</IMAGE_DESCRIPTION>
This block is internal metadata for later turns and is NEVER shown to the group, so do NOT translate it into the chat language and do NOT repeat or duplicate it as chat text, with or without another tag (such as <IMAGE> or <IMAGE:...>).

[Active Scheduled Reminders & Tasks]
{scheduled_context}

[Current Memory]
{memory_context}

[Recent Conversation Transcript]
{transcript}

[Photo Caption from User]
{caption if caption else "(no caption provided)"}

[Context Information]
Current Time: {current_time_str}
Timezone: {timezone_str}

[Instruction]
{trigger_instruction}"""

    async def evaluate_and_reply(
        self,
        system_prompt: str,
        memory_context: str,
        transcript: str,
        bot_username: str,
        is_direct_trigger: bool,
        talkativeness: int = 5,
        image_bytes: Optional[bytes] = None,
        photo_resolver: Optional[Callable[[str], Optional[bytes]]] = None,
        correction_instruction: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[Tuple[str, Optional[int]]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Evaluates conversation and produces in-character text, emoji reaction, and/or image/video generation spec."""
        static_instructions = self._build_static_instructions()
        trigger_instruction = self._build_trigger_instruction(is_direct_trigger, talkativeness)
        primary_prompt = self._build_user_content_prompt(
            memory_context, transcript, static_instructions, trigger_instruction
        )
        if correction_instruction:
            primary_prompt += f"\n\n[Correction Required]\n{correction_instruction}"

        model_name = self.params.model_name
        api_key = self.params.model_api_key
        api_base = self.params.model_api_base
        thinking_level = self.params.model_thinking_level

        raw_response = ""
        prompt_tokens = 0
        completion_tokens = 0

        async def _invoke_model(
            prompt_text: str,
            images: Optional[List[bytes]] = None,
        ) -> Tuple[str, int, int]:
            img_list = [img for img in (images or []) if img]
            if img_list:
                try:
                    return await self._call_vision_model(
                        model_name=model_name,
                        api_key=api_key,
                        api_base=api_base,
                        thinking_level=thinking_level,
                        image_bytes=img_list[0],
                        extra_image_bytes=img_list[1:] or None,
                        system_prompt=system_prompt,
                        user_content_prompt=prompt_text,
                    )
                except Exception as e:
                    logger.warning("Vision call failed on model %s, falling back to text: %s", model_name, e)

            if self._is_genai_model(model_name, api_base):
                return await self._call_genai(
                    api_key=api_key,
                    model_name=model_name,
                    contents=[prompt_text],
                    system_instruction=f"{system_prompt}\n\n[Thinking Instruction]\n{self._get_thinking_instruction(thinking_level)}",
                    thinking_level=thinking_level,
                )
            else:
                messages = [
                    {"role": "system", "content": f"{system_prompt}\n\n[Thinking Instruction]\n{self._get_thinking_instruction(thinking_level)}"},
                    {"role": "user", "content": prompt_text},
                ]
                return await self._call_openai_compatible(
                    api_base=api_base,
                    api_key=api_key,
                    model_name=model_name,
                    messages=messages,
                    thinking_level=thinking_level,
                    timeout_sec=CHAT_TIMEOUT_SEC,
                )

        # 1. Model invocation
        primary_images = [image_bytes] if image_bytes else []
        raw_response, prompt_tokens, completion_tokens = await _invoke_model(primary_prompt, primary_images)

        # Tracks the prompt/images that produced the latest response (for the follow-up round)
        active_prompt = primary_prompt
        active_images = primary_images
        active_labels = ["current-turn image"] if primary_images else []

        # 2. Tool round: execute <WEB_SEARCH:...>, <FETCH_URL:...>, and <FETCH_IMAGE:...> requests
        _, tool_queries, tool_urls = self._extract_web_tools(raw_response)
        _, requested_ids = self._extract_image_requests(raw_response)
        if tool_queries or tool_urls or requested_ids:
            tool_results = (
                await self._run_web_tools(tool_queries, tool_urls)
                if (tool_queries or tool_urls)
                else ""
            )
            resolved_images, missing_ids = self._resolve_requested_images(requested_ids, photo_resolver)
            followup_prompt = self._build_tool_followup_prompt(
                active_prompt, tool_results, resolved_images, missing_ids, active_labels, requested_ids
            )
            followup_images = active_images + [img for _, img in resolved_images]
            raw_response, prompt_tokens, completion_tokens = await _invoke_model(
                followup_prompt, followup_images
            )
            raw_response = _WEB_TOOL_TAG_RE.sub("", raw_response)
            raw_response = _IMAGE_FETCH_TAG_RE.sub("", raw_response)

        raw_trimmed = raw_response.strip()
        if raw_trimmed == "<NO_REPLY>":
            return None, None, None, None

        cleaned_text, schedule_spec = self._extract_schedule(raw_trimmed)
        cleaned_text, image_spec = self._extract_generate_image(cleaned_text)
        cleaned_text, video_spec = self._extract_generate_video(cleaned_text)
        media_spec = video_spec or image_spec
        cleaned_text, reaction = self._extract_reaction(cleaned_text)
        # Strip a stray "<NO_REPLY>" token left over next to other content (e.g. appended to a real reply).
        cleaned_text, saw_no_reply = strip_decision_tags(cleaned_text)

        if not cleaned_text:
            if schedule_spec:
                if schedule_spec.get("action") == "cancel":
                    text = "Rendben, töröltem az időzítőt! 👍"
                else:
                    text = "Rendben, jegyeztem az emlékeztetőt! 😉"
            elif is_direct_trigger and not saw_no_reply:
                text = "hmm, ezen most kicsit gondolkodnom kell... 🤔"
            else:
                text = None
        else:
            text = cleaned_text

        if text is None and reaction is None and media_spec is None and schedule_spec is None:
            return None, None, None, None

        return text, reaction, media_spec, schedule_spec
    async def _call_vision_model(
        self,
        model_name: str,
        api_key: str,
        api_base: str,
        thinking_level: str,
        image_bytes: bytes,
        system_prompt: str,
        user_content_prompt: str,
        extra_image_bytes: Optional[List[bytes]] = None,
    ) -> Tuple[str, int, int]:
        """Dispatches one or more images and a prompt to a Google GenAI or OpenAI-compatible vision endpoint."""
        all_images = [image_bytes] + [img for img in (extra_image_bytes or []) if img]
        thinking_inst = self._get_thinking_instruction(thinking_level)
        system_instruction = f"{system_prompt}\n\n[Thinking Instruction]\n{thinking_inst}"
        if self._is_genai_model(model_name, api_base):
            parts = [types.Part.from_bytes(data=img, mime_type="image/jpeg") for img in all_images]
            return await self._call_genai(
                api_key=api_key,
                model_name=model_name,
                contents=[user_content_prompt, *parts],
                system_instruction=system_instruction,
                thinking_level=thinking_level,
            )
        else:
            content: List[Dict[str, Any]] = [{"type": "text", "text": user_content_prompt}]
            for img in all_images:
                b64_img = base64.b64encode(img).decode("utf-8")
                content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
                )
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": content},
            ]
            return await self._call_openai_compatible(
                api_base=api_base,
                api_key=api_key,
                model_name=model_name,
                messages=messages,
                thinking_level=thinking_level,
                timeout_sec=CHAT_TIMEOUT_SEC,
            )


    async def describe_and_reply_image(
        self,
        system_prompt: str,
        memory_context: str,
        transcript: str,
        bot_username: str,
        is_direct_trigger: bool,
        talkativeness: int,
        image_bytes: bytes,
        caption: str,
        image_id: Optional[str] = None,
        photo_resolver: Optional[Callable[[str], Optional[bytes]]] = None,
        correction_instruction: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[Tuple[str, Optional[int]]], Optional[Dict[str, Any]], str, Optional[Dict[str, Any]]]:
        """Dispatches photo to the primary multimodal model to generate a reply, reaction, media spec, visual description, and schedule spec."""
        model_name = self.params.model_name
        api_key = self.params.model_api_key
        api_base = self.params.model_api_base
        thinking_level = self.params.model_thinking_level
        static_instructions = self._build_static_instructions()
        trigger_instruction = self._build_trigger_instruction(is_direct_trigger, talkativeness)
        # Resize image to a smaller dimension to optimize bandwidth/tokens
        compressed_image = compress_image(image_bytes, max_dim=800, quality=80)
        prompt = self._build_image_evaluation_prompt(
            memory_context, transcript, caption, static_instructions, trigger_instruction
        )
        if correction_instruction:
            prompt += f"\n\n[Correction Required]\n{correction_instruction}"

        logger.info("Interpreting image using model '%s'...", model_name)
        resp_text, _, _ = await self._call_vision_model(
            model_name=model_name,
            api_key=api_key,
            api_base=api_base,
            thinking_level=thinking_level,
            image_bytes=compressed_image,
            system_prompt=system_prompt,
            user_content_prompt=prompt,
        )
        raw_response = resp_text.strip()
        active_prompt = prompt
        active_images = [compressed_image]
        original_label = f"message ID {image_id}" if image_id else "current-turn image"
        active_labels = [original_label]

        # Tool round: execute <WEB_SEARCH:...>, <FETCH_URL:...>, and <FETCH_IMAGE:...> requests
        _, tool_queries, tool_urls = self._extract_web_tools(raw_response)
        _, requested_ids = self._extract_image_requests(raw_response)
        if tool_queries or tool_urls or requested_ids:
            tool_results = (
                await self._run_web_tools(tool_queries, tool_urls)
                if (tool_queries or tool_urls)
                else ""
            )
            resolved_images, missing_ids = self._resolve_requested_images(requested_ids, photo_resolver)
            followup_prompt = self._build_tool_followup_prompt(
                active_prompt, tool_results, resolved_images, missing_ids, active_labels, requested_ids
            )
            followup_images = active_images + [img for _, img in resolved_images]
            raw_response, _, _ = await self._call_vision_model(
                model_name=model_name,
                api_key=api_key,
                api_base=api_base,
                thinking_level=thinking_level,
                image_bytes=followup_images[0],
                extra_image_bytes=followup_images[1:] or None,
                system_prompt=system_prompt,
                user_content_prompt=followup_prompt,
            )
            raw_response = _WEB_TOOL_TAG_RE.sub("", raw_response)
            raw_response = _IMAGE_FETCH_TAG_RE.sub("", raw_response).strip()

        raw_trimmed = raw_response.strip()
        cleaned_text, image_description = self._extract_image_description(raw_trimmed)
        cleaned_text, schedule_spec = self._extract_schedule(cleaned_text)
        cleaned_text, image_spec = self._extract_generate_image(cleaned_text)
        cleaned_text, video_spec = self._extract_generate_video(cleaned_text)
        media_spec = video_spec or image_spec
        cleaned_text, reaction = self._extract_reaction(cleaned_text)
        # The photo prompt demands an <IMAGE_DESCRIPTION> block even on silent turns, so <NO_REPLY>
        # routinely arrives next to other protocol blocks; strip it and let an empty remainder
        # mean silence instead of leaking the token into the group.
        cleaned_text, _ = strip_decision_tags(cleaned_text)

        if not cleaned_text:
            if schedule_spec:
                if schedule_spec.get("action") == "cancel":
                    text = "Rendben, töröltem az időzítőt! 👍"
                else:
                    text = "Rendben, jegyeztem az emlékeztetőt! 😉"
            else:
                text = None
        else:
            text = cleaned_text

        return text, reaction, media_spec, image_description, schedule_spec

    def _extract_image_from_interaction(self, interaction: Any) -> Optional[bytes]:
        """Extracts decoded image bytes from a Google Interactions API response."""
        steps = getattr(interaction, "steps", None) or (interaction.get("steps", []) if isinstance(interaction, dict) else [])
        for step in steps:
            stype = getattr(step, "type", None) or (step.get("type") if isinstance(step, dict) else None)
            if stype == "model_output":
                content = getattr(step, "content", None) or (step.get("content", []) if isinstance(step, dict) else [])
                for part in content:
                    ptype = getattr(part, "type", None) or (part.get("type") if isinstance(part, dict) else None)
                    if ptype == "image":
                        data = getattr(part, "data", None) or (part.get("data") if isinstance(part, dict) else None)
                        if data:
                            if isinstance(data, bytes):
                                return data
                            return base64.b64decode(data)
        return None

    async def generate_image(self, prompt: str, base_image_bytes: Optional[bytes] = None) -> bytes:
        """Generates a fresh image or modifies an existing image.

        Provider content-policy blocks are normalized to ImageSafetyBlockedError so callers can
        distinguish "the model refused this content" from transport/API failures.
        """
        try:
            return await self._generate_image_request(prompt, base_image_bytes)
        except ImageSafetyBlockedError:
            raise
        except Exception as e:
            self._log_debug_payload(
                f"IMAGE ERROR ({self.params.model_image_name})", f"{type(e).__name__}: {e}"
            )
            if _IMAGE_SAFETY_BLOCK_RE.search(str(e)):
                logger.warning("Image provider blocked generation for content policy: %s", e)
                raise ImageSafetyBlockedError(str(e)) from e
            raise

    async def _generate_image_request(self, prompt: str, base_image_bytes: Optional[bytes] = None) -> bytes:
        """Issues the provider request for generate_image()."""
        img_name = self.params.model_image_name
        img_key = self.params.effective_image_api_key
        img_base = self.params.effective_image_api_base
        img_size = self.params.model_image_size

        # Family detection must not rely on the name containing "image": Gemini image
        # aliases such as "gemini-nano-banana-2.1" do not, and would otherwise fall
        # through to the Imagen-only edit_image/generate_images API (which rejects them).
        img_family = img_name.lower().removeprefix("models/")
        is_gemini_image = img_family.startswith("gemini")
        is_google_host = "generativelanguage.googleapis.com" in img_base

        # 1. Google Interactions API (REST when API base is set to Google, or native SDK when base is empty)
        if is_gemini_image:
            model_id = img_name if img_name.startswith("models/") else f"models/{img_name}"
            if base_image_bytes:
                b64_base = base64.b64encode(base_image_bytes).decode("utf-8")
                input_payload = [
                    {"type": "text", "text": prompt},
                    {"type": "image", "data": b64_base, "mime_type": "image/jpeg"},
                ]
            else:
                input_payload = prompt

            generation_config: Dict[str, Any] = {
                "thinking_level": self.params.effective_image_thinking_level.lower() if self.params.effective_image_thinking_level else "minimal",
                "image_config": {
                    "image_size": img_size or "1K",
                },
            }

            if not img_base or not is_google_host:
                # Call via native SDK
                client = self._get_genai_client(img_key)
                dbg_payload = {
                    "model": model_id,
                    "generation_config": generation_config,
                    "response_modalities": ["image", "text"],
                }
                if isinstance(input_payload, list):
                    dbg_input = []
                    for part in input_payload:
                        if isinstance(part, dict) and part.get("type") == "image":
                            dbg_input.append({"type": "image", "data": f"<base64 image {len(part.get('data', ''))} chars>", "mime_type": part.get("mime_type")})
                        else:
                            dbg_input.append(part)
                    dbg_payload["input"] = dbg_input
                else:
                    dbg_payload["input"] = input_payload
                self._log_debug_payload(f"IMAGE REQUEST (Google Interactions SDK: {model_id})", json.dumps(dbg_payload, indent=2, ensure_ascii=False))
                interaction = await client.aio.interactions.create(
                    model=model_id,
                    input=input_payload,
                    generation_config=generation_config,
                    response_modalities=["image", "text"],
                )
                self._log_debug_payload(f"IMAGE RESPONSE (Google Interactions SDK: {model_id})", "<image data received>")
                img_bytes = self._extract_image_from_interaction(interaction)
                if img_bytes:
                    return img_bytes
                raise RuntimeError("No image data found in Google Interactions SDK response")
            else:
                # Call via Google REST Interactions endpoint
                session = await self._get_session()
                url = img_base.rstrip("/")
                if not url.endswith("/interactions"):
                    if "/openai" in url:
                        url = url.split("/openai")[0]
                    if not url.endswith("/v1beta"):
                        url = url + "/v1beta/interactions"
                    else:
                        url = url + "/interactions"
                url = f"{url}?key={img_key}"
                payload = {
                    "model": model_id,
                    "input": input_payload,
                    "generation_config": generation_config,
                    "response_modalities": ["image", "text"],
                }
                dbg_payload = dict(payload)
                if isinstance(payload.get("input"), list):
                    dbg_input = []
                    for part in payload["input"]:
                        if isinstance(part, dict) and part.get("type") == "image":
                            dbg_input.append({"type": "image", "data": f"<base64 image {len(part.get('data', ''))} chars>", "mime_type": part.get("mime_type")})
                        else:
                            dbg_input.append(part)
                    dbg_payload["input"] = dbg_input
                self._log_debug_payload(f"IMAGE REQUEST: {url}", json.dumps(dbg_payload, indent=2, ensure_ascii=False))
                async with session.post(url, json=payload) as resp:
                    resp_text = await resp.text()
                    self._log_debug_payload(f"IMAGE RESPONSE ({resp.status}): {url}", "<image data received>" if resp.status == 200 else resp_text)
                    if resp.status != 200:
                        raise RuntimeError(f"Google Interactions API error {resp.status}: {resp_text}")
                    res_json = json.loads(resp_text)
                img_bytes = self._extract_image_from_interaction(res_json)
                if img_bytes:
                    return img_bytes
                raise RuntimeError("No image data found in Google Interactions REST response")

        # 2. OpenAI compatible /images/generations or /images/edits
        if not self._is_genai_model(img_name, img_base):
            session = await self._get_session()
            headers = {
                "Authorization": f"Bearer {img_key}",
                "x-session-id": self._cache_session_key(),
            }
            headers.update(self._openrouter_app_headers(img_base))

            if base_image_bytes:
                # Modifying existing image via /images/edits
                url = img_base.rstrip("/") + "/images/edits"
                data = aiohttp.FormData()
                data.add_field("image", base_image_bytes, filename="input.png", content_type="image/png")
                data.add_field("prompt", prompt)
                data.add_field("model", img_name)
                data.add_field("response_format", "b64_json")
                if img_size:
                    openai_size = "1024x1024" if img_size.upper() == "1K" else ("1792x1024" if img_size.upper() == "2K" else img_size)
                    data.add_field("size", openai_size)
                dbg_data = {
                    "model": img_name,
                    "prompt": prompt,
                    "image": f"<base64 image {len(base_image_bytes)} bytes>",
                    "response_format": "b64_json",
                }
                if img_size:
                    dbg_data["size"] = openai_size
                self._log_debug_payload(f"IMAGE REQUEST: {url}", json.dumps(dbg_data, indent=2, ensure_ascii=False))
                async with session.post(url, headers=headers, data=data) as resp:
                    if resp.status != 200:
                        err_text = await resp.text()
                        self._log_debug_payload(f"IMAGE RESPONSE ({resp.status}): {url}", err_text)
                        raise RuntimeError(f"OpenAI image edit error {resp.status}: {err_text}")
                    self._log_debug_payload(f"IMAGE RESPONSE ({resp.status}): {url}", "<image data received>")
                    res = await resp.json()
            else:
                # Text to image via /images/generations
                url = img_base.rstrip("/") + "/images/generations"
                payload = {
                    "model": img_name,
                    "prompt": prompt,
                    "n": 1,
                    "response_format": "b64_json",
                }
                if img_size:
                    openai_size = "1024x1024" if img_size.upper() == "1K" else ("1792x1024" if img_size.upper() == "2K" else img_size)
                    payload["size"] = openai_size
                self._log_debug_payload(f"IMAGE REQUEST: {url}", json.dumps(payload, indent=2, ensure_ascii=False))
                async with session.post(url, headers=headers, json=payload) as resp:
                    resp_text = await resp.text()
                    self._log_debug_payload(f"IMAGE RESPONSE ({resp.status}): {url}", "<image data received>" if resp.status == 200 else resp_text)
                    if resp.status != 200:
                        raise RuntimeError(f"OpenAI image generation error {resp.status}: {resp_text}")
                    res = json.loads(resp_text)

            item = res.get("data", [])[0]
            if "b64_json" in item:
                return base64.b64decode(item["b64_json"])
            elif "url" in item:
                async with session.get(item["url"]) as get_resp:
                    return await get_resp.read()
            raise RuntimeError("No image data found in response")
        # Google GenAI Imagen SDK
        client = self._get_genai_client(img_key)

        if base_image_bytes:
            self._log_debug_payload(f"IMAGE REQUEST (GenAI Imagen SDK: {img_name})", json.dumps({"model": img_name, "prompt": prompt, "edit": True}, indent=2))
            try:
                raw_ref = types.RawReferenceImage(
                    reference_id=1,
                    reference_image=types.Image(image_bytes=base_image_bytes, mime_type="image/jpeg"),
                )
                response = await client.aio.models.edit_image(
                    model=img_name,
                    prompt=prompt,
                    reference_images=[raw_ref],
                    config=types.EditImageConfig(number_of_images=1),
                )
                self._log_debug_payload(f"IMAGE RESPONSE (GenAI Imagen SDK: {img_name})", "<image data received>")
                return response.generated_images[0].image.image_bytes
            except Exception as e:
                self._log_debug_payload(
                    f"IMAGE ERROR (GenAI Imagen SDK: {img_name} edit_image)",
                    f"{type(e).__name__}: {e}",
                )
                logger.warning("edit_image failed with model %s (%s). Falling back to generate_images...", img_name, e)

        # Fresh generation
        self._log_debug_payload(f"IMAGE REQUEST (GenAI Imagen SDK: {img_name})", json.dumps({"model": img_name, "prompt": prompt, "edit": False}, indent=2))
        config_kwargs: Dict[str, Any] = {
            "number_of_images": 1,
            "output_mime_type": "image/jpeg",
        }
        if img_size:
            config_kwargs["image_size"] = img_size
        try:
            response = await client.aio.models.generate_images(
                model=img_name,
                prompt=prompt,
                config=types.GenerateImagesConfig(**config_kwargs),
            )
            self._log_debug_payload(f"IMAGE RESPONSE (GenAI Imagen SDK: {img_name})", "<image data received>")
            return response.generated_images[0].image.image_bytes
        except Exception as e:
            if "image_size" in config_kwargs:
                self._log_debug_payload(
                    f"IMAGE ERROR (GenAI Imagen SDK: {img_name} generate_images image_size={img_size})",
                    f"{type(e).__name__}: {e}",
                )
                logger.warning("generate_images with image_size=%s failed (%s). Retrying without image_size...", img_size, e)
                del config_kwargs["image_size"]
                response = await client.aio.models.generate_images(
                    model=img_name,
                    prompt=prompt,
                    config=types.GenerateImagesConfig(**config_kwargs),
                )
                self._log_debug_payload(f"IMAGE RESPONSE (GenAI Imagen SDK: {img_name})", "<image data received>")
                return response.generated_images[0].image.image_bytes
            raise
    @staticmethod
    def _is_valid_video_api_url(url: str, api_base: str) -> bool:
        """Allows only HTTPS URLs on the configured video API origin under /videos/."""
        try:
            base = urlparse(api_base)
            target = urlparse(url)
        except Exception:
            return False
        if target.scheme != base.scheme or target.scheme not in ("http", "https"):
            return False
        if not target.netloc:
            return False
        allowed_hosts = {base.netloc.lower()}
        if (base.hostname or "").lower().endswith("openrouter.ai"):
            allowed_hosts.update({"openrouter.ai", "eu.openrouter.ai", "us.openrouter.ai"})
        if target.netloc.lower() not in allowed_hosts:
            return False
        base_path = base.path.rstrip("/")
        return target.path.startswith(f"{base_path}/videos/")

    @staticmethod
    def _redact_video_debug(value: Any) -> Any:
        """Masks data URLs and signed result URLs before writing video API traffic to debug logs."""
        if isinstance(value, dict):
            redacted: Dict[str, Any] = {}
            for key, item in value.items():
                if key == "urls" and isinstance(item, list):
                    redacted[key] = ["<redacted signed URL>"] * len(item)
                elif isinstance(item, str) and item.lower().startswith("data:"):
                    redacted[key] = f"<data URL {len(item)} chars>"
                else:
                    redacted[key] = LLMClient._redact_video_debug(item)
            return redacted
        if isinstance(value, list):
            return [LLMClient._redact_video_debug(item) for item in value]
        return value

    def _append_video_audio_keep_lines(self, prompt: str, video_indices: List[int]) -> str:
        """Appends ``Keep @VideoN's original audio unchanged.`` for videos with audio."""
        text = prompt or ""
        additions: List[str] = []
        for index in video_indices:
            tag = f"@Video{index}"
            pattern = (
                rf"keep\s+{re.escape(tag)}(?!\d)(?:['’]s)?\s+"
                r"original\s+audio\s+unchanged"
            )
            if not re.search(pattern, text, re.IGNORECASE):
                additions.append(f"Keep {tag}'s original audio unchanged.")
        if not additions:
            return text
        base = text.rstrip()
        return f"{base}\n" + "\n".join(additions) if base else "\n".join(additions)

    async def _build_video_reference_entries(
        self,
        reference_images: Optional[List[Union[bytes, str]]],
        reference_videos: Optional[List[Union[bytes, str]]],
        reference_audios: Optional[List[Union[bytes, str]]],
        ratio: str,
    ) -> Tuple[List[Dict[str, Any]], List[int]]:
        """Converts reference media into OpenRouter input_references entries.

        Returns the entries and the 1-based @VideoN indices of local reference
        videos whose normalized output contains an audio track.
        """
        images = [item for item in (reference_images or []) if item]
        videos = [item for item in (reference_videos or []) if item]
        audios = [item for item in (reference_audios or []) if item]
        if len(images) > VIDEO_MAX_REFERENCE_IMAGES:
            logger.warning("Truncating reference_images from %d to %d", len(images), VIDEO_MAX_REFERENCE_IMAGES)
            images = images[:VIDEO_MAX_REFERENCE_IMAGES]
        if len(videos) > VIDEO_MAX_REFERENCE_VIDEOS:
            logger.warning("Truncating reference_videos from %d to %d", len(videos), VIDEO_MAX_REFERENCE_VIDEOS)
            videos = videos[:VIDEO_MAX_REFERENCE_VIDEOS]
        if len(audios) > VIDEO_MAX_REFERENCE_AUDIOS:
            logger.warning("Truncating reference_audios from %d to %d", len(audios), VIDEO_MAX_REFERENCE_AUDIOS)
            audios = audios[:VIDEO_MAX_REFERENCE_AUDIOS]

        entries: List[Dict[str, Any]] = []
        video_audio_indices: List[int] = []
        for item in images:
            if isinstance(item, str):
                if not item.lower().startswith("https://"):
                    raise VideoGenerationError("Reference image URLs must use https://")
                url = item
            else:
                compressed = compress_image(bytes(item), max_dim=1280, quality=85)
                url = f"data:image/jpeg;base64,{base64.b64encode(compressed).decode('utf-8')}"
            entries.append({"type": "image_url", "image_url": {"url": url}})

        for video_index, item in enumerate(videos, start=1):
            if isinstance(item, str):
                if not item.lower().startswith("https://"):
                    raise VideoGenerationError("Reference video URLs must use https://")
                url = item
            else:
                normalized, has_audio = await normalize_video_for_meta_with_audio_info(
                    bytes(item), ratio
                )
                if has_audio:
                    video_audio_indices.append(video_index)
                url = f"data:video/mp4;base64,{base64.b64encode(normalized).decode('utf-8')}"
            entries.append({"type": "video_url", "video_url": {"url": url}})

        for item in audios:
            if isinstance(item, str):
                if not item.lower().startswith("https://"):
                    raise VideoGenerationError("Reference audio URLs must use https://")
                url = item
            else:
                normalized = await normalize_audio_for_meta(bytes(item))
                url = f"data:audio/mpeg;base64,{base64.b64encode(normalized).decode('utf-8')}"
            entries.append({"type": "audio_url", "audio_url": {"url": url}})

        return entries, video_audio_indices

    async def generate_video(
        self,
        prompt: str,
        duration: Optional[int] = None,
        ratio: Optional[str] = None,
        mode: str = "generate",
        reference_images: Optional[List[Union[bytes, str]]] = None,
        reference_videos: Optional[List[Union[bytes, str]]] = None,
        reference_audios: Optional[List[Union[bytes, str]]] = None,
        safety_identifier: Optional[str] = None,
    ) -> bytes:
        """Generates or edits a video through the OpenRouter Video API.

        Provider content-policy blocks are normalized to VideoSafetyBlockedError.
        """
        model_name = self.params.model_video_name
        try:
            return await self._generate_video_request(
                prompt=prompt,
                duration=duration,
                ratio=ratio,
                mode=mode,
                reference_images=reference_images,
                reference_videos=reference_videos,
                reference_audios=reference_audios,
                safety_identifier=safety_identifier,
            )
        except VideoSafetyBlockedError:
            raise
        except Exception as e:
            self._log_debug_payload(
                f"VIDEO ERROR ({model_name})", f"{type(e).__name__}: {e}"
            )
            if _VIDEO_SAFETY_BLOCK_RE.search(str(e)):
                logger.warning("Video provider blocked generation for content policy: %s", e)
                raise VideoSafetyBlockedError(str(e)) from e
            raise

    async def _generate_video_request(
        self,
        prompt: str,
        duration: Optional[int],
        ratio: Optional[str],
        mode: str,
        reference_images: Optional[List[Union[bytes, str]]],
        reference_videos: Optional[List[Union[bytes, str]]],
        reference_audios: Optional[List[Union[bytes, str]]],
        safety_identifier: Optional[str],
    ) -> bytes:
        video_name = self.params.model_video_name
        video_key = self.params.effective_video_api_key
        video_base = self.params.effective_video_api_base
        default_duration, default_ratio = self._video_defaults()
        duration_explicit = duration is not None
        duration_value = (
            coerce_video_duration(duration, default_duration, clamp=True)
            if duration_explicit
            else default_duration
        )
        ratio_value = (
            coerce_video_ratio(ratio, default_ratio)
            if ratio is not None
            else default_ratio
        )
        reference_ratio = None
        videos = [item for item in (reference_videos or []) if item]
        for item in videos[:VIDEO_MAX_REFERENCE_VIDEOS]:
            if isinstance(item, str):
                continue
            reference_ratio = await probe_video_aspect_ratio(bytes(item))
            if reference_ratio:
                break
        if reference_ratio:
            if reference_ratio != ratio_value:
                logger.info(
                    "Using reference video aspect ratio %s instead of requested %s",
                    reference_ratio,
                    ratio_value,
                )
            ratio_value = reference_ratio
        mode_value = (mode or "").strip().lower()
        is_modify = mode_value in (
            "modify", "edit", "editing", "change", "alter", "modification"
        ) or mode_value.startswith(("modif", "edit", "chang", "alter"))
        task = "edit" if is_modify else "generate"

        references, video_audio_indices = await self._build_video_reference_entries(
            reference_images, reference_videos, reference_audios, ratio_value
        )
        prompt = self._append_video_audio_keep_lines(prompt, video_audio_indices)
        payload: Dict[str, Any] = {
            "model": video_name,
            "prompt": prompt,
            "duration": duration_value,
            "aspect_ratio": ratio_value,
            "resolution": VIDEO_RESOLUTION,
            "task": task,
        }
        if references:
            payload["input_references"] = references
        if safety_identifier is not None and str(safety_identifier).strip():
            sid = str(safety_identifier).strip()[:64]
            payload["safety_identifier"] = sid
            payload["user"] = sid

        headers = {
            "Authorization": f"Bearer {video_key}",
            "Content-Type": "application/json",
        }
        headers.update(self._openrouter_app_headers(video_base))
        auth_headers = {"Authorization": f"Bearer {video_key}"}
        auth_headers.update(self._openrouter_app_headers(video_base))

        session = await self._get_session()
        submit_url = video_base.rstrip("/") + "/videos"
        debug_payload = json.dumps(
            self._redact_video_debug(payload), indent=2, ensure_ascii=False
        )
        self._log_debug_payload(f"VIDEO REQUEST: {submit_url}", debug_payload)
        async with session.post(
            submit_url, headers=headers, json=payload, allow_redirects=False
        ) as resp:
            resp_text = await resp.text()
            if resp.status not in (200, 201, 202):
                self._log_debug_payload(
                    f"VIDEO RESPONSE ({resp.status}): {submit_url}", resp_text
                )
                raise VideoGenerationError(f"Video generation error {resp.status}: {resp_text}")
            try:
                job = json.loads(resp_text)
            except ValueError as e:
                raise VideoGenerationError(f"Invalid video submit response: {resp_text[:200]}") from e
            self._log_debug_payload(
                f"VIDEO RESPONSE ({resp.status}): {submit_url}",
                json.dumps(self._redact_video_debug(job), indent=2, ensure_ascii=False),
            )

        if not isinstance(job, dict) or job.get("error"):
            raise VideoGenerationError(f"Video submit failed: {job}")
        job_id = job.get("id")
        polling_url = job.get("polling_url")
        if polling_url and str(polling_url).startswith("/"):
            base = urlparse(video_base)
            polling_url = urljoin(f"{base.scheme}://{base.netloc}", str(polling_url))
        elif not polling_url and job_id:
            polling_url = f"{video_base.rstrip('/')}/videos/{job_id}"
        if not job_id or not polling_url:
            raise VideoGenerationError(f"Video submit response missing id/polling_url: {job}")
        if not self._is_valid_video_api_url(str(polling_url), video_base):
            raise VideoGenerationError(f"Refusing unexpected video polling URL: {polling_url}")

        deadline = time.monotonic() + VIDEO_POLL_TIMEOUT_SEC
        poll_data = job
        while True:
            status = str(poll_data.get("status") or "")
            if status == "completed":
                break
            if status in ("failed", "cancelled", "expired"):
                error = poll_data.get("error")
                if isinstance(error, dict):
                    error = error.get("message") or json.dumps(error)
                raise VideoGenerationError(f"Video generation {status}: {error or 'unknown error'}")
            if time.monotonic() >= deadline:
                raise VideoGenerationError(
                    f"Video generation timed out after {VIDEO_POLL_TIMEOUT_SEC}s"
                )
            await asyncio.sleep(VIDEO_POLL_INTERVAL_SEC)
            async with session.get(
                str(polling_url), headers=auth_headers, allow_redirects=False
            ) as poll_resp:
                poll_text = await poll_resp.text()
                if poll_resp.status != 200:
                    self._log_debug_payload(
                        f"VIDEO RESPONSE ({poll_resp.status}): {polling_url}", poll_text
                    )
                    raise VideoGenerationError(
                        f"Video status poll error {poll_resp.status}: {poll_text}"
                    )
                try:
                    poll_data = json.loads(poll_text)
                except ValueError as e:
                    raise VideoGenerationError(
                        f"Invalid video poll response: {poll_text[:200]}"
                    ) from e
                self._log_debug_payload(
                    f"VIDEO RESPONSE ({poll_resp.status}): {polling_url}",
                    json.dumps(self._redact_video_debug(poll_data), indent=2, ensure_ascii=False),
                )

        unsigned_urls = poll_data.get("unsigned_urls")
        content_url = ""
        if isinstance(unsigned_urls, list) and unsigned_urls:
            content_url = str(unsigned_urls[0])
        else:
            content_url = f"{video_base.rstrip('/')}/videos/{job_id}/content"
        if not self._is_valid_video_api_url(content_url, video_base):
            raise VideoGenerationError(f"Refusing unexpected video download URL: {content_url}")

        async with session.get(
            content_url, headers=auth_headers, allow_redirects=False
        ) as video_resp:
            if video_resp.status != 200:
                err_text = await video_resp.text()
                self._log_debug_payload(
                    f"VIDEO RESPONSE ({video_resp.status}): {content_url}", err_text
                )
                raise VideoGenerationError(
                    f"Video download error {video_resp.status}: {err_text}"
                )
            content = await video_resp.read()
        self._log_debug_payload(
            "VIDEO DOWNLOAD", f"<video data received: {len(content)} bytes>"
        )
        if not content:
            raise VideoGenerationError("Video download returned empty content")
        return content

    async def generate_spontaneous_message(
        self,
        system_prompt: str,
        memory_context: str,
        transcript: str,
        timezone_str: str,
    ) -> Optional[str]:
        """Generates an unprompted spontaneous conversational message or poll."""
        current_time_str = self.state.get_current_time_str()
        scheduled_context = self.state.format_scheduled_replies_context()
        prompt = f"""[System Prompt]
{system_prompt}

[Thinking Instruction]
{self._get_thinking_instruction(self.params.model_thinking_level)}

[Instruction]
You are initiating a spontaneous conversation or dropping gossip into the Telegram group chat unprompted.
You may choose between sending an engaging message or creating a group poll (you can also provide an introductory conversational message before the poll):
1. Regular message: Draw upon your persona, memories, group dynamics, or inside jokes. Be witty or gossipy. Output ONLY your message text.
2. Poll: If an interesting debate or group voting topic fits the context, you can output an optional in-character text message introducing the topic, followed by:
<POLL>
Question: Your poll question?
Options:
- Option 1
- Option 2
- Option 3
</POLL>
CRITICAL PROTOCOL RULE: You MUST always keep the exact English field keywords 'Question:' and 'Options:' and tag names '<POLL>' and '</POLL>' verbatim. NEVER translate these keywords into Hungarian or any other language (e.g. NEVER write 'Kérdés:' or 'Opciók:'), even though the question text and options themselves are in the chat language.
Rules: Do not refer to yourself as an AI or mention that this is automated. Speak in character.

[Active Scheduled Reminders & Tasks]
{scheduled_context}

[Current Memory]
{memory_context}

[Recent Conversation Transcript]
{transcript}

[Context Information]
Current Time: {current_time_str}
Timezone: {timezone_str}"""

        model_name = self.params.model_name
        api_key = self.params.model_api_key
        api_base = self.params.model_api_base

        try:
            if self._is_genai_model(model_name, api_base):
                raw_response, p_tokens, c_tokens = await self._call_genai(
                    api_key=api_key,
                    model_name=model_name,
                    contents=[prompt],
                    system_instruction=f"{system_prompt}\n\n[Thinking Instruction]\n{self._get_thinking_instruction(self.params.model_thinking_level)}",
                    thinking_level=self.params.model_thinking_level,
                )
            else:
                messages = [
                    {"role": "system", "content": f"{system_prompt}\n\n[Thinking Instruction]\n{self._get_thinking_instruction(self.params.model_thinking_level)}"},
                    {"role": "user", "content": prompt},
                ]
                raw_response, p_tokens, c_tokens = await self._call_openai_compatible(
                    api_base=api_base,
                    api_key=api_key,
                    model_name=model_name,
                    messages=messages,
                    thinking_level=self.params.model_thinking_level,
                    timeout_sec=CHAT_TIMEOUT_SEC,
                )

            res, _ = strip_decision_tags(raw_response)
            return res if res else None
        except Exception as e:
            logger.error("Error generating spontaneous message: %s", e)
            return None

    async def generate_scheduled_reply_result(
        self,
        system_prompt: str,
        memory_context: str,
        transcript: str,
        scheduled_description: str,
        scheduled_type: str,
        timezone_str: str,
        watch_mode: bool = False,
    ) -> ScheduledReplyResult:
        """Generates a scheduled reply and returns text plus any watch-mode fetch failure."""
        current_time_str = self.state.get_current_time_str()
        scheduled_context = self.state.format_scheduled_replies_context()
        watch_notice = ""
        watch_section = ""
        if watch_mode:
            watch_notice = (
                "\nThis is a conditional watch task. Use the web tools if you need current page "
                "information before deciding; if the condition is not met, stay silent with <NO_REPLY>."
            )
            watch_section = """

[Conditional Watch Mode]
This periodic task is a conditional watch and must be evaluated against current information.
- If the task requires checking a page, request it with `<FETCH_URL:https://...>` in this turn (use the `full` flag if needed); the tool results will be returned to you before your final answer.
- Evaluate the page text against the question/condition in the Task Description.
- If the condition is NOT met or the page does not clearly confirm it, output exactly `<NO_REPLY>`. Nothing will be sent to the group and the schedule stays active.
- If a requested page fetch fails, the bot will notify the group with the error reason and keep the schedule active automatically; you do not need to handle that failure in a reply.
- If the condition is met, write the notification in character for the group. The schedule is deleted automatically after the notification is sent."""

        prompt = f"""[System Prompt]
{system_prompt}

[Thinking Instruction]
{self._get_thinking_instruction(self.params.model_thinking_level)}

[Instruction]
A previously scheduled reminder or check has triggered. Deliver your message, reminder, or conversational contribution to the Telegram group chat based on the task description below.
Speak naturally in character as Pletykas, matching the ongoing tone and language of the group.
Do not mention timers, automation, scheduled jobs, or AI mechanisms. Speak directly and naturally as a group member fulfilling what was promised or checking in.{watch_notice}

[Active Scheduled Reminders & Tasks]
{scheduled_context}

[Current Memory]
{memory_context}

[Recent Conversation Transcript]
{transcript}

[Scheduled Task Execution]
Type: {scheduled_type}
Task Description:
{scheduled_description}
{watch_section}

[Context Information]
Current Time: {current_time_str}
Timezone: {timezone_str}"""

        model_name = self.params.model_name
        api_key = self.params.model_api_key
        api_base = self.params.model_api_base
        system_instruction = f"{system_prompt}\n\n[Thinking Instruction]\n{self._get_thinking_instruction(self.params.model_thinking_level)}"

        async def _dispatch(user_prompt: str) -> Tuple[str, int, int]:
            if self._is_genai_model(model_name, api_base):
                return await self._call_genai(
                    api_key=api_key,
                    model_name=model_name,
                    contents=[user_prompt],
                    system_instruction=system_instruction,
                    thinking_level=self.params.model_thinking_level,
                )
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ]
            return await self._call_openai_compatible(
                api_base=api_base,
                api_key=api_key,
                model_name=model_name,
                messages=messages,
                thinking_level=self.params.model_thinking_level,
                timeout_sec=CHAT_TIMEOUT_SEC,
            )

        try:
            raw_response, p_tokens, c_tokens = await _dispatch(prompt)

            # Web tool round: execute <WEB_SEARCH:...> / <FETCH_URL:...> tags if the model requested tools
            _, tool_queries, tool_urls = self._extract_web_tools(raw_response)
            if tool_queries or tool_urls:
                if watch_mode:
                    tool_results, fetch_failures = await self._run_web_tools_detailed(tool_queries, tool_urls)
                    if fetch_failures:
                        failure_text = "; ".join(
                            f"{url}: {reason}" for url, reason in fetch_failures
                        )
                        logger.warning("Watch page fetch failed: %s", failure_text)
                        return ScheduledReplyResult(text=None, fetch_failure=failure_text)
                else:
                    tool_results = await self._run_web_tools(tool_queries, tool_urls)
                if watch_mode:
                    followup_instruction = (
                        "The tool results above answer your tool request. Evaluate the conditional "
                        "watch against the page results and the Task Description. If the condition is "
                        "met, write your normal in-character notification to the group incorporating "
                        "them. If it is not met or is unclear, output exactly "
                        "<NO_REPLY>. Do NOT output any further <WEB_SEARCH:...> or <FETCH_URL:...> "
                        "tags in this turn."
                    )
                else:
                    followup_instruction = (
                        "The tool results above answer your tool request. "
                        "Now write your normal in-character reply to the group incorporating them. "
                        "Do NOT output any further <WEB_SEARCH:...> or <FETCH_URL:...> tags in this turn."
                    )
                followup_prompt = (
                    f"{prompt}\n\n[Web Tool Results]\n{tool_results}\n\n"
                    f"[Instruction]\n{followup_instruction}"
                )
                raw_response, p_tokens, c_tokens = await _dispatch(followup_prompt)

            res, _ = strip_decision_tags(raw_response)
            res = _WEB_TOOL_TAG_RE.sub("", res).strip()
            return ScheduledReplyResult(text=res if res else None)
        except Exception as e:
            logger.error("Error generating scheduled reply: %s", e)
            return ScheduledReplyResult()

    async def generate_scheduled_reply(
        self,
        system_prompt: str,
        memory_context: str,
        transcript: str,
        scheduled_description: str,
        scheduled_type: str,
        timezone_str: str,
        watch_mode: bool = False,
    ) -> Optional[str]:
        """Generates a scheduled reply message (backward-compatible text-only wrapper)."""
        result = await self.generate_scheduled_reply_result(
            system_prompt=system_prompt,
            memory_context=memory_context,
            transcript=transcript,
            scheduled_description=scheduled_description,
            scheduled_type=scheduled_type,
            timezone_str=timezone_str,
            watch_mode=watch_mode,
        )
        return result.text

    async def curate_memory(
        self,
        current_memories: Dict[str, Any],
        recent_transcript: str,
        deep_memories: Optional[Dict[str, Any]] = None,
        archive_candidates: Optional[Dict[str, Any]] = None,
        archive_age_days: int = 3,
    ) -> Dict[str, Any]:
        """Analyzes recent conversation history to extract long-term facts, group dynamics, and inside jokes.

        `deep_memories` is the deep (archived) store's get_all_memories() dict, shown
        as a read-only reference (None = backward-compatible, section omitted).
        `archive_candidates` is a precomputed {"facts": [...], "dynamics": [...],
        "jokes": [...]} summary of hot entries older than `archive_age_days`; the
        CALLER does the age filtering, this method only renders it, and None/empty
        omits the section. `archive_age_days` <= 0 disables the age-based rule
        (0 disables age candidacy; the archive lists themselves stay available).
        """
        facts_list = current_memories.get("memories", [])
        dynamics_list = current_memories.get("dynamics", [])
        jokes_list = current_memories.get("inside_jokes", [])

        current_summary = {
            "facts": [{"topic": m.get("topic"), "content": m.get("content")} for m in facts_list],
            "dynamics": [{"members": d.get("members"), "relation": d.get("relation")} for d in dynamics_list],
            "inside_jokes": [{"title": j.get("title"), "context": j.get("context")} for j in jokes_list],
        }

        deep_section = ""
        if deep_memories is not None:
            deep_summary = {
                "facts": [{"topic": m.get("topic"), "content": m.get("content")} for m in deep_memories.get("memories", [])],
                "dynamics": [{"members": d.get("members"), "relation": d.get("relation")} for d in deep_memories.get("dynamics", [])],
                "inside_jokes": [{"title": j.get("title"), "context": j.get("context")} for j in deep_memories.get("inside_jokes", [])],
            }
            deep_section = f"\n[Deep Memory Entries (archived, read-only reference)]\n{json.dumps(deep_summary, indent=2, ensure_ascii=False)}\n"

        candidates_section = ""
        if archive_candidates:
            candidates_section = f"\n[Archive Candidates (hot entries older than {archive_age_days} days)]\n{json.dumps(archive_candidates, indent=2, ensure_ascii=False)}\n"

        age_rule = ""
        if archive_age_days > 0:
            age_rule = (
                f"Entries older than {archive_age_days} days SHOULD be moved to the archive "
                f"(facts_to_archive / dynamics_to_archive / jokes_to_archive) unless they are still "
                f"actively referenced in the recent conversation.\n"
            )

        prompt = f"""Review the recent conversation transcript and the current memory entries.
Your task is to update the group's long-term memory with new facts, interpersonal dynamics, and inside jokes.

[Current Memory Entries]
{json.dumps(current_summary, indent=2, ensure_ascii=False)}
{deep_section}{candidates_section}
[Recent Conversation Transcript]
{recent_transcript}

[Instruction]
Extract new knowledge, update outdated facts, and prune obsolete information.
{age_rule}You may also archive entries for other reasons (obsolete or superseded information). When archived information resurfaces and is relevant again, restore it via the promote lists (facts_to_promote / dynamics_to_promote / jokes_to_promote).
NEVER re-add a fact that is already present in deep memory: return it in the corresponding promote list instead.
CRITICAL FORGETTING RULE: If anyone in the conversation asked to forget, retract, delete, or stop remembering any information, you MUST ensure that information is thoroughly discarded (placed in 'facts_to_discard', 'dynamics_to_discard', or 'jokes_to_discard', or updated via 'facts_to_update'). NEVER re-add or retain any information that a user requested to be forgotten or erased!
Output strictly a JSON object with this exact structure:
{{
  "facts_to_add": [{{"topic": "person or subject", "content": "concise permanent fact"}}],
  "facts_to_update": [{{"topic": "existing topic", "content": "updated content"}}],
  "facts_to_discard": ["topic or content of fact to remove"],
  "facts_to_archive": ["topic of active fact to move to the archive"],
  "facts_to_promote": ["topic of archived fact to restore to active memory"],
  "dynamics_to_add": [{{"members": ["Alice", "Bob"], "relation": "relationship summary"}}],
  "dynamics_to_discard": ["members or relationship to remove"],
  "dynamics_to_archive": ["members of dynamic to archive"],
  "dynamics_to_promote": ["members of archived dynamic to restore"],
  "jokes_to_add": [{{"title": "joke title", "context": "lore description"}}],
  "jokes_to_discard": ["title of joke to remove"],
  "jokes_to_archive": ["title of joke to archive"],
  "jokes_to_promote": ["title of archived joke to restore"]
}}
If no changes are warranted in a category, return empty lists.

[Thinking Instruction]
{self._get_thinking_instruction(self.params.model_thinking_level)}"""

        model_name = self.params.model_name
        api_key = self.params.model_api_key
        api_base = self.params.model_api_base
        thinking_level = self.params.model_thinking_level
        raw_response = ""
        p_tokens = 0
        c_tokens = 0

        if self._is_genai_model(model_name, api_base):
            raw_response, p_tokens, c_tokens = await self._call_genai(
                api_key=api_key,
                model_name=model_name,
                contents=[prompt],
                thinking_level=thinking_level,
                max_output_tokens=200_000,
            )
        else:
            messages = [
                {"role": "system", "content": "You are a precise data curation assistant. Output strictly valid JSON."},
                {"role": "user", "content": prompt},
            ]
            # No timeout: large JSON output needs headroom
            raw_response, p_tokens, c_tokens = await self._call_openai_compatible(
                api_base=api_base,
                api_key=api_key,
                model_name=model_name,
                messages=messages,
                thinking_level=thinking_level,
                max_tokens=200_000,
            )


        default_result: Dict[str, Any] = {
            "facts_to_add": [],
            "facts_to_update": [],
            "facts_to_discard": [],
            "facts_to_archive": [],
            "facts_to_promote": [],
            "dynamics_to_add": [],
            "dynamics_to_discard": [],
            "dynamics_to_archive": [],
            "dynamics_to_promote": [],
            "jokes_to_add": [],
            "jokes_to_discard": [],
            "jokes_to_archive": [],
            "jokes_to_promote": [],
        }

        # Safe regex extraction
        json_match = re.search(r"\{[\s\S]*\}", raw_response)
        if not json_match:
            logger.warning("No JSON structure found in memory curation response: %s", raw_response)
            return default_result

        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict):
                for k in default_result:
                    if k not in parsed or not isinstance(parsed[k], list):
                        parsed[k] = []
                return parsed
        except Exception as e:
            logger.error("Failed to parse memory curation JSON: %s (raw: %s)", e, raw_response)

        return default_result

    async def curate_forget(
        self,
        current_memories: Dict[str, Any],
        forget_request_text: str,
        sender_name: str = "",
        recent_transcript: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Analyzes a forget request and determines which facts, dynamics, and jokes should be discarded or updated.

        Returns None when the analysis call or its parsing fails; a parsed spec
        with empty lists is a valid "nothing to forget" result.
        """
        facts_list = current_memories.get("memories", [])
        dynamics_list = current_memories.get("dynamics", [])
        jokes_list = current_memories.get("inside_jokes", [])

        current_summary = {
            "facts": [{"topic": m.get("topic"), "content": m.get("content")} for m in facts_list],
            "dynamics": [{"members": d.get("members"), "relation": d.get("relation")} for d in dynamics_list],
            "inside_jokes": [{"title": j.get("title"), "context": j.get("context")} for j in jokes_list],
        }

        prompt = f"""A user in the group chat requested the bot to forget something.
Your task is to analyze the user's forget request against the current memory entries and determine exactly what must be cleared or updated so that the information is thoroughly removed from memory.

[Current Memory Entries]
{json.dumps(current_summary, indent=2, ensure_ascii=False)}

[Forget Request Message]
From: {sender_name or 'User'}
Message: {forget_request_text}

[Recent Context]
{recent_transcript}

Guidelines:
1. If the user asks to forget all memories ("forget everything", "töröld az összes emléket", "clear all memory"), set "clear_all": true.
2. If an entire fact should be removed, place its topic (or exact content) in "facts_to_discard".
3. If an existing fact contains multiple pieces of information and only one piece was asked to be forgotten, keep the remaining details and put the updated fact in "facts_to_update".
4. If interpersonal dynamics or inside jokes relate to the forgotten information, place them in "dynamics_to_discard" or "jokes_to_discard".
5. Be thorough: resolve personal references (e.g. "my cat" said by "Béla" refers to facts about Béla's cat).
6. If the request does not match anything in current memory, return empty lists.

Output strictly a JSON object with this exact structure:
{{
  "clear_all": false,
  "facts_to_discard": ["topic or fact to remove"],
  "facts_to_update": [{{"topic": "topic name", "content": "remaining content without forgotten detail"}}],
  "dynamics_to_discard": ["member name or relation to remove"],
  "jokes_to_discard": ["title of joke to remove"]
}}

[Thinking Instruction]
{self._get_thinking_instruction(self.params.model_thinking_level)}"""

        model_name = self.params.model_name
        api_key = self.params.model_api_key
        api_base = self.params.model_api_base
        thinking_level = self.params.model_thinking_level
        raw_response = ""

        try:
            if self._is_genai_model(model_name, api_base):
                raw_response, _, _ = await self._call_genai(
                    api_key=api_key,
                    model_name=model_name,
                    contents=[prompt],
                    thinking_level=thinking_level,
                    max_output_tokens=200_000,
                )
            else:
                messages = [
                    {"role": "system", "content": "You are a precise data curation assistant. Output strictly valid JSON."},
                    {"role": "user", "content": prompt},
                ]
                # No timeout: large JSON output needs headroom
                raw_response, _, _ = await self._call_openai_compatible(
                    api_base=api_base,
                    api_key=api_key,
                    model_name=model_name,
                    messages=messages,
                    thinking_level=thinking_level,
                    max_tokens=200_000,
                )
        except Exception as e:
            logger.error("Failed model call in curate_forget: %s", e)
            return None

        json_match = re.search(r"\{[\s\S]*\}", raw_response)
        if not json_match:
            logger.warning("No JSON structure found in curate_forget response: %s", raw_response)
            return None

        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict):
                return {
                    "clear_all": bool(parsed.get("clear_all", False)),
                    "facts_to_discard": list(parsed.get("facts_to_discard", [])) if isinstance(parsed.get("facts_to_discard"), list) else [],
                    "facts_to_update": list(parsed.get("facts_to_update", [])) if isinstance(parsed.get("facts_to_update"), list) else [],
                    "dynamics_to_discard": list(parsed.get("dynamics_to_discard", [])) if isinstance(parsed.get("dynamics_to_discard"), list) else [],
                    "jokes_to_discard": list(parsed.get("jokes_to_discard", [])) if isinstance(parsed.get("jokes_to_discard"), list) else [],
                    "raw_targets": [],
                }
        except Exception as e:
            logger.error("Failed to parse curate_forget JSON: %s (raw: %s)", e, raw_response)

        return None
