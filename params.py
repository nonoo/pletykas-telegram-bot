import argparse
import logging
import os
import sys
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_VIDEO_MODEL_NAME = "meta/muse-video-2"
DEFAULT_VIDEO_API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_VIDEO_DURATION = 6
DEFAULT_VIDEO_RATIO = "16:9"
VIDEO_MIN_DURATION = 4
VIDEO_MAX_DURATION = 30
ALLOWED_VIDEO_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")


def coerce_video_duration(value: Any, default: int = DEFAULT_VIDEO_DURATION, clamp: bool = False) -> int:
    """Returns a whole-second duration in the Muse Video 2 range, or default.

    With clamp=True, out-of-range integers are clamped to the nearest valid bound
    (used for model-requested per-clip overrides such as 3 -> 4 seconds).
    """
    try:
        seconds = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    if VIDEO_MIN_DURATION <= seconds <= VIDEO_MAX_DURATION:
        return seconds
    if clamp:
        return max(VIDEO_MIN_DURATION, min(VIDEO_MAX_DURATION, seconds))
    return default


def coerce_video_ratio(value: Any, default: str = DEFAULT_VIDEO_RATIO) -> str:
    """Returns a supported Muse Video 2 aspect ratio, or default."""
    ratio = str(value or "").strip()
    candidates = (ratio, ratio.replace("/", ":").replace("x", ":").replace("X", ":"))
    for candidate in candidates:
        if candidate in ALLOWED_VIDEO_RATIOS:
            return candidate
    return default


class Params:
    def __init__(self):
        self.bot_token: str = ""
        self.group_chat_id: int = 0
        self.admin_user_ids: List[int] = []
        self.state_file: str = "pletykas-state.json"
        self.chathistory_file: str = "pletykas-chathistory.json"
        self.memhistory_file: str = "pletykas-memhistory.json"
        self.sysprompt_file: str = "pletykas-sysprompt.txt"
        self.sched_file: str = "pletykas-sched.json"
        self.memory_file: str = "pletykas-memory.json"
        self.deepmemory_file: str = "pletykas-deepmemory.json"
        # Primary conversational model
        self.model_name: str = ""
        self.model_api_key: str = ""
        self.model_api_base: str = ""
        self.model_thinking_level: str = ""

        # Image generation / editing model
        self.model_image_name: str = ""
        self.model_image_api_key: str = ""
        self.model_image_api_base: str = ""
        self.model_image_size: str = "1K"
        self.model_image_thinking_level: str = ""

        # Video generation / editing model (OpenRouter Video API by default)
        self.model_video_name: str = DEFAULT_VIDEO_MODEL_NAME
        self.model_video_api_key: str = ""
        self.model_video_api_base: str = DEFAULT_VIDEO_API_BASE
        self.model_video_duration: int = DEFAULT_VIDEO_DURATION
        self.model_video_ratio: str = DEFAULT_VIDEO_RATIO

        # Embedding model for deep-memory retrieval (OpenAI-compatible /embeddings route)
        self.model_embed_name: str = "google/gemini-embedding-2"
        self.model_embed_api_key: str = ""
        self.model_embed_api_base: str = ""
        self.model_embed_dim: int = 0

    @property
    def effective_image_api_key(self) -> str:
        return self.model_image_api_key or self.model_api_key

    @property
    def effective_image_api_base(self) -> str:
        if self.model_image_api_base:
            return self.model_image_api_base
        if self.model_image_name == self.model_name:
            return self.model_api_base
        return ""
    @property
    def effective_image_thinking_level(self) -> str:
        return self.model_image_thinking_level or self.model_thinking_level

    @property
    def effective_video_api_key(self) -> str:
        return self.model_video_api_key or self.model_api_key

    @property
    def effective_video_api_base(self) -> str:
        return self.model_video_api_base or DEFAULT_VIDEO_API_BASE


    # Embeddings fall back to the PRIMARY key/base when unset. For a future
    # OpenRouter switch, set MODEL_EMBED_API_BASE=https://openrouter.ai/api/v1 +
    # MODEL_EMBED_API_KEY=<key>; the model slug stays as-is. Native genai-SDK
    # embedding is out of scope: the embed route is transport-first
    # (OpenAI-compatible /embeddings), not provider-first.
    @property
    def effective_embed_api_key(self) -> str:
        return self.model_embed_api_key or self.model_api_key

    @property
    def effective_embed_api_base(self) -> str:
        return self.model_embed_api_base or self.model_api_base


    def parse(self, args: Optional[List[str]] = None) -> None:
        parser = argparse.ArgumentParser(description="Pletykas Telegram Bot")

        parser.add_argument(
            "--bot-token",
            dest="bot_token",
            default=os.environ.get("BOT_TOKEN", ""),
            help="Telegram Bot Token",
        )
        parser.add_argument(
            "--group-chat-id",
            dest="group_chat_id",
            default=os.environ.get("GROUP_CHAT_ID", "0"),
            help="Authorized Telegram Group Chat ID (e.g. -1001234567890)",
        )
        parser.add_argument(
            "--admin-user-ids",
            dest="admin_user_ids",
            default=os.environ.get("ADMIN_USERIDS", ""),
            help="Comma-separated Telegram user IDs of administrators",
        )
        parser.add_argument(
            "--state-file",
            dest="state_file",
            default=os.environ.get("STATE_FILE", "pletykas-state.json"),
            help="Path to persistent state JSON file",
        )
        parser.add_argument(
            "--chathistory-file",
            "--history-file",
            dest="chathistory_file",
            default=os.environ.get("CHATHISTORY_FILE", os.environ.get("HISTORY_FILE", "pletykas-chathistory.json")),
            help="Path to persistent chat history JSON file",
        )
        parser.add_argument(
            "--memhistory-file",
            dest="memhistory_file",
            default=os.environ.get("MEMHISTORY_FILE", "pletykas-memhistory.json"),
            help="Path to persistent memory history JSON file (for LLM curation)",
        )
        parser.add_argument(
            "--sysprompt-file",
            default=os.environ.get("SYSPROMPT_FILE", os.environ.get("PROMPT_FILE", "pletykas-sysprompt.txt")),
            help="Path to persistent system prompt text file",
        )
        parser.add_argument(
            "--sched-file",
            dest="sched_file",
            default=os.environ.get("SCHED_FILE", "pletykas-sched.json"),
            help="Path to persistent scheduled replies JSON file",
        )
        parser.add_argument(
            "--memory-file",
            dest="memory_file",
            default=os.environ.get("MEMORY_FILE", "pletykas-memory.json"),
            help="Path to dynamic memory JSON file",
        )
        parser.add_argument(
            "--deepmemory-file",
            dest="deepmemory_file",
            default=os.environ.get("DEEPMEMORY_FILE", "pletykas-deepmemory.json"),
            help="Path to deep memory JSON file (cold tier)",
        )

        # Primary model
        parser.add_argument(
            "--model-name",
            dest="model_name",
            default=os.environ.get("MODEL_NAME", ""),
            help="Primary conversational model name",
        )
        parser.add_argument(
            "--model-api-key",
            dest="model_api_key",
            default=os.environ.get("MODEL_API_KEY", os.environ.get("LLM_API_KEY", "")),
            help="API key for primary conversational model",
        )
        parser.add_argument(
            "--model-api-base",
            dest="model_api_base",
            default=os.environ.get("MODEL_API_BASE", ""),
            help="Base URL for primary conversational model API",
        )
        parser.add_argument(
            "--model-thinking-level",
            dest="model_thinking_level",
            default=os.environ.get("MODEL_THINKING_LEVEL", ""),
            help="Thinking level for primary model (e.g. minimal, low, medium, high, 0; empty disables)",
        )

        # Image generation model
        parser.add_argument(
            "--model-image-name",
            dest="model_image_name",
            default=os.environ.get("MODEL_IMAGE_NAME", ""),
            help="Image generation/editing model name",
        )
        parser.add_argument(
            "--model-image-api-key",
            dest="model_image_api_key",
            default=os.environ.get("MODEL_IMAGE_API_KEY", ""),
            help="API key for image model (falls back to primary API key)",
        )
        parser.add_argument(
            "--model-image-api-base",
            dest="model_image_api_base",
            default=os.environ.get("MODEL_IMAGE_API_BASE", ""),
            help="Base URL for image model API",
        )
        parser.add_argument(
            "--model-image-size",
            dest="model_image_size",
            default=os.environ.get("MODEL_IMAGE_SIZE", "1K"),
            help="Image generation output size (default: 1K)",
        )
        parser.add_argument(
            "--model-image-thinking-level",
            dest="model_image_thinking_level",
            default=os.environ.get("MODEL_IMAGE_THINKING_LEVEL", ""),
            help="Thinking level for image model (e.g. minimal, low, medium, high, 0; empty disables)",
        )

        # Video generation model (OpenRouter Video API)
        parser.add_argument(
            "--model-video-name",
            dest="model_video_name",
            default=os.environ.get("MODEL_VIDEO_NAME", DEFAULT_VIDEO_MODEL_NAME),
            help="Video generation/editing model name (default: meta/muse-video-2)",
        )
        parser.add_argument(
            "--model-video-api-key",
            dest="model_video_api_key",
            default=os.environ.get("MODEL_VIDEO_API_KEY", ""),
            help="API key for video model (falls back to primary API key)",
        )
        parser.add_argument(
            "--model-video-api-base",
            dest="model_video_api_base",
            default=os.environ.get("MODEL_VIDEO_API_BASE", DEFAULT_VIDEO_API_BASE),
            help=f"Base URL for video model API (default: {DEFAULT_VIDEO_API_BASE})",
        )
        parser.add_argument(
            "--model-video-duration",
            dest="model_video_duration",
            default=os.environ.get("MODEL_VIDEO_DURATION", str(DEFAULT_VIDEO_DURATION)),
            help="Default video duration in whole seconds (4-30, default: 6)",
        )
        parser.add_argument(
            "--model-video-ratio",
            dest="model_video_ratio",
            default=os.environ.get("MODEL_VIDEO_RATIO", DEFAULT_VIDEO_RATIO),
            help="Default video aspect ratio (default: 16:9)",
        )

        # Embedding model (deep-memory retrieval)
        parser.add_argument(
            "--model-embed-name",
            dest="model_embed_name",
            default=os.environ.get("MODEL_EMBED_NAME", "google/gemini-embedding-2"),
            help="Embedding model name for deep-memory retrieval",
        )
        parser.add_argument(
            "--model-embed-api-key",
            dest="model_embed_api_key",
            default=os.environ.get("MODEL_EMBED_API_KEY", ""),
            help="API key for embedding model (falls back to primary API key)",
        )
        parser.add_argument(
            "--model-embed-api-base",
            dest="model_embed_api_base",
            default=os.environ.get("MODEL_EMBED_API_BASE", ""),
            help="Base URL for embedding model API (falls back to primary API base)",
        )
        parser.add_argument(
            "--model-embed-dim",
            dest="model_embed_dim",
            default=os.environ.get("MODEL_EMBED_DIM", "0"),
            help="Requested embedding dimension (0 = provider default; only sent when positive)",
        )

        parsed_args = parser.parse_args(args)

        self.bot_token = parsed_args.bot_token.strip()
        if not self.bot_token:
            raise ValueError("bot_token must be non-empty (via --bot-token or BOT_TOKEN)")

        try:
            self.group_chat_id = int(parsed_args.group_chat_id)
        except (ValueError, TypeError):
            raise ValueError(f"group_chat_id must be a valid integer: {parsed_args.group_chat_id}")
        if self.group_chat_id == 0:
            raise ValueError("group_chat_id must be non-zero (via --group-chat-id or GROUP_CHAT_ID)")

        self.admin_user_ids = []
        raw_admins = parsed_args.admin_user_ids
        if raw_admins:
            items = [item.strip() for item in str(raw_admins).split(",") if item.strip()]
            for item in items:
                try:
                    self.admin_user_ids.append(int(item))
                except ValueError:
                    raise ValueError(f"invalid user ID in admin_user_ids: {item}")
        if not self.admin_user_ids:
            raise ValueError("admin_user_ids must contain at least one valid user ID (via --admin-user-ids or ADMIN_USERIDS)")

        self.state_file = parsed_args.state_file.strip()
        self.chathistory_file = parsed_args.chathistory_file.strip()
        self.memhistory_file = parsed_args.memhistory_file.strip()
        self.sysprompt_file = parsed_args.sysprompt_file.strip()
        self.sched_file = parsed_args.sched_file.strip()
        self.memory_file = parsed_args.memory_file.strip()
        self.deepmemory_file = parsed_args.deepmemory_file.strip()
        self.model_name = parsed_args.model_name.strip()
        self.model_api_key = parsed_args.model_api_key.strip()
        if not self.model_api_key:
            raise ValueError("model_api_key must be non-empty (via --model-api-key, MODEL_API_KEY, or LLM_API_KEY)")

        self.model_api_base = parsed_args.model_api_base.strip()
        self.model_thinking_level = parsed_args.model_thinking_level.strip()
        self.model_image_name = parsed_args.model_image_name.strip()
        self.model_image_api_key = parsed_args.model_image_api_key.strip()
        self.model_image_api_base = parsed_args.model_image_api_base.strip()
        self.model_image_size = parsed_args.model_image_size.strip()
        self.model_image_thinking_level = parsed_args.model_image_thinking_level.strip()
        self.model_video_name = parsed_args.model_video_name.strip() or DEFAULT_VIDEO_MODEL_NAME
        self.model_video_api_key = parsed_args.model_video_api_key.strip()
        self.model_video_api_base = parsed_args.model_video_api_base.strip()
        self.model_video_duration = coerce_video_duration(parsed_args.model_video_duration)
        self.model_video_ratio = coerce_video_ratio(parsed_args.model_video_ratio)
        self.model_embed_name = parsed_args.model_embed_name.strip()
        self.model_embed_api_key = parsed_args.model_embed_api_key.strip()
        self.model_embed_api_base = parsed_args.model_embed_api_base.strip()
        try:
            self.model_embed_dim = max(0, int(parsed_args.model_embed_dim))
        except (ValueError, TypeError):
            self.model_embed_dim = 0

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admin_user_ids

    def is_group_authorized(self, chat_id: int) -> bool:
        if chat_id == self.group_chat_id:
            return True
        # Support Telegram supergroup/channel IDs where the user configured the ID
        # without the Telegram -100 prefix (e.g. -1941958689 vs -1001941958689)
        s_target = str(abs(self.group_chat_id))
        s_chat = str(abs(chat_id))
        if s_chat.startswith("100") and s_chat[3:] == s_target:
            return True
        return False
    @property
    def history_file(self) -> str:
        return self.chathistory_file

    @history_file.setter
    def history_file(self, val: str) -> None:
        self.chathistory_file = val
