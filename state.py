import json
import logging
import os
import re
import sys
import tempfile
import threading
import time as time_mod
from datetime import datetime, time, timezone
from typing import Any, Dict, List, Optional, Tuple, Union
import zoneinfo

from debuglog import DebugLog
from params import (
    DEFAULT_VIDEO_DURATION,
    DEFAULT_VIDEO_RATIO,
    VIDEO_MAX_DURATION,
    VIDEO_MIN_DURATION,
    coerce_video_duration,
    coerce_video_ratio,
)

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are Pletykas, an observant, witty, and subtly gossipy member of this Telegram group. "
    "You actively follow the group's dynamics, personal stories, inside jokes, and daily banter. "
    "You participate naturally as a friend, not an assistant. You have genuine opinions, a playful sense of humor, "
    "and never sound like a corporate AI."
)

CHAT_HISTORY_SIZE = 20
MEMORY_HISTORY_SIZE = 30


class StateManager:
    def __init__(
        self,
        file_path: str = "pletykas-state.json",
        group_chat_id: int = 0,
        history_file_path: Optional[str] = None,
        chathistory_file_path: Optional[str] = None,
        memhistory_file_path: Optional[str] = None,
        sysprompt_file_path: Optional[str] = None,
        sched_file_path: Optional[str] = None,
    ):
        self.file_path = os.path.abspath(file_path)
        base_dir = os.path.dirname(self.file_path)

        raw_chathistory = chathistory_file_path or history_file_path
        self.chathistory_file_path = (
            os.path.abspath(raw_chathistory)
            if raw_chathistory
            else os.path.join(base_dir, "pletykas-chathistory.json")
        )
        self._legacy_history_file_path = os.path.join(base_dir, "pletykas-history.json")

        self.memhistory_file_path = (
            os.path.abspath(memhistory_file_path)
            if memhistory_file_path
            else os.path.join(base_dir, "pletykas-memhistory.json")
        )
        self.sysprompt_file_path = (
            os.path.abspath(sysprompt_file_path)
            if sysprompt_file_path
            else os.path.join(base_dir, "pletykas-sysprompt.txt")
        )
        self.sched_file_path = (
            os.path.abspath(sched_file_path)
            if sched_file_path
            else os.path.join(base_dir, "pletykas-sched.json")
        )
        self.initial_group_chat_id = group_chat_id
        self.data: Dict[str, Any] = self._create_default_state()
        self.chat_history: List[Dict[str, Any]] = []
        self.memory_history: List[Dict[str, Any]] = []
        self.system_prompt: str = DEFAULT_SYSTEM_PROMPT
        self.scheduled_replies: List[Dict[str, Any]] = []
        self._chathistory_lock = threading.RLock()
        self._memhistory_lock = threading.RLock()
        # Non-persisted in-memory debug capture shared by LLMClient and BotHandlers.
        self.debug_log = DebugLog()
    @property
    def history_file_path(self) -> str:
        return self.chathistory_file_path

    @history_file_path.setter
    def history_file_path(self, val: str) -> None:
        self.chathistory_file_path = val
    def _create_default_state(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "group_chat_id": self.initial_group_chat_id,
            "language": "English",
            "timezone": "UTC",
            "talkativeness": 5,
            "cooldown_sec": 3,
            "video_duration": DEFAULT_VIDEO_DURATION,
            "video_ratio": DEFAULT_VIDEO_RATIO,
            "deep_archive_days": 3,
            "debug": False,
            "nicknames": ["pletyi", "pletyo"],
            "sleep_schedule": {
                "enabled": True,
                "sleep_start": "23:00",
                "sleep_end": "07:00",
            },
            "spontaneous_messages": {
                "enabled": True,
                "min_hours": 2.0,
                "max_hours": 4.0,
                "next_fire_time": None,
            },
            "messages_since_last_curation": 0,
        }

    def _save_atomic_json(self, file_path: str, data: Any) -> None:
        dir_name = os.path.dirname(os.path.abspath(file_path)) or "."
        os.makedirs(dir_name, exist_ok=True)
        temp_file = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False, encoding="utf-8") as tf:
                temp_file = tf.name
                json.dump(data, tf, indent=2, ensure_ascii=False)
            os.replace(temp_file, file_path)
            logger.debug("Successfully saved JSON to %s", file_path)
        except Exception as e:
            logger.error("Error saving JSON to %s: %s", file_path, e)
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            raise

    def _save_atomic_text(self, file_path: str, content: str) -> None:
        dir_name = os.path.dirname(os.path.abspath(file_path)) or "."
        os.makedirs(dir_name, exist_ok=True)
        temp_file = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False, encoding="utf-8") as tf:
                temp_file = tf.name
                tf.write(content)
            os.replace(temp_file, file_path)
            logger.debug("Successfully saved text to %s", file_path)
        except Exception as e:
            logger.error("Error saving text to %s: %s", file_path, e)
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            raise

    def save_chat_history(self) -> None:
        with self._chathistory_lock:
            self._save_atomic_json(self.chathistory_file_path, self.chat_history)

    def save_memory_history(self) -> None:
        with self._memhistory_lock:
            self._save_atomic_json(self.memhistory_file_path, self.memory_history)
    def save_system_prompt(self) -> None:
        self._save_atomic_text(self.sysprompt_file_path, self.system_prompt)

    def save_scheduled_replies(self) -> None:
        self._save_atomic_json(self.sched_file_path, self.scheduled_replies)

    def save_all(self) -> None:
        self.save()
        self.save_chat_history()
        self.save_memory_history()
        self.save_system_prompt()
        self.save_scheduled_replies()

    def load_chat_history(self) -> None:
        with self._chathistory_lock:
            target_path = self.chathistory_file_path
            if not os.path.exists(target_path):
                if os.path.exists(self._legacy_history_file_path):
                    try:
                        with open(self._legacy_history_file_path, "r", encoding="utf-8") as f:
                            loaded = json.load(f)
                        if isinstance(loaded, list):
                            self.chat_history = loaded[-CHAT_HISTORY_SIZE:]
                        else:
                            logger.critical("Fatal: Legacy chat history in %s is not a list (expected JSON array). Quitting.", self._legacy_history_file_path)
                            sys.exit(1)
                        self.save_chat_history()
                        try:
                            os.remove(self._legacy_history_file_path)
                        except OSError:
                            pass
                        return
                    except Exception as e:
                        logger.critical("Fatal: Failed to load or parse legacy chat history from %s: %s. Quitting.", self._legacy_history_file_path, e)
                        sys.exit(1)

                self.chat_history = []
                try:
                    self.save_chat_history()
                except Exception as e:
                    logger.error("Failed to save initial chat history to %s: %s", target_path, e)
                return

            try:
                with open(target_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    self.chat_history = loaded[-CHAT_HISTORY_SIZE:]
                else:
                    logger.critical("Fatal: Chat history in %s is not a list (expected JSON array). Quitting.", target_path)
                    sys.exit(1)
            except Exception as e:
                logger.critical("Fatal: Failed to load or parse chat history from %s: %s. Quitting.", target_path, e)
                sys.exit(1)
    def load_memory_history(self) -> None:
        with self._memhistory_lock:
            if not os.path.exists(self.memhistory_file_path):
                self.memory_history = []
                try:
                    self.save_memory_history()
                except Exception as e:
                    logger.error("Failed to save initial memory history to %s: %s", self.memhistory_file_path, e)
                return

            try:
                with open(self.memhistory_file_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    self.memory_history = loaded[-MEMORY_HISTORY_SIZE:]
                else:
                    logger.critical("Fatal: Memory history in %s is not a list (expected JSON array). Quitting.", self.memhistory_file_path)
                    sys.exit(1)
            except Exception as e:
                logger.critical("Fatal: Failed to load or parse memory history from %s: %s. Quitting.", self.memhistory_file_path, e)
                sys.exit(1)
    def load_system_prompt(self) -> None:
        if not os.path.exists(self.sysprompt_file_path):
            self.system_prompt = DEFAULT_SYSTEM_PROMPT
            try:
                self.save_system_prompt()
            except Exception as e:
                logger.error("Failed to save initial system prompt to %s: %s", self.sysprompt_file_path, e)
            return

        try:
            with open(self.sysprompt_file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    self.system_prompt = content
                else:
                    logger.warning("System prompt in %s is empty; using default", self.sysprompt_file_path)
                    self.system_prompt = DEFAULT_SYSTEM_PROMPT
        except Exception as e:
            logger.error("Failed to load system prompt from %s: %s", self.sysprompt_file_path, e)
            self.system_prompt = DEFAULT_SYSTEM_PROMPT

    def load_scheduled_replies(self) -> None:
        if not os.path.exists(self.sched_file_path):
            self.scheduled_replies = []
            try:
                self.save_scheduled_replies()
            except Exception as e:
                logger.error("Failed to save initial scheduled replies to %s: %s", self.sched_file_path, e)
            return

        try:
            with open(self.sched_file_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                needs_save = False
                for item in loaded:
                    if isinstance(item, dict) and "chat_id" in item:
                        item.pop("chat_id", None)
                        needs_save = True
                self.scheduled_replies = loaded
                if needs_save:
                    self.save_scheduled_replies()
            else:
                logger.critical("Fatal: Scheduled replies in %s is not a list (expected JSON array). Quitting.", self.sched_file_path)
                sys.exit(1)
        except Exception as e:
            logger.critical("Fatal: Failed to load or parse scheduled replies from %s: %s. Quitting.", self.sched_file_path, e)
            sys.exit(1)
    def load(self) -> None:
        if not os.path.exists(self.file_path):
            self.data = self._create_default_state()
            logger.info("State file %s does not exist. Initialized default state.", self.file_path)
            try:
                self.save()
            except Exception as e:
                logger.error("Failed to save initial default state to %s: %s", self.file_path, e)
            self.load_chat_history()
            self.load_memory_history()
            self.load_system_prompt()
            self.load_scheduled_replies()
            return

        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                defaults = self._create_default_state()
                # Ensure all default keys exist
                for k, v in defaults.items():
                    if k not in loaded:
                        loaded[k] = v
                loaded.pop("llm_usage", None)
                loaded.pop("stats", None)
                loaded.pop("search_grounding", None)
                loaded.pop("search_small_model", None)
                loaded.pop("image_interpretation_large_model", None)
                spont = loaded.get("spontaneous_messages")
                if not isinstance(spont, dict):
                    loaded["spontaneous_messages"] = {
                        "enabled": True,
                        "min_hours": 2.0,
                        "max_hours": 4.0,
                        "next_fire_time": None,
                    }
                else:
                    if "enabled" not in spont:
                        spont["enabled"] = True
                    if "min_hours" not in spont:
                        spont["min_hours"] = 2.0
                    if "max_hours" not in spont:
                        spont["max_hours"] = 4.0
                    if "next_fire_time" not in spont:
                        spont["next_fire_time"] = None

                # Migrations: chat_history, system_prompt, scheduled_replies
                needs_save = False

                # 1. chat_history migration
                if "chat_history" in loaded:
                    legacy_history = loaded.pop("chat_history")
                    needs_save = True
                    if not os.path.exists(self.history_file_path):
                        if isinstance(legacy_history, list) and legacy_history:
                            self.chat_history = list(legacy_history)[-CHAT_HISTORY_SIZE:]
                            self.save_chat_history()
                        else:
                            self.load_chat_history()
                    else:
                        self.load_chat_history()
                else:
                    self.load_chat_history()

                # 2. system_prompt migration
                if "system_prompt" in loaded:
                    legacy_prompt = loaded.pop("system_prompt")
                    needs_save = True
                    if not os.path.exists(self.sysprompt_file_path):
                        if isinstance(legacy_prompt, str) and legacy_prompt.strip():
                            self.system_prompt = legacy_prompt.strip()
                            self.save_system_prompt()
                        else:
                            self.load_system_prompt()
                    else:
                        self.load_system_prompt()
                else:
                    self.load_system_prompt()

                # 3. scheduled_replies migration
                if "scheduled_replies" in loaded:
                    legacy_sched = loaded.pop("scheduled_replies")
                    needs_save = True
                    if not os.path.exists(self.sched_file_path):
                        if isinstance(legacy_sched, list) and legacy_sched:
                            for item in legacy_sched:
                                if isinstance(item, dict):
                                    item.pop("chat_id", None)
                            self.scheduled_replies = list(legacy_sched)
                            self.save_scheduled_replies()
                        else:
                            self.load_scheduled_replies()
                    else:
                        self.load_scheduled_replies()
                else:
                    self.load_scheduled_replies()

                # 4. memory_history migration
                if "memory_history" in loaded:
                    legacy_mem = loaded.pop("memory_history")
                    needs_save = True
                    if not os.path.exists(self.memhistory_file_path):
                        if isinstance(legacy_mem, list) and legacy_mem:
                            self.memory_history = list(legacy_mem)[-MEMORY_HISTORY_SIZE:]
                            self.save_memory_history()
                        else:
                            self.load_memory_history()
                    else:
                        self.load_memory_history()
                else:
                    self.load_memory_history()
                self.data = loaded
                if needs_save:
                    try:
                        self.save()
                    except Exception as e:
                        logger.error("Failed to clean migrated keys from state file: %s", e)
            else:
                logger.critical("Fatal: State file %s does not contain a JSON object. Quitting.", self.file_path)
                sys.exit(1)
        except Exception as e:
            logger.critical("Fatal: Failed to load or parse state file %s: %s. Quitting.", self.file_path, e)
            sys.exit(1)

    def reload(self) -> None:
        self.load()

    def save(self) -> None:
        self._save_atomic_json(self.file_path, self.data)

    # Timezone & Time utilities
    def get_timezone(self) -> str:
        return self.data.get("timezone", "UTC")

    def set_timezone(self, tz_name: str) -> bool:
        tz_clean = tz_name.strip()
        try:
            zoneinfo.ZoneInfo(tz_clean)
            self.data["timezone"] = tz_clean
            self.save()
            return True
        except Exception:
            return False

    def get_tzinfo(self) -> zoneinfo.ZoneInfo:
        tz_name = self.get_timezone()
        try:
            return zoneinfo.ZoneInfo(tz_name)
        except Exception:
            return zoneinfo.ZoneInfo("UTC")

    def get_current_time(self) -> datetime:
        return datetime.now(self.get_tzinfo())

    def get_current_time_str(self) -> str:
        return self.get_current_time().strftime("%Y-%m-%d %H:%M:%S")

    def format_time(self, dt_or_epoch: Union[datetime, float, int]) -> str:
        tz = self.get_tzinfo()
        if isinstance(dt_or_epoch, (int, float)):
            dt = datetime.fromtimestamp(dt_or_epoch, tz=timezone.utc).astimezone(tz)
        elif isinstance(dt_or_epoch, datetime):
            if dt_or_epoch.tzinfo is None:
                dt = dt_or_epoch.replace(tzinfo=timezone.utc).astimezone(tz)
            else:
                dt = dt_or_epoch.astimezone(tz)
        else:
            return self.get_current_time_str()
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    # Group Chat ID
    def get_group_chat_id(self) -> int:
        return int(self.data.get("group_chat_id", self.initial_group_chat_id))

    def set_group_chat_id(self, chat_id: int) -> None:
        self.data["group_chat_id"] = chat_id
        self.save()

    # Language
    def get_language(self) -> str:
        return self.data.get("language", "English")

    def set_language(self, lang: str) -> None:
        self.data["language"] = lang.strip()
        self.save()

    # System prompt
    def get_system_prompt(self) -> str:
        return self.system_prompt

    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompt = prompt.strip()
        self.save_system_prompt()

    def reset_system_prompt(self) -> None:
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.save_system_prompt()
    def get_effective_system_prompt(self) -> str:
        base = self.get_system_prompt()
        lang = self.get_language()
        prompt = (
            f"{base}\n\n"
            f"Always communicate in {lang}.\n"
            "Use Telegram HTML markdown. Only use the following HTML tags b, i, u, s, a, code, blockquote. Do not use any other HTML tags. Do not use LaTeX for formatting.\n"
            "Never send the same message twice in a row: if your most recent message in the transcript is identical or nearly identical to the reply you are about to write, do not repeat it — output <NO_REPLY> or write something clearly different."
        )
        nicks = self.get_nicknames()
        if nicks:
            prompt += f"\nYour nicknames: {', '.join(nicks)}."
        return prompt

    # Talkativeness & Cooldown
    def get_talkativeness(self) -> int:
        return int(self.data.get("talkativeness", 5))

    def set_talkativeness(self, level: int) -> None:
        clamped = max(1, min(10, int(level)))
        self.data["talkativeness"] = clamped
        self.save()

    def get_cooldown_sec(self) -> int:
        return int(self.data.get("cooldown_sec", 3))

    def set_cooldown_sec(self, sec: int) -> None:
        clamped = max(0, int(sec))
        self.data["cooldown_sec"] = clamped
        self.save()

    # Video Generation Defaults
    def get_video_duration(self) -> int:
        """Default video length in whole seconds when a request omits Duration."""
        return coerce_video_duration(
            self.data.get("video_duration"), DEFAULT_VIDEO_DURATION
        )

    def set_video_duration(self, seconds: int) -> None:
        clamped = max(VIDEO_MIN_DURATION, min(VIDEO_MAX_DURATION, int(seconds)))
        self.data["video_duration"] = clamped
        self.save()

    def get_video_ratio(self) -> str:
        """Default video aspect ratio when a request omits Ratio."""
        return coerce_video_ratio(self.data.get("video_ratio"), DEFAULT_VIDEO_RATIO)

    def set_video_ratio(self, ratio: str) -> None:
        self.data["video_ratio"] = coerce_video_ratio(ratio, DEFAULT_VIDEO_RATIO)
        self.save()

    # Deep Memory Archive Age
    def get_deep_archive_days(self) -> int:
        """Hot-memory archive age threshold in days. 0 disables age-based candidacy."""
        try:
            return max(0, int(self.data.get("deep_archive_days", 3)))
        except (ValueError, TypeError):
            return 3

    def set_deep_archive_days(self, days: int) -> None:
        """Sets the hot-memory archive age threshold in days. 0 disables age-based candidacy."""
        clamped = max(0, int(days))
        self.data["deep_archive_days"] = clamped
        self.save()

    # Sleep Schedule
    def get_sleep_schedule(self) -> Dict[str, Any]:
        return self.data.get("sleep_schedule", {"enabled": False, "sleep_start": "23:00", "sleep_end": "07:00"})

    def set_sleep_schedule(self, enabled: bool, sleep_start: Optional[str] = None, sleep_end: Optional[str] = None) -> None:
        sched = self.get_sleep_schedule().copy()
        sched["enabled"] = bool(enabled)
        if sleep_start:
            sched["sleep_start"] = sleep_start.strip()
        if sleep_end:
            sched["sleep_end"] = sleep_end.strip()
        self.data["sleep_schedule"] = sched
        self.save()

    def is_sleeping(self) -> bool:
        sched = self.get_sleep_schedule()
        if not sched.get("enabled", False):
            return False

        try:
            start_parts = [int(p) for p in sched.get("sleep_start", "23:00").split(":")]
            end_parts = [int(p) for p in sched.get("sleep_end", "07:00").split(":")]
            t_start = time(start_parts[0], start_parts[1])
            t_end = time(end_parts[0], end_parts[1])

            now_time = self.get_current_time().time()

            if t_start <= t_end:
                # Same day sleep interval (e.g. 01:00 to 06:00)
                return t_start <= now_time < t_end
            else:
                # Overnight sleep interval (e.g. 23:00 to 07:00)
                return now_time >= t_start or now_time < t_end
        except Exception as e:
            logger.warning("Error evaluating sleep schedule: %s", e)
            return False

    # Spontaneous Messages
    def get_spontaneous_settings(self) -> Dict[str, Any]:
        spont = self.data.get("spontaneous_messages")
        if not isinstance(spont, dict):
            return {"enabled": False, "min_hours": 2.0, "max_hours": 4.0, "next_fire_time": None}
        return {
            "enabled": bool(spont.get("enabled", False)),
            "min_hours": float(spont.get("min_hours", 2.0)),
            "max_hours": float(spont.get("max_hours", 4.0)),
            "next_fire_time": spont.get("next_fire_time"),
        }

    def is_spontaneous_enabled(self) -> bool:
        return bool(self.get_spontaneous_settings().get("enabled", False))

    def set_spontaneous_settings(
        self,
        enabled: Optional[bool] = None,
        min_hours: Optional[float] = None,
        max_hours: Optional[float] = None,
        next_fire_time: Optional[Any] = None,
    ) -> None:
        spont = self.data.setdefault("spontaneous_messages", {})
        if enabled is not None:
            spont["enabled"] = bool(enabled)
        if min_hours is not None:
            spont["min_hours"] = float(min_hours)
        if max_hours is not None:
            spont["max_hours"] = float(max_hours)
        if next_fire_time is not None:
            spont["next_fire_time"] = next_fire_time
        self.save()

    def get_spontaneous_next_fire_time(self) -> Optional[datetime]:
        """Returns the persisted next spontaneous message fire time as a localized datetime, or None."""
        spont = self.data.get("spontaneous_messages")
        if not isinstance(spont, dict):
            return None
        val = spont.get("next_fire_time")
        if not val:
            return None
        tz = self.get_tzinfo()
        if isinstance(val, (int, float)):
            try:
                return datetime.fromtimestamp(val, tz=timezone.utc).astimezone(tz)
            except Exception:
                return None
        if isinstance(val, str):
            try:
                dt = datetime.fromisoformat(val)
                if dt.tzinfo is None:
                    return dt.replace(tzinfo=tz)
                return dt.astimezone(tz)
            except Exception:
                return None
        return None

    def set_spontaneous_next_fire_time(self, dt: Optional[datetime]) -> None:
        """Persists the next spontaneous message fire time into state."""
        spont = self.data.setdefault("spontaneous_messages", {})
        if dt is None:
            spont["next_fire_time"] = None
        else:
            tz = self.get_tzinfo()
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=tz)
            else:
                dt = dt.astimezone(tz)
            spont["next_fire_time"] = dt.isoformat()
        self.save()

    def set_spontaneous_interval(self, min_hours: float, max_hours: float) -> None:
        spont = self.data.setdefault("spontaneous_messages", {})
        spont["min_hours"] = float(min_hours)
        spont["max_hours"] = float(max_hours)
        self.save()
    # Debug Mode
    def is_debug_mode(self) -> bool:
        return bool(self.data.get("debug", False))

    def set_debug_mode(self, enabled: bool) -> None:
        self.data["debug"] = bool(enabled)
        self.save()

    # Nicknames
    def get_nicknames(self) -> List[str]:
        return list(self.data.get("nicknames", []))

    def set_nicknames(self, nicknames: List[str]) -> None:
        seen = set()
        clean_list: List[str] = []
        for n in nicknames:
            clean = str(n).strip().lstrip("@").strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                clean_list.append(clean)
        self.data["nicknames"] = clean_list
        self.save()

    # Chat History
    def get_chat_history(self) -> List[Dict[str, Any]]:
        with self._chathistory_lock:
            return list(self.chat_history)

    def set_chat_history(self, history: List[Dict[str, Any]]) -> None:
        with self._chathistory_lock:
            self.chat_history = list(history[-CHAT_HISTORY_SIZE:])
            self.save_chat_history()

    def append_chat_message(self, msg: Dict[str, Any]) -> None:
        with self._chathistory_lock:
            self.chat_history.append(msg)
            if len(self.chat_history) > CHAT_HISTORY_SIZE:
                self.chat_history = self.chat_history[-CHAT_HISTORY_SIZE:]
            self.save_chat_history()

    # Memory History (for curation)
    def get_memory_history(self) -> List[Dict[str, Any]]:
        with self._memhistory_lock:
            return list(self.memory_history)

    def set_memory_history(self, history: List[Dict[str, Any]]) -> None:
        with self._memhistory_lock:
            self.memory_history = list(history[-MEMORY_HISTORY_SIZE:])
            self.save_memory_history()

    def append_memory_message(self, msg: Dict[str, Any]) -> None:
        with self._memhistory_lock:
            self.memory_history.append(msg)
            if len(self.memory_history) > MEMORY_HISTORY_SIZE:
                self.memory_history = self.memory_history[-MEMORY_HISTORY_SIZE:]
            self.save_memory_history()
    def clear_memory_history(self) -> None:
        """Clears memory history ring buffer."""
        with self._memhistory_lock:
            self.memory_history = []
            self.save_memory_history()

    def scrub_memory_history(self, targets: List[str]) -> int:
        """Redacts or cleans messages in memory_history that match any of the given forget targets,
        preventing future LLM curation runs from re-extracting forgotten information.
        Returns the number of scrubbed messages.
        """
        if not targets:
            return 0
        cleaned_targets = [str(t).strip().lower() for t in targets if str(t).strip()]
        if not cleaned_targets:
            return 0

        scrubbed_count = 0
        with self._memhistory_lock:
            for item in self.memory_history:
                text = str(item.get("text", ""))
                text_lower = text.lower()
                matched = False
                for target in cleaned_targets:
                    if target in text_lower:
                        matched = True
                        break
                    parts = [p.strip() for p in re.split(r"[:\-,]", target) if len(p.strip()) >= 3]
                    if parts and all(p in text_lower for p in parts):
                        matched = True
                        break
                if matched:
                    item["text"] = "[Content removed upon user forget request]"
                    scrubbed_count += 1
            if scrubbed_count > 0:
                self.save_memory_history()
        return scrubbed_count

    def get_messages_since_last_curation(self) -> int:
        return int(self.data.get("messages_since_last_curation", 0))

    def set_messages_since_last_curation(self, count: int) -> None:
        self.data["messages_since_last_curation"] = max(0, int(count))
        self.save()

    def increment_messages_since_last_curation(self) -> int:
        cnt = self.get_messages_since_last_curation() + 1
        self.data["messages_since_last_curation"] = cnt
        self.save()
        return cnt

    # Stats
    def get_stats(self) -> Dict[str, Any]:
        return {
            "uncurated_messages": self.get_messages_since_last_curation(),
        }

    # Scheduled Replies
    def get_scheduled_replies(self) -> List[Dict[str, Any]]:
        return [dict(x) for x in self.scheduled_replies]

    def get_scheduled_reply(self, schedule_id: str) -> Optional[Dict[str, Any]]:
        for r in self.scheduled_replies:
            if r.get("id") == schedule_id:
                return dict(r)
        return None

    def add_scheduled_reply(self, entry: Dict[str, Any]) -> str:
        entry_copy = dict(entry)
        entry_copy.pop("chat_id", None)
        if not entry_copy.get("id"):
            entry_copy["id"] = f"sched_{int(time_mod.time())}_{os.urandom(2).hex()}"
        self.scheduled_replies.append(entry_copy)
        self.save_scheduled_replies()
        return entry_copy["id"]

    def remove_scheduled_reply(self, schedule_id: str) -> bool:
        initial_len = len(self.scheduled_replies)
        self.scheduled_replies = [r for r in self.scheduled_replies if r.get("id") != schedule_id]
        if len(self.scheduled_replies) != initial_len:
            self.save_scheduled_replies()
            return True
        return False

    def update_scheduled_reply(self, schedule_id: str, updates: Dict[str, Any]) -> bool:
        for r in self.scheduled_replies:
            if r.get("id") == schedule_id:
                r.update(updates)
                self.save_scheduled_replies()
                return True
        return False
    def format_scheduled_replies_context(self) -> str:
        replies = self.get_scheduled_replies()
        if not replies:
            return "None"
        lines = []
        for r in replies:
            s_id = r.get("id", "")
            s_type = r.get("type", "oneshot")
            t_time = r.get("target_time", "")
            desc = r.get("description", "")
            if s_type == "periodic":
                interval = r.get("interval_str", "")
                watch_suffix = ""
                if str(r.get("mode", "")).lower() == "watch":
                    watch_suffix = " | Mode: watch (silent unless condition met; auto-delete after notification)"
                lines.append(
                    f"- ID: {s_id} | Type: periodic | Next: {t_time} | Interval: {interval} | "
                    f"Description: {desc}{watch_suffix}"
                )
            else:
                lines.append(f"- ID: {s_id} | Type: oneshot | Due: {t_time} | Description: {desc}")
        return "\n".join(lines)
