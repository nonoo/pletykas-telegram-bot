import os
import pytest
from params import Params


def test_params_default_values():
    p = Params()
    assert p.state_file == "pletykas-state.json"
    assert p.chathistory_file == "pletykas-chathistory.json"
    assert p.history_file == "pletykas-chathistory.json"
    assert p.memhistory_file == "pletykas-memhistory.json"
    assert p.sysprompt_file == "pletykas-sysprompt.txt"
    assert p.sched_file == "pletykas-sched.json"
    assert p.memory_file == "pletykas-memory.json"
    assert p.deepmemory_file == "pletykas-deepmemory.json"
    assert p.model_name == ""
    assert p.model_image_name == ""
    assert p.model_image_size == "1K"
    assert p.model_thinking_level == ""
    assert p.effective_image_thinking_level == ""
    assert p.model_embed_name == "google/gemini-embedding-2"
    assert p.model_embed_api_key == ""
    assert p.model_embed_api_base == ""
    assert p.model_embed_dim == 0


def test_params_cli_parsing():
    p = Params()
    p.parse([
        "--bot-token", "test-token-123",
        "--group-chat-id", "-100987654321",
        "--admin-user-ids", "111,222, 333",
        "--model-api-key", "primary-key",
        "--model-name", "deepseek-chat",
        "--model-api-base", "https://api.deepseek.com",
        "--model-image-size", "2K",
        "--model-thinking-level", "minimal",
        "--model-image-thinking-level", "medium",
        "--chathistory-file", "custom-chat.json",
        "--memhistory-file", "custom-mem.json",
        "--sysprompt-file", "custom-prompt.txt",
        "--sched-file", "custom-sched.json",
        "--deepmemory-file", "custom-deep.json",
    ])
    assert p.bot_token == "test-token-123"
    assert p.group_chat_id == -100987654321
    assert p.admin_user_ids == [111, 222, 333]
    assert p.model_api_key == "primary-key"
    assert p.model_image_size == "2K"
    assert p.model_thinking_level == "minimal"
    assert p.effective_image_thinking_level == "medium"
    assert p.is_admin(999) is False
    assert p.is_group_authorized(-100987654321) is True
    assert p.is_group_authorized(-100000000000) is False
    # Matches when configured without -100 prefix
    p.group_chat_id = -1941958689
    assert p.is_group_authorized(-1001941958689) is True
    assert p.is_group_authorized(-100999999999) is False
    assert p.chathistory_file == "custom-chat.json"
    assert p.history_file == "custom-chat.json"
    assert p.memhistory_file == "custom-mem.json"
    assert p.sysprompt_file == "custom-prompt.txt"
    assert p.sched_file == "custom-sched.json"
    assert p.deepmemory_file == "custom-deep.json"


def test_params_env_parsing(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "env-token")
    monkeypatch.setenv("GROUP_CHAT_ID", "-100111222333")
    monkeypatch.setenv("ADMIN_USERIDS", "444,555")
    monkeypatch.setenv("MODEL_API_KEY", "env-key")
    monkeypatch.setenv("MODEL_IMAGE_SIZE", "512x512")
    monkeypatch.setenv("MODEL_THINKING_LEVEL", "high")
    monkeypatch.setenv("CHATHISTORY_FILE", "env-chat.json")
    monkeypatch.setenv("MEMHISTORY_FILE", "env-mem.json")
    monkeypatch.setenv("SYSPROMPT_FILE", "env-prompt.txt")
    monkeypatch.setenv("SCHED_FILE", "env-sched.json")
    monkeypatch.setenv("DEEPMEMORY_FILE", "env-deep.json")
    p = Params()
    p.parse([])
    assert p.bot_token == "env-token"
    assert p.group_chat_id == -100111222333
    assert p.admin_user_ids == [444, 555]
    assert p.model_api_key == "env-key"
    assert p.model_image_size == "512x512"
    assert p.model_thinking_level == "high"
    assert p.effective_image_thinking_level == "high"
    assert p.chathistory_file == "env-chat.json"
    assert p.history_file == "env-chat.json"
    assert p.memhistory_file == "env-mem.json"
    assert p.sysprompt_file == "env-prompt.txt"
    assert p.sched_file == "env-sched.json"
    assert p.deepmemory_file == "env-deep.json"

def test_params_llm_api_key_fallback(monkeypatch):
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "fallback-key")
    monkeypatch.setenv("BOT_TOKEN", "env-token")
    monkeypatch.setenv("GROUP_CHAT_ID", "-100111")
    monkeypatch.setenv("ADMIN_USERIDS", "123")

    p = Params()
    p.parse([])
    assert p.model_api_key == "fallback-key"


def test_params_image_fallback_properties():
    p = Params()
    p.parse([
        "--bot-token", "token",
        "--group-chat-id", "-100",
        "--admin-user-ids", "1",
        "--model-api-key", "main-key",
        "--model-api-base", "https://api.main.com",
        "--model-image-name", "imagen-3.0-generate-002",
    ])
    assert p.effective_image_api_key == "main-key"
    assert p.effective_image_api_base == ""

    # When explicit keys given
    p.parse([
        "--bot-token", "token",
        "--group-chat-id", "-100",
        "--admin-user-ids", "1",
        "--model-api-key", "main-key",
        "--model-image-api-key", "img-key",
        "--model-image-api-base", "https://api.img.com",
    ])
    assert p.effective_image_api_key == "img-key"
    assert p.effective_image_api_base == "https://api.img.com"


def test_params_embed_options(monkeypatch):
    # CLI overrides
    p = Params()
    p.parse([
        "--bot-token", "t",
        "--group-chat-id", "-100",
        "--admin-user-ids", "1",
        "--model-api-key", "k",
        "--model-embed-name", "custom/embed-model",
        "--model-embed-api-key", "embed-key",
        "--model-embed-api-base", "https://embed.api",
        "--model-embed-dim", "768",
    ])
    assert p.model_embed_name == "custom/embed-model"
    assert p.model_embed_api_key == "embed-key"
    assert p.model_embed_api_base == "https://embed.api"
    assert p.model_embed_dim == 768

    # Env overrides
    monkeypatch.setenv("MODEL_EMBED_NAME", "env/embed")
    monkeypatch.setenv("MODEL_EMBED_API_KEY", "env-embed-key")
    monkeypatch.setenv("MODEL_EMBED_API_BASE", "https://env.embed")
    monkeypatch.setenv("MODEL_EMBED_DIM", "256")
    p2 = Params()
    p2.parse(["--bot-token", "t", "--group-chat-id", "-100", "--admin-user-ids", "1", "--model-api-key", "k"])
    assert p2.model_embed_name == "env/embed"
    assert p2.model_embed_api_key == "env-embed-key"
    assert p2.model_embed_api_base == "https://env.embed"
    assert p2.model_embed_dim == 256

    # Garbage or negative dim falls back to 0
    for bad in ("abc", "-5"):
        p3 = Params()
        p3.parse(["--bot-token", "t", "--group-chat-id", "-100", "--admin-user-ids", "1",
                  "--model-api-key", "k", "--model-embed-dim", bad])
        assert p3.model_embed_dim == 0


def test_params_embed_fallback_properties():
    # Unset embed key/base => primary fallback
    p = Params()
    p.parse([
        "--bot-token", "token",
        "--group-chat-id", "-100",
        "--admin-user-ids", "1",
        "--model-api-key", "main-key",
        "--model-api-base", "https://api.main.com",
    ])
    assert p.effective_embed_api_key == "main-key"
    assert p.effective_embed_api_base == "https://api.main.com"

    # Explicit embed key/base win
    p.parse([
        "--bot-token", "token",
        "--group-chat-id", "-100",
        "--admin-user-ids", "1",
        "--model-api-key", "main-key",
        "--model-api-base", "https://api.main.com",
        "--model-embed-api-key", "embed-key",
        "--model-embed-api-base", "https://embed.api",
    ])
    assert p.effective_embed_api_key == "embed-key"
    assert p.effective_embed_api_base == "https://embed.api"


def test_params_validation_errors():
    p = Params()
    # Missing token
    with pytest.raises(ValueError, match="bot_token must be non-empty"):
        p.parse(["--group-chat-id", "-100", "--admin-user-ids", "1", "--model-api-key", "k"])

    # Zero group chat ID
    with pytest.raises(ValueError, match="group_chat_id must be non-zero"):
        p.parse(["--bot-token", "t", "--group-chat-id", "0", "--admin-user-ids", "1", "--model-api-key", "k"])

    # Missing admin IDs
    with pytest.raises(ValueError, match="admin_user_ids must contain at least one valid user ID"):
        p.parse(["--bot-token", "t", "--group-chat-id", "-100", "--admin-user-ids", "", "--model-api-key", "k"])

    # Missing API key
    with pytest.raises(ValueError, match="model_api_key must be non-empty"):
        p.parse(["--bot-token", "t", "--group-chat-id", "-100", "--admin-user-ids", "1", "--model-api-key", ""])


def test_params_video_defaults_and_fallbacks():
    p = Params()
    assert p.model_video_name == "meta/muse-video-2"
    assert p.model_video_api_key == ""
    assert p.model_video_api_base == "https://openrouter.ai/api/v1"
    assert p.model_video_duration == 6
    assert p.model_video_ratio == "16:9"
    p.model_api_key = "main-key"
    assert p.effective_video_api_key == "main-key"
    assert p.effective_video_api_base == "https://openrouter.ai/api/v1"
    p.model_video_api_key = "video-key"
    p.model_video_api_base = ""
    assert p.effective_video_api_key == "video-key"
    assert p.effective_video_api_base == "https://openrouter.ai/api/v1"


def test_params_video_cli_env_options(monkeypatch):
    p = Params()
    p.parse([
        "--bot-token", "t",
        "--group-chat-id", "-100",
        "--admin-user-ids", "1",
        "--model-api-key", "main-key",
        "--model-video-name", "custom/video-model",
        "--model-video-api-key", "video-key",
        "--model-video-api-base", "https://video.api/v1",
        "--model-video-duration", "12",
        "--model-video-ratio", "9:16",
    ])
    assert p.model_video_name == "custom/video-model"
    assert p.effective_video_api_key == "video-key"
    assert p.effective_video_api_base == "https://video.api/v1"
    assert p.model_video_duration == 12
    assert p.model_video_ratio == "9:16"

    # Out-of-range duration / unknown ratio fall back to defaults.
    p.parse([
        "--bot-token", "t",
        "--group-chat-id", "-100",
        "--admin-user-ids", "1",
        "--model-api-key", "main-key",
        "--model-video-duration", "99",
        "--model-video-ratio", "7:5",
    ])
    assert p.model_video_duration == 6
    assert p.model_video_ratio == "16:9"

    monkeypatch.setenv("MODEL_VIDEO_NAME", "env/video")
    monkeypatch.setenv("MODEL_VIDEO_API_KEY", "env-video-key")
    monkeypatch.setenv("MODEL_VIDEO_API_BASE", "https://env.video/v1")
    monkeypatch.setenv("MODEL_VIDEO_DURATION", "8")
    monkeypatch.setenv("MODEL_VIDEO_RATIO", "1:1")
    p2 = Params()
    p2.parse(["--bot-token", "t", "--group-chat-id", "-100", "--admin-user-ids", "1", "--model-api-key", "k"])
    assert p2.model_video_name == "env/video"
    assert p2.model_video_api_key == "env-video-key"
    assert p2.effective_video_api_key == "env-video-key"
    assert p2.effective_video_api_base == "https://env.video/v1"
    assert p2.model_video_duration == 8
    assert p2.model_video_ratio == "1:1"
