import asyncio
import base64
import io
import json
from unittest.mock import AsyncMock, MagicMock, patch
from PIL import Image
import pytest

from llm import (
    LLMClient,
    ImageSafetyBlockedError,
    VideoGenerationError,
    VideoSafetyBlockedError,
    compress_image,
    infer_video_ratio_from_text,
    normalize_video_for_meta_with_audio_info,
    probe_video_aspect_ratio,
    sanitize_reply_text,
    select_video_aspect_ratio,
)
from params import Params
from state import StateManager

@pytest.fixture(autouse=True)
def isolate_test_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

def test_compress_image():
    # Create large 2000x1500 test image in memory
    img = Image.new("RGB", (2000, 1500), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    compressed = compress_image(raw_bytes, max_dim=1280, quality=85)
    with Image.open(io.BytesIO(compressed)) as out_img:
        assert out_img.format == "JPEG"
        assert max(out_img.size) <= 1280

def test_llm_client_initialization_and_genai_caching():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)
    assert hasattr(client, "_genai_clients")
    assert isinstance(client._genai_clients, dict)

    with patch("google.genai.Client") as mock_client_cls:
        mock_instance = MagicMock()
        mock_client_cls.return_value = mock_instance
        c1 = client._get_genai_client("test-api-key")
        assert c1 == mock_instance
        assert "test-api-key" in client._genai_clients
        # Second call returns cached instance
        c2 = client._get_genai_client("test-api-key")
        assert c2 == mock_instance
        # google-genai >= 3.0 defaults to v1; beta-only fields (interactions
        # response_modalities, thinking_level) require v1beta.
        _, kwargs = mock_client_cls.call_args
        assert kwargs["api_key"] == "test-api-key"
        assert kwargs["http_options"].api_version == "v1beta"

def test_thinking_level_instruction_and_config():
    from google.genai import types
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # Default (empty) -> instruct model not to think and set budget 0
    inst_empty = client._get_thinking_instruction("")
    assert "Do not think" in inst_empty
    cfg_empty = client._build_thinking_config("")
    assert cfg_empty.thinking_budget == 0

    # "off" / "none" / "0" / "disabled"
    assert "Do not think" in client._get_thinking_instruction("off")
    assert client._build_thinking_config("disabled").thinking_budget == 0

    # Numeric budget
    assert client._build_thinking_config("2048").thinking_budget == 2048

    # Named level
    inst_med = client._get_thinking_instruction("medium")
    assert "medium level" in inst_med
    cfg_med = client._build_thinking_config("medium")
    assert cfg_med.thinking_level == types.ThinkingLevel.MEDIUM

@pytest.mark.asyncio
async def test_openai_compatible_thinking_payload():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    async def fake_post(url, headers=None, json=None):
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.text = AsyncMock(return_value='{"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}')
        return mock_resp

    session = MagicMock()
    session.post = MagicMock(side_effect=lambda url, headers=None, json=None: AsyncMock(
        __aenter__=AsyncMock(return_value=MagicMock(
            status=200,
            text=AsyncMock(return_value='{"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}')
        )),
        __aexit__=AsyncMock()
    ))

    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        # 1. Empty thinking level -> reasoning_effort: "none"
        await client._call_openai_compatible("https://api.test", "key", "model", [{"role": "user", "content": "hi"}], thinking_level="")
        payload = session.post.call_args.kwargs["json"]
        assert payload.get("reasoning_effort") == "none"

        # 2. "off" -> reasoning_effort: "none"
        await client._call_openai_compatible("https://api.test", "key", "model", [{"role": "user", "content": "hi"}], thinking_level="off")
        payload = session.post.call_args.kwargs["json"]
        assert payload.get("reasoning_effort") == "none"

        # 3. "medium" -> reasoning_effort: "medium"
        await client._call_openai_compatible("https://api.test", "key", "model", [{"role": "user", "content": "hi"}], thinking_level="medium")
        payload = session.post.call_args.kwargs["json"]
        assert payload.get("reasoning_effort") == "medium"

        # 4. Digits "1024" -> thinking: {type: enabled, budget_tokens: 1024}
        await client._call_openai_compatible("https://api.test", "key", "model", [{"role": "user", "content": "hi"}], thinking_level="1024")
        payload = session.post.call_args.kwargs["json"]
        assert payload.get("thinking") == {"type": "enabled", "budget_tokens": 1024}


@pytest.mark.asyncio
async def test_generate_image_openai_route_generates_and_edits():
    p = Params()
    p.model_image_name = "openai/gpt-image-1"
    p.model_image_api_base = "https://api.test/v1"
    p.model_image_api_key = "img-key"
    client = LLMClient(p, StateManager("test.json"))

    # No source image -> fresh generation via /images/generations
    gen_body = json.dumps({"data": [{"b64_json": base64.b64encode(b"gen-bytes").decode()}]})
    session = _fake_session(lambda url, **kw: _embedding_resp(200, gen_body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        assert await client.generate_image("a cat") == b"gen-bytes"
    assert [call.args[0] for call in session.post.call_args_list] == ["https://api.test/v1/images/generations"]

    # Source image -> single edit request via /images/edits, no follow-up generation
    edit_resp = MagicMock(
        status=200,
        json=AsyncMock(return_value={"data": [{"b64_json": base64.b64encode(b"edited-bytes").decode()}]}),
    )
    session = _fake_session(lambda url, **kw: edit_resp)
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        assert await client.generate_image("a cat", base_image_bytes=b"src") == b"edited-bytes"
    assert [call.args[0] for call in session.post.call_args_list] == ["https://api.test/v1/images/edits"]


@pytest.mark.asyncio
async def test_openrouter_app_attribution_headers():
    chat_body = json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    client = LLMClient(Params(), StateManager("test.json"))

    # Chat completions on an OpenRouter base carry app attribution alongside auth
    session = _fake_session(lambda url, **kw: _embedding_resp(200, chat_body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        await client._call_openai_compatible("https://openrouter.ai/api/v1", "key", "model", [{"role": "user", "content": "hi"}])
    headers = session.post.call_args.kwargs["headers"]
    assert headers["HTTP-Referer"] == "https://github.com/nonoo/pletykas-telegram-bot/"
    assert headers["X-OpenRouter-Title"] == "Pletykas"
    assert headers["Authorization"] == "Bearer key"

    # Other providers never receive attribution headers
    session = _fake_session(lambda url, **kw: _embedding_resp(200, chat_body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        await client._call_openai_compatible("https://api.test", "key", "model", [{"role": "user", "content": "hi"}])
    headers = session.post.call_args.kwargs["headers"]
    assert "HTTP-Referer" not in headers
    assert "X-OpenRouter-Title" not in headers

    # Embeddings on an OpenRouter base carry app attribution
    embed_client = _embed_client(api_base="https://openrouter.ai/api/v1")
    session = _fake_session(lambda url, **kw: _embedding_resp(200, json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]})))
    with patch.object(embed_client, "_get_session", AsyncMock(return_value=session)):
        await embed_client.embed_texts(["x"])
    headers = session.post.call_args.kwargs["headers"]
    assert headers["HTTP-Referer"] == "https://github.com/nonoo/pletykas-telegram-bot/"
    assert headers["X-OpenRouter-Title"] == "Pletykas"

    # Image generation on an OpenRouter base carries app attribution
    p_img = Params()
    p_img.model_image_name = "openai/gpt-image-1"
    p_img.model_image_api_base = "https://openrouter.ai/api/v1"
    p_img.model_image_api_key = "img-key"
    img_client = LLMClient(p_img, StateManager("test.json"))
    img_body = json.dumps({"data": [{"b64_json": base64.b64encode(b"img-bytes").decode()}]})
    session = _fake_session(lambda url, **kw: _embedding_resp(200, img_body))
    with patch.object(img_client, "_get_session", AsyncMock(return_value=session)):
        assert await img_client.generate_image("a cat") == b"img-bytes"
    assert session.post.call_args.args[0] == "https://openrouter.ai/api/v1/images/generations"
    headers = session.post.call_args.kwargs["headers"]
    assert headers["HTTP-Referer"] == "https://github.com/nonoo/pletykas-telegram-bot/"
    assert headers["X-OpenRouter-Title"] == "Pletykas"


def test_cache_session_key_stable_per_group():
    p = Params()
    p.group_chat_id = -1001941958689
    client = LLMClient(p, StateManager("test.json"))
    assert client._cache_session_key() == "pletykas-1001941958689"

    p.group_chat_id = 42
    assert client._cache_session_key() == "pletykas-42"
    assert len(client._cache_session_key()) <= 64


@pytest.mark.asyncio
async def test_openai_compatible_sends_prompt_cache_key_and_session_header():
    p = Params()
    p.group_chat_id = -1001941958689
    p.model_embed_api_base = "https://api.test/v1"
    p.model_embed_api_key = "embed-key"
    client = LLMClient(p, StateManager("test.json"))
    chat_body = json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    for api_base in ("https://openrouter.ai/api/v1", "https://api.test/v1"):
        session = _fake_session(lambda url, **kw: _embedding_resp(200, chat_body))
        with patch.object(client, "_get_session", AsyncMock(return_value=session)):
            await client._call_openai_compatible(api_base, "key", "model", [{"role": "user", "content": "hi"}])
        payload = session.post.call_args.kwargs["json"]
        headers = session.post.call_args.kwargs["headers"]
        assert payload["prompt_cache_key"] == "pletykas-1001941958689"
        assert headers["x-session-id"] == "pletykas-1001941958689"

    # Embeddings and OpenAI-compatible image requests mirror the session header.
    embed_session = _fake_session(lambda url, **kw: _embedding_resp(200, json.dumps({"data": [{"index": 0, "embedding": [1.0]}]})))
    with patch.object(client, "_get_session", AsyncMock(return_value=embed_session)):
        await client.embed_texts(["x"])
    assert embed_session.post.call_args.kwargs["headers"]["x-session-id"] == "pletykas-1001941958689"

    p_img = Params()
    p_img.group_chat_id = -1001941958689
    p_img.model_image_name = "openai/gpt-image-1"
    p_img.model_image_api_base = "https://openrouter.ai/api/v1"
    p_img.model_image_api_key = "img-key"
    img_client = LLMClient(p_img, StateManager("test.json"))
    img_body = json.dumps({"data": [{"b64_json": base64.b64encode(b"img-bytes").decode()}]})
    img_session = _fake_session(lambda url, **kw: _embedding_resp(200, img_body))
    with patch.object(img_client, "_get_session", AsyncMock(return_value=img_session)):
        await img_client.generate_image("a cat")
    assert img_session.post.call_args.kwargs["headers"]["x-session-id"] == "pletykas-1001941958689"


@pytest.mark.asyncio
async def test_openai_compatible_400_retries_without_prompt_cache_key():
    p = Params()
    p.group_chat_id = 777
    client = LLMClient(p, StateManager("test.json"))
    chat_body = json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    calls = []

    def post_impl(url, **kw):
        calls.append(json.loads(json.dumps(kw["json"])))
        if len(calls) == 1:
            return _embedding_resp(400, '{"error":{"message":"Unrecognized request argument supplied: prompt_cache_key"}}')
        return _embedding_resp(200, chat_body)

    session = _fake_session(post_impl)
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        text, _, _ = await client._call_openai_compatible("https://api.test/v1", "key", "model", [{"role": "user", "content": "hi"}])

    assert text == "ok"
    assert len(calls) == 2
    assert calls[0]["prompt_cache_key"] == "pletykas-777"
    assert "prompt_cache_key" not in calls[1]


def test_evaluation_prompt_prefix_is_stable_across_turns():
    p = Params()
    client = LLMClient(p, StateManager("test.json"))
    static = client._build_static_instructions()
    direct = client._build_trigger_instruction(True, 5)
    passive = client._build_trigger_instruction(False, 5)

    prompt1 = client._build_user_content_prompt("mem1", "[ID: 1] hi", static, direct)
    prompt2 = client._build_user_content_prompt("mem2", "[ID: 2] yo", static, passive)
    image_prompt = client._build_image_evaluation_prompt("mem1", "[ID: 1] hi", "caption", static, direct)

    assert prompt1.startswith(static)
    assert prompt2.startswith(static)
    assert image_prompt.startswith(static)
    assert prompt1.index("[Active Scheduled Reminders & Tasks]") < prompt1.index("[Current Memory]")
    assert prompt1.index("[Current Memory]") < prompt1.index("[Recent Conversation Transcript]")
    assert prompt1.index("[Recent Conversation Transcript]") < prompt1.index("[Context Information]")
    assert prompt1.index("[Context Information]") < prompt1.index("[Instruction]")
    assert prompt1.endswith(direct)
    assert prompt2.endswith(passive)
    assert image_prompt.index("[Photo Caption from User]") < image_prompt.index("[Context Information]")
    assert image_prompt.index("[Context Information]") < image_prompt.index("[Instruction]")
    assert image_prompt.endswith(direct)


def test_extract_reaction():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # Simple emoji reaction
    text1, r1 = client._extract_reaction("That was amazing! <REACTION:🔥>")
    assert text1 == "That was amazing!"
    assert r1 == ("🔥", None)

    # Reaction with target message ID
    text2, r2 = client._extract_reaction("Hilarious! <REACTION:😂:1045> Good one!")
    assert text2 == "Hilarious!  Good one!"
    assert r2 == ("😂", 1045)

    # No reaction
    text3, r3 = client._extract_reaction("Just plain chat text.")
    assert text3 == "Just plain chat text."
    assert r3 is None


def test_extract_generate_image():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    text = """Check this out!
<GENERATE_IMAGE>
Prompt: A neon cyberpunk kitten in Tokyo
Caption: Look what I found!
Status: Drawing the cyber kitten, one moment!
Source: 1042
Mode: modify
</GENERATE_IMAGE>
Hope you like it!"""

    cleaned, spec = client._extract_generate_image(text)
    assert "Check this out!" in cleaned
    assert "Hope you like it!" in cleaned
    assert "<GENERATE_IMAGE>" not in cleaned
    assert spec is not None
    assert spec["prompt"] == "A neon cyberpunk kitten in Tokyo"
    assert spec["caption"] == "Look what I found!"
    assert spec["status"] == "Drawing the cyber kitten, one moment!"
    assert spec["source"] == "1042"
    assert spec["mode"] == "modify"


def test_extract_image_description():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    text = """Nice photo!
<IMAGE_DESCRIPTION>
A golden retriever sitting on grass under a sunny blue sky.
</IMAGE_DESCRIPTION>
He looks so happy!"""

    cleaned, desc = client._extract_image_description(text)
    assert "Nice photo!" in cleaned
    assert "He looks so happy!" in cleaned
    assert "<IMAGE_DESCRIPTION>" not in cleaned
    assert desc == "A golden retriever sitting on grass under a sunny blue sky."


def test_extract_image_description_tolerates_model_drift():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # Missing closing tag: everything after the opening tag counts as the description
    cleaned, desc = client._extract_image_description(
        "<NO_REPLY>\n\n<IMAGE_DESCRIPTION>\nA vintage Alcatel phone on a white background."
    )
    assert cleaned == "<NO_REPLY>"
    assert desc == "A vintage Alcatel phone on a white background."

    # Lowercase closing tag
    cleaned, desc = client._extract_image_description("<IMAGE_DESCRIPTION>\nA cat</image_description>\nSzia!")
    assert cleaned == "Szia!"
    assert desc == "A cat"

    # Stray whitespace inside the tags
    cleaned, desc = client._extract_image_description("<IMAGE_DESCRIPTION >\nA dog\n</IMAGE_DESCRIPTION >")
    assert cleaned == ""
    assert desc == "A dog"

    # Production case: documented English block plus a translated duplicate wrapped as <IMAGE:...>
    cleaned, desc = client._extract_image_description(
        "<IMAGE_DESCRIPTION>\nA white airliner nose with peeled paint.\n</IMAGE_DESCRIPTION>\n"
        '<IMAGE:Fotó egy repülőgép orr-részéről.</IMAGE>'
    )
    assert cleaned == ""
    assert desc == "A white airliner nose with peeled paint."

    # Tag-name drift only: the drifted block still counts as the description
    cleaned, desc = client._extract_image_description("<IMAGE:Fotó egy repülőgép></IMAGE>")
    assert cleaned == ""
    assert desc == "Fotó egy repülőgép"

    cleaned, desc = client._extract_image_description("<IMAGE>\nA red bicycle\n</IMAGE>")
    assert cleaned == ""
    assert desc == "A red bicycle"


def test_sanitize_reply_text_strips_leftover_protocol_markup():
    assert sanitize_reply_text("<NO_REPLY>") == ""
    assert sanitize_reply_text("<NO_REPLY>\n\n<IMAGE_DESCRIPTION>\nA phone\n</IMAGE_DESCRIPTION>") == ""
    assert sanitize_reply_text("<NO_REPLY>\n\n<IMAGE_DESCRIPTION>\nA phone") == ""
    assert sanitize_reply_text("<NO_REPLY>\nSzia, mi van?") == "Szia, mi van?"
    assert sanitize_reply_text("<REACTION:🔥>\nSzia!") == "Szia!"
    assert sanitize_reply_text("<WEB_SEARCH:weather budapest>") == ""
    assert sanitize_reply_text("<FETCH_URL:https://example.com/page full>") == ""
    assert sanitize_reply_text("Szia! <FETCH_URL:https://example.com/page full>") == "Szia!"
    assert sanitize_reply_text("<FETCH_IMAGE:68839>") == ""
    assert sanitize_reply_text("Szia! <FETCH_IMAGE:68839, 68823>") == "Szia!"
    assert sanitize_reply_text("<GENERATE_IMAGE>\nPrompt: x\nCaption: y\n</GENERATE_IMAGE>") == ""
    assert sanitize_reply_text("Szia! <SCHEDULE:cancel:sched_1>") == "Szia!"
    assert sanitize_reply_text(
        "Szia!\n<SCHEDULE:reschedule:sched_1>\nTime: +1 day\n</SCHEDULE:reschedule:sched_1>"
    ) == "Szia!"
    # Drifted description tags must never reach the group as visible text either
    assert sanitize_reply_text('<IMAGE:Fotó egy repülőgép orr-részéről></IMAGE>') == ""
    assert sanitize_reply_text("<IMAGE>a red bicycle</IMAGE> Szia!") == "Szia!"
    assert sanitize_reply_text("Szia!\n<IMAGE:leírás>") == "Szia!"
    assert sanitize_reply_text("<IMAGE_DESCRIPTION: leírás>") == ""
    assert sanitize_reply_text("Szia! <IMAGE-DESCRIPTION>") == "Szia!"
    # Plain comparisons are not protocol markup
    assert sanitize_reply_text("Ha x < y, akkor kisebb.") == "Ha x < y, akkor kisebb."
    # Transcript annotations keep their text but lose the marker
    assert sanitize_reply_text("[Generated Image: A portrait of a couple] Szia!") == "Szia!"
    assert sanitize_reply_text("[Photo: two guys on a plane] De jó kép!") == "De jó kép!"
    # <POLL> and <FORGET> blocks are dispatched as actions, so they must survive sanitization
    poll = "<POLL>\nQuestion: Kávé vagy tea?\nOptions:\n- Kávé\n- Tea\n</POLL>"
    assert "<POLL>" in sanitize_reply_text(poll)


def test_sanitize_reply_text_strips_model_tool_call_markup():
    """Production case: DeepSeek emitted DSML tool-call tokens as plain content and the block was
    dispatched to the group verbatim. A reply consisting only of such a block is not a message."""
    dsml = (
        "<｜｜DSML｜｜tool_calls>\n"
        '<｜｜｜DSML｜｜｜invoke name="Bash">\n'
        '<｜｜｜｜DSML｜｜｜parameter name="command" string="true">echo "placeholder"</｜｜｜｜parameter>\n'
        "</｜｜｜｜invoke>\n"
        "</｜｜｜｜/｜｜DSML｜｜tool_calls>"
    )
    assert sanitize_reply_text(dsml) == ""
    assert sanitize_reply_text(f"Szia! {dsml}") == "Szia!"
    # Missing closing tag swallows the rest, mirroring a malformed <GENERATE_IMAGE> block
    assert sanitize_reply_text("<｜tool▁calls｜>\n<｜｜tool▁calls｜>") == ""
    # Stray tokens outside a matched block
    assert sanitize_reply_text("Hello <｜｜｜｜invoke> world") == "Hello  world"
    # Ordinary text with pipes/comparisons is untouched
    assert sanitize_reply_text("a <| b | c") == "a <| b | c"


def test_extract_generate_image_annotation_dialect():
    """The bot's own history note was imitated as a reply; it must become a real image request."""
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    caption = "Tessék, Nonoo, itt vannak a szüleim. 😏 Ennél többet nem adok ki."
    reply = (
        "[Generated Image: A portrait of a middle-aged couple, warmly lit living room, "
        f"candid family portrait style.] {caption}"
    )
    cleaned, spec = client._extract_generate_image(reply)
    assert cleaned == ""
    assert spec is not None
    assert spec["prompt"] == (
        "A portrait of a middle-aged couple, warmly lit living room, candid family portrait style."
    )
    assert spec["caption"] == caption
    assert spec["source"] == "new"
    assert spec["mode"] == "generate"

    # Case drift and no caption
    cleaned, spec = client._extract_generate_image("[generated image: a red bicycle]")
    assert cleaned == ""
    assert spec is not None
    assert spec["prompt"] == "a red bicycle"
    assert spec["caption"] == ""

    # A <GENERATE_IMAGE> block wins over the annotation, which is still stripped from the text
    reply = (
        "<GENERATE_IMAGE>\nPrompt: block prompt\nCaption: block caption\nSource: new\nMode: generate\n"
        "</GENERATE_IMAGE>\n[Generated Image: annotation prompt] Szia!"
    )
    cleaned, spec = client._extract_generate_image(reply)
    assert spec is not None and spec["prompt"] == "block prompt"
    assert "Generated Image" not in cleaned


@pytest.mark.asyncio
async def test_evaluate_and_reply_annotation_dialect_becomes_image_request():
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://example.com/api/v1"
    p.model_api_key = "k"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    raw = "[Generated Image: a portrait of a couple in a cozy living room] Tessék, itt vannak a szüleim! 😏"
    with patch.object(client, "_call_openai_compatible", AsyncMock(return_value=(raw, 10, 5))):
        text, reaction, img_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
            talkativeness=5,
        )
    assert text is None
    assert img_spec is not None
    assert img_spec["prompt"] == "a portrait of a couple in a cozy living room"
    assert img_spec["caption"] == "Tessék, itt vannak a szüleim! 😏"
    assert img_spec["mode"] == "generate"


@pytest.mark.asyncio
async def test_describe_and_reply_image_no_reply_with_unclosed_description():
    """Regression: <NO_REPLY> + unclosed <IMAGE_DESCRIPTION> used to be dispatched verbatim."""
    p = Params()
    p.model_name = "small-model"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    raw = (
        "<NO_REPLY>\n\n<IMAGE_DESCRIPTION>\n"
        "A studio product photo of a vintage late-1990s Alcatel mobile phone."
    )
    with patch.object(client, "_call_vision_model", AsyncMock(return_value=(raw, 50, 10))):
        text, reaction, img_spec, desc, sched_spec = await client.describe_and_reply_image(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
            talkativeness=5,
            image_bytes=b"fake-image-bytes",
            caption="",
        )
    assert text is None
    assert desc == "A studio product photo of a vintage late-1990s Alcatel mobile phone."


@pytest.mark.asyncio
async def test_describe_and_reply_image_ignores_duplicate_drifted_description():
    """Regression: the model returned the documented English block plus a Hungarian duplicate
    wrapped as <IMAGE:...></IMAGE>; the duplicate was dispatched to the group as plain text."""
    p = Params()
    p.model_name = "small-model"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    raw = (
        "<IMAGE_DESCRIPTION>\nA white airliner nose with peeled paint.\n</IMAGE_DESCRIPTION>\n"
        '<IMAGE:Fotó egy repülőgép orr-részéről, ahol a festés rétegei leváltak.</IMAGE>'
    )
    with patch.object(client, "_call_vision_model", AsyncMock(return_value=(raw, 50, 10))):
        text, reaction, img_spec, desc, sched_spec = await client.describe_and_reply_image(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
            talkativeness=5,
            image_bytes=b"fake-image-bytes",
            caption="",
        )
    assert text is None
    assert desc == "A white airliner nose with peeled paint."


@pytest.mark.asyncio
async def test_describe_and_reply_image_no_reply_with_description_block():
    p = Params()
    p.model_name = "small-model"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    raw = "<NO_REPLY>\n\n<IMAGE_DESCRIPTION>\nA cute puppy\n</IMAGE_DESCRIPTION>"
    with patch.object(client, "_call_vision_model", AsyncMock(return_value=(raw, 50, 10))):
        text, reaction, img_spec, desc, sched_spec = await client.describe_and_reply_image(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
            talkativeness=5,
            image_bytes=b"fake-image-bytes",
            caption="",
        )
    assert text is None
    assert desc == "A cute puppy"


@pytest.mark.asyncio
async def test_evaluate_and_reply_strips_stray_no_reply_token():
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://example.com/api/v1"
    p.model_api_key = "k"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    with patch.object(client, "_call_openai_compatible", AsyncMock(return_value=("Szia, mi van?\n<NO_REPLY>", 10, 5))):
        text, reaction, img_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
            talkativeness=5,
        )
    assert text == "Szia, mi van?"


@pytest.mark.asyncio
async def test_evaluate_and_reply_no_reply_plus_reaction_stays_silent():
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://example.com/api/v1"
    p.model_api_key = "k"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    with patch.object(client, "_call_openai_compatible", AsyncMock(return_value=("<NO_REPLY>\n<REACTION:🔥>", 10, 5))):
        text, reaction, img_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
            talkativeness=5,
        )
    assert text is None
    assert reaction == ("🔥", None)


def test_is_genai_model():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # If api_base is empty, gemini/gemma/imagen are genai models
    assert client._is_genai_model("gemini-2.5-flash", "") is True
    assert client._is_genai_model("gemma-4-31b-it", "") is True
    assert client._is_genai_model("imagen-3.0-generate-002", "") is True

    # If api_base is provided, they route through the OpenAI-compatible endpoint
    assert client._is_genai_model("gemini-2.5-flash", "https://custom.endpoint.com") is False
    assert client._is_genai_model("deepseek-chat", "https://api.deepseek.com") is False


@pytest.mark.asyncio
async def test_evaluate_and_reply_no_reply_behavior():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    p.model_api_key = "test-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # Mock _call_genai returning <NO_REPLY>
    with patch.object(client, "_call_genai", AsyncMock(return_value=("<NO_REPLY>", 100, 5))):
        text, reaction, img_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
        )
        assert text is None
        assert reaction is None
        assert img_spec is None
        assert sched_spec is None



def test_extract_web_tools():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    cleaned, queries, urls = client._extract_web_tools(
        "Nézzük meg! <WEB_SEARCH:weather Budapest today> <fetch_url:https://example.com/page>"
    )
    assert cleaned == "Nézzük meg!"
    assert queries == ["weather Budapest today"]
    assert urls == [("https://example.com/page", False)]

    cleaned2, queries2, urls2 = client._extract_web_tools(
        "<WEB_SEARCH:   > <WEB_SEARCH:a> <WEB_SEARCH:b> "
        "<FETCH_URL:https://example.com/full full> "
        "<FETCH_URL:https://example.com/other FULL>"
    )
    assert cleaned2 == ""
    assert queries2 == ["a", "b"]
    assert urls2 == [
        ("https://example.com/full", True),
        ("https://example.com/other", True),
    ]

    assert client._extract_web_tools("plain reply") == ("plain reply", [], [])
    assert client._extract_web_tools("") == ("", [], [])


def test_extract_image_requests():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    cleaned, ids = client._extract_image_requests(
        "Nézzük meg! <FETCH_IMAGE:100> <fetch_image:200, 300> <FETCH_IMAGE:100>"
    )
    assert cleaned == "Nézzük meg!"
    assert ids == ["100", "200", "300"]

    cleaned2, ids2 = client._extract_image_requests(
        "<FETCH_IMAGE:#1, 2> <FETCH_IMAGE:3> <FETCH_IMAGE:4> <FETCH_IMAGE:not-an-id>"
    )
    assert cleaned2 == ""
    assert ids2 == ["1", "2", "3"]  # capped per turn, invalid tokens ignored

    assert client._extract_image_requests("plain reply") == ("plain reply", [])


@pytest.mark.asyncio
async def test_run_web_tools_requests_full_text_when_flagged():
    p = Params()
    client = LLMClient(p, StateManager("test.json"))
    calls = []

    async def fake_fetch(session, url, max_chars=8000):
        calls.append((url, max_chars))
        return "page text"

    with patch.object(client, "_get_session", AsyncMock(return_value=object())), \
         patch("llm.fetch_url", side_effect=fake_fetch):
        block = await client._run_web_tools(
            [],
            [
                ("https://example.com/capped", False),
                ("https://example.com/full", True),
            ],
        )

    assert calls == [
        ("https://example.com/capped", 8000),
        ("https://example.com/full", None),
    ]
    assert "Content of https://example.com/full:\npage text" in block


def test_web_tools_prompt_documents_limits_and_full_flag():
    p = Params()
    client = LLMClient(p, StateManager("test.json"))
    static = client._build_static_instructions()

    assert "Fetched text is capped at 8000 characters" in static
    assert "262144 bytes (256 KiB)" in static
    assert "up to 3 search tags per turn" in static
    assert "up to 2 fetch tags per turn" in static
    assert "<FETCH_URL:https://example.com/page full>" in static
    assert "[Truncated: ...]" in static


@pytest.mark.asyncio
async def test_evaluate_and_reply_runs_one_web_tool_round():
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://small.api.com"
    p.model_api_key = "small-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    prompts = []

    async def mock_call_openai(api_base, api_key, model_name, messages, **kwargs):
        prompts.append(messages[-1]["content"])
        if len(prompts) == 1:
            return "Fogalmam sincs. <WEB_SEARCH:weather Budapest today>", 10, 5
        return "Budapesten 17 fok van! ☀️", 20, 10

    tool_block = 'Search results for "weather Budapest today":\n1. Időkép\n   https://www.idokep.hu/\n   17°C'
    with patch.object(client, "_call_openai_compatible", AsyncMock(side_effect=mock_call_openai)), \
         patch.object(client, "_run_web_tools", AsyncMock(return_value=tool_block)) as mock_tools:
        text, reaction, img_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="milyen idő van Budapesten?",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
        )

    mock_tools.assert_awaited_once_with(["weather Budapest today"], [])
    assert len(prompts) == 2
    assert "[Web Tool Results]" in prompts[1]
    assert "https://www.idokep.hu/" in prompts[1]
    assert text == "Budapesten 17 fok van! ☀️"


@pytest.mark.asyncio
async def test_evaluate_and_reply_without_tool_tags_skips_tool_round():
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://small.api.com"
    p.model_api_key = "small-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    async def mock_call_openai(api_base, api_key, model_name, messages, **kwargs):
        return "Szia! Milyen szép nap van ma!", 10, 5

    with patch.object(client, "_call_openai_compatible", AsyncMock(side_effect=mock_call_openai)), \
         patch.object(client, "_run_web_tools", AsyncMock()) as mock_tools:
        text, _, _, _ = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="szia",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
        )

    mock_tools.assert_not_awaited()
    assert text == "Szia! Milyen szép nap van ma!"


@pytest.mark.asyncio
async def test_evaluate_and_reply_strips_tool_tags_from_followup():
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://small.api.com"
    p.model_api_key = "small-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    prompts = []

    async def mock_call_openai(api_base, api_key, model_name, messages, **kwargs):
        prompts.append(messages[-1]["content"])
        if len(prompts) == 1:
            return "<FETCH_URL:https://example.com/page>", 10, 5
        return "Itt a tartalom! <WEB_SEARCH:more> <FETCH_URL:https://example.com/other>", 20, 10

    with patch.object(client, "_call_openai_compatible", AsyncMock(side_effect=mock_call_openai)), \
         patch.object(client, "_run_web_tools", AsyncMock(return_value="Content of https://example.com/page:\nHello")) as mock_tools:
        text, _, _, _ = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="olvasd el",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
        )

    # Exactly one tool round: the follow-up's own tool tags are stripped, never executed
    mock_tools.assert_awaited_once_with([], [("https://example.com/page", False)])
    assert len(prompts) == 2
    assert text == "Itt a tartalom!"


@pytest.mark.asyncio
async def test_evaluate_and_reply_fetches_multiple_requested_images():
    import base64
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://small.api.com"
    p.model_api_key = "small-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)
    s.append_chat_message({
        "id": 10,
        "text": "[Photo: a red cat]",
        "media_type": "photo",
        "media_b64": base64.b64encode(b"red-photo").decode("utf-8"),
    })
    s.append_chat_message({
        "id": 20,
        "text": "[Photo: a blue dog]",
        "media_type": "photo",
        "media_b64": base64.b64encode(b"blue-photo").decode("utf-8"),
    })

    with patch.object(client, "_call_openai_compatible", AsyncMock(return_value=("<FETCH_IMAGE:10, 20, 999>", 10, 5))), \
         patch.object(client, "_call_vision_model", AsyncMock(return_value=("Mindkettő ott van! <FETCH_IMAGE:10>", 50, 10))) as mock_vision:
        text, reaction, img_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="hasonlítsd össze őket",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
        )

    mock_vision.assert_awaited_once()
    kwargs = mock_vision.call_args.kwargs
    assert kwargs["image_bytes"] == b"red-photo"
    assert kwargs["extra_image_bytes"] == [b"blue-photo"]
    assert "requested message ID 10" in kwargs["user_content_prompt"]
    assert "requested message ID 20" in kwargs["user_content_prompt"]
    assert "Unavailable requested IDs (not found): 999" in kwargs["user_content_prompt"]
    assert text == "Mindkettő ott van!"


@pytest.mark.asyncio
async def test_describe_and_reply_image_fetches_requested_previous_photo():
    p = Params()
    p.model_name = "small-model"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    calls = []

    async def mock_vision_call(model_name, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return "<FETCH_IMAGE:200>", 10, 5
        return "<IMAGE_DESCRIPTION>A cat next to a dog</IMAGE_DESCRIPTION>They match!", 50, 10

    with patch.object(client, "_call_vision_model", AsyncMock(side_effect=mock_vision_call)):
        text, reaction, img_spec, desc, sched_spec = await client.describe_and_reply_image(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
            talkativeness=5,
            image_bytes=b"current-photo",
            caption="compare this with the previous one",
            image_id="100",
            photo_resolver=lambda image_id: b"requested-photo" if image_id == "200" else None,
        )

    assert len(calls) == 2
    assert calls[1]["image_bytes"] == b"current-photo"
    assert calls[1]["extra_image_bytes"] == [b"requested-photo"]
    assert "message ID 100" in calls[1]["user_content_prompt"]
    assert "requested message ID 200" in calls[1]["user_content_prompt"]
    assert text == "They match!"
    assert desc == "A cat next to a dog"

@pytest.mark.asyncio
async def test_describe_and_reply_image_uses_primary_model():
    p = Params()
    p.model_name = "small-model"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    calls = []
    async def mock_vision_call(model_name, **kwargs):
        calls.append(model_name)
        return "<IMAGE_DESCRIPTION>Two cats on a tree</IMAGE_DESCRIPTION>Those cats are chilling!", 30, 5

    with patch.object(client, "_call_vision_model", AsyncMock(side_effect=mock_vision_call)):
        text, reaction, img_spec, desc, sched_spec = await client.describe_and_reply_image(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
            talkativeness=5,
            image_bytes=b"fake-image-bytes",
            caption="cats",
        )
        assert calls == ["small-model"]
        assert text == "Those cats are chilling!"
        assert desc == "Two cats on a tree"

@pytest.mark.asyncio
async def test_describe_and_reply_image_with_generate_image():
    p = Params()
    p.model_name = "small-model"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    vision_resp = """<REACTION:😈>

<GENERATE_IMAGE>
Prompt: Close-up of smiling RoboCop with hair
Caption: Here is your smiling RoboCop!
Source: reply
Mode: modify
</GENERATE_IMAGE>

<IMAGE_DESCRIPTION>
Original RoboCop figure
</IMAGE_DESCRIPTION>"""

    with patch.object(client, "_call_vision_model", AsyncMock(return_value=(vision_resp, 100, 50))):
        text, reaction, img_spec, desc, sched_spec = await client.describe_and_reply_image(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
            talkativeness=5,
            image_bytes=b"fake-image-bytes",
            caption="make him smile",
        )
        assert reaction == ("😈", None)
        assert img_spec is not None
        assert img_spec["prompt"] == "Close-up of smiling RoboCop with hair"
        assert img_spec["caption"] == "Here is your smiling RoboCop!"
        assert img_spec["mode"] == "modify"
        assert img_spec["source"] == "reply"
        assert desc == "Original RoboCop figure"
        assert text is None  # Since all content was extracted into tags

@pytest.mark.asyncio
async def test_curate_memory_json_extraction():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    p.model_api_key = "test-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    mock_llm_output = """Here are the memory updates based on the conversation:
```json
{
  "facts_to_add": [{"topic": "Alice", "content": "Lives in Berlin"}],
  "facts_to_update": [],
  "facts_to_discard": ["Old fact about Alice"],
  "dynamics_to_add": [{"members": ["Alice", "Bob"], "relation": "Good friends"}],
  "dynamics_to_discard": [],
  "jokes_to_add": [{"title": "TabWar", "context": "Funny war about tabs"}],
  "jokes_to_discard": []
}
```
Hope this helps!"""

    with patch.object(client, "_call_genai", AsyncMock(return_value=(mock_llm_output, 200, 50))):
        res = await client.curate_memory({"memories": [], "dynamics": [], "inside_jokes": []}, "transcript")
        assert len(res["facts_to_add"]) == 1
        assert res["facts_to_add"][0]["topic"] == "Alice"
        assert res["facts_to_discard"] == ["Old fact about Alice"]
        assert len(res["dynamics_to_add"]) == 1
        assert len(res["jokes_to_add"]) == 1


@pytest.mark.asyncio
async def test_curate_memory_uses_primary_model_200k_tokens():
    p = Params()
    p.model_name = "fast-model"
    p.model_api_base = "https://fast.api.com"
    p.model_api_key = "fast-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    mock_output = '{"facts_to_add": [{"topic": "Dogs", "content": "Bark"}]}'
    mock_call = AsyncMock(return_value=(mock_output, 100, 20))
    with patch.object(client, "_call_openai_compatible", mock_call):
        res = await client.curate_memory({"memories": [], "dynamics": [], "inside_jokes": []}, "transcript")
        assert len(res["facts_to_add"]) == 1
        mock_call.assert_awaited_once()
        call_kwargs = mock_call.call_args[1]
        assert call_kwargs["model_name"] == "fast-model"
        assert call_kwargs["api_base"] == "https://fast.api.com"
        assert call_kwargs["api_key"] == "fast-key"
        assert call_kwargs["max_tokens"] == 200_000


@pytest.mark.asyncio
async def test_curate_memory_archive_promote_keys_and_prompt_sections():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    p.model_api_key = "test-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    mock_llm_output = json.dumps({
        "facts_to_archive": ["Old topic"],
        "facts_to_promote": ["Archived topic"],
        "dynamics_to_archive": ["Alice & Bob"],
        "dynamics_to_promote": ["Carl & Dana"],
        "jokes_to_archive": ["Old joke"],
        "jokes_to_promote": ["Old archived joke"],
    })

    deep = {"memories": [{"topic": "Archived topic", "content": "x"}], "dynamics": [], "inside_jokes": []}
    candidates = {"facts": ["Old topic"], "dynamics": [], "jokes": []}

    with patch.object(client, "_call_genai", AsyncMock(return_value=(mock_llm_output, 10, 10))) as mock_call:
        res = await client.curate_memory(
            {"memories": [], "dynamics": [], "inside_jokes": []},
            "transcript",
            deep_memories=deep,
            archive_candidates=candidates,
            archive_age_days=3,
        )

    assert res["facts_to_archive"] == ["Old topic"]
    assert res["facts_to_promote"] == ["Archived topic"]
    assert res["dynamics_to_archive"] == ["Alice & Bob"]
    assert res["dynamics_to_promote"] == ["Carl & Dana"]
    assert res["jokes_to_archive"] == ["Old joke"]
    assert res["jokes_to_promote"] == ["Old archived joke"]

    prompt = mock_call.call_args[1]["contents"][0]
    assert "[Deep Memory Entries (archived, read-only reference)]" in prompt
    assert "Archived topic" in prompt
    assert "[Archive Candidates (hot entries older than 3 days)]" in prompt
    assert "Entries older than 3 days SHOULD be moved to the archive" in prompt


@pytest.mark.asyncio
async def test_curate_memory_backward_compat_missing_keys():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    p.model_api_key = "test-key"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # Old-model output without archive/promote keys => empty lists, no crash
    mock_output = '{"facts_to_add": [{"topic": "Alice", "content": "Lives in Berlin"}]}'
    with patch.object(client, "_call_genai", AsyncMock(return_value=(mock_output, 10, 10))) as mock_call:
        res = await client.curate_memory({"memories": [], "dynamics": [], "inside_jokes": []}, "transcript")

    for key in ("facts_to_archive", "facts_to_promote", "dynamics_to_archive",
                "dynamics_to_promote", "jokes_to_archive", "jokes_to_promote"):
        assert res[key] == []
    assert len(res["facts_to_add"]) == 1

    # No deep store passed and no candidates => sections omitted, but the default
    # age rule (3 days) is still rendered
    prompt = mock_call.call_args[1]["contents"][0]
    assert "[Deep Memory Entries" not in prompt
    assert "[Archive Candidates" not in prompt
    assert "Entries older than 3 days SHOULD be moved to the archive" in prompt

    # 0 days disables the age rule entirely
    with patch.object(client, "_call_genai", AsyncMock(return_value=(mock_output, 10, 10))) as mock_call0:
        await client.curate_memory({"memories": [], "dynamics": [], "inside_jokes": []}, "transcript", archive_age_days=0)
    prompt0 = mock_call0.call_args[1]["contents"][0]
    assert "SHOULD be moved to the archive" not in prompt0


@pytest.mark.asyncio
async def test_debug_mode_stdout_logging(capsys):
    p = Params()
    p.model_name = "test-model"
    p.model_api_base = "https://test.api.com"
    p.model_api_key = "test-key"
    s = StateManager("test.json")
    s.set_debug_mode(True)
    client = LLMClient(p, s)

    client._log_debug_payload("TEST_REQ", '{"prompt": "hello"}')
    captured = capsys.readouterr()
    assert "--- [DEBUG TEST_REQ] ---" in captured.out
    assert '{"prompt": "hello"}' in captured.out


@pytest.mark.asyncio
async def test_debug_payload_captured_in_memory_when_debug_off(capsys):
    p = Params()
    p.model_name = "test-model"
    p.model_api_base = "https://test.api.com"
    p.model_api_key = "test-key"
    s = StateManager("test.json")
    s.set_debug_mode(False)
    client = LLMClient(p, s)

    client._log_debug_payload("TEST_REQ", '{"prompt": "hello"}')
    captured = capsys.readouterr()
    assert captured.out == ""
    log_text = s.debug_log.dump()
    assert log_text.startswith("[")
    assert "--- [DEBUG TEST_REQ] ---" in log_text
    assert '{"prompt": "hello"}' in log_text

@pytest.mark.asyncio
async def test_debug_mode_openai_compatible_response_with_content(capsys):
    p = Params()
    s = StateManager("test.json")
    s.set_debug_mode(True)
    client = LLMClient(p, s)

    raw_json = '{"id": "chatcmpl-test", "choices": [{"message": {"content": "Hello, world!"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}'

    session = MagicMock()
    session.post = MagicMock(side_effect=lambda url, headers=None, json=None: AsyncMock(
        __aenter__=AsyncMock(return_value=MagicMock(
            status=200,
            text=AsyncMock(return_value=raw_json)
        )),
        __aexit__=AsyncMock()
    ))

    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        content, p_tok, c_tok = await client._call_openai_compatible("https://api.test", "key", "model", [{"role": "user", "content": "hi"}])
        assert content == "Hello, world!"
        captured = capsys.readouterr()
        assert "--- [DEBUG LLM RESPONSE (200): https://api.test/chat/completions] ---" in captured.out
        expected_section = f"{raw_json}\nHello, world!"
        assert expected_section in captured.out

@pytest.mark.asyncio
async def test_debug_mode_genai_response_with_content(capsys):
    p = Params()
    s = StateManager("test.json")
    s.set_debug_mode(True)
    client = LLMClient(p, s)

    mock_resp = MagicMock()
    mock_resp.text = "GenAI reply text!"
    mock_resp.model_dump_json.return_value = '{"candidates": [{"content": "raw"}]}'
    mock_resp.usage_metadata.prompt_token_count = 15
    mock_resp.usage_metadata.candidates_token_count = 8
    mock_resp.usage_metadata.cached_content_token_count = 10

    mock_genai_client = AsyncMock()
    mock_genai_client.aio.models.generate_content = AsyncMock(return_value=mock_resp)

    with patch.object(client, "_get_genai_client", return_value=mock_genai_client):
        content, p_tok, c_tok = await client._call_genai("api-key", "gemini-2.5-flash", [{"role": "user", "parts": ["hi"]}])
        assert content == "GenAI reply text!"
        captured = capsys.readouterr()
        assert "--- [DEBUG GENAI SDK RESPONSE (gemini-2.5-flash)] ---" in captured.out
        expected_section = '{"candidates": [{"content": "raw"}]}\nGenAI reply text!'
        assert expected_section in captured.out
        assert "--- [DEBUG GENAI CACHE USAGE (gemini-2.5-flash)] ---" in captured.out
        assert "cached_content_token_count=10 prompt_token_count=15 (66.7% cached)" in captured.out


@pytest.mark.asyncio
async def test_genai_vision_sends_stable_text_before_images():
    from google.genai import types
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    with patch.object(client, "_call_genai", AsyncMock(return_value=("ok", 10, 5))) as mock_call:
        await client._call_vision_model(
            model_name="gemini-2.5-flash",
            api_key="api-key",
            api_base="",
            thinking_level="off",
            image_bytes=b"img1",
            system_prompt="system",
            user_content_prompt="stable prompt prefix",
            extra_image_bytes=[b"img2"],
        )

    contents = mock_call.call_args.kwargs["contents"]
    assert contents[0] == "stable prompt prefix"
    assert len(contents) == 3
    assert all(isinstance(part, types.Part) for part in contents[1:])


@pytest.mark.asyncio
async def test_generate_image_passes_image_size():
    p = Params()
    p.model_image_name = "imagen-3.0-generate-002"
    p.model_image_api_base = ""
    p.model_image_api_key = "img-key"
    p.model_image_size = "1K"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    mock_genai_client = AsyncMock()
    mock_generated_image = MagicMock()
    mock_generated_image.image.image_bytes = b"fake-jpeg-bytes"
    mock_resp = MagicMock()
    mock_resp.generated_images = [mock_generated_image]

    mock_genai_client.aio.models.generate_images = AsyncMock(return_value=mock_resp)
    with patch.object(client, "_get_genai_client", return_value=mock_genai_client):
        img_bytes = await client.generate_image("A cute cat")
        assert img_bytes == b"fake-jpeg-bytes"
        mock_genai_client.aio.models.generate_images.assert_awaited_once()
        _, kwargs = mock_genai_client.aio.models.generate_images.call_args
        assert kwargs["config"].image_size == "1K"


@pytest.mark.asyncio
async def test_generate_image_gemini_interactions_sdk():
    import base64
    p = Params()
    p.model_image_name = "gemini-3.1-flash-lite-image"
    p.model_image_api_base = ""
    p.model_image_api_key = "img-key"
    p.model_image_size = "1K"
    s = StateManager("test.json")
    s.set_debug_mode(True)
    client = LLMClient(p, s)
    mock_part = MagicMock()
    mock_part.type = "image"
    mock_part.data = base64.b64encode(b"interaction-jpeg-bytes").decode("utf-8")
    mock_step = MagicMock()
    mock_step.type = "model_output"
    mock_step.content = [mock_part]
    mock_interaction = MagicMock()
    mock_interaction.steps = [mock_step]

    mock_genai_client = AsyncMock()
    mock_genai_client.aio.interactions.create = AsyncMock(return_value=mock_interaction)

    with patch.object(client, "_get_genai_client", return_value=mock_genai_client), patch.object(client, "_log_debug_payload") as mock_debug_log:
        img_bytes = await client.generate_image("A futuristic city", base_image_bytes=b"prior-image-bytes")
        assert img_bytes == b"interaction-jpeg-bytes"
        mock_genai_client.aio.interactions.create.assert_awaited_once()
        _, kwargs = mock_genai_client.aio.interactions.create.call_args
        assert kwargs["model"] == "models/gemini-3.1-flash-lite-image"
        assert kwargs["generation_config"]["image_config"]["image_size"] == "1K"
        assert kwargs["response_modalities"] == ["image", "text"]
        assert mock_debug_log.call_count >= 2
        req_call = mock_debug_log.call_args_list[0]
        assert "Google Interactions SDK: models/gemini-3.1-flash-lite-image" in req_call[0][0]


@pytest.mark.asyncio
async def test_generate_image_nano_banana_alias_routes_to_interactions():
    """Gemini image aliases without the literal "image" in their name must not hit the Imagen API."""
    import base64
    p = Params()
    p.model_image_name = "gemini-nano-banana-2.1"
    p.model_image_api_base = ""
    p.model_image_api_key = "img-key"
    p.model_image_size = "1K"
    s = StateManager("test.json")
    client = LLMClient(p, s)
    mock_part = MagicMock()
    mock_part.type = "image"
    mock_part.data = base64.b64encode(b"nano-banana-bytes").decode("utf-8")
    mock_step = MagicMock()
    mock_step.type = "model_output"
    mock_step.content = [mock_part]
    mock_interaction = MagicMock()
    mock_interaction.steps = [mock_step]

    mock_genai_client = AsyncMock()
    mock_genai_client.aio.interactions.create = AsyncMock(return_value=mock_interaction)

    with patch.object(client, "_get_genai_client", return_value=mock_genai_client), patch.object(client, "_log_debug_payload"):
        assert await client.generate_image("A tavern", base_image_bytes=b"src") == b"nano-banana-bytes"

    mock_genai_client.aio.interactions.create.assert_awaited_once()
    _, kwargs = mock_genai_client.aio.interactions.create.call_args
    assert kwargs["model"] == "models/gemini-nano-banana-2.1"
    assert mock_genai_client.aio.models.generate_images.await_count == 0
    assert mock_genai_client.aio.models.edit_image.await_count == 0


@pytest.mark.asyncio
async def test_generate_image_failure_logged_to_debug_log():
    p = Params()
    p.model_image_name = "gemini-nano-banana-2.1"
    p.model_image_api_base = ""
    p.model_image_api_key = "img-key"
    client = LLMClient(p, StateManager("test.json"))
    mock_genai_client = AsyncMock()
    mock_genai_client.aio.interactions.create = AsyncMock(side_effect=RuntimeError("provider exploded"))

    with patch.object(client, "_get_genai_client", return_value=mock_genai_client), patch.object(client, "_log_debug_payload") as mock_debug_log:
        with pytest.raises(RuntimeError, match="provider exploded"):
            await client.generate_image("a cat")

    banners = [call.args[0] for call in mock_debug_log.call_args_list]
    assert any("IMAGE ERROR (gemini-nano-banana-2.1)" in banner for banner in banners)


@pytest.mark.asyncio
async def test_generate_image_gemini_interactions_rest_debug_mode():
    p = Params()
    p.model_image_name = "gemini-3.1-flash-lite-image"
    p.model_image_api_base = "https://generativelanguage.googleapis.com/v1beta/openai/"
    p.model_image_api_key = "img-key"
    s = StateManager("test.json")
    s.set_debug_mode(True)
    client = LLMClient(p, s)

    # HTTP 200 must succeed while debug logging is active
    body = json.dumps({"steps": [{"type": "model_output", "content": [
        {"type": "image", "data": base64.b64encode(b"rest-img-bytes").decode("utf-8")},
    ]}]})
    session = _fake_session(lambda url, **kw: _embedding_resp(200, body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)), patch.object(client, "_log_debug_payload"):
        assert await client.generate_image("A futuristic city") == b"rest-img-bytes"
    assert session.post.call_args.args[0].startswith("https://generativelanguage.googleapis.com/v1beta/interactions?key=")

    # Provider errors still raise in debug mode
    session = _fake_session(lambda url, **kw: _embedding_resp(500, "boom"))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)), patch.object(client, "_log_debug_payload"):
        with pytest.raises(RuntimeError, match="Google Interactions API error 500"):
            await client.generate_image("A futuristic city")


@pytest.mark.asyncio
async def test_generate_image_openai_route_debug_mode():
    p = Params()
    p.model_image_name = "openai/gpt-image-1"
    p.model_image_api_base = "https://api.test/v1"
    p.model_image_api_key = "img-key"
    s = StateManager("test.json")
    s.set_debug_mode(True)
    client = LLMClient(p, s)

    # HTTP 200 must succeed while debug logging is active (both generation and edit)
    gen_body = json.dumps({"data": [{"b64_json": base64.b64encode(b"gen-bytes").decode()}]})
    session = _fake_session(lambda url, **kw: _embedding_resp(200, gen_body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)), patch.object(client, "_log_debug_payload"):
        assert await client.generate_image("a cat") == b"gen-bytes"
    assert session.post.call_args.args[0] == "https://api.test/v1/images/generations"

    edit_resp = MagicMock(
        status=200,
        json=AsyncMock(return_value={"data": [{"b64_json": base64.b64encode(b"edited-bytes").decode()}]}),
    )
    session = _fake_session(lambda url, **kw: edit_resp)
    with patch.object(client, "_get_session", AsyncMock(return_value=session)), patch.object(client, "_log_debug_payload"):
        assert await client.generate_image("a cat", base_image_bytes=b"src") == b"edited-bytes"
    assert session.post.call_args.args[0] == "https://api.test/v1/images/edits"

    # Provider errors still raise in debug mode
    session = _fake_session(lambda url, **kw: _embedding_resp(502, "provider down"))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)), patch.object(client, "_log_debug_payload"):
        with pytest.raises(RuntimeError, match="OpenAI image generation error 502"):
            await client.generate_image("a cat")


@pytest.mark.asyncio
async def test_generate_image_safety_block_normalized():
    p = Params()
    p.model_image_name = "gemini-3.1-flash-lite-image"
    p.model_image_api_base = ""
    p.model_image_api_key = "img-key"
    client = LLMClient(p, StateManager("test.json"))

    google_block = RuntimeError(
        "Error code: 400 - {'error': {'message': 'Image generation blocked due to safety violations. "
        "Please modify your input and retry.', 'code': \"Unable to show the generated image. The image was "
        "filtered out because it violated Google's [Generative AI Prohibited Use policy]\"}}"
    )
    mock_genai_client = AsyncMock()
    mock_genai_client.aio.interactions.create = AsyncMock(side_effect=google_block)
    with patch.object(client, "_get_genai_client", return_value=mock_genai_client):
        with pytest.raises(ImageSafetyBlockedError):
            await client.generate_image("evil portrait", base_image_bytes=b"src")

    # Non-policy failures keep their original exception type
    mock_genai_client.aio.interactions.create = AsyncMock(side_effect=RuntimeError("Error code: 500 - internal"))
    with patch.object(client, "_get_genai_client", return_value=mock_genai_client):
        with pytest.raises(RuntimeError) as exc_info:
            await client.generate_image("a cat")
    assert not isinstance(exc_info.value, ImageSafetyBlockedError)


@pytest.mark.asyncio
async def test_generate_image_rest_safety_block_normalized():
    p = Params()
    p.model_image_name = "gemini-3.1-flash-lite-image"
    p.model_image_api_base = "https://generativelanguage.googleapis.com/v1beta/openai/"
    p.model_image_api_key = "img-key"
    client = LLMClient(p, StateManager("test.json"))

    body = json.dumps({"error": {"message": "Image generation blocked due to safety violations."}})
    session = _fake_session(lambda url, **kw: _embedding_resp(400, body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        with pytest.raises(ImageSafetyBlockedError):
            await client.generate_image("evil portrait")


def test_extract_schedule():
    p = Params()
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # 1. Oneshot schedule
    text1 = """Rendben, észben tartom!
<SCHEDULE:oneshot>
Time: in 2 hours
Description: Remind Alice about test report
</SCHEDULE:oneshot>"""
    cleaned1, spec1 = client._extract_schedule(text1)
    assert cleaned1 == "Rendben, észben tartom!"
    assert spec1 is not None
    assert spec1["action"] == "create"
    assert spec1["type"] == "oneshot"
    assert spec1["time"] == "in 2 hours"
    assert spec1["description"] == "Remind Alice about test report"

    # 2. Periodic schedule with start
    text2 = """<SCHEDULE:periodic>
Interval: 1 month
Start: 2026-10-01 10:00:00
Description: Check monthly expenses
</SCHEDULE:periodic>
Beállítottam a havi emlékeztetőt!"""
    cleaned2, spec2 = client._extract_schedule(text2)
    assert cleaned2 == "Beállítottam a havi emlékeztetőt!"
    assert spec2 is not None
    assert spec2["action"] == "create"
    assert spec2["type"] == "periodic"
    assert spec2["interval"] == "1 month"
    assert spec2["start"] == "2026-10-01 10:00:00"
    assert spec2["description"] == "Check monthly expenses"

    # 3. Cancel with ID in tag
    text3 = "Rendben, töröltem! <SCHEDULE:cancel:sched_1727339000_1042>"
    cleaned3, spec3 = client._extract_schedule(text3)
    assert cleaned3 == "Rendben, töröltem!"
    assert spec3 is not None
    assert spec3["action"] == "cancel"
    assert spec3["schedule_id"] == "sched_1727339000_1042"

    # 4. Cancel with body
    text4 = "Törölve! <SCHEDULE:cancel>sched_999</SCHEDULE:cancel>"
    cleaned4, spec4 = client._extract_schedule(text4)
    assert cleaned4 == "Törölve!"
    assert spec4 is not None
    assert spec4["action"] == "cancel"
    assert spec4["schedule_id"] == "sched_999"

    # 5. Reschedule with ID in tag
    text5 = """Át is raktam holnapra!
<SCHEDULE:reschedule:sched_1797850578_69169>
Time: 2026-12-22 21:55:00
</SCHEDULE:reschedule:sched_1797850578_69169>"""
    cleaned5, spec5 = client._extract_schedule(text5)
    assert cleaned5 == "Át is raktam holnapra!"
    assert spec5 is not None
    assert spec5["action"] == "reschedule"
    assert spec5["schedule_id"] == "sched_1797850578_69169"
    assert spec5["time"] == "2026-12-22 21:55:00"
    assert spec5["interval"] == ""
    assert spec5["start"] == ""
    assert spec5["description"] == ""

    # 6. Reschedule alias with body ID and optional fields
    text6 = """<SCHEDULE:update>
Schedule ID: sched_888
Time: +2h
Interval: 3 days
Description: Updated check
extra context line
</SCHEDULE:update>"""
    cleaned6, spec6 = client._extract_schedule(text6)
    assert cleaned6 == ""
    assert spec6 is not None
    assert spec6["action"] == "reschedule"
    assert spec6["schedule_id"] == "sched_888"
    assert spec6["time"] == "+2h"
    assert spec6["interval"] == "3 days"
    assert spec6["description"] == "Updated check extra context line"

    # 7. Periodic conditional-watch schedule with Mode: watch
    text7 = """<SCHEDULE:periodic>
Interval: 1h
Mode: watch
Description: Check https://www.gerecse50.hu/gerecse-50 and notify the group if this year's tour date is available; otherwise stay silent.
</SCHEDULE:periodic>"""
    cleaned7, spec7 = client._extract_schedule(text7)
    assert cleaned7 == ""
    assert spec7 is not None
    assert spec7["action"] == "create"
    assert spec7["type"] == "periodic"
    assert spec7["interval"] == "1h"
    assert spec7["mode"] == "watch"
    assert "this year's tour date" in spec7["description"]

    # 8. Reschedule can enable watch mode
    text8 = """<SCHEDULE:reschedule:sched_watch>
Mode: watch
</SCHEDULE:reschedule:sched_watch>"""
    cleaned8, spec8 = client._extract_schedule(text8)
    assert cleaned8 == ""
    assert spec8 is not None
    assert spec8["action"] == "reschedule"
    assert spec8["schedule_id"] == "sched_watch"
    assert spec8["mode"] == "watch"

    # 9. No schedule
    text9 = "Csak egy sima üzenet."
    cleaned9, spec9 = client._extract_schedule(text9)
    assert cleaned9 == "Csak egy sima üzenet."
    assert spec9 is None


def test_schedule_prompt_supports_reschedule():
    p = Params()
    client = LLMClient(p, StateManager("test.json"))
    static = client._build_static_instructions()
    assert "<SCHEDULE:reschedule:schedule_id>" in static
    assert "NEVER cancel an existing schedule" in static
    assert "preserve its original time of day" in static
    assert "Mode: watch" in static
    assert "Conditional Watch" not in static  # execution-only prompt, not static schedule instructions
    assert "CONDITIONAL WATCH RULES:" in static
    assert "automatically deletes the schedule" in static
    assert "Do NOT ask the user for an exact target phrase" in static


@pytest.mark.asyncio
async def test_evaluate_and_reply_with_schedule_tag():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    s = StateManager("test.json")
    client = LLMClient(p, s)

    model_output = """Persze, szólok majd!
<SCHEDULE:oneshot>
Time: +30m
Description: Szólj Bélának hogy indul a busz
</SCHEDULE:oneshot>"""

    with patch.object(client, "_call_genai", AsyncMock(return_value=(model_output, 50, 20))):
        text, reaction, img_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
        )
        assert text == "Persze, szólok majd!"
        assert reaction is None
        assert img_spec is None
        assert sched_spec is not None
        assert sched_spec["action"] == "create"
        assert sched_spec["time"] == "+30m"
        assert sched_spec["description"] == "Szólj Bélának hogy indul a busz"


@pytest.mark.asyncio
async def test_generate_scheduled_reply():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    s = StateManager("test.json")
    client = LLMClient(p, s)

    captured_prompt = None
    async def mock_call_genai(api_key, model_name, contents, **kwargs):
        nonlocal captured_prompt
        captured_prompt = contents[0]
        return "Hahó Béla! Indul a buszod 5 perc múlva! 🚌", 40, 15

    with patch.object(client, "_call_genai", AsyncMock(side_effect=mock_call_genai)):
        reply = await client.generate_scheduled_reply(
            system_prompt="System prompt test",
            memory_context="Memory test",
            transcript="Transcript test",
            scheduled_description="Szólj Bélának hogy indul a busz",
            scheduled_type="oneshot",
            timezone_str="Europe/Budapest",
        )
        assert reply == "Hahó Béla! Indul a buszod 5 perc múlva! 🚌"
        assert captured_prompt is not None
        assert "[Scheduled Task Execution]" in captured_prompt
        assert "Type: oneshot" in captured_prompt
        assert "Szólj Bélának hogy indul a busz" in captured_prompt
        assert "[Conditional Watch Mode]" not in captured_prompt

    captured_prompt = None
    with patch.object(client, "_call_genai", AsyncMock(side_effect=mock_call_genai)):
        await client.generate_scheduled_reply(
            system_prompt="System prompt test",
            memory_context="Memory test",
            transcript="Transcript test",
            scheduled_description="Check https://example.com/news and notify if registration opened",
            scheduled_type="periodic",
            timezone_str="Europe/Budapest",
            watch_mode=True,
        )
        assert captured_prompt is not None
        assert "[Conditional Watch Mode]" in captured_prompt
        assert "Check https://example.com/news" in captured_prompt
        assert "<FETCH_URL:https://...>" in captured_prompt
        assert "output exactly `<NO_REPLY>`" in captured_prompt


@pytest.mark.asyncio
async def test_generate_scheduled_reply_watch_mode_runs_web_tool_round_and_can_stay_silent():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    s = StateManager("test.json")
    client = LLMClient(p, s)

    prompts = []

    async def mock_call_genai(api_key, model_name, contents, **kwargs):
        prompts.append(contents[0])
        if len(prompts) == 1:
            return "<FETCH_URL:https://example.com/page>", 10, 5
        return "<NO_REPLY>", 20, 10

    with patch.object(client, "_call_genai", AsyncMock(side_effect=mock_call_genai)), \
         patch.object(client, "_run_web_tools_detailed", AsyncMock(return_value=("Content of https://example.com/page:\nNo date yet", []))) as mock_tools:
        reply = await client.generate_scheduled_reply(
            system_prompt="System prompt test",
            memory_context="",
            transcript="",
            scheduled_description="Check https://example.com/page every day; notify if the new date appears, otherwise stay silent",
            scheduled_type="periodic",
            timezone_str="Europe/Budapest",
            watch_mode=True,
        )

    assert reply is None
    assert len(prompts) == 2
    assert "[Conditional Watch Mode]" in prompts[0]
    assert "evaluate the conditional watch" in prompts[1].lower()
    assert "No date yet" in prompts[1]
    assert "output exactly `<NO_REPLY>`" in prompts[1]
    mock_tools.assert_awaited_once_with([], [("https://example.com/page", False)])

    prompts.clear()

    async def mock_call_genai_match(api_key, model_name, contents, **kwargs):
        prompts.append(contents[0])
        if len(prompts) == 1:
            return "<FETCH_URL:https://example.com/page>", 10, 5
        return "Végre kikerült a 2027-es dátum! 🎉", 20, 10

    with patch.object(client, "_call_genai", AsyncMock(side_effect=mock_call_genai_match)), \
         patch.object(client, "_run_web_tools_detailed", AsyncMock(return_value=("Content of https://example.com/page:\nIndulás 2027. április 17.", []))):
        reply = await client.generate_scheduled_reply(
            system_prompt="System prompt test",
            memory_context="",
            transcript="",
            scheduled_description="Check https://example.com/page every day; notify if the new date appears, otherwise stay silent",
            scheduled_type="periodic",
            timezone_str="Europe/Budapest",
            watch_mode=True,
        )

    assert reply == "Végre kikerült a 2027-es dátum! 🎉"


@pytest.mark.asyncio
async def test_generate_scheduled_reply_watch_mode_returns_fetch_failure_without_followup():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    client = LLMClient(p, StateManager("test.json"))
    calls = []

    async def mock_call_genai(api_key, model_name, contents, **kwargs):
        calls.append(contents[0])
        return "<FETCH_URL:https://example.com/page>", 10, 5

    with patch.object(client, "_call_genai", AsyncMock(side_effect=mock_call_genai)), \
         patch.object(client, "_run_web_tools_detailed", AsyncMock(return_value=(
             "Could not fetch https://example.com/page: HTTP 404.",
             [("https://example.com/page", "HTTP 404")],
         ))):
        result = await client.generate_scheduled_reply_result(
            system_prompt="System prompt test",
            memory_context="",
            transcript="",
            scheduled_description="Check https://example.com/page and notify if the date appears",
            scheduled_type="periodic",
            timezone_str="Europe/Budapest",
            watch_mode=True,
        )

    assert result.text is None
    assert result.fetch_failure == "https://example.com/page: HTTP 404"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_run_web_tools_detailed_collects_fetch_failure_reason():
    p = Params()
    client = LLMClient(p, StateManager("test.json"))

    class _FetchFailure(str):
        error = "HTTP 503"

    async def fake_fetch(session, url, max_chars=8000):
        return _FetchFailure("")

    with patch.object(client, "_get_session", AsyncMock(return_value=object())), \
         patch("llm.fetch_url", side_effect=fake_fetch):
        block, failures = await client._run_web_tools_detailed([], [("https://example.com/down", False)])

    assert failures == [("https://example.com/down", "HTTP 503")]
    assert "Could not fetch https://example.com/down: HTTP 503." in block


def test_extract_poll_hungarian_with_intro_text():
    from llm import extract_poll
    text = """Srácok, Norbi este repülőtér + hotel Akossal, holnap meg Birmingham — szerintetek ki fogja előbb feladni a sorozást: ő vagy Misa? 😏

<POLL>
Question: Ki bírja tovább a birminghami sorozást?
Options:
- Norbi
- Misa
- GGabor
- Santha Gergő
</POLL>"""
    cleaned, spec = extract_poll(text)
    assert cleaned == "Srácok, Norbi este repülőtér + hotel Akossal, holnap meg Birmingham — szerintetek ki fogja előbb feladni a sorozást: ő vagy Misa? 😏"
    assert spec is not None
    assert spec["question"] == "Ki bírja tovább a birminghami sorozást?"
    assert spec["options"] == ["Norbi", "Misa", "GGabor", "Santha Gergő"]


def test_extract_poll_english_standard():
    from llm import extract_poll
    text = """<POLL>
Question: What is your favorite programming language?
Options:
- Python
- Rust
- Go
</POLL>"""
    cleaned, spec = extract_poll(text)
    assert cleaned == ""
    assert spec is not None
    assert spec["question"] == "What is your favorite programming language?"
    assert spec["options"] == ["Python", "Rust", "Go"]


def test_extract_poll_without_prefix_and_numbered_options():
    from llm import extract_poll
    text = """Hova menjünk ebédelni?

<POLL>
Melyik étterem legyen mára?
1. Burger King
2. Wasabi
3. Pizza Forte
</POLL>

Szavazzatok délután 1-ig!"""
    cleaned, spec = extract_poll(text)
    assert "Hova menjünk ebédelni?" in cleaned
    assert "Szavazzatok délután 1-ig!" in cleaned
    assert "<POLL>" not in cleaned
    assert "</POLL>" not in cleaned
    assert spec is not None
    assert spec["question"] == "Melyik étterem legyen mára?"
    assert spec["options"] == ["Burger King", "Wasabi", "Pizza Forte"]


def test_extract_poll_malformed_and_unclosed():
    from llm import extract_poll
    # Single option -> invalid poll
    text = "Hello! <POLL>\nQuestion: Single option?\n- Only me\n</POLL>"
    cleaned, spec = extract_poll(text)
    assert cleaned == "Hello!"
    assert spec is None

    # Unclosed poll tag
    text2 = "Hello! <POLL>\nQuestion: Valid question?\n- Opt 1\n- Opt 2"
    cleaned2, spec2 = extract_poll(text2)
    assert cleaned2 == "Hello!"
    assert spec2 is not None
    assert spec2["question"] == "Valid question?"
    assert spec2["options"] == ["Opt 1", "Opt 2"]


def test_extract_poll_deduplication_and_limits():
    from llm import extract_poll
    text = """<POLL>
Question: """ + ("Q" * 400) + """
Options:
- 'Apple'
- "Banana"
- Apple
""" + "\n".join([f"- Option {i}" for i in range(15)]) + """
</POLL>"""
    cleaned, spec = extract_poll(text)
    assert spec is not None
    assert len(spec["question"]) == 300
    # Deduplicated 'Apple', max 10 options
    assert len(spec["options"]) == 10
    assert spec["options"][0] == "Apple"
    assert spec["options"][1] == "Banana"
    assert spec["options"][2] == "Option 0"


def test_extract_forget_structured():
    from llm import extract_forget
    text = """Már el is felejtettem! 😉
<FORGET>
Facts to Discard:
- Alice: Lives in Berlin
- Bob
Facts to Update:
- Topic: Charlie
  Content: Senior frontend developer
Dynamics to Discard:
- Alice & Bob
Jokes to Discard:
- Tab War
</FORGET>
Semmi ilyenre nem emlékszem!"""

    cleaned, spec = extract_forget(text)
    assert "<FORGET>" not in cleaned
    assert "</FORGET>" not in cleaned
    assert "Már el is felejtettem! 😉" in cleaned
    assert "Semmi ilyenre nem emlékszem!" in cleaned
    assert spec is not None
    assert spec["clear_all"] is False
    assert spec["facts_to_discard"] == ["Alice: Lives in Berlin", "Bob"]
    assert spec["facts_to_update"] == [{"topic": "Charlie", "content": "Senior frontend developer"}]
    assert spec["dynamics_to_discard"] == ["Alice & Bob"]
    assert spec["jokes_to_discard"] == ["Tab War"]


def test_extract_forget_all():
    from llm import extract_forget
    text = "Teljes amnézia!\n<FORGET>\nALL\n</FORGET>"
    cleaned, spec = extract_forget(text)
    assert cleaned == "Teljes amnézia!"
    assert spec["clear_all"] is True

    text2 = "<FORGET:all>"
    cleaned2, spec2 = extract_forget(text2)
    assert cleaned2 == ""
    assert spec2["clear_all"] is True


def test_extract_forget_inline_and_bullets():
    from llm import extract_forget
    text = "Rendben! <FORGET:Berlin>\nViszlát!"
    cleaned, spec = extract_forget(text)
    assert "<FORGET" not in cleaned
    assert "Rendben!" in cleaned
    assert "Viszlát!" in cleaned
    assert "Berlin" in spec["raw_targets"]

    text2 = """<FORGET>
- Alice moved to Berlin
- Pineapple pizza
</FORGET>"""
    cleaned2, spec2 = extract_forget(text2)
    assert spec2["raw_targets"] == ["Alice moved to Berlin", "Pineapple pizza"]


@pytest.mark.asyncio
async def test_curate_forget_genai():
    p = Params()
    p.model_name = "gemini-2.5-flash"
    p.model_api_base = ""
    s = StateManager("test.json")
    client = LLMClient(p, s)

    mock_output = """```json
{
  "clear_all": false,
  "facts_to_discard": ["Alice"],
  "facts_to_update": [{"topic": "Bob", "content": "Lives in Munich"}],
  "dynamics_to_discard": ["Alice & Bob"],
  "jokes_to_discard": ["Berlin Wall"]
}
```"""
    with patch.object(client, "_call_genai", AsyncMock(return_value=(mock_output, 100, 40))):
        res = await client.curate_forget(
            current_memories={"memories": [], "dynamics": [], "inside_jokes": []},
            forget_request_text="Felejtsd el Berlint és Alice-t!",
            sender_name="Bob",
            recent_transcript="Bob: felejtsd el Alice-t",
        )
        assert res["clear_all"] is False
        assert res["facts_to_discard"] == ["Alice"]
        assert res["facts_to_update"] == [{"topic": "Bob", "content": "Lives in Munich"}]
        assert res["dynamics_to_discard"] == ["Alice & Bob"]
        assert res["jokes_to_discard"] == ["Berlin Wall"]


@pytest.mark.asyncio
async def test_curate_forget_openai():
    p = Params()
    p.model_name = "custom-llm"
    p.model_api_base = "https://custom.api.com"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    mock_output = json.dumps({
        "clear_all": True,
        "facts_to_discard": [],
        "facts_to_update": [],
        "dynamics_to_discard": [],
        "jokes_to_discard": [],
    })
    with patch.object(client, "_call_openai_compatible", AsyncMock(return_value=(mock_output, 80, 25))):
        res = await client.curate_forget(
            current_memories={"memories": [], "dynamics": [], "inside_jokes": []},
            forget_request_text="Töröld az összes emléked!",
            sender_name="Admin",
        )
        assert res["clear_all"] is True


@pytest.mark.asyncio
async def test_curate_forget_failure_returns_none():
    p = Params()
    p.model_name = "custom-llm"
    p.model_api_base = "https://custom.api.com"
    s = StateManager("test.json")
    client = LLMClient(p, s)

    # Unparseable response -> None, so the caller can keep an inline spec
    with patch.object(client, "_call_openai_compatible", AsyncMock(return_value=("no json here", 10, 5))):
        res = await client.curate_forget(
            current_memories={"memories": [], "dynamics": [], "inside_jokes": []},
            forget_request_text="Felejtsd el Berlint!",
            sender_name="Bob",
        )
        assert res is None

    # Model call failure -> None
    with patch.object(client, "_call_openai_compatible", AsyncMock(side_effect=RuntimeError("boom"))):
        res = await client.curate_forget(
            current_memories={"memories": [], "dynamics": [], "inside_jokes": []},
            forget_request_text="Felejtsd el Berlint!",
            sender_name="Bob",
        )
        assert res is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("legyen vertikális videó, ne horizontális", "9:16"),
        ("vertical video, not horizontal", "9:16"),
        ("ne legyen vízszintes", "9:16"),
        ("legyen álló formátumú", "9:16"),
        ("nem vertikális, hanem vízszintes", "16:9"),
        ("horizontal landscape video", "16:9"),
        ("legyen négyzet alakú", "1:1"),
        ("nem 16:9, hanem 9:16", "9:16"),
        ("ne 16:9 legyen", "9:16"),
        ("csinálj egy videót", None),
        ("vertical or horizontal", None),
        ("not square", None),
    ],
)
def test_infer_video_ratio_from_text(text, expected):
    assert infer_video_ratio_from_text(text) == expected


@pytest.mark.parametrize(
    ("width", "height", "rotation", "expected"),
    [
        (1920, 1080, 0, "16:9"),
        (1080, 1920, 0, "9:16"),
        (640, 480, 0, "4:3"),
        (480, 640, 0, "3:4"),
        (1080, 1080, 0, "1:1"),
        (2560, 1080, 0, "21:9"),
        (1920, 1080, 90, "9:16"),
        (1920, 1080, -270, "9:16"),
        (640, 480, 180, "4:3"),
        (0, 1080, 0, None),
    ],
)
def test_select_video_aspect_ratio(width, height, rotation, expected):
    assert select_video_aspect_ratio(width, height, rotation) == expected


@pytest.mark.asyncio
async def test_probe_video_aspect_ratio_uses_display_rotation():
    payload = json.dumps({
        "streams": [{
            "width": 320,
            "height": 240,
            "side_data_list": [{"rotation": 90}],
        }]
    }).encode()
    with patch("llm.shutil.which", return_value="/usr/bin/ffprobe"), \
         patch("llm._run_ffmpeg_command", AsyncMock(return_value=(0, payload, b""))):
        assert await probe_video_aspect_ratio(b"rotated-video") == "3:4"


def test_video_prompt_maps_orientation_and_uses_configured_defaults():
    p = Params()
    s = StateManager("test.json")
    s.set_video_duration(8)
    s.set_video_ratio("9:16")
    client = LLMClient(p, s)

    static = client._build_static_instructions()
    assert "vertical/portrait/tall" in static
    assert "horizontal/landscape/wide" in static
    assert "configured defaults (8 seconds, 9:16)" in static
    assert static.count("plain-text reply does NOT start any generation") == 2
    assert "A plain-text reply never triggers image or video generation" in static


@pytest.mark.asyncio
async def test_evaluate_and_reply_appends_correction_instruction():
    p = Params()
    p.model_name = "small-model"
    p.model_api_base = "https://example.com/api/v1"
    p.model_api_key = "k"
    client = LLMClient(p, StateManager("test.json"))
    call = AsyncMock(return_value=("Szia!", 10, 5))

    with patch.object(client, "_call_openai_compatible", call):
        text, reaction, media_spec, schedule_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=True,
            correction_instruction="MUST output <GENERATE_VIDEO> now",
        )

    assert text == "Szia!"
    prompt = call.call_args.kwargs["messages"][1]["content"]
    assert "[Correction Required]" in prompt
    assert "MUST output <GENERATE_VIDEO> now" in prompt


def test_extract_generate_video():
    p = Params()
    client = LLMClient(p, StateManager("test.json"))

    text = """Check this out!
<GENERATE_VIDEO>
Prompt: Edit @Video1 into a watercolor painting
Caption: Itt a vizesfestés!
Status: Festem a vizesfestést, egy pillanat!
Source: 1042
Mode: modify
Duration: 12
Ratio: 9:16
Reference Images: 100, 200
Reference Videos: reply
Reference Audios: https://example.com/voice.mp3
</GENERATE_VIDEO>
Hope you like it!"""
    cleaned, spec = client._extract_generate_video(text)
    assert "Check this out!" in cleaned
    assert "Hope you like it!" in cleaned
    assert "<GENERATE_VIDEO>" not in cleaned
    assert spec is not None
    assert spec["type"] == "video"
    assert spec["prompt"] == "Edit @Video1 into a watercolor painting"
    assert spec["caption"] == "Itt a vizesfestés!"
    assert spec["status"] == "Festem a vizesfestést, egy pillanat!"
    assert spec["source"] == "1042"
    assert spec["mode"] == "modify"
    assert spec["duration"] == 12
    assert spec["duration_explicit"] is True
    assert spec["ratio"] == "9:16"
    assert spec["reference_images"] == ["100", "200"]
    assert spec["reference_videos"] == ["reply"]
    assert spec["reference_audios"] == ["https://example.com/voice.mp3"]

    # Defaults apply when omitted; invalid overrides fall back to defaults.
    cleaned, spec = client._extract_generate_video(
        "<GENERATE_VIDEO>\nPrompt: @Image1 surfing\nCaption: cap\n</GENERATE_VIDEO>"
    )
    assert cleaned == ""
    assert spec["duration"] == 6
    assert spec["duration_explicit"] is False
    assert spec["ratio"] == "16:9"
    assert spec["source"] == "new"
    assert spec["mode"] == "generate"
    assert spec["reference_images"] == []

    _, spec = client._extract_generate_video(
        "<GENERATE_VIDEO>\nPrompt: x\nDuration: 3\nRatio: 7:5\n</GENERATE_VIDEO>"
    )
    assert spec["duration"] == 4
    assert spec["ratio"] == "16:9"

    _, spec = client._extract_generate_video(
        "<GENERATE_VIDEO>\nPrompt: x\nDuration: 99\nRatio: 9:16\n</GENERATE_VIDEO>"
    )
    assert spec["duration"] == 30
    assert spec["ratio"] == "9:16"

    _, spec = client._extract_generate_video(
        "<GENERATE_VIDEO>\nPrompt: x\nRatio: vertical, not horizontal\n</GENERATE_VIDEO>"
    )
    assert spec["ratio"] == "9:16"

    # Transcript annotation dialect ([Generated Video: prompt] caption)
    cleaned, spec = client._extract_generate_video("[Generated Video: A surfing cat] Szia!")
    assert cleaned == ""
    assert spec["type"] == "video"
    assert spec["prompt"] == "A surfing cat"
    assert spec["caption"] == "Szia!"
    assert spec["source"] == "new" and spec["mode"] == "generate"
    assert spec["duration_explicit"] is False


def test_sanitize_reply_text_strips_generate_video_markup():
    assert sanitize_reply_text("<GENERATE_VIDEO>\nPrompt: x\nCaption: y\n</GENERATE_VIDEO>") == ""
    assert sanitize_reply_text("Szia! <GENERATE_VIDEO>\nPrompt: x") == "Szia!"
    assert sanitize_reply_text("[Generated Video: A surfing cat] Szia!") == "Szia!"
    assert sanitize_reply_text("[Video 12s] Szia!") == "Szia!"


@pytest.mark.asyncio
async def test_evaluate_and_reply_returns_video_spec():
    p = Params()
    p.model_name = "m"
    p.model_api_base = "https://api.test/v1"
    p.model_api_key = "k"
    client = LLMClient(p, StateManager("test.json"))
    raw = (
        "Szia!\n<GENERATE_VIDEO>\nPrompt: A dancing robot\nCaption: Táncol a robot!\n"
        "Source: new\nMode: generate\nDuration: 8\nRatio: 1:1\n</GENERATE_VIDEO>"
    )
    with patch.object(client, "_call_openai_compatible", AsyncMock(return_value=(raw, 10, 5))):
        text, reaction, media_spec, sched_spec = await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
            talkativeness=5,
        )
    assert text == "Szia!"
    assert reaction is None
    assert sched_spec is None
    assert media_spec is not None
    assert media_spec["type"] == "video"
    assert media_spec["prompt"] == "A dancing robot"
    assert media_spec["duration"] == 8
    assert media_spec["duration_explicit"] is True
    assert media_spec["ratio"] == "1:1"


@pytest.mark.asyncio
async def test_describe_and_reply_image_returns_video_spec():
    p = Params()
    p.model_name = "m"
    client = LLMClient(p, StateManager("test.json"))
    raw = (
        "<IMAGE_DESCRIPTION>A red bicycle</IMAGE_DESCRIPTION>"
        "<GENERATE_VIDEO>\nPrompt: Animate @Image1\nCaption: Mozog a bicikli!\n"
        "Mode: generate\nSource: new\nReference Images: reply\n</GENERATE_VIDEO>"
    )
    with patch.object(client, "_call_vision_model", AsyncMock(return_value=(raw, 10, 5))):
        text, reaction, media_spec, desc, sched_spec = await client.describe_and_reply_image(
            system_prompt="sys",
            memory_context="mem",
            transcript="trans",
            bot_username="pletykas_bot",
            is_direct_trigger=False,
            talkativeness=5,
            image_bytes=b"fake",
            caption="animate this",
        )
    assert text is None
    assert media_spec is not None
    assert media_spec["type"] == "video"
    assert media_spec["reference_images"] == ["reply"]
    assert desc == "A red bicycle"


@pytest.mark.asyncio
async def test_generate_video_submits_polls_and_downloads():
    p = Params()
    p.group_chat_id = -1001941958689
    p.model_api_key = "or-key"
    client = LLMClient(p, StateManager("test.json"))

    polling_url = "https://openrouter.ai/api/v1/videos/job-1"
    content_url = "https://openrouter.ai/api/v1/videos/job-1/content?index=0"
    submit_resp = _video_response(
        202,
        json.dumps({"id": "job-1", "polling_url": polling_url, "status": "pending"}),
    )
    poll_resp_1 = _video_response(200, json.dumps({"id": "job-1", "status": "in_progress"}))
    poll_resp_2 = _video_response(
        200,
        json.dumps({
            "id": "job-1",
            "status": "completed",
            "unsigned_urls": [content_url],
            "urls": ["https://signed.example/secret-link"],
        }),
    )
    content_resp = _video_response(200, data=b"mp4-bytes")
    session = _video_session(submit_resp, [poll_resp_1, poll_resp_2], content_resp)

    with patch.object(client, "_get_session", AsyncMock(return_value=session)), \
         patch("llm.asyncio.sleep", AsyncMock()) as mock_sleep:
        result = await client.generate_video("A cat surfing", safety_identifier="133687316")

    assert result == b"mp4-bytes"
    assert mock_sleep.await_count == 2

    post_kwargs = session.post.call_args.kwargs
    assert session.post.call_args.args[0] == "https://openrouter.ai/api/v1/videos"
    assert post_kwargs["allow_redirects"] is False
    payload = post_kwargs["json"]
    assert payload == {
        "model": "meta/muse-video-2",
        "prompt": "A cat surfing",
        "duration": 6,
        "aspect_ratio": "16:9",
        "resolution": "720p",
        "task": "generate",
        "safety_identifier": "133687316",
        "user": "133687316",
    }
    headers = post_kwargs["headers"]
    assert headers["Authorization"] == "Bearer or-key"
    assert headers["HTTP-Referer"] == "https://github.com/nonoo/pletykas-telegram-bot/"
    assert headers["X-OpenRouter-Title"] == "Pletykas"

    get_calls = session.get.call_args_list
    assert [c.args[0] for c in get_calls] == [polling_url, polling_url, content_url]
    for call in get_calls:
        assert call.kwargs["allow_redirects"] is False
        assert call.kwargs["headers"]["Authorization"] == "Bearer or-key"

    debug_text = client.state.debug_log.dump()
    assert "VIDEO REQUEST: https://openrouter.ai/api/v1/videos" in debug_text
    assert "signed.example" not in debug_text


@pytest.mark.asyncio
async def test_normalize_video_for_meta_preserves_audio_and_constraints():
    captured_cmd = []

    async def fake_run_ffmpeg(cmd, timeout=90):
        if cmd[0] == "ffprobe":
            return 0, b"0\n", b""
        captured_cmd.extend(cmd)
        with open(cmd[-1], "wb") as f:
            f.write(b"normalized-video")
        return 0, b"", b""

    with patch("llm.shutil.which", return_value="/usr/bin/ffmpeg"), \
         patch("llm._probe_media_duration", AsyncMock(return_value=10.0)), \
         patch("llm._run_ffmpeg_command", side_effect=fake_run_ffmpeg):
        result, has_audio = await normalize_video_for_meta_with_audio_info(
            b"source-video", "9:16"
        )

    assert result == b"normalized-video"
    assert has_audio is True
    assert "-an" not in captured_cmd
    assert captured_cmd[captured_cmd.index("-map") + 1] == "0:v:0"
    assert "0:a:0?" in captured_cmd
    assert captured_cmd[captured_cmd.index("-c:a") + 1] == "aac"
    vf = captured_cmd[captured_cmd.index("-vf") + 1]
    assert "scale=720:1280" in vf
    assert "fps=24" in vf
    assert "setpts=PTS-STARTPTS" in vf
    assert captured_cmd[captured_cmd.index("-af") + 1] == "asetpts=PTS-STARTPTS"


@pytest.mark.asyncio
async def test_generate_video_uses_stored_default_settings():
    p = Params()
    p.model_api_key = "or-key"
    s = StateManager("test.json")
    s.set_video_duration(11)
    s.set_video_ratio("4:3")
    client = LLMClient(p, s)

    _, spec = client._extract_generate_video(
        "<GENERATE_VIDEO>\nPrompt: A stored-default clip\n</GENERATE_VIDEO>"
    )
    assert spec["duration"] == 11
    assert spec["ratio"] == "4:3"

    polling_url = "https://openrouter.ai/api/v1/videos/job-stored"
    content_url = "https://openrouter.ai/api/v1/videos/job-stored/content?index=0"
    submit_resp = _video_response(
        202,
        json.dumps({"id": "job-stored", "polling_url": polling_url, "status": "pending"}),
    )
    done_resp = _video_response(
        200,
        json.dumps({"id": "job-stored", "status": "completed", "unsigned_urls": [content_url]}),
    )
    session = _video_session(submit_resp, [done_resp], _video_response(200, data=b"mp4-stored"))

    with patch.object(client, "_get_session", AsyncMock(return_value=session)), \
         patch("llm.asyncio.sleep", AsyncMock()):
        result = await client.generate_video("A stored-default clip")

    assert result == b"mp4-stored"
    payload = session.post.call_args.kwargs["json"]
    assert payload["duration"] == 11
    assert payload["aspect_ratio"] == "4:3"


@pytest.mark.asyncio
async def test_generate_video_uses_default_duration_with_reference_video_when_omitted():
    p = Params()
    p.model_api_key = "or-key"
    s = StateManager("test.json")
    s.set_video_duration(8)
    client = LLMClient(p, s)

    polling_url = "https://openrouter.ai/api/v1/videos/job-ref-duration"
    content_url = "https://openrouter.ai/api/v1/videos/job-ref-duration/content?index=0"
    submit_resp = _video_response(
        202,
        json.dumps({"id": "job-ref-duration", "polling_url": polling_url, "status": "pending"}),
    )
    done_resp = _video_response(
        200,
        json.dumps({
            "id": "job-ref-duration",
            "status": "completed",
            "unsigned_urls": [content_url],
        }),
    )
    session = _video_session(submit_resp, [done_resp], _video_response(200, data=b"mp4-ref"))

    with patch.object(client, "_get_session", AsyncMock(return_value=session)), \
         patch("llm.asyncio.sleep", AsyncMock()), \
         patch("llm.probe_video_aspect_ratio", AsyncMock(return_value="4:3")), \
         patch(
             "llm.normalize_video_for_meta_with_audio_info",
             AsyncMock(return_value=(b"norm-video", True)),
         ):
        result = await client.generate_video(
            "Edit @Video1",
            mode="modify",
            reference_videos=[b"raw-video"],
        )

    assert result == b"mp4-ref"
    payload = session.post.call_args.kwargs["json"]
    assert payload["duration"] == 8
    assert payload["task"] == "edit"


@pytest.mark.asyncio
async def test_generate_video_overrides_and_reference_media():
    p = Params()
    p.model_api_key = "or-key"
    client = LLMClient(p, StateManager("test.json"))

    polling_url = "https://openrouter.ai/api/v1/videos/job-2"
    content_url = "https://openrouter.ai/api/v1/videos/job-2/content?index=0"
    submit_resp = _video_response(
        202,
        json.dumps({"id": "job-2", "polling_url": polling_url, "status": "pending"}),
    )
    done_resp = _video_response(
        200,
        json.dumps({"id": "job-2", "status": "completed", "unsigned_urls": [content_url]}),
    )
    session = _video_session(submit_resp, [done_resp], _video_response(200, data=b"edited-mp4"))

    image_bytes = _tiny_png("red")
    with patch.object(client, "_get_session", AsyncMock(return_value=session)), \
         patch("llm.asyncio.sleep", AsyncMock()), \
         patch("llm.probe_video_aspect_ratio", AsyncMock(return_value="4:3")) as mock_probe_v, \
         patch("llm.normalize_video_for_meta_with_audio_info", AsyncMock(return_value=(b"norm-video", True))) as mock_norm_v, \
         patch("llm.normalize_audio_for_meta", AsyncMock(return_value=b"norm-audio")) as mock_norm_a:
        result = await client.generate_video(
            "Edit @Video1 with @Image1 and @Audio1",
            duration=12,
            ratio="9:16",
            mode="modify",
            reference_images=[image_bytes],
            reference_videos=[b"raw-video"],
            reference_audios=[b"raw-audio"],
            safety_identifier="42",
        )

    assert result == b"edited-mp4"
    mock_probe_v.assert_awaited_once_with(b"raw-video")
    mock_norm_v.assert_awaited_once_with(b"raw-video", "4:3")
    mock_norm_a.assert_awaited_once_with(b"raw-audio")
    payload = session.post.call_args.kwargs["json"]
    assert payload["duration"] == 12
    assert payload["aspect_ratio"] == "4:3"
    assert payload["task"] == "edit"
    assert payload["prompt"] == (
        "Edit @Video1 with @Image1 and @Audio1\n"
        "Keep @Video1's original audio unchanged."
    )
    refs = payload["input_references"]
    assert [r["type"] for r in refs] == ["image_url", "video_url", "audio_url"]
    assert refs[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    video_b64 = refs[1]["video_url"]["url"].split(",", 1)[1]
    audio_b64 = refs[2]["audio_url"]["url"].split(",", 1)[1]
    assert base64.b64decode(video_b64) == b"norm-video"
    assert base64.b64decode(audio_b64) == b"norm-audio"
    assert payload["safety_identifier"] == "42"

    debug_text = client.state.debug_log.dump()
    assert "<data URL" in debug_text
    assert video_b64 not in debug_text
    assert audio_b64 not in debug_text


@pytest.mark.asyncio
async def test_generate_video_adds_audio_keep_line_only_for_videos_with_audio():
    p = Params()
    p.model_api_key = "or-key"
    client = LLMClient(p, StateManager("test.json"))

    polling_url = "https://openrouter.ai/api/v1/videos/job-audio-refs"
    content_url = "https://openrouter.ai/api/v1/videos/job-audio-refs/content?index=0"
    submit_resp = _video_response(
        202,
        json.dumps({"id": "job-audio-refs", "polling_url": polling_url, "status": "pending"}),
    )
    done_resp = _video_response(
        200,
        json.dumps({
            "id": "job-audio-refs",
            "status": "completed",
            "unsigned_urls": [content_url],
        }),
    )
    session = _video_session(submit_resp, [done_resp], _video_response(200, data=b"mp4"))

    with patch.object(client, "_get_session", AsyncMock(return_value=session)), \
         patch("llm.asyncio.sleep", AsyncMock()), \
         patch("llm.probe_video_aspect_ratio", AsyncMock(return_value="16:9")), \
         patch(
             "llm.normalize_video_for_meta_with_audio_info",
             AsyncMock(side_effect=[(b"norm-video-1", True), (b"norm-video-2", False)]),
         ):
        await client.generate_video(
            "Use @Video1 and @Video2",
            reference_videos=[b"video-with-audio", b"silent-video"],
        )

    payload = session.post.call_args.kwargs["json"]
    assert payload["aspect_ratio"] == "16:9"
    assert payload["prompt"] == (
        "Use @Video1 and @Video2\n"
        "Keep @Video1's original audio unchanged."
    )


@pytest.mark.asyncio
async def test_generate_video_failed_job_maps_safety_block():
    p = Params()
    p.model_api_key = "or-key"
    client = LLMClient(p, StateManager("test.json"))

    polling_url = "https://openrouter.ai/api/v1/videos/job-3"
    submit_resp = _video_response(
        202,
        json.dumps({"id": "job-3", "polling_url": polling_url, "status": "pending"}),
    )
    failed_resp = _video_response(
        200,
        json.dumps({
            "id": "job-3",
            "status": "failed",
            "error": "Generated video rejected by content moderation.",
        }),
    )
    session = _video_session(submit_resp, [failed_resp])

    with patch.object(client, "_get_session", AsyncMock(return_value=session)), \
         patch("llm.asyncio.sleep", AsyncMock()):
        with pytest.raises(VideoSafetyBlockedError):
            await client.generate_video("bad prompt", safety_identifier="7")


@pytest.mark.asyncio
async def test_generate_video_rejects_unexpected_polling_host():
    p = Params()
    p.model_api_key = "or-key"
    client = LLMClient(p, StateManager("test.json"))

    submit_resp = _video_response(
        202,
        json.dumps({
            "id": "job-4",
            "polling_url": "https://evil.example/api/v1/videos/job-4",
            "status": "pending",
        }),
    )
    session = _video_session(submit_resp, [])

    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        with pytest.raises(VideoGenerationError):
            await client.generate_video("test", safety_identifier="8")
    session.get.assert_not_called()


def _video_response(status, text="", data=b""):
    return MagicMock(
        status=status,
        text=AsyncMock(return_value=text),
        read=AsyncMock(return_value=data),
    )


def _video_ctx(resp):
    return AsyncMock(
        __aenter__=AsyncMock(return_value=resp),
        __aexit__=AsyncMock(return_value=False),
    )


def _video_session(post_resp, poll_resps, content_resp=None):
    session = MagicMock()
    session.post = MagicMock(side_effect=lambda url, **kw: _video_ctx(post_resp))
    gets = list(poll_resps)
    if content_resp is not None:
        gets.append(content_resp)
    session.get = MagicMock(side_effect=lambda url, **kw: _video_ctx(gets.pop(0)))
    return session


def _tiny_png(color: str = "red") -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _embedding_resp(status, body):
    return MagicMock(status=status, text=AsyncMock(return_value=body))


def _fake_session(post_impl):
    """Session whose post() delegates to post_impl(url, **kwargs) -> response object."""
    session = MagicMock()

    def post(url, **kwargs):
        resp = post_impl(url, **kwargs)
        # __aexit__ must return falsy (like aiohttp) so exceptions raised inside the block propagate.
        return AsyncMock(__aenter__=AsyncMock(return_value=resp), __aexit__=AsyncMock(return_value=False))

    session.post = MagicMock(side_effect=post)
    return session


def _embed_client(dim=0, api_base="https://api.test"):
    p = Params()
    p.model_api_base = api_base
    p.model_api_key = "k"
    p.model_embed_dim = dim
    s = StateManager("test.json")
    return LLMClient(p, s)


@pytest.mark.asyncio
async def test_embed_texts_happy_path_sorted_and_dimensions():
    body = json.dumps({"data": [
        {"index": 1, "embedding": [0.0, 1.0]},
        {"index": 0, "embedding": [1.0, 0.0]},
    ]})
    client = _embed_client(dim=0)
    session = _fake_session(lambda url, **kw: _embedding_resp(200, body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        vectors = await client.embed_texts(["first", "second"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]  # sorted by index even when data arrives out of order
    assert session.post.call_args.args[0] == "https://api.test/embeddings"
    payload = session.post.call_args.kwargs["json"]
    assert payload["model"] == "google/gemini-embedding-2"
    assert payload["input"] == ["first", "second"]
    assert "dimensions" not in payload

    client_dim = _embed_client(dim=768)
    session_dim = _fake_session(lambda url, **kw: _embedding_resp(200, body))
    with patch.object(client_dim, "_get_session", AsyncMock(return_value=session_dim)):
        await client_dim.embed_texts(["first", "second"])
    assert session_dim.post.call_args.kwargs["json"]["dimensions"] == 768


@pytest.mark.asyncio
async def test_embed_texts_degraded_paths_return_empty():
    client = _embed_client()

    # Count mismatch (1 vector for 2 texts) -> []
    session = _fake_session(lambda url, **kw: _embedding_resp(200, json.dumps({"data": [{"index": 0, "embedding": [1.0]}]})))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        assert await client.embed_texts(["a", "b"]) == []

    # HTTP 500 -> []
    session = _fake_session(lambda url, **kw: _embedding_resp(500, "server error"))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        assert await client.embed_texts(["a"]) == []

    # Empty input -> [] without any HTTP call
    session = _fake_session(lambda url, **kw: _embedding_resp(200, "{}"))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        assert await client.embed_texts([]) == []
    session.post.assert_not_called()

    # No embed api_base anywhere -> [] (fail fast, no malformed URL request)
    client_no_base = _embed_client(api_base="")
    session = _fake_session(lambda url, **kw: _embedding_resp(200, "{}"))
    with patch.object(client_no_base, "_get_session", AsyncMock(return_value=session)):
        assert await client_no_base.embed_texts(["a"]) == []
    session.post.assert_not_called()


@pytest.mark.asyncio
async def test_embed_texts_timeout_uses_5s_budget():
    client = _embed_client()

    def post_impl(url, **kw):
        raise asyncio.TimeoutError()

    session = _fake_session(post_impl)
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        assert await client.embed_texts(["x"]) == []
    assert session.post.call_args.kwargs["timeout"].total == 5


@pytest.mark.asyncio
async def test_embed_texts_chunks_batches_over_64():
    client = _embed_client()
    texts = [f"t{i}" for i in range(130)]

    calls = []

    def post_impl(url, **kw):
        payload = kw["json"]
        calls.append(payload["input"])
        body = json.dumps({"data": [
            {"index": i, "embedding": [float(len(t))]} for i, t in enumerate(payload["input"])
        ]})
        return _embedding_resp(200, body)

    session = _fake_session(post_impl)
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        vectors = await client.embed_texts(texts)

    # Split into provider-safe chunks, preserving input order across chunks
    assert [len(c) for c in calls] == [64, 64, 2]
    assert calls[0] + calls[1] + calls[2] == texts
    assert vectors == [[float(len(t))] for t in texts]

    # A failing chunk aborts the whole embed (no further requests)
    fail_calls = []

    def post_fail_second(url, **kw):
        fail_calls.append(kw["json"]["input"])
        if len(fail_calls) == 2:
            return _embedding_resp(500, "boom")
        n = len(kw["json"]["input"])
        body = json.dumps({"data": [{"index": i, "embedding": [1.0]} for i in range(n)]})
        return _embedding_resp(200, body)

    session2 = _fake_session(post_fail_second)
    with patch.object(client, "_get_session", AsyncMock(return_value=session2)):
        assert await client.embed_texts(texts) == []
    assert len(fail_calls) == 2


@pytest.mark.asyncio
async def test_chat_timeout_applied_and_curation_exempt():
    client = _embed_client()
    chat_body = json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    session = _fake_session(lambda url, **kw: _embedding_resp(200, chat_body))
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        await client.evaluate_and_reply(
            system_prompt="sys",
            memory_context="mem",
            transcript="tr",
            bot_username="bot",
            is_direct_trigger=True,
            talkativeness=5,
        )
        assert session.post.call_args.kwargs["timeout"].total == 10

        await client.curate_memory({"memories": [], "dynamics": [], "inside_jokes": []}, "transcript")
        assert "timeout" not in session.post.call_args.kwargs


@pytest.mark.asyncio
async def test_chat_timeout_error_propagates_from_transport():
    client = _embed_client()

    def post_impl(url, **kw):
        raise asyncio.TimeoutError()

    session = _fake_session(post_impl)
    with patch.object(client, "_get_session", AsyncMock(return_value=session)):
        with pytest.raises(asyncio.TimeoutError):
            await client._call_openai_compatible(
                "https://api.test", "k", "model", [{"role": "user", "content": "hi"}],
                timeout_sec=10,
            )
