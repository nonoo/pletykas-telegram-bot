import asyncio
import base64
import json
import logging
from datetime import datetime, timedelta, timezone
import html
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from deepmem import DeepMemoryIndex
from handlers import BotHandlers, _compute_archive_candidates, _detect_requested_media_kind, is_repeated_message, normalize_message_text
from llm import LLMClient, ImageSafetyBlockedError, ScheduledReplyResult, VideoSafetyBlockedError
from memory import MemoryManager
from params import Params
from state import StateManager
from telegram import ReactionTypeEmoji
from telegram.constants import ChatAction


@pytest.fixture
def test_setup():
    with tempfile.TemporaryDirectory() as td:
        sf = os.path.join(td, "state.json")
        mf = os.path.join(td, "mem.json")
        p = Params()
        p.bot_token = "123:ABC"
        p.group_chat_id = -1001234567890
        p.admin_user_ids = [999, 888]
        p.model_api_key = "test-key"

        s = StateManager(sf, group_chat_id=-1001234567890)
        s.load()

        m = MemoryManager(mf)
        m.load()

        llm = LLMClient(p, s)
        handlers = BotHandlers(p, s, m, llm)
        # Bind the deep store and the embedding sidecar to the temp dir: the
        # constructor's defaults are repo-relative and would clobber live files.
        handlers.deep_memory = MemoryManager(os.path.join(td, "deep.json"))
        handlers.deep_index = DeepMemoryIndex(os.path.join(td, "deep-embeddings.json"), embed_model="test-embed")
        yield p, s, m, llm, handlers


@pytest.mark.asyncio
async def test_chat_action_refreshes_until_operation_finishes(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    calls = []
    refreshed = asyncio.Event()

    async def record_action(**kwargs):
        calls.append(kwargs)
        if len(calls) >= 3:
            refreshed.set()

    mock_bot.send_chat_action = AsyncMock(side_effect=record_action)
    mock_context = MagicMock(bot=mock_bot)

    with patch.object(BotHandlers, "GENERATION_CHAT_ACTION_REFRESH_SEC", 0):
        async with handlers._keep_chat_action(mock_context, p.group_chat_id, ChatAction.UPLOAD_VIDEO):
            await asyncio.wait_for(refreshed.wait(), timeout=1)

    assert len(calls) >= 3
    assert all(
        call == {"chat_id": p.group_chat_id, "action": ChatAction.UPLOAD_VIDEO}
        for call in calls
    )
    count_after_exit = len(calls)
    await asyncio.sleep(0)
    assert len(calls) == count_after_exit


def test_authorization_checks(test_setup):
    p, s, m, llm, handlers = test_setup
    assert handlers._is_admin(999) is True
    assert handlers._is_admin(888) is True
    assert handlers._is_admin(111) is False
    assert handlers._is_admin(None) is False


@pytest.mark.asyncio
async def test_unauthorized_group_leave(test_setup):
    p, s, m, llm, handlers = test_setup

    mock_chat = MagicMock()
    mock_chat.id = -1009999999999  # Unauthorized group ID
    mock_chat.type = "supergroup"
    mock_chat.title = "Unauthorized Group"

    mock_update = MagicMock()
    mock_update.effective_chat = mock_chat
    mock_update.effective_message = MagicMock(migrate_to_chat_id=None)

    mock_context = MagicMock()
    mock_context.bot = MagicMock()
    mock_context.bot.leave_chat = AsyncMock()

    allowed = await handlers._check_group_authorization(mock_update, mock_context)
    assert allowed is False
    mock_context.bot.leave_chat.assert_awaited_once_with(-1009999999999)


@pytest.mark.asyncio
async def test_supergroup_migration(test_setup):
    p, s, m, llm, handlers = test_setup

    mock_chat = MagicMock()
    mock_chat.id = -1001234567890
    mock_chat.type = "group"

    mock_update = MagicMock()
    mock_update.effective_chat = mock_chat
    mock_update.effective_message = MagicMock(migrate_to_chat_id=-100555666777)

    mock_context = MagicMock()
    mock_context.bot = MagicMock()

    allowed = await handlers._check_group_authorization(mock_update, mock_context)
    assert allowed is True
    assert p.group_chat_id == -100555666777
    assert s.get_group_chat_id() == -100555666777


@pytest.mark.asyncio
async def test_supergroup_id_auto_normalization(test_setup):
    p, s, m, llm, handlers = test_setup
    p.group_chat_id = -1941958689
    s.set_group_chat_id(-1941958689)

    mock_chat = MagicMock()
    mock_chat.id = -1001941958689
    mock_chat.type = "supergroup"
    mock_chat.title = "Dirr"

    mock_update = MagicMock()
    mock_update.effective_chat = mock_chat
    mock_update.effective_message = MagicMock(migrate_to_chat_id=None)

    mock_context = MagicMock()
    mock_context.bot = MagicMock()

    allowed = await handlers._check_group_authorization(mock_update, mock_context)
    assert allowed is True
    assert p.group_chat_id == -1001941958689
    assert s.get_group_chat_id() == -1001941958689
    mock_context.bot.leave_chat.assert_not_called()

def test_is_direct_trigger(test_setup):
    p, s, m, llm, handlers = test_setup

    # 1. Mentioning @pletykas_bot
    msg_mention = MagicMock(reply_to_message=None, text="Hello @pletykas_bot, what's up?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_mention, bot_username="pletykas_bot") is True

    # 2. Mentioning pletykas_bot without @
    msg_no_at = MagicMock(reply_to_message=None, text="pletykas_bot: what do you think?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_no_at, bot_username="pletykas_bot") is True

    # 3. Mentioning bot by name (e.g. Pletykas, Pletykás)
    msg_name = MagicMock(reply_to_message=None, text="Szia Pletykás, mit gondolsz?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_name, bot_username="pletykas_bot", bot_name="Pletykas") is True

    # Default nicknames (pletyi, pletyo)
    msg_def_nick = MagicMock(reply_to_message=None, text="pletyi, mi a helyzet?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_def_nick, bot_username="pletykas_bot") is True

    # 4. Configured nicknames
    s.set_nicknames(["pleti", "kis pletyka"])
    msg_nick1 = MagicMock(reply_to_message=None, text="pleti, hallottad ezt?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_nick1, bot_username="pletykas_bot") is True

    msg_nick_at = MagicMock(reply_to_message=None, text="Szia @pleti!", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_nick_at, bot_username="pletykas_bot") is True

    msg_multiword = MagicMock(reply_to_message=None, text="Te kis pletyka, mit csinálsz?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_multiword, bot_username="pletykas_bot") is True

    # 5. Negative word boundary checks
    msg_neg1 = MagicMock(reply_to_message=None, text="Ez komplett hülyeség", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_neg1, bot_username="pletykas_bot") is False

    msg_neg2 = MagicMock(reply_to_message=None, text="napletykas_bot teszt", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_neg2, bot_username="pletykas_bot") is False

    msg_neg3 = MagicMock(reply_to_message=None, text="pletykas_bot_2 teszt", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_neg3, bot_username="pletykas_bot") is False

    # 6. Replying to bot's message
    msg_reply = MagicMock(text="Tell me more", caption=None, entities=[])
    bot_user = MagicMock(is_bot=True, id=9999, username="pletykas_bot")
    msg_reply.reply_to_message = MagicMock(from_user=bot_user)
    assert handlers._is_direct_trigger(msg_reply, bot_username="pletykas_bot", bot_id=9999) is True

    # 6b. Bot display name with extra words (e.g. "Pletykas Bot") matches single word "Pletykas"
    msg_bot_first_name = MagicMock(reply_to_message=None, text="Pletykas, mit gondolsz?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_bot_first_name, bot_username="pletykas_bot", bot_name="Pletykas Bot") is True

    # 6c. Photo with caption mention entity
    mention_entity = MagicMock(type="mention", offset=0, length=13)
    msg_photo_caption = MagicMock(reply_to_message=None, text=None, caption="@pletykas_bot nézd", entities=[], caption_entities=[mention_entity])
    assert handlers._is_direct_trigger(msg_photo_caption, bot_username="pletykas_bot") is True

    # 7. Regular message between humans
    msg_human = MagicMock(reply_to_message=None, text="Hey Bob, want to grab lunch?", caption=None, entities=[])
    assert handlers._is_direct_trigger(msg_human, bot_username="pletykas_bot") is False

@pytest.mark.asyncio
async def test_admin_commands_private_chat(test_setup):
    p, s, m, llm, handlers = test_setup

    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()

    mock_update = MagicMock()
    mock_update.effective_user.id = 999
    mock_update.effective_chat.type = "private"
    mock_update.effective_message = mock_msg

    mock_context = MagicMock()

    # /status
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_status(mock_update, mock_context)
    status_reply = mock_msg.reply_text.call_args[0][0]
    assert "<b>Pletykas Status</b>" in status_reply
    assert "Observed Messages" not in status_reply
    assert "Bot Replies" not in status_reply
    assert "Last Reply" not in status_reply
    assert "• Stats:\n  - Uncurated Messages:" in status_reply

    # /talkativeness
    mock_context.args = ["8"]
    await handlers.cmd_talkativeness(mock_update, mock_context)
    assert s.get_talkativeness() == 8
    mock_msg.reply_text.assert_awaited()

    # /cooldown
    mock_context.args = ["10"]
    await handlers.cmd_cooldown(mock_update, mock_context)
    assert s.get_cooldown_sec() == 10

    # /video_duration and /video_ratio
    mock_context.args = ["12"]
    await handlers.cmd_video_duration(mock_update, mock_context)
    assert s.get_video_duration() == 12
    mock_context.args = ["9:16"]
    await handlers.cmd_video_ratio(mock_update, mock_context)
    assert s.get_video_ratio() == "9:16"

    # /language
    mock_context.args = ["English"]
    await handlers.cmd_language(mock_update, mock_context)
    assert s.get_language() == "English"

    # /timezone
    mock_context.args = ["America/New_York"]
    await handlers.cmd_timezone(mock_update, mock_context)
    assert s.get_timezone() == "America/New_York"

    # /nicknames view default
    mock_msg.text = "/nicknames"
    await handlers.cmd_nicknames(mock_update, mock_context)
    assert "pletyi, pletyo" in mock_msg.reply_text.call_args[0][0]

    # /nicknames set
    mock_msg.text = "/nicknames pletyka, @pleti, kis pletyka"
    await handlers.cmd_nicknames(mock_update, mock_context)
    assert s.get_nicknames() == ["pletyka", "pleti", "kis pletyka"]
    assert "Updated nicknames" in mock_msg.reply_text.call_args[0][0]

    # /nicknames view configured
    mock_msg.text = "/nicknames"
    await handlers.cmd_nicknames(mock_update, mock_context)
    assert "pletyka, pleti, kis pletyka" in mock_msg.reply_text.call_args[0][0]

    # /nicknames clear
    mock_msg.text = "/nicknames clear"
    await handlers.cmd_nicknames(mock_update, mock_context)
    assert s.get_nicknames() == []
    assert "Cleared all nicknames" in mock_msg.reply_text.call_args[0][0]

    # /nicknames view after clear
    mock_msg.text = "/nicknames"
    await handlers.cmd_nicknames(mock_update, mock_context)
    assert "No nicknames configured" in mock_msg.reply_text.call_args[0][0]

    # /sleep
    mock_context.args = ["on", "22:00", "06:00"]
    await handlers.cmd_sleep(mock_update, mock_context)
    sched = s.get_sleep_schedule()
    assert sched["enabled"] is True
    assert sched["sleep_start"] == "22:00"

    # /spontaneous
    mock_context.args = ["on"]
    await handlers.cmd_spontaneous(mock_update, mock_context)
    assert s.is_spontaneous_enabled() is True
    mock_context.job_queue.run_once.assert_called()

    mock_context.args = ["off"]
    await handlers.cmd_spontaneous(mock_update, mock_context)
    assert s.is_spontaneous_enabled() is False

    # /spontaneous_interval
    mock_context.args = ["3", "5"]
    await handlers.cmd_spontaneous_interval(mock_update, mock_context)
    assert s.get_spontaneous_settings()["min_hours"] == 3.0
    assert s.get_spontaneous_settings()["max_hours"] == 5.0

    # /spontaneous shortcut with numbers: /spontaneous 1.5 3.5
    mock_context.args = ["1.5", "3.5"]
    await handlers.cmd_spontaneous(mock_update, mock_context)
    assert s.get_spontaneous_settings()["min_hours"] == 1.5
    assert s.get_spontaneous_settings()["max_hours"] == 3.5

    # /spontaneous_now (text message)
    with patch.object(llm, "generate_spontaneous_message", AsyncMock(return_value="Hey everyone, did you know that honey never spoils?")):
        mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=5001))
        await handlers.cmd_spontaneous_now(mock_update, mock_context)
        mock_context.bot.send_message.assert_awaited()
        call_kwargs = mock_context.bot.send_message.call_args[1]
        assert call_kwargs["chat_id"] == p.group_chat_id
        assert "honey never spoils" in call_kwargs["text"]

    # /spontaneous now subcommand (poll)
    poll_llm_out = "<POLL>\nQuestion: Best programming language?\n- Python\n- Rust\n- TypeScript\n</POLL>"
    with patch.object(llm, "generate_spontaneous_message", AsyncMock(return_value=poll_llm_out)):
        mock_context.bot.send_poll = AsyncMock(return_value=MagicMock(message_id=5002))
        mock_context.args = ["now"]
        await handlers.cmd_spontaneous(mock_update, mock_context)
        mock_context.bot.send_poll.assert_awaited()
        call_kwargs = mock_context.bot.send_poll.call_args[1]
        assert call_kwargs["chat_id"] == p.group_chat_id
        assert call_kwargs["question"] == "Best programming language?"
        assert len(call_kwargs["options"]) == 3

    # /debug
    mock_context.args = []
    await handlers.cmd_debug(mock_update, mock_context)
    assert "Debug mode is currently" in mock_msg.reply_text.call_args[0][0]

    mock_context.args = ["on"]
    await handlers.cmd_debug(mock_update, mock_context)
    assert s.is_debug_mode() is True

    mock_context.args = ["off"]
    await handlers.cmd_debug(mock_update, mock_context)
    assert s.is_debug_mode() is False

    # /prompt view (downloads prompt document)
    mock_msg.document = None
    mock_msg.reply_document = AsyncMock()
    mock_context.args = []
    await handlers.cmd_prompt(mock_update, mock_context)
    mock_msg.reply_document.assert_awaited_once()

    # /prompt reset
    mock_context.args = ["reset"]
    s.set_system_prompt("Custom prompt before reset")
    await handlers.cmd_prompt(mock_update, mock_context)
    assert s.get_system_prompt() != "Custom prompt before reset"

    # /prompt load
    mock_context.args = ["load"]
    await handlers.cmd_prompt(mock_update, mock_context)
    assert mock_update.effective_user.id in handlers._waiting_for_prompt_upload
    mock_msg.reply_text.assert_awaited()

    # /cancel
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_cancel(mock_update, mock_context)
    assert mock_update.effective_user.id not in handlers._waiting_for_prompt_upload
    assert "cancelled" in mock_msg.reply_text.call_args[0][0].lower()
    # /memories (upload json as-is)
    mock_msg.document = None
    mock_msg.reply_document = AsyncMock()
    mock_context.args = []
    await handlers.cmd_memories(mock_update, mock_context)
    mock_msg.reply_document.assert_awaited_once()

    # /memories load
    mock_context.args = ["load"]
    await handlers.cmd_memories(mock_update, mock_context)
    assert mock_update.effective_user.id in handlers._waiting_for_memory_upload
    mock_msg.reply_text.assert_awaited()

    # /cancel
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_cancel(mock_update, mock_context)
    assert mock_update.effective_user.id not in handlers._waiting_for_memory_upload
    assert "cancelled" in mock_msg.reply_text.call_args[0][0].lower()
@pytest.mark.asyncio
async def test_debounce_job_handling(test_setup):
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)

    chat_id = -1001234567890
    mock_job1 = MagicMock()
    mock_job1.schedule_removal = MagicMock()
    handlers._debounce_jobs[chat_id] = mock_job1

    # Incoming message simulation with context.job_queue
    mock_msg = MagicMock()
    mock_msg.message_id = 1001
    mock_msg.from_user.id = 555
    mock_msg.from_user.full_name = "User"
    mock_msg.text = "Hello team"
    mock_msg.caption = None
    mock_msg.photo = []
    mock_msg.voice = None
    mock_msg.audio = None
    mock_msg.video = None
    mock_msg.video_note = None
    mock_msg.document = None
    mock_msg.sticker = None
    mock_msg.animation = None
    mock_msg.reply_to_message = None
    mock_msg.entities = []
    mock_msg.migrate_to_chat_id = None
    mock_msg.date = None

    mock_chat = MagicMock(id=chat_id, type="supergroup")
    mock_update = MagicMock(effective_chat=mock_chat, effective_message=mock_msg, effective_user=mock_msg.from_user)

    mock_context = MagicMock()
    mock_context.bot.id = 999999
    mock_context.bot.username = "pletykas_bot"
    mock_context.job_queue.run_once = MagicMock(return_value=MagicMock())

    await handlers.on_message(mock_update, mock_context)

    # Old job must be cancelled
    mock_job1.schedule_removal.assert_called_once()
    # New job scheduled via run_once
    mock_context.job_queue.run_once.assert_called_once()
    call_kwargs = mock_context.job_queue.run_once.call_args[1]
    assert call_kwargs["when"] == 3
    assert "job_kwargs" in call_kwargs
    assert call_kwargs["job_kwargs"]["id"].startswith(f"debounce_{chat_id}_")
    assert len(s.get_chat_history()) == 1

@pytest.mark.asyncio
async def test_bot_mention_or_nickname_ignores_cooldown_and_evaluates_immediately(test_setup):
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)
    assert s.get_cooldown_sec() == 3

    chat_id = -1001234567890
    # Pending debounce job from an earlier message
    mock_job1 = MagicMock()
    mock_job1.schedule_removal = MagicMock()
    handlers._debounce_jobs[chat_id] = mock_job1

    mock_msg = MagicMock()
    mock_msg.message_id = 2001
    mock_msg.from_user.id = 555
    mock_msg.from_user.full_name = "User"
    mock_msg.text = "pletyi, mondj egy viccet!"
    mock_msg.caption = None
    mock_msg.photo = []
    mock_msg.voice = None
    mock_msg.audio = None
    mock_msg.video = None
    mock_msg.video_note = None
    mock_msg.document = None
    mock_msg.sticker = None
    mock_msg.animation = None
    mock_msg.reply_to_message = None
    mock_msg.entities = []
    mock_msg.migrate_to_chat_id = None
    mock_msg.date = None

    mock_chat = MagicMock(id=chat_id, type="supergroup")
    mock_update = MagicMock(effective_chat=mock_chat, effective_message=mock_msg, effective_user=mock_msg.from_user)

    mock_context = MagicMock()
    mock_context.bot.id = 999999
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.first_name = "Pletykas"
    mock_context.job_queue.run_once = MagicMock()

    with patch.object(handlers, "_execute_evaluation", AsyncMock()) as mock_eval:
        await handlers.on_message(mock_update, mock_context)

        # Old debounce job must be cancelled immediately
        mock_job1.schedule_removal.assert_called_once()
        assert chat_id not in handlers._debounce_jobs

        # Cooldown timer MUST NOT be scheduled (cooldown ignored)
        mock_context.job_queue.run_once.assert_not_called()

        # Evaluation must be started immediately with is_direct_trigger=True
        await asyncio.sleep(0)
        mock_eval.assert_awaited_once_with(
            context=mock_context,
            chat_id=chat_id,
            is_direct_trigger=True,
            trigger_msg_id=2001,
        )
    assert len(s.get_chat_history()) == 1

@pytest.mark.asyncio
async def test_direct_trigger_during_active_evaluation_is_queued(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.username = "pletykas_bot"
    mock_bot.send_message = AsyncMock(
        side_effect=[MagicMock(message_id=8001), MagicMock(message_id=8002)]
    )
    mock_context = MagicMock(bot=mock_bot)

    first_trigger = {
        "id": 9101,
        "from_user_id": 305170404,
        "from_user_name": "Oshkosh Gosh",
        "text": "pletykas mondj egy viccet",
        "media_type": "none",
        "media_b64": None,
    }
    second_trigger = {
        "id": 9102,
        "from_user_id": 305170404,
        "from_user_name": "Oshkosh Gosh",
        "text": "pletykas meselj valamit",
        "media_type": "none",
        "media_b64": None,
    }
    s.append_chat_message(first_trigger)

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    calls = []

    async def fake_evaluate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            first_started.set()
            await release_first.wait()
            return ("first reply", None, None, None)
        return ("second reply", None, None, None)

    with patch.object(llm, "evaluate_and_reply", AsyncMock(side_effect=fake_evaluate)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")):
        first_task = asyncio.create_task(
            handlers._execute_evaluation(
                mock_context, p.group_chat_id, True, first_trigger["id"]
            )
        )
        await asyncio.wait_for(first_started.wait(), timeout=1)

        s.append_chat_message(second_trigger)
        second_task = asyncio.create_task(
            handlers._execute_evaluation(
                mock_context, p.group_chat_id, True, second_trigger["id"]
            )
        )
        await asyncio.sleep(0)
        assert len(calls) == 1

        release_first.set()
        await asyncio.gather(first_task, second_task)

    assert len(calls) == 2
    assert mock_bot.send_message.await_count == 2
    assert [
        call.kwargs["reply_to_message_id"]
        for call in mock_bot.send_message.await_args_list
    ] == [9101, 9102]


@pytest.mark.asyncio
async def test_passive_evaluation_during_active_evaluation_is_queued_and_coalesced(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.username = "pletykas_bot"
    sent_messages = []
    second_sent = asyncio.Event()

    async def fake_send_message(**kwargs):
        sent_messages.append(kwargs)
        if len(sent_messages) >= 2:
            second_sent.set()
        return MagicMock(message_id=8000 + len(sent_messages))

    mock_bot.send_message = AsyncMock(side_effect=fake_send_message)
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 9201,
        "from_user_id": 305170404,
        "from_user_name": "Oshkosh Gosh",
        "text": "pletykas mondj egy viccet",
        "media_type": "none",
        "media_b64": None,
    })

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    calls = []

    async def fake_evaluate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            first_started.set()
            await release_first.wait()
            return ("first reply", None, None, None)
        return ("second reply", None, None, None)

    seen_once_calls = []
    original_once = handlers._execute_evaluation_once

    async def spy_once(**kwargs):
        seen_once_calls.append((kwargs["is_direct_trigger"], kwargs["trigger_msg_id"]))
        return await original_once(**kwargs)

    with patch.object(handlers, "_execute_evaluation_once", AsyncMock(side_effect=spy_once)), \
         patch.object(llm, "evaluate_and_reply", AsyncMock(side_effect=fake_evaluate)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")):
        first_task = asyncio.create_task(
            handlers._execute_evaluation(mock_context, p.group_chat_id, True, 9201)
        )
        await asyncio.wait_for(first_started.wait(), timeout=1)

        s.append_chat_message({
            "id": 9202,
            "from_user_id": 555,
            "from_user_name": "User",
            "text": "passive message one",
            "media_type": "none",
            "media_b64": None,
        })
        await handlers._execute_evaluation(mock_context, p.group_chat_id, False, 9202)
        assert handlers._pending_passive_triggers[p.group_chat_id] == 9202

        s.append_chat_message({
            "id": 9203,
            "from_user_id": 555,
            "from_user_name": "User",
            "text": "passive message two",
            "media_type": "none",
            "media_b64": None,
        })
        await handlers._execute_evaluation(mock_context, p.group_chat_id, False, 9203)
        assert handlers._pending_passive_triggers[p.group_chat_id] == 9203
        assert len(seen_once_calls) == 1

        release_first.set()
        await asyncio.wait_for(second_sent.wait(), timeout=1)
        await asyncio.gather(first_task)

    assert seen_once_calls == [(True, 9201), (False, 9203)]
    assert len(calls) == 2
    assert len(sent_messages) == 2
    assert sent_messages[0]["reply_to_message_id"] == 9201
    assert sent_messages[1]["reply_to_message_id"] is None


def test_debounce_job_logging_suppressed():
    from main import APSchedulerJobDurationFilter, DebounceJobFilter, HTTPRequestLogFilter

    http_filter = HTTPRequestLogFilter()
    rec_httpx = logging.LogRecord("httpx", logging.INFO, "client.py", 10, 'HTTP Request: POST https://api.telegram.org/bot123/sendMessage "HTTP/1.1 200 OK"', (), None)
    rec_app = logging.LogRecord("pletykas", logging.INFO, "handlers.py", 10, 'Dispatched message', (), None)
    assert http_filter.filter(rec_httpx) is False
    assert http_filter.filter(rec_app) is True

    f1 = DebounceJobFilter()
    f2 = APSchedulerJobDurationFilter()

    rec_debounce_run = logging.LogRecord(
        "apscheduler.executors.default",
        logging.INFO,
        "executors.py",
        10,
        'Running job "%s" (execution %d)',
        ('debounce_-1001234 (trigger: date[2026-09-25 12:00:00], next run at: 2026-09-25 12:00:00)', 1),
        None,
    )
    rec_debounce_success = logging.LogRecord(
        "apscheduler.executors.default",
        logging.INFO,
        "executors.py",
        20,
        'Job "%s" executed successfully',
        ('debounce_-1001234',),
        None,
    )
    rec_debounce_remove = logging.LogRecord(
        "apscheduler.scheduler",
        logging.INFO,
        "base.py",
        30,
        'Removed job %s',
        ('debounce_-1001234_abc123',),
        None,
    )
    assert f1.filter(rec_debounce_remove) is False
    assert f2.filter(rec_debounce_remove) is False
    rec_other = logging.LogRecord(
        "apscheduler.executors.default",
        logging.INFO,
        "executors.py",
        10,
        'Running job "%s" (execution %d)',
        ('spontaneous_revival', 1),
        None,
    )

    assert f1.filter(rec_debounce_run) is False
    assert f2.filter(rec_debounce_run) is False
    assert f1.filter(rec_debounce_success) is False
    assert f2.filter(rec_debounce_success) is False
    assert f1.filter(rec_other) is True
    assert f2.filter(rec_other) is True
def test_resolve_reaction_emoji():
    # Direct allowed emojis
    assert BotHandlers.resolve_reaction_emoji("🔥") == "🔥"
    assert BotHandlers.resolve_reaction_emoji("👍") == "👍"
    assert BotHandlers.resolve_reaction_emoji("😁") == "😁"
    assert BotHandlers.resolve_reaction_emoji("🤣") == "🤣"

    # Mapped emojis
    assert BotHandlers.resolve_reaction_emoji("😄") == "😁"
    assert BotHandlers.resolve_reaction_emoji("😂") == "🤣"
    assert BotHandlers.resolve_reaction_emoji("❤️") == "❤"
    assert BotHandlers.resolve_reaction_emoji("🥺") == "😢"
    assert BotHandlers.resolve_reaction_emoji("💀") == "👻"
    assert BotHandlers.resolve_reaction_emoji("😏") == "😈"
    assert BotHandlers.resolve_reaction_emoji("😉") == "😘"
    assert BotHandlers.resolve_reaction_emoji("🙄") == "🤨"
    # Unsupported emoji
    assert BotHandlers.resolve_reaction_emoji("🚀") is None

@pytest.mark.asyncio
async def test_reaction_dispatch_and_error_handling(test_setup):
    p, s, m, llm, handlers = test_setup

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.set_message_reaction = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=2001))
    mock_context = MagicMock(bot=mock_bot)

    # 1. Mapped emoji: 😄 resolves to 😁
    eval_res = ("Nice message", ("😄", 1234), None, None)
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_res)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)
    mock_bot.set_message_reaction.assert_awaited_with(
        chat_id=p.group_chat_id,
        message_id=1234,
        reaction=[ReactionTypeEmoji(emoji="😁")],
    )

    # 2. Reaction_invalid error from Telegram API is caught gracefully
    mock_bot.set_message_reaction = AsyncMock(side_effect=Exception("Reaction_invalid"))
    distinct_res = ("Nice message, indeed", ("😄", 1234), None, None)
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=distinct_res)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)
    # Reply was still delivered even though reaction failed
    assert mock_bot.send_message.call_count >= 2


@pytest.mark.asyncio
async def test_evaluation_retries_once_on_model_timeout(test_setup):
    p, s, m, llm, handlers = test_setup

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=2001))
    mock_context = MagicMock(bot=mock_bot)

    eval_res = ("Hello there!", None, None, None)
    mock_eval = AsyncMock(side_effect=[asyncio.TimeoutError("request timed out"), eval_res])
    with patch.object(llm, "evaluate_and_reply", mock_eval):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)

    # First attempt timed out, retry succeeded: the real reply was delivered, not the fallback
    assert mock_eval.await_count == 2
    assert mock_bot.send_message.call_args.kwargs["text"] == "Hello there!"


@pytest.mark.asyncio
async def test_evaluation_fallback_sent_after_second_timeout(test_setup):
    p, s, m, llm, handlers = test_setup

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=2001))
    mock_context = MagicMock(bot=mock_bot)

    mock_eval = AsyncMock(side_effect=[asyncio.TimeoutError(), asyncio.TimeoutError()])
    with patch.object(llm, "evaluate_and_reply", mock_eval):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)

    # Retried once, still timed out: exactly one message, the error fallback, replying to the trigger
    assert mock_eval.await_count == 2
    assert mock_bot.send_message.await_count == 1
    fallback_text = mock_bot.send_message.call_args.kwargs["text"]
    assert "tangled up" in fallback_text
    assert "Error: TimeoutError" in fallback_text
    assert mock_bot.send_message.call_args.kwargs["reply_to_message_id"] == 1234


@pytest.mark.asyncio
async def test_evaluation_no_retry_on_non_timeout_error(test_setup):
    p, s, m, llm, handlers = test_setup

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=2001))
    mock_context = MagicMock(bot=mock_bot)

    mock_eval = AsyncMock(side_effect=RuntimeError("OpenAI compatible API error 500: upstream boom"))
    with patch.object(llm, "evaluate_and_reply", mock_eval):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)

    # Only timeouts are retried; a provider 5xx goes straight to the fallback
    assert mock_eval.await_count == 1
    assert mock_bot.send_message.await_count == 1
    fallback_text = mock_bot.send_message.call_args.kwargs["text"]
    assert "Error: OpenAI compatible API error 500: upstream boom" in fallback_text


@pytest.mark.asyncio
async def test_trigger_spontaneous_message_errors(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_context = MagicMock()
    # No group id
    p.group_chat_id = 0
    ok, err = await handlers.trigger_spontaneous_message(mock_context)
    assert ok is False
    assert "Group chat ID is not configured" in err

    # LLM error
    p.group_chat_id = -100123
    with patch.object(llm, "generate_spontaneous_message", AsyncMock(side_effect=RuntimeError("API timeout"))):
        ok, err = await handlers.trigger_spontaneous_message(mock_context)
        assert ok is False
        assert "API timeout" in err

@pytest.mark.asyncio
async def test_spontaneous_random_timer_and_sleep_callback(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_context = MagicMock()
    mock_context.job_queue.get_jobs_by_name.return_value = []
    mock_context.job_queue.run_once = MagicMock()

    s.set_spontaneous_settings(enabled=True, min_hours=2.0, max_hours=4.0)

    # 1. schedule_spontaneous_job schedules within 2 to 4 hours (7200s to 14400s)
    handlers.schedule_spontaneous_job(mock_context)
    mock_context.job_queue.run_once.assert_called_once()
    when_arg = mock_context.job_queue.run_once.call_args[1]["when"]
    assert 7200.0 <= when_arg <= 14400.0

    # 2. _spontaneous_callback during sleep: does not trigger message, reschedules timer
    with patch.object(s, "is_sleeping", return_value=True):
        with patch.object(handlers, "trigger_spontaneous_message", AsyncMock()) as mock_trigger:
            with patch.object(handlers, "schedule_spontaneous_job") as mock_resched:
                await handlers._spontaneous_callback(mock_context)
                mock_trigger.assert_not_called()
                mock_resched.assert_called_once_with(mock_context)

    # 3. _spontaneous_callback while awake: triggers message and reschedules timer
    with patch.object(s, "is_sleeping", return_value=False):
        with patch.object(handlers, "trigger_spontaneous_message", AsyncMock()) as mock_trigger:
            with patch.object(handlers, "schedule_spontaneous_job") as mock_resched:
                await handlers._spontaneous_callback(mock_context)
                mock_trigger.assert_called_once_with(mock_context)
                mock_resched.assert_called_once_with(mock_context)

@pytest.mark.asyncio
async def test_status_cmd_shows_next_spontaneous_firing_timestamp(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_msg = AsyncMock()
    mock_update = MagicMock()
    mock_update.effective_user.id = 999
    mock_update.effective_chat.type = "private"
    mock_update.effective_message = mock_msg

    mock_context = MagicMock()
    mock_context.job_queue.get_jobs_by_name.return_value = []
    mock_context.job_queue.run_once = MagicMock()

    # 1. Spontaneous disabled -> Next: None
    s.set_spontaneous_settings(enabled=False)
    await handlers.cmd_status(mock_update, mock_context)
    status_reply = mock_msg.reply_text.call_args[0][0]
    assert "• Spontaneous Messages: <code>OFF (every 2-4h, random) (Next: None)</code>" in status_reply

    # 2. Spontaneous enabled & scheduled
    s.set_spontaneous_settings(enabled=True, min_hours=2.0, max_hours=4.0)
    handlers.schedule_spontaneous_job(mock_context)
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_status(mock_update, mock_context)
    status_reply = mock_msg.reply_text.call_args[0][0]
    assert "• Spontaneous Messages: <code>ON (every 2-4h, random) (Next: 20" in status_reply
    assert "  - Image: <code>" in status_reply

    # 3. /spontaneous with no args shows Next Firing timestamp
    mock_context.args = []
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_spontaneous(mock_update, mock_context)
    spont_reply = mock_msg.reply_text.call_args[0][0]
    assert "🎲 Spontaneous revival messages: <b>ON</b>" in spont_reply
    assert "• Next Firing: <b>20" in spont_reply

    # 4. Job with next_t attribute from APScheduler is used directly
    specific_time = datetime(2026, 9, 25, 18, 30, 0, tzinfo=s.get_tzinfo())
    mock_job = MagicMock()
    mock_job.removed = False
    mock_job.next_t = specific_time
    mock_context.job_queue.get_jobs_by_name.return_value = [mock_job]
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_status(mock_update, mock_context)
    status_reply = mock_msg.reply_text.call_args[0][0]
    assert "• Spontaneous Messages: <code>ON (every 2-4h, random) (Next: 2026-09-25 18:30:00)</code>" in status_reply

@pytest.mark.asyncio
async def test_spontaneous_job_persists_and_resumes_across_restarts(test_setup):
    from datetime import timedelta
    p, s, m, llm, handlers = test_setup
    mock_context = MagicMock()
    mock_context.job_queue.get_jobs_by_name.return_value = []
    mock_context.job_queue.run_once = MagicMock()

    s.set_spontaneous_settings(enabled=True, min_hours=2.0, max_hours=4.0)

    # 1. Initial scheduling persists next_fire_time to state
    handlers.schedule_spontaneous_job(mock_context)
    saved_fire_time = s.get_spontaneous_next_fire_time()
    assert saved_fire_time is not None
    assert saved_fire_time > datetime.now(s.get_tzinfo())

    # 2. Simulate restart: future timestamp is preserved, delay is remaining seconds
    future_time = datetime.now(s.get_tzinfo()) + timedelta(seconds=1800)
    s.set_spontaneous_next_fire_time(future_time)
    mock_context.job_queue.run_once.reset_mock()

    handlers.schedule_spontaneous_job(mock_context)
    mock_context.job_queue.run_once.assert_called_once()
    when_arg = mock_context.job_queue.run_once.call_args[1]["when"]
    # when_arg should be approximately 1800 seconds
    assert 1790 <= when_arg <= 1805
    # The persisted fire time should NOT have been overwritten with a new random interval
    assert s.get_spontaneous_next_fire_time() == future_time

    # 3. Simulate restart with past timestamp: schedules a new one
    past_time = datetime.now(s.get_tzinfo()) - timedelta(seconds=600)
    s.set_spontaneous_next_fire_time(past_time)
    mock_context.job_queue.run_once.reset_mock()

    handlers.schedule_spontaneous_job(mock_context)
    mock_context.job_queue.run_once.assert_called_once()
    when_arg = mock_context.job_queue.run_once.call_args[1]["when"]
    # New random interval between 2h and 4h (7200s to 14400s)
    assert 7200 <= when_arg <= 14400
    # A new future fire time is persisted
    new_fire_time = s.get_spontaneous_next_fire_time()
    assert new_fire_time is not None
    assert new_fire_time > datetime.now(s.get_tzinfo())
    assert new_fire_time != past_time

@pytest.mark.asyncio
async def test_group_message_reschedules_spontaneous_job(test_setup):
    from datetime import timedelta
    p, s, m, llm, handlers = test_setup
    p.group_chat_id = -1001234567890

    mock_chat = MagicMock()
    mock_chat.id = -1001234567890
    mock_chat.type = "supergroup"

    mock_user = MagicMock()
    mock_user.id = 111111
    mock_user.full_name = "Alice"

    mock_msg = MagicMock()
    mock_msg.message_id = 5001
    mock_msg.from_user = mock_user
    mock_msg.text = "Hello everyone in the group!"
    mock_msg.photo = None
    mock_msg.voice = None
    mock_msg.audio = None
    mock_msg.video = None
    mock_msg.video_note = None
    mock_msg.document = None
    mock_msg.sticker = None
    mock_msg.animation = None
    mock_msg.caption = None
    mock_msg.reply_to_message = None

    mock_update = MagicMock(effective_chat=mock_chat, effective_message=mock_msg, effective_user=mock_user)

    mock_context = MagicMock()
    mock_context.bot.id = 999999
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.first_name = "Pletykas"
    mock_context.job_queue.get_jobs_by_name.return_value = []
    mock_context.job_queue.run_once = MagicMock(return_value=MagicMock())

    # 1. Enable spontaneous messages and set an initial scheduled future timestamp
    s.set_spontaneous_settings(enabled=True, min_hours=2.0, max_hours=4.0)
    old_future_time = datetime.now(s.get_tzinfo()) + timedelta(seconds=3600)
    s.set_spontaneous_next_fire_time(old_future_time)
    handlers._next_spontaneous_time = old_future_time

    # 2. When a telegram message arrives in the group, spontaneous job should reschedule with a new timestamp
    with patch.object(handlers, "schedule_spontaneous_job", wraps=handlers.schedule_spontaneous_job) as spy_resched:
        await handlers.on_message(mock_update, mock_context)
        spy_resched.assert_called_once_with(mock_context, force_new=True)

    # The persisted timestamp must be updated and different from the old one
    new_fire_time = s.get_spontaneous_next_fire_time()
    assert new_fire_time is not None
    assert new_fire_time != old_future_time
    assert new_fire_time > datetime.now(s.get_tzinfo())

    # 3. When spontaneous messages are disabled, on_message should not reschedule
    s.set_spontaneous_settings(enabled=False)
    with patch.object(handlers, "schedule_spontaneous_job", wraps=handlers.schedule_spontaneous_job) as spy_resched:
        mock_msg.message_id = 5002
        await handlers.on_message(mock_update, mock_context)
        spy_resched.assert_not_called()
@pytest.mark.asyncio
async def test_photo_reply_and_reference_triggers_vision(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.username = "pletykas_bot"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=3001))
    mock_context = MagicMock(bot=mock_bot)

    import base64
    fake_b64 = base64.b64encode(b"fake-photo-data").decode("utf-8")

    # Insert an earlier photo message into history
    photo_msg = {
        "id": 100,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "[Photo]",
        "media_type": "photo",
        "media_b64": fake_b64,
    }
    s.append_chat_message(photo_msg)

    # User sends a follow-up text asking about the picture: "szoval mi van a kepen?"
    text_msg = {
        "id": 101,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "szoval mi van a kepen?",
        "media_type": "none",
    }
    s.append_chat_message(text_msg)

    # The text model decides it needs the earlier photo and requests it from the bot.
    with patch.object(llm, "_call_openai_compatible", AsyncMock(return_value=("<FETCH_IMAGE:100>", 10, 5))), \
         patch.object(llm, "_call_vision_model", AsyncMock(return_value=("Két cica van a képen!", 50, 10))) as mock_vision, \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=101)
        mock_vision.assert_awaited_once()
        kwargs = mock_vision.call_args.kwargs
        assert kwargs["image_bytes"] == b"fake-photo-data"
        assert "[Requested Images]" in kwargs["user_content_prompt"]
        assert "requested message ID 100" in kwargs["user_content_prompt"]
        mock_bot.send_message.assert_awaited()
        assert "Két cica van a képen!" in mock_bot.send_message.call_args.kwargs["text"]

@pytest.mark.asyncio
async def test_image_modify_via_text_model_source_id(test_setup):
    import base64
    from PIL import Image
    import io
    p, s, m, llm, handlers = test_setup

    # Create valid dummy PNG image bytes
    img = Image.new("RGB", (100, 100), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    fake_img_bytes = buf.getvalue()

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.set_message_reaction = AsyncMock()
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=63614))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=63615))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    # 1. Historical photo message
    photo_msg = {
        "id": 63612,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Photo: RoboCop action figure]",
        "media_type": "photo",
        "media_b64": base64.b64encode(fake_img_bytes).decode("utf-8"),
    }
    s.append_chat_message(photo_msg)

    # 2. User modification request
    req_msg = {
        "id": 63613,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi, szerkeszd a kepet, vigyorogjon a robocop es legyen haja",
        "media_type": "none",
    }
    s.append_chat_message(req_msg)

    eval_result = (
        None,
        ("😈", None),
        {
            "prompt": "Smiling RoboCop with hair",
            "caption": "Itt a vigyorgó robocop!",
            "source": "63612",
            "mode": "modify",
        },
        None,
    )

    with patch.object(llm, "describe_and_reply_image", AsyncMock()) as mock_vision, \
         patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=fake_img_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=63613)

        mock_vision.assert_not_awaited()
        # Verify reaction was dispatched
        mock_bot.set_message_reaction.assert_awaited_once()
        assert mock_bot.set_message_reaction.call_args.kwargs["reaction"][0].emoji == "😈"

        # Verify generate_image was called with prompt and base image bytes
        mock_gen.assert_awaited_once()
        assert mock_gen.call_args.kwargs["prompt"] == "Smiling RoboCop with hair"
        assert mock_gen.call_args.kwargs["base_image_bytes"] == fake_img_bytes

        mock_bot.send_chat_action.assert_awaited_with(
            chat_id=p.group_chat_id, action=ChatAction.UPLOAD_PHOTO
        )

        # Verify send_photo was called with the generated photo and caption
        mock_bot.send_photo.assert_awaited_once()
        photo_kwargs = mock_bot.send_photo.call_args.kwargs
        assert photo_kwargs["chat_id"] == p.group_chat_id
        assert photo_kwargs["caption"] == "Itt a vigyorgó robocop!"


def _tiny_png(color: str = "red") -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _photo_history_entry(msg_id: int, color: str, text: str = "[Photo]") -> dict:
    return {
        "id": msg_id,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": text,
        "media_type": "photo",
        "media_b64": base64.b64encode(_tiny_png(color)).decode("utf-8"),
    }


@pytest.mark.asyncio
async def test_image_source_id_overrides_vision_photo(test_setup):
    """An explicit Source ID resolves the requested history photo, not the newest one."""
    p, s, m, llm, handlers = test_setup
    cat_bytes = _tiny_png("red")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(100, "red", "[Photo: a red cat]"))
    s.append_chat_message(_photo_history_entry(200, "blue", "[Photo]"))  # newest, undescribed
    s.append_chat_message({
        "id": 300,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "please edit the cat picture",
        "media_type": "none",
    })

    eval_result = (
        None,
        None,
        {"prompt": "make the cat green", "caption": "Done", "source": "100", "mode": "modify"},
        None,
    )
    with patch.object(llm, "describe_and_reply_image", AsyncMock()) as mock_vision, \
         patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=300)

    mock_vision.assert_not_awaited()
    assert mock_gen.call_args.kwargs["base_image_bytes"] == cat_bytes


@pytest.mark.asyncio
async def test_plain_followup_after_photo_uses_source_id(test_setup):
    """A photo followed by 'make it ...' is handled by the text model using the photo's Source ID."""
    p, s, m, llm, handlers = test_setup
    photo_bytes = _tiny_png("red")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(150, "red", "[Photo]"))
    s.append_chat_message({
        "id": 151,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "make it black and white",
        "media_type": "none",
    })

    eval_result = (
        None,
        None,
        {"prompt": "black and white photo", "caption": "Done", "source": "150", "mode": "modify"},
        None,
    )
    with patch.object(llm, "describe_and_reply_image", AsyncMock()) as mock_vision, \
         patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=151)

    mock_vision.assert_not_awaited()
    assert mock_gen.call_args.kwargs["base_image_bytes"] == photo_bytes


@pytest.mark.asyncio
async def test_reply_chain_to_photo_attaches_image(test_setup):
    """Replying to a text reply under a photo still resolves the original photo for Source: reply."""
    p, s, m, llm, handlers = test_setup
    photo_bytes = _tiny_png("red")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(600, "red", "[Photo: a red cat]"))
    s.append_chat_message({
        "id": 601,
        "from_user_id": 9999,
        "from_user_name": "Pletykas",
        "text": "Nice cat!",
        "media_type": "none",
        "reply_to_msg_id": 600,
        "reply_to_user_name": "User",
    })
    s.append_chat_message({
        "id": 602,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "make it green",
        "media_type": "none",
        "reply_to_msg_id": 601,
        "reply_to_user_name": "Pletykas",
    })

    eval_result = (
        None,
        None,
        {"prompt": "make the cat green", "caption": "Done", "source": "reply", "mode": "modify"},
        None,
    )
    with patch.object(llm, "describe_and_reply_image", AsyncMock()) as mock_vision, \
         patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)) as mock_text, \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=602)

    mock_vision.assert_not_awaited()
    assert mock_text.call_args.kwargs["photo_resolver"]("600") == photo_bytes
    assert mock_gen.call_args.kwargs["base_image_bytes"] == photo_bytes


@pytest.mark.asyncio
async def test_on_message_caches_replied_to_photo(test_setup):
    """A reply must keep the replied-to photo even when it is outside the chat history window."""
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)
    garage_bytes = _tiny_png("red")

    file_obj = MagicMock()

    async def _download(buf):
        buf.write(garage_bytes)

    file_obj.download_to_memory = AsyncMock(side_effect=_download)

    reply_target = MagicMock()
    reply_target.message_id = 66814
    reply_target.photo = [MagicMock(file_id="garage-file")]
    reply_target.from_user.full_name = "Norbert \"Nonoo\" Varga"
    reply_target.text = None

    mock_msg = MagicMock()
    mock_msg.message_id = 66843
    mock_msg.from_user.id = 133687316
    mock_msg.from_user.full_name = "Norbert \"Nonoo\" Varga"
    mock_msg.text = "pletyi mutasd meg, hogy fog kinezni a garazsajto befalazva"
    mock_msg.caption = None
    mock_msg.photo = []
    mock_msg.voice = None
    mock_msg.audio = None
    mock_msg.video = None
    mock_msg.video_note = None
    mock_msg.document = None
    mock_msg.sticker = None
    mock_msg.animation = None
    mock_msg.reply_to_message = reply_target
    mock_msg.entities = []
    mock_msg.migrate_to_chat_id = None
    mock_msg.date = None

    mock_chat = MagicMock(id=p.group_chat_id, type="supergroup")
    mock_update = MagicMock(effective_chat=mock_chat, effective_message=mock_msg, effective_user=mock_msg.from_user)

    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.get_file = AsyncMock(return_value=file_obj)
    mock_context.job_queue = None

    with patch.object(handlers, "_execute_evaluation", AsyncMock()):
        await handlers.on_message(mock_update, mock_context)
        await asyncio.sleep(0)

    cached = handlers._cached_photo_entry(66814)
    assert cached is not None
    assert cached["media_b64"]
    # The photo is resolvable for an edit through the reply target ID.
    assert handlers._find_photo_in_reply_chain(66814) == cached


@pytest.mark.asyncio
async def test_reply_to_evicted_photo_edits_that_photo_not_newest_generated_image(test_setup):
    """Regression (log 2026-11-10): a reply to an old photo must edit that photo, not the
    bot's most recent generated image."""
    p, s, m, llm, handlers = test_setup
    garage_bytes = _tiny_png("red")
    chicken_bytes = _tiny_png("blue")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=66844))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=66845))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    # The bot's freshly generated image is the newest photo in history.
    s.append_chat_message({
        "id": 66842,
        "from_user_id": 9999,
        "from_user_name": "Pletykas",
        "text": "[Generated Image: an evil chicken] A gonosz tyuk",
        "media_type": "photo",
        "media_b64": base64.b64encode(chicken_bytes).decode("utf-8"),
        "reply_to_msg_id": 66841,
    })
    # The user replies to an older photo that has already been evicted from history.
    s.append_chat_message({
        "id": 66843,
        "from_user_id": 133687316,
        "from_user_name": "Norbert \"Nonoo\" Varga",
        "text": "pletyi mutasd meg, hogy fog kinezni a garazsajto befalazva ket ablakkal meg kozepen egy ajtoval",
        "media_type": "none",
        "reply_to_msg_id": 66814,
        "reply_to_user_name": "Norbert \"Nonoo\" Varga",
    })
    handlers._cache_reply_photo("66814", base64.b64encode(garage_bytes).decode("utf-8"))

    eval_result = (
        None,
        None,
        {
            "prompt": "garage door walled in with two windows and a door",
            "caption": "Tessek, a garazsajto befalazva",
            "source": "reply",
            "mode": "modify",
        },
        None,
    )
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)) as mock_text, \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=66843)

    resolver = mock_text.call_args.kwargs["photo_resolver"]
    assert resolver("66814") == garage_bytes
    assert resolver("66842") == chicken_bytes
    assert mock_gen.call_args.kwargs["base_image_bytes"] == garage_bytes


@pytest.mark.asyncio
async def test_unresolved_reply_does_not_attach_unrelated_photo(test_setup):
    """When a reply target is not a photo, no other image may be guessed for the vision turn."""
    p, s, m, llm, handlers = test_setup
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(700, "blue", "[Photo]"))
    s.append_chat_message({
        "id": 701,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "make it darker",
        "media_type": "none",
        "reply_to_msg_id": 640,
        "reply_to_user_name": "User",
    })

    with patch.object(llm, "describe_and_reply_image", AsyncMock()) as mock_vision, \
         patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, None, None))) as mock_text, \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=701)

    mock_vision.assert_not_awaited()
    mock_text.assert_awaited_once()
    mock_bot.send_photo.assert_not_awaited()


@pytest.mark.asyncio
async def test_regenerate_request_does_not_attach_previous_generated_image(test_setup):
    """A rewrite-prompt/regenerate request must not auto-attach the previous generated image."""
    p, s, m, llm, handlers = test_setup
    generated_bytes = _tiny_png("blue")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=68841))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=68842))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 68839,
        "from_user_id": 9999,
        "from_user_name": "Pletykas",
        "text": "[Generated Image: ugly 1998 PC game screenshot] Tessék",
        "media_type": "photo",
        "media_b64": base64.b64encode(generated_bytes).decode("utf-8"),
        "reply_to_msg_id": 68837,
    })
    s.append_chat_message({
        "id": 68840,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "pletyi ird at teljesen a kibaszott promptodat mert teljesen rossz a megkozelites, generald ujra",
        "media_type": "none",
    })

    eval_result = (
        None,
        None,
        {"prompt": "A completely new prompt", "caption": "Új kép", "source": "new", "mode": "generate"},
        None,
    )
    with patch.object(llm, "describe_and_reply_image", AsyncMock()) as mock_vision, \
         patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=68840)

    mock_vision.assert_not_awaited()
    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["base_image_bytes"] is None


@pytest.mark.asyncio
async def test_model_requests_previous_generated_image_for_edit(test_setup):
    """The model requests the last generated image, sees it, then emits a modify action for it."""
    p, s, m, llm, handlers = test_setup
    generated_bytes = _tiny_png("blue")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.username = "pletykas_bot"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=68841))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=68842))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 68839,
        "from_user_id": 9999,
        "from_user_name": "Pletykas",
        "text": "[Generated Image: ugly 1998 PC game screenshot] Tessék",
        "media_type": "photo",
        "media_b64": base64.b64encode(generated_bytes).decode("utf-8"),
        "reply_to_msg_id": 68837,
    })
    s.append_chat_message({
        "id": 68840,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "pletyi legyen kicsit sötétebb",
        "media_type": "none",
    })

    vision_response = (
        "<GENERATE_IMAGE>\n"
        "Prompt: Make the scene darker\n"
        "Caption: Sötétebb lett\n"
        "Source: 68839\n"
        "Mode: modify\n"
        "</GENERATE_IMAGE>"
    )
    with patch.object(llm, "_call_openai_compatible", AsyncMock(return_value=("<FETCH_IMAGE:68839>", 10, 5))), \
         patch.object(llm, "_call_vision_model", AsyncMock(return_value=(vision_response, 50, 10))) as mock_vision, \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=68840)

    mock_vision.assert_awaited_once()
    vision_kwargs = mock_vision.call_args.kwargs
    assert vision_kwargs["image_bytes"] == generated_bytes
    assert "requested message ID 68839" in vision_kwargs["user_content_prompt"]
    assert mock_gen.call_args.kwargs["base_image_bytes"] == generated_bytes


@pytest.mark.asyncio
async def test_model_requests_multiple_previous_photos(test_setup):
    """The model can request several earlier photos in one turn and receives them in order."""
    p, s, m, llm, handlers = test_setup
    red_bytes = _tiny_png("red")
    blue_bytes = _tiny_png("blue")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.username = "pletykas_bot"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=68900))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(100, "red", "[Photo: a red cat]"))
    s.append_chat_message(_photo_history_entry(200, "blue", "[Photo: a blue dog]"))
    s.append_chat_message({
        "id": 300,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "pletyi hasonlitsd ossze a ket kepet",
        "media_type": "none",
    })

    with patch.object(llm, "_call_openai_compatible", AsyncMock(return_value=("<FETCH_IMAGE:100, 200>", 10, 5))), \
         patch.object(llm, "_call_vision_model", AsyncMock(return_value=("A kutya nagyobb, mint a cica.", 50, 10))) as mock_vision, \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=300)

    mock_vision.assert_awaited_once()
    vision_kwargs = mock_vision.call_args.kwargs
    assert vision_kwargs["image_bytes"] == red_bytes
    assert vision_kwargs["extra_image_bytes"] == [blue_bytes]
    assert "requested message ID 100" in vision_kwargs["user_content_prompt"]
    assert "requested message ID 200" in vision_kwargs["user_content_prompt"]
    mock_bot.send_message.assert_awaited_once()
    assert "A kutya nagyobb" in mock_bot.send_message.call_args.kwargs["text"]


@pytest.mark.asyncio
async def test_image_source_id_used_when_mode_is_generate(test_setup):
    """Source: <id> alone (without Mode: modify) still loads the referenced image."""
    p, s, m, llm, handlers = test_setup
    cat_bytes = _tiny_png("blue")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(101, "blue", "[Photo: a blue cat]"))
    s.append_chat_message({
        "id": 102,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "generate a variant of message 101",
        "media_type": "none",
    })

    reply_eval = (
        None,
        None,
        {"prompt": "a blue cat variant", "caption": "Here it is", "source": "101", "mode": "generate"},
        None,
    )
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=reply_eval)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=102)

    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["base_image_bytes"] == cat_bytes


@pytest.mark.asyncio
async def test_execute_evaluation_annotation_dialect_posts_image(test_setup):
    """Regression: a reply imitating the '[Generated Image: ...]' history note must generate and
    post the image instead of sending the note as a text message."""
    import base64
    from PIL import Image
    import io
    p, s, m, llm, handlers = test_setup

    img = Image.new("RGB", (100, 100), color="green")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    fake_img_bytes = buf.getvalue()

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.username = "pletykas_bot"
    mock_bot.set_message_reaction = AsyncMock()
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=63614))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=63615))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 63620,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi, generalj kepet a szuleidrol",
        "timestamp_str": "15:20",
        "media_type": "none",
        "media_b64": None,
    })

    annotated = (
        "[Generated Image: A portrait of a middle-aged couple in a cozy, warmly lit living room.]"
        " Tessék, Nonoo, itt vannak a szüleim! 😏"
    )

    # Exercise the real parsing chain: only the transport call is mocked.
    p.model_api_base = "https://example.com/api/v1"
    with patch.object(llm, "_call_openai_compatible", AsyncMock(return_value=(annotated, 10, 5))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=fake_img_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=63620)

    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["prompt"] == "A portrait of a middle-aged couple in a cozy, warmly lit living room."
    mock_bot.send_photo.assert_awaited_once()
    assert mock_bot.send_photo.call_args.kwargs["caption"] == "Tessék, Nonoo, itt vannak a szüleim! 😏"
    mock_bot.send_message.assert_awaited_once()
    assert "🎨" in mock_bot.send_message.call_args.kwargs["text"]


@pytest.mark.asyncio
async def test_image_mode_edit_alias_uses_source_id(test_setup):
    """Mode drift ('edit' instead of 'modify') must still load the referenced Source photo."""
    p, s, m, llm, handlers = test_setup
    photo_bytes = _tiny_png("purple")
    out_bytes = _tiny_png("orange")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(201, "purple", "[Photo: a purple cat]"))
    s.append_chat_message({
        "id": 202,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "edit the image",
        "media_type": "none",
    })

    eval_result = (
        None,
        None,
        {"prompt": "make the cat orange", "caption": "Done", "source": "201", "mode": "edit"},
        None,
    )
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=202)

    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["base_image_bytes"] == photo_bytes


@pytest.mark.asyncio
async def test_image_modify_without_source_skips_generation(test_setup):
    """A modify request with no resolvable image must not silently generate a fresh image."""
    p, s, m, llm, handlers = test_setup

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 301,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "edit the image",
        "media_type": "none",
    })
    reply_eval = (
        None,
        None,
        {"prompt": "make it green", "caption": "", "source": "999", "mode": "modify"},
        None,
    )
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=reply_eval)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=_tiny_png("green"))) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=301)

    mock_gen.assert_not_awaited()
    mock_bot.send_photo.assert_not_awaited()
    mock_bot.send_message.assert_awaited()
    assert "couldn't find the image" in mock_bot.send_message.call_args.kwargs["text"]


@pytest.mark.asyncio
async def test_multiple_described_photos_defer_to_text_model(test_setup):
    """With several described photos, the text model resolves the exact Source ID."""
    p, s, m, llm, handlers = test_setup
    cat_bytes = _tiny_png("red")
    out_bytes = _tiny_png("green")

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=900))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=901))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_photo_history_entry(401, "red", "[Photo: a red cat]"))
    s.append_chat_message(_photo_history_entry(402, "blue", "[Photo: a blue dog]"))
    s.append_chat_message({
        "id": 403,
        "from_user_id": 1,
        "from_user_name": "User",
        "text": "edit the cat photo",
        "media_type": "none",
    })

    reply_eval = (
        None,
        None,
        {"prompt": "make the cat green", "caption": "Done", "source": "401", "mode": "modify"},
        None,
    )
    with patch.object(llm, "describe_and_reply_image", AsyncMock()) as mock_vision, \
         patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=reply_eval)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(return_value=out_bytes)) as mock_gen:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=403)

    mock_vision.assert_not_awaited()
    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["base_image_bytes"] == cat_bytes


def test_format_transcript_includes_reply_target_id(test_setup):
    p, s, m, llm, handlers = test_setup
    transcript = handlers._format_transcript([
        {
            "id": 10,
            "from_user_name": "Alice",
            "timestamp_str": "12:00",
            "reply_to_msg_id": 77,
            "reply_to_user_name": "Bob",
            "text": "see this",
        },
        {
            "id": 11,
            "from_user_name": "Alice",
            "timestamp_str": "12:01",
            "reply_to_msg_id": 88,
            "reply_to_user_name": None,
            "text": "and this",
        },
        {
            "id": 12,
            "from_user_name": "Carol",
            "timestamp_str": "12:02",
            "reply_to_msg_id": 10,
            "reply_to_user_name": "Alice",
            "reply_to_text": "iszonyat erces boszorkany hangon\nuvoltozott valamit egy no romanul a palyaudvaron",
            "text": "csinalj errol kepet",
        },
    ])
    assert "(replying to Bob, message ID: 77)" in transcript
    assert "(replying to message ID: 88)" in transcript
    assert (
        '(replying to Alice, message ID: 10: "iszonyat erces boszorkany hangon '
        'uvoltozott valamit egy no romanul a palyaudvaron")'
    ) in transcript


@pytest.mark.asyncio
async def test_on_message_records_replied_to_text(test_setup):
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)

    mock_reply = MagicMock()
    mock_reply.message_id = 67835
    mock_reply.from_user.full_name = "Oshkosh Gosh"
    mock_reply.text = "iszonyat erces boszorkany hangon uvoltozott valamit egy no romanul a palyaudvaron"
    mock_reply.caption = None
    mock_reply.photo = []
    mock_reply.video = None
    mock_reply.voice = None
    mock_reply.document = None
    mock_reply.sticker = None
    mock_reply.animation = None

    mock_msg = MagicMock()
    mock_msg.message_id = 67870
    mock_msg.from_user.id = 555
    mock_msg.from_user.full_name = "Norbert"
    mock_msg.text = "pletyi errol a jelenetrol keszits kepet"
    mock_msg.caption = None
    mock_msg.photo = []
    mock_msg.voice = None
    mock_msg.audio = None
    mock_msg.video = None
    mock_msg.video_note = None
    mock_msg.document = None
    mock_msg.sticker = None
    mock_msg.animation = None
    mock_msg.reply_to_message = mock_reply
    mock_msg.entities = []
    mock_msg.migrate_to_chat_id = None
    mock_msg.date = None

    mock_chat = MagicMock(id=p.group_chat_id, type="supergroup")
    mock_update = MagicMock(effective_chat=mock_chat, effective_message=mock_msg, effective_user=mock_msg.from_user)
    mock_context = MagicMock()
    mock_context.bot.id = 999999
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.first_name = "Pletykas"
    mock_context.job_queue.run_once = MagicMock(return_value=MagicMock())

    await handlers.on_message(mock_update, mock_context)

    entry = s.get_chat_history()[-1]
    assert entry["reply_to_text"] == mock_reply.text
    assert (
        '(replying to Oshkosh Gosh, message ID: 67835: "iszonyat erces boszorkany hangon '
        'uvoltozott valamit egy no romanul a palyaudvaron")'
    ) in handlers._format_transcript([entry])


@pytest.mark.asyncio
async def test_image_safety_block_replies_in_character(test_setup):
    import base64
    from PIL import Image
    import io
    p, s, m, llm, handlers = test_setup

    img = Image.new("RGB", (100, 100), color="red")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    fake_img_bytes = buf.getvalue()

    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.set_message_reaction = AsyncMock()
    mock_bot.send_photo = AsyncMock(return_value=MagicMock(message_id=63614))
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=63615))
    mock_bot.send_chat_action = AsyncMock()
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 63612,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Photo: two guys on a plane]",
        "media_type": "photo",
        "media_b64": base64.b64encode(fake_img_bytes).decode("utf-8"),
    })
    s.append_chat_message({
        "id": 63613,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi, alakitsd a kepet gonosz orvos portreva",
        "media_type": "none",
    })

    eval_result = (
        None,
        None,
        {"prompt": "Evil doctor portrait", "caption": "", "source": "63612", "mode": "modify"},
        None,
    )

    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_image", AsyncMock(side_effect=ImageSafetyBlockedError("blocked due to safety violations"))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=63613)

    # No photo dispatched; the group gets the in-character policy notice instead of the generic failure
    mock_bot.send_photo.assert_not_awaited()
    mock_bot.send_message.assert_awaited()
    sent_text = mock_bot.send_message.call_args.kwargs["text"]
    assert "szűrő" in sent_text or "safety filter" in sent_text
    assert "couldn't generate" not in sent_text


@pytest.mark.asyncio
async def test_debug_mode_logs_group_messages(test_setup, capsys):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=4001))
    mock_context = MagicMock(bot=mock_bot)

    mock_update = MagicMock()
    mock_chat = MagicMock()
    mock_chat.id = p.group_chat_id
    mock_chat.type = "supergroup"
    mock_msg = MagicMock()
    mock_msg.message_id = 12345
    mock_msg.text = "Hello group chat!"
    mock_msg.caption = None
    mock_msg.photo = None
    mock_msg.voice = None
    mock_msg.audio = None
    mock_msg.video = None
    mock_msg.video_note = None
    mock_msg.document = None
    mock_msg.sticker = None
    mock_msg.animation = None
    mock_msg.reply_to_message = None
    mock_msg.entities = []
    mock_msg.from_user = MagicMock(id=42, full_name="Alice")
    mock_update.effective_chat = mock_chat
    mock_update.effective_message = mock_msg

    # Debug mode OFF: nothing on stdout, but the entry is captured in memory
    s.set_debug_mode(False)
    capsys.readouterr()
    await handlers.on_message(mock_update, mock_context)
    assert capsys.readouterr().out == ""
    captured = s.debug_log.dump()
    assert "--- [DEBUG TELEGRAM GROUP INCOMING] ---" in captured
    assert "Alice" in captured
    assert "Hello group chat!" in captured

    # Debug mode ON: the same entry is additionally streamed to stdout
    s.set_debug_mode(True)
    mock_msg.message_id = 12346
    await handlers.on_message(mock_update, mock_context)
    out = capsys.readouterr().out
    assert "--- [DEBUG TELEGRAM GROUP INCOMING] ---" in out
    assert "12346" in out
    assert s.debug_log.dump().count("--- [DEBUG TELEGRAM GROUP INCOMING] ---") == 2

    # Outgoing message captured and printed
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("Hi Alice!", None, None, None))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=12346)
    out = capsys.readouterr().out
    assert "--- [DEBUG TELEGRAM GROUP OUTGOING] ---" in out
    assert "Hi Alice!" in out
    assert "Hi Alice!" in s.debug_log.dump()


@pytest.mark.asyncio
async def test_cmd_debuglog_downloads_memory_log(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_update = MagicMock()
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_msg.reply_document = AsyncMock()
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()
    mock_context.args = []

    # Empty log -> informational text, no document
    s.set_debug_mode(False)
    await handlers.cmd_debuglog(mock_update, mock_context)
    mock_msg.reply_document.assert_not_awaited()
    assert "empty" in mock_msg.reply_text.call_args[0][0]

    # Debug OFF still captures, so the download carries the payload
    llm._log_debug_payload("TEST_REQ", "hello")
    await handlers.cmd_debuglog(mock_update, mock_context)
    mock_msg.reply_document.assert_awaited_once()
    kwargs = mock_msg.reply_document.call_args[1]
    assert kwargs["filename"] == "pletykas-debuglog.txt"
    body = kwargs["document"].getvalue().decode("utf-8")
    assert "--- [DEBUG TEST_REQ] ---" in body
    assert "hello" in body

@pytest.mark.asyncio
async def test_cmd_memories_and_load_workflow(test_setup):
    import json
    p, s, m, llm, handlers = test_setup
    mock_update = MagicMock()
    mock_chat = MagicMock(type="private")
    mock_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.document = None
    mock_msg.reply_text = AsyncMock()
    mock_msg.reply_document = AsyncMock()
    mock_update.effective_chat = mock_chat
    mock_update.effective_user = mock_user
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    # 1. /memories uploads JSON file as document
    mock_context.args = []
    await handlers.cmd_memories(mock_update, mock_context)
    mock_msg.reply_document.assert_awaited_once()

    # 2. /memories load prompts user and registers waiting state
    mock_context.args = ["load"]
    await handlers.cmd_memories(mock_update, mock_context)
    assert mock_user.id in handlers._waiting_for_memory_upload

    # 3. User sends valid JSON file document
    new_mem_data = {
        "version": 1,
        "memories": [
            {"topic": "Dan", "content": "DevOps expert"}
        ],
        "dynamics": [],
        "inside_jokes": []
    }
    raw_bytes = json.dumps(new_mem_data).encode("utf-8")

    mock_doc = MagicMock()
    mock_doc.file_id = "doc123"
    mock_doc.file_name = "new_memories.json"
    mock_doc.mime_type = "application/json"

    mock_file = MagicMock()
    async def fake_download(buf):
        buf.write(raw_bytes)
    mock_file.download_to_memory = fake_download
    mock_context.bot.get_file = AsyncMock(return_value=mock_file)

    doc_msg = MagicMock()
    doc_msg.document = mock_doc
    doc_msg.text = None
    doc_msg.caption = None
    doc_msg.reply_text = AsyncMock()
    doc_update = MagicMock()
    doc_update.effective_chat = mock_chat
    doc_update.effective_user = mock_user
    doc_update.effective_message = doc_msg

    await handlers.on_message(doc_update, mock_context)

    # Verify memory was updated and user is no longer in waiting state
    assert mock_user.id not in handlers._waiting_for_memory_upload
    assert len(m.get_all_memories()["memories"]) == 1
    assert m.get_all_memories()["memories"][0]["topic"] == "Dan"
    doc_msg.reply_text.assert_awaited()
    assert "Successfully" in doc_msg.reply_text.call_args[0][0]

@pytest.mark.asyncio
async def test_cmd_prompt_and_load_workflow(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_update = MagicMock()
    mock_chat = MagicMock(type="private")
    mock_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.document = None
    mock_msg.reply_text = AsyncMock()
    mock_msg.reply_document = AsyncMock()
    mock_update.effective_chat = mock_chat
    mock_update.effective_user = mock_user
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    # 1. /prompt uploads prompt file as document
    mock_context.args = []
    await handlers.cmd_prompt(mock_update, mock_context)
    mock_msg.reply_document.assert_awaited_once()
    doc_call_kwargs = mock_msg.reply_document.call_args[1]
    assert doc_call_kwargs["filename"] == "prompt.txt"

    # 2. /prompt load prompts user and registers waiting state
    mock_context.args = ["load"]
    await handlers.cmd_prompt(mock_update, mock_context)
    assert mock_user.id in handlers._waiting_for_prompt_upload

    # 3. User sends valid prompt text file document
    new_prompt_text = "You are a friendly Hungarian tavern gossip."
    raw_bytes = new_prompt_text.encode("utf-8")

    mock_doc = MagicMock()
    mock_doc.file_id = "prompt_doc_1"
    mock_doc.file_name = "new_prompt.txt"
    mock_doc.mime_type = "text/plain"

    mock_file = MagicMock()
    async def fake_download(buf):
        buf.write(raw_bytes)
    mock_file.download_to_memory = fake_download
    mock_context.bot.get_file = AsyncMock(return_value=mock_file)

    doc_msg = MagicMock()
    doc_msg.document = mock_doc
    doc_msg.text = None
    doc_msg.caption = None
    doc_msg.reply_text = AsyncMock()
    doc_update = MagicMock()
    doc_update.effective_chat = mock_chat
    doc_update.effective_user = mock_user
    doc_update.effective_message = doc_msg

    await handlers.on_message(doc_update, mock_context)

    # Verify prompt was updated and user is no longer in waiting state
    assert mock_user.id not in handlers._waiting_for_prompt_upload
    assert s.get_system_prompt() == new_prompt_text
    doc_msg.reply_text.assert_awaited()
    assert "Successfully" in doc_msg.reply_text.call_args[0][0]

    # 4. User sends empty prompt file
    handlers._waiting_for_prompt_upload.add(mock_user.id)
    empty_file = MagicMock()
    async def fake_empty_download(buf):
        buf.write(b"   \n  ")
    empty_file.download_to_memory = fake_empty_download
    mock_context.bot.get_file = AsyncMock(return_value=empty_file)
    doc_msg.reply_text.reset_mock()

    await handlers.on_message(doc_update, mock_context)
    assert "empty" in doc_msg.reply_text.call_args[0][0].lower()
    assert s.get_system_prompt() == new_prompt_text
def test_split_into_html_pre_chunks():
    from handlers import split_into_html_pre_chunks
    # Single short chunk
    chunks = split_into_html_pre_chunks("Short text", header="Header")
    assert len(chunks) == 1
    assert chunks[0] == "Header\n<pre>Short text</pre>"

    # Long text with special characters
    long_text = "Line with <b> & \"quotes\" and <tags>\n" * 150
    chunks = split_into_html_pre_chunks(long_text, header="Header", max_escaped_len=1000)
    assert len(chunks) > 1
    for idx, c in enumerate(chunks):
        assert len(c) <= 1200
        assert f"Header (Part {idx + 1}/{len(chunks)}):" in c
        assert "<pre>" in c and "</pre>" in c
        assert "&lt;b&gt;" in c



def test_parse_interval_relativedelta_and_helpers():
    from handlers import (
        parse_interval_relativedelta,
        serialize_interval,
        deserialize_interval,
        parse_schedule_time,
    )
    from dateutil.relativedelta import relativedelta
    import zoneinfo

    # Single units
    assert parse_interval_relativedelta("2h") == relativedelta(hours=2)
    assert parse_interval_relativedelta("3 days") == relativedelta(days=3)
    assert parse_interval_relativedelta("1 month") == relativedelta(months=1)
    assert parse_interval_relativedelta("1 year") == relativedelta(years=1)
    assert parse_interval_relativedelta("30 mins") == relativedelta(minutes=30)
    assert parse_interval_relativedelta("2 weeks") == relativedelta(days=14)

    # Compound units
    compound = parse_interval_relativedelta("1 month 2 days 3 hours")
    assert compound == relativedelta(months=1, days=2, hours=3)

    # Clamping < 60s by default (for periodic schedules)
    clamped = parse_interval_relativedelta("10s")
    assert clamped == relativedelta(seconds=60)
    clamped20 = parse_interval_relativedelta("20s")
    assert clamped20 == relativedelta(seconds=60)

    # unclamped with min_seconds=1 (for oneshot schedules)
    unclamped = parse_interval_relativedelta("20s", min_seconds=1)
    assert unclamped == relativedelta(seconds=20)
    # Invalid unit returns None
    assert parse_interval_relativedelta("blabla") is None
    assert parse_interval_relativedelta("") is None

    # Serialization / Deserialization
    rd = relativedelta(years=1, months=2, days=3, hours=4, minutes=5, seconds=6)
    serialized = serialize_interval(rd)
    assert serialized == {"years": 1, "months": 2, "days": 3, "hours": 4, "minutes": 5, "seconds": 6}
    deserialized = deserialize_interval(serialized)
    assert deserialized == rd

    # parse_schedule_time
    tz = zoneinfo.ZoneInfo("UTC")
    now = datetime(2026, 9, 26, 12, 0, 0, tzinfo=tz)

    # Relative offset
    res_rel = parse_schedule_time("in 2h", tz, now)
    assert res_rel == datetime(2026, 9, 26, 14, 0, 0, tzinfo=tz)
    res_rel2 = parse_schedule_time("+3 days", tz, now)
    assert res_rel2 == datetime(2026, 9, 29, 12, 0, 0, tzinfo=tz)
    res_rel3 = parse_schedule_time("+20s", tz, now)
    assert res_rel3 == datetime(2026, 9, 26, 12, 0, 20, tzinfo=tz)
    # Time-only (later today)
    res_time = parse_schedule_time("18:30", tz, now)
    assert res_time == datetime(2026, 9, 26, 18, 30, 0, tzinfo=tz)

    # Time-only (already passed today -> next day)
    res_time_past = parse_schedule_time("09:00", tz, now)
    assert res_time_past == datetime(2026, 9, 27, 9, 0, 0, tzinfo=tz)

    # Absolute ISO timestamp
    res_iso = parse_schedule_time("2026-10-01T10:00:00", tz, now)
    assert res_iso == datetime(2026, 10, 1, 10, 0, 0, tzinfo=tz)

    # Invalid
    assert parse_schedule_time("invalid_date_xyz", tz, now) is None


@pytest.mark.asyncio
async def test_execute_evaluation_with_schedule_actions(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=2001))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    # 1. LLM outputs oneshot schedule creation
    sched_create_spec = {
        "action": "create",
        "type": "oneshot",
        "time": "+1h",
        "interval": "",
        "start": "",
        "description": "Remind Alice about meeting",
    }
    eval_res = ("Rendben, észben tartom!", None, None, sched_create_spec)

    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_res)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)

    replies = s.get_scheduled_replies()
    assert len(replies) == 1
    created_id = replies[0]["id"]
    assert replies[0]["description"] == "Remind Alice about meeting"
    assert replies[0]["type"] == "oneshot"
    mock_context.job_queue.run_once.assert_called_once()

    # 2. LLM outputs reschedule to next day, preserving description and trigger link
    now = s.get_current_time()
    next_day_str = (now + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    sched_reschedule_spec = {
        "action": "reschedule",
        "schedule_id": created_id,
        "time": next_day_str,
        "interval": "",
        "start": "",
        "description": "",
    }
    resched_eval_res = ("Át is raktam holnapra!", None, None, sched_reschedule_spec)
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=resched_eval_res)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1236)

    rescheduled = s.get_scheduled_reply(created_id)
    assert rescheduled is not None
    assert datetime.fromisoformat(rescheduled["target_time"]) == (now + timedelta(days=1)).replace(microsecond=0)
    assert rescheduled["description"] == "Remind Alice about meeting"
    assert rescheduled["target_msg_id"] == 1234
    assert mock_context.job_queue.run_once.call_count == 2

    # Unknown reschedule ID is ignored without disturbing active schedules
    missing_reschedule_spec = {
        "action": "reschedule",
        "schedule_id": "sched_missing",
        "time": "+2h",
        "interval": "",
        "start": "",
        "description": "",
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("Nem találom.", None, None, missing_reschedule_spec))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1237)
    assert len(s.get_scheduled_replies()) == 1
    assert s.get_scheduled_reply(created_id)["target_time"] == rescheduled["target_time"]
    assert mock_context.job_queue.run_once.call_count == 2

    # 3. LLM outputs cancellation
    sched_cancel_spec = {
        "action": "cancel",
        "schedule_id": created_id,
    }
    cancel_eval_res = ("Törölve az emlékeztető!", None, None, sched_cancel_spec)
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=cancel_eval_res)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1235)

    assert len(s.get_scheduled_replies()) == 0


@pytest.mark.asyncio
async def test_reschedule_periodic_schedule_updates_interval_and_description(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=2101))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    now = s.get_current_time()
    periodic_id = s.add_scheduled_reply({
        "id": "sched_periodic_resched",
        "type": "periodic",
        "target_msg_id": None,
        "target_time": (now + timedelta(hours=1)).isoformat(),
        "interval_str": "1 day",
        "interval_spec": {"years": 0, "months": 0, "days": 1, "hours": 0, "minutes": 0, "seconds": 0},
        "description": "Daily check",
        "created_at": now.isoformat(),
    })
    spec = {
        "action": "reschedule",
        "schedule_id": periodic_id,
        "time": "+2 days",
        "interval": "3 days",
        "start": "",
        "description": "Every third day check",
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("Frissítve!", None, None, spec))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1240)

    updated = s.get_scheduled_reply(periodic_id)
    assert updated is not None
    assert updated["interval_str"] == "3 days"
    assert updated["interval_spec"] == {"years": 0, "months": 0, "days": 3, "hours": 0, "minutes": 0, "seconds": 0}
    assert updated["description"] == "Every third day check"
    assert datetime.fromisoformat(updated["target_time"]) > now + timedelta(days=1)
    mock_context.job_queue.run_once.assert_called_once()


@pytest.mark.asyncio
async def test_scheduled_reply_callback_oneshot_and_periodic(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=5001))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    # 1. Oneshot reply execution
    s_id = s.add_scheduled_reply({
        "id": "sched_oneshot_1",
        "type": "oneshot",
        "target_msg_id": 42,
        "target_time": "2026-09-26T14:00:00+00:00",
        "interval_str": None,
        "interval_spec": None,
        "description": "Remind Bob to submit timesheet",
        "created_at": "2026-09-26T12:00:00+00:00",
    })

    job_mock = MagicMock()
    job_mock.data = {"schedule_id": s_id}
    mock_context.job = job_mock

    with patch.object(llm, "generate_scheduled_reply", AsyncMock(return_value="Hahó Bob, ne feledd a timesheetet! 😉")):
        await handlers._scheduled_reply_callback(mock_context)

    mock_bot.send_message.assert_awaited()
    assert mock_bot.send_message.call_args.kwargs["chat_id"] == p.group_chat_id
    assert mock_bot.send_message.call_args.kwargs["reply_to_message_id"] == 42
    assert "timesheetet" in mock_bot.send_message.call_args.kwargs["text"]
    # Oneshot reply is removed from state after firing
    assert s.get_scheduled_reply(s_id) is None

    # 2. Periodic reply execution
    p_id = s.add_scheduled_reply({
        "id": "sched_periodic_1",
        "type": "periodic",
        "target_msg_id": None,
        "target_time": "2026-09-26T14:00:00+00:00",
        "interval_str": "1 day",
        "interval_spec": {"years": 0, "months": 0, "days": 1, "hours": 0, "minutes": 0, "seconds": 0},
        "description": "Daily standup reminder",
        "created_at": "2026-09-26T12:00:00+00:00",
    })
    job_mock.data = {"schedule_id": p_id}

    with patch.object(llm, "generate_scheduled_reply", AsyncMock(return_value="Kezdődik a napi standup! 🚀")):
        await handlers._scheduled_reply_callback(mock_context)

    # Periodic reply is NOT removed; its target_time is updated to the future
    updated_p = s.get_scheduled_reply(p_id)
    assert updated_p is not None
    assert datetime.fromisoformat(updated_p["target_time"]) > s.get_current_time()


@pytest.mark.asyncio
async def test_execute_evaluation_with_watch_schedule(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=2201))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    watch_description = (
        "Check https://www.gerecse50.hu/gerecse-50 every day and notify the group if this year's "
        "tour date is available; otherwise stay silent."
    )
    watch_spec = {
        "action": "create",
        "type": "periodic",
        "time": "",
        "interval": "1d",
        "start": "",
        "mode": "watch",
        "description": watch_description,
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("Figyelem az oldalt!", None, None, watch_spec))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)

    replies = s.get_scheduled_replies()
    assert len(replies) == 1
    created = replies[0]
    assert created["type"] == "periodic"
    assert created["mode"] == "watch"
    assert created["description"] == watch_description
    assert mock_context.job_queue.run_once.call_count == 1

    # Ordinary periodic schedules do not get watch mode.
    normal_spec = dict(watch_spec, mode="", description="Daily standup reminder")
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("Beállítva!", None, None, normal_spec))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1235)
    normal = [r for r in s.get_scheduled_replies() if r["id"] != created["id"]][0]
    assert "mode" not in normal

    # Rescheduling can update the description and enable watch mode.
    reschedule_spec = {
        "action": "reschedule",
        "schedule_id": normal["id"],
        "time": "",
        "interval": "2 days",
        "start": "",
        "mode": "watch",
        "description": "Check the page every two days and notify when it changes",
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("Frissítve!", None, None, reschedule_spec))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1237)
    updated = s.get_scheduled_reply(normal["id"])
    assert updated is not None
    assert updated["mode"] == "watch"
    assert updated["description"] == "Check the page every two days and notify when it changes"


@pytest.mark.asyncio
async def test_scheduled_reply_callback_watch_silent_keeps_schedule(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=5101))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    now = s.get_current_time()
    p_id = s.add_scheduled_reply({
        "id": "sched_watch_silent",
        "type": "periodic",
        "target_msg_id": 42,
        "target_time": now.isoformat(),
        "interval_str": "1 hour",
        "interval_spec": {"years": 0, "months": 0, "days": 0, "hours": 1, "minutes": 0, "seconds": 0},
        "description": "Check https://example.com/page and notify if the date appears; otherwise stay silent",
        "mode": "watch",
        "created_at": now.isoformat(),
    })
    job_mock = MagicMock()
    job_mock.data = {"schedule_id": p_id}
    mock_context.job = job_mock

    with patch.object(
        llm,
        "generate_scheduled_reply_result",
        AsyncMock(return_value=ScheduledReplyResult(text=None)),
    ) as mock_gen:
        await handlers._scheduled_reply_callback(mock_context)

    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["watch_mode"] is True
    mock_bot.send_message.assert_not_awaited()
    updated = s.get_scheduled_reply(p_id)
    assert updated is not None
    assert datetime.fromisoformat(updated["target_time"]) > now
    mock_context.job_queue.run_once.assert_called_once()


@pytest.mark.asyncio
async def test_scheduled_reply_callback_watch_reply_notifies_and_deletes(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=5102))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    now = s.get_current_time()
    p_id = s.add_scheduled_reply({
        "id": "sched_watch_match",
        "type": "periodic",
        "target_msg_id": 43,
        "target_time": now.isoformat(),
        "interval_str": "1 hour",
        "interval_spec": {"years": 0, "months": 0, "days": 0, "hours": 1, "minutes": 0, "seconds": 0},
        "description": "Check https://example.com/page and notify if the date appears; otherwise stay silent",
        "mode": "watch",
        "created_at": now.isoformat(),
    })
    job_mock = MagicMock()
    job_mock.data = {"schedule_id": p_id}
    mock_context.job = job_mock

    with patch.object(
        llm,
        "generate_scheduled_reply_result",
        AsyncMock(return_value=ScheduledReplyResult(text="Megjelent a hír! 🎉")),
    ) as mock_gen:
        await handlers._scheduled_reply_callback(mock_context)

    mock_bot.send_message.assert_awaited_once()
    assert mock_bot.send_message.call_args.kwargs["reply_to_message_id"] == 43
    assert "Megjelent a hír" in mock_bot.send_message.call_args.kwargs["text"]
    assert s.get_scheduled_reply(p_id) is None
    mock_context.job_queue.run_once.assert_not_called()
    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["watch_mode"] is True


@pytest.mark.asyncio
async def test_scheduled_reply_callback_watch_notifies_fetch_failure_and_keeps_schedule(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=5103))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    now = s.get_current_time()
    p_id = s.add_scheduled_reply({
        "id": "sched_watch_fetch_fail",
        "type": "periodic",
        "target_msg_id": 45,
        "target_time": now.isoformat(),
        "interval_str": "1 hour",
        "interval_spec": {"years": 0, "months": 0, "days": 0, "hours": 1, "minutes": 0, "seconds": 0},
        "description": "Check https://example.com/page and notify if the date appears; otherwise stay silent",
        "mode": "watch",
        "created_at": now.isoformat(),
    })
    job_mock = MagicMock()
    job_mock.data = {"schedule_id": p_id}
    mock_context.job = job_mock

    with patch.object(
        llm,
        "generate_scheduled_reply_result",
        AsyncMock(return_value=ScheduledReplyResult(
            text=None,
            fetch_failure="https://example.com/page: HTTP 404",
        )),
    ) as mock_gen:
        await handlers._scheduled_reply_callback(mock_context)

    mock_gen.assert_awaited_once()
    assert mock_gen.call_args.kwargs["watch_mode"] is True
    mock_bot.send_message.assert_awaited_once()
    sent_text = mock_bot.send_message.call_args.kwargs["text"]
    assert "couldn't check the watched page" in sent_text
    assert "HTTP 404" in sent_text
    assert "schedule stays active" in sent_text
    updated = s.get_scheduled_reply(p_id)
    assert updated is not None
    assert datetime.fromisoformat(updated["target_time"]) > now
    mock_context.job_queue.run_once.assert_called_once()


@pytest.mark.asyncio
async def test_scheduled_reply_callback_watch_keeps_schedule_on_failed_delivery(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(side_effect=RuntimeError("Telegram unavailable"))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    now = s.get_current_time()
    p_id = s.add_scheduled_reply({
        "id": "sched_watch_retry",
        "type": "periodic",
        "target_msg_id": 44,
        "target_time": now.isoformat(),
        "interval_str": "1 hour",
        "interval_spec": {"years": 0, "months": 0, "days": 0, "hours": 1, "minutes": 0, "seconds": 0},
        "description": "Check https://example.com/page and notify if the date appears; otherwise stay silent",
        "mode": "watch",
        "created_at": now.isoformat(),
    })
    job_mock = MagicMock()
    job_mock.data = {"schedule_id": p_id}
    mock_context.job = job_mock

    with patch.object(
        llm,
        "generate_scheduled_reply_result",
        AsyncMock(return_value=ScheduledReplyResult(text="Megjelent!")),
    ):
        await handlers._scheduled_reply_callback(mock_context)

    updated = s.get_scheduled_reply(p_id)
    assert updated is not None
    assert datetime.fromisoformat(updated["target_time"]) > now
    mock_context.job_queue.run_once.assert_called_once()


@pytest.mark.asyncio
async def test_cmd_scheduled_displays_watch_mode(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_update = MagicMock()
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_message = mock_msg
    mock_context = MagicMock(args=[], job_queue=MagicMock())
    now = s.get_current_time()
    s.add_scheduled_reply({
        "id": "sched_watch_display",
        "type": "periodic",
        "target_time": (now + timedelta(hours=1)).isoformat(),
        "interval_str": "1 hour",
        "interval_spec": {"years": 0, "months": 0, "days": 0, "hours": 1, "minutes": 0, "seconds": 0},
        "description": "Check the page and announce when available",
        "mode": "watch",
        "created_at": now.isoformat(),
    })
    await handlers.cmd_scheduled(mock_update, mock_context)
    text = mock_msg.reply_text.call_args[0][0]
    assert "periodic (every 1 hour)" in text
    assert "Mode:</b> watch" in text
    assert "auto-deletes after notification" in text


@pytest.mark.asyncio
async def test_scheduled_reply_callback_sleeping(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=6001))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    # Enable sleep mode
    s.set_sleep_schedule(enabled=True, sleep_start="00:00", sleep_end="23:59")
    assert s.is_sleeping() is True

    # Periodic reply during sleep hours: advances target_time, does NOT send message
    p_id = s.add_scheduled_reply({
        "id": "sched_periodic_quiet",
        "type": "periodic",
        "target_msg_id": None,
        "target_time": "2026-09-26T14:00:00+00:00",
        "interval_str": "1 day",
        "interval_spec": {"years": 0, "months": 0, "days": 1, "hours": 0, "minutes": 0, "seconds": 0},
        "description": "Periodic check",
        "created_at": "2026-09-26T12:00:00+00:00",
    })
    job_mock = MagicMock()
    job_mock.data = {"schedule_id": p_id}
    mock_context.job = job_mock

    await handlers._scheduled_reply_callback(mock_context)
    mock_bot.send_message.assert_not_awaited()
    assert s.get_scheduled_reply(p_id) is not None

    # Oneshot reply during sleep hours: executes anyway (explicit user request)
    o_id = s.add_scheduled_reply({
        "id": "sched_oneshot_quiet",
        "type": "oneshot",
        "target_msg_id": 99,
        "target_time": "2026-09-26T14:00:00+00:00",
        "interval_str": None,
        "interval_spec": None,
        "description": "Wake up Alice",
        "created_at": "2026-09-26T12:00:00+00:00",
    })
    job_mock.data = {"schedule_id": o_id}
    with patch.object(llm, "generate_scheduled_reply", AsyncMock(return_value="Ébresztő Alice!")):
        await handlers._scheduled_reply_callback(mock_context)
    mock_bot.send_message.assert_awaited_once()


def test_load_and_schedule_pending_replies(test_setup):
    from datetime import timedelta
    p, s, m, llm, handlers = test_setup
    mock_jq = MagicMock()
    mock_context = MagicMock(job_queue=mock_jq)

    now = s.get_current_time()
    tz = s.get_tzinfo()

    # 1. Future oneshot (> now) -> scheduled
    future_dt = now + timedelta(hours=2)
    s.add_scheduled_reply({
        "id": "sched_future",
        "type": "oneshot",
        "target_time": future_dt.isoformat(),
        "description": "Future job",
    })

    # 2. Overdue oneshot (< 15 min ago) -> scheduled to fire immediately (delay 1.0s)
    recent_past = now - timedelta(minutes=5)
    s.add_scheduled_reply({
        "id": "sched_recent_past",
        "type": "oneshot",
        "target_time": recent_past.isoformat(),
        "description": "Recent past job",
    })

    # 3. Expired oneshot (>= 15 min ago) -> discarded
    old_past = now - timedelta(hours=2)
    s.add_scheduled_reply({
        "id": "sched_expired",
        "type": "oneshot",
        "target_time": old_past.isoformat(),
        "description": "Expired job",
    })

    # 4. Periodic in past -> advanced to future and scheduled
    s.add_scheduled_reply({
        "id": "sched_periodic_past",
        "type": "periodic",
        "target_time": old_past.isoformat(),
        "interval_str": "1 day",
        "interval_spec": {"years": 0, "months": 0, "days": 1, "hours": 0, "minutes": 0, "seconds": 0},
        "description": "Periodic past job",
    })

    handlers.load_and_schedule_pending_replies(mock_context)

    # Expired job should be removed
    assert s.get_scheduled_reply("sched_expired") is None
    # Other 3 should be active
    assert s.get_scheduled_reply("sched_future") is not None
    assert s.get_scheduled_reply("sched_recent_past") is not None
    assert s.get_scheduled_reply("sched_periodic_past") is not None
    assert mock_jq.run_once.call_count == 3


@pytest.mark.asyncio
async def test_cmd_scheduled_and_status(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_update = MagicMock()
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_message = mock_msg
    mock_context = MagicMock(args=[], job_queue=MagicMock())

    # 1. /status with 0 scheduled replies
    await handlers.cmd_status(mock_update, mock_context)
    status_text = mock_msg.reply_text.call_args[0][0]
    assert "Scheduled Replies: <code>0 active (Next: None)</code>" in status_text

    # 2. /scheduled when empty
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_scheduled(mock_update, mock_context)
    assert "No active scheduled replies" in mock_msg.reply_text.call_args[0][0]

    # 3. Add scheduled reply and list
    s_id = s.add_scheduled_reply({
        "id": "sched_test_101",
        "type": "oneshot",
        "target_time": "2026-10-01T10:00:00+00:00",
        "description": "Send monthly report",
    })

    mock_msg.reply_text.reset_mock()
    await handlers.cmd_scheduled(mock_update, mock_context)
    list_text = mock_msg.reply_text.call_args[0][0]
    assert "sched_test_101" in list_text
    assert "Send monthly report" in list_text

    # 4. Status now reflects 1 active
    mock_msg.reply_text.reset_mock()
    await handlers.cmd_status(mock_update, mock_context)
    status_text2 = mock_msg.reply_text.call_args[0][0]
    assert "Scheduled Replies: <code>1 active" in status_text2

    # 5. Cancel scheduled reply
    mock_msg.reply_text.reset_mock()
    mock_context.args = ["cancel", s_id]
    await handlers.cmd_scheduled(mock_update, mock_context)
    cancel_text = mock_msg.reply_text.call_args[0][0]
    assert "has been cancelled" in cancel_text
    assert s.get_scheduled_reply(s_id) is None

    # 6. Cancel nonexistent schedule
    mock_msg.reply_text.reset_mock()
    mock_context.args = ["cancel", "nonexistent_id"]
    await handlers.cmd_scheduled(mock_update, mock_context)
    assert "not found" in mock_msg.reply_text.call_args[0][0]

@pytest.mark.asyncio
async def test_history_curation_thread_execution(test_setup):
    p, s, m, llm, handlers = test_setup
    s.append_memory_message({"id": 1, "text": "Alice: I love Rust"})
    s.append_memory_message({"id": 2, "text": "Bob: Me too!"})

    mock_curation_result = {
        "facts_to_add": [{"topic": "Alice", "content": "Enjoys Rust programming"}],
        "facts_to_update": [],
        "facts_to_discard": [],
        "dynamics_to_add": [{"members": ["Alice", "Bob"], "relation": "Rust enthusiasts"}],
        "dynamics_to_discard": [],
        "jokes_to_add": [{"title": "Rustacean", "context": "Alice and Bob's joke"}],
        "jokes_to_discard": [],
    }

    with patch.object(llm, "curate_memory", AsyncMock(return_value=mock_curation_result)):
        summary = await handlers.trigger_curation(blocking=True)

    assert summary["added_facts"] == 1
    assert summary["added_dynamics"] == 1
    assert summary["added_jokes"] == 1

    all_mem = m.get_all_memories()
    assert len(all_mem["memories"]) == 1
    assert all_mem["memories"][0]["topic"] == "Alice"
    assert len(all_mem["dynamics"]) == 1
    assert len(all_mem["inside_jokes"]) == 1
    assert m.get_last_curated_at() != ""


@pytest.mark.asyncio
async def test_history_curation_concurrent_lock(test_setup):
    p, s, m, llm, handlers = test_setup

    # Simulate an ongoing curation holding the lock
    handlers._curation_lock.acquire()
    try:
        # A non-blocking curation call should return empty dict and not block/raise
        summary = handlers._curate_worker(blocking=False)
        assert summary == {}
    finally:
        handlers._curation_lock.release()


def _days_ago_iso(days: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _seed_memory_file(path: str, memories=None, dynamics=None, inside_jokes=None) -> MemoryManager:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "version": 1,
            "last_curated_at": "",
            "memories": memories or [],
            "dynamics": dynamics or [],
            "inside_jokes": inside_jokes or [],
        }, f)
    mm = MemoryManager(path)
    mm.load()
    return mm


def test_compute_archive_candidates_age_basis():
    now = datetime(2026, 10, 8, 12, 0, 0, tzinfo=timezone.utc)
    hot = {
        "memories": [
            # Old created_at but refreshed recently => updated_at is the age basis
            {"topic": "Updated recently", "content": "x",
             "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-10-07T00:00:00Z"},
            {"topic": "Never refreshed", "content": "x",
             "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"},
            # Undateable entries are never candidates
            {"topic": "Undateable", "content": "x"},
        ],
        "dynamics": [{"members": ["A", "B"], "relation": "r", "created_at": "2026-01-01T00:00:00Z"}],
        "inside_jokes": [{"title": "J", "context": "c", "created_at": "2026-10-08T00:00:00Z"}],
    }
    candidates = _compute_archive_candidates(hot, 7, now=now)
    assert candidates["facts"] == ["Never refreshed"]
    assert candidates["dynamics"] == ["A & B"]
    assert candidates["jokes"] == []


@pytest.mark.asyncio
async def test_curate_worker_archive_candidates(test_setup):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        old_ts = _days_ago_iso(8)
        mid_ts = _days_ago_iso(2)
        fresh_ts = _days_ago_iso(0)
        handlers.memory = _seed_memory_file(
            os.path.join(td, "hot.json"),
            memories=[
                {"topic": "Old topic", "content": "old", "created_at": old_ts, "updated_at": old_ts},
                {"topic": "Mid topic", "content": "mid", "created_at": mid_ts, "updated_at": mid_ts},
                {"topic": "Fresh topic", "content": "fresh", "created_at": fresh_ts, "updated_at": fresh_ts},
            ],
            dynamics=[{"members": ["Alice", "Bob"], "relation": "Old friends", "created_at": old_ts}],
            inside_jokes=[{"title": "Old joke", "context": "old context", "created_at": old_ts}],
        )
        handlers.deep_memory = _seed_memory_file(os.path.join(td, "deep.json"))

        captured = {}

        async def fake_curate(current_memories, recent_transcript, deep_memories=None,
                              archive_candidates=None, archive_age_days=3):
            captured["deep_memories"] = deep_memories
            captured["archive_candidates"] = archive_candidates
            captured["archive_age_days"] = archive_age_days
            return {}

        with patch.object(llm, "curate_memory", AsyncMock(side_effect=fake_curate)):
            # Case A: default age (3 days) => only the 8-day-old entries are candidates
            await handlers.trigger_curation(blocking=True)
            assert captured["archive_age_days"] == 3
            assert captured["archive_candidates"] == {
                "facts": ["Old topic"], "dynamics": ["Alice & Bob"], "jokes": ["Old joke"],
            }
            assert captured["deep_memories"] == {"memories": [], "dynamics": [], "inside_jokes": []}

            # Case B: 2-day age => the 8-day and 2-day facts are both candidates
            s.set_deep_archive_days(2)
            await handlers.trigger_curation(blocking=True)
            assert captured["archive_age_days"] == 2
            assert captured["archive_candidates"]["facts"] == ["Old topic", "Mid topic"]

            # Case C: 0 disables age candidacy entirely
            s.set_deep_archive_days(0)
            await handlers.trigger_curation(blocking=True)
            assert captured["archive_candidates"] is None
            assert captured["archive_age_days"] == 0


@pytest.mark.asyncio
async def test_curate_worker_archive_and_promote_moves(test_setup):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        old_ts = _days_ago_iso(9)
        fresh_ts = _days_ago_iso(0)
        archived_ts = _days_ago_iso(30)
        handlers.memory = _seed_memory_file(
            os.path.join(td, "hot.json"),
            memories=[
                {"topic": "Old topic", "content": "old content", "created_at": old_ts, "updated_at": old_ts},
                {"topic": "Fresh topic", "content": "fresh", "created_at": fresh_ts, "updated_at": fresh_ts},
            ],
            dynamics=[{"members": ["Alice", "Bob"], "relation": "Old friends", "created_at": old_ts}],
        )
        handlers.deep_memory = _seed_memory_file(
            os.path.join(td, "deep.json"),
            memories=[{"topic": "Archived topic", "content": "archived content",
                       "created_at": archived_ts, "updated_at": archived_ts}],
        )

        verdict = {
            "facts_to_archive": ["Old topic"],
            "facts_to_promote": ["Archived topic"],
            "dynamics_to_archive": ["Alice & Bob"],
        }

        def fake_embed(texts):
            return [[1.0, 0.0] if "Old topic" in t else [0.0, 1.0] for t in texts]

        with patch.object(llm, "curate_memory", AsyncMock(return_value=verdict)), \
             patch.object(llm, "embed_texts", AsyncMock(side_effect=fake_embed)) as mock_embed:
            summary = await handlers.trigger_curation(blocking=True)

        assert summary["archived_facts"] == 1
        assert summary["archived_dynamics"] == 1
        assert summary["promoted_facts"] == 1
        assert summary["promoted_dynamics"] == 0
        assert summary["promoted_jokes"] == 0

        hot = handlers.memory.get_all_memories()
        hot_topics = [f["topic"] for f in hot["memories"]]
        assert "Old topic" not in hot_topics
        assert "Fresh topic" in hot_topics
        assert "Archived topic" in hot_topics
        # Promoted entry keeps its ORIGINAL timestamps
        promoted = next(f for f in hot["memories"] if f["topic"] == "Archived topic")
        assert promoted["created_at"] == archived_ts
        assert promoted["updated_at"] == archived_ts
        assert hot["dynamics"] == []

        deep = handlers.deep_memory.get_all_memories()
        deep_topics = [f["topic"] for f in deep["memories"]]
        assert "Old topic" in deep_topics
        assert "Archived topic" not in deep_topics
        # Archived entry keeps its ORIGINAL timestamps
        archived = next(f for f in deep["memories"] if f["topic"] == "Old topic")
        assert archived["created_at"] == old_ts
        assert archived["updated_at"] == old_ts
        assert len(deep["dynamics"]) == 1
        assert deep["dynamics"][0]["members"] == ["Alice", "Bob"]
        assert deep["dynamics"][0]["created_at"] == old_ts

        # Phase 3 hook: the worker-thread refresh embedded the post-move deep store
        mock_embed.assert_awaited()
        hits = handlers.deep_index.query([1.0, 0.0], handlers._deep_entry_list())
        assert hits and hits[0][2]["topic"] == "Old topic"


@pytest.mark.asyncio
async def test_curate_worker_forced_eviction_cap(test_setup):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        facts = []
        seeded_ts = {}
        for i in range(305):
            ts = _days_ago_iso(305 - i)  # f0 oldest, f304 newest
            seeded_ts[f"f{i}"] = ts
            facts.append({"topic": f"f{i}", "content": f"c{i}", "created_at": ts, "updated_at": ts})
        handlers.memory = _seed_memory_file(os.path.join(td, "hot.json"), memories=facts)
        handlers.deep_memory = _seed_memory_file(os.path.join(td, "deep.json"))

        with patch.object(llm, "curate_memory", AsyncMock(return_value={})):
            summary = await handlers.trigger_curation(blocking=True)

        hot = handlers.memory.get_all_memories()["memories"]
        deep = handlers.deep_memory.get_all_memories()["memories"]
        assert len(hot) == 300
        assert sorted(f["topic"] for f in deep) == ["f0", "f1", "f2", "f3", "f4"]
        assert summary["archived_facts"] == 5
        evicted = next(f for f in deep if f["topic"] == "f0")
        assert evicted["created_at"] == seeded_ts["f0"]
        assert evicted["updated_at"] == seeded_ts["f0"]


@pytest.mark.asyncio
async def test_cmd_curate_admin_flow(test_setup):
    p, s, m, llm, handlers = test_setup
    p.admin_user_ids = [123]

    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_status_msg = MagicMock()
    mock_status_msg.edit_text = AsyncMock()
    mock_msg.reply_text.return_value = mock_status_msg

    mock_update = MagicMock()
    mock_update.effective_user.id = 123
    mock_update.effective_chat.type = "private"
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    with patch.object(handlers, "trigger_curation", AsyncMock(return_value={
        "added_facts": 2, "updated_facts": 0, "discarded_facts": 0,
        "added_dynamics": 1, "discarded_dynamics": 0,
        "added_jokes": 0, "discarded_jokes": 0,
    })):
        await handlers.cmd_curate(mock_update, mock_context)

    mock_msg.reply_text.assert_awaited_once()
    assert "Consolidating memories" in mock_msg.reply_text.call_args[0][0]
    mock_status_msg.edit_text.assert_awaited_once()
    final_text = mock_status_msg.edit_text.call_args[0][0]
    assert "Memory Consolidation Complete" in final_text
    assert "Facts Added: 2" in final_text
    assert "Dynamics Added: 1" in final_text


@pytest.mark.asyncio
async def test_on_message_triggers_curation_in_background(test_setup):
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)
    # Set messages since curation right below threshold (CHAT_HISTORY_SIZE - 1 = 19)
    from state import CHAT_HISTORY_SIZE
    s.set_messages_since_last_curation(CHAT_HISTORY_SIZE - 1)

    mock_msg = MagicMock()
    mock_msg.message_id = 5555
    mock_msg.from_user.id = 777
    mock_msg.from_user.full_name = "User"
    mock_msg.text = "Hello everyone!"
    mock_msg.reply_to_message = None
    mock_msg.photo = []
    mock_msg.migrate_to_chat_id = None

    mock_chat = MagicMock()
    mock_chat.id = p.group_chat_id
    mock_chat.type = "supergroup"

    mock_update = MagicMock()
    mock_update.effective_chat = mock_chat
    mock_update.effective_message = mock_msg
    mock_update.message = mock_msg
    mock_context = MagicMock()
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.id = 9999

    with patch.object(handlers, "trigger_curation_background") as mock_curate_bg, \
         patch.object(handlers, "_execute_evaluation", AsyncMock()):
        await handlers.on_message(mock_update, mock_context)
        mock_curate_bg.assert_called_once()
        assert s.get_messages_since_last_curation() == 0


@pytest.mark.asyncio
async def test_spontaneous_hungarian_poll_with_intro_text(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=6001))
    mock_context.bot.send_poll = AsyncMock(return_value=MagicMock(message_id=6002))

    llm_out = """Srácok, Norbi este repülőtér + hotel Akossal, holnap meg Birmingham — szerintetek ki fogja előbb feladni a sorozást: ő vagy Misa? 😏

<POLL>
Question: Ki bírja tovább a birminghami sorozást?
Options:
- Norbi
- Misa
- GGabor
- Santha Gergő
</POLL>"""

    with patch.object(llm, "generate_spontaneous_message", AsyncMock(return_value=llm_out)):
        success, detail = await handlers.trigger_spontaneous_message(mock_context)
        assert success is True
        # Intro text was sent first via send_message
        mock_context.bot.send_message.assert_awaited_once()
        msg_args = mock_context.bot.send_message.call_args[1]
        assert msg_args["chat_id"] == p.group_chat_id
        assert "Srácok, Norbi este repülőtér" in msg_args["text"]
        assert "<POLL>" not in msg_args["text"]
        assert "</POLL>" not in msg_args["text"]

        # Poll was sent via send_poll
        mock_context.bot.send_poll.assert_awaited_once()
        poll_args = mock_context.bot.send_poll.call_args[1]
        assert poll_args["chat_id"] == p.group_chat_id
        assert poll_args["question"] == "Ki bírja tovább a birminghami sorozást?"
        assert poll_args["options"] == ["Norbi", "Misa", "GGabor", "Santha Gergő"]
        assert poll_args["is_anonymous"] is False

        # Both entries recorded in chat history
        history = s.get_chat_history()
        assert len(history) >= 2
        assert history[-2]["id"] == 6001
        assert history[-2]["media_type"] == "none"
        assert history[-1]["id"] == 6002
        assert history[-1]["media_type"] == "poll"


@pytest.mark.asyncio
async def test_execute_evaluation_with_poll(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7001))
    mock_context.bot.send_poll = AsyncMock(return_value=MagicMock(message_id=7002))

    llm_eval_out = ("Szerintem szavazzuk meg!\n<POLL>\nQuestion: Ki nyeri a meccset?\n- Csapat A\n- Csapat B\n</POLL>", None, None, None)

    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=llm_eval_out)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)

        mock_context.bot.send_message.assert_awaited_once()
        msg_kwargs = mock_context.bot.send_message.call_args[1]
        assert msg_kwargs["text"] == "Szerintem szavazzuk meg!"
        assert msg_kwargs["reply_to_message_id"] == 1234

        mock_context.bot.send_poll.assert_awaited_once()
        poll_kwargs = mock_context.bot.send_poll.call_args[1]
        assert poll_kwargs["question"] == "Ki nyeri a meccset?"
        assert poll_kwargs["options"] == ["Csapat A", "Csapat B"]


@pytest.mark.asyncio
async def test_scheduled_reply_with_poll(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=8001))
    mock_context.bot.send_poll = AsyncMock(return_value=MagicMock(message_id=8002))
    mock_job = MagicMock()
    mock_job.data = {"schedule_id": "sched_test_poll"}
    mock_context.job = mock_job

    s.add_scheduled_reply({
        "id": "sched_test_poll",
        "type": "oneshot",
        "target_msg_id": 4321,
        "target_time": "2026-10-01T12:00:00",
        "description": "Indíts egy szavazást",
        "created_at": "2026-10-01T11:00:00",
    })

    scheduled_llm_out = "Időzített felmérés:\n<POLL>\nQuestion: Kész a feladat?\n- Igen\n- Nem\n</POLL>"
    with patch.object(llm, "generate_scheduled_reply", AsyncMock(return_value=scheduled_llm_out)):
        await handlers._scheduled_reply_callback(mock_context)

        mock_context.bot.send_message.assert_awaited_once()
        assert mock_context.bot.send_message.call_args[1]["text"] == "Időzített felmérés:"

        mock_context.bot.send_poll.assert_awaited_once()
        poll_kwargs = mock_context.bot.send_poll.call_args[1]
        assert poll_kwargs["question"] == "Kész a feladat?"
        assert poll_kwargs["options"] == ["Igen", "Nem"]


def test_is_forget_request(test_setup):
    p, s, m, llm, handlers = test_setup

    # Direct Hungarian requests mentioning bot or nicknames
    assert handlers._is_forget_request("Pletykas, felejtsd el, hogy Alex Berlinben él") is True
    assert handlers._is_forget_request("Pletyi felejtsd el kérlek a macskámat") is True
    assert handlers._is_forget_request("felejtsd el, hogy Alex Berlinben él") is True
    assert handlers._is_forget_request("kérlek felejtsd el ezt a dolgot") is True
    assert handlers._is_forget_request("töröld a memóriádból a címemet") is True
    assert handlers._is_forget_request("töröld ki az emlékeidből ezt") is True
    assert handlers._is_forget_request("töröld az összes emléket") is True

    # Direct English requests
    assert handlers._is_forget_request("@pletykas please forget my age", bot_username="pletykas") is True
    assert handlers._is_forget_request("forget that Alice likes pineapple") is True
    assert handlers._is_forget_request("please forget everything about Bob") is True
    assert handlers._is_forget_request("clear all memory") is True
    assert handlers._is_forget_request("erase this from your memory") is True

    # Non-forget messages
    assert handlers._is_forget_request("Szia Pletykas, mi újság?") is False
    assert handlers._is_forget_request("I love this weather!") is False

    # Inter-user chat talking to someone else (not the bot)
    mock_other_user_msg = MagicMock()
    mock_other_user_msg.text = "Bob, felejtsd el amit mondtam"
    mock_other_user_msg.reply_to_message = None
    assert handlers._is_forget_request(mock_other_user_msg, bot_username="pletykas_bot", bot_name="Pletykas") is False

    # Replying to bot's message with a forget request
    mock_bot_reply = MagicMock()
    mock_bot_reply.text = "felejtsd el kérlek"
    mock_bot_reply.reply_to_message = MagicMock()
    mock_bot_reply.reply_to_message.from_user.is_bot = True
    assert handlers._is_forget_request(mock_bot_reply) is True


@pytest.mark.asyncio
async def test_execute_evaluation_does_not_dispatch_leftover_protocol_tags(test_setup):
    """Regression: leftover protocol markup from a parse miss must never reach the group."""
    p, s, m, llm, handlers = test_setup

    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7003))

    s.append_chat_message({
        "id": 1240,
        "from_user_id": 42,
        "from_user_name": "Alice",
        "text": "szia pletyi",
        "timestamp_str": "12:10",
        "media_type": "none",
        "media_b64": None,
    })

    leaked = "<NO_REPLY>\n\n<IMAGE_DESCRIPTION>\nA studio product photo of an Alcatel phone."
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(leaked, None, None, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1240)

    mock_context.bot.send_message.assert_not_awaited()
    assert not any("<NO_REPLY>" in (e.get("text") or "") for e in s.get_chat_history())


@pytest.mark.asyncio
async def test_execute_evaluation_photo_no_reply_does_not_dispatch_description(test_setup):
    """Regression: <NO_REPLY> + <IMAGE_DESCRIPTION> for a photo must not be posted to the group."""
    p, s, m, llm, handlers = test_setup

    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7004))

    s.append_chat_message({
        "id": 1241,
        "from_user_id": 42,
        "from_user_name": "Alice",
        "text": "[Photo]",
        "timestamp_str": "12:11",
        "media_type": "photo",
        "media_b64": base64.b64encode(b"fake-image").decode(),
    })

    leaked = "<NO_REPLY>\n\n<IMAGE_DESCRIPTION>\nA vintage Alcatel phone."
    with patch.object(llm, "describe_and_reply_image", AsyncMock(return_value=(
        leaked, None, None, "A vintage Alcatel phone.", None,
    ))):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=False, trigger_msg_id=1241)

    mock_context.bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_evaluation_with_forget_tag(test_setup):
    p, s, m, llm, handlers = test_setup
    m.add_memory("Alice", "Lives in Berlin and writes Rust")
    m.add_memory("Bob", "Loves pineapple pizza and lives in Munich")
    m.add_dynamic(["Alice", "Bob"], "Former roommates in Berlin")
    m.add_inside_joke("Berlin Wall", "Debugging marathon in Berlin")

    s.append_memory_message({"id": 100, "text": "Alice: I live in Berlin"})
    s.append_memory_message({"id": 101, "text": "Bob: Me too"})

    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7001))

    # Model outputs <FORGET> tag updating Alice and discarding Berlin Wall joke and Bob
    llm_output = """<FORGET>
Facts to Update:
- Topic: Alice
  Content: Writes Rust
Facts to Discard:
- Bob
Dynamics to Discard:
- Alice & Bob
Jokes to Discard:
- Berlin Wall
</FORGET>
Milyen Berlin? Már nem is emlékszem semmi ilyesmire! 😉"""

    # Append trigger message to chat history
    trigger_entry = {
        "id": 1234,
        "from_user_id": 42,
        "from_user_name": "Alice",
        "text": "Pletykas, felejtsd el Berlint!",
        "timestamp_str": "12:00",
        "media_type": "none",
        "media_b64": None,
    }
    s.append_chat_message(trigger_entry)

    # Forget-request analysis unavailable (None): the inline <FORGET> spec is applied as fallback
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(llm_output, None, None, None))), \
         patch.object(llm, "curate_forget", AsyncMock(return_value=None)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)

    # Check memory state
    memories = m.get_all_memories()
    assert len(memories["memories"]) == 1
    assert memories["memories"][0]["topic"] == "Alice"
    assert memories["memories"][0]["content"] == "Writes Rust"
    assert len(memories["dynamics"]) == 0
    assert len(memories["inside_jokes"]) == 0

    # Check memory history was scrubbed
    mem_hist = s.get_memory_history()
    assert "[Content removed upon user forget request]" in mem_hist[0]["text"]

    # Check reply delivered to Telegram
    mock_context.bot.send_message.assert_awaited_once()
    sent_text = mock_context.bot.send_message.call_args[1]["text"]
    assert "<FORGET>" not in sent_text
    assert "Milyen Berlin?" in sent_text


@pytest.mark.asyncio
async def test_execute_evaluation_forget_fallback_curate_forget(test_setup):
    p, s, m, llm, handlers = test_setup
    m.add_memory("Béla", "Londonban él")

    s.append_memory_message({"id": 102, "text": "Béla: Londonban élek"})

    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7002))

    trigger_entry = {
        "id": 1235,
        "from_user_id": 42,
        "from_user_name": "Béla",
        "text": "Pletykas felejtsd el hogy Londonban élek!",
        "timestamp_str": "12:05",
        "media_type": "none",
        "media_b64": None,
    }
    s.append_chat_message(trigger_entry)

    # Conversational model returns <NO_REPLY> (forgot the tag)
    mock_curate_forget_result = {
        "clear_all": False,
        "facts_to_discard": ["Béla"],
        "facts_to_update": [],
        "dynamics_to_discard": [],
        "jokes_to_discard": [],
        "raw_targets": [],
    }

    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("<NO_REPLY>", None, None, None))), \
         patch.object(llm, "curate_forget", AsyncMock(return_value=mock_curate_forget_result)) as mock_curate:
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1235)
        mock_curate.assert_awaited_once()

    # Memory was cleared
    assert len(m.get_all_memories()["memories"]) == 0

    # Bot sent confirmation message even though model returned <NO_REPLY>
    mock_context.bot.send_message.assert_awaited_once()
    reply = mock_context.bot.send_message.call_args[1]["text"]
    assert "kitöröltem" in reply or "cleared" in reply


@pytest.mark.asyncio
async def test_execute_evaluation_forget_all(test_setup):
    p, s, m, llm, handlers = test_setup
    m.add_memory("Alice", "Data")
    m.add_dynamic(["Alice", "Bob"], "Friends")
    m.add_inside_joke("Joke", "Lore")
    s.append_memory_message({"id": 1, "text": "secret"})

    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.first_name = "Pletykas"
    mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7003))

    trigger_entry = {
        "id": 1236,
        "from_user_id": 42,
        "from_user_name": "Admin",
        "text": "Pletykas töröld az összes emléket!",
        "timestamp_str": "12:10",
        "media_type": "none",
        "media_b64": None,
    }
    s.append_chat_message(trigger_entry)

    llm_out = "<FORGET>ALL</FORGET>\nMinden emléket töröltem a fejemből! 🧼"
    # Forget-request analysis unavailable (None): the inline <FORGET>ALL</FORGET> is applied as fallback
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(llm_out, None, None, None))), \
         patch.object(llm, "curate_forget", AsyncMock(return_value=None)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1236)

    assert len(m.get_all_memories()["memories"]) == 0
    assert len(m.get_all_memories()["dynamics"]) == 0
    assert len(m.get_all_memories()["inside_jokes"]) == 0
    assert not any(msg["id"] == 1 for msg in s.get_memory_history())
    assert not any("secret" in msg.get("text", "") for msg in s.get_memory_history())


@pytest.mark.asyncio
async def test_execute_evaluation_forget_clears_both_stores(test_setup, caplog):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        hot_ts = _days_ago_iso(1)
        deep_ts = _days_ago_iso(60)
        handlers.memory = _seed_memory_file(
            os.path.join(td, "hot.json"),
            memories=[{"topic": "Titok", "content": "hot secret", "created_at": hot_ts, "updated_at": hot_ts}],
        )
        handlers.deep_memory = _seed_memory_file(
            os.path.join(td, "deep.json"),
            memories=[{"topic": "Titok", "content": "archived secret", "created_at": deep_ts, "updated_at": deep_ts}],
        )

        s.append_memory_message({"id": 300, "text": "Titok: valami titkos dolog"})

        mock_context = MagicMock()
        mock_context.bot.id = 9999
        mock_context.bot.first_name = "Pletykas"
        mock_context.bot.username = "pletykas_bot"
        mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7004))

        trigger_entry = {
            "id": 1300,
            "from_user_id": 42,
            "from_user_name": "Béla",
            "text": "Pletykas felejtsd el hogy Titok!",
            "timestamp_str": "12:20",
            "media_type": "none",
            "media_b64": None,
        }
        s.append_chat_message(trigger_entry)

        forget_spec = {
            "clear_all": False,
            "facts_to_discard": ["Titok"],
            "facts_to_update": [],
            "dynamics_to_discard": [],
            "jokes_to_discard": [],
            "raw_targets": [],
        }

        with caplog.at_level(logging.INFO, logger="handlers"):
            with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("<NO_REPLY>", None, None, None))), \
                 patch.object(llm, "curate_forget", AsyncMock(return_value=forget_spec)) as mock_curate:
                await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1300)

        # Forget analysis saw BOTH stores' entries
        mock_curate.assert_awaited_once()
        seen = mock_curate.call_args[1]["current_memories"]["memories"]
        assert len(seen) == 2
        assert {f["content"] for f in seen} == {"hot secret", "archived secret"}

        # Both stores cleaned; counts summed in the log line
        assert handlers.memory.get_all_memories()["memories"] == []
        assert handlers.deep_memory.get_all_memories()["memories"] == []
        assert "discarded_facts=2" in caplog.text

        # Confirmation message still sent
        mock_context.bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_evaluation_forget_request_overrides_inline_spec(test_setup, caplog):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        hot_ts = _days_ago_iso(1)
        deep_ts = _days_ago_iso(60)
        handlers.memory = _seed_memory_file(
            os.path.join(td, "hot.json"),
            memories=[{"topic": "Zaj", "content": "csak a hot tárban él", "created_at": hot_ts, "updated_at": hot_ts}],
        )
        handlers.deep_memory = _seed_memory_file(
            os.path.join(td, "deep.json"),
            memories=[{"topic": "Titok", "content": "archivált titok", "created_at": deep_ts, "updated_at": deep_ts}],
        )

        mock_context = MagicMock()
        mock_context.bot.id = 9999
        mock_context.bot.first_name = "Pletykas"
        mock_context.bot.username = "pletykas_bot"
        mock_context.bot.send_message = AsyncMock(return_value=MagicMock(message_id=7005))

        trigger_entry = {
            "id": 1400,
            "from_user_id": 42,
            "from_user_name": "Béla",
            "text": "Pletykas felejtsd el a Titkot!",
            "timestamp_str": "12:30",
            "media_type": "none",
            "media_b64": None,
        }
        s.append_chat_message(trigger_entry)

        # Conversational model is blind to deep entries: its inline block targets a hot bystander
        llm_output = "<FORGET>\nFacts to Discard:\n- Zaj\n</FORGET>\nRendben, elfelejtettem! 🤐"

    # Combined-store analysis (hot+deep visible) targets the archived topic instead
    analyzed_spec = {
        "clear_all": False,
        "facts_to_discard": ["Titok"],
        "facts_to_update": [],
        "dynamics_to_discard": [],
        "jokes_to_discard": [],
        "raw_targets": [],
    }

    with caplog.at_level(logging.INFO, logger="handlers"):
        with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(llm_output, None, None, None))), \
             patch.object(llm, "curate_forget", AsyncMock(return_value=analyzed_spec)) as mock_curate:
            await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1400)

    mock_curate.assert_awaited_once()
    seen = mock_curate.call_args[1]["current_memories"]["memories"]
    assert {f["topic"] for f in seen} == {"Zaj", "Titok"}

    # The analysis' spec won: archived target gone from deep, hot bystander untouched
    assert handlers.deep_memory.get_all_memories()["memories"] == []
    assert [f["topic"] for f in handlers.memory.get_all_memories()["memories"]] == ["Zaj"]
    assert "Replacing inline <FORGET> spec" in caplog.text
    assert "discarded_facts=1" in caplog.text


def _bot_history_entry(text: str, msg_id: int = 9000) -> dict:
    """Builds a chat-history entry representing a message the bot itself posted."""
    return {
        "id": msg_id,
        "from_user_id": 9999,
        "from_user_name": "Pletykas",
        "timestamp_epoch": 0.0,
        "timestamp_str": "12:00",
        "reply_to_msg_id": None,
        "reply_to_user_name": None,
        "text": text,
        "media_type": "none",
        "media_b64": None,
    }


def test_normalize_and_is_repeated_message():
    # HTML tags, entities, whitespace, and case are normalized away
    assert normalize_message_text("Szia, <b>világ</b>!") == "szia, világ !"
    assert normalize_message_text("  Több\n\tsor  ") == "több sor"
    assert normalize_message_text("Pletyi &amp; Pletyó") == "pletyi & pletyó"

    # Exact repeats (modulo formatting) are detected
    assert is_repeated_message("Szia, <b>világ</b>!", "Szia, <b>világ</b>!") is True
    assert is_repeated_message("ok", "OK") is True
    # Nearly identical longer messages are detected
    assert is_repeated_message("Szerintem ez egy remek ötlet 😄", "Szerintem ez egy remek ötlet 😃") is True
    # Different content is not a repeat
    assert is_repeated_message("Szerintem ez egy remek ötlet", "Ki hoz sütit a buliba?") is False
    # Very short messages only match exactly
    assert is_repeated_message("igen", "igen!") is False
    # Empty texts are never treated as repeats
    assert is_repeated_message("", "bármi") is False
    assert is_repeated_message("bármi", "") is False


@pytest.mark.asyncio
async def test_execute_evaluation_suppresses_repeated_reply(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=3001))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_bot_history_entry("Képzeld, ma <b>végre</b> kisütött a nap! ☀️", msg_id=8000))

    # Same reply as the bot's previous message -> suppressed, nothing recorded
    duplicate = ("Képzeld, ma végre kisütött a nap! ☀️", None, None, None)
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=duplicate)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)
    mock_bot.send_message.assert_not_awaited()
    assert s.get_chat_history()[-1]["id"] == 8000

    # A clearly different reply is delivered and recorded
    distinct = ("Na, és ki hoz sütit a buliba? 🍪", None, None, None)
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=distinct)):
        await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1235)
    mock_bot.send_message.assert_awaited_once()
    assert mock_bot.send_message.call_args.kwargs["text"] == distinct[0]
    assert s.get_chat_history()[-1]["text"] == distinct[0]


@pytest.mark.asyncio
async def test_scheduled_reply_callback_suppresses_repeated_reply(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=5001))
    mock_context = MagicMock(bot=mock_bot, job_queue=MagicMock())

    s.append_chat_message(_bot_history_entry("Ideje inni egy kávét! ☕", msg_id=8100))
    s_id = s.add_scheduled_reply({
        "id": "sched_repeat_1",
        "type": "oneshot",
        "target_msg_id": 42,
        "target_time": "2026-09-26T14:00:00+00:00",
        "interval_str": None,
        "interval_spec": None,
        "description": "Remind everyone about coffee",
        "created_at": "2026-09-26T12:00:00+00:00",
    })
    job_mock = MagicMock()
    job_mock.data = {"schedule_id": s_id}
    mock_context.job = job_mock

    with patch.object(llm, "generate_scheduled_reply", AsyncMock(return_value="Ideje inni egy kávét! ☕")):
        await handlers._scheduled_reply_callback(mock_context)

    mock_bot.send_message.assert_not_awaited()
    # Oneshot schedule is still consumed
    assert s.get_scheduled_reply(s_id) is None


@pytest.mark.asyncio
async def test_spontaneous_message_suppresses_repeated_reply(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock()
    mock_bot.id = 9999
    mock_bot.first_name = "Pletykas"
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=4001))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message(_bot_history_entry("Na, ki unatkozik? 🎲", msg_id=8200))

    with patch.object(llm, "generate_spontaneous_message", AsyncMock(return_value="Na, ki unatkozik? 🎲")):
        ok, detail = await handlers.trigger_spontaneous_message(mock_context)

    assert ok is False
    assert "repeated" in detail
    mock_bot.send_message.assert_not_awaited()


def _user_history_entry(text: str, msg_id: int) -> dict:
    """Builds a chat-history entry representing a group member's message."""
    return {
        "id": msg_id,
        "from_user_id": 42,
        "from_user_name": "Bob",
        "timestamp_epoch": 0.0,
        "timestamp_str": "12:01",
        "reply_to_msg_id": None,
        "reply_to_user_name": None,
        "text": text,
        "media_type": "none",
        "media_b64": None,
    }


def test_deep_index_sidecar_derives_from_deepmemory_file(test_setup):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        p.deepmemory_file = os.path.join(td, "deep.json")
        fresh = BotHandlers(p, s, m, llm)
        entry = {"topic": "A", "content": "one", "created_at": "2026-01-01T00:00:00Z"}
        # The cache is written beside the configured deep store, not repo-relative
        assert fresh.deep_index.sync([("memories", entry)], lambda texts: [[1.0, 0.0]]) == 1
        assert os.path.exists(os.path.join(td, "deep-embeddings.json"))


@pytest.mark.asyncio
async def test_recall_deep_memory_hits_and_context_injection(test_setup):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        handlers.deep_memory = _seed_memory_file(
            os.path.join(td, "deep.json"),
            memories=[{"topic": "Berlin", "content": "Alice lives in Berlin and works with Rust.",
                       "created_at": _days_ago_iso(30), "updated_at": _days_ago_iso(30)}],
            inside_jokes=[{"title": "Tab War", "context": "Indentation debate.",
                           "created_at": _days_ago_iso(10)}],
        )

        def fake_embed(texts):
            return [[1.0, 0.0] if "Berlin" in t else [0.0, 1.0] for t in texts]

        assert handlers.deep_index.sync(handlers._deep_entry_list(), fake_embed) == 2

        with patch.object(llm, "embed_texts", AsyncMock(return_value=[[1.0, 0.0]])):
            recalled = await handlers._recall_deep_memory("Merre él Alice?")
        assert "Berlin" in recalled
        assert "Alice lives in Berlin" in recalled

        # Full evaluation path: recall is appended to the memory context
        s.append_chat_message(_user_history_entry("Merre él Alice?", 1234))
        mock_bot = MagicMock()
        mock_bot.id = 9999
        mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=3001))
        mock_context = MagicMock(bot=mock_bot)

        with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("She lives in Berlin!", None, None, None))) as mock_eval, \
             patch.object(llm, "embed_texts", AsyncMock(return_value=[[1.0, 0.0]])):
            await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)
        ctx_used = mock_eval.call_args.kwargs["memory_context"]
        assert "Berlin" in ctx_used
        assert recalled in ctx_used


@pytest.mark.asyncio
async def test_recall_deep_memory_degraded_returns_empty(test_setup):
    p, s, m, llm, handlers = test_setup

    # Blank query: no embedding attempt at all
    with patch.object(llm, "embed_texts", AsyncMock(return_value=[[1.0, 0.0]])) as mock_embed:
        assert await handlers._recall_deep_memory("   ") == ""
    mock_embed.assert_not_awaited()

    with tempfile.TemporaryDirectory() as td:
        handlers.deep_memory = _seed_memory_file(
            os.path.join(td, "deep.json"),
            memories=[{"topic": "Berlin", "content": "Alice lives in Berlin.",
                       "created_at": _days_ago_iso(30), "updated_at": _days_ago_iso(30)}],
        )
        handlers.deep_index.sync(handlers._deep_entry_list(), lambda texts: [[1.0, 0.0] for _ in texts])

        # Embedding failure -> '' instead of raising
        with patch.object(llm, "embed_texts", AsyncMock(side_effect=RuntimeError("embeddings down"))):
            assert await handlers._recall_deep_memory("Merre él Alice?") == ""

        # Full path: failed recall leaves the memory context untouched
        s.append_chat_message(_user_history_entry("Merre él Alice?", 1234))
        mock_bot = MagicMock()
        mock_bot.id = 9999
        mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=3001))
        mock_context = MagicMock(bot=mock_bot)
        expected_ctx = m.format_for_context()

        with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=("Hello!", None, None, None))) as mock_eval, \
             patch.object(llm, "embed_texts", AsyncMock(return_value=[])):
            await handlers._execute_evaluation(mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=1234)
        assert mock_eval.call_args.kwargs["memory_context"] == expected_ctx


@pytest.mark.asyncio
async def test_refresh_deep_embeddings_syncs_in_worker_thread(test_setup):
    p, s, m, llm, handlers = test_setup

    with tempfile.TemporaryDirectory() as td:
        handlers.deep_memory = _seed_memory_file(
            os.path.join(td, "deep.json"),
            memories=[{"topic": "Rust", "content": "Uses Rust daily.",
                       "created_at": _days_ago_iso(5), "updated_at": _days_ago_iso(5)}],
        )

        with patch.object(llm, "embed_texts", AsyncMock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts])) as mock_embed:
            await asyncio.to_thread(handlers._refresh_deep_embeddings)
        mock_embed.assert_awaited_once()

        hits = handlers.deep_index.query([1.0, 0.0], handlers._deep_entry_list())
        assert len(hits) == 1
        assert hits[0][2]["topic"] == "Rust"

        # An embedding failure is swallowed and never breaks the caller
        handlers.deep_memory.add_memory("New", "brand new")
        with patch.object(llm, "embed_texts", AsyncMock(side_effect=RuntimeError("down"))):
            await asyncio.to_thread(handlers._refresh_deep_embeddings)  # must not raise
        assert handlers.deep_index.query([1.0, 0.0], handlers._deep_entry_list())[0][2]["topic"] == "Rust"


@pytest.mark.asyncio
async def test_cmd_deepmemories_and_load_workflow(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_update = MagicMock()
    mock_chat = MagicMock(type="private")
    mock_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.document = None
    mock_msg.reply_text = AsyncMock()
    mock_msg.reply_document = AsyncMock()
    mock_update.effective_chat = mock_chat
    mock_update.effective_user = mock_user
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    # 1. /deepmemories uploads the deep JSON file as document
    mock_context.args = []
    await handlers.cmd_deepmemories(mock_update, mock_context)
    mock_msg.reply_document.assert_awaited_once()
    assert "Deep Memories JSON" in mock_msg.reply_document.call_args[1]["caption"]

    # 2. /deepmemories load prompts user and registers waiting state
    mock_context.args = ["load"]
    await handlers.cmd_deepmemories(mock_update, mock_context)
    assert mock_user.id in handlers._waiting_for_deepmemory_upload

    # 3. User sends valid JSON file document -> deep store replaced, vectors refreshed in background
    new_deep_data = {
        "version": 1,
        "memories": [{"topic": "Archived", "content": "Old archived fact"}],
        "dynamics": [],
        "inside_jokes": [],
    }
    raw_bytes = json.dumps(new_deep_data).encode("utf-8")

    mock_doc = MagicMock()
    mock_doc.file_id = "deepdoc1"
    mock_doc.file_name = "deep.json"
    mock_file = MagicMock()

    async def fake_download(buf):
        buf.write(raw_bytes)

    mock_file.download_to_memory = fake_download
    mock_context.bot.get_file = AsyncMock(return_value=mock_file)

    doc_msg = MagicMock()
    doc_msg.document = mock_doc
    doc_msg.text = None
    doc_msg.caption = None
    doc_msg.reply_text = AsyncMock()
    doc_update = MagicMock()
    doc_update.effective_chat = mock_chat
    doc_update.effective_user = mock_user
    doc_update.effective_message = doc_msg

    with patch.object(handlers, "_refresh_deep_embeddings") as mock_refresh:
        await handlers.on_message(doc_update, mock_context)
        for _ in range(100):
            if mock_refresh.called:
                break
            await asyncio.sleep(0.01)

    assert mock_user.id not in handlers._waiting_for_deepmemory_upload
    deep = handlers.deep_memory.get_all_memories()
    assert [f["topic"] for f in deep["memories"]] == ["Archived"]
    doc_msg.reply_text.assert_awaited()
    assert "Successfully" in doc_msg.reply_text.call_args[0][0]
    mock_refresh.assert_called_once()


@pytest.mark.asyncio
async def test_cmd_deepmemories_invalid_json_rejected(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_chat = MagicMock(type="private")
    mock_user = MagicMock(id=p.admin_user_ids[0])
    mock_context = MagicMock()

    handlers._waiting_for_deepmemory_upload.add(mock_user.id)

    raw_bytes = json.dumps([1, 2, 3]).encode("utf-8")
    mock_doc = MagicMock()
    mock_doc.file_id = "deepdoc2"
    mock_doc.file_name = "bad.json"
    mock_file = MagicMock()

    async def fake_download(buf):
        buf.write(raw_bytes)

    mock_file.download_to_memory = fake_download
    mock_context.bot.get_file = AsyncMock(return_value=mock_file)

    doc_msg = MagicMock()
    doc_msg.document = mock_doc
    doc_msg.text = None
    doc_msg.caption = None
    doc_msg.reply_text = AsyncMock()
    doc_update = MagicMock()
    doc_update.effective_chat = mock_chat
    doc_update.effective_user = mock_user
    doc_update.effective_message = doc_msg

    await handlers.on_message(doc_update, mock_context)

    assert "Invalid deep memories JSON structure" in doc_msg.reply_text.call_args[0][0]
    assert handlers.deep_memory.get_all_memories()["memories"] == []
    # Still waiting for a valid file
    assert mock_user.id in handlers._waiting_for_deepmemory_upload


@pytest.mark.asyncio
async def test_cmd_cancel_clears_deep_waiting_set(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_update = MagicMock()
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    handlers._waiting_for_deepmemory_upload.add(mock_update.effective_user.id)
    await handlers.cmd_cancel(mock_update, mock_context)
    assert mock_update.effective_user.id not in handlers._waiting_for_deepmemory_upload
    assert "cancelled" in mock_msg.reply_text.call_args[0][0].lower()


@pytest.mark.asyncio
async def test_cmd_archive_age_workflow(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_update = MagicMock()
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    # No args -> reports the default
    mock_context.args = []
    await handlers.cmd_archive_age(mock_update, mock_context)
    assert "3 days" in mock_msg.reply_text.call_args[0][0]

    # Set to 3 -> persists through the real state getter
    mock_context.args = ["3"]
    await handlers.cmd_archive_age(mock_update, mock_context)
    assert s.get_deep_archive_days() == 3
    assert "3 days" in mock_msg.reply_text.call_args[0][0]

    # Set to 0 -> disabled
    mock_context.args = ["0"]
    await handlers.cmd_archive_age(mock_update, mock_context)
    assert s.get_deep_archive_days() == 0
    assert "disabled" in mock_msg.reply_text.call_args[0][0]

    # Garbage -> usage error
    mock_context.args = ["abc"]
    await handlers.cmd_archive_age(mock_update, mock_context)
    assert "non-negative integer" in mock_msg.reply_text.call_args[0][0]


@pytest.mark.asyncio
async def test_cmd_archive_age_and_deepmemories_guards(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_update = MagicMock()
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_user = MagicMock(id=424242)
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_msg.reply_document = AsyncMock()
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()
    mock_context.args = []

    # Non-admin: silently ignored
    await handlers.cmd_archive_age(mock_update, mock_context)
    await handlers.cmd_deepmemories(mock_update, mock_context)
    await handlers.cmd_debuglog(mock_update, mock_context)
    mock_msg.reply_text.assert_not_awaited()
    mock_msg.reply_document.assert_not_awaited()

    # Admin in a group chat: silently ignored
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_update.effective_chat = MagicMock(type="group")
    await handlers.cmd_archive_age(mock_update, mock_context)
    await handlers.cmd_deepmemories(mock_update, mock_context)
    await handlers.cmd_debuglog(mock_update, mock_context)
    mock_msg.reply_text.assert_not_awaited()
    mock_msg.reply_document.assert_not_awaited()


@pytest.mark.asyncio
async def test_cmd_status_and_help_include_deep_surfaces(test_setup):
    p, s, m, llm, handlers = test_setup
    from handlers import HELP_MESSAGE

    mock_update = MagicMock()
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    await handlers.cmd_status(mock_update, mock_context)
    text = mock_msg.reply_text.call_args[0][0]
    assert "Deep memory:" in text
    assert "Deep vectors:" in text
    assert "Archive age:" in text

    assert "/deepmemories" in HELP_MESSAGE
    assert "/deepmemories load" in HELP_MESSAGE
    assert "/archive_age" in HELP_MESSAGE


def _mock_download_file(data: bytes) -> MagicMock:
    file_obj = MagicMock()

    async def _download(buf):
        buf.write(data)

    file_obj.download_to_memory = AsyncMock(side_effect=_download)
    return file_obj


@pytest.mark.asyncio
async def test_video_generate_dispatch_defaults_and_safety_identifier(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7001)
    sent_video.video = MagicMock(file_id="sent-video-file")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 9001,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi csinalj egy videot egy szorfelo macskarol",
        "media_type": "none",
        "media_b64": None,
    })
    video_spec = {
        "type": "video",
        "prompt": "A cat surfing",
        "caption": "Itt a videó!",
        "status": "Dolgozom a videón, egy pillanat!",
        "source": "new",
        "mode": "generate",
        "duration": 6,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    eval_result = (None, None, video_spec, None)
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=eval_result)), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"mp4-bytes")) as mock_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=9001
        )

    mock_gen.assert_awaited_once()
    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["prompt"] == "A cat surfing"
    assert gen_kwargs["duration"] == 6
    assert gen_kwargs["ratio"] == "16:9"
    assert gen_kwargs["mode"] == "generate"
    assert gen_kwargs["reference_images"] is None
    assert gen_kwargs["reference_videos"] is None
    assert gen_kwargs["reference_audios"] is None
    assert gen_kwargs["safety_identifier"] == "133687316"
    mock_bot.send_chat_action.assert_awaited_with(
        chat_id=p.group_chat_id, action=ChatAction.UPLOAD_VIDEO
    )
    mock_bot.send_video.assert_awaited_once()
    sent_kwargs = mock_bot.send_video.call_args.kwargs
    assert sent_kwargs["video"] == b"mp4-bytes"
    assert sent_kwargs["caption"] == "Itt a videó!"
    assert sent_kwargs["supports_streaming"] is True
    mock_bot.send_message.assert_awaited_once()
    assert mock_bot.send_message.call_args.kwargs["text"] == "Dolgozom a videón, egy pillanat!"

    history_entry = s.get_chat_history()[-1]
    assert history_entry["media_type"] == "video"
    assert history_entry["media_file_id"] == "sent-video-file"
    assert history_entry["text"] == "[Generated Video: A cat surfing] Itt a videó!"


@pytest.mark.asyncio
async def test_video_dispatch_respects_vertical_orientation_request(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7011)
    sent_video.video = MagicMock(file_id="vertical-video-file")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7998))
    mock_context = MagicMock(bot=mock_bot)

    trigger_entry = {
        "id": 9010,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi legyen vertikális videó, ne horizontális",
        "media_type": "none",
        "media_b64": None,
    }
    video_spec = {
        "type": "video",
        "prompt": "A vertical clip",
        "caption": "Függőleges videó!",
        "status": "Készítem a vertikális videót...",
        "source": "new",
        "mode": "generate",
        "duration": 6,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }

    with patch.object(llm, "generate_video", AsyncMock(return_value=b"mp4-bytes")) as mock_gen:
        result = await handlers._dispatch_video_action(
            mock_context, p.group_chat_id, True, 9010, trigger_entry, None, video_spec, None
        )

    assert result is None
    assert mock_gen.call_args.kwargs["ratio"] == "9:16"
    mock_bot.send_video.assert_awaited_once()


@pytest.mark.asyncio
async def test_video_edit_reply_to_stored_video_resolves_source(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7010)
    sent_video.video = MagicMock(file_id="edited-video-file")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_bot.get_file = AsyncMock(return_value=_mock_download_file(b"source-video-bytes"))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 8001,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video 5s]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "vid-source-file",
    })
    s.append_chat_message({
        "id": 8002,
        "from_user_id": 55,
        "from_user_name": "Alice",
        "text": "pletyi szerkeszd ezt a videot vizesfestes stilusba",
        "media_type": "none",
        "reply_to_msg_id": 8001,
        "reply_to_user_name": "Norbert",
    })

    video_spec = {
        "type": "video",
        "prompt": "Edit @Video1 into watercolor style",
        "caption": "Kész a vizesfestés!",
        "source": "reply",
        "mode": "modify",
        "duration": 10,
        "ratio": "9:16",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, video_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"edited-bytes")) as mock_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=8002
        )

    mock_bot.get_file.assert_awaited_once_with("vid-source-file")
    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["mode"] == "modify"
    assert gen_kwargs["duration"] == 10
    assert gen_kwargs["ratio"] == "9:16"
    assert gen_kwargs["reference_videos"] == [b"source-video-bytes"]
    assert gen_kwargs["safety_identifier"] == "55"
    mock_bot.send_video.assert_awaited_once()


@pytest.mark.asyncio
async def test_video_edit_uses_default_duration_when_omitted(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7012)
    sent_video.video = MagicMock(file_id="duration-video-file")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_bot.get_file = AsyncMock(return_value=_mock_download_file(b"source-video-bytes"))
    mock_context = MagicMock(bot=mock_bot)

    s.set_video_duration(11)
    s.append_chat_message({
        "id": 8201,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video 9s]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "vid-duration-file",
    })
    s.append_chat_message({
        "id": 8202,
        "from_user_id": 55,
        "from_user_name": "Alice",
        "text": "pletyi szerkeszd ezt a videot vizesfestes stilusba",
        "media_type": "none",
        "reply_to_msg_id": 8201,
        "reply_to_user_name": "Norbert",
    })

    _, video_spec = llm._extract_generate_video(
        "<GENERATE_VIDEO>\n"
        "Prompt: Edit @Video1 into watercolor style\n"
        "Caption: Kész a vizesfestés!\n"
        "Source: reply\n"
        "Mode: modify\n"
        "Ratio: 16:9\n"
        "</GENERATE_VIDEO>"
    )
    assert video_spec["duration_explicit"] is False

    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, video_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"edited-bytes")) as mock_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=8202
        )

    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["duration"] == 11
    assert gen_kwargs["mode"] == "modify"
    assert gen_kwargs["reference_videos"] == [b"source-video-bytes"]
    mock_bot.send_video.assert_awaited_once()


@pytest.mark.asyncio
async def test_video_edit_reports_telegram_download_limit_for_oversized_video(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.get_file = AsyncMock(side_effect=AssertionError("oversized video must not be downloaded"))
    mock_context = MagicMock(bot=mock_bot)
    s.set_language("Hungarian")

    s.append_chat_message({
        "id": 69536,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video 30s]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "oversized-video-file",
        "media_file_size": 45_000_000,
    })
    s.append_chat_message(_photo_history_entry(69537, "red", "[Photo: four men]"))
    trigger_entry = {
        "id": 69538,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi szerkeszd at az elobbi videomat",
        "media_type": "none",
        "media_b64": None,
    }
    s.append_chat_message(trigger_entry)
    video_spec = {
        "type": "video",
        "prompt": "Replace every actor in @Video1 with the four men from @Image1",
        "caption": "Kész a csere!",
        "status": "Átszedem a srácokat...",
        "source": "69536",
        "mode": "modify",
        "duration": 30,
        "ratio": "16:9",
        "reference_images": ["69537"],
        "reference_videos": ["69536"],
        "reference_audios": [],
    }

    with patch.object(llm, "generate_video", AsyncMock()) as mock_gen:
        result = await handlers._dispatch_video_action(
            mock_context, p.group_chat_id, True, 69538, trigger_entry, None, video_spec, None
        )

    mock_bot.get_file.assert_not_awaited()
    mock_gen.assert_not_awaited()
    assert "túl nagy" in result
    assert "20 MB" in result
    assert "https://" in result
    assert "VIDEO RESOLUTION FAILURE" in s.debug_log.dump()


@pytest.mark.asyncio
async def test_video_edit_classifies_telegram_file_too_big_exception(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.get_file = AsyncMock(side_effect=RuntimeError("Bad Request: File is too big"))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 69536,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video 30s]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "legacy-oversized-video-file",
    })
    trigger_entry = {
        "id": 69538,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi szerkeszd at az elobbi videomat",
        "media_type": "none",
        "media_b64": None,
    }
    video_spec = {
        "type": "video",
        "prompt": "Edit @Video1",
        "caption": "Kész!",
        "status": "Dolgozom...",
        "source": "69536",
        "mode": "modify",
        "duration": 30,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }

    with patch.object(llm, "generate_video", AsyncMock()) as mock_gen:
        result = await handlers._dispatch_video_action(
            mock_context, p.group_chat_id, True, 69538, trigger_entry, None, video_spec, None
        )

    mock_bot.get_file.assert_awaited_once_with("legacy-oversized-video-file")
    mock_gen.assert_not_awaited()
    assert "too large" in result
    assert "20 MB" in result


@pytest.mark.asyncio
async def test_video_edit_reports_generic_download_failure(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.get_file = AsyncMock(side_effect=RuntimeError("Telegram network timeout"))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 69536,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video 30s]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "network-error-video-file",
    })
    trigger_entry = {
        "id": 69538,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi szerkeszd at az elobbi videomat",
        "media_type": "none",
        "media_b64": None,
    }
    video_spec = {
        "type": "video",
        "prompt": "Edit @Video1",
        "caption": "Kész!",
        "status": "Dolgozom...",
        "source": "69536",
        "mode": "modify",
        "duration": 30,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }

    with patch.object(llm, "generate_video", AsyncMock()) as mock_gen:
        result = await handlers._dispatch_video_action(
            mock_context, p.group_chat_id, True, 69538, trigger_entry, None, video_spec, None
        )

    mock_gen.assert_not_awaited()
    assert "couldn't download the referenced video" in result
    assert "Telegram network timeout" in result


@pytest.mark.asyncio
async def test_image_action_targeting_video_is_rerouted_to_video_edit(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7015)
    sent_video.video = MagicMock(file_id="rerouted-video-file")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_bot.get_file = AsyncMock(return_value=_mock_download_file(b"source-video-bytes"))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 8101,
        "from_user_id": 9999,
        "from_user_name": "Pletykas",
        "text": "[Generated Video: A stone computer] Itt a videó!",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "generated-video-file",
    })
    s.append_chat_message({
        "id": 8102,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi szerkeszd ugy at, hogy megmaradjon a szamitogep alakja",
        "media_type": "none",
        "reply_to_msg_id": 8101,
        "reply_to_user_name": "Pletykas",
    })
    s.set_video_duration(11)
    s.set_video_ratio("1:1")
    image_spec = {
        "prompt": "Edit @Video1 so the computer keeps its shape",
        "caption": "Kész, megtartja a formáját.",
        "source": "8101",
        "mode": "modify",
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, image_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"edited-bytes")) as mock_gen, \
         patch.object(llm, "generate_image", AsyncMock()) as mock_image_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=8102
        )

    mock_image_gen.assert_not_awaited()
    mock_gen.assert_awaited_once()
    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["mode"] == "modify"
    assert gen_kwargs["duration"] == 11
    assert gen_kwargs["ratio"] == "1:1"
    assert gen_kwargs["prompt"] == "Edit @Video1 so the computer keeps its shape"
    assert gen_kwargs["reference_videos"] == [b"source-video-bytes"]
    assert gen_kwargs["safety_identifier"] == "133687316"
    mock_bot.send_video.assert_awaited_once()
    mock_bot.send_message.assert_awaited_once()
    assert "🎥" in mock_bot.send_message.call_args.kwargs["text"]


@pytest.mark.asyncio
async def test_video_generation_resolves_image_video_audio_references(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7020)
    sent_video.video = MagicMock(file_id="ref-video-result")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_bot.get_file = AsyncMock(
        side_effect=lambda fid: _mock_download_file(
            b"video-ref-bytes" if fid == "vref-file" else b"audio-ref-bytes"
        )
    )
    mock_context = MagicMock(bot=mock_bot)
    photo_bytes = _tiny_png("red")

    s.append_chat_message(_photo_history_entry(100, "red", "[Photo: a red cat]"))
    s.append_chat_message({
        "id": 200,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video 5s]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "vref-file",
    })
    s.append_chat_message({
        "id": 300,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Voice message 2s]",
        "media_type": "audio",
        "media_b64": None,
        "media_file_id": "aref-file",
    })
    s.append_chat_message({
        "id": 400,
        "from_user_id": 77,
        "from_user_name": "Bob",
        "text": "pletyi csinalj videot a macska, a video es a hang felhasznalasaval",
        "media_type": "none",
        "media_b64": None,
    })
    video_spec = {
        "type": "video",
        "prompt": "Use @Image1 and @Video1 with the voice from @Audio1",
        "caption": "Minden benne van!",
        "source": "new",
        "mode": "generate",
        "duration": 10,
        "ratio": "1:1",
        "reference_images": ["100"],
        "reference_videos": ["200"],
        "reference_audios": ["300"],
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, video_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"generated-video")) as mock_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=400
        )

    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["reference_images"] == [photo_bytes]
    assert gen_kwargs["reference_videos"] == [b"video-ref-bytes"]
    assert gen_kwargs["reference_audios"] == [b"audio-ref-bytes"]
    assert gen_kwargs["duration"] == 10
    assert gen_kwargs["ratio"] == "1:1"
    assert gen_kwargs["safety_identifier"] == "77"
    assert [call.args[0] for call in mock_bot.get_file.call_args_list] == ["vref-file", "aref-file"]


@pytest.mark.asyncio
async def test_video_direct_photo_animation_uses_reply_reference_image(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7030)
    sent_video.video = MagicMock(file_id="animated-photo-video")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_context = MagicMock(bot=mock_bot)
    photo_bytes = _tiny_png("blue")

    s.append_chat_message({
        "id": 500,
        "from_user_id": 88,
        "from_user_name": "Alice",
        "text": "[Photo] @pletykas_bot animate this",
        "media_type": "photo",
        "media_b64": base64.b64encode(photo_bytes).decode("utf-8"),
    })
    video_spec = {
        "type": "video",
        "prompt": "Animate @Image1",
        "caption": "Mozog a kép!",
        "source": "new",
        "mode": "generate",
        "duration": 8,
        "ratio": "16:9",
        "reference_images": ["reply"],
        "reference_videos": [],
        "reference_audios": [],
    }
    with patch.object(
            llm,
            "describe_and_reply_image",
            AsyncMock(return_value=(None, None, video_spec, "A blue square", None)),
        ) as mock_vision, \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"animated-bytes")) as mock_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=500
        )

    mock_vision.assert_awaited_once()
    assert mock_gen.call_args.kwargs["reference_images"] == [photo_bytes]
    assert mock_gen.call_args.kwargs["safety_identifier"] == "88"
    mock_bot.send_video.assert_awaited_once()


@pytest.mark.asyncio
async def test_photo_animation_modify_drift_generates_from_photo(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7035)
    sent_video.video = MagicMock(file_id="photo-to-video-file")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_context = MagicMock(bot=mock_bot)
    photo_bytes = _tiny_png("green")

    s.append_chat_message(_photo_history_entry(510, "green", "[Photo: a green house]"))
    s.append_chat_message({
        "id": 511,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi csinalj a kepbol egy 4 seces videot",
        "media_type": "none",
        "media_b64": None,
    })
    video_spec = {
        "type": "video",
        "prompt": "Animate @Image1",
        "caption": "Mozog a kép!",
        "source": "510",
        "mode": "modify",
        "duration": 4,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, video_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"animated-bytes")) as mock_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=511
        )

    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["mode"] == "generate"
    assert gen_kwargs["reference_images"] == [photo_bytes]
    assert gen_kwargs["reference_videos"] is None
    assert gen_kwargs["safety_identifier"] == "133687316"
    mock_bot.send_video.assert_awaited_once()
    mock_bot.send_message.assert_awaited_once()
    assert "🎥" in mock_bot.send_message.call_args.kwargs["text"]


@pytest.mark.asyncio
async def test_video_modify_without_source_skips_generation(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    mock_bot.send_video = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7041))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 600,
        "from_user_id": 99,
        "from_user_name": "Bob",
        "text": "pletyi szerkeszd a videot",
        "media_type": "none",
        "media_b64": None,
    })
    video_spec = {
        "type": "video",
        "prompt": "Make it anime",
        "caption": "",
        "source": "new",
        "mode": "modify",
        "duration": 6,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, video_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock()) as mock_gen:
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=600
        )

    mock_gen.assert_not_awaited()
    mock_bot.send_video.assert_not_awaited()
    mock_bot.send_chat_action.assert_not_awaited()
    mock_bot.send_message.assert_awaited_once()
    assert "couldn't find the video" in mock_bot.send_message.call_args.kwargs["text"]


@pytest.mark.asyncio
async def test_image_generation_failure_reports_sanitized_error_for_passive_trigger(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    mock_bot.send_photo = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7501))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 9101,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "generalj egy kepet egy kamionosrol",
        "media_type": "none",
        "media_b64": None,
    })
    image_spec = {
        "prompt": "A truck driver",
        "caption": "Itt a kamionos!",
        "status": "Megy a generálás, egy pillanat!",
        "source": "new",
        "mode": "generate",
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, image_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(
             llm,
             "generate_image",
             AsyncMock(side_effect=RuntimeError("API key invalid: sk-secret123456")),
         ):
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=False, trigger_msg_id=9101
        )

    mock_bot.send_photo.assert_not_awaited()
    assert mock_bot.send_message.await_count == 2
    assert mock_bot.send_message.await_args_list[0].kwargs["text"] == "Megy a generálás, egy pillanat!"
    error_kwargs = mock_bot.send_message.await_args_list[1].kwargs
    assert error_kwargs["reply_to_message_id"] is None
    error_text = error_kwargs["text"]
    assert "API key invalid" in error_text
    assert "sk-secret123456" not in error_text
    assert "<redacted>" in error_text


@pytest.mark.asyncio
async def test_video_generation_failure_reports_error_for_passive_trigger(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    mock_bot.send_video = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7502))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 9201,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "generalj videot egy kamionosrol",
        "media_type": "none",
        "media_b64": None,
    })
    video_spec = {
        "type": "video",
        "prompt": "A truck driver",
        "caption": "Itt a videó!",
        "status": "Megy a videó, egy pillanat!",
        "source": "new",
        "mode": "generate",
        "duration": 6,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, video_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(
             llm,
             "generate_video",
             AsyncMock(side_effect=RuntimeError("video backend exploded")),
         ):
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=False, trigger_msg_id=9201
        )

    mock_bot.send_video.assert_not_awaited()
    assert mock_bot.send_message.await_count == 2
    assert mock_bot.send_message.await_args_list[0].kwargs["text"] == "Megy a videó, egy pillanat!"
    error_kwargs = mock_bot.send_message.await_args_list[1].kwargs
    assert error_kwargs["reply_to_message_id"] is None
    assert "video backend exploded" in error_kwargs["text"]


@pytest.mark.asyncio
async def test_video_safety_block_replies_in_character(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    mock_bot.send_video = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7051))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 700,
        "from_user_id": 99,
        "from_user_name": "Bob",
        "text": "pletyi csinalj videot",
        "media_type": "none",
        "media_b64": None,
    })
    video_spec = {
        "type": "video",
        "prompt": "Unsafe content",
        "caption": "",
        "source": "new",
        "mode": "generate",
        "duration": 6,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    with patch.object(llm, "evaluate_and_reply", AsyncMock(return_value=(None, None, video_spec, None))), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(
             llm,
             "generate_video",
             AsyncMock(side_effect=VideoSafetyBlockedError("content_policy_violation")),
         ):
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=700
        )

    mock_bot.send_video.assert_not_awaited()
    assert mock_bot.send_message.await_count == 2
    assert "🎥" in mock_bot.send_message.await_args_list[0].kwargs["text"]
    assert "safety filter" in mock_bot.send_message.call_args.kwargs["text"]


def test_detect_requested_media_kind():
    cases = [
        ("pletyi generalj videot, betlehemes jelenet", "video"),
        ("csinálj egy videót a macskáról", "video"),
        ("animate this photo", "video"),
        ("generate an image of a cat", "image"),
        ("csinálj egy képet a kutyáról", "image"),
        ("szerkeszd ezt a képet", "image"),
        ("miért nem jön a videó?", None),
        ("csinálok egy videót", None),
        ("szia hogy vagy?", None),
    ]
    for text, expected in cases:
        assert _detect_requested_media_kind(text) == expected


@pytest.mark.asyncio
async def test_video_request_without_protocol_block_retries_then_generates(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7301)
    sent_video.video = MagicMock(file_id="generated-video-file")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7300))
    mock_context = MagicMock(bot=mock_bot)

    s.append_chat_message({
        "id": 9301,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi generalj videot, betlehemes jelenet",
        "media_type": "none",
        "media_b64": None,
    })
    video_spec = {
        "type": "video",
        "prompt": "A nativity scene",
        "caption": "Megszületett a kis Jézus! 🎄",
        "status": "Készítem a betlehemes videót...",
        "source": "new",
        "mode": "generate",
        "duration": 6,
        "ratio": "16:9",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    llm_eval = AsyncMock(side_effect=[
        ("Jön a videó, egy pillanat!", None, None, None),
        (None, None, video_spec, None),
    ])

    with patch.object(llm, "evaluate_and_reply", llm_eval), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")), \
         patch.object(llm, "generate_video", AsyncMock(return_value=b"mp4-bytes")):
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=9301
        )

    assert llm_eval.await_count == 2
    correction = llm_eval.await_args_list[1].kwargs["correction_instruction"]
    assert "<GENERATE_VIDEO>" in correction
    mock_bot.send_video.assert_awaited_once()
    # Only the Status message is sent; the first fake progress text is discarded.
    assert mock_bot.send_message.await_count == 1
    assert "Készítem a betlehemes videót" in mock_bot.send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_video_request_without_protocol_block_reports_failure_after_retry(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    mock_bot.send_video = AsyncMock()
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7401))
    mock_context = MagicMock(bot=mock_bot)
    s.set_language("Hungarian")

    s.append_chat_message({
        "id": 9302,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi generalj videot, betlehemes jelenet",
        "media_type": "none",
        "media_b64": None,
    })
    llm_eval = AsyncMock(side_effect=[
        ("Jön a betlehemes, egy pillanat és megszületik a kis Jézus 🎄", None, None, None),
        ("Jön a betlehemes, egy pillanat...", None, None, None),
    ])

    with patch.object(llm, "evaluate_and_reply", llm_eval), \
         patch.object(handlers, "_recall_deep_memory", AsyncMock(return_value="")):
        await handlers._execute_evaluation(
            mock_context, p.group_chat_id, is_direct_trigger=True, trigger_msg_id=9302
        )

    assert llm_eval.await_count == 2
    mock_bot.send_video.assert_not_awaited()
    mock_bot.send_message.assert_awaited_once()
    sent_text = mock_bot.send_message.await_args.kwargs["text"]
    assert "Nem sikerült elindítani a videógenerálást" in sent_text
    assert "Jön a betlehemes" not in sent_text
    assert "GENERATION FAILURE" in s.debug_log.dump()


@pytest.mark.asyncio
async def test_on_message_caches_replied_to_video_and_ingests_av_file_ids(test_setup):
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)

    reply_target = MagicMock()
    reply_target.message_id = 66814
    reply_target.photo = []
    reply_target.video = MagicMock(file_id="replied-video-file", duration=5, file_size=12_345_678)
    reply_target.video_note = None
    reply_target.voice = None
    reply_target.audio = None
    reply_target.from_user.full_name = "Norbert"
    reply_target.text = None

    reply_msg = MagicMock()
    reply_msg.message_id = 66815
    reply_msg.from_user.id = 133687316
    reply_msg.from_user.full_name = "Norbert"
    reply_msg.text = "pletyi szerkeszd ezt a videot"
    reply_msg.caption = None
    reply_msg.photo = []
    reply_msg.voice = None
    reply_msg.audio = None
    reply_msg.video = None
    reply_msg.video_note = None
    reply_msg.document = None
    reply_msg.sticker = None
    reply_msg.animation = None
    reply_msg.reply_to_message = reply_target
    reply_msg.entities = []
    reply_msg.caption_entities = []
    reply_msg.migrate_to_chat_id = None
    reply_msg.date = None

    mock_chat = MagicMock(id=p.group_chat_id, type="supergroup")
    update_reply = MagicMock(effective_chat=mock_chat, effective_message=reply_msg, effective_user=reply_msg.from_user)
    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.first_name = "Pletykas"
    mock_context.job_queue = None

    with patch.object(handlers, "_execute_evaluation", AsyncMock()):
        await handlers.on_message(update_reply, mock_context)
        await asyncio.sleep(0)

    cached = handlers._reply_av_cache.get("66814")
    assert cached is not None
    assert cached["media_type"] == "video"
    assert cached["media_file_id"] == "replied-video-file"
    assert cached["media_file_size"] == 12_345_678
    assert handlers._find_media_in_reply_chain(66814) == cached

    video_msg = MagicMock()
    video_msg.message_id = 66820
    video_msg.from_user.id = 42
    video_msg.from_user.full_name = "Alice"
    video_msg.text = None
    video_msg.caption = "@pletykas_bot make this anime"
    video_msg.photo = []
    video_msg.voice = None
    video_msg.audio = None
    video_msg.video = MagicMock(file_id="incoming-video-file", duration=4, file_size=25_000_000)
    video_msg.video_note = None
    video_msg.document = None
    video_msg.sticker = None
    video_msg.animation = None
    video_msg.reply_to_message = None
    video_msg.entities = []
    video_msg.caption_entities = []
    video_msg.migrate_to_chat_id = None
    video_msg.date = None
    update_video = MagicMock(
        effective_chat=mock_chat, effective_message=video_msg, effective_user=video_msg.from_user
    )

    voice_msg = MagicMock()
    voice_msg.message_id = 66821
    voice_msg.from_user.id = 42
    voice_msg.from_user.full_name = "Alice"
    voice_msg.text = None
    voice_msg.caption = "@pletykas_bot use this voice"
    voice_msg.photo = []
    voice_msg.voice = MagicMock(file_id="incoming-voice-file", duration=3, file_size=512_345)
    voice_msg.audio = None
    voice_msg.video = None
    voice_msg.video_note = None
    voice_msg.document = None
    voice_msg.sticker = None
    voice_msg.animation = None
    voice_msg.reply_to_message = None
    voice_msg.entities = []
    voice_msg.caption_entities = []
    voice_msg.migrate_to_chat_id = None
    voice_msg.date = None
    update_voice = MagicMock(
        effective_chat=mock_chat, effective_message=voice_msg, effective_user=voice_msg.from_user
    )

    with patch.object(handlers, "_execute_evaluation", AsyncMock()):
        await handlers.on_message(update_video, mock_context)
        await handlers.on_message(update_voice, mock_context)
        await asyncio.sleep(0)

    history = s.get_chat_history()
    video_entry = next(item for item in history if item.get("id") == 66820)
    assert video_entry["media_type"] == "video"
    assert video_entry["media_file_id"] == "incoming-video-file"
    assert video_entry["media_file_size"] == 25_000_000
    assert video_entry["text"] == "[Video 4s] @pletykas_bot make this anime"
    voice_entry = next(item for item in history if item.get("id") == 66821)
    assert voice_entry["media_type"] == "audio"
    assert voice_entry["media_file_id"] == "incoming-voice-file"
    assert voice_entry["media_file_size"] == 512_345
    assert voice_entry["text"] == "[Voice message 3s] @pletykas_bot use this voice"


@pytest.mark.asyncio
async def test_on_message_ingests_video_and_audio_documents_as_media(test_setup):
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)

    mock_chat = MagicMock(id=p.group_chat_id, type="supergroup")
    mock_context = MagicMock()
    mock_context.bot.id = 9999
    mock_context.bot.username = "pletykas_bot"
    mock_context.bot.first_name = "Pletykas"
    mock_context.job_queue = None

    def make_document_message(message_id: int, document: MagicMock, caption: str) -> MagicMock:
        msg = MagicMock()
        msg.message_id = message_id
        msg.from_user.id = 42
        msg.from_user.full_name = "Alice"
        msg.text = None
        msg.caption = caption
        msg.photo = []
        msg.voice = None
        msg.audio = None
        msg.video = None
        msg.video_note = None
        msg.document = document
        msg.sticker = None
        msg.animation = None
        msg.reply_to_message = None
        msg.entities = []
        msg.caption_entities = []
        msg.migrate_to_chat_id = None
        msg.date = None
        return msg

    webm_doc = MagicMock(
        file_id="webm-document-file",
        file_name="Bottle_Dance.webm",
        mime_type="application/octet-stream",
        file_size=4_100_000,
    )
    webm_msg = make_document_message(66830, webm_doc, "@pletykas_bot use this video")

    audio_doc = MagicMock(
        file_id="audio-document-file",
        file_name="voice-track.dat",
        mime_type="audio/mpeg",
        file_size=321_000,
    )
    audio_msg = make_document_message(66831, audio_doc, "@pletykas_bot use this audio")

    pdf_doc = MagicMock(
        file_id="pdf-document-file",
        file_name="notes.pdf",
        mime_type="application/pdf",
        file_size=12_345,
    )
    pdf_msg = make_document_message(66832, pdf_doc, "@pletykas_bot read this file")

    with patch.object(handlers, "_execute_evaluation", AsyncMock()):
        for msg in (webm_msg, audio_msg, pdf_msg):
            update = MagicMock(
                effective_chat=mock_chat,
                effective_message=msg,
                effective_user=msg.from_user,
            )
            await handlers.on_message(update, mock_context)
        await asyncio.sleep(0)

    history = s.get_chat_history()
    webm_entry = next(item for item in history if item.get("id") == 66830)
    assert webm_entry["media_type"] == "video"
    assert webm_entry["media_file_id"] == "webm-document-file"
    assert webm_entry["media_file_size"] == 4_100_000
    assert webm_entry["text"] == "[Video: Bottle_Dance.webm] @pletykas_bot use this video"
    assert handlers._find_media_by_id(66830, "video") == webm_entry
    assert handlers._reply_target_text(MagicMock(
        text=None, caption=None, photo=None, video=None, voice=None,
        document=webm_doc, sticker=None, animation=None,
    )) == "[Video: Bottle_Dance.webm]"

    audio_entry = next(item for item in history if item.get("id") == 66831)
    assert audio_entry["media_type"] == "audio"
    assert audio_entry["media_file_id"] == "audio-document-file"
    assert audio_entry["media_file_size"] == 321_000
    assert audio_entry["text"] == "[Audio: voice-track.dat] @pletykas_bot use this audio"
    assert handlers._find_media_by_id(66831, "audio") == audio_entry
    assert handlers._reply_target_text(MagicMock(
        text=None, caption=None, photo=None, video=None, voice=None,
        document=audio_doc, sticker=None, animation=None,
    )) == "[Audio: voice-track.dat]"

    pdf_entry = next(item for item in history if item.get("id") == 66832)
    assert pdf_entry["media_type"] == "placeholder"
    assert pdf_entry["media_file_id"] is None
    assert pdf_entry["text"] == "[Document: notes.pdf] @pletykas_bot read this file"
    assert handlers._reply_target_text(MagicMock(
        text=None, caption=None, photo=None, video=None, voice=None,
        document=pdf_doc, sticker=None, animation=None,
    )) == "[Document]"


@pytest.mark.asyncio
async def test_video_edit_resolves_webm_document_by_message_id(test_setup):
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7050)
    sent_video.video = MagicMock(file_id="edited-webm-result")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_bot.get_file = AsyncMock(return_value=_mock_download_file(b"webm-source-bytes"))
    mock_context = MagicMock(bot=mock_bot)
    photo_bytes = _tiny_png("blue")

    s.append_chat_message(_photo_history_entry(8101, "blue", "[Photo: four men]"))
    s.append_chat_message({
        "id": 8102,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video: Bottle_Dance.webm]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "webm-document-file",
        "media_file_size": 4_100_000,
    })
    trigger_entry = {
        "id": 8103,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi szerkeszd at az elobbi videomat",
        "media_type": "none",
        "media_b64": None,
    }
    s.append_chat_message(trigger_entry)
    video_spec = {
        "type": "video",
        "prompt": "Replace every actor in @Video1 with the four men from @Image1",
        "caption": "Kész a csere!",
        "status": "Átszedem a srácokat...",
        "source": "8102",
        "mode": "modify",
        "duration": 10,
        "duration_explicit": True,
        "ratio": "16:9",
        "reference_images": ["8101"],
        "reference_videos": ["8102"],
        "reference_audios": [],
    }

    with patch.object(llm, "generate_video", AsyncMock(return_value=b"edited-video")) as mock_gen:
        result = await handlers._dispatch_video_action(
            mock_context, p.group_chat_id, True, 8103, trigger_entry, None, video_spec, None
        )

    assert result is None
    mock_bot.get_file.assert_awaited_once_with("webm-document-file")
    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["mode"] == "modify"
    assert gen_kwargs["reference_images"] == [photo_bytes]
    assert gen_kwargs["reference_videos"] == [b"webm-source-bytes"]
    assert gen_kwargs["reference_audios"] is None
    mock_bot.send_video.assert_awaited_once()


@pytest.mark.asyncio
async def test_video_plain_followup_reply_tokens_fall_back_to_latest_history_media(test_setup):
    """Plain follow-up after media must still resolve if the model drifts to Source/Reference: reply."""
    p, s, m, llm, handlers = test_setup
    mock_bot = MagicMock(id=9999, first_name="Pletykas", username="pletykas_bot")
    mock_bot.send_chat_action = AsyncMock()
    sent_video = MagicMock(message_id=7055)
    sent_video.video = MagicMock(file_id="followup-edited-result")
    mock_bot.send_video = AsyncMock(return_value=sent_video)
    mock_bot.send_message = AsyncMock(return_value=MagicMock(message_id=7999))
    mock_bot.get_file = AsyncMock(return_value=_mock_download_file(b"webm-source-bytes"))
    mock_context = MagicMock(bot=mock_bot)
    photo_bytes = _tiny_png("blue")

    s.append_chat_message(_photo_history_entry(69732, "blue", "[Photo: four men]"))
    s.append_chat_message({
        "id": 69733,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "[Video: Bottle_Dance.webm]",
        "media_type": "video",
        "media_b64": None,
        "media_file_id": "webm-document-file",
        "media_file_size": 4_100_000,
    })
    trigger_entry = {
        "id": 69734,
        "from_user_id": 133687316,
        "from_user_name": "Norbert",
        "text": "pletyi szerkeszd at az elobbi videomat",
        "media_type": "none",
        "media_b64": None,
    }
    s.append_chat_message(trigger_entry)
    video_spec = {
        "type": "video",
        "prompt": "Replace every actor in @Video1 with the four men from @Image1",
        "caption": "Kész a csere!",
        "status": "Átnyomom a srácokat...",
        "source": "reply",
        "mode": "modify",
        "duration": 6,
        "duration_explicit": True,
        "ratio": "16:9",
        "reference_images": ["69732"],
        "reference_videos": ["reply"],
        "reference_audios": [],
    }

    with patch.object(llm, "generate_video", AsyncMock(return_value=b"edited-video")) as mock_gen:
        result = await handlers._dispatch_video_action(
            mock_context, p.group_chat_id, True, 69734, trigger_entry, None, video_spec, None
        )

    assert result is None
    mock_bot.get_file.assert_awaited_once_with("webm-document-file")
    gen_kwargs = mock_gen.call_args.kwargs
    assert gen_kwargs["mode"] == "modify"
    assert gen_kwargs["reference_images"] == [photo_bytes]
    assert gen_kwargs["reference_videos"] == [b"webm-source-bytes"]
    mock_bot.send_video.assert_awaited_once()


@pytest.mark.asyncio
async def test_on_message_caches_replied_webm_document_and_resolves_source_reply(test_setup):
    p, s, m, llm, handlers = test_setup
    s.set_spontaneous_settings(enabled=False)

    reply_target = MagicMock()
    reply_target.message_id = 8201
    reply_target.photo = []
    reply_target.video = None
    reply_target.video_note = None
    reply_target.voice = None
    reply_target.audio = None
    reply_target.document = MagicMock(
        file_id="replied-webm-file",
        file_name="Klezmer.webm",
        mime_type="video/webm",
        file_size=4_100_000,
    )
    reply_target.from_user.full_name = "Norbert"
    reply_target.text = None

    reply_msg = MagicMock()
    reply_msg.message_id = 8202
    reply_msg.from_user.id = 133687316
    reply_msg.from_user.full_name = "Norbert"
    reply_msg.text = "pletyi szerkeszd ezt a videot"
    reply_msg.caption = None
    reply_msg.photo = []
    reply_msg.voice = None
    reply_msg.audio = None
    reply_msg.video = None
    reply_msg.video_note = None
    reply_msg.document = None
    reply_msg.sticker = None
    reply_msg.animation = None
    reply_msg.reply_to_message = reply_target
    reply_msg.entities = []
    reply_msg.caption_entities = []
    reply_msg.migrate_to_chat_id = None
    reply_msg.date = None

    mock_chat = MagicMock(id=p.group_chat_id, type="supergroup")
    mock_update = MagicMock(
        effective_chat=mock_chat,
        effective_message=reply_msg,
        effective_user=reply_msg.from_user,
    )
    mock_bot = MagicMock(id=9999, username="pletykas_bot", first_name="Pletykas")
    mock_bot.get_file = AsyncMock(return_value=_mock_download_file(b"reply-webm-bytes"))
    mock_context = MagicMock(bot=mock_bot, job_queue=None)

    with patch.object(handlers, "_execute_evaluation", AsyncMock()):
        await handlers.on_message(mock_update, mock_context)
        await asyncio.sleep(0)

    cached = handlers._reply_av_cache.get("8201")
    assert cached is not None
    assert cached["media_type"] == "video"
    assert cached["media_file_id"] == "replied-webm-file"
    assert cached["media_file_size"] == 4_100_000
    assert cached["text"] == "[Video: Klezmer.webm]"

    trigger_entry = s.get_chat_history()[-1]
    assert trigger_entry["reply_to_text"] == "[Video: Klezmer.webm]"
    video_spec = {
        "type": "video",
        "prompt": "Edit @Video1",
        "source": "reply",
        "mode": "modify",
        "reference_images": [],
        "reference_videos": [],
        "reference_audios": [],
    }
    _, ref_videos, _, source_error = await handlers._resolve_video_references(
        video_spec, "modify", None, trigger_entry, mock_context
    )
    assert source_error == ""
    assert ref_videos == [b"reply-webm-bytes"]
    mock_bot.get_file.assert_awaited_once_with("replied-webm-file")


@pytest.mark.asyncio
async def test_video_setting_commands_validate_and_show_in_status(test_setup):
    p, s, m, llm, handlers = test_setup
    from handlers import HELP_MESSAGE

    mock_update = MagicMock()
    mock_update.effective_chat = MagicMock(type="private")
    mock_update.effective_user = MagicMock(id=p.admin_user_ids[0])
    mock_msg = MagicMock()
    mock_msg.reply_text = AsyncMock()
    mock_update.effective_message = mock_msg
    mock_context = MagicMock()

    mock_context.args = []
    await handlers.cmd_video_duration(mock_update, mock_context)
    assert "6 seconds" in mock_msg.reply_text.call_args[0][0]
    await handlers.cmd_video_ratio(mock_update, mock_context)
    assert "16:9" in mock_msg.reply_text.call_args[0][0]

    mock_context.args = ["3"]
    await handlers.cmd_video_duration(mock_update, mock_context)
    assert "between 4 and 30" in mock_msg.reply_text.call_args[0][0]
    assert s.get_video_duration() == 6

    mock_context.args = ["abc"]
    await handlers.cmd_video_duration(mock_update, mock_context)
    assert "between 4 and 30" in mock_msg.reply_text.call_args[0][0]

    mock_context.args = ["12"]
    await handlers.cmd_video_duration(mock_update, mock_context)
    assert s.get_video_duration() == 12
    assert "12 seconds" in mock_msg.reply_text.call_args[0][0]

    mock_context.args = ["7:5"]
    await handlers.cmd_video_ratio(mock_update, mock_context)
    assert "supported aspect ratio" in mock_msg.reply_text.call_args[0][0]
    assert s.get_video_ratio() == "16:9"

    mock_context.args = ["9/16"]
    await handlers.cmd_video_ratio(mock_update, mock_context)
    assert s.get_video_ratio() == "9:16"

    await handlers.cmd_status(mock_update, mock_context)
    status = mock_msg.reply_text.call_args[0][0]
    assert "Video:" in status
    assert "default: 12s, 9:16" in status
    assert "/video_duration" in HELP_MESSAGE
    assert "/video_ratio" in HELP_MESSAGE


def test_help_message_uses_only_supported_html_tags():
    """Telegram rejects the whole message when HELP_MESSAGE contains an unknown tag (e.g. an
    unescaped "<id>" placeholder), so only the supported entity tags may appear."""
    import re
    from handlers import HELP_MESSAGE

    tags = {tag.lower() for tag in re.findall(r"</?([A-Za-z][A-Za-z0-9-]*)", HELP_MESSAGE)}
    assert tags <= {"b", "i", "u", "s", "a", "code", "pre", "blockquote"}
