# AGENTS.md - Developer & Agent Guide for Pletykas Telegram Bot

This document outlines the architecture, design principles, invariants, and implementation details of `pletykas-telegram-bot`.

---

## 1. System Overview & Core Principles

`pletykas-telegram-bot` is an autonomous group-chat assistant designed with the persona of "Pletykas": an observant, witty, and subtly gossipy chat participant.

### Primary Operating Invariants
1. **Single Group Lockdown**: The bot operates exclusively in the designated `GROUP_CHAT_ID`. If added to any other group or supergroup, it immediately calls `context.bot.leave_chat(chat.id)`. Supergroup migrations (`message.migrate_to_chat_id`) update the configured chat ID in memory and state.
2. **Private-Only Administration**: All `/` commands are strictly restricted to private chats with user IDs specified in `ADMIN_USERIDS`. Private messages are never forwarded to the LLM or added to conversation transcripts.
3. **Pure LLM Autonomy**: The model decides when to speak, when to react with an emoji, when to request image generation, and when to remain completely silent using `<NO_REPLY>`.
4. **Debounced Cooldown Batching**: When messages arrive in the group, a debounce timer (`cooldown_sec`, default: 3s) is started or reset. Only when the conversation pauses for `cooldown_sec` seconds does background LLM evaluation execute. Direct triggers (`@mention`, bot name, username, nicknames, or replies to the bot) bypass debounce and evaluate immediately.
5. **No Indicator Leaks**: `ChatAction.TYPING` is never sent. `ChatAction.UPLOAD_PHOTO` is sent strictly during image generation/editing when the model outputs `<GENERATE_IMAGE>`.
6. **Capability Escalation & Retry**: When the primary (small) model lacks a capability of its own (e.g. vision), it outputs `<RETRY_WITH_LARGE_MODEL>`. The LLM client intercepts this signal and automatically retries the request with the large model. Web information needs are handled by the web tools (invariant 10), never by escalation.
7. **Telegram HTML Markdown**: The effective system prompt enforces Telegram HTML markdown restricted strictly to `b`, `i`, `u`, `s`, `a`, `code`, and `blockquote`, while prohibiting other tags and LaTeX. It also instructs the model never to send the same or nearly identical message twice in a row. This is enforced in code as well: every text dispatch (conversational replies, scheduled replies, spontaneous messages, error fallbacks) is checked against the bot's own previous group message, and a reply whose normalized text is identical or at least 90% similar is suppressed instead of sent. Message dispatches render with `ParseMode.HTML` with automatic fallback to plain text if malformed tags occur.
8. **Image Interpretation Model Selection**: Controlled by the `image_interpretation_large_model` state setting (default: `True`). When `True`, the large vision model is used directly and immediately without attempting the small model. When toggled to `False` (via `/image_large off`), the small model is tried first with resized/compressed images, with automatic fallback to the large model if it fails or signals `<RETRY_WITH_LARGE_MODEL>`.
9. **Debug Capture & Streaming**: Raw LLM request/response payloads, all incoming Telegram group messages (with sender, IDs, media type, and content), and all outgoing Telegram group dispatches (replies, photos, polls, reactions) are **always** captured into the in-memory debug log (`DebugLog` in `debuglog.py`, owned by `StateManager` as the non-persisted `debug_log` attribute; entries are timestamped and carry the same `[DEBUG ...]` banners as stdout). The `debug` state setting (toggled via `/debug [on|off]`) only gates the additional stdout streaming. The log is capped at 1,000,000 bytes by dropping oldest whole lines; capping is lazy, running at flow ends (after evaluation, scheduled/spontaneous dispatch, curation, embedding refresh) and before download, never per line. `/debuglog` (admin, private chat) downloads it as `pletykas-debuglog.txt`.
10. **Provider-Independent Web Tools**: Every model on every transport can search the web and read pages via protocol tags: `<WEB_SEARCH:query>` (executed against DuckDuckGo's HTML endpoint) and `<FETCH_URL:url>` (readable page text). The LLM client executes the tags in exactly one follow-up tool round (capped at 3 searches and 2 fetches per turn), feeds a `[Web Tool Results]` block back, and strips any leftover tool tags from the final reply. Failures degrade to "No results found" / "Could not fetch" inside the follow-up — never an exception or user-visible error. No search-related state settings or admin commands exist.
11. **Two-Tier Memory**: Permanent knowledge lives in a hot store (`pletykas-memory.json`) and a cold deep store (`pletykas-deepmemory.json`, identical schema). Curation demotes hot facts older than `deep_archive_days` (state key, default `3`, adjustable via `/archive_age`; `0` disables age-based archiving) and moves entries between tiers on LLM request. Deep entries are auto-retrieved by embedding similarity over an OpenAI-compatible `/embeddings` route (default model `google/gemini-embedding-2`, OpenRouter-ready via `MODEL_EMBED_*`), backed by a hash-keyed sidecar vector cache; any embedding failure degrades to no injection (never blocks evaluation). Vision is excluded: incoming photos bypass deep recall in v1.

---

## 2. Codebase Architecture

```
pletykas-telegram-bot/
├── main.py                     # Entry point, PTB ApplicationBuilder, lifecycle hooks, logging
├── params.py                   # CLI & ENV argument parser, fallback logic, access validation
├── state.py                    # StateManager: atomic persistence of pletykas-state.json, usage stats, sliding histories
├── memory.py                   # MemoryManager: atomic persistence of pletykas-memory.json, schema validation, backup rotation
├── deepmem.py                  # DeepMemoryIndex: embedding sidecar cache + cosine retrieval for the deep tier
├── debuglog.py                 # DebugLog: thread-safe in-memory debug buffer, byte-capped by oldest whole lines
├── llm.py                      # Multi-model client: Google GenAI + OpenAI-compatible endpoints, tag parsing
├── webtools.py                 # DuckDuckGo HTML search parsing + page fetch/text extraction for web tool tags
├── handlers.py                 # BotHandlers: message ingestion, debounce, dispatch, admin slash commands, spontaneous revival
├── requirements.txt            # Python dependencies
├── pytest.ini                  # Pytest configuration
├── run.sh                      # Shell launcher with virtualenv setup & env loading
├── Dockerfile                  # Container definition
├── 01-buildah-image.sh         # Container build script
├── 02-buildah-login.sh         # Registry login script
├── 03-buildah-push.sh          # Container push script
├── 03-clean.sh                 # Container cleanup script
├── config.inc.sh-example       # Sample environment configuration
├── README.md                   # User and setup guide
└── tests/
    ├── test_params.py          # Unit tests for CLI and environment parsing
    ├── test_state.py           # Unit tests for state persistence, timezone, sleep schedule, rollups
    ├── test_memory.py          # Unit tests for memory CRUD, validation, backup rotation
    ├── test_deepmem.py         # Unit tests for embedding cache sync/query and sidecar IO
    ├── test_debuglog.py        # Unit tests for in-memory debug log append/cap/dump byte bounds
    ├── test_llm.py             # Unit tests for image compression, tag extraction, memory curation
    ├── test_handlers.py        # Unit tests for message handling, debounce, admin commands
    ├── test_webtools.py        # Unit tests for DuckDuckGo parsing, HTML text extraction, fetch guards
    └── smoke_test.py           # End-to-end integration test
```

---

## 3. Persistent Data Schemas

### State (`pletykas-state.json`)
Managed by `StateManager` via atomic temporary file replacement (`os.replace`):
```json
{
  "version": 1,
  "group_chat_id": -1001234567890,
  "language": "English",
  "timezone": "Europe/Budapest",
  "talkativeness": 5,
  "cooldown_sec": 3,
  "image_interpretation_large_model": true,
  "debug": false,
  "nicknames": [
    "pletyi",
    "pletyo"
  ],
  "sleep_schedule": {
    "enabled": false,
    "sleep_start": "23:00",
    "sleep_end": "07:00"
  },
  "spontaneous_messages": {
    "enabled": false,
    "min_hours": 2.0,
    "max_hours": 4.0,
    "next_fire_time": null
  },
  "messages_since_last_curation": 0,
  "deep_archive_days": 3
}
```
- `spontaneous_messages`: Periodic revival timer (`min_hours` to `max_hours`). Whenever a Telegram message arrives in the group, a new random timestamp is rolled and rescheduled to reset the revival window. The scheduled timestamp (`next_fire_time`) is persisted in state and resumes on restart.
- `deep_archive_days`: Age in days after which hot **facts** are demoted to the deep store during curation (`0` disables; adjusted via `/archive_age`). The age basis is `updated_at` (falling back to `created_at`); dynamics and jokes are never age-archived.

### Chat History (`pletykas-chathistory.json`)
Managed by `StateManager` via atomic temporary file replacement (`os.replace`):
- Ring buffer of the last 20 messages (`CHAT_HISTORY_SIZE = 20`) injected into prompt transcripts.

### Memory History (`pletykas-memhistory.json`)
Managed by `StateManager` via atomic temporary file replacement (`os.replace`):
- Ring buffer of the last 30 messages (`MEMORY_HISTORY_SIZE = 30`) maintained for LLM memory curation.

### System Prompt (`pletykas-sysprompt.txt`)
Managed by `StateManager` via atomic temporary file replacement (`os.replace`):
- UTF-8 text file defining the base persona and system prompt. Admin command `/prompt load` updates it, `/prompt` downloads it, and `/prompt reset` restores the default prompt.

### Scheduled Replies (`pletykas-sched.json`)
Managed by `StateManager` via atomic temporary file replacement (`os.replace`):
- JSON array of active one-shot reminders and periodic scheduled tasks. Loaded on bot startup and resumed in `JobQueue`.

### Memory (`pletykas-memory.json`)
Managed by `MemoryManager` via atomic replacement:
```json
{
  "version": 1,
  "last_curated_at": "2026-09-25T12:00:00Z",
  "memories": [
    {
      "topic": "Alice",
      "content": "Lives in Berlin and works with Rust.",
      "created_at": "2026-09-25T12:00:00Z",
      "updated_at": "2026-09-25T12:00:00Z"
    }
  ],
  "dynamics": [
    {
      "members": ["Alice", "Bob"],
      "relation": "Longtime collaborators.",
      "created_at": "2026-09-25T12:00:00Z"
    }
  ],
  "inside_jokes": [
    {
      "title": "Tab War",
      "context": "Debate about indentation style.",
      "created_at": "2026-09-25T12:00:00Z"
    }
  ]
}
```
- ID-Free Schema: Memory entries are organized cleanly without artificial identifier tokens (`mem_1`, etc.).
- Archive-Age Clock: Facts carry `updated_at` (refreshed whenever their content changes), which resets the age-based demotion clock; dynamics and jokes have no age clock.
- File Upload Administration: `/memories` uploads the JSON file as-is; `/memories load` validates and applies user-uploaded JSON files. Similarly, `/prompt` uploads the system prompt text file as-is; `/prompt load` validates and applies user-uploaded text files.
- Backups: At most one snapshot per UTC day before commits (daily cadence), pruned to the 3 most recent `.bak` files (`BACKUP_KEEP`).

### Deep Memory (`pletykas-deepmemory.json` + `pletykas-deepmemory-embeddings.json`)
Managed by `MemoryManager` (same schema, validation, and daily 3-file backup rotation as the hot store) plus `DeepMemoryIndex` for the vector sidecar:
- `pletykas-deepmemory.json`: identical schema to `pletykas-memory.json`. Populated by age-based demotion and LLM-driven moves in both directions; `/deepmemories` downloads it as-is, `/deepmemories load` validates and applies an uploaded file (then re-embeds in a background thread).
- `pletykas-deepmemory-embeddings.json` — path derived from the deep-store path (`DEEPMEMORY_FILE` `X.json` → `X-embeddings.json`, so the default store keeps the historical filename and a relocated store keeps its cache beside it): `{"model": "<embed model>", "dim": <output dim, 0 = provider default>, "base": "<effective /embeddings base>", "vectors": {"<sha256 of section+text+created_at>": [floats]}}`. Purely a regenerable cache: no backup rotation, discarded wholesale when the embedding identity (model, dim, or base) changes or on malformed JSON, synced after tier moves and via an idempotent startup backfill. Dimension is part of the identity because old-width vectors are silently skipped at query time and `sync()` never re-embeds hashes that are already present.
- Retrieval: cosine top-k (`DEEPMEM_TOP_K = 3`) above `DEEPMEM_MIN_SCORE` (0.40, calibrated 2026-10-08 for `perplexity/pplx-embed-v1-0.6b` on OpenRouter; the gemini family's scale needs ~0.62); hits are injected as a `[Recalled Deep Memory]` block. Any failure (HTTP error, count/dimension mismatch, empty vectors) logs a warning and injects nothing.

---

## 4. Model Routing & Tag Contract

### Protocols
- If `model_api_base` is empty and the model name begins with `gemini`, `gemma`, or `imagen`, `google-genai` SDK is used asynchronously (`client.aio`).
- Otherwise, requests are routed to OpenAI-compatible `/chat/completions`, `/images/generations`, and `/images/edits`.
- OpenRouter App Attribution: every request to an `openrouter.ai` API base (chat, embeddings, images) carries the app-identification headers `HTTP-Referer: https://github.com/nonoo/pletykas-telegram-bot/` and `X-OpenRouter-Title: Pletykas` (constants in `llm.py`, `_openrouter_app_headers`); non-OpenRouter bases never receive them. No config settings exist for this.

### Special Protocol Tags
- `<NO_REPLY>`: The model decides to stay silent. Honored wherever the token appears in the response (e.g. next to the mandatory `<IMAGE_DESCRIPTION>` block on photo turns), not only as an exact whole-response match.
- `<REACTION:emoji>` or `<REACTION:emoji:message_id>`: Dispatches Telegram reaction to the trigger message or target message ID.
- `<GENERATE_IMAGE>`:
  ```text
  <GENERATE_IMAGE>
  Prompt: <English visual prompt>
  Caption: <In-character message>
  Source: <message ID | reply | new>
  Mode: <generate | modify>
  </GENERATE_IMAGE>
  ```
  The prompt also forbids writing the transcript's own media annotations, and a reply that imitates the `[Generated Image: <prompt>] <caption>` history note is accepted as a real generation request (surrounding text becomes the photo caption) instead of being posted as text.
  Source resolution: only the photo uploaded in the current turn is attached automatically. Earlier photos (including the bot's own generated images) are requested by the model via `<FETCH_IMAGE:message_id>` when it decides it needs to see them; there are no burst/keyword attachment heuristics. `Mode: modify` (also accepts `edit`/`change` drift) with an explicit numeric `Source:` message ID loads that stored photo; `Source: reply` resolves to the replied-to photo chain (or the photo attached to the trigger) and falls back to the current-turn photo only when no explicit source resolves. If a modification has no resolvable source image, the bot never downgrades to a fresh generation: it logs a warning and, for direct triggers, replies with an error. A replied-to photo is downloaded at ingestion into a small in-memory LRU (`REPLY_PHOTO_CACHE_SIZE`, 8 entries), so both a model `<FETCH_IMAGE:...>` request and an edit still resolve after the photo falls out of the 20-message history. Transcript reply targets are rendered as `(replying to <name>, message ID: <id>)` so the model can set `Source:` precisely. Prompt rules require `Mode: modify` only when the user asks to edit an existing image, and `Mode: generate` + `Source: new` for new images or rewrite-prompt/regenerate requests even when earlier images exist.
- `<IMAGE_DESCRIPTION>`: Generated by the multimodal large model when processing incoming photos; stored into history to give subsequent text models context. The block is internal metadata: it must be English, exactly once, and never translated or repeated. Extraction tolerates model drift (tag case, whitespace, missing closing tag, drifted `<IMAGE:…>`/`<IMAGE>…</IMAGE>` tag names), so a malformed block can never survive as reply text.
- `<WEB_SEARCH:query>`: Requests a web search. Executed by the bot against `html.duckduckgo.com` (never by the model provider); up to 3 per turn, results injected as a `[Web Tool Results]` block in one follow-up round.
- `<FETCH_URL:url>`: Requests the readable text of an `http(s)` page (e.g. a weather page found via search). Up to 2 per turn; only `text/html` / `text/*` responses under the byte cap are accepted, anything else degrades to "Could not fetch".
- `<FETCH_IMAGE:id>` (also `<FETCH_IMAGE:id1, id2>` or repeated tags): Requests one or more earlier photos by transcript message ID (up to 3 per turn). The LLM client resolves them from the chat history or the replied-photo cache and performs one follow-up vision round with a `[Requested Images]` block; missing IDs are reported in that block. Unanswered/leftover tags are stripped from final replies.
- `<POLL>`: Formats a Telegram poll for spontaneous chat revival, conversational replies, or scheduled messages:
  ```text
  <POLL>
  Question: <poll question>
  Options:
  - <option 1>
  - <option 2>
  </POLL>
  ```
  May be accompanied by introductory in-character text outside the `<POLL>` block, which is dispatched as a preceding message.
- `<SCHEDULE:oneshot>`:
  ```text
  <SCHEDULE:oneshot>
  Time: <ISO datetime, HH:MM, or relative offset '+2h', 'in 30m', 'in 3 days', 'in 2 months', 'in 1 year'>
  Description: <Comprehensive instruction detailing what to say, who requested it, and necessary context>
  </SCHEDULE:oneshot>
  ```
- `<SCHEDULE:periodic>`:
  ```text
  <SCHEDULE:periodic>
  Interval: <recurrence interval '30m', '12h', '1d', '3 days', '2 weeks', '1 month', '3 months', '1 year'>
  Start: <optional first execution time or relative offset>
  Description: <Comprehensive instruction detailing what to say or check periodically>
  </SCHEDULE:periodic>
  ```
- `<SCHEDULE:cancel:id>` or `<SCHEDULE:cancel>id</SCHEDULE:cancel>`: Cancels an active scheduled timer by ID.
- `<FORGET>`: Clears or updates permanent memory entries upon user request. Accompanied by in-character confirmation text:
  ```text
  <FORGET>
  Facts to Discard:
  - <topic or text pattern to remove>
  Facts to Update:
  - Topic: <topic>
    Content: <remaining content after removing the forgotten information>
  Dynamics to Discard:
  - <member name or relation to remove>
  Jokes to Discard:
  - <title or context to remove>
  </FORGET>
  ```
  Or for wiping all memory: `<FORGET>ALL</FORGET>` (or `<FORGET:all>`).

### Dispatch Sanitization Invariant
Every outgoing group text passes through `sanitize_reply_text()` (`llm.py`) immediately before dispatch, which strips leftover protocol markup (`<NO_REPLY>` and retry tokens, `<IMAGE_DESCRIPTION>`, drifted `<IMAGE:...>`/`<IMAGE>...</IMAGE>` description tags, `<GENERATE_IMAGE>`, `<REACTION:...>`, `<SCHEDULE:...>`, `<WEB_SEARCH:...>`, `<FETCH_URL:...>`, `<FETCH_IMAGE:...>`) and model-native tool-call markup (DeepSeek "DSML" tokens such as `<｜｜DSML｜｜tool_calls>...</｜｜｜｜/｜｜DSML｜｜tool_calls>` and stray `<｜...｜invoke>`/`<｜...｜parameter>` tokens; the bot exposes no tools to the model, so such blocks are generation artifacts) and reduces transcript media annotations (`[Generated Image: ...]`, `[Photo: ...]`, `[Poll: ...]`, `[Voice message ...]`) to their text. `<POLL>`/`<FORGET>` blocks are excluded because they are extracted into actions later in the dispatch pipeline. A reply whose sanitized text is empty is not sent at all: raw protocol tags must never reach the group as visible text.

### Protocol Keyword Invariant
All protocol tags (`<GENERATE_IMAGE>`, `<SCHEDULE:...>`, `<POLL>`, `<FORGET>`, etc.) and their inner field keywords (`Prompt:`, `Caption:`, `Source:`, `Mode:`, `Time:`, `Interval:`, `Start:`, `Description:`, `Question:`, `Options:`, `Facts to Discard:`, `Facts to Update:`, `Dynamics to Discard:`, `Jokes to Discard:`, `Topic:`, `Content:`) MUST strictly remain in English verbatim, regardless of the conversation language. The model is strictly instructed never to translate field keywords.
---

## 5. Testing & Verification

All automated tests use standard `pytest`:
```bash
.venv/bin/pytest -v
```

Testing guidelines:
- Mocks should avoid network I/O.
- Telegram `Update` and `Message` mocks must specify valid attributes (e.g., `migrate_to_chat_id=None`, `date=None`).
- When testing `LLMClient._call_genai`, ensure `params.model_api_base = ""` and a supported model name is set.

---

## 6. Git & Workflow Policy
- **Git Commits**: Do git commits ONLY with explicit user approval. Never auto-commit or commit proactively without the user asking or confirming.
