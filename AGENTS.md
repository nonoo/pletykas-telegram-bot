# AGENTS.md - Developer & Agent Guide for Pletykas Telegram Bot

This document outlines the architecture, design principles, invariants, and implementation details of `pletykas-telegram-bot`.

---

## 1. System Overview & Core Principles

`pletykas-telegram-bot` is an autonomous group-chat assistant designed with the persona of "Pletykas": an observant, witty, and subtly gossipy chat participant.

### Primary Operating Invariants
1. **Single Group Lockdown**: The bot operates exclusively in the designated `GROUP_CHAT_ID`. If added to any other group or supergroup, it immediately calls `context.bot.leave_chat(chat.id)`. Supergroup migrations (`message.migrate_to_chat_id`) update the configured chat ID in memory and state.
2. **Private-Only Administration**: All `/` commands are strictly restricted to private chats with user IDs specified in `ADMIN_USERIDS`. Private messages are never forwarded to the LLM or added to conversation transcripts.
3. **Pure LLM Autonomy**: The model decides when to speak, when to react with an emoji, when to request image or video generation/editing, and when to remain completely silent using `<NO_REPLY>`.
4. **Debounced Cooldown Batching**: When messages arrive in the group, a debounce timer (`cooldown_sec`, default: 3s) is started or reset. Only when the conversation pauses for `cooldown_sec` seconds does background LLM evaluation execute. Direct triggers (`@mention`, bot name, username, nicknames, or replies to the bot) bypass debounce and evaluate immediately.
5. **No Indicator Leaks**: `ChatAction.TYPING` is never sent. `ChatAction.UPLOAD_PHOTO` is sent strictly during image generation/editing when the model outputs `<GENERATE_IMAGE>`; `ChatAction.UPLOAD_VIDEO` is sent strictly during video generation/editing when the model outputs `<GENERATE_VIDEO>`. The active action is refreshed every 4 seconds while the generation call runs and cancelled immediately when it finishes or fails.
6. **Telegram HTML Markdown**: The effective system prompt enforces Telegram HTML markdown restricted strictly to `b`, `i`, `u`, `s`, `a`, `code`, and `blockquote`, while prohibiting other tags and LaTeX. It also instructs the model never to send the same or nearly identical message twice in a row. This is enforced in code as well: every text dispatch (conversational replies, scheduled replies, spontaneous messages, error fallbacks) is checked against the bot's own previous group message, and a reply whose normalized text is identical or at least 90% similar is suppressed instead of sent. Message dispatches render with `ParseMode.HTML` with automatic fallback to plain text if malformed tags occur.
7. **Debug Capture & Streaming**: Raw LLM request/response payloads, all incoming Telegram group messages (with sender, IDs, media type, and content), and all outgoing Telegram group dispatches (replies, photos, videos, polls, reactions) are **always** captured into the in-memory debug log (`DebugLog` in `debuglog.py`, owned by `StateManager` as the non-persisted `debug_log` attribute; entries are timestamped and carry the same `[DEBUG ...]` banners as stdout). The `debug` state setting (toggled via `/debug [on|off]`) only gates the additional stdout streaming. The log is capped at 1,000,000 bytes by dropping oldest whole lines; capping is lazy, running at flow ends (after evaluation, scheduled/spontaneous dispatch, curation, embedding refresh) and before download, never per line. `/debuglog` (admin, private chat) downloads it as `pletykas-debuglog.txt`.
8. **Provider-Independent Web Tools**: Every model on every transport can search the web and read pages via protocol tags: `<WEB_SEARCH:query>` (executed against DuckDuckGo's HTML endpoint) and `<FETCH_URL:url>` (readable page text, capped at 8,000 characters and 256 KiB raw download; `<FETCH_URL:url full>` skips the character cap while keeping the byte cap). Truncated results end with an explicit `[Truncated: ...]` marker so the model knows content was cut off. The LLM client executes the tags in exactly one follow-up tool round (capped at 3 searches and 2 fetches per turn), feeds a `[Web Tool Results]` block back, and strips any leftover tool tags from the final reply. Web-tool failures degrade inside the follow-up to "No results found" / `Could not fetch <url>: <reason>` (HTTP status, timeout/runtime exception, unsupported content type, or empty extraction) — never an exception or user-visible error in normal conversation. In scheduled watch mode, page fetch failures are surfaced deterministically to the callback, which notifies the group with the reason and keeps the schedule active. No search-related state settings or admin commands exist.
9. **Two-Tier Memory**: Permanent knowledge lives in a hot store (`pletykas-memory.json`) and a cold deep store (`pletykas-deepmemory.json`, identical schema). Curation demotes hot facts older than `deep_archive_days` (state key, default `3`, adjustable via `/archive_age`; `0` disables age-based archiving) and moves entries between tiers on LLM request. Deep entries are auto-retrieved by embedding similarity over an OpenAI-compatible `/embeddings` route (default model `google/gemini-embedding-2`, OpenRouter-ready via `MODEL_EMBED_*`), backed by a hash-keyed sidecar vector cache; any embedding failure degrades to no injection (never blocks evaluation). Vision is excluded: incoming photos bypass deep recall in v1.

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
├── llm.py                      # Multi-model client: Google GenAI + OpenAI-compatible endpoints, OpenRouter Video API, tag parsing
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
    ├── test_live_page_qa.py    # Opt-in live page-reading QA test (RUN_LIVE_TESTS=1)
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
  "video_duration": 6,
  "video_ratio": "16:9",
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
- `video_duration` / `video_ratio`: Persisted default video output settings used when the model omits `Duration:`/`Ratio:` (an omitted `Duration:` always uses the stored default, even with a supplied local reference video; a supplied local reference video's aspect ratio takes precedence for `Ratio:`): whole seconds 4-30 (default `6`) and aspect ratio `16:9`, `9:16`, `1:1`, `4:3`, `3:4`, or `21:9` (default `16:9`). Adjusted via `/video_duration [4-30]` and `/video_ratio [ratio]`; read at evaluation/request time so changes apply without restart. Invalid legacy values fall back to defaults.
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
- JSON array of active one-shot reminders and periodic scheduled tasks. Loaded on bot startup and resumed in `JobQueue`. Entries may add `mode: "watch"` for conditional periodic checks: each run calls the model with watch-mode instructions, lets it use the existing web tool round (`<FETCH_URL>` / `<WEB_SEARCH>`) to evaluate the natural-language task description, stays silent and reschedules when the model returns `<NO_REPLY>`, sends a failure notice to the group with the HTTP/runtime error reason and keeps the schedule when a requested page fetch fails, and removes the entry only after a successful condition-met notification.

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
- Video generation/editing uses the OpenRouter Video API (`POST /videos` submit, `GET polling_url` poll until terminal status, authenticated download from `unsigned_urls` or `/videos/{id}/content`). Defaults: `MODEL_VIDEO_NAME=meta/muse-video-2`, `MODEL_VIDEO_API_BASE=https://openrouter.ai/api/v1` (primary key fallback via `MODEL_VIDEO_API_KEY`); duration (4-30) and aspect ratio default to the persisted state settings `video_duration` (6) and `video_ratio` (16:9); `resolution=720p`. The requesting Telegram user ID is sent as both `safety_identifier` and `user`. Local reference images become JPEG data URLs; local reference videos/audio are normalized with `ffmpeg` (`normalize_video_for_meta`: 24 fps, ratio-matched output size, 4-30 s, H.264/AAC MP4 preserving source audio with audio/video stream start times aligned to 0; `normalize_audio_for_meta`: MP3) before becoming data URLs. If a local reference video has an audio track, the client appends `Keep @VideoN's original audio unchanged.` to the submitted prompt (N = its 1-based `Reference Videos` index); audio-less videos get no line. When a local reference video is present, its rotation-aware display aspect ratio (mapped to the nearest supported ratio) overrides the model-requested `Ratio:` and stored default for the API `aspect_ratio` and reference-video normalization. When `Duration:` is omitted, the stored `video_duration` default is used even when a local reference video is present; an explicit `Duration:` wins. `https://` reference URLs pass through; only endpoints on the configured video API origin under `/videos/` are polled/downloaded; data/signed URLs are redacted from debug logs.
- OpenRouter App Attribution: every request to an `openrouter.ai` API base (chat, embeddings, images, video submit/poll/download) carries the app-identification headers `HTTP-Referer: https://github.com/nonoo/pletykas-telegram-bot/` and `X-OpenRouter-Title: Pletykas` (constants in `llm.py`, `_openrouter_app_headers`); non-OpenRouter bases never receive them. No config settings exist for this.

### Special Protocol Tags
- `<NO_REPLY>`: The model decides to stay silent. Honored wherever the token appears in the response (e.g. next to the mandatory `<IMAGE_DESCRIPTION>` block on photo turns), not only as an exact whole-response match.
- `<REACTION:emoji>` or `<REACTION:emoji:message_id>`: Dispatches Telegram reaction to the trigger message or target message ID.
- `<GENERATE_IMAGE>`:
  ```text
  <GENERATE_IMAGE>
  Prompt: <English visual prompt>
  Caption: <In-character message>
  Status: <Short in-character progress message>
  Source: <message ID | reply | new>
  Mode: <generate | modify>
  </GENERATE_IMAGE>
  ```
  `Status:` is sent to Telegram as a text reply to the trigger before generation begins so users see that work has started (localized fallback if absent; logged as `Generation Status` and recorded in histories). The prompt also forbids writing the transcript's own media annotations, and a reply that imitates the `[Generated Image: <prompt>] <caption>` history note is accepted as a real generation request (surrounding text becomes the photo caption) instead of being posted as text.
  Source resolution: only the photo uploaded in the current turn is attached automatically. Earlier photos (including the bot's own generated images) are requested by the model via `<FETCH_IMAGE:message_id>` when it decides it needs to see them; there are no burst/keyword attachment heuristics. `Mode: modify` (also accepts `edit`/`change` drift) with an explicit numeric `Source:` message ID loads that stored photo; `Source: reply` resolves to the replied-to photo chain (or the photo attached to the trigger) and falls back to the current-turn photo only when no explicit source resolves. If a modification has no resolvable source image, the bot never downgrades to a fresh generation: it logs a warning and reports the error in chat. Image generation failures (missing source, safety blocks, or unexpected provider errors) are always reported in chat rather than silently dropped; unexpected errors include a sanitized, truncated provider/runtime detail. A replied-to photo is downloaded at ingestion into a small in-memory LRU (`REPLY_PHOTO_CACHE_SIZE`, 8 entries), so both a model `<FETCH_IMAGE:...>` request and an edit still resolve after the photo falls out of the 20-message history. Transcript reply targets are rendered as `(replying to <name>, message ID: <id>)` so the model can set `Source:` precisely. Prompt rules require `Mode: modify` only when the user asks to edit an existing image, and `Mode: generate` + `Source: new` for new images or rewrite-prompt/regenerate requests even when earlier images exist.
- `<GENERATE_VIDEO>`:
  ```text
  <GENERATE_VIDEO>
  Prompt: <English video prompt or edit instruction; reference assets as @Image1, @Video1, @Audio1>
  Caption: <In-character message>
  Status: <Short in-character progress message>
  Source: <message ID | reply | new>
  Mode: <generate | modify>
  Duration: <optional whole seconds 4-30; when omitted, uses the stored video_duration setting (default 6), even when a local reference video is supplied>
  Ratio: <optional 16:9 | 9:16 | 1:1 | 4:3 | 3:4 | 21:9; defaults to the stored video_ratio setting (default 16:9); vertical/portrait/függőleges/álló maps to 9:16 and horizontal/landscape/vízszintes/fekvő maps to 16:9, enforced from trigger text if the model omits or misreads it; ignored when a local reference video is supplied because its display aspect ratio wins>
  Reference Images: <optional comma-separated message IDs, 'reply', or https URLs>
  Reference Videos: <optional comma-separated message IDs, 'reply', or https URLs>
  Reference Audios: <optional comma-separated message IDs, 'reply', or https URLs>
  </GENERATE_VIDEO>
  ```
  Mirrors image handling: the primary model can emit the block from normal chat, including photo vision turns (animating the attached image with `Reference Images: reply`); a reply imitating the `[Generated Video: <prompt>] <caption>` history annotation is accepted as a fresh generation request. `Status:` is sent to Telegram as a text reply to the trigger immediately before generation begins (localized fallback if absent; logged as `Generation Status` and recorded in histories). `Source` supports explicit numeric message IDs, `reply` (trigger media or replied-to chain), and `new`; if the model emits `reply` for a plain-text trigger that is not an actual Telegram reply, video/audio `reply` tokens fall back to the newest matching media in chat history; `Mode: modify` requires a resolvable video input (an image-only modify such as photo-to-video model drift is rerouted to `task: generate` with a warning, while a missing source logs a warning and reports the error in chat instead of silently generating fresh); image-only modify actions do not block photo animation. Out-of-range model durations clamp to the 4-30 bounds (e.g. 3 → 4). When `Duration:` is omitted, the stored `video_duration` default is used even when a reference video is resolved; an explicit `Duration:` always wins. `Reference Images`/`Reference Videos`/`Reference Audios` resolve stored history entries, replied-to/evicted media metadata (Telegram `file_id` downloaded on demand, plus an in-memory bytes LRU for generated/recent media), or public `https://` URLs; references are numbered in request order (@Image1, @Video1, @Audio1) matching `input_references`. Telegram videos/video notes/voice/audio messages store `media_type` (`video`/`audio`), `media_file_id`, and `media_file_size`; video/audio documents (e.g. `.webm`, `.mp4`, `.mov`, `.mkv`, `.mp3`, `.ogg`) are classified by MIME type or extension into the same `media_type`/file fields and labeled `[Video: filename]`/`[Audio: filename]` instead of placeholder documents, with replied-to media documents cached like native AV; generated videos are recorded as `media_type: "video"` with `[Generated Video: ...]` text and dispatched via `send_video` (HTML caption with plain fallback). The standard Telegram Bot API `getFile`/download limit is 20 MB: oversized local video/audio references are rejected before download (or from the Telegram error), recorded in the debug log as a `VIDEO RESOLUTION FAILURE`, and reported in chat with guidance to send a shorter/compressed clip or an `https://` URL. Provider policy blocks normalize to `VideoSafetyBlockedError` and produce an in-character reply. Missing-source errors, safety blocks, and unexpected generation failures are always reported in chat regardless of trigger type (unexpected failures include a sanitized, truncated provider/runtime detail).
- `<IMAGE_DESCRIPTION>`: Generated by the multimodal primary model when processing incoming photos; stored into history to give subsequent turns context. The block is internal metadata: it must be English, exactly once, and never translated or repeated. Extraction tolerates model drift (tag case, whitespace, missing closing tag, drifted `<IMAGE:…>`/`<IMAGE>…</IMAGE>` tag names), so a malformed block can never survive as reply text.
- `<WEB_SEARCH:query>`: Requests a web search. Executed by the bot against `html.duckduckgo.com` (never by the model provider); up to 3 per turn, results injected as a `[Web Tool Results]` block in one follow-up round.
- `<FETCH_URL:url>` / `<FETCH_URL:url full>`: Requests the readable text of an `http(s)` page (e.g. a weather page found via search). Up to 2 fetches per turn; only `text/html` / `text/*` responses under the 256 KiB byte cap are accepted. Failed fetches return an empty result with an `.error` reason (HTTP status such as `HTTP 404`, timeout/runtime exception, unsupported content type, invalid scheme, or empty extraction), and tool results render it as `Could not fetch <url>: <reason>.` Default results are capped at 8,000 chars; the `full` flag skips the char cap (still bounded by the byte cap). Truncated results include a `[Truncated: ...]` marker identifying char-cap truncation (with the full-request hint) and/or byte-cap truncation.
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
  Mode: <optional; 'watch' for a conditional check that stays silent until its condition is met, then notifies once and auto-deletes>
  Description: <Comprehensive instruction detailing what to say or check periodically; for watch mode include URL/question/condition and notification instructions>
  </SCHEDULE:periodic>
  ```
  With `Mode: watch`, each interval invokes the model in watch mode. The model can request pages with `<FETCH_URL:...>` / `<WEB_SEARCH:...>` during the existing one-round web tool flow, then either write a notification (bot sends it and removes the schedule) or output `<NO_REPLY>` (bot sends nothing and reschedules). A fetch failure is surfaced deterministically by `ScheduledReplyResult.fetch_failure` with the HTTP/runtime reason; the callback sends a group failure notice and keeps/reschedules the watch. An unclear page result prompts silence; if a condition-met notification cannot be delivered, the schedule stays for retry. Ordinary periodic schedules omit `Mode` and keep current always-message behavior. Semantic evaluation uses natural-language `Description`; no exact target phrase is required.
- `<SCHEDULE:reschedule:id>`: Moves, postpones, or updates an active scheduled timer without canceling it:
  ```text
  <SCHEDULE:reschedule:sched_...>
  Time: <new execution time: ISO datetime, HH:MM, or relative offset>
  Description: <optional replacement description; omit to keep the existing one>
  [Interval: <optional new periodic recurrence interval>]
  [Mode: <optional; 'watch' to turn the periodic task into a conditional watch>]
  </SCHEDULE:reschedule:sched_...>
  ```
  Updates `target_time` (for periodic schedules, advances past-now values by the interval), optional description/interval/mode, and reschedules the JobQueue job under the same ID. Trigger text asking to move/postpone/reschedule an existing reminder maps here; the prompt forbids implementing moves as cancel-only.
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

### Explicit Media Request Guard
For direct triggers that explicitly ask to generate or edit a video or image (`_detect_requested_media_kind`), the handler requires a matching `<GENERATE_VIDEO>` or `<GENERATE_IMAGE>` spec. If the model returns only plain text (e.g. a fake "one moment" acknowledgement) or the wrong media kind, the handler retries the evaluation once with a `[Correction Required]` instruction appended to the prompt. If the block is still missing, it logs a `GENERATION FAILURE` debug entry and replies in chat with a localized failure notice instead of posting the fake progress text. Actual provider, polling, download, safety-block, and Telegram-send failures from image/video actions are always reported in chat.

### Dispatch Sanitization Invariant
Every outgoing group text passes through `sanitize_reply_text()` (`llm.py`) immediately before dispatch, which strips leftover protocol markup (`<NO_REPLY>` and retry tokens, `<IMAGE_DESCRIPTION>`, drifted `<IMAGE:...>`/`<IMAGE>...</IMAGE>` description tags, `<GENERATE_IMAGE>`, `<GENERATE_VIDEO>`, `<REACTION:...>`, `<SCHEDULE:...>`, `<WEB_SEARCH:...>`, `<FETCH_URL:...>`, `<FETCH_IMAGE:...>`) and model-native tool-call markup (DeepSeek "DSML" tokens such as `<｜｜DSML｜｜tool_calls>...</｜｜｜｜/｜｜DSML｜｜tool_calls>` and stray `<｜...｜invoke>`/`<｜...｜parameter>` tokens; the bot exposes no tools to the model, so such blocks are generation artifacts) and reduces transcript media annotations (`[Generated Image: ...]`, `[Generated Video: ...]`, `[Photo: ...]`, `[Video ...]`, `[Poll: ...]`, `[Voice message ...]`) to their text. `<POLL>`/`<FORGET>` blocks are excluded because they are extracted into actions later in the dispatch pipeline. A reply whose sanitized text is empty is not sent at all: raw protocol tags must never reach the group as visible text.

### Protocol Keyword Invariant
All protocol tags (`<GENERATE_IMAGE>`, `<GENERATE_VIDEO>`, `<SCHEDULE:...>`, `<POLL>`, `<FORGET>`, etc.) and their inner field keywords (`Prompt:`, `Caption:`, `Status:`, `Source:`, `Mode:`, `Duration:`, `Ratio:`, `Reference Images:`, `Reference Videos:`, `Reference Audios:`, `Time:`, `Interval:`, `Start:`, `Description:`, `Question:`, `Options:`, `Facts to Discard:`, `Facts to Update:`, `Dynamics to Discard:`, `Jokes to Discard:`, `Topic:`, `Content:`) MUST strictly remain in English verbatim, regardless of the conversation language. The model is strictly instructed never to translate field keywords.
---

## 5. Testing & Verification

All automated tests use standard `pytest`:
```bash
.venv/bin/pytest -v
```

Testing guidelines:
- Mocks should avoid network I/O.
- Live API/page acceptance tests are opt-in via `RUN_LIVE_TESTS=1` after sourcing `config.inc.sh` (e.g. `RUN_LIVE_TESTS=1 .venv/bin/pytest -v tests/test_live_page_qa.py`); they must be skipped in the default suite.
- Telegram `Update` and `Message` mocks must specify valid attributes (e.g., `migrate_to_chat_id=None`, `date=None`).
- When testing `LLMClient._call_genai`, ensure `params.model_api_base = ""` and a supported model name is set.

---

## 6. Git & Workflow Policy
- **Git Commits**: Do git commits ONLY with explicit user approval. Never auto-commit or commit proactively without the user asking or confirming.
