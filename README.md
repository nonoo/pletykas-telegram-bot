# Pletykas Telegram Bot

<p align="center">
  <img src="logo.png" alt="Pletykas Telegram Bot" width="250">
</p>

An autonomous, multi-modal Telegram group chatbot designed to seamlessly integrate into group discussions as a witty, observant, and subtly gossipy participant.

## Key Features

- **Single Group Restriction**: Locks exclusively to an authorized `GROUP_CHAT_ID`. If added to unauthorized chats, it logs an alert and leaves automatically.
- **Strict Private Admin Interface**: Administrative slash commands are only accepted in private chats with authorized `ADMIN_USERIDS`.
- **Pure LLM Autonomy**: Decides dynamically whether to reply, react with an emoji, request image/video generation/editing, or remain silent (`<NO_REPLY>`).
- **No Consecutive Duplicates**: A text reply that repeats the bot's own previous group message (identical or at least 90% similar after normalization) is suppressed before dispatch, for conversational, scheduled, and spontaneous messages alike.
- **Debounced Cooldown Timer**: Rapid consecutive messages reset a debounce timer (`cooldown_sec`), batching human chatter into a cohesive context before model evaluation.
- **Multimodal Image Support**: Ingests photos directly, generates visual descriptions, and supports text-to-image and image-to-image editing using `<GENERATE_IMAGE>`.
- **Video Generation & Editing**: Supports text-to-video and video editing (`<GENERATE_VIDEO>`) through the OpenRouter Video API, defaulting to `meta/muse-video-2` with 6-second 16:9 output (stored defaults adjustable via `/video_duration` and `/video_ratio`, and overridable per request via `Duration:` and `Ratio:`; an omitted `Duration:` always uses the stored default even when a reference video is supplied, while natural-language orientation requests such as vertical/portrait/tall or horizontal/landscape/wide map to 9:16 or 16:9 even if the model omits or misreads `Ratio:`); reference images, videos, and audio/voice clips can be attached from replies or stored message IDs (`Reference Images:`, `Reference Videos:`, `Reference Audios:`); video/audio files sent as Telegram documents (for example `.webm`) are recognized as media references just like native videos/audio; when a local reference video is attached, its display aspect ratio overrides the requested/stored output ratio, while an omitted `Duration:` still uses the stored default length, with the requesting Telegram user ID sent as `safety_identifier`.
- **Generation Progress Notices**: Before starting an image or video generation/edit, the bot posts a short in-character `Status:` message (from the model, with a localized fallback) as a reply to the trigger so the group sees that work has started; the final image/video still carries its own caption. Plain-text progress replies never start generation: if the model omits the `<GENERATE_IMAGE>`/`<GENERATE_VIDEO>` block for an explicit request, the bot retries once and otherwise reports the generation failure in chat; provider, safety, download, and send failures are always reported.
- **Dynamic Memory Management**: Automatically distills facts, group dynamics, and inside jokes every 20 messages into `pletykas-memory.json` with rolling `.bak` backups.
- **Two-Tier Memory**: Aging facts are demoted to a deep store (`pletykas-deepmemory.json`); relevant deep entries are recalled automatically by embedding similarity and injected into the prompt only when they clear the relevance threshold.
- **Quiet Hours & Chat Revival**: Optional sleep schedule (`/sleep`) and unprompted conversational revival with polls or banter (`/spontaneous`).
- **Web Search & Page Fetch Tools**: Any model can search the web (`<WEB_SEARCH:query>`, executed against DuckDuckGo) and read pages (`<FETCH_URL:url>`); the bot runs the tags and feeds the results back in one follow-up round — provider-independent, with no search settings. Page fetches return up to 8,000 characters of extracted text from at most 256 KiB of the response, append an explicit `[Truncated: ...]` marker when either cap is hit, and accept `<FETCH_URL:url full>` to skip the character cap (the 256 KiB download cap still applies). Failed fetches report a reason (HTTP status, timeout/runtime exception, unsupported content type, or empty extraction) in the tool result. Limits: up to 3 searches and 2 fetches per turn.
- **Autonomous Scheduled Replies & Reminders**: The LLM can autonomously schedule one-shot or periodic reminders/checks (`<SCHEDULE:oneshot>`, `<SCHEDULE:periodic>`), and move/postpone or update an active one (`<SCHEDULE:reschedule:id>`) without canceling it. Periodic schedules can use `Mode: watch` for conditional page/context checks: when the timer fires, the model can request page content with `<FETCH_URL:...>`, evaluate the task description's natural-language question against the page, stay silent with `<NO_REPLY>` when it is not met, and otherwise notify the group; the schedule is removed after the notification is delivered. If a requested page fetch fails (HTTP or runtime error), the group is notified with the error reason and the schedule stays active for retry. Timers persist across restarts in `pletykas-sched.json` and are viewable/cancellable via `/scheduled`.
- **Always-On Debug Log**: Raw LLM requests/responses and every incoming/outgoing group message are always captured into an in-memory log with timestamped `[DEBUG ...]` banners, capped at 1 MB by dropping the oldest lines. `/debug [on|off]` only adds stdout streaming; `/debuglog` downloads the log as `pletykas-debuglog.txt`.

---

## Architecture & Models

- **Primary Conversational & Vision Model** (`MODEL_NAME`): Default `deepseek-flash` (or Google Gemini/Gemma models). Handles both text conversation and incoming photo interpretation, so it must support multimodal input when photos are used.
- **Image Generation Model** (`MODEL_IMAGE_NAME`, `MODEL_IMAGE_SIZE`): Default `gemini-3.1-flash-lite-image` (or OpenAI DALL-E / compatible image endpoints), default size `1K`.
- **Video Generation Model** (`MODEL_VIDEO_NAME`): Defaults to `meta/muse-video-2` through the OpenRouter Video API (`MODEL_VIDEO_API_BASE=https://openrouter.ai/api/v1`), 720p; `MODEL_VIDEO_API_KEY` falls back to `MODEL_API_KEY`. Default duration and aspect ratio are persisted state settings (`video_duration=6` seconds, `video_ratio=16:9`), adjustable at runtime via `/video_duration` and `/video_ratio`. Requests submit, poll, and download asynchronously. Local video/audio references are normalized with `ffmpeg` to 24 fps 720p-class H.264/AAC MP4 (preserving the source audio track) and MP3 before submission; reference videos that contain audio get `Keep @VideoN's original audio unchanged.` appended automatically to the prompt, while silent videos do not. If a local reference video is supplied, its rotation-aware display aspect ratio overrides the model-requested/stored output ratio and is used to normalize the reference and set the API aspect ratio; when `Duration:` is omitted, its probed length (rounded and clamped to 4-30 seconds) sets the API duration. The standard Telegram Bot API only allows bots to download files up to 20 MB; larger local video/audio references cannot be fetched, and the bot reports this in chat and suggests sending a shorter/compressed clip or an `https://` URL instead.
- **Embedding Model** (`MODEL_EMBED_NAME`): OpenAI-compatible `/embeddings` route for deep-memory recall, default `google/gemini-embedding-2`. Falls back to the primary key/base unless `MODEL_EMBED_*` is set. Changing the model, `MODEL_EMBED_DIM`, or the effective base invalidates the sidecar vector cache, which is re-embedded automatically on startup.
- **OpenRouter App Attribution**: Requests to `openrouter.ai` API bases (chat, vision, embeddings, images, video) carry `HTTP-Referer: https://github.com/nonoo/pletykas-telegram-bot/` and `X-OpenRouter-Title: Pletykas` headers, so usage appears under the app's name in OpenRouter logs and rankings. Non-OpenRouter endpoints never receive them; no settings.

---

## Quick Start

### 1. Configuration

Copy the example configuration file:
```bash
cp config.inc.sh-example config.inc.sh
```

Edit `config.inc.sh` with your credentials:
```bash
BOT_TOKEN="123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ"
GROUP_CHAT_ID="-1001234567890"
ADMIN_USERIDS="12345678,98765432"

MODEL_NAME="deepseek-flash"
MODEL_API_KEY="your-deepseek-or-llm-api-key"
MODEL_API_BASE="https://api.deepseek.com"
MODEL_THINKING_LEVEL="" # Empty instructs model not to think (default); or minimal, low, medium, high, budget

MODEL_IMAGE_NAME="gemini-3.1-flash-lite-image"
MODEL_IMAGE_API_KEY="your-gemini-api-key"
MODEL_IMAGE_API_BASE=""
MODEL_IMAGE_SIZE="1K"
MODEL_IMAGE_THINKING_LEVEL=""

MODEL_VIDEO_NAME="meta/muse-video-2" # OpenRouter Video API model (requires ffmpeg for local media refs)
MODEL_VIDEO_API_KEY="" # Empty falls back to MODEL_API_KEY (OpenRouter key for the default base)
MODEL_VIDEO_API_BASE="https://openrouter.ai/api/v1"

MODEL_EMBED_NAME="google/gemini-embedding-2" # Deep-memory recall embeddings
MODEL_EMBED_API_KEY="" # Empty falls back to MODEL_API_KEY
MODEL_EMBED_API_BASE="" # Empty falls back to MODEL_API_BASE
```

> Deep-memory recall requires the embedding provider to expose an OpenAI-compatible `/embeddings` endpoint (e.g. OpenRouter, or Google's OpenAI-compat layer at `https://generativelanguage.googleapis.com/v1beta/openai` with `MODEL_EMBED_NAME="gemini-embedding-2"`).

### 2. Run Locally

Execute `run.sh` to initialize the virtual environment, install dependencies, and start the bot:
```bash
./run.sh
```

> Video/audio references require `ffmpeg` (and `ffprobe`) on the host; the container image installs it automatically.

### 3. Containerized Deployment

Build and run using Podman or Docker:
```bash
./01-buildah-image.sh
podman run -d --name pletykas-telegram-bot --env-file config.inc.sh pletykas-telegram-bot:latest
```

> The container image builds from `python:3.15-slim`.

---

## Scheduled Page Watches

Ask the bot in natural language; no exact target phrase is required. Example:

> Pletykas, check https://www.gerecse50.hu/gerecse-50 every day at noon and send a message to the group if this year's tour date is available; otherwise stay silent.

The model creates a periodic schedule with `Mode: watch`. When the schedule fires:

| Result | Behavior |
| :--- | :--- |
| Condition not met, or page unclear | No group message; schedule stays active and is rescheduled |
| Page fetch fails (HTTP error, timeout, unsupported content type, exception, or no readable text) | Group is notified with the failure reason; schedule stays active and retries at the next interval |
| Condition met | Group notification is sent; schedule is automatically deleted |
| Notification delivery fails | Schedule stays active and retries at the next interval |

Watch schedules persist in `pletykas-sched.json`, respect quiet hours, and can be viewed/cancelled in a private admin chat with `/scheduled` and `/scheduled cancel <id>`.

---

## Administrative Commands (Private Chat Only)

| Command | Arguments | Description |
| :--- | :--- | :--- |
| `/start`, `/help` | — | Displays formatted command overview |
| `/status` | — | Shows active parameters, uncurated message stats, and model settings |
| `/talkativeness` | `[1-10]` | Views or adjusts autonomous conversation entry frequency |
| `/cooldown` | `[sec]` | Views or adjusts debounce delay (in seconds; 0 disables) |
| `/video_duration` | `[4-30]` | Views or adjusts the default video length in seconds (default: `6`) |
| `/video_ratio` | `[ratio]` | Views or adjusts the default video aspect ratio (`16:9`, `9:16`, `1:1`, `4:3`, `3:4`, `21:9`; default: `16:9`) |
| `/nicknames` | `[nick1, nick2...]` | Views, sets, or clears comma-separated direct trigger nicknames |
| `/language` | `[lang]` | Views or updates active conversation language (e.g. `English`, `Hungarian`) |
| `/timezone` | `[tz]` | Views or sets the IANA timezone (e.g. `Europe/Budapest`) |
| `/sleep` | `[on\|off] [start] [end]` | Configures quiet hours (e.g. `/sleep on 23:00 07:00`) |
| `/spontaneous` | `[on\|off\|now]` | Enables, disables, or views periodic spontaneous messages |
| `/spontaneous_interval` | `[min] [max]` | Views or adjusts the random timer interval in hours (default: `2 4`) |
| `/spontaneous_now` | — | Instantly generates and dispatches a spontaneous message or poll to the group |
| `/scheduled` | `[list\|cancel <id>]` | Views active scheduled reminders or cancels a specific timer by ID |
| `/prompt` | `[load\|reset]` | Uploads system prompt file as-is, expects a text file upload to replace prompt, or resets to default |
| `/debug` | `[on\|off]` | Toggles additional debug streaming to stdout (capture into the in-memory debug log is always on) |
| `/debuglog` | — | Downloads the in-memory debug log as a .txt file (captured always, capped at 1 MB) |
| `/memories` | `[load]` | Uploads memories JSON file as-is, or enters waiting mode to validate and load an uploaded JSON file |
| `/deepmemories` | `[load]` | Uploads deep memories JSON file as-is, or enters waiting mode to validate and load an uploaded JSON file |
| `/archive_age` | `[days]` | Views or adjusts the age in days after which hot facts are archived to deep memory (default: `3`; `0` disables) |
| `/cancel` | — | Aborts a pending memories, deep memories, or prompt file upload |
| `/curate` | — | Manually triggers immediate LLM reflection and consolidation |

---

## Testing

Run the automated test suite with pytest:
```bash
.venv/bin/pytest -v
```
All unit, integration, and smoke tests will execute against local mocks without requiring live API keys. The live page QA test is opt-in:

```bash
source config.inc.sh
RUN_LIVE_TESTS=1 .venv/bin/pytest -v tests/test_live_page_qa.py
```

## Contributors

- Norbert Varga [nonoo@nonoo.hu](mailto:nonoo@nonoo.hu)

## Donations

If you find this bot useful then [buy me a beer](https://paypal.me/ha2non). :)

## License

[MIT](LICENSE)
