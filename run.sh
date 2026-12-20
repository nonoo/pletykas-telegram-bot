#!/bin/bash

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$DIR"

if [ -f config.inc.sh ]; then
	. config.inc.sh
fi

if [ ! -d ".venv" ]; then
	echo "Creating virtual environment in .venv..."
	python3 -m venv .venv
fi

REQ_HASH_FILE=".venv/.requirements.hash"
CURRENT_HASH=$(sha256sum requirements.txt 2>/dev/null || true)
STORED_HASH=$(cat "$REQ_HASH_FILE" 2>/dev/null || true)

if [ "$CURRENT_HASH" != "$STORED_HASH" ]; then
	echo "Installing/updating dependencies in .venv..."
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt
	echo "$CURRENT_HASH" > "$REQ_HASH_FILE"
fi

BOT_TOKEN="$BOT_TOKEN" \
GROUP_CHAT_ID="$GROUP_CHAT_ID" \
ADMIN_USERIDS="$ADMIN_USERIDS" \
STATE_FILE="${STATE_FILE:-pletykas-state.json}" \
MEMORY_FILE="${MEMORY_FILE:-pletykas-memory.json}" \
DEEPMEMORY_FILE="${DEEPMEMORY_FILE:-pletykas-deepmemory.json}" \
MODEL_NAME="${MODEL_NAME}" \
MODEL_API_KEY="${MODEL_API_KEY}" \
MODEL_API_BASE="${MODEL_API_BASE}" \
MODEL_THINKING_LEVEL="$MODEL_THINKING_LEVEL" \
MODEL_IMAGE_NAME="${MODEL_IMAGE_NAME}" \
MODEL_IMAGE_API_KEY="${MODEL_IMAGE_API_KEY}" \
MODEL_IMAGE_API_BASE="$MODEL_IMAGE_API_BASE" \
MODEL_IMAGE_SIZE="${MODEL_IMAGE_SIZE}" \
MODEL_IMAGE_THINKING_LEVEL="$MODEL_IMAGE_THINKING_LEVEL" \
MODEL_VIDEO_NAME="${MODEL_VIDEO_NAME}" \
MODEL_VIDEO_API_KEY="${MODEL_VIDEO_API_KEY}" \
MODEL_VIDEO_API_BASE="$MODEL_VIDEO_API_BASE" \
MODEL_VIDEO_DURATION="${MODEL_VIDEO_DURATION}" \
MODEL_VIDEO_RATIO="${MODEL_VIDEO_RATIO}" \
MODEL_EMBED_NAME="${MODEL_EMBED_NAME}" \
MODEL_EMBED_API_KEY="${MODEL_EMBED_API_KEY}" \
MODEL_EMBED_API_BASE="${MODEL_EMBED_API_BASE}" \
MODEL_EMBED_DIM="${MODEL_EMBED_DIM}" \
exec .venv/bin/python3 main.py "$@"
