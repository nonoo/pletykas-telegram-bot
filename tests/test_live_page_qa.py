"""Opt-in live acceptance test for page reading through the real bot pipeline.

Run with model credentials in the environment:
    source config.inc.sh
    RUN_LIVE_TESTS=1 .venv/bin/pytest -v tests/test_live_page_qa.py
"""

from datetime import datetime
from pathlib import Path
import os
import re
from unittest.mock import patch

import pytest

import llm as llm_module
from llm import LLMClient
from params import Params
from state import StateManager

PAGE_URL = "https://www.gerecse50.hu/gerecse-50"
RUN_LIVE_TESTS = os.environ.get("RUN_LIVE_TESTS") == "1"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_yes_no(answer: str):
    match = re.search(r"\b(yes|no)\b", answer or "", re.IGNORECASE)
    return match.group(1).lower() if match else None


@pytest.mark.skipif(
    not RUN_LIVE_TESTS,
    reason="Opt-in live test; set RUN_LIVE_TESTS=1 and provide model credentials",
)
@pytest.mark.asyncio
async def test_bot_answers_gerecse50_page_questions(tmp_path):
    params = Params()
    params.parse([])
    if not params.model_name or not params.model_api_key:
        pytest.skip("Live model configuration is required (MODEL_NAME / MODEL_API_KEY)")

    state = StateManager(
        str(tmp_path / "state.json"),
        group_chat_id=-1001234567890,
        sysprompt_file_path=str(REPO_ROOT / "pletykas-sysprompt.txt"),
    )
    state.load()
    client = LLMClient(params, state)

    fetched = []
    real_fetch_url = llm_module.fetch_url

    async def tracking_fetch_url(session, url, max_chars=8000):
        text = await real_fetch_url(session, url, max_chars=max_chars)
        fetched.append((url, text))
        return text

    current_year = datetime.now().year
    questions = {
        "date": (
            f"Is the current year's ({current_year}) Gerecse 50 tour date available on this page? "
            "Answer in English. Start with Yes or No, then explain briefly."
        ),
        "signup": (
            f"Is signing up (registration / nevezés) for the current year's ({current_year}) "
            "Gerecse 50 tour available according to this page? "
            "Answer in English. Start with Yes or No, then explain briefly."
        ),
    }
    answers = {}

    try:
        with patch.object(llm_module, "fetch_url", side_effect=tracking_fetch_url):
            for key, question in questions.items():
                text, reaction, media_spec, schedule_spec = await client.evaluate_and_reply(
                    system_prompt=state.get_effective_system_prompt(),
                    memory_context="",
                    transcript=f"Alice: Check {PAGE_URL} and answer in English: {question}",
                    bot_username="pletykas_bot",
                    is_direct_trigger=True,
                    talkativeness=5,
                )
                assert text, f"Bot returned no answer for {key}: {text!r} ({reaction!r}, {media_spec!r}, {schedule_spec!r})"
                answers[key] = text
    finally:
        await client.close()

    page_fetches = [text for url, text in fetched if url == PAGE_URL]
    assert page_fetches, f"Bot never fetched {PAGE_URL}; fetched: {[url for url, _ in fetched]}"
    page_text = page_fetches[-1]
    assert page_text, "Could not fetch the Gerecse 50 page"

    start_match = re.search(r"Indulás\s+(\d{4})\.", page_text)
    assert start_match, "Could not find the tour start date on the page"
    event_year = int(start_match.group(1))
    expected_date = event_year == current_year
    expected_signup = expected_date and "online előnevezés" in page_text.casefold()

    assert _parse_yes_no(answers["date"]) == ("yes" if expected_date else "no"), answers["date"]
    assert _parse_yes_no(answers["signup"]) == ("yes" if expected_signup else "no"), answers["signup"]
