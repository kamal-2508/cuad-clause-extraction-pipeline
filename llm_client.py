"""
Thin wrapper around a local Ollama model.

Requires Ollama running locally (https://ollama.com) with a model pulled, e.g.:
    ollama pull llama3.1:8b
    ollama serve   # usually already running as a background service
"""

import json
import logging
import time

import ollama

from config import OLLAMA_MODEL, OLLAMA_HOST, LLM_TEMPERATURE, LLM_MAX_RETRIES

logger = logging.getLogger(__name__)

_client = ollama.Client(host=OLLAMA_HOST)


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Send a prompt to the local model and return the raw text response."""
    last_err = None
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            response = _client.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": LLM_TEMPERATURE},
            )
            return response["message"]["content"]
        except Exception as e:
            last_err = e
            logger.warning(f"LLM call failed (attempt {attempt}/{LLM_MAX_RETRIES}): {e}")
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"LLM call failed after {LLM_MAX_RETRIES} attempts: {last_err}")


def call_llm_json(system_prompt: str, user_prompt: str) -> dict:
    """Call the LLM and parse its response as JSON. Handles cases where the
    model wraps JSON in markdown code fences or adds stray text."""
    raw = call_llm(system_prompt, user_prompt)

    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]

# Try to isolate the first {...} block if there's extra prose/multiple
    # JSON objects around it. Using raw_decode instead of naive brace-finding
    # so we correctly grab just the FIRST object even if the model kept
    # talking and emitted more JSON after it.
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start != -1:
            try:
                obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
                return obj
            except json.JSONDecodeError:
                pass
        logger.error(f"Could not parse LLM response as JSON:\n{raw}")
        return {}