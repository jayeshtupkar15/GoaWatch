"""Thin LLM wrapper: structured JSON output, retries on overload, model fallback.

Provider: Gemini (google-genai). Models come from LLM_MODEL in .env (comma-separated,
tried in order); default = fast flash-lite first, full flash as fallback.
Every call is recorded (model, seconds, tokens) so Phase 5 can report time and cost per case.
"""
import os
import time

from dotenv import load_dotenv

from rag.db import ROOT

load_dotenv(ROOT / '.env')
MODELS = [m.strip() for m in os.getenv('LLM_MODEL', 'gemini-3.5-flash-lite,gemini-3.5-flash').split(',')
          if m.strip()]
_RETRYABLE = ('503', '429', 'UNAVAILABLE', 'RESOURCE_EXHAUSTED', 'DEADLINE', 'timed out')
_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai
        key = os.getenv('LLM_API_KEY', '').strip()
        if not key:
            raise RuntimeError('LLM_API_KEY is missing in .env')
        _client = genai.Client(api_key=key)
    return _client


def generate(prompt, schema, step, system=None, temperature=0.2, retries=3, models=None):
    """Return (parsed pydantic object, usage record). Raises RuntimeError if every model fails.
    `models` overrides LLM_MODEL (the eval judge uses a different, larger model)."""
    last = None
    models = models or MODELS
    for model in models:
        for attempt in range(retries):
            t = time.time()
            try:
                cfg = {'response_mime_type': 'application/json', 'response_schema': schema,
                       'temperature': temperature}
                if system:
                    cfg['system_instruction'] = system
                r = _get_client().models.generate_content(model=model, contents=prompt, config=cfg)
                parsed = r.parsed if r.parsed is not None else schema.model_validate_json(r.text)
                u = r.usage_metadata
                return parsed, {'step': step, 'model': model, 'seconds': round(time.time() - t, 2),
                                'in_tokens': getattr(u, 'prompt_token_count', None),
                                'out_tokens': getattr(u, 'candidates_token_count', None)}
            except Exception as e:  # noqa: BLE001 — provider errors vary; we retry or fall back
                last = e
                if any(s in str(e) for s in _RETRYABLE):
                    time.sleep(3 * (attempt + 1))
                    continue
                break
    raise RuntimeError(f'LLM failed on {models}: {str(last)[:300]}')
