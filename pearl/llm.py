"""PearlLLM: the language model that plans Pearl's chains and tests. The user supplies the provider, model and API key.

    provider "openai"     any OpenAI-compatible chat-completions endpoint (default model gpt-6.1-sol, as in the paper; set
                          base_url for compatible servers)
    provider "anthropic"  the Anthropic Messages API (default model claude-opus-5-5)

Keys are taken from the argument, else from OPENAI_API_KEY / ANTHROPIC_API_KEY. A key is never written to disk by Pearl.
"""
from __future__ import annotations

import os
import threading
import time

# $/token: (input, output[, cached input])
PRICES = {
    "gpt-6.1-sol": (2e-6, 10e-6, 0.1e-6), "gpt-5.2": (1.75e-6, 14e-6), "gpt-5": (1.25e-6, 10e-6), "gpt-5-mini": (0.25e-6, 2e-6),
    "claude-opus-5-5": (4e-6, 20e-6, 0.2e-6), "claude-sonnet-5-5": (2e-6, 10e-6, 0.1e-6), "claude-haiku-5-5": (0.1e-6, 0.5e-6),
    "claude-fable-5-2": (8e-6, 40e-6, 0.2e-6),
}
DEFAULT_MODEL = {"openai": "gpt-6.1-sol", "anthropic": "claude-opus-5-5"}


class PearlLLMError(RuntimeError):
    pass


class PearlLLM:
    def __init__(self, provider="openai", model=None, api_key=None, base_url=None, timeout=400, max_retries=3, effort=None):
        self.provider = provider.lower()
        if self.provider not in DEFAULT_MODEL: raise ValueError(f"provider must be 'openai' or 'anthropic', not {provider!r}")
        self.model = model or DEFAULT_MODEL[self.provider]
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY" if self.provider == "openai" else "ANTHROPIC_API_KEY")
        self.base_url, self.timeout, self.max_retries, self.effort = base_url, timeout, max_retries, effort
        self.usage = {"prompt": 0, "completion": 0, "cached": 0, "calls": 0, "cost_usd": 0.0}
        self._lock = threading.Lock(); self._client = None

    def __repr__(self):
        return f"PearlLLM(provider={self.provider!r}, model={self.model!r}, key={'set' if self.api_key else 'MISSING'})"

    def _get_client(self):
        if self._client is not None: return self._client
        if not self.api_key: raise PearlLLMError(f"no API key for {self.provider}; pass api_key= or set "
                                                 f"{'OPENAI_API_KEY' if self.provider == 'openai' else 'ANTHROPIC_API_KEY'}")
        if self.provider == "openai":
            import openai
            self._client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout, max_retries=1)
        else:
            import anthropic
            kw = dict(api_key=self.api_key, timeout=self.timeout, max_retries=2)
            if self.base_url: kw["base_url"] = self.base_url
            self._client = anthropic.Anthropic(**kw)
        return self._client

    def _price(self, pt, ct, cached):
        pr = PRICES.get(self.model, (2e-6, 10e-6)); pi, po = pr[0], pr[1]; pc = pr[2] if len(pr) > 2 else pi
        return float((pt - cached) * pi + cached * pc + ct * po)

    def _record(self, pt, ct, cached):
        cost = self._price(pt, ct, cached)
        with self._lock:
            self.usage["prompt"] += pt; self.usage["completion"] += ct; self.usage["cached"] += cached; self.usage["calls"] += 1
            self.usage["cost_usd"] += cost
        return cost

    def _openai(self, prompt):
        r = self._get_client().chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}])
        u = r.usage
        cached = int(getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0)
        return r.choices[0].message.content or "", self._record(u.prompt_tokens, u.completion_tokens, cached)

    def _anthropic(self, prompt):
        client = self._get_client()
        kw = dict(model=self.model, max_tokens=16000, messages=[{"role": "user", "content": prompt}])
        if self.effort: kw["output_config"] = {"effort": self.effort}
        try:   # server-side refusal fallback (current Claude models); plain request if this SDK/model does not support it
            r = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        except TypeError:
            r = client.messages.create(**kw)
        if r.stop_reason == "refusal": raise PearlLLMError("the model declined this request (stop_reason=refusal)")
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        u = r.usage; cached = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        return text, self._record(int(u.input_tokens) + cached, int(u.output_tokens), cached)

    def __call__(self, prompt: str) -> tuple[str, float]:
        """One single-turn call. Returns (text, cost_usd). Raises PearlLLMError after max_retries failures."""
        last = None
        for attempt in range(self.max_retries):
            try:
                return self._openai(prompt) if self.provider == "openai" else self._anthropic(prompt)
            except PearlLLMError:
                raise
            except Exception as e:                                  # network / rate limit / server error
                last = e
                if type(e).__name__ in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"): break
                time.sleep(3 * (attempt + 1))
        raise PearlLLMError(f"{self.provider} call failed: {type(last).__name__}: {str(last)[:300]}")


def parse_json(text: str):
    """First {...} object in a model reply (tolerates code fences and trailing commas)."""
    import json, re
    if not text: return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    s = m.group(0)
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try: return json.loads(cand)
        except Exception: continue
    return None
