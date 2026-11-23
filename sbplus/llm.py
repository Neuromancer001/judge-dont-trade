"""OpenAI-compatible chat client with a content-addressed disk cache and token accounting.

Cache key = (model, messages, temperature, max_tokens, sample_id). Re-running an experiment
replays cached responses for free; a different seed gives a different sample_id -> fresh sample.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from json_repair import repair_json
from openai import OpenAI


class LLM:
    def __init__(self, profile: dict, cache_dir: str, sample_id: int = 0, temperature: float = 0.7):
        self.p = profile
        self.model = profile["model"]
        self.temperature = temperature
        self.sample_id = sample_id
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        key = os.environ.get(profile.get("api_key_env", "OPENAI_API_KEY"), "")
        self.client = OpenAI(api_key=key or "missing", base_url=profile.get("base_url") or None,
                             timeout=profile.get("timeout_sec", 300), max_retries=3)
        self.usage = {"calls": 0, "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "latency_s": 0.0, "by_role": {}}
        self.log: list[dict] = []
        self._lock = threading.Lock()  # chat() may be called from several threads (parallel agent stages)

    def _key(self, messages, max_tokens, tools=None) -> str:
        blob = json.dumps([self.model, messages, self.temperature, max_tokens, self.sample_id, tools],
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict], role: str = "agent", max_tokens: int | None = None,
             tools: list | None = None, meta: dict | None = None) -> dict:
        """Returns {'content', 'tool_calls', 'usage', 'cached'}."""
        max_tokens = max_tokens or self.p.get("max_tokens", 4000)
        k = self._key(messages, max_tokens, tools)
        fp = self.cache / k[:2] / f"{k}.json"
        if fp.exists():
            out = json.loads(fp.read_text())
            out["cached"] = True
        else:
            t0 = time.time()
            kw = dict(model=self.model, messages=messages, temperature=self.temperature, max_tokens=max_tokens)
            if tools:
                kw["tools"] = tools
            if self.p.get("extra_body"):
                kw["extra_body"] = self.p["extra_body"]  # provider-specific switches, e.g. enable_thinking
            resp = self.client.chat.completions.create(**kw)
            msg = resp.choices[0].message
            out = {
                "content": msg.content or "",
                "reasoning": getattr(msg, "reasoning_content", None) or "",  # thinking-mode trace, for analysis
                "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                               for tc in (msg.tool_calls or [])],
                "usage": {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens,
                          # DeepSeek server-side prefix cache (absent on other providers -> 0)
                          "prompt_cache_hit_tokens": int(getattr(resp.usage, "prompt_cache_hit_tokens", 0) or 0)},
                "model_returned": resp.model,
                "latency_s": round(time.time() - t0, 2),
                "finish_reason": resp.choices[0].finish_reason,
            }
            fp.parent.mkdir(exist_ok=True)
            tmp = fp.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False))
            os.replace(tmp, fp)  # atomic: concurrent writers never leave a half-written cache file
            out["cached"] = False
        with self._lock:
            self._account(out, role, k, meta)
        return out

    def _account(self, out: dict, role: str, k: str, meta: dict | None) -> None:
        u = self.usage
        u["calls"] += 1
        u["cached_calls"] += int(out["cached"])
        u["prompt_tokens"] += out["usage"]["prompt_tokens"]
        u["completion_tokens"] += out["usage"]["completion_tokens"]
        u["latency_s"] += out.get("latency_s", 0.0)
        # what was actually billed in THIS process (local-cache replays are free)
        if not out["cached"]:
            u["billed_prompt_tokens"] = u.get("billed_prompt_tokens", 0) + out["usage"]["prompt_tokens"]
            u["billed_cache_hit_tokens"] = u.get("billed_cache_hit_tokens", 0) + out["usage"].get("prompt_cache_hit_tokens", 0)
            u["billed_completion_tokens"] = u.get("billed_completion_tokens", 0) + out["usage"]["completion_tokens"]
        r = u["by_role"].setdefault(role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        r["calls"] += 1
        r["prompt_tokens"] += out["usage"]["prompt_tokens"]
        r["completion_tokens"] += out["usage"]["completion_tokens"]
        self.log.append({"role": role, "key": k, "cached": out["cached"], **(meta or {}),
                         "usage": out["usage"], "finish_reason": out.get("finish_reason")})

    def cost_usd(self, billed: bool = False) -> float | None:
        """Cost of the framework's tokens. Cache hits priced at `price_in_cache_hit` if configured."""
        pi, po = self.p.get("price_in"), self.p.get("price_out")
        if pi is None or po is None:
            return None
        ph = self.p.get("price_in_cache_hit", pi)
        u = self.usage
        if billed:
            hit, tot, out = u.get("billed_cache_hit_tokens", 0), u.get("billed_prompt_tokens", 0), u.get("billed_completion_tokens", 0)
        else:
            hit, tot, out = 0, u["prompt_tokens"], u["completion_tokens"]
        return ((tot - hit) * pi + hit * ph + out * po) / 1e6


def parse_json(text: str) -> dict:
    """Best-effort JSON extraction (fenced blocks, trailing prose, minor syntax errors)."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        cands = [p[4:] if p.startswith("json") else p for p in parts[1::2]]
        t = max(cands, key=len) if cands else t
    s, e = t.find("{"), t.rfind("}")
    if s >= 0 and e > s:
        t = t[s:e + 1]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        obj = repair_json(t, return_objects=True)
        return obj if isinstance(obj, dict) else {}


def json_items(obj, key: str) -> list[dict]:
    """obj[key] as a list of dicts, tolerating a bare list at the top level and non-dict entries."""
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        items = obj.get(key) or []
    else:
        items = []
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []
