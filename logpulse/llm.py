"""
llm.py - one small, cached, budgeted LLM client for every agent.

- Returns None (never raises) when no provider or key is configured, so every caller keeps a template fallback.
- Disk cache keyed by SHA-256 of (model, system, prompt): re-runs cost nothing.
- Per-run cap of NEW calls per purpose (config llm.caps), to protect the free tier.
- Key from the environment or a .env file in the repo root (LLM_PROVIDER, CEREBRAS_API_KEY). Never logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from logpulse.config import ROOT, load_config

CALLS: dict[str, int] = {"new": 0, "cached": 0, "failed": 0, "capped": 0}
_USED: dict[str, int] = {}
_ENV_LOADED = False


def _load_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip()
                v = "" if v.startswith("#") else re.split(r"\s+#", v, maxsplit=1)[0]   # drop inline comments
                v = v.strip().strip('"').strip("'")
                if v:                                                               # empty -> keep config default
                    os.environ.setdefault(k.strip(), v)


def available(cfg: dict | None = None) -> bool:
    _load_env()
    cfg = cfg or load_config()
    prov = os.environ.get("LLM_PROVIDER", cfg["llm"].get("provider", "none")).lower()
    return prov == "cerebras" and bool(os.environ.get("CEREBRAS_API_KEY"))


LAST_ERROR: dict[str, str | None] = {}   # purpose -> why the last call returned None (no_key, capped, failed)


def used(purpose: str) -> int:
    return _USED.get(purpose, 0)


def ask(prompt: str, system: str = "", purpose: str = "default", max_tokens: int | None = None,
        cfg: dict | None = None, use_cache: bool = True) -> str | None:
    """use_cache=False: always a fresh call (on-demand features such as the advisor); nothing is written to disk."""
    cfg = cfg or load_config()
    llm = cfg["llm"]
    prompt = prompt[: llm.get("max_prompt_chars", 12000)]
    model = os.environ.get("LLM_MODEL", llm["model"])
    key = hashlib.sha256(f"{model}|{system}|{prompt}".encode()).hexdigest()
    cache = ROOT / llm.get("cache_dir", ".cache/llm")
    f = cache / f"{key}.json"
    LAST_ERROR[purpose] = None
    if use_cache and f.exists():
        CALLS["cached"] += 1
        return json.loads(f.read_text(encoding="utf-8"))["response"]
    if not available(cfg):
        LAST_ERROR[purpose] = "no_key"
        return None
    cap = llm.get("caps", {}).get(purpose, 3)
    if _USED.get(purpose, 0) >= cap:
        CALLS["capped"] += 1
        LAST_ERROR[purpose] = "capped"
        return None
    _USED[purpose] = _USED.get(purpose, 0) + 1
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens or llm.get("max_tokens", 4000),
            "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(llm["url"], data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "User-Agent": "logpulse/0.2",
        "Authorization": f"Bearer {os.environ['CEREBRAS_API_KEY']}"})
    try:
        with urllib.request.urlopen(req, timeout=llm.get("timeout_s", 60)) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"]
    except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as e:
        CALLS["failed"] += 1
        LAST_ERROR[purpose] = f"failed ({type(e).__name__})"
        print(f"[llm] {purpose}: call failed ({type(e).__name__})", flush=True)
        return None
    CALLS["new"] += 1
    if use_cache:
        cache.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"purpose": purpose, "model": model, "prompt": prompt, "response": text}), encoding="utf-8")
    return text


def first_json(text: str | None) -> Any:
    """Parse the first JSON object or array in a reply (models sometimes add text or several objects)."""
    if not text:
        return None
    m = re.search(r"[\[{]", text)
    if not m:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[m.start():])
        return obj
    except ValueError:
        return None


def ask_json(prompt: str, system: str = "", purpose: str = "default", **kw: Any) -> Any:
    return first_json(ask(prompt, system, purpose, **kw))
