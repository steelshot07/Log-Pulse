"""Tests never call a paid LLM: force the provider off before logpulse.llm reads .env (setdefault keeps this)."""

import os

os.environ["LLM_PROVIDER"] = "none"
