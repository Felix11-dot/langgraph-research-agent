"""Shared fixtures: every test runs offline, deterministic, and with clean settings."""

from __future__ import annotations

import dataclasses

import pytest

from research_agent.config import settings


@pytest.fixture(autouse=True)
def offline_settings():
    """Force offline mode + simulated web for each test, then restore the originals."""
    original = dataclasses.asdict(settings)
    settings.llm_model = ""
    settings.web_backend = "simulated"
    settings.fault_injection = ""
    settings.tavily_api_key = ""
    yield settings
    for key, value in original.items():
        setattr(settings, key, value)
