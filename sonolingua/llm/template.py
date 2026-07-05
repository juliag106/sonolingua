"""Prompt templates for the acoustic understanding tasks.

Keeping prompts in one place makes it easy to tweak phrasing without hunting
through the task modules, and lets a real LLM backend reuse the exact strings.
"""

from __future__ import annotations

CAPTION_PROMPT = "Describe the sound in one sentence:"
SCENE_PROMPT = "The acoustic scene is:"


def caption_prompt(context: str | None = None) -> str:
    if context:
        return f"{context.strip()}\n{CAPTION_PROMPT}"
    return CAPTION_PROMPT


def classification_prompt(labels: list[str]) -> str:
    joined = ", ".join(labels)
    return f"Choose the best label from [{joined}]. {SCENE_PROMPT}"
