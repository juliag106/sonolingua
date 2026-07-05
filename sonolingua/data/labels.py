"""Scene label taxonomy for zero-shot acoustic scene understanding.

The default taxonomy is a compact, DCASE-flavoured set of everyday acoustic
scenes plus natural-language prompt templates. Zero-shot classification embeds
each label's prompt with the text encoder and ranks them against the audio
embedding, so the taxonomy is just data — swap it for a domain-specific one
without touching the tagger.
"""

from __future__ import annotations

DEFAULT_SCENES: list[str] = [
    "airport",
    "urban park",
    "public square",
    "shopping mall",
    "street with traffic",
    "tram",
    "bus",
    "metro station",
    "pedestrian street",
    "quiet office",
]

PROMPT_TEMPLATES: list[str] = [
    "the sound of {}",
    "an audio recording of {}",
    "acoustic scene: {}",
]


def label_prompts(label: str) -> list[str]:
    """Expand a label into its prompt-ensemble strings."""
    return [tpl.format(label) for tpl in PROMPT_TEMPLATES]
