from sonolingua.llm.template import (
    CAPTION_PROMPT,
    caption_prompt,
    classification_prompt,
)


def test_plain_caption_prompt():
    assert caption_prompt() == CAPTION_PROMPT


def test_caption_prompt_with_context():
    p = caption_prompt("recorded outdoors")
    assert p.startswith("recorded outdoors")
    assert CAPTION_PROMPT in p


def test_classification_prompt_contains_all_labels():
    labels = ["rain", "wind", "thunder"]
    p = classification_prompt(labels)
    assert all(label in p for label in labels)
