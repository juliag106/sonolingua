from sonolingua.data.labels import DEFAULT_SCENES, PROMPT_TEMPLATES, label_prompts


def test_default_scenes_nonempty():
    assert len(DEFAULT_SCENES) >= 5
    assert all(isinstance(s, str) for s in DEFAULT_SCENES)


def test_label_prompts_count():
    prompts = label_prompts("airport")
    assert len(prompts) == len(PROMPT_TEMPLATES)
    assert all("airport" in p for p in prompts)


def test_no_duplicate_scenes():
    assert len(set(DEFAULT_SCENES)) == len(DEFAULT_SCENES)
