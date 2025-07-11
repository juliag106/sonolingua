from sonolingua.data.manifest import Manifest, ManifestEntry


def test_entry_roundtrip():
    e = ManifestEntry("clip1", "a.wav", captions=["a dog barks"], labels=["dog"])
    assert ManifestEntry.from_dict(e.to_dict()) == e


def test_manifest_save_load(tmp_path):
    m = Manifest(
        [
            ManifestEntry("c1", "1.wav", captions=["rain falls"]),
            ManifestEntry("c2", "2.wav", labels=["street"]),
        ]
    )
    path = tmp_path / "manifest.jsonl"
    m.save(path)
    loaded = Manifest.load(path)
    assert len(loaded) == 2
    assert loaded.entries[0].captions == ["rain falls"]


def test_manifest_iteration():
    m = Manifest([ManifestEntry("c1", "1.wav")])
    assert [e.audio_id for e in m] == ["c1"]
