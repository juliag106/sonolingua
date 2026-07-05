"""JSON-Lines manifests describing an audio corpus.

Each line is one clip: an id, a path to the audio, optional captions and scene
labels. This mirrors how AudioCaps / Clotho style datasets are usually shipped
and keeps the audio itself out of git.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

PathLike = Union[str, Path]


@dataclass
class ManifestEntry:
    audio_id: str
    path: str
    captions: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "audio_id": self.audio_id,
            "path": self.path,
            "captions": self.captions,
            "labels": self.labels,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> ManifestEntry:
        return cls(
            audio_id=str(raw["audio_id"]),
            path=str(raw["path"]),
            captions=list(raw.get("captions", [])),
            labels=list(raw.get("labels", [])),
        )


@dataclass
class Manifest:
    entries: list[ManifestEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[ManifestEntry]:
        return iter(self.entries)

    @classmethod
    def load(cls, path: PathLike) -> Manifest:
        entries = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    entries.append(ManifestEntry.from_dict(json.loads(line)))
        return cls(entries)

    def save(self, path: PathLike) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for entry in self.entries:
                fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
