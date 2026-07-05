"""Dataset plumbing: wav I/O, jsonl manifests, and label taxonomies."""

from sonolingua.data.audio_io import read_wav, write_wav
from sonolingua.data.manifest import Manifest, ManifestEntry

__all__ = ["read_wav", "write_wav", "Manifest", "ManifestEntry"]
