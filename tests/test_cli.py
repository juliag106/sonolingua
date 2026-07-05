import numpy as np
import pytest

from sonolingua.cli import main
from sonolingua.data.audio_io import write_wav


@pytest.fixture()
def wav_file(tmp_path):
    path = tmp_path / "clip.wav"
    sig = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)
    write_wav(path, sig, 16000)
    return str(path)


def test_info_command(capsys):
    assert main(["info"]) == 0
    assert "sonolingua" in capsys.readouterr().out


def test_caption_command(capsys, wav_file):
    assert main(["caption", wav_file]) == 0
    assert capsys.readouterr().out.strip()


def test_scene_command(capsys, wav_file):
    assert main(["scene", wav_file, "--top-n", "2"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) == 2


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()
