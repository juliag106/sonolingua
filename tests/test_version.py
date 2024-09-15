"""Smoke tests that the package imports and exposes a version."""

import re

import sonolingua


def test_version_is_semver():
    assert isinstance(sonolingua.__version__, str)
    assert re.match(r"^\d+\.\d+\.\d+", sonolingua.__version__)
