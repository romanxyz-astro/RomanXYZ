"""Tests run on synthetic data only: a restricted root inherited from the shell (a commissioning reduction) must not
mark their outputs restricted.  Tests that exercise the guard set it themselves."""

import pytest


@pytest.fixture(autouse=True)
def _no_inherited_restricted_root(monkeypatch):
    monkeypatch.delenv("ROMANXYZ_RESTRICTED_ROOT", raising=False)
