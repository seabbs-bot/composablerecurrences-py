from __future__ import annotations

from pathlib import Path

import pytest

import composablerecurrences as cr


def test_library_loads_and_reports_abi() -> None:
    assert cr.has_lib() is True
    path = cr.lib_path()
    assert path is not None
    assert cr.abi_version() == 2
    assert cr.get_lib() is cr.get_lib()


def test_loader_v2_constants() -> None:
    from composablerecurrences import _loader

    assert _loader.CR_ABI_VERSION == 2
    assert _loader.CR_CLIB_TAG == "clib-v0.2.0"
    assert _loader.CR_PROPOSAL_RW_COV == 0
    assert _loader.CR_PROPOSAL_INDEPENDENT == 1
    assert _loader.CR_PROPOSAL_RW_DIAG == 2


def test_invalid_override_path_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "COMPOSABLERECURRENCES_LIB", str(tmp_path / "missing.so")
    )
    from composablerecurrences import _loader

    with pytest.raises(FileNotFoundError):
        _loader.resolve_lib_path()
