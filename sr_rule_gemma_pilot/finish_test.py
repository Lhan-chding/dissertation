"""Return integrity, including the case of a GPU job that never produced a draw."""

import zipfile

import pytest

from sr_rule_gemma_pilot import finish


def test_diagnostic_archive(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setitem(
        finish.sys.modules, "locked", SimpleNamespace(pilot=lambda: ([], [{"key": "A.DEV.0000"}]))
    )
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(finish, "schedule", lambda *_: [])
    with pytest.raises(SystemExit, match="Diagnostic archive"):
        finish.main(tmp_path, "1234")
    stage = tmp_path / "return_123"
    archive = stage / finish.NAME
    assert finish.sha(archive) == (stage / (finish.NAME + ".sha256")).read_text().split()[0]
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert "failure.log" in z.namelist()
        assert z.read("records.jsonl") == b""
        assert b"A.DEV.0000" in z.read("errors.json")
        assert b"No audited output" in z.read("failure.log")


def test_no_weights_in_zip(tmp_path):
    folder = tmp_path / "evidence"
    folder.mkdir()
    (folder / "state.pt").touch()
    with pytest.raises(ValueError, match="weight"):
        finish.package(folder)
    assert not (tmp_path / finish.NAME).exists()
