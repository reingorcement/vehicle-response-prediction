"""Real Windows reader locks must not discard a completed checkpoint."""
import os
from pathlib import Path
import threading
import time

import pytest

from control_integration.train import replace_checkpoint


@pytest.mark.skipif(os.name != "nt", reason="Windows replacement sharing semantics")
def test_replace_recovers_after_reader_releases_file(tmp_path):
    target, temporary = tmp_path / "last.pt", tmp_path / "last.tmp"
    target.write_bytes(b"previous complete checkpoint")
    temporary.write_bytes(b"new complete checkpoint")
    reader = target.open("rb")
    try:
        with pytest.raises(PermissionError):
            temporary.replace(target)
        release = threading.Timer(0.2, reader.close)
        release.start()
        try:
            replace_checkpoint(temporary, target, timeout_s=2.0)
        finally:
            release.join()
    finally:
        reader.close()
    assert target.read_bytes() == b"new complete checkpoint"
    assert not temporary.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows replacement sharing semantics")
def test_persistent_lock_times_out_and_preserves_both_checkpoints(tmp_path):
    target, temporary = tmp_path / "last.pt", tmp_path / "last.tmp"
    target.write_bytes(b"previous")
    temporary.write_bytes(b"new")
    started = time.monotonic()
    with target.open("rb"):
        with pytest.raises(PermissionError):
            replace_checkpoint(temporary, target, timeout_s=0.15)
    assert time.monotonic() - started < 2
    assert target.read_bytes() == b"previous"
    assert temporary.read_bytes() == b"new"


def test_unrelated_permission_failure_is_not_retried(tmp_path, monkeypatch):
    calls = []
    def fail(source, target):
        calls.append(source)
        raise PermissionError("Not a Windows sharing error")
    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(PermissionError, match="Not a Windows sharing error"):
        replace_checkpoint(tmp_path / "last.tmp", tmp_path / "last.pt")
    assert len(calls) == 1
