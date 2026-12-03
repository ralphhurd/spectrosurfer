"""One FastSurfer on the GPU at a time, across users (CNI admin review, 2026-12-03)."""
from __future__ import annotations

import fcntl
import threading
import time

from mrsi_pipeline.segmentation import fastsurfer as fs


def test_no_lock_file_or_cpu_never_waits(tmp_path, monkeypatch):
    monkeypatch.setenv(fs.GPU_LOCK_ENV, str(tmp_path / "absent.lock"))
    with fs.gpu_turn("cuda"):
        pass
    lock = tmp_path / "gpu.lock"
    lock.write_bytes(b"")
    monkeypatch.setenv(fs.GPU_LOCK_ENV, str(lock))
    with open(lock, "rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with fs.gpu_turn("cpu"):                 # a CPU run does not queue for the GPU
            pass


def test_a_second_gpu_run_waits_for_the_first(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "gpu.lock"
    lock.write_bytes(b"")
    lock.chmod(0o444)                            # root-owned and read-only on cnivoxel
    monkeypatch.setenv(fs.GPU_LOCK_ENV, str(lock))
    order, stages = [], []
    held = open(lock, "rb")
    fcntl.flock(held, fcntl.LOCK_EX)

    def second():
        with fs.gpu_turn("cuda", lambda f, s: stages.append(s)):
            order.append("second")

    t = threading.Thread(target=second)
    t.start()
    time.sleep(0.2)
    order.append("first done")
    held.close()                                 # releases the lock
    t.join(5)
    assert order == ["first done", "second"]
    assert stages == ["waiting for the GPU"]
    assert "Waiting for the GPU" in capsys.readouterr().out
