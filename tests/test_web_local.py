"""Local browser use: mrsi-web --open and the desktop "Browse results" button."""

import socket
from pathlib import Path

import pytest

from mrsi_pipeline.web import cli


def test_open_and_port_flags():
    a = cli.build_parser().parse_args(["--open", "--port", "0"])
    assert a.open and a.port == 0 and a.host == "127.0.0.1"


def test_free_port_is_bindable():
    port = cli.free_port()
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


def test_data_root_falls_back_to_the_local_mrs_data(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LOCAL_DATA_ROOT", tmp_path)
    assert cli.data_root_for(None) == tmp_path
    assert cli.data_root_for(Path("/x")) == Path("/x")
    monkeypatch.setattr(cli, "LOCAL_DATA_ROOT", tmp_path / "missing")
    assert cli.data_root_for(None) is None


def test_browse_button_starts_one_server_and_reuses_it(qtbot, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("fastapi")
    import subprocess

    from mrsi_pipeline.ui import app as appmod

    started, opened = [], []

    class FakeProc:
        def __init__(self, argv, **kw):
            started.append(argv)
        def poll(self):
            return None
        def terminate(self):
            started.append("terminated")

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    monkeypatch.setattr(appmod.WebLauncher, "_show", staticmethod(lambda url: opened.append(url)))
    monkeypatch.setattr(appmod.WebLauncher, "_wait_until_up", lambda self, port: True)

    win = appmod.AppWindow()
    qtbot.addWidget(win)
    win.recon.out_dir_edit.setText(str(tmp_path))
    win.browse_button.click()
    win.browse_button.click()
    argv = started[0]
    assert argv[0].endswith("mrsi-web") and argv[argv.index("--output-root") + 1] == str(tmp_path)
    assert len([a for a in started if a != "terminated"]) == 1       # reused, not restarted
    assert len(opened) == 2 and opened[0].startswith("http://127.0.0.1:")
    assert opened[0] in win.web_link.text()                          # the address stays in the header
    win.close()
    assert started[-1] == "terminated"                               # stopped with the app


def test_browse_button_reports_a_server_that_did_not_start(qtbot, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("fastapi")
    import subprocess

    from mrsi_pipeline.ui import app as appmod

    class DeadProc:
        def __init__(self, argv, stdout=None, **kw):
            stdout.write("ModuleNotFoundError: No module named 'uvicorn'\n")
        def poll(self):
            return 1
        def terminate(self):
            pass

    warned, opened = [], []
    monkeypatch.setattr(subprocess, "Popen", DeadProc)
    monkeypatch.setattr(appmod.WebLauncher, "_show", staticmethod(lambda url: opened.append(url)))
    monkeypatch.setattr(appmod.QMessageBox, "warning", lambda *a: warned.append(a[2]))
    win = appmod.AppWindow()
    qtbot.addWidget(win)
    win.recon.out_dir_edit.setText(str(tmp_path))
    win.browse_button.click()
    assert not opened and "uvicorn" in warned[0]                     # the log tail, not a dead tab
    assert not win.web.running() and win.web_link.isHidden()
    win.close()


def _short_dir():
    """A short folder: macOS limits a unix socket path to ~104 characters."""
    import tempfile
    return Path(tempfile.mkdtemp(prefix="ss", dir="/tmp"))


def test_socket_folder_must_be_private_and_is_created_private():
    import os
    import stat
    base = _short_dir()
    try:
        made = cli.prepare_socket(base / "new" / "web.sock")
        assert stat.S_IMODE(made.parent.stat().st_mode) == 0o700
        open_dir = base / "open"
        open_dir.mkdir(mode=0o755)
        os.chmod(open_dir, 0o755)
        with pytest.raises(SystemExit, match="accessible to other users"):
            cli.prepare_socket(open_dir / "web.sock")
    finally:
        import shutil
        shutil.rmtree(base)


def test_stale_socket_is_replaced_and_a_live_one_refused():
    import shutil
    base = _short_dir()
    try:
        d = base / "p"
        d.mkdir(mode=0o700)
        path = d / "web.sock"
        live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        live.bind(str(path))
        live.listen(1)
        with pytest.raises(SystemExit, match="already listening"):
            cli.prepare_socket(path)
        live.close()                                # now stale: file left, no listener
        assert cli.prepare_socket(path) == path and not path.exists()
    finally:
        shutil.rmtree(base)


def test_open_and_socket_are_exclusive(tmp_path):
    with pytest.raises(SystemExit, match="cannot reach a socket"):
        cli.main(["--socket", str(tmp_path / "x.sock"), "--open"])


def test_the_app_answers_over_the_socket(tmp_path):
    """End to end: uvicorn on a unix socket, queried through it."""
    pytest.importorskip("uvicorn")
    httpx = pytest.importorskip("httpx")
    import shutil
    import threading
    import time
    import uvicorn
    from mrsi_pipeline.web.app import create_app
    base = _short_dir()
    try:
        path = cli.prepare_socket(base / "p" / "web.sock")
        out = tmp_path / "out"
        out.mkdir()
        import stat
        sock = cli.bind_private_socket(path)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600        # owner only
        server = uvicorn.Server(uvicorn.Config(create_app(None, out), fd=sock.fileno(),
                                               log_level="warning"))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        r = httpx.Client(transport=httpx.HTTPTransport(uds=str(path))).get("http://x/")
        assert r.status_code == 200 and "SpectroSurfer" in r.text
        server.should_exit = True
        t.join(timeout=5)
    finally:
        shutil.rmtree(base)
