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
    import webbrowser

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
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(appmod.WebLauncher, "_wait_until_up", staticmethod(lambda port: None))

    win = appmod.AppWindow()
    qtbot.addWidget(win)
    win.recon.out_dir_edit.setText(str(tmp_path))
    win.browse_button.click()
    win.browse_button.click()
    argv = started[0]
    assert argv[0].endswith("mrsi-web") and argv[argv.index("--output-root") + 1] == str(tmp_path)
    assert len([a for a in started if a != "terminated"]) == 1       # reused, not restarted
    assert len(opened) == 2 and opened[0].startswith("http://127.0.0.1:")
    win.close()
    assert started[-1] == "terminated"                               # stopped with the app
