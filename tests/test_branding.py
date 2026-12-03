"""SpectroSurfer branding: packaged assets, the desktop window, and the web app."""
from __future__ import annotations

import pytest

from mrsi_pipeline import APP_NAME, __version__, asset_path


def test_the_shipped_icon_assets_exist():
    from pathlib import Path
    for name in ("spectrosurfer_icon.png", "spectrosurfer_icon_64.png"):
        assert asset_path(name).is_file(), name
    static = Path(__file__).resolve().parents[1] / "src" / "mrsi_pipeline" / "web" / "static"
    for name in ("favicon.ico", "apple-touch-icon.png", "spectrosurfer_icon_64.png"):
        assert (static / name).is_file(), name


def test_the_logo_source_ships_its_licence():
    from pathlib import Path
    logo = Path(__file__).resolve().parents[1] / "docs" / "assets" / "logo"
    text = (logo / "MNI_LICENSE.txt").read_text()
    assert "McConnell Brain Imaging Centre" in text
    assert (logo / "mni152_slice.npz").is_file()


def test_the_window_is_branded(qtbot):
    pytest.importorskip("PySide6")
    from mrsi_pipeline.ui.app import AppWindow, BrandHeader

    win = AppWindow()
    qtbot.addWidget(win)
    assert win.windowTitle() == f"{APP_NAME} {__version__}"
    assert not win.windowIcon().isNull()
    assert win.tabs.cornerWidget().isAncestorOf(win.version_label)  # beside the workspace        # version stays top-right
    assert win.brand.name.text() == APP_NAME                    # header above the tabs
    assert win.brand.icon.width() == BrandHeader.SIZE


def test_the_web_app_is_branded(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from mrsi_pipeline.web.app import create_app

    (tmp_path / "out").mkdir()
    client = TestClient(create_app(None, tmp_path / "out"))
    page = client.get("/").text
    assert f"<title>{APP_NAME}</title>" in page
    assert 'rel="icon" href="/static/favicon.ico"' in page
    assert f"{APP_NAME} {__version__}" in page                 # footer
    for path in ("/static/favicon.ico", "/static/spectrosurfer_icon_64.png",
                 "/static/apple-touch-icon.png"):
        assert client.get(path).status_code == 200, path
