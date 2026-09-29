"""``mrsi-web``: serve the pipeline web GUI.

    uv run --extra web mrsi-web --data-root <studies> --output-root <GUI_output>
    uv run --extra web mrsi-web --open        # local: your GUI_output, in your browser

Binds to loopback by default. On the server, pass ``--host`` to bind the VPN
interface (never a public one); the server's own VPN + login gate access.
Locally, ``--open`` opens the default browser once the server is up, and the data
root falls back to ``~/Desktop/MRS_data`` when that folder exists.
"""
from __future__ import annotations

import argparse
import socket
from pathlib import Path

#: Local fallback for --data-root (raw studies), used only when it exists.
LOCAL_DATA_ROOT = Path.home() / "Desktop" / "MRS_data"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mrsi-web", description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, default=None,
                   help="Directory holding the raw studies (for the study list and "
                        "Compute). Default ~/Desktop/MRS_data if it exists; without "
                        "one, studies are found from the output tree.")
    p.add_argument("--output-root", type=Path,
                   default=Path.home() / "Desktop" / "GUI_output",
                   help="The shared output tree the CLIs write to (results, figures, fits).")
    p.add_argument("--host", default="127.0.0.1",
                   help="Interface to bind. Default loopback; on the server use the "
                        "VPN interface address, never a public one.")
    p.add_argument("--port", type=int, default=8000,
                   help="Port to serve on (0 = any free port).")
    p.add_argument("--open", action="store_true",
                   help="Open the default web browser on the study list once the "
                        "server is up (local use).")
    return p


def free_port(host: str = "127.0.0.1") -> int:
    """A port nothing is listening on, from the OS."""
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def data_root_for(arg: Path | None) -> Path | None:
    """The data root to serve: the argument, else the local default if present."""
    if arg is not None:
        return arg
    return LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.is_dir() else None


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import uvicorn
    except ModuleNotFoundError:
        raise SystemExit(
            "the web GUI needs the 'web' extra (fastapi, uvicorn, jinja2).\n"
            "  uv run --extra web mrsi-web ..."
        )
    from .app import create_app

    port = args.port or free_port(args.host)
    url = f"http://{args.host}:{port}/"
    app = create_app(data_root_for(args.data_root), args.output_root)
    print(f"SpectroSurfer web: {url}", flush=True)
    if args.open:
        import threading
        import webbrowser
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
