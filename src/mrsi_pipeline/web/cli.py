"""``mrsi-web``: serve the pipeline web GUI.

    uv run --extra web mrsi-web --data-root <studies> --output-root <GUI_output>

Binds to loopback by default. On the server, pass ``--host`` to bind the VPN
interface (never a public one); the server's own VPN + login gate access.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mrsi-web", description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, default=None,
                   help="Directory holding the raw studies (for the study list). "
                        "Optional: without it, studies are found from the output tree.")
    p.add_argument("--output-root", type=Path,
                   default=Path.home() / "Desktop" / "GUI_output",
                   help="The shared output tree the CLIs write to (results, figures, fits).")
    p.add_argument("--host", default="127.0.0.1",
                   help="Interface to bind. Default loopback; on the server use the "
                        "VPN interface address, never a public one.")
    p.add_argument("--port", type=int, default=8000, help="Port to serve on.")
    return p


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

    app = create_app(args.data_root, args.output_root)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
