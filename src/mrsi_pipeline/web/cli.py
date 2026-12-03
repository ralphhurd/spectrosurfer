"""``mrsi-web``: serve the pipeline web GUI.

    uv run --extra web mrsi-web --data-root <studies> --output-root <GUI_output>
    uv run --extra web mrsi-web --open        # local: your GUI_output, in your browser

Binds to loopback by default. On the server, pass ``--host`` to bind the VPN
interface (never a public one); the server's own VPN + login gate access. On a
server SHARED by several logins, use ``--socket`` instead: the app has no login of
its own, so any local user could reach another's ``127.0.0.1`` port, while a socket
file in a private (0700) folder only its owner can open (docs/multiuser_server.md).
Locally, ``--open`` opens the default browser once the server is up, and the data
root falls back to ``~/Desktop/MRS_data`` when that folder exists.
"""
from __future__ import annotations

import argparse
import getpass
import os
import socket
import stat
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
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu",
                   help="Device for FastSurfer segmentation jobs started from the "
                        "browser. 'cpu' (default) keeps existing servers unchanged; "
                        "'cuda' on a host with an NVIDIA GPU (a segmentation drops "
                        "from tens of minutes to about one); 'auto' picks cuda when "
                        "nvidia-smi lists a GPU. FastSurfer's PyTorch must support "
                        "the GPU (Blackwell needs CUDA 12.8+).")
    p.add_argument("--workers", type=int, default=None, metavar="N",
                   help="Concurrent LCModel fits for MRSI jobs started from the "
                        "browser (default: mrsi-recon's own, 6). The server runs one "
                        "job at a time, so set it near the core count: ~18 on a "
                        "20-core box.")
    p.add_argument("--socket", type=Path, default=None, metavar="PATH",
                   help="Serve on a unix socket file instead of a TCP port, for a "
                        "server shared by several logins. Its folder must be "
                        "private (0700; created so if missing). Reach it with ssh "
                        "-L 8888:PATH user@server. Replaces --host/--port.")
    p.add_argument("--private-root", type=Path, default=None, metavar="DIR",
                   help="Your private area (created 0700, holding MRS_data/ and "
                        "GUI_output/). Adds the Scratch (common raw data -> your "
                        "outputs) and Private (your raw data -> your outputs) "
                        "workspaces beside Common, switched in the page header. "
                        "Without it the app serves the one Common tree, as before.")
    return p


def prepare_socket(path: Path) -> Path:
    """Check and ready ``path`` for serving; return it resolved.

    ⚠️ Security, not tidiness: the app has no login, so the only thing keeping
    another local user out is that they cannot open the socket. The parent folder
    must therefore be private to its owner -- created 0700 when missing, refused
    when group or others can enter it. A leftover socket from a crashed run is
    removed; a live one (another server answering) is refused.
    """
    path = Path(path).expanduser().absolute()
    parent = path.parent
    if not parent.exists():
        parent.mkdir(mode=0o700, parents=True)
        os.chmod(parent, 0o700)
    mode = stat.S_IMODE(parent.stat().st_mode)
    if mode & 0o077:
        raise SystemExit(
            f"error: {parent} is accessible to other users (mode {mode:o}); the web "
            f"app has no login, so its socket must live in a private folder.\n"
            f"  chmod 700 {parent}   (or choose a folder only you can enter)")
    if parent.stat().st_uid != os.getuid():
        raise SystemExit(f"error: {parent} is not owned by you")
    if path.exists() or path.is_socket():
        if not path.is_socket():
            raise SystemExit(f"error: {path} exists and is not a socket")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()                      # stale: nothing is listening
        else:
            raise SystemExit(f"error: a server is already listening on {path}")
        finally:
            probe.close()
    return path


def bind_private_socket(path: Path) -> socket.socket:
    """A listening-ready unix socket at ``path``, mode 0600 (owner only).

    Bound here and handed to uvicorn as ``fd=`` because uvicorn's own ``uds=`` path
    chmods the socket 0666 after binding; the private folder already keeps others
    out, and this makes the file itself owner-only too.
    """
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o077)
    try:
        sock.bind(str(path))
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    return sock


def tunnel_hint(path: Path) -> str:
    """The command a user runs on their own computer to reach the socket."""
    host = socket.getfqdn() or socket.gethostname()
    return (f"  from your computer: ssh -N -L 8888:{path} {getpass.getuser()}@{host}\n"
            f"  then browse http://localhost:8888/")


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


def build_app(args):
    """The app for ``args``: one tree at ``/``, or the workspaces under ``/w/<name>/``."""
    from ..segmentation.fastsurfer import resolve_device
    from .app import create_app, create_root_app
    device = resolve_device(args.device)
    data_root = data_root_for(args.data_root)
    if args.private_root is None:
        return create_app(data_root, args.output_root, device=device, workers=args.workers), device
    from ..workspaces import ensure_private, workspaces
    ensure_private(args.private_root)
    wss = workspaces(data_root, args.output_root, args.private_root)
    print("SpectroSurfer web: workspaces " + ", ".join(
        f"{w.label} ({w.data_root or '-'} -> {w.output_root})" for w in wss), flush=True)
    return create_root_app(wss, device=device, workers=args.workers), device


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import uvicorn
    except ModuleNotFoundError:
        raise SystemExit(
            "the web GUI needs the 'web' extra (fastapi, uvicorn, jinja2).\n"
            "  uv run --extra web mrsi-web ..."
        )
    app, device = build_app(args)
    print(f"SpectroSurfer web: FastSurfer device {device}"
          + (f" (from {args.device})" if args.device == "auto" else ""), flush=True)

    if args.socket is not None:
        if args.open:
            raise SystemExit("error: --open cannot reach a socket; tunnel to it instead")
        path = prepare_socket(args.socket)
        sock = bind_private_socket(path)
        print(f"SpectroSurfer web: unix socket {path}\n{tunnel_hint(path)}", flush=True)
        try:
            uvicorn.run(app, fd=sock.fileno())
        finally:
            sock.close()
            path.unlink(missing_ok=True)
        return 0

    port = args.port or free_port(args.host)
    url = f"http://{args.host}:{port}/"
    print(f"SpectroSurfer web: {url}", flush=True)
    if args.open:
        import threading
        import webbrowser
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
