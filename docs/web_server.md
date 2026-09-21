# Web GUI over the VPN (`mrsi-web`)

A browser front end so a few lab members can review what the pipeline has fitted
— results tables, Figure-2 panels, per-voxel LCModel fits — and download any of
it to their own machines, without a local install of the desktop GUI or the heavy
tools. It serves the artifacts the CLIs already wrote under the shared output
tree; **Phase 1 is read-only** (it triggers no compute).

The app **adds no authentication of its own**: the server it runs on is already
gated by the VPN + login, and members reach the GUI only after authenticating
onto the server. Bind it to the server's internal/VPN interface, never a public
one.

## Install

The web GUI is an optional extra, like `gui` and `imaging`. On the server (see
`server_install.md` for `uv`):

```bash
cd <the repo>
uv sync --extra web        # or: uv run --extra web mrsi-web ...
```

It pulls `fastapi`, `uvicorn`, and `jinja2` — pure Python, no system packages.

## Run

Replace `VPN_IP` below with the server's actual VPN address — **do not type angle
brackets or `<...>`**; in a shell `<` means input redirection, so a literal
`<vpn-ip>` fails with `no such file or directory: vpn-ip`. Find the address with
`hostname -I` or `ip -4 addr` on the server (the interface members reach it on).

```bash
uv run --extra web mrsi-web \
    --data-root  /home/lcmuser/MRS_data \
    --output-root /home/lcmuser/GUI_output \
    --host VPN_IP --port 8000
```

If the server is reachable *only* over the VPN (no public interface), you can use
`--host 0.0.0.0` to bind every interface and skip looking the address up.

- `--output-root` is the shared tree the CLIs write to (results CSVs, `*_figures`,
  `*_svs` fit PDFs). This is the one required input — everything shown comes from
  here.
- `--data-root` is where the raw studies live. Optional: it enriches the study
  list with each study's source/exam; without it, studies are still found from
  the output tree.
- `--host` defaults to `127.0.0.1` (loopback). **Set it to the VPN interface
  address** (or `0.0.0.0` on a VPN-only box) so members on the VPN can reach it,
  and never bind a public interface. Then open `http://VPN_IP:8000/` in a browser.

## Run it as a service (optional)

`/etc/systemd/system/mrsi-web.service`:

```ini
[Unit]
Description=MRSI-LCModel pipeline web GUI
After=network.target

[Service]
User=lcmuser
WorkingDirectory=/home/lcmuser/mrsi-lcmodel-pipeline
ExecStart=/home/lcmuser/.local/bin/uv run --extra web mrsi-web \
    --data-root /home/lcmuser/MRS_data \
    --output-root /home/lcmuser/GUI_output \
    --host VPN_IP --port 8000
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now mrsi-web
```

Put a reverse proxy (nginx/caddy) in front only if you want TLS or a hostname;
it is not required behind the VPN.

## What a member sees

- **Studies** — every fitted study, its source/exam, how many MRSI fits and
  whether it has single-voxel fits, and a one-click **zip** of everything.
- **A study** — its MRSI fits (→ ROI results table), single-voxel results +
  per-voxel LCModel fit PDFs, and the Figure-2 panels inline.
- **Download / sync** — any table (CSV), figure, or fit PDF is a direct download,
  plus the per-study zip, so results reach a member's own machine. This is safe
  because they already hold server credentials.

## Roadmap

- **Phase 2** — trigger compute from the browser (segment, then recon+fit an
  acquisition set) with a live log, mirroring the desktop GUI's workflow.
- The four CLIs the desktop GUI drives (`mrsi-segment`, `mrsi-recon`, `mrsi-svs`,
  `mrsi-figures`) are what Phase 2 will subprocess — no new science.
