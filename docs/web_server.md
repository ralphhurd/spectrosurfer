# Web GUI over the VPN (`mrsi-web`)

> Standing this up on a **fresh server**? Follow **`deploy_web_server.md`** — an
> ordered runbook (code → uv → LCModel → FastSurfer → data → launch) that ties
> this in with `server_install.md`. This file is the reference for running it.

A browser front end so a few lab members can review what the pipeline has fitted
— results tables, Figure-2 panels, per-voxel LCModel fits — and download any of
it to their own machines, without a local install of the desktop GUI or the heavy
tools. It serves the artifacts the CLIs already wrote under the shared output
tree; **Phase 1 is read-only** (it triggers no compute).

The app **adds no authentication of its own**: the server it runs on is already
gated by the VPN + login, and members reach the GUI only after authenticating
onto the server. Bind it to the server's internal/VPN interface, never a public
one.

> **Shared server with several logins?** Use `--socket ~/.spectrosurfer/web.sock`
> instead of `--host/--port`. The app has no login, so any local user can reach
> another's `127.0.0.1` port, while a socket in a private folder only its owner can
> open. Tunnel with `ssh -N -L 8888:/home/<you>/.spectrosurfer/web.sock you@server`.
> See `multiuser_server.md`.

## Install

The web GUI is an optional extra, like `gui` and `imaging`. On the server (see
`server_install.md` for `uv`):

```bash
cd <the repo>
uv sync --extra web        # or: uv run --extra web mrsi-web ...
```

It pulls `fastapi`, `uvicorn`, and `jinja2` — pure Python, no system packages.

## Run it on your own machine

The same interface works locally, on your own `GUI_output`:

```bash
uv run --extra web mrsi-web --open
```

It serves `~/Desktop/GUI_output` on loopback (`http://127.0.0.1:8000/`), takes raw
studies from `~/Desktop/MRS_data` when that folder exists (so Compute works too), and
opens your browser. `--port 0` picks any free port. In the desktop app, the
**Browse results** button in the header does the same for the output root set on the
Recon tab; the app needs the `web` extra for it:

```bash
uv run --extra gui --extra imaging --extra web python -m mrsi_pipeline.ui.app
```

## Run on a server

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

### Without sudo: a user service (what svid3 runs)

A **user** unit needs no root. Two things differ from the system unit: it lives
under `~/.config/systemd/user/`, and it only starts at boot and survives logout
if **lingering** is on for the account.

`~/.config/systemd/user/mrsi-web.service`:

```ini
[Unit]
Description=MRSI-LCModel pipeline web GUI
After=network-online.target

[Service]
WorkingDirectory=/home/lcmuser/mrsi-lcmodel-pipeline
Environment=LCMODEL_BINARY=/home/lcmuser/LCModel/LCModel
Environment=MRSI_BASIS=/home/lcmuser/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22_std.basis
Environment=FASTSURFER_HOME=/home/lcmuser/FastSurfer
Environment=PATH=/home/lcmuser/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/home/lcmuser/.local/bin/uv run --extra web --extra imaging mrsi-web \
    --data-root /home/lcmuser/MRS_data \
    --output-root /home/lcmuser/GUI_output \
    --host 0.0.0.0 --port 8888
Restart=on-failure
RestartSec=10
StandardOutput=append:/home/lcmuser/mrsi-web.log
StandardError=append:/home/lcmuser/mrsi-web.log

[Install]
WantedBy=default.target
```

```bash
loginctl enable-linger "$USER"      # once; Ubuntu lets a user set this for themselves
systemctl --user daemon-reload
systemctl --user enable --now mrsi-web
```

- ⚠️ **Without lingering** the service stops when your last SSH session closes
  and does not come back after a reboot. Check with
  `loginctl show-user "$USER" -p Linger` → `Linger=yes`.
- ⚠️ **Set the three tool paths in the unit.** A service does not read
  `.cshrc`/`.bashrc`, so the `setenv` lines there never reach it, and jobs
  launched from the browser would not find LCModel, the basis, or FastSurfer.
  `--extra imaging` is needed for the same reason: the jobs run recon/segment.
- **Logs go to `~/mrsi-web.log`**, not the journal: user-unit journals are often
  not persisted (svid3 reports "No journal files were found"), so
  `journalctl --user` shows nothing.
- **Reaching it on svid3:** its firewall blocks 8888, so connect through a
  tunnel from your machine — `ssh -N -L 8888:localhost:8888 svid3`, then
  `http://localhost:8888/` (`deploy_web_server.md` §6). That is all the client
  side needs.
- **After a code deploy:** `systemctl --user restart mrsi-web`. Status:
  `systemctl --user status mrsi-web`.
- **On a host with a GPU, or many cores** (e.g. cnivoxel: 20 cores, RTX PRO
  2000), add `--device cuda --workers N` to `ExecStart`. cnivoxel is shared and
  runs one socket app per user (`deploy_web_server.md` §9), with 12 workers each.
  - `--device` sets FastSurfer's device for browser segmentations (`cpu` by
    default, `auto` = cuda when a GPU is visible). Check FastSurfer's PyTorch
    first (`server_install.md` §5 GPU).
  - `--workers` sets the concurrent LCModel fits for browser MRSI jobs
    (default 6). The server runs one job at a time, so set it near the core
    count.
  - The startup line in `~/mrsi-web.log` reports the device chosen.
- Stop any hand-started `mrsi-web` first (`pkill -f "mrsi-web --data-root"`), or
  the service will fail to bind the port.

**Once the service is installed, the manual launch sequence is retired.** Each
step of it is now done by the unit:

| Manual step | Now done by |
|---|---|
| `cd mrsi-lcmodel-pipeline` | `WorkingDirectory=` |
| `setenv LCMODEL_BINARY / MRSI_BASIS / FASTSURFER_HOME` | the `Environment=` lines |
| `uv run --extra web --extra imaging mrsi-web …` | `ExecStart=` (at boot, restarted on failure) |
| `uv sync --extra web --extra imaging` | nothing — `uv run` syncs the environment itself on start, so a changed `pyproject.toml`/`uv.lock` is picked up by the restart (just slower the first time) |

- ⚠️ **Don't run the `uv run … mrsi-web` line by hand any more** — the service
  already holds the port, so a second copy fails to bind.
- **Deploying code is two steps:** rsync from the laptop
  (`deploy_web_server.md` §1b), then `systemctl --user restart mrsi-web`.
- The `setenv` lines in `.cshrc` still matter for running the CLIs by hand in a
  shell (`mrsi-recon`, `mrsi-segment`, …) — not for the service. On svid3,
  `.cshrc` sets `MRSI_BASIS` and `FASTSURFER_HOME`; `LCMODEL_BINARY` can be
  left unset because `~/LCModel/LCModel` is the built-in default.

Put a reverse proxy (nginx/caddy) in front only if you want TLS or a hostname;
it is not required behind the VPN.

## What a member sees

- **Studies** — every study (fitted, or with raw data on the server), its
  source/exam, how many MRSI fits and whether it has single-voxel fits, and a
  one-click **zip** of everything.
- **A study** — its MRSI fits (→ ROI results table), single-voxel results +
  per-voxel LCModel fit PDFs, the Figure-2 panels inline, and — when the raw study
  is on the server — a **Compute** section.
- **Download / sync** — any table (CSV), figure, or fit PDF is a direct download,
  plus the per-study zip, so results reach a member's own machine. This is safe
  because they already hold server credentials.

## Running compute from the browser (Phase 2)

When `--data-root` points at the raw studies, the study page gains a **Compute**
section: *Segment (FastSurfer)*, an MRSI acquisition multi-select with *Fit
selected*, and *Fit single-voxel*. Clicking one runs the same CLIs the desktop
GUI drives (`mrsi-segment` → `mrsi-recon` per series; `mrsi-svs`), one job at a
time, streaming the live log; when it finishes the results/figures appear.

Compute needs the pipeline's tools and config **in the environment `mrsi-web`
inherits**, so set them before launching (csh syntax on svid3):

```csh
setenv LCMODEL_BINARY  /home/lcmuser/LCModel/LCModel
setenv MRSI_BASIS      /home/lcmuser/slaser_30ms_37c_no_mm_pol_Oct_22_std.basis
setenv FASTSURFER_HOME /home/lcmuser/FastSurfer
uv run --extra web --extra imaging mrsi-web \
    --data-root /home/lcmuser/MRS_data --output-root /home/lcmuser/GUI_output \
    --host 0.0.0.0 --port 8000
```

- The `imaging` extra is required for recon/segment/figures (scipy, pydicom,
  spec2nii, matplotlib).
- Single-voxel fitting needs only LCModel + the basis; MRSI fitting also needs
  FastSurfer (Segment first, then Fit) for the tissue ROIs.
- One job runs at a time; further requests queue.

Fitting stays at pipeline defaults — per-fit tuning (metabolite set, Fermi, ECC)
remains on the CLI/desktop GUI.
