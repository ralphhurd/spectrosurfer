# Installation

> **First-time collaborators — start here.** This is a **private** repository.
> Before you can download the code you must (1) be added as a collaborator by the
> owner, and (2) **accept the invitation** — check your email for a GitHub invite,
> or go to https://github.com/ralphhurd/mrsi-lcmodel-pipeline while signed in and
> click **Accept**. Until you accept, the repo page shows a 404 and downloads
> fail. Not sure if you were added? Ask the owner (ralphhurd).

You do **not** need Python installed already. This project uses
[`uv`](https://docs.astral.sh/uv/), which downloads the correct Python version
for you. On a fresh machine the whole setup is three steps: install `uv`, get the
code, and run one command.

All commands below are typed into a **terminal** (macOS: *Terminal.app*;
Windows: *PowerShell*).

---

## 1. Install `uv`

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
(macOS users with Homebrew can instead run `brew install uv`.)

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal afterwards, then confirm it worked:
```bash
uv --version
```

---

## 2. Get the code

This is a **private** repository, so you must first be added as a collaborator
(ask the owner) and be signed in to GitHub. Two ways:

**A. Download a ZIP (simplest, no git needed)**
On the GitHub repo page → green **Code** button → **Download ZIP** → unzip it.

**B. Clone with git**
```bash
git clone https://github.com/ralphhurd/mrsi-lcmodel-pipeline.git
```
If git isn't installed, macOS will offer to install the Command Line Tools the
first time you run `git`; on Windows, install [Git for Windows](https://git-scm.com/download/win).

Then move into the project folder:
```bash
cd mrsi-lcmodel-pipeline
```

---

## 3. Install dependencies

From inside the project folder:
```bash
uv sync --extra gui --extra imaging
```
This automatically fetches a suitable Python (3.11+) and installs the app, its
desktop GUI (`gui`) and the imaging features (`imaging`) (it may take a minute the first time). No separate Python install
required.

---

## 4. Run it

**Graphical app (recommended):**
```bash
uv run python -m mrsi_pipeline.ui.app
```
Set the **Data directory** and **Scan id**, choose a metabolite set, and click
**Run**. Use **Load config…** to open a saved settings file.

**Command line:**
```bash
uv run mrsi-pipeline --data-dir /path/to/scan --scan-id testcsi53 --out results.csv
# or from a saved config file:
uv run mrsi-pipeline --config config.example.toml
# see all options:
uv run mrsi-pipeline --help
```

---

## Updating to the latest version

If you cloned with git:
```bash
cd mrsi-lcmodel-pipeline
git pull
uv sync
```
If you downloaded a ZIP, download the newer ZIP and re-run `uv sync`.

---

## Troubleshooting

- **`uv: command not found`** — reopen the terminal after step 1 (the installer
  updates your `PATH`).
- **`git: command not found`** — use the ZIP download (step 2A) instead.
- **GitHub asks for a password and rejects it** — GitHub no longer accepts account
  passwords on the command line. Use the ZIP download, or set up
  [`gh`](https://cli.github.com/) and run `gh auth login` once.
- **Linux: the GUI won't start** with a Qt/`xcb` error — install the system Qt
  libraries, e.g. on Debian/Ubuntu:
  `sudo apt-get install libgl1 libegl1 libxkbcommon0 libdbus-1-3`.
- **Nothing appears / data errors** — make sure the folder contains
  `<scan_id>_r_subcort_fixed.csv` and one or more
  `<scan_id>_percentages_<region>.txt` files (see [`data/README.md`](data/README.md)).





