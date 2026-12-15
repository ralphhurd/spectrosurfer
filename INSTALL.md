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

## 5. Worked command-line example

Both analyses for one study, start to finish. The only differences between
desktop and server are the paths and the shell.

Two things to remember either way:

- Run from **inside the project folder** — `uv run` looks for `pyproject.toml` in
  the current directory or a parent.
- **Create the output folder first.** `mrsi-figures` makes its own, but
  `mrsi-pipeline --out` will not create a missing parent directory.

### Desktop (macOS / Linux, bash or zsh)

```bash
cd ~/Desktop/mrsi-lcmodel-pipeline
mkdir -p ~/Desktop/out

# per-ROI metabolite summaries
uv run mrsi-pipeline --data-dir ~/Desktop/mrsi_data/testcsi_test --scan-id testcsi53 \
    --out ~/Desktop/out/testcsi53_core_results.csv

# Figure-2 panels + phase statistics
uv run mrsi-figures --data-dir ~/Desktop/mrsi_data/testcsi_test --exam 32599 \
    --out-dir ~/Desktop/out --export-editable
```

### Headless server (Linux, tcsh — as on a scanner/recon host)

```csh
set path = ( $HOME/.local/bin $path )     # only if not yet in ~/.tcshrc
cd ~/mrsi-lcmodel-pipeline
mkdir -p ~/out

uv run mrsi-pipeline --data-dir ~/mrsi_data/testcsi_test --scan-id testcsi53 \
    --out ~/out/testcsi53_core_results.csv

uv run mrsi-figures --data-dir ~/mrsi_data/testcsi_test --exam 32599 \
    --out-dir ~/out --export-editable
```

No display is needed — figures render with matplotlib's `Agg` backend. See
[docs/server_install.md](docs/server_install.md) for the full server setup.

### What you get

```
out/
├── testcsi53_core_results.csv     per-ROI weighted metabolite ratios
└── 32599_figures/
    ├── 32599_panelA.png  32599_panelB.png  32599_panelD.png
    ├── 32599_phase_stats.csv
    └── editable/                  16-bit/float TIFFs + ImageJ RoiSet.zip
```

Copy server results back to your laptop with:

```bash
rsync -av user@server:~/out/ ~/Desktop/server_out/
```

### Batching several studies

Omit `--scan-id` / `--exam` and they are inferred from each folder; `--out-dir`
auto-names every output. So a whole batch is just:

```bash
for d in ~/mrsi_data/*/ ; do
  echo "=== $(basename "$d") ==="
  uv run mrsi-pipeline --data-dir "$d" --out-dir ~/out || true
  uv run mrsi-figures  --data-dir "$d" --out-dir ~/out || true
done
```

Each study self-names, so nothing collides —
`testcsi53_core_results.csv` + `32599_figures/`,
`testcsi25_core_results.csv` + `25364_figures/`, and so on. `|| true` keeps one
bad study from aborting the run.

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
- **`LCModel Error: basis set not found: …/slaser_30ms_37c_std.basis`**
  — the LCModel basis set is a ~10 MB binary that is **not** in this repository, so
  it has to be copied to your machine separately (ask the owner for the `.basis`
  file). The path in the error is the built-in fallback with *your* home folder in
  it; it fails because no basis is configured and none is present there. Two fixes:
  - **Simplest** — put the file at the exact path the error names, then no
    configuration is needed:
    ```bash
    mkdir -p ~/Desktop/local_lcmodel/basis-sets
    mv ~/Downloads/slaser_30ms_37c_std.basis ~/Desktop/local_lcmodel/basis-sets/
    ```
  - **Preferred** — store the file anywhere and point `$MRSI_BASIS` at it (add it to
    your login shell's profile so it persists — see *Environment variables don't
    take effect* below), or pass `--basis /path/to/file.basis` per run:
    ```bash
    echo 'export MRSI_BASIS="$HOME/basis-sets/slaser_30ms_37c_std.basis"' >> ~/.zshrc
    source ~/.zshrc
    ```
  The `_std` basis has no GSSG; the `_GSSG` alternate (same set plus GSSG, also
  reporting GSH+GSSG) and the `_2HG` alternate (same set plus a simulated 2HG) can
  sit beside it and are offered in the GUI's basis picker.
  The basis must match the acquisition (sLASER 30 ms, 37 °C, no-MM); a basis for a
  different sequence/TE/field will still fit and be wrong. See
  [docs/server_install.md](docs/server_install.md) §4 for details.
- **FastSurfer: `could not import torch`** — FastSurfer needs its own Python
  environment with `torch` (a FastSurfer dependency, not a pipeline one). Create a
  venv *inside* the FastSurfer checkout so `mrsi-segment` finds it there before
  falling back to the pipeline's env, which has no torch:
  ```bash
  cd "$FASTSURFER_HOME"           # your FastSurfer checkout
  uv venv --python 3.12
  uv pip sync requirements.txt --python .venv/bin/python
  ```
  See [docs/server_install.md](docs/server_install.md) §5.
- **macOS: leave the Anatomy tab's Device on `cpu`.** On Apple Silicon, torch
  reports the MPS GPU as available, but FastSurfer here is only wired up for `cpu`
  or `cuda` — selecting `mps` is not supported, even though it may appear to work.
- **`LCModel binary not found` on macOS** — LCModel ships no official Mac build, but
  it is free (BSD) and builds from source. On Apple Silicon without Homebrew or admin
  rights, get a Fortran compiler from conda-forge:
  ```bash
  conda create -n lcmodel-build -c conda-forge fortran-compiler compilers -y
  git clone https://github.com/eborisch/LCModel.git ~/LCModel
  conda run -n lcmodel-build gfortran -ffpe-summary=none -std=legacy -O3 \
      -static-libgfortran -static-libgcc ~/LCModel/LCModel.f -o ~/LCModel/LCModel
  ```
  `~/LCModel/LCModel` is where the pipeline looks by default (no env var needed). The
  conda compiler produces an x86-64 binary (runs under Rosetta 2), and `libquadmath`
  stays dynamically linked from the `lcmodel-build` env — so don't delete that conda
  env. See [docs/server_install.md](docs/server_install.md) §4.
- **Environment variables "don't take effect" / the GUI ignores them** — add exports
  to the profile your *login shell* actually reads: `~/.zshrc` for zsh, `~/.bash_profile`
  for bash (check with `dscl . -read ~/ UserShell` on macOS, or `echo $SHELL`). A
  `~/.zshrc` is silently ignored if your login shell is bash. After editing it,
  **relaunch the GUI from a brand-new terminal** — a window that was already open keeps
  its old environment.





