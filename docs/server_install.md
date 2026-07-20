# Installing on a remote Linux server (headless)

The command-line tools are **Qt-free**, so a server install needs no GUI toolkit,
no X11, and no system Python. Everything runs from `uv`.

## 1. Install `uv`

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL -l          # pick up the new PATH
uv --version
```

`uv` downloads a suitable Python (3.11+) itself, so you do **not** need to install
Python or use `sudo`.

## 2. Get the code

The repository is private, so the server needs read access. Pick one:

**A. GitHub CLI device flow** (no key management; works over SSH)
```bash
gh auth login          # choose GitHub.com → HTTPS → "Login with a web browser",
                       # then paste the one-time code into a browser anywhere
git clone https://github.com/ralphhurd/mrsi-lcmodel-pipeline.git
```

**B. Deploy key** (best for an unattended box — read-only, repo-scoped)
```bash
ssh-keygen -t ed25519 -C "server-deploy" -f ~/.ssh/mrsi_deploy
cat ~/.ssh/mrsi_deploy.pub      # add in GitHub → repo → Settings → Deploy keys
git clone git@github.com:ralphhurd/mrsi-lcmodel-pipeline.git
```
(Add a matching `Host github.com / IdentityFile ~/.ssh/mrsi_deploy` block to
`~/.ssh/config` if the server has other keys.)

**C. No git at all** — copy a snapshot from your laptop:
```bash
rsync -av --exclude .venv --exclude '*_figures' \
      ~/Desktop/mrsi-lcmodel-pipeline/ user@server:~/mrsi-lcmodel-pipeline/
```

## 3. Install dependencies

```bash
cd mrsi-lcmodel-pipeline
uv sync --extra imaging          # analysis + figures, no GUI
```

Add `--extra dev` if you want to run the test suite. Do **not** add `--extra gui`
on a headless box — that pulls in PySide6 (~200 MB of Qt) which the CLIs never use.

## 4. Copy the study data

Data is never in the repo. Send study folders over:

```bash
rsync -av ~/Desktop/testcsi_test/ user@server:~/data/testcsi_test/
```

## 5. Run

```bash
# Per-ROI metabolite summaries
uv run mrsi-pipeline --data-dir ~/data/testcsi_test --scan-id testcsi53 \
    --out ~/out/testcsi53_core_results.csv --qc ~/out/testcsi53_qc.csv

# Figure-2 panels + phase statistics
uv run mrsi-figures --data-dir ~/data/testcsi_test --exam 32599 \
    --out-dir ~/out --export-editable
```

Figures are rendered with matplotlib's `Agg` backend, so no display is required.

### Batch over several studies

```bash
for d in ~/data/*/ ; do
  exam=$(basename "$d" | grep -oE '[0-9]{4,}') || continue
  uv run mrsi-figures --data-dir "$d" --exam "$exam" --out-dir ~/out || true
done
```

## 6. Verify

```bash
uv sync --extra imaging --extra dev
uv run pytest -q
```

Unit tests run anywhere; the integration tests skip automatically unless the
reference scan is present (point them at one with `MRSI_TEST_DATA=/path/to/scan`).

## Running the GUI remotely (optional)

The GUI is not needed for any analysis, but if you want it:

```bash
uv sync --extra gui --extra imaging
sudo apt-get install -y libgl1 libegl1 libxkbcommon0 libdbus-1-3 libxcb-cursor0
ssh -X user@server            # or -Y on macOS clients
uv run python -m mrsi_pipeline.ui.app
```

X11 forwarding of a Qt app over a slow link is sluggish; a VNC/xpra session on the
server is usually better. Simplest of all: run the CLI on the server and copy the
PNG/CSV output back with `rsync`.

If the `gui` extra is missing, importing the GUI raises a message telling you the
command to install it — the CLIs are unaffected.
