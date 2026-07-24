# Installing on a remote Linux server (headless)

The command-line tools are **Qt-free**, so a server install needs no GUI toolkit,
no X11, and no system Python. Everything runs from `uv`.

## 1. Install `uv`

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

It installs to `~/.local/bin`. Verify with the **absolute path** first — this
separates "did it install?" from "is it on my PATH?":

```bash
~/.local/bin/uv --version
```

### Put `~/.local/bin` on your PATH

The installer only appends its PATH line to bash/zsh/fish startup files. If your
login shell is **csh/tcsh** (common on scanner/recon hosts) it writes nothing you
will ever source, and `uv` stays "command not found".

> **Don't use `exec $SHELL -l` to reload.** `$SHELL` is your *login* shell from
> `/etc/passwd` — it does not change when you type `bash`, so that command drops
> you back into the login shell and undoes the bash session you were in.

Check what you are actually running:

```bash
echo $SHELL      # login shell
ps -p $$         # the shell running right now
```

**bash / zsh / sh** — this session, then persist in `~/.bashrc` (or `~/.zshrc`):

```bash
export PATH="$HOME/.local/bin:$PATH"
```

**csh / tcsh** — this session, then persist in `~/.cshrc` (or `~/.tcshrc`):

```csh
set path = ( $HOME/.local/bin $path )
```

Re-source the file (`source ~/.bashrc` / `source ~/.cshrc`) or log out and back
in, then confirm:

```bash
uv --version
```

If you would rather work in bash throughout, add the `export PATH=…` line to
`~/.bashrc` and start each session with `bash -l`.

`uv` downloads a suitable Python (3.11+) itself, so you do **not** need to install
Python or use `sudo`.

## 2. Get the code

Scanner/recon hosts frequently have **no `git` and no `gh`**, and often no route to
github.com. Copying from your laptop sidesteps all of that and is the recommended
route.

> Before assuming a tool is missing, remember the PATH lesson from step 1:
> `ls -l /usr/bin/git /usr/local/bin/git /opt/*/bin/git`

### A. Copy from your laptop (recommended — no git, no gh, no GitHub access)

Run these **on your laptop**, not on the server:

```bash
rsync -av \
      --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
      --exclude '*_figures' \
      --exclude '*.docx' --exclude '*.pdf' \
      --exclude '*.png' --exclude '*.tif' --exclude '*.tiff' \
      ~/Desktop/mrsi-lcmodel-pipeline/ user@server:~/mrsi-lcmodel-pipeline/
```

> **Never copy `.venv`.** It holds platform-specific binaries and absolute paths;
> a macOS venv on Linux fails with `Exec format error (os error 8)`. Only
> `pyproject.toml` + `uv.lock` matter — `uv sync` rebuilds the environment on the
> server. If one slipped through, `rm -rf .venv` and re-run `uv sync`.

> **Keep rendered images off the server.** `rsync` does **not** honour
> `.gitignore`, so the locally-built manual (`docs/*.docx`), `docs/Quick-Guide.pdf`
> and any rendered panels (`*.png`, `*_figures/`) would otherwise be uploaded —
> those contain subject brain images and are meant to stay on your laptop. The
> `--exclude` flags above drop them; keep them in place.

If the server has no `rsync`, send a tarball over `scp` instead — the same
exclusions apply:

```bash
cd ~/Desktop
tar czf /tmp/mrsi.tgz \
    --exclude .git --exclude .venv --exclude '*_figures' \
    --exclude '*.docx' --exclude '*.pdf' \
    --exclude '*.png' --exclude '*.tif' --exclude '*.tiff' \
    mrsi-lcmodel-pipeline
scp /tmp/mrsi.tgz user@server:~/
ssh user@server 'tar xzf ~/mrsi.tgz'
```

To update later, re-run the same command — `rsync` only sends what changed.

### B. Clone from GitHub (only if the server has `git` *and* reaches github.com)

The repository is private, so the server needs read access:

```bash
# GitHub CLI device flow — paste the one-time code into a browser anywhere
gh auth login
git clone https://github.com/ralphhurd/mrsi-lcmodel-pipeline.git
```

or with a read-only deploy key:

```bash
ssh-keygen -t ed25519 -C "server-deploy" -f ~/.ssh/mrsi_deploy
cat ~/.ssh/mrsi_deploy.pub      # add in GitHub → repo → Settings → Deploy keys
git clone git@github.com:ralphhurd/mrsi-lcmodel-pipeline.git
```

(Add a matching `Host github.com` / `IdentityFile ~/.ssh/mrsi_deploy` block to
`~/.ssh/config` if the server has other keys.)

## 3. Install dependencies

`uv` needs to reach the network to fetch Python and the packages. Test that first —
locked-down hosts often cannot:

```bash
uv python install 3.12          # fails fast if there is no route out
```

**If it succeeds:**

```bash
cd mrsi-lcmodel-pipeline
uv sync --extra imaging          # analysis + figures, no GUI
```

Add `--extra dev` if you want to run the test suite. Do **not** add `--extra gui`
on a headless box — that pulls in PySide6 (~200 MB of Qt) which the CLIs never use.

**If the server has no internet**, build a wheelhouse on your laptop and copy it
over. On the laptop (matching the server's platform — see the note below):

```bash
cd ~/Desktop/mrsi-lcmodel-pipeline
uv pip compile pyproject.toml --extra imaging -o /tmp/requirements.txt
uv pip download -r /tmp/requirements.txt -d /tmp/wheelhouse
rsync -av /tmp/wheelhouse/ /tmp/requirements.txt user@server:~/wheelhouse/
```

On the server (with a Python 3.11+ already present, e.g. `uv python install` done
earlier or a system python3):

```bash
cd ~/mrsi-lcmodel-pipeline
uv venv
uv pip install --no-index --find-links ~/wheelhouse -r ~/wheelhouse/requirements.txt
uv pip install --no-index --find-links ~/wheelhouse --no-deps .
```

> Wheels are platform-specific. Download them **on a machine matching the server**
> (Linux x86-64), or pass `--python-platform x86_64-manylinux2014` /
> `--python-version 3.12` to `uv pip download` from macOS.

## 4. Copy the study data

Data is never in the repo. Send study folders over:

```bash
rsync -av ~/Desktop/mrsi_data/testcsi_test/ user@server:~/mrsi_data/testcsi_test/
```

## 5. Run

Run from **inside the project folder** (`uv run` needs `pyproject.toml` in the
current directory or a parent), and create the output folder first — `mrsi-figures`
makes its own, but `mrsi-pipeline --out` will not create a missing parent:

```bash
cd ~/mrsi-lcmodel-pipeline
mkdir -p ~/out

# Per-ROI metabolite summaries
uv run mrsi-pipeline --data-dir ~/mrsi_data/testcsi_test --scan-id testcsi53 \
    --out ~/out/testcsi53_core_results.csv

# Figure-2 panels + phase statistics
uv run mrsi-figures --data-dir ~/mrsi_data/testcsi_test --exam 32599 \
    --out-dir ~/out --export-editable
```

Figures are rendered with matplotlib's `Agg` backend, so no display is required.

### Batch over several studies

Both commands infer the study identifiers from the folder — `--scan-id` from the
segmentation filenames, `--exam` from the `<exam>_*.dicom` / `*pfile.7`
subdirectories — and `--out-dir` auto-names each output, so a batch loop needs no
bookkeeping. Point them at one folder per study:

**bash / zsh:**

```bash
for d in ~/mrsi_data/*/ ; do
  echo "=== $(basename "$d") ==="
  uv run mrsi-pipeline --data-dir "$d" --out-dir ~/out || true
  uv run mrsi-figures  --data-dir "$d" --out-dir ~/out || true
done
```

`|| true` keeps one unusable study from aborting the run.

**tcsh / csh** (the login shell on many scanner/recon hosts — no `bash` needed):

```csh
foreach d ( ~/mrsi_data/* )
  echo "=== $d:t ==="
  uv run mrsi-pipeline --data-dir $d --out-dir ~/out
  uv run mrsi-figures  --data-dir $d --out-dir ~/out
end
```

`$d:t` is the path's basename. csh does not abort the script on a failed command,
so a bad study just prints its error and the loop moves on (no `|| true` needed).
Quote `"$d"` if any study path contains spaces.

Results are self-naming either way, so nothing collides:

```
~/out/testcsi53_core_results.csv   ~/out/32599_figures/…
~/out/testcsi25_core_results.csv   ~/out/25364_figures/…
```

Pass `--scan-id` / `--exam` explicitly if a folder holds something unusual, and add
`--metabolite-set all` (etc.) to apply the same settings across the batch.

## 6. Verify

```bash
uv sync --extra imaging --extra dev
uv run pytest -q
```

Unit tests run anywhere; the integration tests skip automatically unless the
reference scan is present (point them at one with `MRSI_TEST_DATA=/path/to/scan`).

## Updating the server after code changes

The code is a copy, so pushing to GitHub does **not** change the server. Re-run the
same rsync **from your laptop** — it only sends what changed:

```bash
rsync -av \
      --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
      --exclude '*_figures' \
      --exclude '*.docx' --exclude '*.pdf' \
      --exclude '*.png' --exclude '*.tif' --exclude '*.tiff' \
      ~/Desktop/mrsi-lcmodel-pipeline/ user@server:~/mrsi-lcmodel-pipeline/
```

(Same image/manual exclusions as the first copy — `rsync` ignores `.gitignore`,
so without them the locally-built `docs/*.docx` / `docs/Quick-Guide.pdf` and any
rendered panels would be uploaded to the server.)

Then on the server, only run `uv sync` **if dependencies changed** (i.e.
`pyproject.toml` / `uv.lock` were edited) — pure code edits need nothing further.
The `.venv` is excluded, so the server environment is never clobbered by your
laptop's.

Confirm you have the version you expect, e.g.:

```bash
cd ~/mrsi-lcmodel-pipeline
uv run mrsi-pipeline --help | grep -- --out-dir     # a recent flag
```

> Symptom of a stale copy: the CLI rejects a flag it should accept
> (`unrecognized arguments: --out-dir`) or `mrsi-figures` demands `--exam` even
> though the exam is discoverable. Re-rsync to fix.

(If you cloned from GitHub instead of copying, update with `git pull` from inside
`~/mrsi-lcmodel-pipeline`, then the same conditional `uv sync`.)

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

## Troubleshooting

**`uv: Command not found` right after installing.** `~/.local/bin` is not on your
PATH — see step 1. Confirm the binary exists with `ls -l ~/.local/bin/uv`, then add
the directory using the line for your shell. Remember `exec $SHELL -l` re-runs your
*login* shell, so it will not pick up a bash-only PATH edit.

**`uv: Command not found` again after logging back in.** The PATH line went into a
file your shell does not read. bash login shells read `~/.bash_profile` (falling
back to `~/.profile`) and interactive ones read `~/.bashrc`; tcsh reads `~/.tcshrc`
or `~/.cshrc`. Put the line in the file that matches how you log in, or source one
from the other.

**`uv run` says the project needs a newer Python.** That is fine — `uv` fetches its
own interpreter; just make sure the machine can reach the network, or pre-seed with
`uv python install 3.12`.

**`Failed to query Python interpreter … Exec format error (os error 8)`.** A `.venv`
from another platform (usually your laptop) was copied in. Remove it and rebuild:
`rm -rf .venv && uv sync --extra imaging`. Add `--exclude '.venv'` to the rsync so
it does not come back.

**`git: Command not found` / `gh: Command not found`.** Common on locked-down
scanner hosts — use the copy-from-laptop route in step 2A; neither tool is needed.
Check they are not merely off-PATH first (`ls -l /usr/bin/git`).

**No network on the server.** Use the wheelhouse recipe in step 3. Once installed,
the analysis itself never needs the network.
