# Installing on a remote Linux server (headless)

The command-line tools are **Qt-free**, so a server install needs no GUI toolkit,
no X11, and no system Python. Everything runs from `uv`.

**Two external tools are separate installs, and each is needed only for some of
the commands:** LCModel, which turns spectra into numbers
([§4](#4-lcmodel-only-if-you-will-fit-spectra)), and FastSurfer, which turns the
T1 into anatomy ([§5](#5-fastsurfer-only-if-you-will-segment-t1s)). They are
independent of each other. If you only need per-ROI summaries and Figure-2 panels
from fits and tissue fractions made elsewhere, skip both entirely.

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

**Also copy `mrs-core`, next to it.** Since 0.10.x the recon and LCModel core
(ECC, HSVD, PWS, alignment, `.RAW`/`.tab`/`.coord`, the runner) lives in the
shared `mrs-core` package, which `pyproject.toml` finds at `../mrs-core`. It must
sit beside `mrsi-lcmodel-pipeline` on the server too, or `uv sync` fails:

```bash
rsync -av \
      --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
      --exclude '.pytest_cache' --exclude '.DS_Store' \
      ~/Desktop/mrs-core/ user@server:~/mrs-core/
```

Copy both on every update: a change to either one changes the recon.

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

## 4. LCModel (only if you will fit spectra)

### Do you need it?

| command | needs LCModel | what it does |
|---|---|---|
| `mrsi-pipeline` | **no** | joins tissue fractions to an existing LCModel CSV |
| `mrsi-figures` | **no** | Figure-2 panels A/B/D from T1 + phase map + P-file |
| `mrsi-segment` | **no** (needs *FastSurfer* — §5) | T1 → labels → tissue fractions + panel E |
| `mrsi-sim-pfile` | **no** | writes a simulated study as a P-file |
| `mrsi-recon` | **yes** | P-file → recon → per-voxel fits → the CSV + panel C |
| `mrsi-region` | **yes** | regional (summed-voxel) fits |
| `mrsi-truth`, `mrsi-bias` | **yes** | forward-model study |

⚠️ **There are two external tools, and they are needed at opposite ends.**
LCModel turns spectra into numbers (§4); FastSurfer turns the T1 into anatomy
(§5). They are independent — a host can have either, both, or neither, and what
it can do follows from the table above. Neither is bundled with this repository,
for the same reason: both are large, and pinning them inside the package would
make every install pay for them.

The split is clean: **LCModel is what turns spectra into numbers, and everything
downstream of the CSV runs without it.** A site that receives finished CSVs needs
no LCModel at all.

### It is free software

LCModel (Stephen Provencher) is **BSD 3-clause licensed** and was released as
free software — there is no licence to buy and no per-site key to request. It is
not bundled with this repository; install it separately:

```bash
git clone https://github.com/eborisch/LCModel.git ~/LCModel
```

That mirror carries Provencher's source, the manual (`LCModel.pdf`), the licence,
and a `linux_binaries` branch of upstream's pre-compiled 64-bit Linux binaries.

**Build from source** (one command, no root, ~1 minute):

```bash
cd ~/LCModel
make                     # gfortran -ffpe-summary=none -std=legacy -O3 LCModel.f -o LCModel
./LCModel < /dev/null    # prints its banner and exits; proves it runs
```

`make FC=<compiler>` if `gfortran` is absent and you have another Fortran
compiler. If the server has no compiler at all, take the pre-built binary
instead:

```bash
cd ~/LCModel && git checkout linux_binaries
```

That branch holds upstream's installer and `lcm-core.txz`; the executable inside
it is `.lcmodel/bin/lcmodel`. If the server has neither a compiler **nor** a
route to GitHub, extract it on a machine that has the clone and copy just that
one file over — it is statically linked, so it needs nothing else:

```bash
git -C ~/LCModel show origin/linux_binaries:lcm-core.txz > /tmp/lcm-core.txz
tar xJf /tmp/lcm-core.txz -C /tmp .lcmodel/bin/lcmodel
rsync -av --rsync-path="mkdir -p ~/LCModel && rsync" \
      /tmp/.lcmodel/bin/lcmodel user@server:~/LCModel/LCModel
```

> `rsync` does not create the destination's parent directory, which is what the
> `--rsync-path` trick above is for. Without it you get
> `change_dir "…/LCModel" failed: No such file or directory`.

⚠️ **That binary is Linux x86-64 only.** A compiled LCModel does not travel
between platforms — see [the table under *Sharing*](#if-they-do-want-to-fit-spectra)
before sending one to a laptop.

### Where the pipeline looks for it

`$LCMODEL_BINARY` if set, otherwise **`~/LCModel/LCModel`** — so cloning to
`~/LCModel` and building in place needs no configuration. To put it elsewhere:

```bash
export LCMODEL_BINARY=/opt/lcmodel/bin/LCModel     # bash/zsh
setenv LCMODEL_BINARY /opt/lcmodel/bin/LCModel     # csh/tcsh
```

`mrsi-recon --lcmodel /path/to/LCModel` overrides both for one run. A missing
binary fails immediately with the path it tried, not deep inside a fit.

### The basis set

**This is the part people forget.** LCModel needs a basis set matching the
sequence, and it is *not* in this repository — it is a ~10 MB binary file that
must be copied across with the code:

```bash
rsync -av ~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_{std,GSSG,2HG}.basis \
      user@server:~/basis-sets/
```

`_std` is the standard basis (no GSSG) and the default; `_GSSG` is the same set plus GSSG,
offered in the GUI's basis picker, and a fit with it reports GSH, GSSG and GSH+GSSG
(0.12.0); `_2HG` adds a simulated 2HG entry for glioma studies (0.12.1). Keep them all in
the folder `$MRSI_BASIS_DIR` points at.

Point the tools at it with `$MRSI_BASIS`, or per-run with `--basis`:

```bash
export MRSI_BASIS=~/basis-sets/slaser_30ms_37c_std.basis
```

> ⚠️ The built-in fallback is a **macOS Desktop path** from the development
> machine and will not exist anywhere else. Set `$MRSI_BASIS` (or pass `--basis`)
> on any other host, or the first fit fails with `basis set not found`.

> ⚠️ **The basis must match the acquisition.** The shipped default is
> sLASER 30 ms, 37 °C, no MM (`slaser_30ms_37c_no_mm_pol`) — the macromolecule
> and lipid components come from LCModel's own internal simulation, not the
> basis. A basis for a different sequence, TE or field strength will fit, and
> will be wrong.

### The licence key

The control files carry `KEY = 210387309`, taken from the lab's reference
control file, and it works with the free distribution. If a new install ever
rejects it, the key is a single field in `lcmodel/control.py` (`DEFAULT_KEY`) —
substitute the one your installation reports rather than editing every control.

### Verify the whole chain

```bash
cd ~/mrsi-lcmodel-pipeline
uv run mrsi-recon --data-dir ~/mrsi_data_sims/testcsi_sim --out-dir ~/out_sims
```

`testcsi_sim` is the simulated study whose answer is known, so this checks the
reader, the recon, LCModel and the basis in one command. Expect NAA ≈ 1.11 and
Glu ≈ 0.78 against Cre+PCr (see the manual's *Simulated study* section). If the
numbers are wildly off, suspect the basis before the code.

## 5. FastSurfer (only if you will segment T1s)

### Do you need it?

Only `mrsi-segment` uses it. Skip this section if the tissue-fraction
`.txt` files will be produced elsewhere and copied in — but note that producing
them here is the point of the August 2026 work: it is what lets a study be
completed from a T1, a phase map and a P-file alone.

### Only the segmentation module, and it needs no FreeSurfer licence

We run `FastSurferCNN/run_prediction.py`, never the surface stream. Three
consequences worth knowing before you start:

* **No licence.** The FreeSurfer licence covers surface reconstruction, which we
  do not run. There is nothing to request and nothing to install a key for.
* **DKT parcellation.** Cortical insula comes out of the same pass as the five
  subcortical structures. `aseg`-only tools (SynthSeg, FSL FIRST) cannot supply
  insula, which is why they are not alternatives here.
* **About two minutes on CPU** for a 1 mm T1 — three planes, roughly 36 s each.
  A GPU is nice but not needed.

### Install

```bash
cd ~
git clone https://github.com/Deep-MI/FastSurfer.git
cd FastSurfer
uv venv --allow-existing      # its own venv: FastSurfer pins torch/numpy
                              # versions that need not match this package's.
                              # --allow-existing so a re-run after an
                              # interrupted install resumes instead of dying
uv pip install --torch-backend=cpu -r requirements.txt      # CPU host
# uv pip install --torch-backend=auto -r requirements.txt   # host with a GPU
```

> ⚠️ **`--torch-backend` matters on Linux, and only on Linux.** `requirements.txt`
> pins `torch==2.7.1` but deliberately leaves the *wheel variant* unpinned. On a
> Linux host the default resolution is the **CUDA** build, which drags in the
> `nvidia-*` runtime packages: about **2–3 GB** installed, versus ~200 MB for the
> CPU wheel, and all of it useless on a machine with no GPU. macOS has only one
> wheel, so this never appears there — do not carry a working Mac command over
> unchanged. Use `auto` if the host really does have a GPU; check with
> `nvidia-smi`.

The network checkpoints (~64 MB) download on first use; on a host with no route
out, copy `~/FastSurfer/checkpoints/` from a machine that has run it once.

<details>
<summary>Host with no route out at all</summary>

Send the checkout and the checkpoints, but **never the `.venv`** — it holds
compiled, platform-specific wheels, so a macOS-arm64 venv is inert on a
Linux-x86_64 server. It is also the bulk of the size: of ~925 MB installed,
~824 MB is the venv, 64 MB the checkpoints and only ~37 MB the code.

```bash
rsync -av --exclude .venv ~/Desktop/FastSurfer/ user@host:~/FastSurfer/
```

The venv must then be built on the host, which needs PyPI. If that is also
unreachable, stage the wheels from a machine with the *same OS and architecture*:

```bash
uv pip download --torch-backend=cpu -r requirements.txt -d wheels/   # matching host
rsync -av wheels/ user@host:~/FastSurfer/wheels/
# on the host:
uv venv && uv pip install --no-index --find-links wheels -r requirements.txt
```
</details>

> **Its venv is deliberately separate.** `mrsi-segment` locates and runs that
> interpreter itself, so the two dependency sets never have to be reconciled.
> Do not install FastSurfer into this project's `.venv`.

### Where the pipeline looks for it

In order: `$FASTSURFER_HOME`, then `~/Desktop/FastSurfer`. Set the variable if
the checkout is anywhere else — the same pattern as `$MRSI_BASIS` for LCModel:

```bash
echo 'setenv FASTSURFER_HOME ~/FastSurfer' >>! ~/.tcshrc     # tcsh
echo 'export FASTSURFER_HOME=$HOME/FastSurfer' >> ~/.bashrc  # bash
```

`--fastsurfer /path` overrides both for a single run.

### GPU

`--device cuda` on a host that has one; `cpu` is the default. **`mps` (Apple
Metal) is not a supported FastSurfer device** — do not pass it hoping for
acceleration on a Mac, GPU cores or not. The device is a parameter rather than a
constant precisely so a GPU host can be adopted later with no code change.

- **For the web server,** start `mrsi-web --device cuda` (or `auto`): every
  segmentation started from the browser then uses the GPU
  (`web_server.md`).
- **On the desktop GUI,** the Anatomy tab preselects cuda when `nvidia-smi`
  lists a GPU.
- **Check the PyTorch first.** A Blackwell card (e.g. RTX PRO 2000) needs a
  PyTorch built for CUDA 12.8 or later; an older one installs fine and fails
  at the first segmentation:
  ```bash
  "$FASTSURFER_HOME"/venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```

### Verify

```bash
cd ~/mrsi-lcmodel-pipeline
uv run mrsi-segment --data-dir ~/mrsi_data/testcsi_test --out-dir ~/out
```

Expect one `testcsi53_percentages_<region>.txt` per region plus
`32599_figures/32599_panelE.png`. **Look at panel E** — it puts the labels, the
analyzed sub-voxel grid and the PRESS box on one picture, which is the only
practical check that the anatomy is where the spectra are. A plausible-looking
table of fractions cannot tell you that.

The labelled volume is cached in `<out-dir>/testcsi53_seg/`, so a second run
re-projects in seconds. Pass `--resegment` to force the slow stage.

⚠️ **Feed it the raw T1, never a resliced one.** FreeSurfer conforms internally,
so a resliced input is interpolated twice and small structures pay for it. The
projection samples in the MRSI frame and handles obliquity by construction, so
reslicing to suit it would degrade the segmentation to solve a problem we do not
have. `docs/segmentation-local.md` has the full account — including why this is
the most likely explanation for another site's files disagreeing with ours on an
oblique study but not an orthogonal one.

## 6. Copy the study data

Data is never in the repo. Send study folders over:

```bash
rsync -av ~/Desktop/mrsi_data/testcsi_test/ user@server:~/mrsi_data/testcsi_test/
```

**Real studies and simulations live in separate trees and batch separately**,
because they need different commands:

| tree | holds | its batch runs |
|---|---|---|
| `~/mrsi_data` | real studies (T1 + phase map + P-file) | recon → pipeline → figures |
| `~/mrsi_data_sims_reduced` | the 15-cell QC subset (P-file only) | **recon only**, then the truth check |
| `~/mrsi_data_sims` | the full 60-cell study matrix | recon only; not part of routine work |

`mrsi-figures` cannot run on a simulation — there is no T1 and no phase map — so
keeping the trees apart means neither loop has to skip studies or tolerate
failures it should not have provoked.

⚠️ **Copy individual simulations, not the tree.** Each is ~257 MB, and a full
linewidth × noise × seed matrix is ~15 GB.

## 7. Run

Run from **inside the project folder** (`uv run` needs `pyproject.toml` in the
current directory or a parent), and create the output folder first — `mrsi-figures`
makes its own, but `mrsi-pipeline --out` will not create a missing parent:

```bash
cd ~/mrsi-lcmodel-pipeline
mkdir -p ~/out

# Recon + fit: P-file -> per-voxel LCModel fits -> the CSV + panel C.
# NEEDS LCModel (§4). Everything below consumes its output, so this runs first.
uv run mrsi-recon --data-dir ~/mrsi_data/testcsi_test --out-dir ~/out --workers 12

# Anatomy: T1 -> labels -> per-sub-voxel tissue fractions + panel E.
# NEEDS FastSurfer (§5). Skip it if the .txt files were produced elsewhere.
uv run mrsi-segment --data-dir ~/mrsi_data/testcsi_test --out-dir ~/out

# Per-ROI metabolite summaries
uv run mrsi-pipeline --data-dir ~/mrsi_data/testcsi_test --out-dir ~/out

# Figure-2 panels + phase statistics
uv run mrsi-figures --data-dir ~/mrsi_data/testcsi_test --exam 32599 \
    --out-dir ~/out --export-editable
```

⚠️ **Give every command the same `--out-dir`.** That is where each step looks for
what the previous one produced: `mrsi-pipeline` reads the CSV `mrsi-recon` wrote
and the region files `mrsi-segment` wrote. The study directory holds only what
came off the scanner and is never written to. Point one step somewhere else and
you get `no LCModel CSV found`, or — worse, because it is not an error — a run
that quietly summarises fewer regions than you have.

Figures are rendered with matplotlib's `Agg` backend, so no display is required.

`--workers` is the number of parallel LCModel processes; one per core is fine, and
the 81 sub-voxel fits dominate the runtime. Skip `mrsi-recon` if the study already
has an LCModel CSV — the other two commands only need that file.

### Batch over several studies

Every command infers the study identifiers from the folder — `--scan-id` from
the segmentation filenames, `--exam` from the `<exam>_*.dicom` / `*pfile.7`
subdirectories — and `--out-dir` auto-names each output, so a batch loop needs no
bookkeeping. Point them at one folder per study:

**bash / zsh:**

```bash
for d in ~/mrsi_data/*/ ; do
  echo "=== $(basename "$d") ==="
  uv run mrsi-recon    --data-dir "$d" --out-dir ~/out --workers 8 || true
  uv run mrsi-segment  --data-dir "$d" --out-dir ~/out || true
  uv run mrsi-pipeline --data-dir "$d" --out-dir ~/out || true
  uv run mrsi-figures  --data-dir "$d" --out-dir ~/out || true
done
```

`|| true` keeps one unusable study from aborting the run.

**tcsh / csh** (the login shell on many scanner/recon hosts — no `bash` needed):

```csh
foreach d ( ~/mrsi_data/* )
  echo "=== $d:t ==="
  uv run mrsi-recon    --data-dir $d --out-dir ~/out --workers 8
  uv run mrsi-segment  --data-dir $d --out-dir ~/out
  uv run mrsi-pipeline --data-dir $d --out-dir ~/out
  uv run mrsi-figures  --data-dir $d --out-dir ~/out
end
```

> ⚠️ **The order is not cosmetic.** `mrsi-recon` writes the LCModel CSV and
> panel C; `mrsi-segment` writes the region files and panel E; `mrsi-pipeline`
> consumes both. A loop missing the recon produces no fits at all on a fresh
> study. A loop missing the segment step is the more insidious one: it summarises
> whatever region files happen to be lying in the study directory — possibly none
> — and reports that as a *warning*, not an error, so the exit code stays 0 and
> the loop looks healthy. Read the output, not the status.
>
> Drop the `mrsi-segment` line on a host without FastSurfer (§5); the region
> files then have to arrive some other way.

Segmentation is cached per study, so re-running a batch does not re-segment — a
second pass costs seconds per study instead of minutes.

**Simulations batch on their own**, with no `mrsi-figures` step to fail. Point
this at the **reduced** set — that is the distributable subset and the one to run
routinely:

```bash
for d in ~/mrsi_data_sims_reduced/*/ ; do
  echo "=== $(basename "$d") ==="
  uv run mrsi-recon --data-dir "$d" --out-dir ~/out_sims_reduced --workers 8 || true
done
```

A separate `--out-dir` keeps simulated results from mixing with real ones. Each
cell carries its own scan id, so nothing collides within it.

Then check the answers, which are known:

```bash
uv run python scripts/check_sim_truth.py --out-dir ~/out_sims_reduced \
    --truth ~/truth/testcsi53_sum_truth.json
```

### Does the LCModel version matter? Measured: no.

Three versions were in play at once — a laptop built **6.3-1N** from source,
upstream's pre-compiled Linux binary is **6.3-1R**, and the server already had
**6.3-1J** installed. Since the pipeline only ever looks at
`$LCMODEL_BINARY` or `~/LCModel/LCModel`, a system install elsewhere is never
consulted; the manifest records which binary and version actually ran.

The reduced set makes the comparison exact: the same cells, byte-identical
inputs, same basis and settings on both machines, so the **only** difference in
the chain is the fitter. Over 75 paired rows (5 cells × 3 regions × 5
metabolites), 6.3-1R against 6.3-1N:

| | result |
|---|---|
| rows identical to 1e-9 | **70 / 75** |
| the 5 that differ | all **MYO**, at most **0.14 bias points** |
| NAA, Glu, GPC+Pch | exactly zero difference |
| S/N and fitted FWHM | identical on every cell |

For scale, MYO's real linewidth effect is 6.8 points and seed-to-seed scatter is
8.3 — so a 0.14-point version difference is about a fiftieth of either and
cannot move a conclusion. **Results from the two are poolable; rebuilding to
match buys nothing measurable.**

⚠️ Scope: 5 cells at 0.03 ppm, which is how far that run had reached. And it is
consistent that the only differences are in MYO — the least well-conditioned of
the gated four, so the first place any numerical difference between builds would
show.

> ⚠️ **The truth file has to be on the server too** — it is 1.2 kB and is *not*
> in the repository, so it is the piece people forget. Along with the basis set
> and LCModel, the QC needs four things present:
>
> | needs | where | note |
> |---|---|---|
> | the reduced set | `~/mrsi_data_sims_reduced` | ~3.8 GB, `rsync` it |
> | the basis set | `~/basis-sets/…basis` | ~10 MB, not in the repo |
> | the truth JSON | `~/truth/…_truth.json` | 1.2 kB, not in the repo |
> | LCModel | `~/LCModel/LCModel` | §4; without it every fit fails |

### Driving the whole thing over `ssh`

A one-shot `ssh host 'command'` sources **no** startup file, so `uv` and
`$MRSI_BASIS` are both missing (see Troubleshooting). Pipe a POSIX script in and
name every path explicitly:

```bash
ssh user@server 'sh -s' <<'SH'
UV=$HOME/.local/bin/uv
BASIS=$HOME/basis-sets/slaser_30ms_37c_std.basis
cd $HOME/mrsi-lcmodel-pipeline || exit 1
mkdir -p $HOME/out_sims_reduced
for d in $HOME/mrsi_data_sims_reduced/*/ ; do
  echo "=== $(basename $d) ==="
  $UV run mrsi-recon --data-dir "$d" --out-dir $HOME/out_sims_reduced \
      --basis "$BASIS" --workers 8 || true
done
$UV run python scripts/check_sim_truth.py \
    --out-dir $HOME/out_sims_reduced \
    --truth $HOME/truth/testcsi53_sum_truth.json
SH
```

`--basis` is given explicitly rather than relying on `$MRSI_BASIS`, for the same
reason: the variable is set in a startup file the remote command never reads.

The script exits non-zero on a FAIL, so it can gate a deployment. Expect it to
take longer than the **5.5 minutes it takes on 18 workers** — the recon is
CPU-bound and scanner hosts usually have fewer cores, so set `--workers` to the
core count and scale the expectation with it.

That is the **install QC**: it asks whether *this* install returns what went in,
rather than whether two installs happen to agree — which is what you want when
the far end is one you cannot debug. 15 cells, ~3.8 GB, **5.5 minutes** on 18
workers. The full
`~/mrsi_data_sims` matrix (60 cells, ~15 GB, hours) exists for study work, not
for routine checking.

> **Five seeds per linewidth, one noise level — deliberately.** A single-seed
> cell is one draw, not an estimate: individual seeds reach 23.6 % bias where
> 5-seed medians reach 15.7 %, so a one-seed subset false-fails a gate set on
> medians. Seeds buy reliability; extra conditions do not.

Two consequences of having the recon in the loop. It is the **slow** step — 81
sub-voxel fits per study against seconds for the other two — so set `--workers`
to suit the machine. And it needs **LCModel and a basis set** (§4): where those
are absent the recon line fails, `|| true` carries the loop on, and the remaining
two steps still work from CSVs produced elsewhere. That is the intended
behaviour on an analysis-only host, not a misconfiguration.

> Running a whole batch over `ssh host 'command'`? Startup files are not sourced,
> so `uv` and `$MRSI_BASIS` will be missing — pipe a POSIX script in instead:
> `ssh user@server 'sh -s' <<'SH' … SH`, using `$HOME/.local/bin/uv` and an
> explicit `--basis`. See Troubleshooting.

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

## 8. Verify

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
rsync -av --exclude '.git' --exclude '.venv' --exclude '__pycache__' \
      ~/Desktop/mrs-core/ user@server:~/mrs-core/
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

## Sharing to another laptop, or to a site without LCModel or FastSurfer

### What the other end actually needs

The pipeline has two natural handoff points, one per external tool: the LCModel
CSV, and the tissue-fraction `.txt` files.

| you send | they can run | they need |
|---|---|---|
| the repo + a study folder with its `_r_subcort.csv` **and** `_percentages_*.txt` | `mrsi-pipeline`, `mrsi-figures` | `uv` only |
| the repo + a study folder with its `_r_subcort.csv` but **no** tissue fractions | the above, **plus** `mrsi-segment` | `uv` + FastSurfer |
| the repo + a study folder with only a **P-file** and a T1 | everything | `uv` + LCModel + a basis set + FastSurfer |

So **a site missing either tool is not blocked** — it is blocked only from
*producing* that tool's output. Send finished CSVs and finished tissue fractions
and it can do every remaining step: ROI joins, gating, tissue-weighted
aggregation, Figure-2 panels, phase statistics.

⚠️ **Tissue fractions you send are not interchangeable with ones they generate.**
Two segmenters — or two versions of one — disagree at structure boundaries, and
on an *oblique* prescription the disagreement is large enough to matter, because
some pipelines reslice the T1 to suit their projection. If a site will generate
its own, that is fine, but do not pool its ROI results with yours without
checking; `docs/segmentation-local.md` records how the two were reconciled here
and what switching cost (under 4 % on the endpoints). To hand over a
segmentation for them to *use* rather than reproduce, name the files
`<scan>_percentages_<region>_external.txt` in the study folder: they are picked
up only when nothing has been segmented locally, and step aside on the first
`mrsi-segment` run.

### Setting up a second machine

Same three steps as the server, minus the headless caveats:

1. Install `uv` (§1) and copy or clone the repo (§2).
2. `uv sync --extra imaging --extra gui` — add `gui` on a laptop; you want it there.
3. If they will fit spectra, install LCModel and a basis set (§4). If not, skip it.
4. If they will segment T1s, install FastSurfer (§5). If not, skip it — and send
   the tissue-fraction `.txt` files with the study.

macOS and Linux both work; `uv` fetches its own Python either way. Nothing in the
analysis path is platform-specific — but **never copy a `.venv` between machines**
(see the warning in §2A).

### Sending a study for someone else to analyse

Send the study folder. Tissue-fraction `.txt` files and the LCModel `.csv` are
small; the P-file is ~257 MB and the DICOMs are large, so include them only if the
other end needs to re-recon, re-segment or make figures.

⚠️ **Both small files now live in the output root, not the study folder** — the
study folder holds only what came off the scanner. So an analysis-only handoff
copies from *two* places:

```bash
# Analysis only — a few hundred kB
rsync -av --include '*_percentages_*.txt' --include '*_r_subcort*.csv' \
      --exclude '*' ~/Desktop/out/ them:~/mrsi_data/testcsi_test/
# plus any non-anatomical regions, which stay with the study:
rsync -av --include '*_percentages_*3x3.txt' \
      --exclude '*' ~/Desktop/mrsi_data/testcsi_test/ them:~/mrsi_data/testcsi_test/

# Everything, including the P-file and DICOMs
rsync -av ~/Desktop/mrsi_data/testcsi_test/ them:~/mrsi_data/testcsi_test/
```

> ⚠️ **Study folders hold subject data.** The repository holds none by design, and
> the rsync exclusions in §2 keep rendered brain panels and the built manual off
> other machines. Sending study folders is a separate decision from sending code —
> make it under whatever governance the data sits under, not by habit.

### If they do want to fit spectra

Point them at §4. LCModel is free (BSD 3-clause), builds from source with one
`make`, and pre-built Linux binaries exist — so "this site has no LCModel" is a
half-hour problem, not a licensing one. They will also need **your basis set**:
it is not in the repository, and fits made against a different basis are not
comparable with yours.

**A compiled binary only travels within a platform**, so what you can send
depends on what they run:

| their machine | send a binary? | why |
|---|---|---|
| **Linux x86-64** | **yes** | upstream's build is *statically linked* — nothing to satisfy, drop it in and run |
| **macOS, Apple Silicon** | only if they also have Homebrew `gcc` | a normal `make` build links against `/opt/homebrew/…/libgfortran.5.dylib` and `libquadmath.0.dylib` |
| **macOS, Intel** | **no** | an Apple Silicon build is `arm64`; it will not run |
| Windows | no | no build in this distribution |

**Linux is a copy; macOS is a one-minute build.** For a Mac, the honest advice is
`brew install gcc && make` on their own machine rather than sending anything.

If you *do* want a Mac binary that travels, bake the runtime in:

```bash
cd ~/LCModel
gfortran -ffpe-summary=none -std=legacy -O3 \
         -static-libgfortran -static-libgcc LCModel.f -o LCModel-portable
```

That leaves only `libSystem` (which macOS cannot avoid), so it runs on any Apple
Silicon Mac without Homebrew — still `arm64` only.

Check what you have before assuming:

```bash
file ~/LCModel/LCModel        # Mach-O arm64 / ELF 64-bit x86-64 / …
otool -L ~/LCModel/LCModel    # macOS: what it needs at runtime
ldd    ~/LCModel/LCModel      # Linux: "not a dynamic executable" = static, portable
```

### Checking two installs agree

Send `testcsi_sim` — the simulated study — and have both ends run it:

```bash
uv run mrsi-recon --data-dir ~/mrsi_data_sims/testcsi_sim --out-dir ~/out_sims
```

Its answer is known, so the two installs can be compared against the truth rather
than against each other. This catches a wrong basis, a different LCModel build, or
a stale copy of the code in one command.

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

**`uv: Command not found` — but only over `ssh host 'command'`, while an
interactive login works.** These are different shells. A one-shot remote command
may not source `~/.cshrc` / `~/.tcshrc` / `~/.bashrc` at all, so **nothing** you
put in a startup file is in effect: not the `uv` PATH entry, and not
`$MRSI_BASIS`. The two symptoms have one cause, and editing the startup file
again will not fix either.

Use absolute paths and explicit flags for remote one-liners:

```bash
ssh user@server 'cd ~/mrsi-lcmodel-pipeline && ~/.local/bin/uv run mrsi-recon \
    --data-dir ~/mrsi_data/testcsi_test --out-dir ~/out \
    --basis ~/basis-sets/slaser_30ms_37c_std.basis'
```

The startup-file entries are still worth having — they apply when you log in and
work at the prompt. It is only the `ssh host 'cmd'` form that skips them.

**csh/tcsh quirks that bite when scripting a remote host.** Two, both of which
look like something else:

* **`>>` will not create a missing file** — `echo … >> ~/.cshrc` fails with
  `No such file or directory` if `.cshrc` does not exist yet. Use `>>!`.
* **Referencing an undefined variable aborts the whole command line.** So
  `ssh host 'echo $MRSI_BASIS; ls -l …'` prints `MRSI_BASIS: Undefined variable.`
  and silently runs *none* of the rest. Use `printenv MRSI_BASIS`, which returns
  empty instead of aborting — otherwise a diagnostic command hides the very
  thing you are diagnosing.
* **`$(…)` command substitution is not csh** — it wants backticks. A perfectly
  ordinary `ssh host 'head -1 $(ls …)'` dies with `Illegal variable name.`,
  because csh reads `$(` as the start of a variable.

> 🔑 **The general fix for all three is the same: stop writing for the remote
> shell.** Pipe a POSIX script in — `ssh user@server 'sh -s' <<'SH' … SH` — and
> the local syntax you already know applies, with no csh quoting rules, no
> `>>!`, and no aborting on an unset variable. Use it for anything longer than a
> single word.

**`LCModel binary not found at …`.** LCModel is a separate install (§4). Either
clone and `make` it at `~/LCModel`, or set `$LCMODEL_BINARY` to where yours is.

**`FastSurfer not found at …`.** FastSurfer is a separate install (§5). Clone it
and set `$FASTSURFER_HOME`, or pass `--fastsurfer`. No FreeSurfer licence is
needed for the segmentation module, so if you are being asked for one you are
running the wrong entry point — we use `FastSurferCNN/run_prediction.py`, never
the surface stream.

**`mrsi-segment` is slow, or appears stuck.** A 1 mm T1 takes about two minutes
on CPU, in three roughly equal plane passes. The progress bar (GUI) and the log
(CLI) are driven by FastSurfer's own per-plane output, so if the plane count is
advancing it is working. Nothing here is helped by an Apple GPU: `mps` is not a
supported FastSurfer device.

**`mrsi-pipeline` reports far fewer regions than you expect.** It found no
generated tissue fractions and fell back to whatever is in the study directory.
Check that `mrsi-segment` ran with the *same* `--out-dir`. This is a warning, not
an error, so the exit code will not tell you.

**`basis set not found: /Users/…/Desktop/local_lcmodel/…`.** The built-in default
is the development machine's path. Copy your basis set over and set
`$MRSI_BASIS`, or pass `--basis` (§4).

**Fits run but the numbers look wrong.** Suspect the basis set before the code —
a basis for a different sequence, TE or field strength will fit happily and be
wrong. Run `mrsi-recon` on `testcsi_sim`, whose answer is known (§4).
