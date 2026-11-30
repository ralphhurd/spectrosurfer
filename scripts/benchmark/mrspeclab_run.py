"""MRSpecLAB on our simulations, through its own code (RH, 2026-11-16).

MRSpecLAB (github.com/MRSEPFL/MRSpecLAB, Xiao et al., Front. Neuroimaging 2025) is a
wxPython GUI around LCModel 6.3. This drives its fitting stage without the GUI:

* its NIfTI-MRS loader (``inout.read_mrs.load_file``),
* its parameter merge from ``processing_pipeline.analyseResults`` (the default
  ``lcmodel/default.CONTROL``, then the per-file NUNFIL/DELTAT/ECHOT/HZPPPM, DOECC/DOWS
  off without a water reference),
* its ``save_raw`` / ``save_control``, and LCModel (ours: ``$LCMODEL_BINARY``).

Its preprocessing nodes (coil combination, frequency/phase alignment, ECC, bad-average
removal, averaging) are not called: on our inputs -- one coil-combined, water-free
transient per file -- they are identities. Its loader treats DIM_DYN as transients (it
would average our 100 noise draws) and refuses multi-voxel files, so the driver is
given one single-transient file per draw / per MRSI voxel (``split_*``).

Run with MRSpecLAB's own Python (3.11, its pinned numpy/scipy):

    ~/Desktop/MRSpecLAB/.venv/bin/python scripts/benchmark/mrspeclab_run.py six-ways --arm default
    ~/Desktop/MRSpecLAB/.venv/bin/python scripts/benchmark/mrspeclab_run.py grid --arm default --series 8

Arms: ``default`` (its only 3 T basis, sim_slaserte35_3t.basis -- PRESS TE 35 by its own
header -- and its default control), ``ourbasis`` (our basis, its default control),
``matched`` (our basis, our control: a check that the harness reproduces our fits),
``ourbasis_mm<lit|pcc|cso>`` (our basis + a measured MM prior, its default control).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

MRSPECLAB = Path(os.environ.get("MRSPECLAB", "~/Desktop/MRSpecLAB")).expanduser()
sys.path.insert(0, str(MRSPECLAB))
from inout.io_lcmodel import read_control, save_control, save_raw  # noqa: E402
from inout.read_mrs import load_file  # noqa: E402
import interface.utils as _mu  # noqa: E402

# the GUI calls init_logging with its text panel; here: no debug, warnings to stderr
_mu.set_debug(False)
_mu.log_text = lambda _color, *args: print("# MRSpecLAB:", *args, file=sys.stderr)

LCMODEL = Path(os.environ.get("LCMODEL_BINARY", "~/LCModel/LCModel")).expanduser()
#: the six-ways set; SIX_WAYS_SET selects another (e.g. background_six_ways_G3.85)
SIX = Path(os.environ.get("SIX_WAYS_SET", "~/Desktop/ideal_ref/background_six_ways")).expanduser()
GRIDS = Path("~/Desktop/ideal_ref/sim_cortical_nifti").expanduser()
OUR_BASIS = Path("~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis").expanduser()
ARMS = {
    "default": (MRSPECLAB / "basissets/sim_slaserte35_3t.basis", MRSPECLAB / "lcmodel/default.CONTROL"),
    "ourbasis": (OUR_BASIS, MRSPECLAB / "lcmodel/default.CONTROL"),
    "matched": (OUR_BASIS, None),          # our control: the draw's own r000.CONTROL
}
#: measured-MM priors (RH, 2026-11-28; mm_basis/mm_priors.py): our basis + 'MMprior', its
#: default control (which simulates no MM or lipid, NSIMUL 0) -- the prior is its only MM model
for _p in ("lit", "pcc", "cso"):
    ARMS[f"ourbasis_mm{_p}"] = (Path(f"~/Desktop/synthetic_assets/mm_priors/slaser_30ms_mm{_p}.basis").expanduser(),
                                MRSPECLAB / "lcmodel/default.CONTROL")
#: LCModel names -> the scorer's (Osprey) vocabulary
RENAME = {"Cre": "Cr", "Pch": "PCh", "MYO": "mI", "ASP": "Asp", "ASC": "Asc", "Ins": "mI",
          "PCho": "PCh", "Cr+PCr": "tCr"}


# ---- inputs ------------------------------------------------------------------------

def _single(img: nib.Nifti1Image, data: np.ndarray, hdr_ext: dict, out: Path) -> None:
    """A single-voxel, single-transient NIfTI-MRS file: data [1,1,1,n]."""
    new = nib.Nifti2Image(data.reshape(1, 1, 1, -1).astype(np.complex64), img.affine)
    new.header["pixdim"][4] = img.header["pixdim"][4]
    new.header.set_xyzt_units(*img.header.get_xyzt_units())
    ext = {k: v for k, v in hdr_ext.items() if not re.fullmatch(r"(dim|hdr)_\d.*", k)}
    new.header.extensions.append(nib.nifti1.Nifti1Extension(44, json.dumps(ext).encode()))
    nib.save(new, out)


def _ext(img) -> dict:
    codes = img.header.extensions.get_codes()
    return json.loads(img.header.extensions[codes.index(44)].get_content())


def split_six_ways(out: Path) -> list[tuple[str, int, Path, Path]]:
    """(condition, draw, nifti, our control) -- draw 0 = noiseless, 1..100 = r000..r099."""
    man = json.loads((SIX / "benchmark_manifest.json").read_text())
    jobs = []
    for c in man["conditions"]:
        cond = c["condition"]; folder = SIX / c["folder"]
        bg, fw = cond.split("_")
        d = out / cond; d.mkdir(parents=True, exist_ok=True)
        nl = nib.load(SIX / "nifti_mrs" / f"{bg}_{fw}_noiseless.nii.gz")
        dr = nib.load(SIX / "nifti_mrs" / f"{bg}_{fw}_draws.nii.gz")
        f = d / "d000.nii"
        if not f.exists():
            _single(nl, np.asarray(nl.dataobj).reshape(-1), _ext(nl), f)
        arr = np.asarray(dr.dataobj).reshape(np.asarray(dr.dataobj).shape[3], -1)   # [t, draws]
        for k in range(arr.shape[1]):
            f = d / f"d{k + 1:03d}.nii"
            if not f.exists():
                _single(dr, arr[:, k], _ext(dr), f)
        ctl = folder / "r000.CONTROL"
        jobs += [(cond, k, d / f"d{k:03d}.nii", ctl) for k in range(arr.shape[1] + 1)]
    return jobs


def split_grid(series: int, out: Path) -> list[tuple[str, int, Path, Path]]:
    """One single-voxel file per box cell of sim_cortical_<series>_mrsi_box.nii.gz;
    label 'c<col>_r<row>' in the file's own voxel indices (cells.json maps them)."""
    img = nib.load(GRIDS / f"sim_cortical_{series}_mrsi_box.nii.gz")
    data = np.asarray(img.dataobj)                       # [col, row, 1, t]
    d = out / f"sim_cortical_{series}"; d.mkdir(parents=True, exist_ok=True)
    ctl = Path(f"~/Desktop/GUI_output/sim_cortical_{series}_fits").expanduser()
    ctl = next(iter(sorted(ctl.glob("*.CONTROL"))))
    jobs = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            f = d / f"c{i}_r{j}.nii"
            if not f.exists():
                _single(img, data[i, j, 0], _ext(img), f)
            jobs.append((f"sim_cortical_{series}", i * 1000 + j, f, ctl))
    return jobs


COILS = GRIDS / "mrspeclab_coils"


def split_coils(series: int) -> list[tuple[str, int, Path, Path]]:
    """The per-coil 5 x 5 hand-off (``mrspeclab_grid_from_coils.py``): one multi-coil
    single-voxel file per acquired voxel; idx = acq_row * 1000 + acq_col."""
    d = COILS / "inputs" / f"sim_cortical_{series}"
    man = json.loads((d / "voxels.json").read_text())
    ctl = Path(f"~/Desktop/GUI_output/sim_cortical_{series}_fits").expanduser()
    ctl = next(iter(sorted(ctl.glob("*.CONTROL"))))
    return [(f"sim_cortical_{series}", v["acq_row"] * 1000 + v["acq_col"], d / v["file"], ctl)
            for v in man["voxels"]]


def _node(name: str):
    """One of MRSpecLAB's processing nodes, at its default parameters, without the
    GUI's node graph (which is what normally creates ``properties``)."""
    import importlib
    cls = getattr(importlib.import_module(f"nodes.{name}"), name)
    node = cls(None, name)
    node.properties = {p.idname: p for p in node.parameters}
    return node


#: its default 1H SVS pipeline (interface/pipeline_nodegraph.load_default_pipeline)
DEFAULT_CHAIN = ("CoilCombinationAdaptive", "FreqPhaseAlignment", "EddyCurrentCorrection",
                 "RemoveBadAverages", "Average")


def run_chain(nii: Path, chain=DEFAULT_CHAIN, zero_pad: bool = False, self_wref: bool = False):
    """MRSpecLAB's processStep loop: each node gets the previous output and water
    reference; a node that returns no wref_output passes the wref through.

    GE MRSI has no separate (unsuppressed) water reference, so by default there is
    none, as when no water file is loaded: its adaptive combination then references
    the averaged FIDs' first point (the residual water, as ours does) and its ECC
    node skips itself.

    ``self_wref`` gives the voxel's own water-suppressed per-coil signal as ``wref``
    instead -- OFF LABEL. Its ECC removes the raw signal's smoothed phase (minus a
    linear fit), metabolites included, not a low-passed water phase as ours does:
    measured on sim_cortical_8 (2026-11-30) that alone moved tNAA/tCr by +0.32,
    Glx +0.21, mI -0.09 against the same chain without ECC."""
    data, header, _, _ = load_file(str(nii))
    wref = load_file(str(nii))[0] if self_wref else None
    steps, wsteps = [data], [wref]
    for name in chain + (("ZeroPadding",) if zero_pad else ()):
        d = {"input": steps[-1], "wref": wsteps[-1], "output": [], "wref_output": [], "header": header}
        _node(name).process(d)
        steps.append(d["output"])
        wsteps.append(d["wref_output"] if len(d["wref_output"]) != 0 else d["wref"])
    out = [x for x in steps[-1] if x is not None]
    return out[0], header


def fit_coils(job, arm: str, work: Path, zero_pad: bool, self_wref: bool = False) -> dict:
    cond, idx, nii, our_ctl = job
    basis, control = ARMS[arm]
    result, header = run_chain(nii, zero_pad=zero_pad, self_wref=self_wref)
    d = work / cond / f"{idx:06d}"; d.mkdir(parents=True, exist_ok=True)
    np.save(d / "processed_fid.npy", np.asarray(result))
    params = mrspeclab_params(basis, control, our_ctl, result)
    _save_control(d / "lcm.CONTROL", params)
    save_raw(str(d / "lcm.RAW"), result, seq=None)       # sLASER: not in its supported_sequences
    subprocess.run(f'cd "{d}" && "{LCMODEL}" < lcm.CONTROL', shell=True, capture_output=True, text=True)
    return dict(condition=cond, draw=idx, folder=str(d), seq=None)


# ---- MRSpecLAB's fitting stage ------------------------------------------------------

def mrspeclab_params(basis: Path, control: Path | None, our_control: Path, result) -> dict:
    """``analyseResults``' merge: per-file fields, then the control file's other keys,
    then no water reference -> DOWS/DOECC False, FILH2O/WCONC dropped."""
    rparams = {"KEY": 123456789, "FILRAW": "./lcm.RAW", "FILBAS": str(basis), "FILPRI": "./lcm.print",
               "FILTAB": "./lcm.table", "FILPS": "./lcm.ps", "FILCOO": "./lcm.coord", "FILCOR": "./lcm.coraw",
               "FILCSV": "./lcm.csv", "NUNFIL": result.np, "DELTAT": result.dt, "ECHOT": result.te,
               "HZPPPM": result.f0, "LCOORD": 9, "LCSV": 11, "LTABLE": 7}
    if control is None:          # matched: our own CONTROL's fit settings
        params = {k: v for k, v in _our_control(our_control).items()}
    else:
        params = read_control(str(control))
        params.update({"DOECC": False})          # 1H, no water reference (analyseResults)
    excluded = {"FILRAW", "FILBAS", "FILPRI", "FILTAB", "FILPS", "FILCOO", "FILCOR", "FILCSV", "FILH2O",
                "NUNFIL", "DELTAT", "ECHOT", "HZPPPM"}
    rparams.update({k.upper(): v for k, v in params.items() if k.upper() not in excluded})
    rparams.update({"DOWS": False, "DOECC": False}); rparams.pop("FILH2O", None); rparams.pop("WCONC", None)
    return rparams


def _our_control(path: Path) -> dict:
    """Our CONTROL as key -> value text (list-valued keys like CHCOMB(1) kept as written)."""
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s*([A-Za-z0-9_()]+)\s*=\s*(.*?)\s*$", line)
        if not m or m.group(1).upper() in ("TITLE",):
            continue
        k, v = m.group(1), m.group(2)
        out[k] = _Literal(v)
    return out


class _Literal(str):
    """A value already in namelist syntax (save_control would otherwise quote strings)."""


def _save_control(path: Path, params: dict) -> None:
    lit = {k: v for k, v in params.items() if isinstance(v, _Literal)}
    save_control(str(path), {k: v for k, v in params.items() if k not in lit})
    if lit:
        text = path.read_text().replace(" $END\n", "".join(f" {k} = {v}\n" for k, v in lit.items()) + " $END\n")
        path.write_text(text)


def fit_one(job, arm: str, work: Path) -> dict:
    cond, idx, nii, our_ctl = job
    basis, control = ARMS[arm]
    data, header, _, _ = load_file(str(nii))
    result = data[0]
    seq = None
    seqstr = header.get("Sequence") or ""
    for k, v in {"PRESS": ["PRESS", "press"], "STEAM": ["STEAM", "steam"],
                 "sSPECIAL": ["sSPECIAL", "sspecial", "sS"], "MEGA": ["MEGA", "mega"]}.items():
        if any(s in seqstr for s in v):
            seq = k; break
    d = work / cond / f"{idx:06d}"; d.mkdir(parents=True, exist_ok=True)
    params = mrspeclab_params(basis, control, our_ctl, result)
    _save_control(d / "lcm.CONTROL", params)
    save_raw(str(d / "lcm.RAW"), result, seq=seq)
    subprocess.run(f'cd "{d}" && "{LCMODEL}" < lcm.CONTROL', shell=True, capture_output=True, text=True)
    return dict(condition=cond, draw=idx, folder=str(d), seq=seq)


def read_table(path: Path) -> list[tuple[str, float, float]]:
    """(metabolite, Conc., %SD) rows of an LCModel .table / .tab."""
    rows, on = [], False
    for line in path.read_text(errors="replace").splitlines():
        if "Conc." in line and "%SD" in line:
            on = True; continue
        if on:
            m = re.match(r"^\s*([-+0-9.Ee]+)\s+(\d+)%\s+([-+0-9.Ee]+)\+?\s*(\S+)\s*$", line)
            if not m:
                if rows: break
                continue
            rows.append((m.group(4), float(m.group(1)), float(m.group(2))))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["six-ways", "grid", "coils"])
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--series", type=int, nargs="+", default=[8, 9, 10, 11, 12, 13])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="first N jobs only (smoke test)")
    ap.add_argument("--zero-pad", action="store_true",
                    help="coils: append its ZeroPadding node (time-domain, factor 3, its default)")
    ap.add_argument("--self-wref", action="store_true",
                    help="coils: give the voxel's own suppressed signal as the water reference (off label; "
                         "turns its ECC node on)")
    a = ap.parse_args()
    if a.what == "coils":
        root = COILS
        jobs = [j for s in a.series for j in split_coils(s)]
    else:
        root = (SIX if a.what == "six-ways" else GRIDS) / "mrspeclab"
        inputs = root / "inputs"
        jobs = split_six_ways(inputs) if a.what == "six-ways" else \
            [j for s in a.series for j in split_grid(s, inputs)]
    if a.limit:
        jobs = jobs[: a.limit]
    arm_dir = a.arm + ("_zp" if a.zero_pad else "") + ("_selfwref" if a.self_wref else "")
    work = root / arm_dir
    fit = (lambda j: fit_coils(j, a.arm, work, a.zero_pad, a.self_wref)) if a.what == "coils" else \
        (lambda j: fit_one(j, a.arm, work))
    with ThreadPoolExecutor(a.workers) as ex:
        done = list(ex.map(fit, jobs))
    rows = []
    for r in done:
        t = Path(r["folder"]) / "lcm.table"
        if not t.exists():
            continue
        for met, conc, sd in read_table(t):
            rows.append(f"{r['condition']},{r['draw']},{RENAME.get(met, met)},{conc:.6g},{sd / 100:.6g}")
    out = root / f"mrspeclab_{arm_dir}_fits.csv"
    out.write_text("condition,draw,metabolite,amplitude,relCRLB\n" + "\n".join(rows) + "\n")
    if a.what == "grid":
        # score_sim_grids.py's per-voxel table: x, y (1-based file indices), the fits,
        # and the voxel's first FID point (how the scorer matches voxels to cells)
        for scan in sorted({r["condition"] for r in done}):
            data = np.asarray(nib.load(GRIDS / f"{scan}_mrsi_box.nii.gz").dataobj)
            lines = ["x,y,metabolite,amplitude,relCRLB,raw_fid0_re,raw_fid0_im"]
            for r in rows:
                cond, idx, met, amp, rel = r.split(",")
                if cond != scan:
                    continue
                i, j = divmod(int(idx), 1000)
                z = data[i, j, 0, 0]
                lines.append(f"{i + 1},{j + 1},{met},{amp},{float(rel) * 100:.6g},{z.real:.8g},{z.imag:.8g}")
            (work / f"{scan}_mrsi_box_osprey_voxels.csv").write_text("\n".join(lines) + "\n")
    n_ok = len({(r.split(",")[0], r.split(",")[1]) for r in rows})
    print(f"{a.arm}: {n_ok}/{len(jobs)} fits -> {out}; sequence detected: {sorted({str(r['seq']) for r in done})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
