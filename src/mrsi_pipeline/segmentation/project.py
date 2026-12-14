"""Project a FreeSurfer segmentation onto the MRSI grid.

This produces the ``<scan>_percentages_<token>.txt`` files the pipeline consumes,
which until now arrived from another site. It replaces **only the projection** —
turning a labelled anatomical volume into per-sub-voxel tissue fractions — not the
segmentation itself, which is FreeSurfer's job (see ``docs/segmentation-local.md``).

**The method was recovered from the received files, not guessed.** Every value in
them is an exact multiple of **1/250**, and an analysed sub-voxel is
5 x 5 x 10 mm = 250 mm^3 against a 1 mm isotropic T1. So the other site counts
labelled 1 mm samples on a fixed 250-point lattice inside each sub-voxel and
divides by 250 — nearest neighbour, no interpolation, no point-spread weighting.
That is what this reproduces, so the output should match theirs **exactly** rather
than approximately.

⚠️ **A fixed lattice, not "T1 voxel centres inside the box".** The MRSI slab is
oblique, so the number of T1 voxel *centres* falling inside a box varies with
position (~245-255). A fixed denominator of 250 is only possible from a regular
lattice defined in the **MRSI frame**, which is what is built here.

The token conventions were likewise measured against the received files rather
than assumed, and all four relations hold **exactly** on ``testcsi53``:

* ``subcort`` = put + caud + pal + thal + nacc, and **excludes insula**
  (max deviation 0.000 over 81 sub-voxels).
* ``ins`` and ``subcort`` are both **contained in** ``gm`` (81/81 sub-voxels),
  so ``gm`` is *all* grey matter — cortex including insula, plus the subcortical
  nuclei — not cortex alone.
* ``gm + wm <= 1`` with a maximum of exactly 1.000, so the two partition tissue
  and the remainder is CSF/background.

⚠️ **Boundary convention.** Sampling is nearest neighbour, so a label edge that
lands exactly on a sample plane counts as *inside*. That is a convention rather
than a fact, and it is where a disagreement with the other site would surface
first: an edge sub-voxel could differ from theirs by 1/250 with nothing else
wrong. Pinned by a test.

⚠️ **The exact membership of ``gm`` and ``wm`` is the one thing still inferred.**
The relations above constrain them but do not pin every label (e.g. whether
WM-hypointensities count as white matter). Verify against the other site's own
volume before treating gm/wm as reproduced; the six ROI tokens are unambiguous.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..imaging.dicom import Volume
from ..imaging.pfile import MRSIGeometry

#: FreeSurfer label ids, from ``FreeSurferColorLUT.txt``. The subcortical five
#: come from ``aseg``; **insula is cortical** and needs a parcellation
#: (``aparc+aseg`` or FastSurfer's DKT), which is why it costs an hour of
#: compute where the others cost minutes.
SUBCORTICAL = {
    "thal": (10, 49),   # Left/Right-Thalamus(-Proper)
    "caud": (11, 50),
    "put": (12, 51),
    "pal": (13, 52),
    "nacc": (26, 58),   # Accumbens-area
}

#: Cortical insula in the Desikan-Killiany (``aparc+aseg``) and DKT numbering.
INSULA = (1035, 2035)

#: Structures outside the basal-ganglia five that SVS is routinely prescribed
#: on. They were always resolved in the labelled volume — hippocampus and
#: amygdala sit in :data:`OTHER_GREY`, the cingulate divisions inside
#: :data:`CORTEX` — and were simply summed into ``gm`` and never reported, so a
#: voxel aimed at one of them came back with every named structure at 0.000,
#: which says nothing about where it was.
#:
#: These are reporting tokens layered over ``gm``, exactly as ``ins`` is. They
#: do NOT change ``gm``, and they are NOT added to ``subcort``, which stays the
#: sum of the five basal-ganglia labels.
HIPPOCAMPUS = (17, 53)
AMYGDALA = (18, 54)

#: Anterior and posterior cingulate as the DKT parcellation divides them. Each
#: is a union of two labels rather than one — worth knowing when comparing with
#: a study that drew the boundary elsewhere.
ACC = (1002, 2002, 1026, 2026)   # caudal + rostral anterior cingulate
PCC = (1023, 2023, 1010, 2010)   # posterior + isthmus cingulate

#: The frontal DKT parcels a DLPFC voxel actually lands in, reported
#: individually so a composite can be built downstream.
#:
#: ⚠️ There is deliberately NO ``dlpfc`` token. DLPFC is a functional region,
#: not a parcel: it has no DKT label and is approximated by some mixture of
#: these three, with the mixture differing between groups. A token defined here
#: would be a convention this tool invented, printed in the same column and with
#: the same authority as ``thal``, which is a real anatomical label. Reporting
#: the constituents lets the composite be stated explicitly by whoever owns the
#: definition — and lets two studies that chose differently still be compared.
ROSTRAL_MIDDLE_FRONTAL = (1027, 2027)
CAUDAL_MIDDLE_FRONTAL = (1003, 2003)
SUPERIOR_FRONTAL = (1028, 2028)

#: Cortical ribbon: the ``ctx-?h-*`` ranges of a parcellation, plus the plain
#: ``aseg`` cortex labels for volumes that carry no parcellation.
CORTEX = frozenset({3, 42}) | frozenset(range(1000, 1036)) | frozenset(range(2000, 2036))

#: Other grey-matter structures that are neither cortex nor one of the five
#: reported ROIs. Included in ``gm`` because the received files show ``gm``
#: containing all grey matter, not only cortex.
OTHER_GREY = frozenset({17, 18, 53, 54, 58, 26, 28, 60})  # hippo, amyg, accumbens, ventral DC

#: White matter. ⚠️ ``77`` (WM-hypointensities) is included because it is tissue
#: rather than CSF; that specific choice is unverified — see the module note.
WHITE = frozenset({2, 41, 77, 251, 252, 253, 254, 255})

#: FreeSurfer CSF and ventricle labels: lateral (4/43), inferior lateral (5/44),
#: third and fourth (14/15), generic CSF (24), choroid plexus (31/63). Shared by
#: the MRSI ``csf`` token and the single-voxel composition (svs.compose).
CSF_LABELS = frozenset({4, 5, 14, 15, 24, 31, 43, 44, 63})

#: Reserved tokens, defined as label sets rather than single structures.
def default_label_sets() -> dict[str, frozenset[int]]:
    """Token -> FreeSurfer label ids, matching the received files' conventions."""
    sets: dict[str, frozenset[int]] = {
        tok: frozenset(ids) for tok, ids in SUBCORTICAL.items()
    }
    sets["ins"] = frozenset(INSULA)
    # Layered over gm like `ins`, and deliberately NOT folded into `subcort`.
    sets["hippo"] = frozenset(HIPPOCAMPUS)
    sets["amyg"] = frozenset(AMYGDALA)
    sets["acc"] = frozenset(ACC)
    sets["pcc"] = frozenset(PCC)
    sets["rmidfront"] = frozenset(ROSTRAL_MIDDLE_FRONTAL)
    sets["cmidfront"] = frozenset(CAUDAL_MIDDLE_FRONTAL)
    sets["supfront"] = frozenset(SUPERIOR_FRONTAL)
    subcort = frozenset().union(*(sets[t] for t in SUBCORTICAL))
    sets["subcort"] = subcort
    # gm holds ALL grey matter: measured on testcsi53, both `ins` and `subcort`
    # are contained in it in 81/81 sub-voxels.
    sets["gm"] = CORTEX | OTHER_GREY | subcort
    sets["wm"] = WHITE
    # Reserved (io.config.RESERVED_TOKENS): a tissue class for the regional
    # composition columns, never a region to fit.
    sets["csf"] = CSF_LABELS | {SULCAL_CSF_LABEL}
    # A hand-drawn tumor ROI (segmentation.tumor) overrides FastSurfer in its voxels,
    # so these ids are in no other token. Without a ROI they are nowhere and, like
    # any absent structure, get no file.
    from .tumor import tumor_label_sets
    sets.update(tumor_label_sets())
    return sets


#: Sentinel given to unlabelled voxels INSIDE the brain mask by
#: :func:`mark_sulcal_csf`. Deliberately not a FreeSurfer label (the LUT stops
#: near 14175), so sulcal CSF stays distinguishable from the labelled
#: ventricle/CSF (``CSF_LABELS``) -- the SVS composition reports both. Only the
#: ``csf`` token contains it.
SULCAL_CSF_LABEL = 99999


def mark_sulcal_csf(labels: Volume, mask: Volume) -> tuple[Volume, int]:
    """Count unlabelled voxels INSIDE the brain mask as CSF; return (volume, n).

    FastSurfer labels ventricles and a little central CSF, but sulcal CSF is
    label 0 -- the same as outside the head. Without this a cortical region's
    CSF partial volume is invisible: testcsi35_8's acc is GM 0.553 + WM 0.269,
    and the missing 0.177 is sulcal CSF (callosal sulcus, interhemispheric
    fissure). With it, gm + wm + csf sums to ~1 inside the brain. Only the
    ``csf`` token contains :data:`SULCAL_CSF_LABEL`, so no other token moves.
    """
    lab = np.asarray(labels.data)
    if lab.shape != np.asarray(mask.data).shape or not np.allclose(labels.affine, mask.affine):
        raise ValueError("brain mask does not share the label volume's grid")
    sulcal = (lab == 0) & (np.asarray(mask.data) > 0)
    out = lab.astype(np.int32, copy=True)
    out[sulcal] = SULCAL_CSF_LABEL
    return Volume(data=out, affine=labels.affine), int(sulcal.sum())


def load_label_volume(path: str | Path) -> Volume:
    """Read a FreeSurfer ``.mgz`` (or NIfTI) label volume into a :class:`Volume`.

    ``nibabel``'s affine is voxel -> **scanner** RAS+ mm, the same frame
    :class:`~mrsi_pipeline.imaging.pfile.MRSIGeometry` uses, so a FreeSurfer
    volume lines up with the P-file prescription without further registration.

    ⚠️ That holds because FreeSurfer's conform step preserves scanner RAS through
    ``c_ras`` even though it resamples to 256^3 at 1 mm. If a volume has been
    re-origined by some other tool the projection will be silently displaced —
    check a known structure lands where the anatomy is before trusting a batch.
    """
    import nibabel as nib

    img = nib.load(str(path))
    return Volume(data=np.asarray(img.dataobj), affine=np.asarray(img.affine))


def lattice_offsets(extent: float, n: int) -> np.ndarray:
    """``n`` sample positions spanning ``extent``, centred on 0.

    Cell-centred, so the samples sit at the middle of each 1 mm slab rather than
    on the edges: for 5 mm in 5 steps that is -2, -1, 0, +1, +2.
    """
    step = extent / n
    return (np.arange(n) + 0.5) * step - extent / 2.0


def box_offsets(row_dir, col_dir, normal, size, sample_mm: float = 1.0) -> np.ndarray:
    """``(n_samples, 3)`` lattice offsets filling a box of ``size`` mm.

    Built in the **acquisition frame** from the box's own direction cosines, so
    obliquity is handled by construction rather than by resampling the anatomy
    first. ``size`` is ``(along row_dir, along col_dir, along normal)``.

    Shared by the MRSI sub-voxel grid and the single-voxel PRESS box: they differ
    only in extent and in how many centres the lattice is placed at, so deriving
    both from one function keeps a sub-voxel fraction and an SVS fraction
    commensurable rather than merely similar.
    """
    counts = [int(round(extent / sample_mm)) for extent in size]
    if min(counts) < 1:
        raise ValueError(
            f"sample_mm={sample_mm} is coarser than the box "
            f"({size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} mm)"
        )
    da, db, dc = (lattice_offsets(e, n) for e, n in zip(size, counts))
    return (
        da[:, None, None, None] * row_dir
        + db[None, :, None, None] * col_dir
        + dc[None, None, :, None] * normal
    ).reshape(-1, 3)


def sample_at(labels: Volume, center, offsets: np.ndarray) -> np.ndarray:
    """Label id at ``center + offsets``; ``0`` outside the volume."""
    shape = np.array(labels.data.shape)
    idx = np.rint(labels.world_to_voxel(np.asarray(center) + offsets)).astype(int)
    inside = np.all((idx >= 0) & (idx < shape), axis=-1)
    vals = np.zeros(len(idx), dtype=np.int32)
    if inside.any():
        i, j, k = idx[inside].T
        vals[inside] = labels.data[i, j, k]
    return vals


def sample_box(labels: Volume, center, row_dir, col_dir, normal, size,
               sample_mm: float = 1.0) -> np.ndarray:
    """Label id at every lattice point of one box — e.g. a single-voxel PRESS box.

    ``(n_samples,)``. The single-voxel counterpart of :func:`sample_labels`, and
    deliberately the same lattice: an SVS composition and an MRSI sub-voxel
    composition are then the same measurement at different extents.
    """
    return sample_at(labels, center,
                     box_offsets(row_dir, col_dir, normal, size, sample_mm))


def sample_labels(
    labels: Volume,
    geom: MRSIGeometry,
    *,
    n_cols: int | None = None,
    n_rows: int | None = None,
    sample_mm: float = 1.0,
) -> np.ndarray:
    """Label id at every lattice point of every analysed sub-voxel.

    Returns ``(n_subvoxels, n_samples)`` in **mask_value order** — columns as the
    inner loop, matching :class:`~mrsi_pipeline.grid.reconcile.GridSpec` and
    :meth:`MRSIGeometry.analyzed_indices`, so row *i* is ``mask_value = i + 1``.

    Sampling once and deriving every token from the same lattice keeps the tokens
    exactly consistent with each other: that is what makes ``subcort`` equal the
    sum of its five parts to the last digit rather than to rounding.

    Points outside the volume are labelled ``0`` (unknown), which no token claims.
    """
    vx, vy = geom.voxel_size
    offsets = box_offsets(geom.row_dir, geom.col_dir, geom.normal,
                          (vx, vy, geom.slice_thickness), sample_mm)
    return np.array(
        [sample_at(labels, geom.cell_center(ix, iy), offsets)
         for ix, iy in geom.analyzed_indices(n_cols, n_rows)],
        dtype=np.int32,
    )


def fractions(sampled: np.ndarray, label_ids) -> np.ndarray:
    """Fraction of each sub-voxel's samples carrying one of ``label_ids``."""
    ids = np.asarray(sorted(label_ids), dtype=np.int32)
    return np.isin(sampled, ids).mean(axis=1)


def write_percentages(path: str | Path, values: np.ndarray) -> Path:
    """Write one ``<scan>_percentages_<token>.txt``, in the received format."""
    path = Path(path)
    lines = ["mask_value tissue%"]
    lines += [f"{i} {v:.6f}" for i, v in enumerate(values, start=1)]
    path.write_text("\n".join(lines) + "\n")
    return path


def project_study(
    labels: Volume,
    geom: MRSIGeometry,
    out_dir: str | Path,
    scan_id: str,
    *,
    tokens=None,
    label_sets=None,
    sample_mm: float = 1.0,
    progress=None,
) -> dict[str, Path]:
    """Write a percentages file per token. Returns ``token -> path``.

    ``progress`` is called as ``progress(fraction, stage)``. The lattice sampling
    is the expensive part and is done once for all tokens, so it gets most of the
    range and the per-token loop shares the rest.
    """
    label_sets = label_sets or default_label_sets()
    # Captured BEFORE the default is filled in: "the caller named these" and
    # "the caller named nothing so we used everything" have to stay
    # distinguishable, and after the next line they would not be.
    explicit = tokens is not None
    tokens = list(tokens or label_sets)
    unknown = [t for t in tokens if t not in label_sets]
    if unknown:
        raise ValueError(f"no label set defined for {unknown}; known: {sorted(label_sets)}")

    if progress:
        progress(0.0, "sampling the label lattice")
    sampled = sample_labels(labels, geom, sample_mm=sample_mm)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    absent = []
    for i, token in enumerate(tokens):
        values = fractions(sampled, label_sets[token])
        # ⚠️ A structure that is nowhere in the slab gets NO file. Not tidiness:
        # an all-zero percentages file becomes an ROI reporting "0 sub-voxels
        # passed", which reads like a structure that was measured and gated out
        # — the way `nacc` legitimately does — rather than one the slab never
        # covered. Cortical tokens on a subcortical grid would add four of those
        # to every study. Asked for a token by name, write it regardless: then
        # the empty file is the answer to a question that was actually put.
        if not explicit and not values.any():
            absent.append(token)
            continue
        written[token] = write_percentages(
            out_dir / f"{scan_id}_percentages_{token}.txt", values
        )
        if progress:
            progress(0.7 + 0.3 * (i + 1) / len(tokens), f"wrote {token}")
    # A tumor file left from an earlier projection (the ROI since erased or moved
    # out of the slab) would be read as a measured region; remove it. Only the
    # tumor tokens: other absent tokens never had a file written here.
    from .tumor import is_tumor_token
    for token in absent:
        stale = out_dir / f"{scan_id}_percentages_{token}.txt"
        if is_tumor_token(token) and stale.is_file():
            stale.unlink()
    if absent and progress:
        progress(1.0, f"not in this slab: {', '.join(sorted(absent))}")
    return written
