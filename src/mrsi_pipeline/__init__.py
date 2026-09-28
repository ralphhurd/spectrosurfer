"""SpectroSurfer — the MRSI Segmentation–LCModel pipeline.

Joins per-structure tissue segmentation to LCModel metabolite fits on a canonical
``mask_value`` key and produces per-ROI, tissue-fraction-weighted metabolite
summaries.
"""

#: The single source of truth for the version; ``pyproject.toml`` reads it from
#: here via hatch's dynamic version, so the two cannot drift.
#:
#: 0.9.0 is a RELEASE CANDIDATE, deliberately not 1.0: the recon and the
#: analysis are functionally complete, but two known differences against the
#: SAGE reference are still open -- the ky roll (matches SAGE's phase exactly
#: but costs five sub-voxels in the lipid corner) and SAGE's combine weighting
#: (a smooth per-voxel intensity factor, harmless to ratios). See
#: ``docs/changelog.md``.
#: 0.10.0 (2026-09-28): smooth-ECC + joint-HSVD recon defaults re-baseline MRSI
#: numbers; new outputs (quality gate, regional tissue/CSF) and mrsi-prescribe.
__version__ = "0.10.0"

#: Display name. The package, repository and console scripts keep their
#: ``mrsi-*`` names; this is what windows, the web app and the manual show.
APP_NAME = "SpectroSurfer"


def asset_path(name: str):
    """Path of a file shipped in ``mrsi_pipeline/assets`` (logo/icon images)."""
    from pathlib import Path
    return Path(__file__).resolve().parent / "assets" / name
