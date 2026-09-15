"""MRSI Segmentation–LCModel pipeline.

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
__version__ = "0.9.1"
