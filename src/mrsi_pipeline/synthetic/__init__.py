"""Open-source synthetic MRSI study generator (RH, 2026-10-16).

A complete synthetic study -- de-identified GE P-files, a T1 with real anatomy
(MNI152 2009c), single-voxel spectra -- that SpectroSurfer processes exactly as a
real session, with a known truth at every step. See
the synthetic study plan (kept outside the repo) and the modules:

* :mod:`.header` -- P-file headers rebuilt from an allowlist of the fields the
  code reads; nothing else from the template survives.
"""
