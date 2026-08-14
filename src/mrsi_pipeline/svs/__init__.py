"""Single-voxel spectroscopy, alongside the MRSI it is acquired with.

CNI protocols acquire SVS as extra series in the **same exam** as the MRSI: same
T1, same phase map, same PRESS geometry conventions, same PSD/TE/TR/spectral
width, and therefore the same LCModel basis. That is why this lives here rather
than in a program of its own — one study, one segmentation, one output root, and
no second copy of the control file to drift out of step.

What is genuinely different is the front end. A single-voxel acquisition collects
an **unsuppressed water reference** ahead of its suppressed averages, so coil
combination and eddy-current correction are driven by measured water rather than
inferred from the metabolite signal itself. Everything downstream of the combined
FID — the fit, the tissue fractions, the figures — is the MRSI code unchanged.
"""
