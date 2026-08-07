"""Forward simulation for the §3.11 bias study.

The pipeline's other subpackages take data and produce numbers. This one goes
the other way: it builds spectra from a known metabolite composition, pushes
them through the **real** recon, and asks what comes back. Ground truth is the
input, so bias is measurable — which no amount of analysis on real data can give
you (``docs/recon-plan.md`` §3.11).
"""
