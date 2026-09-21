"""Browser front end for the pipeline server (Phase 1: read-only viewer).

A few lab members reach the already-running server over the VPN and review what
has been fitted -- results tables, Figure-2 panels, per-voxel LCModel fits -- and
download any of it to their own machines. It renders the artifacts the CLIs
already write under the shared output tree; it runs no science of its own. The
server's VPN + login gate access, so the app adds no auth.
"""
