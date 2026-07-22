"""Parse an LCModel ``.csv`` fit table.

The header is a flat comma list::

    Col , Row , Ala, Ala %SD, Ala/Cre+PCr, ASC, ASC %SD, ASC/Cre+PCr, ...

After ``Col`` and ``Row`` the columns repeat in **triplets**
``(<metab>, <metab> %SD, <metab>/Cre+PCr)``. Metabolite names may themselves
contain ``+``, ``/`` and ``-`` (e.g. ``Glu+Gln``, ``Cre+PCr``, ``-CrCH2``,
``MM14+Lip13a+L``), so the file is parsed **positionally by triplet** rather than
by pattern-matching names.

Value quirks handled:

* ``%SD == 999`` is LCModel's "undefined fit" sentinel (kept as-is; it fails the
  CRLB gate downstream).
* Some raw metabolite *value* tokens are malformed scientific notation (e.g.
  ``37E-02`` where ``3.7E-02`` was intended). These always coincide with
  ``%SD == 999`` and live only in the raw-value column, which this pipeline does
  not use — aggregation uses the LCModel-provided ``/Cre+PCr`` **ratio** column.
  Anything unparseable becomes ``NaN`` rather than raising.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SD_SUFFIX = "%SD"
RATIO_SUFFIX = "/Cre+PCr"


@dataclass
class LCModelTable:
    """Parsed LCModel fit table in tidy long form."""

    long: pd.DataFrame  # columns: Col, Row, metabolite, value, sd, ratio
    metabolites: list[str]
    coords: pd.DataFrame  # unique Col, Row per sub-voxel, in file order
    #: Per-sub-voxel scalar columns that follow the metabolite triplets
    #: (e.g. ``fwhm_ppm``, ``snr``): Col, Row + one column per extra.
    extras: pd.DataFrame | None = None
    extra_names: list[str] = field(default_factory=list)

    @property
    def n_subvoxels(self) -> int:
        return len(self.coords)


def _to_float(token: str) -> float:
    token = token.strip()
    if not token:
        return float("nan")
    try:
        return float(token)
    except ValueError:
        return float("nan")


def _slug(name: str) -> str:
    """'FWHM (ppm)' -> 'fwhm_ppm', 'SNR' -> 'snr'."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()


def _canonical_extra(label: str) -> str:
    """Slugify an extra column, normalising SNR spellings to ``snr``.

    Downstream keys the effective-SNR estimate off the name ``snr``, so 'S/N' or
    'SNR est' must not silently disappear. FWHM keeps its own slug, since the
    units live in the label (``fwhm_ppm`` vs ``fwhm_hz``) and must not be assumed.
    """
    s = _slug(label)
    if s == "s_n" or s.startswith("snr"):
        return "snr"
    return s


def _parse_header(header: list[str]) -> tuple[list[str], list[str]]:
    """Return ``(metabolites, extra_column_names)`` from a header.

    Metabolite columns come in ``(<m>, <m> %SD, <m>/Cre+PCr)`` triplets. Any
    trailing per-sub-voxel scalar columns that do not fit that pattern (e.g.
    ``FWHM (ppm)``, ``SNR``) are returned as extras rather than rejected.
    """
    cols = [c.strip() for c in header]
    if len(cols) < 2 or cols[0].lower() != "col" or cols[1].lower() != "row":
        raise ValueError(f"Expected header to start with 'Col , Row'; got {cols[:2]!r}")
    body = cols[2:]

    metabolites: list[str] = []
    k = 0
    while k + 2 < len(body):
        name, sd_label, ratio_label = body[k], body[k + 1], body[k + 2]
        if not (sd_label.replace(" ", "").endswith(SD_SUFFIX)
                and ratio_label.endswith(RATIO_SUFFIX)):
            break  # triplets finished; the rest are trailing scalar columns
        metabolites.append(name)
        k += 3
    if not metabolites:
        raise ValueError("No '<metab>, <metab> %SD, <metab>/Cre+PCr' triplets found")
    extras = [c for c in body[k:] if c]
    return metabolites, extras


def parse_lcmodel_csv(path: str | Path) -> LCModelTable:
    """Read an LCModel CSV into an :class:`LCModelTable`."""
    path = Path(path)
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        raise ValueError(f"{path.name}: file is empty")

    metabolites, extra_labels = _parse_header(rows[0])
    n_triplet = 2 + 3 * len(metabolites)
    n_expected = n_triplet + len(extra_labels)
    extra_names = [_canonical_extra(c) for c in extra_labels]

    records: list[dict] = []
    coord_pairs: list[tuple[int, int]] = []
    extra_rows: list[dict] = []
    for lineno, row in enumerate(rows[1:], start=2):
        if len(row) != n_expected:
            raise ValueError(
                f"{path.name}:{lineno}: expected {n_expected} fields, got {len(row)}"
            )
        col = int(float(row[0].strip()))
        r = int(float(row[1].strip()))
        coord_pairs.append((col, r))
        for k, metab in enumerate(metabolites):
            base = 2 + 3 * k
            records.append(
                {
                    "Col": col,
                    "Row": r,
                    "metabolite": metab,
                    "value": _to_float(row[base]),
                    "sd": _to_float(row[base + 1]),
                    "ratio": _to_float(row[base + 2]),
                }
            )
        if extra_names:
            extra_rows.append(
                {"Col": col, "Row": r,
                 **{name: _to_float(row[n_triplet + i])
                    for i, name in enumerate(extra_names)}}
            )

    long = pd.DataFrame.from_records(
        records, columns=["Col", "Row", "metabolite", "value", "sd", "ratio"]
    )
    coords = pd.DataFrame(coord_pairs, columns=["Col", "Row"])
    extras = (
        pd.DataFrame.from_records(extra_rows, columns=["Col", "Row", *extra_names])
        if extra_names else None
    )
    return LCModelTable(long=long, metabolites=metabolites, coords=coords,
                        extras=extras, extra_names=extra_names)
