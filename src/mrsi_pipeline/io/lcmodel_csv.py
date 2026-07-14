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
from dataclasses import dataclass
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


def _parse_header(header: list[str]) -> list[str]:
    """Return the metabolite names from a header, validating the triplet layout."""
    cols = [c.strip() for c in header]
    if len(cols) < 2 or cols[0].lower() != "col" or cols[1].lower() != "row":
        raise ValueError(f"Expected header to start with 'Col , Row'; got {cols[:2]!r}")
    body = cols[2:]
    if len(body) % 3 != 0:
        raise ValueError(
            f"Metabolite columns must come in triplets; got {len(body)} columns "
            "after Col/Row"
        )
    metabolites: list[str] = []
    for k in range(0, len(body), 3):
        name, sd_label, ratio_label = body[k], body[k + 1], body[k + 2]
        if not sd_label.replace(" ", "").endswith(SD_SUFFIX):
            raise ValueError(f"Expected '<metab> %SD' at column {k + 3}; got {sd_label!r}")
        if not ratio_label.endswith(RATIO_SUFFIX):
            raise ValueError(
                f"Expected '<metab>/Cre+PCr' at column {k + 4}; got {ratio_label!r}"
            )
        metabolites.append(name)
    return metabolites


def parse_lcmodel_csv(path: str | Path) -> LCModelTable:
    """Read an LCModel CSV into an :class:`LCModelTable`."""
    path = Path(path)
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        raise ValueError(f"{path.name}: file is empty")

    metabolites = _parse_header(rows[0])
    n_expected = 2 + 3 * len(metabolites)

    records: list[dict] = []
    coord_pairs: list[tuple[int, int]] = []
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

    long = pd.DataFrame.from_records(
        records, columns=["Col", "Row", "metabolite", "value", "sd", "ratio"]
    )
    coords = pd.DataFrame(coord_pairs, columns=["Col", "Row"])
    return LCModelTable(long=long, metabolites=metabolites, coords=coords)
