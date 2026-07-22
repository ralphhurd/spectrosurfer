"""Tests for the IO parsers."""

from __future__ import annotations

import math

import pytest

from mrsi_pipeline.io.lcmodel_csv import parse_lcmodel_csv
from mrsi_pipeline.io.segmentation_txt import parse_segmentation_txt


def test_segmentation_txt_roundtrip(tmp_path, write_segmentation_txt):
    path = write_segmentation_txt(tmp_path / "seg.txt", [0.0, 0.1, 0.664, 1.0])
    series = parse_segmentation_txt(path)
    assert list(series.index) == [1, 2, 3, 4]
    assert series.index.name == "mask_value"
    assert series.loc[3] == pytest.approx(0.664)


def test_segmentation_txt_rejects_noncontiguous(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("mask_value tissue%\n1 0.5\n3 0.5\n")
    with pytest.raises(ValueError, match="contiguous"):
        parse_segmentation_txt(path)


def test_lcmodel_csv_triplet_parse(tmp_path, write_lcmodel_csv):
    metabs = ["NAA", "Glu+Gln", "Cre+PCr"]
    subvoxels = [
        (12, 12, {"NAA": (7.9, 23, 3.5), "Glu+Gln": (7.9, 20, 3.5), "Cre+PCr": (2.2, 12, 1.0)}),
        (13, 12, {"NAA": (8.4, 14, 2.2), "Glu+Gln": (14.5, 17, 3.8), "Cre+PCr": (3.7, 7, 1.0)}),
    ]
    path = write_lcmodel_csv(tmp_path / "fit.csv", subvoxels, metabs)
    table = parse_lcmodel_csv(path)

    # Compound names with '+' and '/' survive positional parsing.
    assert table.metabolites == ["NAA", "Glu+Gln", "Cre+PCr"]
    assert table.n_subvoxels == 2

    naa = table.long[table.long.metabolite == "NAA"].reset_index(drop=True)
    assert naa.loc[0, "ratio"] == pytest.approx(3.5)
    assert naa.loc[1, "sd"] == pytest.approx(14)
    gg = table.long[(table.long.metabolite == "Glu+Gln") & (table.long.Col == 13)]
    assert gg.iloc[0]["ratio"] == pytest.approx(3.8)


def test_lcmodel_csv_handles_999_and_malformed(tmp_path, write_lcmodel_csv):
    # 999 sentinel is preserved; malformed sci-notation in the raw value column
    # must not crash. We pass raw strings for those cells.
    subvoxels = [
        (12, 12, {"NAA": ("37E-02", "999", "2.9E-03"), "Cre+PCr": (2.2, 12, 1.0)}),
        (13, 12, {"NAA": ("", "999", ""), "Cre+PCr": (3.7, 7, 1.0)}),
    ]
    path = write_lcmodel_csv(tmp_path / "fit.csv", subvoxels, ["NAA", "Cre+PCr"])
    table = parse_lcmodel_csv(path)

    naa = table.long[table.long.metabolite == "NAA"].reset_index(drop=True)
    assert naa.loc[0, "sd"] == 999
    assert naa.loc[0, "ratio"] == pytest.approx(2.9e-3)
    # Empty tokens become NaN.
    assert math.isnan(naa.loc[1, "value"])
    assert math.isnan(naa.loc[1, "ratio"])


def test_lcmodel_csv_trailing_extra_columns(tmp_path):
    """FWHM/SNR follow the triplets as loose scalar columns, not a 4th triplet slot."""
    path = tmp_path / "fit.csv"
    path.write_text(
        "Col , Row , NAA, NAA %SD, NAA/Cre+PCr, Cre+PCr, Cre+PCr %SD, Cre+PCr/Cre+PCr, "
        "FWHM (ppm) , SNR\n"
        "12,12,7.9,10,3.5,2.2,5,1.0,0.057,3\n"
        "13,12,8.4,14,2.2,3.7,7,1.0,0.072,5\n"
    )
    table = parse_lcmodel_csv(path)
    assert table.metabolites == ["NAA", "Cre+PCr"]
    assert table.extra_names == ["fwhm_ppm", "snr"]  # header labels slugified
    assert table.extras is not None and len(table.extras) == 2
    assert table.extras.iloc[0]["fwhm_ppm"] == pytest.approx(0.057)
    assert table.extras.iloc[1]["snr"] == pytest.approx(5)
    # The metabolite triplets are unaffected by the extras.
    naa = table.long[table.long.metabolite == "NAA"].reset_index(drop=True)
    assert naa.loc[0, "ratio"] == pytest.approx(3.5)


def test_lcmodel_csv_snr_alias_normalised(tmp_path):
    """'S/N' must still be recognised as snr, or the effective-SNR estimate vanishes."""
    path = tmp_path / "fit.csv"
    path.write_text(
        "Col , Row , NAA, NAA %SD, NAA/Cre+PCr, FWHM (Hz), S/N\n"
        "12,12,7.9,10,3.5,4.2,6\n12,13,7.9,10,3.5,4.4,8\n"
    )
    table = parse_lcmodel_csv(path)
    # SNR normalised; FWHM keeps its unit-bearing slug rather than assuming ppm.
    assert table.extra_names == ["fwhm_hz", "snr"]


def test_lcmodel_csv_without_extras(tmp_path, write_lcmodel_csv):
    metabs = ["NAA", "Cre+PCr"]
    path = write_lcmodel_csv(
        tmp_path / "fit.csv",
        [(12, 12, {m: (1.0, 5.0, 1.0) for m in metabs})],
        metabs,
    )
    table = parse_lcmodel_csv(path)
    assert table.extra_names == [] and table.extras is None


def test_lcmodel_csv_rejects_bad_header(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Col , Row , NAA, NAA %SD\n12,12,1.0,5\n")  # missing ratio column
    with pytest.raises(ValueError, match="triplet"):
        parse_lcmodel_csv(path)
