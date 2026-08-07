"""Tests for export precision."""

from __future__ import annotations

import pandas as pd

from mrsi_pipeline.reporting.writer import (
    decimals_for,
    results_to_string,
    round_results,
    write_results,
)


def _results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "structure": ["put"],
            "metabolite": ["NAA"],
            "weighted_mean": [1.234567],
            "weighted_sd": [0.987654],
            "n_voxels": [17],
            "effective_voxels": [9.812999],
            "fwhm_ppm": [0.089712],
            "snr": [5.41666],
            "snr_roi_effective": [7.42431],
        }
    )


def test_write_results_rounds_floats_but_not_counts(tmp_path):
    path = write_results(_results(), tmp_path / "out.csv")
    header, row = path.read_text().splitlines()
    values = dict(zip(header.split(","), row.split(",")))

    assert values["weighted_mean"] == "1.23"
    assert values["weighted_sd"] == "0.99"
    assert values["snr"] == "5.42"
    assert values["snr_roi_effective"] == "7.42"
    # A tissue-weighted count gets one place, here and in the regional and
    # estimator-comparison exports: the second was arithmetic, not measurement.
    assert values["effective_voxels"] == "9.8"
    # Counts are integers and must not gain a decimal point.
    assert values["n_voxels"] == "17"


def test_format_frame_caps_precision_but_keeps_column_rules(tmp_path):
    """The estimator comparison exports at 3 dp — the raw floats carry 16 places
    of arithmetic noise — without disagreeing with the ROI table about the
    columns that have a precision of their own."""
    import pandas as pd

    from mrsi_pipeline.reporting.writer import format_frame

    df = pd.DataFrame({
        "delta": [0.010500000000000065],
        "ratio_of_means": [0.9704999999999999],
        "effective_voxels": [2.302],
        "n_voxels": [2],
    })
    got = format_frame(df, decimals=3)
    assert got.loc[0, "delta"] == "0.011"
    assert got.loc[0, "ratio_of_means"] == "0.970"
    assert got.loc[0, "effective_voxels"] == "2.3"  # a weighted count, not 2.302
    assert got.loc[0, "n_voxels"] == 2  # untouched: counts are integers


def test_trailing_zeros_are_kept(tmp_path):
    """0.8 must export as '0.80' — a fixed-width column reads as a table."""
    df = _results()
    df.loc[0, "weighted_mean"] = 0.8
    df.loc[0, "snr"] = 5.4
    path = write_results(df, tmp_path / "out.csv")
    values = dict(zip(*(line.split(",") for line in path.read_text().splitlines())))
    assert values["weighted_mean"] == "0.80"
    assert values["snr"] == "5.40"


def test_nan_exports_blank_not_nan(tmp_path):
    """A fully gated-out region reads as missing, never as the text 'nan'."""
    df = _results()
    df.loc[0, "weighted_sd"] = float("nan")
    path = write_results(df, tmp_path / "out.csv")
    values = dict(zip(*(line.split(",") for line in path.read_text().splitlines())))
    assert values["weighted_sd"] == ""
    assert pd.isna(pd.read_csv(path).loc[0, "weighted_sd"])


def test_fwhm_keeps_its_precision():
    """2 dp would round every plausible linewidth to 0.06/0.09 — useless."""
    assert decimals_for("fwhm_ppm") == 3
    assert decimals_for("weighted_mean") == 2
    rounded = round_results(_results())
    assert rounded.loc[0, "fwhm_ppm"] == 0.09
    assert f"{rounded.loc[0, 'fwhm_ppm']:.3f}" == "0.090"


def test_printed_table_matches_export(tmp_path):
    path = write_results(_results(), tmp_path / "out.csv")
    printed = results_to_string(_results())
    csv_row = path.read_text().splitlines()[1].split(",")
    for token in csv_row[2:]:
        assert token in printed


def test_json_export_is_rounded_too(tmp_path):
    path = write_results(_results(), tmp_path / "out.json")
    assert '"weighted_mean":1.23' in path.read_text().replace(" ", "")
