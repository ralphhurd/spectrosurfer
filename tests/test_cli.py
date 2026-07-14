"""CLI smoke test on a tiny synthetic scan directory."""

from __future__ import annotations

import pandas as pd

from mrsi_pipeline.cli.main import main


def _make_scan(tmp_path, write_lcmodel_csv, write_segmentation_txt):
    scan = "s01"
    metabs = ["NAA", "Gln", "Glu", "Glu+Gln", "Cre+PCr"]
    # 2x2 grid, cols 12-13 rows 12-13 -> mask 1..4 (columns inner loop).
    def cell(ratio):
        return {m: (1.0, 5.0, ratio) for m in metabs}

    subvoxels = [
        (12, 12, cell(1.0)),
        (13, 12, cell(2.0)),
        (12, 13, cell(3.0)),
        (13, 13, cell(4.0)),
    ]
    write_lcmodel_csv(tmp_path / f"{scan}_r_subcort_fixed.csv", subvoxels, metabs)
    write_segmentation_txt(tmp_path / f"{scan}_percentages_put.txt", [0.5, 0.2, 0.0, 0.9])
    write_segmentation_txt(tmp_path / f"{scan}_percentages_gm.txt", [0.8, 0.8, 0.8, 0.8])
    write_segmentation_txt(tmp_path / f"{scan}_percentages_wm.txt", [0.2, 0.2, 0.2, 0.2])
    return scan


def test_cli_runs_and_writes(tmp_path, capsys, write_lcmodel_csv, write_segmentation_txt):
    scan = _make_scan(tmp_path, write_lcmodel_csv, write_segmentation_txt)
    out = tmp_path / "out.csv"
    rc = main(
        [
            "--data-dir", str(tmp_path),
            "--scan-id", scan,
            "--structures", "putamen",
            "--out", str(out),
        ]
    )
    assert rc == 0
    assert out.exists()

    df = pd.read_csv(out)
    assert set(df["metabolite"]) == {"NAA", "Gln", "Glu", "Glu+Gln"}
    naa = df[df.metabolite == "NAA"].iloc[0]
    # tissue-weighted mean over mask 1,2,4 (mask 3 tissue=0):
    # (0.5*1 + 0.2*2 + 0.9*4)/1.6 = 4.5/1.6
    assert naa["weighted_mean"] == __import__("pytest").approx(4.5 / 1.6)
    assert naa["n_in_structure"] == 3

    captured = capsys.readouterr()
    assert "putamen" in captured.out
