"""CLI smoke test on a tiny synthetic scan directory."""

from __future__ import annotations

import pandas as pd
import pytest

from mrsi_pipeline.cli.main import main


def test_cli_runs_and_writes(synthetic_scan, capsys):
    data_dir, scan = synthetic_scan
    out = data_dir / "out.csv"
    rc = main(
        [
            "--data-dir", str(data_dir),
            "--scan-id", scan,
            "--structures", "put",
            "--out", str(out),
        ]
    )
    assert rc == 0
    assert out.exists()

    df = pd.read_csv(out)
    assert set(df["metabolite"]) == {"NAA", "Gln", "Glu", "Glu+Gln"}
    naa = df[df.metabolite == "NAA"].iloc[0]
    # tissue-weighted mean over mask 1,2,4 (mask 3 tissue=0):
    # (0.5*1 + 0.2*2 + 0.9*4)/1.6 = 4.5/1.6, written rounded to 2 dp.
    assert naa["weighted_mean"] == pytest.approx(round(4.5 / 1.6, 2))
    assert naa["n_in_structure"] == 3

    assert "put" in capsys.readouterr().out


def test_cli_autodetects_scan_id_and_auto_names_output(synthetic_scan, tmp_path):
    """Batch-friendly: no --scan-id, --out-dir auto-names per study."""
    data_dir, scan = synthetic_scan
    out_dir = tmp_path / "batch"
    rc = main(["--data-dir", str(data_dir), "--out-dir", str(out_dir)])
    assert rc == 0

    results = out_dir / f"{scan}_core_results.csv"
    assert results.exists()
    # QC is folded into the single results file (no separate _qc.csv).
    assert not (out_dir / f"{scan}_core_qc.csv").exists()

    df = pd.read_csv(results)
    assert set(df["metabolite"]) == {"NAA", "Gln", "Glu", "Glu+Gln"}
    assert (df["n_excluded_quality"] == df["n_in_structure"] - df["n_voxels"]).all()


def test_cli_errors_when_scan_id_undetectable(tmp_path):
    # Empty directory: nothing to infer a scan id from -> clear usage error.
    with pytest.raises(SystemExit, match="scan id"):
        main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")])
