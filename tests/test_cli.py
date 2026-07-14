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
    assert naa["weighted_mean"] == pytest.approx(4.5 / 1.6)
    assert naa["n_in_structure"] == 3

    assert "putamen" in capsys.readouterr().out
